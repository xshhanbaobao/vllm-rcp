# SPDX-License-Identifier: Apache-2.0
"""Benchmark script comparing Dynamic DCP vs Static DCP vs No DCP.

Modes:
  A) No DCP (baseline, dcp_size=1)
  B) Static DCP dcp_size=4
  C) Static DCP dcp_size=8
  D) Dynamic DCP (threshold strategy)

Usage:
  python benchmarks/dynamic_dcp_benchmark.py \
      --model meta-llama/Llama-3.1-8B-Instruct \
      --tp-size 8 --num-requests 200 --output-dir /tmp/dcp_bench
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field


@dataclass
class BenchmarkConfig:
    name: str
    server_args: list[str] = field(default_factory=list)


BENCHMARK_CONFIGS = {
    "no_dcp": BenchmarkConfig(
        name="No DCP (baseline)",
        server_args=["--decode-context-parallel-size", "1"],
    ),
    "static_dcp_4": BenchmarkConfig(
        name="Static DCP dcp=4",
        server_args=["--decode-context-parallel-size", "4"],
    ),
    "static_dcp_8": BenchmarkConfig(
        name="Static DCP dcp=8",
        server_args=["--decode-context-parallel-size", "8"],
    ),
    "dynamic_dcp": BenchmarkConfig(
        name="Dynamic DCP (threshold)",
        server_args=[
            "--decode-context-parallel-size", "1",
            "--dynamic-dcp",
            "--dynamic-dcp-triggers", "threshold",
            "--dynamic-dcp-threshold-table", "1024:2,2048:4,4096:8",
        ],
    ),
}


def generate_bimodal_dataset(output_path: str, num_requests: int,
                             seed: int = 42) -> str:
    """Generate JSONL dataset with bimodal length distribution.

    70% short (128-512 output tokens), 30% long (2048-8192).
    """
    rng = random.Random(seed)
    records = []
    for _ in range(num_requests):
        if rng.random() < 0.7:
            output_len = rng.randint(128, 512)
        else:
            output_len = rng.randint(2048, 8192)
        records.append({
            "prompt": "Write a detailed technical explanation.",
            "prompt_len": 8,
            "expected_output_len": output_len,
        })
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    short = sum(1 for r in records if r["expected_output_len"] <= 512)
    print(f"Generated {num_requests} requests: {short} short, "
          f"{num_requests - short} long -> {output_path}")
    return output_path


def _wait_for_server(port: int, timeout: int = 300) -> bool:
    import urllib.request
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(
                f"http://localhost:{port}/health", timeout=5)
            return True
        except Exception:
            time.sleep(2)
    return False
def run_benchmark(cfg: BenchmarkConfig, model: str, tp_size: int,
                  dataset_path: str, output_dir: str,
                  port: int = 8100) -> dict | None:
    """Launch vLLM server, run benchmark_serving.py, return metrics."""
    result_file = os.path.join(output_dir,
                               f"{cfg.name.replace(' ', '_')}.json")
    server_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--tensor-parallel-size", str(tp_size),
        "--port", str(port),
        "--disable-log-requests",
    ] + cfg.server_args

    print(f"\n{'='*60}\nRunning: {cfg.name}\n{'='*60}")
    server_proc = subprocess.Popen(
        server_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        if not _wait_for_server(port):
            print(f"ERROR: Server failed to start for {cfg.name}")
            return None
        bench_cmd = [
            sys.executable, "benchmarks/benchmark_serving.py",
            "--backend", "openai-chat",
            "--base-url", f"http://localhost:{port}",
            "--model", model,
            "--dataset-name", "json",
            "--dataset-path", dataset_path,
            "--num-prompts", str(_count_lines(dataset_path)),
            "--save-result", "--result-filename", result_file,
        ]
        subprocess.run(bench_cmd, check=True)
        if os.path.exists(result_file):
            with open(result_file) as f:
                return json.load(f)
        return None
    finally:
        server_proc.send_signal(signal.SIGTERM)
        server_proc.wait(timeout=30)


def _count_lines(path: str) -> int:
    with open(path) as f:
        return sum(1 for _ in f)


def print_comparison_table(results: dict[str, dict]) -> None:
    header = (f"{'Mode':<30} {'Throughput':>12} "
              f"{'Mean Lat':>10} {'P99 Lat':>10}")
    print(f"\n{'='*65}\nBENCHMARK RESULTS\n{'='*65}")
    print(header)
    print("-" * 65)
    for name, m in results.items():
        if m is None:
            print(f"{name:<30} {'FAILED':>12}")
            continue
        tput = m.get("request_throughput", 0)
        mean = m.get("mean_ttft_ms", m.get("mean_latency_ms", 0))
        p99 = m.get("p99_ttft_ms", m.get("p99_latency_ms", 0))
        print(f"{name:<30} {tput:>10.2f}/s {mean:>8.1f}ms {p99:>8.1f}ms")
    print(f"{'='*65}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Dynamic DCP vs Static DCP vs No DCP")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--output-dir", default="/tmp/dcp_bench")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--modes", nargs="+",
                        default=list(BENCHMARK_CONFIGS.keys()),
                        choices=list(BENCHMARK_CONFIGS.keys()))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dataset_path = os.path.join(args.output_dir, "bimodal_dataset.jsonl")
    generate_bimodal_dataset(dataset_path, args.num_requests)

    results: dict[str, dict] = {}
    for key in args.modes:
        cfg = BENCHMARK_CONFIGS[key]
        results[cfg.name] = run_benchmark(
            cfg, args.model, args.tp_size, dataset_path,
            args.output_dir, port=args.port)

    print_comparison_table(results)
    summary = os.path.join(args.output_dir, "comparison_summary.json")
    with open(summary, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull results saved to {summary}")


if __name__ == "__main__":
    main()
