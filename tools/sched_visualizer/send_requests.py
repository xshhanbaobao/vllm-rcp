#!/usr/bin/env python3
# ============================================================================
# vLLM 调度可视化测试 —— 向 vLLM 服务连续发起 K 条请求
# ============================================================================
#
# 用法:
#   python tools/sched_visualizer/send_requests.py [OPTIONS]
#
# 示例:
#   # 默认发送 512 条请求
#   python tools/sched_visualizer/send_requests.py
#
#   # 发送 100 条，并发 32
#   python tools/sched_visualizer/send_requests.py -K 100 -c 32
#
#   # 指定模型名称（需要和 vLLM 服务启动的模型一致）
#   python tools/sched_visualizer/send_requests.py --model Qwen/Qwen2.5-7B-Instruct
#
#   # 混合长短 prompt 测试
#   python tools/sched_visualizer/send_requests.py --prompt-mode mixed
#
# ============================================================================

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import dataclass

try:
    import aiohttp
except ImportError:
    print("需要安装 aiohttp: pip install aiohttp")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Prompt 模板
# ---------------------------------------------------------------------------

SHORT_PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in one sentence.",
    "Write a haiku about programming.",
    "What is 2 + 2?",
    "Tell me a short joke.",
    "What color is the sky?",
    "Name three programming languages.",
    "What is machine learning?",
    "Translate 'hello' to Spanish.",
    "What year was Python created?",
]

MEDIUM_PROMPTS = [
    "Write a short story about a robot learning to paint. "
    "Include details about its first attempt and how it improved over time.",

    "Explain the difference between TCP and UDP protocols. "
    "Give real-world examples of when each would be preferred.",

    "Describe the process of photosynthesis in detail. "
    "Include the light-dependent and light-independent reactions.",

    "Write a Python function that implements binary search. "
    "Include docstring, type hints, and edge case handling.",

    "Compare and contrast supervised and unsupervised machine learning. "
    "Give two examples of each and explain their use cases.",
]

LONG_PROMPTS = [
    "Write a comprehensive essay about the history of artificial intelligence, "
    "covering the following topics in detail: 1) The origins of AI research in "
    "the 1950s and the Dartmouth Conference, 2) The AI winters and what caused "
    "them, 3) The rise of machine learning and neural networks, 4) The deep "
    "learning revolution starting from 2012, 5) The emergence of large language "
    "models like GPT and their impact on society. For each topic, provide "
    "specific dates, key researchers, and landmark achievements. Conclude with "
    "your predictions for the future of AI in the next decade.",

    "You are a software architect. Design a complete microservices architecture "
    "for an e-commerce platform. Include the following services: user management, "
    "product catalog, inventory, order processing, payment, shipping, "
    "notification, and recommendation engine. For each service, describe: "
    "1) Its responsibilities, 2) The database it uses and why, 3) Its API "
    "endpoints, 4) How it communicates with other services, 5) How it handles "
    "failures. Also describe the API gateway, service discovery, and "
    "monitoring strategy.",
]


def get_prompt(mode: str, index: int) -> str:
    """根据模式获取 prompt."""
    if mode == "short":
        return random.choice(SHORT_PROMPTS)
    elif mode == "medium":
        return random.choice(MEDIUM_PROMPTS)
    elif mode == "long":
        return random.choice(LONG_PROMPTS)
    elif mode == "mixed":
        # 60% 短、25% 中、15% 长 — 模拟真实流量
        r = random.random()
        if r < 0.60:
            return random.choice(SHORT_PROMPTS)
        elif r < 0.85:
            return random.choice(MEDIUM_PROMPTS)
        else:
            return random.choice(LONG_PROMPTS)
    elif mode == "sequential":
        # 按顺序循环使用不同长度
        all_prompts = SHORT_PROMPTS + MEDIUM_PROMPTS + LONG_PROMPTS
        return all_prompts[index % len(all_prompts)]
    else:
        return random.choice(SHORT_PROMPTS)


# ---------------------------------------------------------------------------
# 请求发送
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    request_id: int
    status: int
    latency: float
    prompt_len: int
    output_tokens: int
    error: str | None = None


async def send_one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    request_id: int,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> RequestResult:
    """发送单条请求并返回结果."""
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    t0 = time.perf_counter()
    try:
        async with session.post(
            f"{url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as resp:
            latency = time.perf_counter() - t0
            body = await resp.json()

            output_tokens = 0
            if resp.status == 200 and "usage" in body:
                output_tokens = body["usage"].get("completion_tokens", 0)

            return RequestResult(
                request_id=request_id,
                status=resp.status,
                latency=latency,
                prompt_len=len(prompt),
                output_tokens=output_tokens,
                error=body.get("error") if resp.status != 200 else None,
            )
    except Exception as e:
        latency = time.perf_counter() - t0
        return RequestResult(
            request_id=request_id,
            status=-1,
            latency=latency,
            prompt_len=len(prompt),
            output_tokens=0,
            error=str(e),
        )


async def send_requests_batch(
    url: str,
    model: str,
    num_requests: int,
    concurrency: int,
    prompt_mode: str,
    max_tokens: int,
    temperature: float,
    delay_ms: float,
) -> list[RequestResult]:
    """使用信号量控制并发地发送多条请求."""
    sem = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []
    completed = 0

    async def _send(idx: int):
        nonlocal completed
        async with sem:
            if delay_ms > 0 and idx > 0:
                # 随机化到达间隔，模拟真实流量
                jitter = random.uniform(0.5, 1.5) * (delay_ms / 1000.0)
                await asyncio.sleep(jitter)

            prompt = get_prompt(prompt_mode, idx)
            result = await send_one_request(
                session, url, model, idx, prompt, max_tokens, temperature,
            )
            results.append(result)
            completed += 1

            # 进度输出
            if completed % 50 == 0 or completed == num_requests:
                ok = sum(1 for r in results if r.status == 200)
                fail = completed - ok
                print(
                    f"  [进度] {completed}/{num_requests} "
                    f"(成功: {ok}, 失败: {fail})"
                )

    connector = aiohttp.TCPConnector(limit=concurrency + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        # 先确认服务可用
        print(f"[INFO] 检查 vLLM 服务: {url}/v1/models")
        try:
            async with session.get(
                f"{url}/v1/models",
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    body = await resp.json()
                    available_models = [
                        m["id"] for m in body.get("data", [])
                    ]
                    print(f"[INFO] 可用模型: {available_models}")
                else:
                    print(f"[WARN] 服务返回 {resp.status}, 继续尝试发送...")
        except Exception as e:
            print(f"[ERROR] 无法连接 vLLM 服务: {e}")
            print("[INFO] 请确认 vLLM 服务已启动。")
            return []

        print(f"\n[INFO] 开始发送 {num_requests} 条请求 "
              f"(并发: {concurrency}, prompt 模式: {prompt_mode})\n")

        t_start = time.perf_counter()
        tasks = [asyncio.create_task(_send(i)) for i in range(num_requests)]
        await asyncio.gather(*tasks)
        t_total = time.perf_counter() - t_start

    return results


def print_summary(results: list[RequestResult], total_time: float):
    """打印请求汇总统计."""
    if not results:
        print("\n[WARN] 没有成功的请求结果。")
        return

    ok_results = [r for r in results if r.status == 200]
    fail_results = [r for r in results if r.status != 200]

    print("\n" + "=" * 60)
    print("  请求统计汇总")
    print("=" * 60)
    print(f"  总请求数:      {len(results)}")
    print(f"  成功:          {len(ok_results)}")
    print(f"  失败:          {len(fail_results)}")
    print(f"  总耗时:        {total_time:.2f}s")

    if ok_results:
        lats = [r.latency for r in ok_results]
        tokens = [r.output_tokens for r in ok_results]
        lats.sort()
        print(f"\n  延迟 (秒):")
        print(f"    最小:   {min(lats):.3f}")
        print(f"    最大:   {max(lats):.3f}")
        print(f"    平均:   {sum(lats) / len(lats):.3f}")
        print(f"    P50:    {lats[len(lats) // 2]:.3f}")
        print(f"    P95:    {lats[int(len(lats) * 0.95)]:.3f}")
        print(f"    P99:    {lats[int(len(lats) * 0.99)]:.3f}")
        print(f"\n  输出 tokens:")
        print(f"    总计:   {sum(tokens)}")
        print(f"    平均:   {sum(tokens) / len(tokens):.1f}")
        print(f"  吞吐量:       {len(ok_results) / total_time:.1f} req/s")
        print(f"  Token 吞吐:   {sum(tokens) / total_time:.1f} tokens/s")

    if fail_results:
        print(f"\n  失败请求示例:")
        for r in fail_results[:5]:
            print(f"    #{r.request_id}: status={r.status}, error={r.error}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="向 vLLM 服务批量发送请求，配合调度可视化工具使用",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 发送 512 条请求，并发 64
  python tools/sched_visualizer/send_requests.py -K 512 -c 64

  # 混合长短 prompt
  python tools/sched_visualizer/send_requests.py --prompt-mode mixed -K 200

  # 低并发 + 间隔发送，观察调度行为
  python tools/sched_visualizer/send_requests.py -K 50 -c 4 --delay 200
        """,
    )
    parser.add_argument(
        "-K", "--num-requests",
        type=int,
        default=512,
        help="发送的总请求数 (default: 512)",
    )
    parser.add_argument(
        "-c", "--concurrency",
        type=int,
        default=64,
        help="最大并发请求数 (default: 64)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="vLLM 服务地址 (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="模型名称, 需要和 vLLM 启动的模型一致 (default: Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--prompt-mode",
        type=str,
        choices=["short", "medium", "long", "mixed", "sequential"],
        default="mixed",
        help="Prompt 模式: short/medium/long/mixed/sequential (default: mixed)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="每个请求的最大输出 token 数 (default: 128)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度 (default: 0.7)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0,
        help="请求间的平均发送间隔(ms), 0 表示尽快发送 (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (default: 42)",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    print("=" * 60)
    print("  vLLM 调度可视化 — 请求发送工具")
    print("=" * 60)
    print(f"  目标服务:   {args.url}")
    print(f"  模型:       {args.model}")
    print(f"  请求数:     {args.num_requests}")
    print(f"  并发:       {args.concurrency}")
    print(f"  Prompt 模式: {args.prompt_mode}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  发送间隔:   {args.delay}ms")
    print("=" * 60)

    t_start = time.perf_counter()
    results = asyncio.run(
        send_requests_batch(
            url=args.url,
            model=args.model,
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            prompt_mode=args.prompt_mode,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            delay_ms=args.delay,
        )
    )
    t_total = time.perf_counter() - t_start

    print_summary(results, t_total)


if __name__ == "__main__":
    main()
