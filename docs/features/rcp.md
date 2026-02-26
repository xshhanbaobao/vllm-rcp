# Rollout Context Parallelism (RCP)

RCP (Rollout Context Parallelism) is a decode-time context parallel mechanism that dynamically expands per-request parallel size (`rcp_size`) across data-parallel ranks for long-context requests.

## 1. 使用前提

- 仅支持 V1 worker/model runner 路径（`VLLM_USE_V2_MODEL_RUNNER=0`）。
- `--data-parallel-size` 必须大于 1。
- `--max-rcp-size` 必须是 2 的幂，且满足 `max_rcp_size <= data_parallel_size`。
- `data_parallel_size % max_rcp_size == 0`。
- 不能与 DCP 同时开启：`--decode-context-parallel-size` 必须为 1。

## 2. 关键参数

- `--enable-rcp`: 启用 RCP。
- `--max-rcp-size`: 请求允许升级到的最大 `rcp_size`。
- `--max-rcp-reqs`: 每个 DP rank 每步允许执行的 `rcp_size>1` 请求上限。
- `--rcp-schedule-policy {dynamic,static}`: 调度策略。
- `--rcp-kv-cache-sync-interval`: DP 间 KV usage 同步周期（step）。
- `--rcp-upgrade-seq-len-thresholds`: 升级阈值（CSV）。
- `--rcp-migration-mode {serial,parallel}`: 搬移串/并行模式。
- `--rcp-migration-layers-per-batch`: KV 搬移分批层数。

## 3. 启动示例

### 3.1 动态 RCP（推荐）

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/model \
  --tensor-parallel-size 8 \
  --data-parallel-size 2 \
  --decode-context-parallel-size 1 \
  --enable-rcp \
  --max-rcp-size 2 \
  --max-rcp-reqs 8 \
  --rcp-schedule-policy dynamic \
  --rcp-kv-cache-sync-interval 32 \
  --rcp-upgrade-seq-len-thresholds 1024,2048,4096 \
  --rcp-migration-mode serial \
  --rcp-migration-layers-per-batch 1
```

### 3.2 静态 RCP

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/model \
  --tensor-parallel-size 8 \
  --data-parallel-size 2 \
  --decode-context-parallel-size 1 \
  --enable-rcp \
  --max-rcp-size 2 \
  --max-rcp-reqs 8 \
  --rcp-schedule-policy static
```

## 4. 对比实验脚本

已提供一键脚本：

- `benchmarks/rcp/rcp_benchmark.sh`

运行：

```bash
cd vllm
MODEL=/path/to/model OUT_DIR=./rcp_results bash benchmarks/rcp/rcp_benchmark.sh
```

默认会依次跑：

1. Baseline（无 DCP / 无 RCP）
2. Static DCP
3. Static RCP
4. Dynamic RCP

结果会输出为：

- `${OUT_DIR}/*.json`（吞吐结果）
- `${OUT_DIR}/*.log`（完整日志）

## 5. NPU 使用说明

在 `vllm-ascend` 中，RCP 已接入 NPU attention 路径入口（`RcpAttentionNPU`），并复用现有稳定 decode 路径执行。部署时使用同一组 RCP 参数即可。

建议：

- 先用 `serial` 迁移模式验证功能正确性。
- 再切换 `parallel` 模式评估吞吐。
- 首次上板时保守设置 `max_rcp_size=2`、`max_rcp_reqs=4~8`。

## 6. 常见报错

- `RCP and DCP cannot be enabled together`:
  - 关闭 DCP（`--decode-context-parallel-size 1`）。
- `max_rcp_size must be a power of two`:
  - 将 `--max-rcp-size` 设为 1/2/4/8...。
- `data_parallel_size must be divisible by max_rcp_size`:
  - 调整 `dp_size` 或 `max_rcp_size` 使其整除。
