# RCP 部署测试指南

> 返回 [主文档](./rcp_design_main.md)

> 参数详细定义请参考 [RCP 配置模块](./rcp_config.md)

## 12.1 命令行参数

```bash
# 启用 RCP
--enable-rcp

# 每个 DP 每 step 调度执行的 rcp_size>1 请求数上限（Padding 目标值）
--max-rcp-reqs 8

# RCP 调度策略: dynamic | static
--rcp-schedule-policy dynamic

# KV Cache 使用量同步周期
--rcp-kv-cache-sync-interval 32

# 序列长度升级阈值
--rcp-upgrade-seq-len-thresholds 1024,2048,4096

# KV Cache 搬移模式: serial | parallel
--rcp-migration-mode serial

# KV Cache 搬移时每批传输的层数（默认 1，逐层传输）
--rcp-migration-layers-per-batch 1
```

## 12.2 对比实验配置

### 实验方案

| 方案 | 配置 | 说明 |
|------|------|------|
| (1) Baseline | DP2×TP8×EP16, 无 DCP, 无 RCP | 纯 DP 基线 |
| (2) Static DCP | DP2×TP8×EP16, DCP=4, 无 RCP | vLLM 原生静态 DCP |
| (3) Static RCP | DP2×TP8×EP16, 无 DCP, RCP static, max_rcp_reqs=8 | RCP 静态基线 |
| (4) Dynamic RCP | DP2×TP8×EP16, 无 DCP, RCP dynamic, max_rcp_reqs=8 | RCP 动态（推荐） |

### 实验脚本

```bash
#!/bin/bash
# rcp_benchmark.sh - RCP 对比实验一键启动脚本

MODEL_PATH="your_model_path"
DATASET="your_dataset"
BATCH_SIZE=1024
MAX_SEQ_LEN=131072
NUM_PROMPTS=1024
COMMON_ARGS="
    --model $MODEL_PATH
    --max-model-len $MAX_SEQ_LEN
    --max-num-seqs $BATCH_SIZE
    --num-prompts $NUM_PROMPTS
    --tensor-parallel-size 8
    --data-parallel-size 2
    --expert-parallel-size 16
    --trust-remote-code
"

echo "===== 方案(1): Baseline (DP2×TP8×EP16, 无DCP, 无RCP) ====="
python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    2>&1 | tee results_baseline.log

echo "===== 方案(2): Static DCP (DP2×TP8×EP16, DCP=4) ====="
python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --decode-context-parallel-size 4 \
    2>&1 | tee results_dcp4.log

echo "===== 方案(3): Static RCP (DP2×TP8×EP16, RCP static) ====="
python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --enable-rcp \
    --max-rcp-reqs 8 \
    --rcp-schedule-policy static \
    2>&1 | tee results_rcp_static.log

echo "===== 方案(4): Dynamic RCP (DP2×TP8×EP16, RCP dynamic) ====="
python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --enable-rcp \
    --max-rcp-reqs 8 \
    --rcp-schedule-policy dynamic \
    --rcp-kv-cache-sync-interval 32 \
    --rcp-upgrade-seq-len-thresholds 1024,2048,4096 \
    --rcp-migration-mode serial \
    2>&1 | tee results_rcp_dynamic.log

echo "===== 实验完成，结果保存在 results_*.log ====="
```

## 12.3 预期收益分析

### 方案(1) Baseline：DP2×TP8×EP16, 无 DCP, 无 RCP

- **优势**：实现最简单，无额外通信开销
- **劣势**：长序列 KV Cache 受限于单卡显存；DP 间负载不均时 GPU 空转严重
- **适用场景**：短序列为主，序列长度分布均匀

### 方案(2) Static DCP=4：DP2×TP8×EP16, DCP=4

- **优势**：长序列 KV Cache 分散到 4 张卡，缓解单卡显存压力
- **劣势**：DCP 在 TP 域内分片，不能跨 DP 借用空闲 GPU；所有序列（含短序列）都承担 4 路通信开销；无法解决 DP 间负载不均问题
- **预期收益**：长序列场景下相比 Baseline 有 20-40% 的显存节省，但短序列吞吐可能下降 10-20%

### 方案(3) Static RCP：DP2×TP8×EP16, RCP static

- **优势**：跨 DP 域分片，长序列可借用所有 DP 的 GPU；长序列从一开始就享受最大并行度
- **劣势**：所有 decode 请求都 rcp_size=max，短序列承担不必要的跨 DP 通信开销
- **预期收益**：长序列场景下相比 DCP 有更好的加速效果（跨 DP 借用 GPU），但混合负载下短序列性能损失约 15-25%

### 方案(4) Dynamic RCP（推荐）：DP2×TP8×EP16, RCP dynamic

- **优势**：短序列 rcp_size=1 零额外开销；长序列按需升级，自动适应负载变化；跨 DP 借用空闲 GPU，最大化资源利用率
- **劣势**：rcp_size 升级时有一次性 KV Cache 搬移开销；调度决策有信息延迟（定期同步）
- **预期收益**：
  - 相比 Baseline：长序列场景端到端吞吐提升 40-60%
  - 相比 Static DCP：混合负载下吞吐提升 20-30%（短序列无损 + 长序列跨 DP 加速）
  - 相比 Static RCP：混合负载下吞吐提升 15-25%（短序列无通信开销）
  - DP 间 GPU 空转率从约 50% 降低到 10% 以下
