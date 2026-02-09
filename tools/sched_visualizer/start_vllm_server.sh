#!/bin/bash
# ============================================================================
# vLLM 调度可视化测试 —— 启动 vLLM 在线推理服务
# ============================================================================
#
# 用法:
#   bash tools/sched_visualizer/start_vllm_server.sh [model] [extra_args...]
#
# 示例:
#   # 单机单卡（默认）
#   bash tools/sched_visualizer/start_vllm_server.sh
#
#   # 指定模型
#   bash tools/sched_visualizer/start_vllm_server.sh Qwen/Qwen2.5-1.5B-Instruct
#
#   # 单机多卡，2 卡张量并行
#   bash tools/sched_visualizer/start_vllm_server.sh Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 2
#
#   # 单机多卡，2 路数据并行
#   bash tools/sched_visualizer/start_vllm_server.sh Qwen/Qwen2.5-1.5B-Instruct --data-parallel-size 2
#
# ============================================================================

set -euo pipefail

# ---- 默认参数 ----
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
shift 2>/dev/null || true  # 移除第一个位置参数, 剩余的当作额外参数

PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

# ---- Trace 路径 ----
# {rank} 会被 sched_tracer 自动替换为实际的 data_parallel_rank
# 单卡时只会生成 dp0 一个文件
TRACE_DIR="${VLLM_TRACE_DIR:-/tmp}"
export VLLM_SCHED_TRACE_PATH="${TRACE_DIR}/vllm_sched_trace_dp{rank}.jsonl"

echo "=============================================="
echo "  vLLM Scheduler Trace — 在线推理服务"
echo "=============================================="
echo "  模型:        ${MODEL}"
echo "  端口:        ${PORT}"
echo "  Trace 路径:  ${VLLM_SCHED_TRACE_PATH}"
echo "  额外参数:    $@"
echo "=============================================="

# 清理旧的 trace 文件（可选，避免旧数据干扰）
echo "[INFO] 清理旧 trace 文件: ${TRACE_DIR}/vllm_sched_trace_dp*.jsonl"
rm -f "${TRACE_DIR}"/vllm_sched_trace_dp*.jsonl

# ---- 启动 vLLM ----
# 使用 OpenAI-compatible API server
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len 2048 \
    --max-num-seqs 256 \
    --disable-log-requests \
    "$@"
