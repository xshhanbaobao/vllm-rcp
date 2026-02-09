#!/usr/bin/env bash
# =================================================================
# 高压测试脚本 — 让 KV Cache 使用率飙升，触发多个 Wave
#
# 原理:
#   - 将 VLLM_CPU_KVCACHE_SPACE 设置为极小值 (1 GiB，该参数只接受整数)
#   - 发送大量长输出请求，使 KV Cache 快速饱和
#   - 观察调度器抢占（preemption）和 Wave 切换
#
# 用法:
#   1. 终端 1: 启动 vLLM 服务
#        bash tools/sched_visualizer/stress_test.sh start-server
#
#   2. 终端 2 (可选): 启动可视化服务
#        python -m tools.sched_visualizer --port 8899
#
#   3. 终端 3: 发压
#        bash tools/sched_visualizer/stress_test.sh fire
#
# 全自动(启动后台 vLLM + 发压):
#        bash tools/sched_visualizer/stress_test.sh auto
# =================================================================

set -euo pipefail

# ------- 可调参数 -------
MODEL="${MODEL:-/home/xiaosh/.cache/modelscope/hub/models/qwen/qwen2-0.5b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
KV_SPACE="${KV_SPACE:-1}"               # GiB (整数!) — 最小 1，越小越容易撑满
CONCURRENCY="${CONCURRENCY:-150}"         # 并发请求数
TOTAL_REQUESTS="${TOTAL_REQUESTS:-16384}"  # 总请求数
MAX_TOKENS="${MAX_TOKENS:-512}"          # 每请求最大输出 token
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"   # 模型最大上下文长度
PYTHON="${PYTHON:-/home/xiaosh/miniconda3/envs/vllm-cpu/bin/python}"
# 注意: {rank} 不能直接写在 ${VAR:-default} 里, 否则 } 会被 bash 提前匹配
_DEFAULT_TRACE="/tmp/vllm_sched_trace_dp{rank}.jsonl"
TRACE_PATH="${TRACE_PATH:-$_DEFAULT_TRACE}"

# ------- 长 prompt 列表 — 占用更多 KV Cache -------
PROMPTS=(
  "请详细解释量子计算机的工作原理，包括量子比特、量子门和量子纠缠的概念，以及它与经典计算机的区别。"
  "Write a comprehensive essay on the history of artificial intelligence, from its early beginnings in the 1950s to the recent breakthroughs in large language models."
  "请用 Python 编写一个完整的 Web 爬虫框架，支持 URL 队列、并发抓取、去重、重试和存储，并给出详细代码和解释。"
  "Explain the theory of general relativity in detail, including the concepts of spacetime curvature, geodesics, and gravitational waves, with mathematical formulations."
  "请分析全球气候变化的主要原因、影响和可能的解决方案，包括碳排放、可再生能源和国际合作等方面。"
  "Design a complete microservices architecture for a social media platform including user service, post service, feed aggregation, real-time notifications, and message queue integration."
  "请讲述中国古代丝绸之路的历史，包括陆上丝绸之路和海上丝绸之路，以及它们对东西方贸易和文化交流的影响。"
  "Implement a B+ tree data structure in C++ with insert, delete, search, and range query operations, explaining the algorithmic complexity of each."
  "请从哲学角度讨论意识的本质，包括物质主义、二元论和功能主义的观点，以及人工智能是否可能拥有意识。"
  "Write a detailed guide on building a distributed database system from scratch, covering consensus protocols, replication strategies, and partition tolerance."
)

info()  { echo -e "\033[1;36m[INFO]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m $*"; }
error() { echo -e "\033[1;31m[ERROR]\033[0m $*"; exit 1; }

# ==========================
# start-server
# ==========================
start_server() {
    info "清理旧的 trace 文件..."
    rm -f /tmp/vllm_sched_trace_dp*.jsonl

    info "启动 vLLM (KV Cache = ${KV_SPACE} GiB, model = ${MODEL})..."
    VLLM_CPU_KVCACHE_SPACE="${KV_SPACE}" \
    VLLM_SCHED_TRACE_PATH="${TRACE_PATH}" \
    ${PYTHON} -m vllm.entrypoints.openai.api_server \
        --model "${MODEL}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --dtype float32 \
        --max-model-len "${MAX_MODEL_LEN}" \
        --disable-log-requests \
        "$@"
}

# ==========================
# fire — 发送高压请求
# ==========================
fire_requests() {
    info "等待 vLLM 服务就绪 (${HOST}:${PORT}) ..."
    for i in $(seq 1 60); do
        if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
            info "vLLM 服务已就绪!"
            break
        fi
        sleep 2
        if [ "$i" -eq 60 ]; then
            error "等待 vLLM 超时 (120s)"
        fi
    done

    info "发送 ${TOTAL_REQUESTS} 个请求 (并发=${CONCURRENCY}, max_tokens=${MAX_TOKENS})..."

    local pids=()
    local sent=0
    local active=0

    for i in $(seq 1 "${TOTAL_REQUESTS}"); do
        # 从 PROMPTS 中循环选取
        local idx=$(( (i - 1) % ${#PROMPTS[@]} ))
        local prompt="${PROMPTS[$idx]}"

        # 在后台发送请求
        (
            curl -sf "http://${HOST}:${PORT}/v1/completions" \
                -H "Content-Type: application/json" \
                -d "{
                    \"model\": \"${MODEL}\",
                    \"prompt\": \"${prompt}\",
                    \"max_tokens\": ${MAX_TOKENS},
                    \"temperature\": 0.8
                }" -o /dev/null 2>&1
        ) &
        pids+=($!)
        sent=$((sent + 1))
        active=$((active + 1))

        # 控制并发
        if [ "$active" -ge "$CONCURRENCY" ]; then
            # 等待任一子进程完成
            wait -n 2>/dev/null || true
            active=$((active - 1))
        fi

        # 进度
        if [ $((sent % 10)) -eq 0 ]; then
            info "已发送 ${sent}/${TOTAL_REQUESTS}..."
        fi
    done

    info "所有请求已发送，等待剩余响应..."
    wait
    info "完成! 共发送 ${TOTAL_REQUESTS} 个请求。"
}

# ==========================
# auto — 后台启动 server + fire
# ==========================
auto_mode() {
    info "自动模式: 1) 后台启动 vLLM   2) 发压"

    start_server &
    local server_pid=$!
    info "vLLM 服务 PID: ${server_pid}"

    # 等待服务就绪然后发压
    fire_requests

    info "发压完成，vLLM 仍在后台运行 (PID: ${server_pid})"
    info "按 Ctrl+C 停止 vLLM 服务"
    wait "${server_pid}"
}

# ==========================
# main
# ==========================
case "${1:-help}" in
    start-server|server)
        shift
        start_server "$@"
        ;;
    fire|send)
        fire_requests
        ;;
    auto)
        auto_mode
        ;;
    *)
        cat <<'EOF'
用法:
    bash stress_test.sh start-server   # 启动低 KV Cache 的 vLLM 服务
    bash stress_test.sh fire           # 发送高压请求
    bash stress_test.sh auto           # 自动: 后台启 server + 发压

环境变量:
    MODEL           模型路径               (默认: qwen2-0.5b)
    KV_SPACE        KV Cache 大小 (GiB)    (默认: 1, 必须为整数)
    CONCURRENCY     并发数                 (默认: 30)
    TOTAL_REQUESTS  总请求数               (默认: 150)
    MAX_TOKENS      每请求最大输出 token   (默认: 512)
    MAX_MODEL_LEN   模型最大上下文长度     (默认: 2048)
    HOST / PORT     vLLM 地址              (默认: 127.0.0.1:8000)
EOF
        ;;
esac
