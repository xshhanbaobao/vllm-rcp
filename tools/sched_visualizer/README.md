# 灵视 — vLLM 实时调度可视化引擎

灵视是一个零侵入的 vLLM 调度器可视化工具，通过 monkey-patching 采集调度事件，实时展示请求调度时间线、KV Cache 使用率、引擎配置等信息。

## 架构概览

```
┌──────────────────┐     JSONL trace file      ┌──────────────────┐    WebSocket    ┌──────────────┐
│  vLLM 推理服务    │  ──────────────────────►  │  可视化 Web 服务  │  ────────────► │  浏览器前端   │
│  (sched_tracer)  │   /tmp/vllm_sched_trace   │  (server.py)     │    :8899       │  (index.html) │
└──────────────────┘   _dp{rank}.jsonl          └──────────────────┘                └──────────────┘
```

**核心组件：**

| 组件 | 文件 | 说明 |
|------|------|------|
| 调度追踪器 | `vllm/logging_utils/sched_tracer.py` | Monkey-patch Scheduler，输出 JSONL 事件 |
| 自动安装钩子 | `vllm/logging_utils/sched_tracer_hook.py` | EngineCore 初始化时自动安装 tracer |
| 可视化服务 | `tools/sched_visualizer/server.py` | aiohttp WebSocket 服务，轮询 trace 文件 |
| 前端页面 | `tools/sched_visualizer/index.html` | Canvas 实时渲染调度时间线 + KV Cache 图 |
| 压测脚本 | `tools/sched_visualizer/stress_test.sh` | 一键启动推理服务 + 发压测试 |

## 前提条件

```bash
# 确保已安装 vLLM
pip install -e .

# 安装可视化服务依赖
pip install aiohttp
```

## 环境变量

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `VLLM_SCHED_TRACE_PATH` | trace 文件路径模板，`{rank}` 会被替换为 DP rank | 无（不设则不启用追踪） |
| `VLLM_CPU_KVCACHE_SPACE` | CPU 后端 KV Cache 大小（GiB，整数） | 由 vLLM 决定 |

---

## 一、单机单卡部署（最常见场景）

适用场景：单台机器，单 GPU（或 CPU 后端），DP=1, TP=1, PP=1。

### 步骤 1：启动 vLLM 推理服务

```bash
# 设置 trace 路径以启用调度追踪
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model <模型路径或名称> \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 2048
```

**GPU 示例：**
```bash
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype auto \
    --max-model-len 4096
```

**CPU 示例：**
```bash
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
VLLM_CPU_KVCACHE_SPACE=1 \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-0.5B \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype float32 \
    --max-model-len 2048
```

### 步骤 2：启动可视化服务

另开一个终端：

```bash
python -m tools.sched_visualizer --port 8899
```

打开浏览器访问 `http://localhost:8899`。

### 步骤 3：发送请求

再开一个终端，发送请求触发调度：

**单个请求：**
```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2-0.5B",
        "prompt": "请解释什么是深度学习",
        "max_tokens": 256
    }'
```

**批量压测（使用自带脚本）：**
```bash
# 直接发压（需要先手动启动推理服务）
bash tools/sched_visualizer/stress_test.sh fire

# 或者可以通过环境变量控制参数
CONCURRENCY=50 TOTAL_REQUESTS=500 MAX_TOKENS=256 \
    bash tools/sched_visualizer/stress_test.sh fire
```

**一键自动模式（自动启动 CPU 推理服务 + 发压，适合快速体验）：**
```bash
bash tools/sched_visualizer/stress_test.sh auto
```

---

## 二、单机多卡部署（TP 并行 / DP 并行）

### 场景 A：Tensor Parallel（TP）

TP 模式下只有一个调度器实例，trace 文件只有一个，部署方式与单卡完全相同。

```bash
# 步骤 1：启动 TP=2 的推理服务
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --max-model-len 4096

# 步骤 2：启动可视化服务（与单卡完全相同）
python -m tools.sched_visualizer --port 8899

# 步骤 3：发送请求
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2-7B", "prompt": "Hello", "max_tokens": 128}'
```

### 场景 B：Data Parallel（DP）

DP 模式下每个 rank 有独立的调度器，会生成多个 trace 文件（`dp0.jsonl`, `dp1.jsonl`, ...）。可视化服务需要指定 `--dp-size` 参数。

```bash
# 步骤 1：启动 DP=2 的推理服务
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-7B \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 2 \
    --max-model-len 4096

# 步骤 2：启动可视化服务（指定 DP 大小）
python -m tools.sched_visualizer \
    --dp-size 2 \
    --trace-path "/tmp/vllm_sched_trace_dp{rank}.jsonl" \
    --port 8899

# 步骤 3：发送请求（同上）
CONCURRENCY=100 TOTAL_REQUESTS=1000 \
    bash tools/sched_visualizer/stress_test.sh fire
```

### 场景 C：DP + TP 混合

```bash
# 步骤 1：DP=2, TP=2，共用 4 卡
VLLM_SCHED_TRACE_PATH="/tmp/vllm_sched_trace_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-72B \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 2 \
    --tensor-parallel-size 2 \
    --max-model-len 8192

# 步骤 2：可视化服务（DP=2 即可，TP 对 trace 透明）
python -m tools.sched_visualizer --dp-size 2 --port 8899
```

---

## 三、多机多卡部署

多机部署时，每台机器运行 vLLM worker。trace 文件默认写到各自机器的本地磁盘。可视化服务需要能访问所有 trace 文件。

### 方案 A：共用 NFS / 共享存储（推荐）

所有节点将 trace 写到同一个共享目录，可视化服务在任一节点运行。

```bash
# === 主节点（head node）===

# 步骤 1：启动分布式推理服务
# trace 写到共享目录
VLLM_SCHED_TRACE_PATH="/shared/nfs/vllm_trace/sched_dp{rank}.jsonl" \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-72B \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 2 \
    --max-model-len 8192

# 步骤 2：在主节点启动可视化服务
python -m tools.sched_visualizer \
    --trace-path "/shared/nfs/vllm_trace/sched_dp{rank}.jsonl" \
    --port 8899

# 步骤 3：浏览器访问主节点 http://<head-node-ip>:8899
```

### 方案 B：将远程 trace 文件同步到本地

如果没有共享存储，可以用 rsync 或 sshfs 将远程 trace 文件同步到运行可视化服务的节点。

```bash
# 在可视化服务节点上，持续同步远程 trace 文件
watch -n 1 'rsync -az worker-node:/tmp/vllm_sched_trace_dp*.jsonl /tmp/'

# 然后正常启动可视化服务
python -m tools.sched_visualizer --dp-size 2 --port 8899
```

或使用 sshfs 直接挂载：

```bash
# 挂载远程目录
sshfs worker-node:/tmp /mnt/remote-tmp

# 启动可视化服务，同时读取本地和远程 trace
python -m tools.sched_visualizer \
    --trace-path "/tmp/vllm_sched_trace_dp{rank}.jsonl" \
    --dp-size 2 \
    --port 8899
```

### 方案 C：DP 跨机（每机一个 DP rank）

```bash
# === 节点 1 (DP rank 0, TP=4) ===
VLLM_SCHED_TRACE_PATH="/shared/traces/sched_dp{rank}.jsonl" \
torchrun --nnodes=2 --node-rank=0 --master-addr=<head-ip> --master-port=29500 \
    -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-72B \
    --data-parallel-size 2 \
    --tensor-parallel-size 4

# === 节点 2 (DP rank 1, TP=4) ===
VLLM_SCHED_TRACE_PATH="/shared/traces/sched_dp{rank}.jsonl" \
torchrun --nnodes=2 --node-rank=1 --master-addr=<head-ip> --master-port=29500 \
    -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2-72B \
    --data-parallel-size 2 \
    --tensor-parallel-size 4

# === 在任意节点启动可视化 ===
python -m tools.sched_visualizer \
    --trace-path "/shared/traces/sched_dp{rank}.jsonl" \
    --dp-size 2 \
    --port 8899
```

---

## 可视化服务参数

```bash
python -m tools.sched_visualizer [OPTIONS]
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--trace-path` | Trace 文件路径模板，`{rank}` 为 DP rank 占位符 | `/tmp/vllm_sched_trace_dp{rank}.jsonl` |
| `--dp-size` | Data Parallel rank 数量 | `1` |
| `--port` | Web 服务端口 | `8899` |
| `--poll-interval` | 轮询 trace 文件间隔（秒） | `0.5` |

## 压测脚本参数

```bash
bash tools/sched_visualizer/stress_test.sh <start-server|fire|auto>
```

通过环境变量配置：

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `MODEL` | 模型路径 | `qwen2-0.5b` |
| `HOST` / `PORT` | vLLM 服务地址 | `127.0.0.1:8000` |
| `KV_SPACE` | KV Cache 大小（GiB，整数） | `1` |
| `CONCURRENCY` | 并发请求数 | `150` |
| `TOTAL_REQUESTS` | 总请求数 | `16384` |
| `MAX_TOKENS` | 每请求最大输出 token | `512` |
| `MAX_MODEL_LEN` | 模型最大上下文长度 | `2048` |

## 页面功能说明

### 操作方式

| 操作 | 功能 |
|------|------|
| **鼠标悬停** | 查看请求详情 tooltip |
| **点击请求行** | 打开详情弹窗（含生命周期图、阶段统计） |
| **鼠标拖拽** | 左右拖拽平移时间轴 |
| **Ctrl + 滚轮** | 缩放时间窗口（以鼠标位置为中心） |
| **十字准线** | 两图联动，KV 图上显示使用率数值 |

### 按钮功能

| 按钮 | 功能 |
|------|------|
| **全局重置** | 自动调整时间窗口覆盖所有请求，恢复实时滚动 |
| **重置并暂停** | 冻结画面在当前数据全局视图；再次点击恢复实时 |
| **暂停 / 恢复** | 暂停/恢复画面刷新（数据仍在后台接收） |
| **📥 下载日志** | 下载当前 trace JSONL 文件 |
| **📂 加载日志** | 加载历史 trace 文件进行离线分析 |

### 回放模式

加载日志文件后自动进入回放模式：

1. 默认显示完整数据概览
2. 点击 **▶ 播放** 按时间顺序模拟实时回放
3. 使用 **1x / 2x / 5x / 10x / 50x / 100x** 调节回放速度
4. 拖动**进度条**跳转到任意时刻
5. 点击 **✕ 退出回放** 返回实时模式

### 指标说明

| 指标 | 说明 |
|------|------|
| Scheduled | 当前 step 被调度的请求数 |
| Running | 正在执行的请求数 |
| Waiting | 等待队列中的请求数 |
| Done(EOS/Max-Len/Abort) | 按完成原因分类的计数 |
| TTFT | 平均首 token 时延 |
| TPOT | 平均每输出 token 时延 |
| Prompt Tput | Prompt 处理吞吐量（tok/s） |
| Gen Tput | 生成吞吐量（tok/s） |
| KV Usage | KV Cache 使用率 |
| Cache Hit | Prefix cache 命中率 |

### KV Cache 图

- **正常状态**：绿色线条（DP0）
- **过载状态**（≥ 98%）：红色线条 + 浅红色填充区域

### 引擎配置栏

自动显示从运行时 Scheduler 对象读取的实际生效配置，包括 DP/TP/PP、max-model-len、max-num-seqs、dtype 等。

## 故障排查

### 页面不显示数据

1. 检查 vLLM 启动时是否设置了 `VLLM_SCHED_TRACE_PATH` 环境变量
2. 检查 trace 文件是否正在写入：`tail -f /tmp/vllm_sched_trace_dp0.jsonl`
3. 确认可视化服务的 `--trace-path` 与 vLLM 的 `VLLM_SCHED_TRACE_PATH` 一致
4. 确认可视化服务的 `--dp-size` 与实际 DP 大小匹配

### 删除日志后重新发请求无数据

该问题已修复。tracer 会自动检测 trace 文件被删除（`st_nlink == 0`），并重新创建文件继续写入。无需重启推理服务。

### 多 DP 只看到部分数据

确保 `--dp-size` 设置正确。例如 DP=4 时：
```bash
python -m tools.sched_visualizer --dp-size 4 --port 8899
```
