# Rollout Context Parallelism (RCP) 设计文档

> 本文档为 RCP 精简主文档，仅包含设计目标、执行逻辑和修改原则。各模块的详细代码设计请参考对应子文档。

## 1. 问题背景

### 1.1 RL GRPO 训练的性能瓶颈

RL GRPO 强化学习流程包含推理（rollout）和训练（策略更新）两个阶段。推理阶段通常采用 vLLM 推理引擎，训练阶段采用 FSDP 或 Megatron 训练引擎。在长序列场景下，推理阶段耗时占比高达 90% 以上，成为端到端性能瓶颈。

### 1.2 RL 推理场景的核心瓶颈

典型配置：`batch_size=1024, seq_len=128K, DP2×TP8×EP16`

**瓶颈一：DP 间负载不均**
- DP0 的长尾序列未完成时，DP1 的 GPU 空转
- 造成约 50% 的算力资源浪费

**瓶颈二：DP 内 decode 尾部效率低**
- 80% 短序列完成后，剩余 20% 长序列独占 GPU
- batch 缩小，GPU 利用率骤降

### 1.3 现有 DCP 方案的局限

vLLM 原有的 Decode Context Parallelism (DCP) 采用静态配置：
- 所有序列使用相同的 `decode_context_parallel_size`，KV Cache 均匀分散到多个 GPU
- 短序列不需要多卡存储 KV Cache，却被迫占用多卡资源
- 短序列做 DCP 会引入不必要的跨卡通信（allgather Q + reduce_scatter），导致性能下降
- DCP 在 TP 域内分片，无法跨 DP 域借用空闲 GPU

## 2. RCP 核心思路概述

### 2.1 设计目标

让每条序列根据自身长度独立决定 KV Cache 分片范围，长序列自动利用更多 GPU（跨 DP 借用空闲 GPU），最大化整体吞吐。

### 2.2 核心思想

- **动态 per-request RCP size**：每个请求维护独立的 `rcp_size`，初始为 1，根据序列长度动态升级（×2 倍增）
- **跨 DP 域并行**：RCP 跨 DP 域工作，与 TP 正交。借用其他 DP 实例的空闲 GPU 来加速长序列的 FA 计算
- **仅作用于 FA 计算**：RCP 只在 attention 的 FlashAttention 计算入口生效，对 FA 前后的其他并行策略（TP/PP/EP）无影响
- **通信模式**：FA 计算前将 Q 按 `max_rcp_reqs` pad 后 allgather 到 RCP 域，FA 计算后 reduce_scatter（GPU）或 all_to_all_single（NPU）结果回本 DP 域
- **KV Cache 跨 DP 分布式存储**：长序列的 KV Cache 分散到多个 DP 域的 GPU 上，优化单卡显存

### 2.3 与现有 DCP 的关键区别

| 维度 | DCP（静态） | RCP（动态） |
|------|------------|------------|
| 分片域 | TP 域内 | 跨 DP 域 |
| 粒度 | 全局统一 size | per-request 独立 size |
| 短序列开销 | 所有序列承担通信开销 | 短序列 rcp_size=1，零额外开销 |
| 长序列加速 | 固定分片数 | 按需升级，最大可达 max_rcp_size 张卡 |
| KV Cache 搬移 | 无需搬移 | 升级时需搬移 |

### 2.4 并行策略兼容性

RCP 支持与 DP、TP、PP、EP 同时开启：
- 请求进入系统后分配到不同 DP 实例
- 每个 DP 实例执行正常的模型前向计算
- 仅在 attention 的 FA 计算部分，RCP 开始生效
- RCP 由当前 DP 借用其他 DP 的卡做分布式 FA 计算
- FA 计算完成后，结果汇总回本 DP 域，后续处理不变

## 3. 整体设计概述

### 3.1 核心功能模块

| 模块 | 文件 | 功能 |
|------|------|------|
| RCP 配置 | `rcp_config.py` | RCP 相关配置参数定义 |
| RCP 调度器 | `rcp_scheduler.py` | per-request rcp_size 决策，支持多种调度算法 |
| RCP 调度输出 | `rcp_output.py` | 携带 rcp_size 信息的调度输出 |
| KV Cache 搬移 | `rcp_kv_cache_migrator.py` | rcp_size 升级时的 KV Cache 跨 DP 搬移 |
| RCP Attention | `rcp_attention.py` | 混合 rcp_size 的 Padding + allgather Q + FA + reduce_scatter/all_to_all |
| RCP 通信 | `rcp_comm.py` | 跨 DP 域通信原语（allgather, reduce_scatter, all2all） |
| RCP Worker | `rcp_worker.py` | 协调 KV Cache 搬移与 forward 的串行/并行执行 |
### 3.2 整体执行流程

每个 Step 的执行流程：

1. **Scheduler.schedule()**
   - 原始调度逻辑：选择本轮执行的请求
   - RcpScheduler.schedule()：
     - 检查 KV Cache 同步周期（每 N step allgather 一次）
     - 对本 DP 所有 decode 请求做 rcp_size 决策（条件：仅 decode 请求、当前 DP 是 KV Cache 使用量最大的、序列长度超过阈值）
     - 输出 RcpSchedulerOutput（含每个请求的 rcp_size）

2. **KV Cache 搬移**（如有升级请求）
   - 串行模式：搬移完成后再 forward
   - 并行模式：搬移与 forward 在不同 stream 并行（搬移中的请求不参与本轮 forward）

3. **Forward 执行**
   - 模型前向计算（非 attention 部分，正常执行）
   - Attention FA 计算（RCP 生效）：
     - Padding Q_dist 到 max_rcp_reqs（处理各 DP 的 B_dist 不等）
     - AllGather Q：按最大 rcp_size 广播 Q 到 RCP 域
     - FA var_len：所有不同 rcp_size 的请求合并计算
     - ReduceScatter（GPU）/ All2All（NPU）：汇总结果回本 DP 域

## 4. RCP 配置模块

定义 RCP 特性的所有可配置参数，支持通过引擎参数或配置文件设置。

> 详细代码设计请参考 [RCP 配置模块](./rcp_config.md)

## 5. RCP 调度器模块

为每个 decode 请求决策 `rcp_size`，支持可插拔的调度算法（动态策略 / 静态策略）。

调度条件：
- 仅对 decode 阶段的请求生效
- 当前 DP 是所有 DP 中 KV Cache 使用量最大的
- 序列长度超过配置的阈值

调度逻辑：
- 每 N 个 step 通过 allgather 同步各 DP 的 KV Cache 使用量
- 动态策略根据 KV Cache 使用率自动决定升级
- 静态策略根据序列长度阈值直接决定
- rcp_size 只升不降，按 ×2 倍增

调度输出（RcpSchedulerOutput）包含所有请求的当前 rcp_size 和本轮需要升级的请求列表。

> 详细代码设计请参考 [RCP 调度器模块](./rcp_scheduler.md)
## 6. KV Cache 管理模块

当请求的 `rcp_size` 升级时，将其 KV Cache 从当前 DP 搬移（分片）到目标 DP 域的 GPU 上。

搬移流程：
- 接收调度器的升级决策，生成 MigrationPlan
- 按 block 粒度执行 P2P 传输（send/recv）
- 支持批量多层传输，减少通信次数
- 跨 Rank 协调协议确保收发双方同步

通信原语（RcpCommunicator）：
- 封装跨 DP 域的 allgather、reduce_scatter、all_to_all 操作
- 基于专用 RCP 通信域（size = max_rcp_size）

Worker 协调（RcpWorkerCoordinator）：
- 协调 KV Cache 搬移与 forward 执行的时序
- 串行模式：搬移完成后执行 forward
- 并行模式：搬移使用独立 CUDA stream，与 forward 并行执行

> 详细代码设计请参考 [KV Cache 管理模块](./rcp_kv_cache_management.md)

## 7. RCP Attention 模块

在 FA 计算入口处，处理混合 `rcp_size` 的请求，统一执行 allgather Q + FA + reduce_scatter。完全参照现有 DCP 特性的 allgather + reduce_scatter 通信模式。

通信域：由于 `max_rcp_size` 不绑定 `dp_size`（可独立配置），需要创建专用通信域，所有不同 `rcp_size` 的请求共享同一通信域。

核心执行流程（7 步）：
1. 构建 Q_dist（仅 rcp_size > 1 的请求参与通信）
2. Padding Q_dist 到 max_rcp_reqs（对齐各 DP 的 batch 数量）
3. AllGather Q（广播到 RCP 域所有 rank）
4. 构建 FA 输入（合并 rcp_size=1 的本地请求和 allgather 后的分布式请求）
5. FA var_len 计算
6. ReduceScatter（GPU）/ All2All（NPU）汇总结果
7. Unpadding 恢复原始 batch 维度

混合 rcp_size 正确性保证：rcp_size=1 的请求在非 owner rank 上 KV 长度为 0，FA 输出为零向量，reduce_scatter 后不影响最终结果。

NPU 端适配差异：通信后端（HCCL）、Attention Kernel（npu_fused_infer_attention_score）、LSE 合并方式（npu_attention_update）、Batch Masking、MLA 模型适配。

> 详细代码设计请参考 [RCP Attention 模块](./rcp_attention.md)

## 8. 对原有代码的最小化修改

### 8.1 修改原则

- 新增功能以独立文件呈现
- 对原有文件的修改限于必要的 hook 点
- 通过配置开关控制，`enable_rcp=False` 时零影响

### 8.2 需要修改的 vLLM 原有文件

| 文件 | 修改内容 |
|------|---------|
| `vllm/v1/core/sched/scheduler.py` | 在 `schedule()` 末尾调用 `RcpScheduler.schedule()`（约 5 行） |
| `vllm/v1/worker/gpu_model_runner.py` | 在 attention forward 入口处插入 RCP 分支（约 10 行） |
| `vllm/config/parallel.py` | 新增 `RcpConfig` 引用（约 3 行） |
| `vllm/engine/arg_utils.py` | 新增 RCP 相关命令行参数（约 15 行） |
| `vllm/distributed/parallel_state.py` | 新增 `init_rcp_group()` 和 `get_rcp_group()` 函数（约 20 行） |

### 8.3 vllm-ascend 修改原则

- 仅新增文件，不修改现有文件（除必要的注册 hook）
- 通过 vLLM 的 platform 抽象层自动选择 GPU/NPU 实现
- 复用 vllm-ascend 现有的 HCCL 通信基础设施

### 8.4 vllm-ascend 需要修改的现有文件

| 文件 | 修改内容 |
|------|---------|
| `vllm_ascend/attention/attention_v1.py` | 在 decode forward 入口添加 RCP 分支判断（约 5 行） |
| `vllm_ascend/attention/mla_v1.py` | MLA 版本的 RCP 分支（约 5 行） |
| `vllm_ascend/distributed/parallel_state.py` | 在 `init_ascend_model_parallel()` 中添加 RCP group 初始化（约 10 行） |

## 9. 用户配置与部署测试

> 详细的命令行参数、对比实验配置和预期收益分析请参考 [部署测试指南](./rcp_deployment_testing.md)

## 附录

> 数学推导（Online Softmax 分布式合并公式）、GPU/NPU DCP 后处理流程对比、RCP 通信方案选型请参考 [附录](./rcp_appendix.md)
