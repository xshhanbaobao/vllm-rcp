# Rollout Context Parallelism (RCP) 设计文档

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

## 3. 整体代码实现设计概述

### 3.1 核心模块总览

```
vllm/
├── vllm/v1/core/sched/
│   ├── rcp_scheduler.py          [新增] RCP 调度器
│   └── rcp_output.py             [新增] RCP 调度输出
├── vllm/v1/core/
│   └── rcp_kv_cache_migrator.py  [新增] KV Cache 搬移管理器
├── vllm/v1/attention/backends/
│   └── rcp_attention.py          [新增] RCP attention 计算封装
├── vllm/v1/worker/
│   └── rcp_worker.py             [新增] RCP worker 协调层
├── vllm/config/
│   └── rcp_config.py             [新增] RCP 配置定义
├── vllm/distributed/
│   └── rcp_comm.py               [新增] RCP 通信原语封装
└── scripts/
    └── rcp_benchmark.sh          [新增] 对比实验脚本

vllm-ascend/  (最小化修改)
└── vllm_ascend/attention/
    └── rcp_attention_npu.py      [新增] NPU 端 RCP attention 适配
```

### 3.2 核心功能模块

| 模块 | 文件 | 功能 |
|------|------|------|
| RCP 配置 | `rcp_config.py` | RCP 相关配置参数定义 |
| RCP 调度器 | `rcp_scheduler.py` | per-request rcp_size 决策，支持多种调度算法 |
| RCP 调度输出 | `rcp_output.py` | 携带 rcp_size 信息的调度输出 |
| KV Cache 搬移 | `rcp_kv_cache_migrator.py` | rcp_size 升级时的 KV Cache 跨 DP 搬移 |
| RCP Attention | `rcp_attention.py` | 混合 rcp_size 的 Padding + allgather Q + FA + reduce_scatter/all_to_all（GPU/NPU 双路径） |
| RCP 通信 | `rcp_comm.py` | 跨 DP 域通信原语（allgather, reduce_scatter, all2all） |
| RCP Worker | `rcp_worker.py` | 协调 KV Cache 搬移与 forward 的串行/并行执行 |

### 3.3 整体执行流程

```
┌─────────────────────────────────────────────────────────────────┐
│                        每个 Step 的执行流程                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Scheduler.schedule()                                        │
│     ├── 原始调度逻辑：选择本轮执行的请求                            │
│     └── RcpScheduler.schedule()                                 │
│         ├── 检查 KV Cache 同步周期（每 N step allgather 一次）      │
│         ├── 对本 DP 所有 decode 请求做 rcp_size 决策               │
│         │   ├── 条件1: 仅 decode 请求                             │
│         │   ├── 条件2: 当前 DP 是 KV Cache 使用量最大的             │
│         │   └── 条件3: 序列长度超过阈值                             │
│         └── 输出 RcpSchedulerOutput（含每个请求的 rcp_size）        │
│                                                                 │
│  2. KV Cache 搬移（如有升级请求）                                  │
│     ├── 串行模式：搬移完成后再 forward                              │
│     └── 并行模式：搬移与 forward 在不同 stream 并行                  │
│         （搬移中的请求不参与本轮 forward）                           │
│                                                                 │
│  3. Forward 执行                                                 │
│     ├── 模型前向计算（非 attention 部分，正常执行）                   │
│     └── Attention FA 计算（RCP 生效）                              │
│         ├── Padding Q_dist 到 max_rcp_reqs（处理各 DP 的 B_dist 不等）│
│         ├── AllGather Q：按最大 rcp_size 广播 Q 到 RCP 域           │
│         ├── FA var_len：所有不同 rcp_size 的请求合并计算             │
│         └── ReduceScatter（GPU）/ All2All（NPU）：汇总结果回本 DP 域│
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 4. RCP 配置模块设计

### 4.1 目标功能

定义 RCP 特性的所有可配置参数，支持通过引擎参数或配置文件设置。

### 4.2 文件：`vllm/config/rcp_config.py`

### 4.3 设计细节

```python
@dataclass
class RcpConfig:
    # 是否启用 RCP
    enable_rcp: bool = False

    # RCP 最大 size（独立配置，不绑定 dp_size，必须 <= dp_size 且为 2 的幂）
    # 例如 dp_size=4 时可配置 max_rcp_size=2，只借用 2 个 DP 的卡
    max_rcp_size: int = 1

    # RCP 调度算法: "dynamic"（默认动态算法）| "static"（基线静态算法）
    rcp_schedule_policy: str = "dynamic"

    # KV Cache 使用量同步周期（每隔多少 step 做一次 DP allgather）
    rcp_kv_cache_sync_interval: int = 32

    # 序列长度升级阈值数组，每超过一个阈值可升级一次 rcp_size
    # 例如 [1024, 2048, 4096] 表示：
    #   seq_len >= 1024 → 可升级到 rcp_size=2
    #   seq_len >= 2048 → 可升级到 rcp_size=4
    #   seq_len >= 4096 → 可升级到 rcp_size=8
    rcp_upgrade_seq_len_thresholds: list[int] = field(
        default_factory=lambda: [1024, 2048, 4096]
    )

    # KV Cache 搬移与 forward 的执行模式: "serial" | "parallel"
    rcp_migration_mode: str = "serial"

    # KV Cache 搬移时每批传输的层数，默认 1（逐层传输）
    # 增大此值可减少 P2P 通信轮次，但会增加临时 buffer 大小（线性关系）
    # Buffer 大小 = layers_per_batch × num_blocks × block_size × num_heads × head_dim × dtype × 2(KV)
    rcp_migration_layers_per_batch: int = 1

    # 每个 DP 每 step 调度执行的 rcp_size>1 请求数上限
    # 调度器在选择本轮执行请求时，保证 rcp_size>1 的请求数 ≤ max_rcp_reqs
    # 超出的请求留在 running 队列等待下一轮调度，不做降级处理
    # 请求的 rcp_size 升级不受此参数影响，该升级照常升级
    # AllGather Q 和 ReduceScatter 时 pad 到此值，保证各 DP 通信 tensor 等长
    max_rcp_reqs: int = 8
```

### 4.4 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/config/rcp_config.py` | RcpConfig 数据类定义 | ~30 行 |

### 4.5 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/config/parallel.py` | 新增 `RcpConfig` 引用，集成到 `ParallelConfig` | ~3 行 |
| `vllm/engine/arg_utils.py` | 新增 RCP 相关命令行参数（`--enable-rcp`, `--max-rcp-reqs` 等） | ~15 行 |

## 5. RCP 调度器模块设计

### 5.1 目标功能

为每个 decode 请求决策 `rcp_size`，支持可插拔的调度算法。

### 5.2 文件：`vllm/v1/core/sched/rcp_scheduler.py`

### 5.3 设计细节

#### 5.3.1 调度算法抽象基类

```python
class RcpSchedulePolicy(ABC):
    """RCP 调度策略抽象基类，支持不同的 rcp_size 决策算法"""

    @abstractmethod
    def decide_rcp_sizes(
        self,
        all_requests: list[Request],
        local_kv_usage: float,
        all_dp_kv_usages: list[float],
        dp_rank: int,
        dp_size: int,
        current_step: int,
    ) -> dict[str, int]:
        """返回 {request_id: new_rcp_size} 的映射"""
        ...
```

#### 5.3.2 动态 RCP 策略（默认算法）

```python
class DynamicRcpPolicy(RcpSchedulePolicy):
    """
    动态 RCP 策略：
    - 条件1: 仅针对 decode 请求
    - 条件2: 当前 DP 的 KV Cache 使用量是所有 DP 中最大的
    - 条件3: 序列长度（prefill+decode）超过阈值
    满足全部条件时，rcp_size *= 2
    """
```

**优势**：
- 短序列 rcp_size=1，无额外通信开销，性能无损
- 长序列按需升级，资源利用率最优
- 自动适应混合负载场景

**劣势**：
- 调度逻辑较复杂
- rcp_size 升级时需要 KV Cache 搬移，有一次性开销
- 决策依赖定期同步的 KV Cache 使用量信息，存在信息延迟

#### 5.3.3 静态 RCP 策略（基线算法）

```python
class StaticRcpPolicy(RcpSchedulePolicy):
    """
    静态 RCP 策略（基线对比）：
    所有 decode 请求一开始就设置 rcp_size = max_rcp_size
    """
```

**优势**：
- 实现简单，无需 KV Cache 搬移
- 长序列从一开始就享受最大并行度
- 无决策延迟

**劣势**：
- 短序列也承担跨 DP 通信开销（allgather Q + reduce_scatter），性能下降
- 所有请求的 KV Cache 都分散到所有 DP，显存利用效率低
- 在短序列为主的场景下，通信开销可能抵消并行收益

#### 5.3.4 RcpScheduler 主类

```python
class RcpScheduler:
    def __init__(self, rcp_config: RcpConfig, dp_rank: int, dp_size: int):
        self.config = rcp_config
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.step_counter = 0
        self.local_kv_usage = 0.0
        self.all_dp_kv_usages = [0.0] * dp_size
        # request_id -> current rcp_size
        self.request_rcp_sizes: dict[str, int] = {}
        # 根据配置选择策略
        self.policy = self._create_policy(rcp_config.rcp_schedule_policy)

    def schedule(
        self,
        all_requests: list[Request],
        local_kv_usage: float,
    ) -> RcpSchedulerOutput:
        """
        在原始 Scheduler.schedule() 之后调用。
        1. 定期同步 KV Cache 使用量（每 rcp_kv_cache_sync_interval 步）
        2. 对本 DP 所有 decode 请求做 rcp_size 决策（升级独立于调度约束）
        3. 选择本轮执行的请求，保证 rcp_size>1 的请求数 ≤ max_rcp_reqs
        4. 返回 RcpSchedulerOutput
        """
        self.step_counter += 1
        self.local_kv_usage = local_kv_usage

        # 定期 allgather KV Cache 使用量
        if self.step_counter % self.config.rcp_kv_cache_sync_interval == 0:
            self._sync_kv_usages()

        # 决策 rcp_size（升级决策独立于 max_rcp_reqs 约束）
        rcp_decisions = self.policy.decide_rcp_sizes(
            all_requests, local_kv_usage,
            self.all_dp_kv_usages, self.dp_rank,
            self.dp_size, self.step_counter,
        )

        # 识别需要升级的请求（升级照常进行，不受 max_rcp_reqs 限制）
        upgrade_requests = {}
        for req_id, new_size in rcp_decisions.items():
            old_size = self.request_rcp_sizes.get(req_id, 1)
            if new_size > old_size:
                upgrade_requests[req_id] = new_size
                self.request_rcp_sizes[req_id] = new_size

        # 调度约束：本轮执行的请求中 rcp_size>1 的数量 ≤ max_rcp_reqs
        # 超出的 rcp_size>1 请求留在 running 队列等待下一轮调度
        scheduled_rcp_sizes = self._apply_max_rcp_reqs_constraint(
            self.request_rcp_sizes, self.config.max_rcp_reqs
        )

        return RcpSchedulerOutput(
            request_rcp_sizes=scheduled_rcp_sizes,
            upgrade_requests=upgrade_requests,
        )
```

注意：每个 Scheduler 实例绑定在一个 DP rank 上（经代码确认，`Scheduler.__init__` 接收 `vllm_config`，其中包含当前进程的并行配置，scheduler 运行在对应的 DP 进程中）。

#### 5.3.5 与原生 Scheduler.schedule() 的集成方式

RcpScheduler 采用**全前置 hook + 轻量后置**的两阶段集成，对原生代码侵入约 18 行，RCP 关闭时零开销。

**集成位置**（`vllm/v1/core/sched/scheduler.py`）：

```python
def schedule(self) -> SchedulerOutput:
    # ===== RCP 前置 hook（running loop 之前） =====
    rcp_excluded_ids: set[str] = set()
    if self.rcp_scheduler is not None:
        rcp_excluded_ids = self.rcp_scheduler.pre_schedule(self.running)
        # pre_schedule 完成三件事：
        # 1. 排除搬移中的请求
        # 2. 做 rcp_size 升级决策，排除本轮新升级的请求（并行模式）
        # 3. 排除超出 max_rcp_reqs 的 rcp_size>1 请求

    # ----- 原生 running loop -----
    while req_index < len(self.running) and token_budget > 0:
        request = self.running[req_index]
        if request.request_id in rcp_excluded_ids:   # ~3 行新增
            req_index += 1
            continue
        ... # 原生逻辑完全不变

    # ----- 原生 waiting loop + 构建 SchedulerOutput -----
    ... # 完全不变
    scheduler_output = ...

    # ===== RCP 轻量后置（仅附加 rcp_output 到 SchedulerOutput） =====
    if self.rcp_scheduler is not None:
        scheduler_output.rcp_output = self.rcp_scheduler.build_rcp_output(
            scheduled_running_reqs)

    return scheduler_output
```

**设计要点**：
- 升级决策在 pre_schedule 中完成（前置），而非 post_schedule（后置），避免"先调度再排除"的资源浪费
- 被排除的请求不消耗 token budget 和 KV blocks
- 被排除的请求仍留在 running 队列（不 preempt），下一轮可重新参与调度
- RCP 关闭时 `self.rcp_scheduler is None`，所有 hook 点直接跳过

### 5.4 RcpScheduler.pre_schedule() 详细设计

```python
def pre_schedule(self, running_requests: list[Request]) -> set[str]:
    """
    在原生 running loop 之前调用。
    完成升级决策 + 计算排除集合，返回本轮应排除的请求 ID。
    """
    self.step_counter += 1
    excluded = set()

    # === 1. 排除搬移中的请求 ===
    excluded.update(self.migrating_request_ids)

    # === 2. rcp_size 升级决策 ===
    # 定期同步 KV Cache 使用量
    if self.step_counter % self.config.rcp_kv_cache_sync_interval == 0:
        self._sync_kv_usages()

    # 对非搬移中的 decode 请求做升级决策
    eligible_requests = [
        r for r in running_requests
        if r.request_id not in excluded
        and r.num_computed_tokens >= r.num_prompt_tokens  # decode 阶段
    ]

    rcp_decisions = self.policy.decide_rcp_sizes(
        eligible_requests, self.local_kv_usage,
        self.all_dp_kv_usages, self.dp_rank,
        self.dp_size, self.step_counter,
    )

    # 识别本轮新升级的请求
    self._current_step_upgrades = {}
    for req_id, new_size in rcp_decisions.items():
        old_size = self.request_rcp_sizes.get(req_id, 1)
        if new_size > old_size:
            self._current_step_upgrades[req_id] = new_size
            self.request_rcp_sizes[req_id] = new_size
            # 并行模式：新升级的请求本轮排除（需要搬移）
            # 串行模式：不排除（搬移在 forward 之前同步完成）
            if self.config.rcp_migration_mode == "parallel":
                excluded.add(req_id)
                self.migrating_request_ids.add(req_id)

    # === 3. 排除超出 max_rcp_reqs 的 rcp_size>1 请求 ===
    dist_requests = [
        r for r in running_requests
        if r.request_id not in excluded
        and self.request_rcp_sizes.get(r.request_id, 1) > 1
    ]
    if len(dist_requests) > self.config.max_rcp_reqs:
        # 保留序列最长的 max_rcp_reqs 个，排除其余
        dist_requests.sort(
            key=lambda r: r.num_computed_tokens, reverse=True)
        for r in dist_requests[self.config.max_rcp_reqs:]:
            excluded.add(r.request_id)

    return excluded
```

### 5.5 RcpScheduler.build_rcp_output()

```python
def build_rcp_output(
    self, scheduled_running_reqs: list[Request]
) -> RcpSchedulerOutput:
    """
    在 SchedulerOutput 构建之后调用。
    仅构建 RcpSchedulerOutput，不做任何决策（决策已在 pre_schedule 完成）。
    """
    return RcpSchedulerOutput(
        request_rcp_sizes={
            r.request_id: self.request_rcp_sizes.get(r.request_id, 1)
            for r in scheduled_running_reqs
        },
        upgrade_requests=self._current_step_upgrades,
    )
```

### 5.6 搬移状态跟踪（参考 KV Connector 模式）

参考 vLLM 现有的 `WAITING_FOR_REMOTE_KVS` 异步传输状态跟踪模式（`scheduler.py` line 423-435, 1180-1182），RCP 搬移采用相同的 Worker→Scheduler 反馈机制。

#### 串行模式

搬移在 forward 之前同步完成，无需跨 step 跟踪：

```
Step N: pre_schedule 决定升级 X → X 不排除（串行模式）→ 正常调度
        Worker: 同步搬移 X → forward（X 参与，使用新 rcp_size）
Step N+1: X 正常参与
```

#### 并行模式

搬移异步执行，需要跨 step 跟踪：

```
Step N:   pre_schedule 决定升级 X → X 加入 migrating_request_ids → 排除
          Worker: 启动异步搬移 X → forward（X 不参与）
Step N+1: pre_schedule → X 仍在 migrating_request_ids → 排除
Step N+K: Worker 检测搬移完成（event.query() 返回 True）
          → 通过 ModelRunnerOutput.rcp_completed_migrations 反馈
          → update_from_output() 清除 X 的 migrating 状态
Step N+K+1: pre_schedule → X 不在 migrating 中 → 正常调度
```

Worker → Scheduler 反馈通道：在 `ModelRunnerOutput` 中新增字段：

```python
@dataclass
class ModelRunnerOutput:
    ... # 现有字段
    rcp_completed_migrations: set[str] = field(default_factory=set)  # 新增
```

Scheduler 侧处理（在 `update_from_output()` 中，参考 line 1180-1182 的 KV connector 模式）：

```python
# RCP: 更新搬移完成状态
if self.rcp_scheduler and model_runner_output.rcp_completed_migrations:
    self.rcp_scheduler.migrating_request_ids -= (
        model_runner_output.rcp_completed_migrations)
```

### 5.7 KV Block 分配正确性分析

RCP 与 DCP 的 KV block 分配策略不同。DCP 通过放大 `block_size`（`kv_cache_coordinator.py` line 297-298）实现全局统一的分布式存储。RCP 是 per-request 的 `rcp_size`，不能用此方案。

原生 scheduler 的 `allocate_slots(request, num_new_tokens)` 对 RCP 天然正确：

| 场景 | 分配行为 | 正确性 |
|------|---------|--------|
| rcp_size=1 | 正常分配，与不开 RCP 一致 | ✓ |
| rcp_size>1, owner rank | 每轮分配 1 token 的 KV block（KV 只写入 owner） | ✓ |
| rcp_size>1, 非 owner rank | 该请求不在本 rank 的 running 队列，不分配 | ✓ |
| rcp_size 升级后 | owner rank 的 block 数量不变（搬走的 blocks 在搬移完成后释放） | ✓ |

关键点：每个 DP rank 的 scheduler 只为自己 own 的请求分配 blocks。非 owner rank 上该请求不在 running 队列中，因此不会分配 blocks。升级后 owner rank 释放搬走的 blocks，由 RcpKVCacheMigrator 在搬移完成后处理（详见 7.5 节）。

### 5.8 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/v1/core/sched/rcp_scheduler.py` | RcpScheduler 主类 + RcpSchedulePolicy 抽象基类 + DynamicRcpPolicy / StaticRcpPolicy 调度策略 | ~150 行 |

### 5.9 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/v1/core/sched/scheduler.py` | `__init__` 中条件创建 `self.rcp_scheduler` | ~5 行 |
| `vllm/v1/core/sched/scheduler.py` | `schedule()` 中 running loop 前调用 `pre_schedule` | ~3 行 |
| `vllm/v1/core/sched/scheduler.py` | `schedule()` 中 running loop 内跳过 excluded | ~3 行 |
| `vllm/v1/core/sched/scheduler.py` | `schedule()` 末尾调用 `build_rcp_output` | ~3 行 |
| `vllm/v1/core/sched/scheduler.py` | `update_from_output()` 中处理搬移完成反馈 | ~3 行 |
| `vllm/v1/core/sched/output.py` | SchedulerOutput 新增 `rcp_output` 可选字段 | ~1 行 |
| 总计 | | ~18 行 |

RCP 关闭时（`enable_rcp=False`）：`self.rcp_scheduler is None`，所有 hook 点的 `if` 判断直接跳过，零开销。

## 6. RCP 调度输出模块设计

### 6.1 文件：`vllm/v1/core/sched/rcp_output.py`

### 6.2 设计细节

```python
@dataclass
class RcpSchedulerOutput:
    # 所有请求的当前 rcp_size: {request_id: rcp_size}
    request_rcp_sizes: dict[str, int]

    # 本轮需要升级的请求: {request_id: new_rcp_size}
    upgrade_requests: dict[str, int]

    @property
    def has_upgrades(self) -> bool:
        return len(self.upgrade_requests) > 0

    @property
    def max_rcp_size(self) -> int:
        if not self.request_rcp_sizes:
            return 1
        return max(self.request_rcp_sizes.values())
```

### 6.3 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/v1/core/sched/rcp_output.py` | RcpSchedulerOutput 数据类定义 | ~20 行 |

### 6.4 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/v1/core/sched/output.py` | SchedulerOutput 新增 `rcp_output: RcpSchedulerOutput \| None = None` 字段 | ~1 行 |

## 7. KV Cache 搬移模块设计

### 7.1 目标功能

当请求的 `rcp_size` 升级时，将其 KV Cache 从当前 DP 搬移（分片）到目标 DP 域的 GPU 上。

### 7.2 文件：`vllm/v1/core/rcp_kv_cache_migrator.py`

### 7.3 设计细节

```python
class RcpKVCacheMigrator:
    """
    KV Cache 跨 DP 搬移管理器。
    使用专用 CUDA stream 执行搬移，支持与 forward 并行。
    """

    def __init__(self, dp_rank: int, dp_size: int):
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.migration_stream = torch.cuda.Stream()  # 专用 stream
        self.migrating_requests: set[str] = set()     # 正在搬移中的请求 ID
        self.migration_events: dict[str, torch.cuda.Event] = {}

    def start_migration(
        self,
        request_id: str,
        old_rcp_size: int,
        new_rcp_size: int,
        kv_cache_blocks: list[int],
    ):
        """
        在专用 stream 上启动异步 KV Cache 搬移。
        搬移策略：将本地 KV Cache 按 new_rcp_size 重新分片，
        通过 P2P 或 allgather+scatter 发送到目标 DP rank。
        """
        self.migrating_requests.add(request_id)
        event = torch.cuda.Event()
        with torch.cuda.stream(self.migration_stream):
            self._do_migration(request_id, old_rcp_size,
                             new_rcp_size, kv_cache_blocks)
            event.record(self.migration_stream)
        self.migration_events[request_id] = event

    def is_migrating(self, request_id: str) -> bool:
        """检查请求是否正在搬移中"""
        if request_id not in self.migrating_requests:
            return False
        event = self.migration_events.get(request_id)
        if event and event.query():
            self.migrating_requests.discard(request_id)
            del self.migration_events[request_id]
            return False
        return True

    def wait_all(self):
        """等待所有搬移完成（串行模式使用）"""
        self.migration_stream.synchronize()
        self.migrating_requests.clear()
        self.migration_events.clear()
```

### 7.4 搬移数据流分析（基于方案B层级嵌套）

#### 核心性质

升级 s → 2s 时，旧组是新组的子集，已有 KV 原地不动，只需向新增的 rank 发送数据。

以 max_rcp_size=8 为例展示分组层级：

```
rcp_size=1: {0},{1},{2},{3},{4},{5},{6},{7}
rcp_size=2: {0,1},{2,3},{4,5},{6,7}
rcp_size=4: {0,1,2,3},{4,5,6,7}
rcp_size=8: {0,1,2,3,4,5,6,7}
```

#### 各升级场景的数据流

**升级 1→2**（以 rank1 的请求为例，组变为 {0,1}）：

```
Before: rank1 持有全部 100 blocks [b0, b1, ..., b99]
After:  rank1 保留前 50 blocks [b0..b49]
        rank0 接收后 50 blocks [b50..b99]（存入 rank0 新分配的 blocks）

通信: rank1 --send(50 blocks)--> rank0    (1 对 P2P)
```

**升级 2→4**（组从 {0,1} 扩展到 {0,1,2,3}）：

```
Before: rank0 持有 50 blocks, rank1 持有 50 blocks
After:  rank0 保留前 25, 发送后 25 给 mirror rank2 (mirror = 0 + old_rcp_size=2)
        rank1 保留前 25, 发送后 25 给 mirror rank3 (mirror = 1 + 2)

通信: rank0 --send(25 blocks)--> rank2    (2 对独立 P2P，完全并行)
      rank1 --send(25 blocks)--> rank3
```

**升级 4→8**（同理，每个旧 rank 发送一半给 mirror）：

```
通信: rank0 --> rank4, rank1 --> rank5, rank2 --> rank6, rank3 --> rank7
      (4 对独立 P2P，完全并行)
```

#### 通用公式 s → 2s

- 旧组中每个 rank（group_position=p）：`mirror_rank = p + s`
- 每个 rank 发送 `local_blocks / 2` 给 mirror
- 总搬移量 = 请求总 blocks 的 1/2
- 通信模式：s 对独立 P2P，完全并行

#### 选择 P2P 而非集合通信的理由

1. 每对 sender-receiver 完全独立，无数据依赖
2. P2P 不需要同步所有 rank，延迟更低
3. NCCL P2P 在 NVLink/NVSwitch 拓扑上有成熟优化
4. 多对 P2P 可并行执行，带宽利用率高

### 7.5 Block 级操作设计

#### 连续分片策略

sender 保留前半 blocks，发送后半 blocks 给 receiver。

理由：
- distributed FA 使用 `causal=False`（context attention 对历史 KV），token 在各 rank 上的分布顺序不影响正确性
- LSE 校正机制保证任意分片方式的数学等价性（详见附录 A）
- 连续分片实现最简单，无需重排
- 连续分片与交错分片在 block 数量上完全一样均匀（各半），无均匀性差异

#### MigrationPlan 数据结构

```python
@dataclass
class MigrationPlan:
    request_id: str
    old_rcp_size: int
    new_rcp_size: int
    # Sender 侧
    blocks_to_keep: list[int]       # 保留的 block IDs
    blocks_to_send: list[int]       # 发送给 mirror 的 block IDs
    # Receiver 侧
    receiver_block_ids: list[int]   # receiver 预分配的 block IDs
    # 通信对
    sender_rank: int
    receiver_rank: int
```

#### 计算搬移计划

```python
def compute_migration_plan(
    request_id: str,
    local_block_ids: list[int],
    old_rcp_size: int,
    new_rcp_size: int,
    rcp_rank: int,          # 本 rank 在 RCP group 内的位置
) -> MigrationPlan | None:
    """
    基于层级嵌套，计算本 rank 的搬移计划。
    仅 sender（旧组中的 rank）需要发送数据。
    """
    # 本 rank 是否位于新组前半部分（即 sender）
    new_group_start = (rcp_rank // new_rcp_size) * new_rcp_size
    if not (new_group_start <= rcp_rank < new_group_start + old_rcp_size):
        return None  # 本 rank 是 receiver，等待接收即可

    mirror_rank = rcp_rank + old_rcp_size  # mirror 在新组的后半部分
    if mirror_rank >= new_group_start + new_rcp_size:
        return None
    n = len(local_block_ids)
    half = n // 2

    return MigrationPlan(
        request_id=request_id,
        old_rcp_size=old_rcp_size,
        new_rcp_size=new_rcp_size,
        blocks_to_keep=local_block_ids[:half],
        blocks_to_send=local_block_ids[half:],
        receiver_block_ids=[],  # 由 receiver 填充
        sender_rank=rcp_rank,
        receiver_rank=mirror_rank,
    )
```

#### Receiver 侧 block 分配

- Receiver 需要在搬移开始前预分配 blocks（避免搬移过程中分配失败导致死锁）
- 分配由 receiver 的 KVCacheManager 完成
- 分配的 block 数量 = sender 发送的 block 数量

#### 搬移后 block table 更新

- Sender：block table 缩减为 `blocks_to_keep`
- Receiver：block table 设置为 `receiver_block_ids`
- Sender 释放已发送的 blocks 回 block pool
- 更新必须在搬移完成后、下一次 forward 之前执行

### 7.6 跨 Rank 协调协议

升级决策由 owner rank 的 RcpScheduler 做出，但 RCP group 内所有 rank 都需要参与搬移。协调流程：

```
Step 1: AllGather 升级决策
  每个 DP rank 将自己的 upgrade_requests 通过 allgather 广播到 RCP group
  数据量极小：仅 {request_id: new_rcp_size} 的映射
  使用 all_gather_object（CPU 侧）或小 tensor allgather（GPU 侧）

Step 2: 各 rank 本地计算搬移计划
  输入相同 → 输出确定性一致（无需额外同步）
  每个 rank 判断自己是 sender 还是 receiver

Step 3: Receiver 预分配 blocks + AllReduce 验证
  3a. Receiver rank 的 KVCacheManager 尝试分配所需 blocks
      （Receiver 自行计算需要的 block 数量，无需 sender 告知）
  3b. 每个 rank 构造本地验证向量：对每个待升级请求标记 1（可分配）或 0（分配失败）
      Sender 始终标记 1（无需分配新 blocks）
      非参与 rank 也标记 1
  3c. 对验证向量执行 AllReduce(min)，得到全局一致的可行性结果
  3d. 根据 AllReduce 结果过滤升级列表：
      - 结果为 1 的请求：升级确认，进入 Step 4
      - 结果为 0 的请求：升级取消，Receiver 释放已预分配的 blocks，
        该请求保持原 rcp_size 不变，下一轮调度重新评估
  注意：AllReduce 保证所有 rank 看到完全一致的最终升级列表，
  避免 sender 已发送但 receiver 未就绪的不一致状态

Step 4: 执行搬移（在 migration_stream 上）
  仅对 Step 3 确认的请求执行搬移
  所有 sender-receiver 对并行执行 P2P 传输

Step 5: 更新 block table + 释放 sender 的旧 blocks
  搬移完成后（串行模式：wait_all；并行模式：event 完成后下一步）
```

### 7.7 分批多层传输

KV cache 每层独立存储（大模型 80+ 层），一次性传输所有层需要巨大临时 buffer。

#### 可配置的分批传输

新增配置参数 `rcp_migration_layers_per_batch`（默认 1），控制每批传输的层数。使用双 buffer 流水线，在传输当前批次的同时准备下一批次的数据。

```python
def _execute_batched_transfer(self, plan: MigrationPlan):
    """
    分批传输 KV cache，使用双 buffer 实现流水线：
    - buffer[0] 正在网络传输 batch N
    - buffer[1] 正在 GPU 上 gather/scatter batch N+1
    每批传输 layers_per_batch 层。
    """
    is_sender = (self.rcp_rank == plan.sender_rank)
    num_blocks = len(plan.blocks_to_send)
    layers_per_batch = self.config.rcp_migration_layers_per_batch
    layer_items = list(self.kv_caches.items())

    for batch_start in range(0, len(layer_items), layers_per_batch):
        batch_end = min(batch_start + layers_per_batch, len(layer_items))
        batch_layers = layer_items[batch_start:batch_end]
        buf_idx = (batch_start // layers_per_batch) % 2

        for layer_name, kv_cache in batch_layers:
            if is_sender:
                # Gather: 从 KV cache 中按 block_ids 提取到连续 buffer
                send_buf = self._gather_blocks(
                    kv_cache, plan.blocks_to_send)
                # P2P send（在 migration_stream 上）
                dist.send(send_buf, dst=plan.receiver_rank,
                         group=self.rcp_group)
            else:
                # P2P recv
                recv_buf = self._alloc_buf(kv_cache, num_blocks)
                dist.recv(recv_buf, src=plan.sender_rank,
                         group=self.rcp_group)
                # Scatter: 将接收数据写入预分配的 blocks
                self._scatter_blocks(
                    kv_cache, plan.receiver_block_ids, recv_buf)
```

#### gather/scatter 实现

```python
def _gather_blocks(self, kv_cache, block_ids):
    """从 KV cache tensor 中按 block_ids 索引提取到连续 buffer"""
    # KV cache 布局取决于 attention backend:
    #   FlashAttention: [2, num_blocks, block_size, num_heads, head_dim]
    #   其中 dim0 的 2 = K 和 V
    return kv_cache[:, block_ids, ...].contiguous()

def _scatter_blocks(self, kv_cache, block_ids, data):
    """将连续 buffer 写入 KV cache 的指定 block 位置"""
    kv_cache[:, block_ids, ...] = data
```

#### layers_per_batch 调优指南

| layers_per_batch | Buffer 大小 | P2P 轮次 | 适用场景 |
|-----------------|------------|---------|---------|
| 1（默认） | 最小（单层 KV） | num_layers | 显存紧张，搬移不频繁 |
| 4~8 | 中等 | num_layers/4~8 | 平衡 buffer 与轮次 |
| num_layers | 最大（全部层） | 1 | 显存充裕，追求最低搬移延迟 |

Buffer 大小公式 = `layers_per_batch × num_blocks × block_size × num_heads × head_dim × dtype_size × 2(KV)`

### 7.8 完整 RcpKVCacheMigrator 类设计

```python
class RcpKVCacheMigrator:
    """
    KV Cache 跨 DP 搬移管理器。
    使用专用 CUDA stream 执行搬移，支持与 forward 并行。
    基于方案B（固定分组）的层级嵌套特性，升级 s→2s 时
    仅需向 mirror rank 发送本地 blocks 的后半部分。
    """

    def __init__(self, rcp_rank: int, rcp_group: GroupCoordinator,
                 kv_caches: dict[str, torch.Tensor],
                 rcp_config: RcpConfig):
        self.rcp_rank = rcp_rank
        self.rcp_group = rcp_group
        self.kv_caches = kv_caches
        self.config = rcp_config
        self.migration_stream = torch.cuda.Stream()
        self.migrating_requests: set[str] = set()
        self.migration_events: dict[str, torch.cuda.Event] = {}
        # 双 buffer（延迟初始化）
        self._bufs: list[torch.Tensor | None] = [None, None]

    def coordinate_and_start(
        self,
        local_upgrades: dict[str, int],
        get_block_ids_fn,
        alloc_blocks_fn,
    ):
        """
        协调并启动搬移。
        1. AllGather 所有 DP 的升级决策
        2. 计算搬移计划（sender/receiver 角色）
        3. Receiver 预分配 blocks
        4. 在 migration_stream 上启动异步搬移
        """
        # Step 1: AllGather 升级决策
        all_upgrades = self.rcp_group.all_gather_object(local_upgrades)

        # Step 2-4: 对每个升级请求计算并执行搬移
        for dp_idx, upgrades in enumerate(all_upgrades):
            for req_id, new_rcp_size in upgrades.items():
                old_rcp_size = self._get_current_rcp_size(req_id)

                plan = compute_migration_plan(
                    req_id,
                    get_block_ids_fn(req_id),
                    old_rcp_size, new_rcp_size,
                    self.rcp_rank,
                )
                if plan is None:
                    # 本 rank 是 receiver
                    num_blocks_needed = self._calc_recv_blocks(
                        req_id, old_rcp_size, new_rcp_size, dp_idx)
                    recv_block_ids = alloc_blocks_fn(num_blocks_needed)
                    plan = MigrationPlan(
                        request_id=req_id,
                        old_rcp_size=old_rcp_size,
                        new_rcp_size=new_rcp_size,
                        blocks_to_keep=[],
                        blocks_to_send=[],  # receiver 不发送
                        receiver_block_ids=recv_block_ids,
                        sender_rank=self._calc_mirror_rank(
                            self.rcp_rank, old_rcp_size),
                        receiver_rank=self.rcp_rank,
                    )

                self._start_migration(plan)

    def _start_migration(self, plan: MigrationPlan):
        self.migrating_requests.add(plan.request_id)
        event = torch.cuda.Event()
        with torch.cuda.stream(self.migration_stream):
            self._execute_batched_transfer(plan)
            event.record(self.migration_stream)
        self.migration_events[plan.request_id] = event

    def is_migrating(self, request_id: str) -> bool:
        """检查请求是否正在搬移中"""
        if request_id not in self.migrating_requests:
            return False
        event = self.migration_events.get(request_id)
        if event and event.query():
            self.migrating_requests.discard(request_id)
            del self.migration_events[request_id]
            return False
        return True

    def wait_all(self):
        """等待所有搬移完成（串行模式使用）"""
        self.migration_stream.synchronize()
        self.migrating_requests.clear()
        self.migration_events.clear()

    def get_migrating_request_ids(self) -> set[str]:
        """
        检查并返回当前正在搬移中的请求 ID 集合。
        Worker 侧每轮 forward 前调用，将已完成的搬移从集合中移除。
        已完成的请求 ID 通过 ModelRunnerOutput.rcp_completed_migrations
        反馈给 Scheduler 侧的 RcpScheduler（详见 5.6 节）。
        """
        completed = [
            rid for rid, evt in self.migration_events.items()
            if evt.query()
        ]
        for rid in completed:
            self.migrating_requests.discard(rid)
            del self.migration_events[rid]
        return set(self.migrating_requests)
```

### 7.9 搬移频率与开销分析

#### 搬移频率

- 由 `rcp_upgrade_seq_len_thresholds` 控制，典型配置 `[1024, 2048, 4096]`
- 每个请求生命周期内最多升级 `log2(max_rcp_size)` 次（如 max_rcp_size=8 则最多 3 次）
- 升级仅在序列长度跨越阈值时触发，属于低频事件

#### 单次搬移数据量

升级 s→2s 时搬移量 = 请求总 KV 的 1/2。

以 seq_len=4096, num_layers=80, num_kv_heads=8, head_dim=128, bf16 为例：
- 单层 KV 大小 = 4096 × 8 × 128 × 2(bytes) × 2(KV) = 16 MB
- 总搬移量 = 16 MB × 80 layers / 2 = 640 MB
- NVLink 带宽 ~600 GB/s → 搬移耗时 ≈ 1 ms

#### 与 forward 的关系

- 串行模式：搬移完成后再 forward，增加 ~1 ms 延迟
- 并行模式：搬移与 forward 重叠，搬移中的请求跳过本轮 forward，下一轮加入
- 由于搬移频率极低（每个请求仅几次），对整体吞吐影响可忽略

### 7.10 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/v1/core/rcp_kv_cache_migrator.py` | RcpKVCacheMigrator 搬移管理器 + MigrationPlan 数据结构 + compute_migration_plan 搬移计划计算 | ~200 行 |

### 7.11 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/v1/worker/gpu_model_runner.py` | ModelRunnerOutput 新增 `rcp_completed_migrations` 字段 | ~2 行 |
| `vllm/v1/core/sched/scheduler.py` | `update_from_output()` 中处理搬移完成反馈（参见 5.9 节） | ~3 行 |

## 8. RCP Attention 计算模块设计

### 8.1 目标功能

在 FA 计算入口处，处理混合 `rcp_size` 的请求，统一执行 allgather Q + FA + reduce_scatter。完全参照现有 DCP 特性的 allgather + reduce_scatter 通信模式。

### 8.2 文件：`vllm/v1/attention/backends/rcp_attention.py`

### 8.3 通信域创建

由于 `max_rcp_size` 不绑定 `dp_size`（可独立配置，例如 dp_size=4 但 max_rcp_size=2），需要在初始化时为 RCP 创建一个专用通信域，大小为 `max_rcp_size`。所有不同 `rcp_size` 的请求共享这一个通信域。

```python
# 在 parallel_state.py 的 init_model_parallel_group 中新增 RCP 通信域
# 假设 dp_size=4, max_rcp_size=2, 全局 ranks=[0,1,2,3,4,5,6,7]（TP8）
# DP ranks: dp0=[0..7], dp1=[8..15], dp2=[16..23], dp3=[24..31]
# RCP 通信域按 max_rcp_size=2 分组:
#   rcp_group_0: [dp0_rank_i, dp1_rank_i]  (i=0..7)
#   rcp_group_1: [dp2_rank_i, dp3_rank_i]  (i=0..7)
# 每个 TP rank 在自己的 RCP group 内做跨 DP 通信

def init_rcp_group(max_rcp_size: int, dp_size: int):
    """创建 RCP 通信域，大小为 max_rcp_size"""
    # 将 DP ranks 按 max_rcp_size 分组
    # 每组内的 rank 可以互相借用 GPU 做 FA 计算
    rcp_group_ranks = []
    for base in range(0, dp_size, max_rcp_size):
        group = list(range(base, base + max_rcp_size))
        rcp_group_ranks.append(group)
    _RCP = init_model_parallel_group(
        rcp_group_ranks, backend, group_name="rcp"
    )
```

### 8.4 RCP 与 DCP 通信语义的关键区别

在设计 RCP 的通信+计算流程之前，必须先明确 RCP 与 DCP 的本质区别：

| | DCP | RCP |
|---|---|---|
| 作用域 | TP 域内 | 跨 DP 域 |
| 各 rank 的请求 batch | **相同**（同一组请求） | **不同**（各 DP 有自己的请求） |
| AllGather Q 的语义 | 收集不同 rank 的不同 head 子集（dim=1） | 把本 DP 的 Q 发送到借用的其他 DP（dim=0） |
| 各 rank 的 KV cache 内容 | 同一组请求的 KV 按 rank 分片 | 各 DP 自己请求的 KV + 其他 DP 迁移过来的 KV 分片 |

因此，**RCP 不能直接套用 DCP 的 dim=1 (heads) allgather**。RCP 的 allgather 应在 **dim=0（batch/token 维度）**，目的是让 RCP 域内的其他 DP 收到本 DP 请求的 Q，从而帮忙对存储在那里的 KV 分片做 FA 计算。

此外，由于各 DP 独立调度，每轮 distributed 请求数（B_dist）可能不同，标准 allgather/reduce_scatter 要求各 rank 输入等长。因此 RCP 采用 Padding 方案：将 Q_dist pad 到用户配置的 `max_rcp_reqs`，使用标准等分通信原语（详见 8.5 和附录 C）。

### 8.5 核心执行流程详细设计

由于 RCP 跨 DP 域工作，各 DP 独立调度，每轮 `rcp_size>1` 的请求数（`B_dist`）可能不同。标准 `allgather`/`reduce_scatter` 要求各 rank 输入等长，因此需要将 `Q_dist` pad 到 `max_rcp_reqs`（用户配置的上限）。详见附录 C 的方案选型分析。

```
┌──────────────────────────────────────────────────────────────────────┐
│  RCP Attention Forward（混合 rcp_size 场景，Padding 方案）             │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Step 0: 按 rcp_size 分组                                            │
│  ────────────────────────                                            │
│  将本 DP 的 decode 请求分为两组:                                       │
│  - local_group: rcp_size=1 的请求（不参与任何跨 DP 通信）              │
│  - distributed_group: rcp_size>1 的请求（需要跨 DP 通信）             │
│  B_dist = distributed_group 的请求数（≤ max_rcp_reqs，由调度器保证）  │
│                                                                      │
│  Step 1: Local FA（rcp_size=1 的请求，零通信开销）                     │
│  ──────────────────────────────────────────────                       │
│  直接在本地执行 FA，与不开 RCP 完全一致:                                │
│  local_out, local_lse = FA(Q_local, K_local, V_local)                │
│  无 allgather，无 reduce_scatter，零额外开销                           │
│                                                                      │
│  Step 2: Padding + AllGather Q (dim=0, 仅 distributed_group)         │
│  ────────────────────────────────────────────────────────             │
│  各 DP 的 B_dist 可能不同，需要 pad 到 max_rcp_reqs:                  │
│  输入: Q_dist [B_dist, H, D] → pad 到 [max_rcp_reqs, H, D]          │
│  AllGather dim=0:                                                     │
│  输出: Q_ag [max_rcp_reqs * max_rcp_size, H, D]                      │
│  通信域: RCP group (size = max_rcp_size)                              │
│  Q_ag 布局: [DP0的max_rcp_reqs个 | DP1的max_rcp_reqs个 | ... ]       │
│  其中 pad 位置为 dummy token，后续 Step 3 会被跳过                     │
│                                                                      │
│  Step 3: Q 切片 + local KV 长度构建                                   │
│  ──────────────────────────────────                                   │
│  从 Q_ag 中只取本 rank 存有 KV 的请求:                                 │
│  - 本 DP 的 distributed 请求: 始终取                                  │
│  - 其他 DP 的请求且 rcp_size 覆盖本 rank: 取                          │
│  - 其他 DP 的请求但 rcp_size 不覆盖本 rank: 跳过                      │
│  - pad 位置的 dummy token: 跳过（所有 rank 上都没有其 KV）             │
│  组装为: Q_selected [B_selected, H, D]                                │
│          kv_lens_selected [B_selected]                                │
│                                                                      │
│  Step 4: Distributed FA                                              │
│  ──────────────────────                                               │
│  q = Q_selected, k = local_key_cache, v = local_value_cache          │
│  seqused_k = kv_lens_selected                                        │
│  返回: attn_out [B_selected, H, D], attn_lse [H, B_selected]        │
│  pad token 不参与 FA 计算，零额外计算开销                               │
│                                                                      │
│  Step 5: 结果归位 + LSE 校正 + ReduceScatter (dim=0)                 │
│  ──────────────────────────────────────────────────                   │
│  (a) 归位: FA 结果放回 Q_ag 对齐的 buffer                             │
│      [max_rcp_reqs * max_rcp_size, H, D]                             │
│      无 KV 位置和 pad 位置均填 output=0, LSE=-inf                     │
│                                                                      │
│  (b) GPU 端（与 vllm DCP 的 cp_lse_ag_out_rs 对齐）:                 │
│      AllGather LSE → correct_attn_out(Triton 加权) → ReduceScatter   │
│      reduce_scatter(dim=0): 跨 rank 求和 + 按 max_rcp_reqs 分发      │
│      每个 rank 得到 [max_rcp_reqs, H, D]，取前 B_dist 个有效结果      │
│                                                                      │
│  (b') NPU 端（与 vllm-ascend DCP 对齐，详见附录 B）:                  │
│      cat(out, lse) → all_to_all_single(等分) → npu_attention_update  │
│      每个 rank 得到 [max_rcp_reqs, H, D]，取前 B_dist 个有效结果      │
│                                                                      │
│  pad 位置 LSE=-inf → 权重 w=0，不影响 reduce 结果 ✓                   │
│  输出: dist_out [B_dist, H, D]                                       │
│                                                                      │
│  Step 6: 合并两组 Context Attention 结果                              │
│  ──────────────────────────────────────                               │
│  将 local_group 和 distributed_group 的结果按原始请求顺序拼接          │
│  → context_out [B_total, H, D], context_lse [H, B_total]             │
│                                                                      │
│  Step 7: Query Attention 计算与合并                                    │
│  ──────────────────────────────────                                   │
│  (a) 对所有请求用原始 Q 对当前 step 的 K,V 做本地 FA                   │
│  (b) merge_attn_states 合并 context attention 和 query attention      │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

### 8.6 正确性论证：rcp_size=1,2,4 混合场景（Padding 方案）

#### 样例设置

- `max_rcp_size = 4`，RCP group 包含 rank0(DP0)、rank1(DP1)、rank2(DP2)、rank3(DP3)
- `max_rcp_reqs = 2`（用户配置的每个 DP 最大 distributed 请求数）
- num_heads=8, head_dim=128
- 各 DP 的请求及其 rcp_size 如下：

| DP | 请求 | seq_len | rcp_size | 说明 |
|----|------|---------|----------|------|
| DP0 | A | 256 | 1 | 短序列 |
| DP0 | B | 4096 | 2 | 中等长序列 |
| DP0 | C | 16384 | 4 | 超长序列 |
| DP1 | D | 512 | 1 | 短序列 |
| DP1 | E | 32768 | 4 | 超长序列 |
| DP2 | F | 6144 | 2 | 中等长序列 |
| DP2 | G | 20480 | 4 | 超长序列 |
| DP3 | H | 2048 | 2 | 中等长序列 |
| DP3 | I | 24576 | 4 | 超长序列 |

各 DP 的 distributed 请求数（B_dist）：DP0=2(B,C)、**DP1=1(E)**、DP2=2(F,G)、DP3=2(H,I)。注意 **DP1 只有 1 个 distributed 请求**，而其他 DP 均有 2 个，这正是 Padding 方案需要处理的不等长场景。

rcp_size 决定 KV cache 分布在哪些 rank 上。规则：请求的 owner 是其所属 DP 的 rank，将 RCP group 内的 rank 按 `rcp_size` 固定分组（例如 rcp_size=2 时分为 {rank0,rank1} 和 {rank2,rank3}），owner rank 所在的组即为 KV 分布的目标 rank 集合。

#### KV Cache 分布总表

| 请求 | owner | rcp_size | KV 分布的 rank | 各 rank 的 kv_len |
|------|-------|----------|---------------|-------------------|
| A (DP0) | rank0 | 1 | rank0 | rank0=256 |
| B (DP0) | rank0 | 2 | rank0, rank1 | 各=2048 |
| C (DP0) | rank0 | 4 | rank0, rank1, rank2, rank3 | 各=4096 |
| D (DP1) | rank1 | 1 | rank1 | rank1=512 |
| E (DP1) | rank1 | 4 | rank0, rank1, rank2, rank3 | 各=8192 |
| F (DP2) | rank2 | 2 | rank2, rank3 | 各=3072 |
| G (DP2) | rank2 | 4 | rank0, rank1, rank2, rank3 | 各=5120 |
| H (DP3) | rank3 | 2 | rank2, rank3 | 各=1024 |
| I (DP3) | rank3 | 4 | rank0, rank1, rank2, rank3 | 各=6144 |

注：rcp_size=2 时 KV 均分到 2 个 rank，rcp_size=4 时均分到 4 个 rank。rcp_size=2 的分布按固定分组确定：将 RCP group 内的 rank 按 rcp_size 等分为若干组，owner rank 所在的组即为 KV 分布的目标 rank 集合（例如 rank0/rank1 属于 {rank0,rank1} 组，rank2/rank3 属于 {rank2,rank3} 组）。

#### 各 rank 本地存储的 KV 汇总

| rank | 存有 KV 的请求 |
|------|--------------|
| rank0 | A(own), B(own,前半), C(own,1/4), E(1/4), G(1/4), I(1/4) |
| rank1 | B(后半), C(1/4), D(own), E(own,1/4), G(1/4), I(1/4) |
| rank2 | C(1/4), E(1/4), F(own,前半), G(own,1/4), H(前半), I(1/4) |
| rank3 | C(1/4), E(1/4), F(后半), G(1/4), H(own,后半), I(own,1/4) |

#### Step 0: 按 rcp_size 分组

```
各 DP 的请求分组:

DP0 (rank0):
  local_group:       [请求 A (rcp_size=1)]
  distributed_group: [请求 B (rcp_size=2), 请求 C (rcp_size=4)]  → B_dist=2

DP1 (rank1):
  local_group:       [请求 D (rcp_size=1)]
  distributed_group: [请求 E (rcp_size=4)]                       → B_dist=1  ← 注意！

DP2 (rank2):
  local_group:       []
  distributed_group: [请求 F (rcp_size=2), 请求 G (rcp_size=4)]  → B_dist=2

DP3 (rank3):
  local_group:       []
  distributed_group: [请求 H (rcp_size=2), 请求 I (rcp_size=4)]  → B_dist=2

关键观察: DP1 的 B_dist=1，而其他 DP 的 B_dist=2。
max_rcp_reqs=2，所有 DP 的 B_dist ≤ max_rcp_reqs，满足调度约束。
```

#### Step 1: Local FA（rcp_size=1 的请求，零通信开销）

```
请求 A 在 rank0 本地执行 FA:
  FA(Q_A=[1, 8, 128], K=A的本地KV, V=A的本地KV, seqused_k=[256])
  → local_out_A: [1, 8, 128]
  → local_lse_A: [8, 1]

请求 D 在 rank1 本地执行 FA:
  FA(Q_D=[1, 8, 128], K=D的本地KV, V=D的本地KV, seqused_k=[512])
  → local_out_D: [1, 8, 128]
  → local_lse_D: [8, 1]

请求 A、D 不参与任何 allgather / reduce_scatter，零额外开销。
```

#### Step 2: Padding + AllGather Q（仅 distributed_group）

```
Padding 前各 DP 的 Q_dist:
  rank0 (DP0): Q_dist=[2, 8, 128]  (请求 B, C)        → B_dist=2, 无需 pad
  rank1 (DP1): Q_dist=[1, 8, 128]  (请求 E)            → B_dist=1, 需要 pad!
  rank2 (DP2): Q_dist=[2, 8, 128]  (请求 F, G)         → B_dist=2, 无需 pad
  rank3 (DP3): Q_dist=[2, 8, 128]  (请求 H, I)         → B_dist=2, 无需 pad

Padding: 所有 DP 的 Q_dist 必须 pad 到 max_rcp_reqs=2:
  rank1 (DP1): Q_dist=[1, 8, 128] → pad → [2, 8, 128]
               位置 0: 请求 E 的真实 Q
               位置 1: pad token（全零 Q，无对应 KV）

AllGather dim=0 后（每个 rank 都得到）:
  Q_ag: [8, 8, 128] = [DP0的2token(B,C) | DP1的2token(E,PAD) | DP2的2token(F,G) | DP3的2token(H,I)]
  索引:                  0    1              2    3               4    5              6    7
                                                  ↑
                                             PAD token

注意: 请求 A、D 的 Q 不在 Q_ag 中！
```

#### Step 3: Q 切片 + local KV 长度构建

从 Q_ag 中只取本 rank 存有 KV 的请求（参照上面的 KV 分布表）：

```
Q_ag 布局: [DP0的2token(B,C) | DP1的2token(E,PAD) | DP2的2token(F,G) | DP3的2token(H,I)]
索引:        0    1             2    3               4    5             6    7
                                          ↑ PAD token

在 rank0 上（参照"各 rank 本地存储的 KV 汇总"）:
  Q_ag[0] = DP0-B (rcp_size=2): rank0 有 B 的 KV → kv_len=2048, 取 ✓
  Q_ag[1] = DP0-C (rcp_size=4): rank0 有 C 的 KV → kv_len=4096, 取 ✓
  Q_ag[2] = DP1-E (rcp_size=4): rank0 有 E 的 KV → kv_len=8192, 取 ✓
  Q_ag[3] = DP1-PAD: 所有 rank 均无此 token 的 KV → 跳过 ✗
  Q_ag[4] = DP2-F (rcp_size=2): rank0 无 F 的 KV（F 在 rank2,rank3）→ 跳过 ✗
  Q_ag[5] = DP2-G (rcp_size=4): rank0 有 G 的 KV → kv_len=5120, 取 ✓
  Q_ag[6] = DP3-H (rcp_size=2): rank0 无 H 的 KV（H 在 rank2,rank3）→ 跳过 ✗
  Q_ag[7] = DP3-I (rcp_size=4): rank0 有 I 的 KV → kv_len=6144, 取 ✓

  Q_selected: [5, 8, 128]  (B, C, E, G, I 共 5 个请求)
  kv_lens_selected: [2048, 4096, 8192, 5120, 6144]

在 rank2 上:
  Q_ag[0] = DP0-B: rank2 无 B 的 KV → 跳过 ✗
  Q_ag[1] = DP0-C: rank2 有 C 的 KV → kv_len=4096, 取 ✓
  Q_ag[2] = DP1-E: rank2 有 E 的 KV → kv_len=8192, 取 ✓
  Q_ag[3] = DP1-PAD: 跳过 ✗
  Q_ag[4] = DP2-F: rank2 有 F 的 KV → kv_len=3072, 取 ✓
  Q_ag[5] = DP2-G: rank2 有 G 的 KV → kv_len=5120, 取 ✓
  Q_ag[6] = DP3-H (rcp_size=2): rank2 有 H 的 KV（H 在 rank2,rank3）→ kv_len=1024, 取 ✓
  Q_ag[7] = DP3-I: rank2 有 I 的 KV → kv_len=6144, 取 ✓

  Q_selected: [6, 8, 128]  (C, E, F, G, H, I 共 6 个请求)
  kv_lens_selected: [4096, 8192, 3072, 5120, 1024, 6144]
```

#### Step 4: Distributed FA

```
rank0: FA(Q_selected=[5, 8, 128], K=rank0_cache, V=rank0_cache, seqused_k=kv_lens_0)
  → attn_out_0: [5, 8, 128]
  → lse_0: [8, 5]

rank1, rank2, rank3: 同理，各自对自己有 KV 的请求做 FA
```

#### Step 5: 结果归位 + LSE 校正 + ReduceScatter

```
(a) 归位: 将 FA 结果按请求 ID 放回 Q_ag 对齐的 buffer [8, 8, 128]

  rank0 的结果 buffer:
    位置 0 (B): 有效 (kv_len=2048)
    位置 1 (C): 有效 (kv_len=4096)
    位置 2 (E): 有效 (kv_len=8192)
    位置 3 (PAD): output=0, LSE=-inf（pad token，无 KV）
    位置 4 (F): output=0, LSE=-inf（rank0 无 F 的 KV）
    位置 5 (G): 有效 (kv_len=5120)
    位置 6 (H): output=0, LSE=-inf（rank0 无 H 的 KV）
    位置 7 (I): 有效 (kv_len=6144)

  rank2 的结果 buffer:
    位置 0 (B): output=0, LSE=-inf（rank2 无 B 的 KV）
    位置 1 (C): 有效 (kv_len=4096)
    位置 2 (E): 有效 (kv_len=8192)
    位置 3 (PAD): output=0, LSE=-inf（pad token，无 KV）
    位置 4 (F): 有效 (kv_len=3072)
    位置 5 (G): 有效 (kv_len=5120)
    位置 6 (H): 有效 (kv_len=1024)
    位置 7 (I): 有效 (kv_len=6144)

(b) AllGather LSE → LSE 校正（以 DP0 的请求 B/C 和 DP1 的 PAD 为例）:

  每个请求有自己独立的 Q、KV 分布，因此各自有独立的 O_final。
  权重 w_i 的计算公式详见附录 A。

  请求 B (rcp_size=2, KV 在 rank0+rank1):
    rank0: LSE_B 有效(前半 2048 KV)
    rank1: LSE_B 有效(后半 2048 KV)
    rank2: LSE_B=-inf（无 B 的 KV）
    rank3: LSE_B=-inf（无 B 的 KV）
    → O_final_B = w0*O_rank0_B + w1*O_rank1_B + 0 + 0
    = 对 B 的全部 4096 tokens 的正确 attention  ✓

  请求 C (rcp_size=4, KV 在 rank0/1/2/3):
    rank0/1/2/3: LSE_C 均有效（各持有 4096 KV）
    → O_final_C = w0*O_rank0_C + w1*O_rank1_C + w2*O_rank2_C + w3*O_rank3_C
    = 对 C 的全部 16384 tokens 的正确 attention  ✓

  PAD token (位置 3):
    所有 rank: LSE_PAD=-inf → 所有权重 w=0
    → O_final_PAD = 0（无意义，后续丢弃）  ✓

(c) ReduceScatter (dim=0):
  [8, 8, 128] → 每个 rank 取回 max_rcp_reqs=2 个位置: [2, 8, 128]
  rank0 取回位置 0,1 → B 和 C 的最终结果（2 个均有效）
  rank1 取回位置 2,3 → E 的最终结果 + PAD（取前 B_dist=1 个有效结果，丢弃 PAD）
  rank2 取回位置 4,5 → F 和 G 的最终结果（2 个均有效）
  rank3 取回位置 6,7 → H 和 I 的最终结果（2 个均有效）
```

#### Step 6: 合并两组 Context Attention 结果

Step 1 到 Step 5 计算的都是 context attention（Q 对 KV cache 中历史 token 的 attention）。
两组结果需要按原始请求顺序拼接：

```
rank0 (DP0) 的 context attention 结果:

  请求 A (local_group):
    context_out_A:  [1, 8, 128]  (Step 1 本地 FA 结果)
    context_lse_A:  [8, 1]       (Step 1 本地 LSE)

  请求 B (distributed_group):
    context_out_B:  [1, 8, 128]  (Step 5 ReduceScatter 后的合并结果)
    context_lse_B:  [8, 1]       (Step 5 合并后的 LSE)

  请求 C (distributed_group):
    context_out_C:  [1, 8, 128]  (Step 5 ReduceScatter 后的合并结果)
    context_lse_C:  [8, 1]       (Step 5 合并后的 LSE)

  按原始请求顺序拼接:
    context_out: [3, 8, 128]  = concat(context_out_A, context_out_B, context_out_C)
    context_lse: [8, 3]       = concat(context_lse_A, context_lse_B, context_lse_C)

rank1 (DP1) 的 context attention 结果:

  请求 D (local_group):
    context_out_D:  [1, 8, 128]  (Step 1 本地 FA 结果)
    context_lse_D:  [8, 1]       (Step 1 本地 LSE)

  请求 E (distributed_group):
    context_out_E:  [1, 8, 128]  (Step 5 ReduceScatter 后取第 1 个有效结果，PAD 丢弃)
    context_lse_E:  [8, 1]       (Step 5 合并后的 LSE)

  按原始请求顺序拼接:
    context_out: [2, 8, 128]  = concat(context_out_D, context_out_E)
    context_lse: [8, 2]       = concat(context_lse_D, context_lse_E)
```

#### Step 7: Query Attention 计算与合并

Context attention 只覆盖了 KV cache 中的历史 token。当前 step 新生成的 K,V（即本次 forward 传入的 key, value）还未进入 KV cache，需要单独做一次 query attention，然后与 context attention 合并。

```
(a) Query Attention（纯本地计算，不参与 RCP 通信）:

  对 DP0 的所有 3 个请求（A, B, C），用原始 Q 对当前 step 的 K, V 做 FA:
    query_attn_out, query_lse = FA(
        Q=[3, 8, 128],       # A, B, C 的 query（原始，未 allgather）
        K=current_step_K,     # 当前 step 新生成的 key
        V=current_step_V,     # 当前 step 新生成的 value
        causal=True,          # decode 时每个请求只有 1 个新 token
    )
    query_attn_out: [3, 8, 128]
    query_lse:      [8, 3]

  注意：
  - decode 阶段每个请求只生成 1 个新 token，所以 query attention 的 KV 长度为 1
  - query attention 始终在本地执行，与 rcp_size 无关
  - 这里的 Q 是原始 Q，不是 allgather 后的 Q

(b) 合并 Context Attention 与 Query Attention:

  使用 merge_attn_states 函数，本质上与附录 A 相同的 online softmax 合并:

  对每个请求 X (X ∈ {A, B, C}):
    lse_global_X = log(exp(context_lse_X) + exp(query_lse_X))
    w_ctx_X = exp(context_lse_X - lse_global_X)
    w_qry_X = exp(query_lse_X - lse_global_X)
    output_X = w_ctx_X * context_out_X + w_qry_X * query_attn_out_X

  以请求 B 为例:
    context_out_B:  对 KV cache 中 4096 个历史 token 的 attention 结果
    query_attn_out_B: 对当前 step 1 个新 token 的 attention 结果
    → output_B = 对全部 4097 个 token 的正确 attention  ✓

  最终输出:
    output: [3, 8, 128]  = concat(output_A, output_B, output_C)
```

#### 正确性结论

| 请求 | DP | rcp_size | Context Attn 路径 | 参与 RCP 通信？ | 最终合并 |
|------|-----|----------|------------------|---------------|---------|
| A | DP0 | 1 | local FA (Step 1) | 否，零通信开销 | merge_attn_states ✓ |
| B | DP0 | 2 | distributed FA (Step 2-5) | 是，padding+allgather+reduce_scatter | merge_attn_states ✓ |
| C | DP0 | 4 | distributed FA (Step 2-5) | 是，padding+allgather+reduce_scatter | merge_attn_states ✓ |
| D | DP1 | 1 | local FA (Step 1) | 否，零通信开销 | merge_attn_states ✓ |
| E | DP1 | 4 | distributed FA (Step 2-5) | 是，padding+allgather+reduce_scatter | merge_attn_states ✓ |
| PAD | DP1 | - | 不参与 FA | pad 位置 LSE=-inf，reduce 后丢弃 | 无需合并 ✓ |

每个请求的最终输出 = context attention（对 KV cache 历史 token）与 query attention（对当前 step 新 token）的 LSE 加权合并，等价于对全部 token 的标准 attention。DP1 的 PAD 位置在 ReduceScatter 后被丢弃，不影响任何有效请求。

这正是 RCP 相比静态 DCP 的核心优势：**rcp_size=1 的短序列完全不参与跨 DP 通信，零额外开销**。

#### 关于 Q 切片的必要性

**为什么不能直接把 Q_ag 全部送入 FA？**

如果不做切片，rank2 会对 DP0-请求B 和 DP1-PAD 也执行 FA（kv_len=0），虽然 LSE=-inf 自动归零，但存在以下问题：

1. **浪费计算**：rank2 对请求 B 和 PAD token 做了无意义的 FA 调用（kv_len=0）
2. **KV cache 寻址错误**：rank2 的 KV cache 中没有请求 B 的 block table 条目，PAD token 更没有任何 block table 条目，FA 的 `block_table` 参数无法正确索引，会导致非法内存访问
3. **batch 大小膨胀**：不切片时每个 rank 要处理 `max_rcp_reqs * max_rcp_size` 个请求，切片后只处理实际有 KV 的请求，FA kernel 效率更高

因此，**Q 切片是必须的**，不仅是性能优化，更是正确性保证（block_table 寻址）。

### 8.7 代码实现

```python
class RcpAttentionExecutor:
    """
    RCP Attention 执行器（Padding 方案）。
    rcp_size=1 走本地 FA（零通信），rcp_size>1 走 distributed FA。
    各 DP 的 B_dist 可能不同，通过 pad 到 max_rcp_reqs 保证通信 tensor 等长。
    """

    def __init__(self, rcp_group: GroupCoordinator,
                 max_rcp_size: int, max_rcp_reqs: int):
        self.rcp_group = rcp_group
        self.max_rcp_size = max_rcp_size
        self.max_rcp_reqs = max_rcp_reqs
        self.rcp_rank = rcp_group.rank_in_group

    def forward(self, query, key, value, key_cache, value_cache,
                output, attn_metadata, rcp_request_map) -> None:

        # ---- Step 0: 按 rcp_size 分组 ----
        local_mask = rcp_request_map.rcp_sizes == 1      # rcp_size=1
        dist_mask = rcp_request_map.rcp_sizes > 1         # rcp_size>1

        # ---- Step 1: Local FA (rcp_size=1, 零通信) ----
        if local_mask.any():
            local_q = query[local_mask]
            local_out, local_lse = flash_attn_varlen_func(
                q=local_q, k=key_cache, v=value_cache,
                seqused_k=rcp_request_map.local_kv_lens[local_mask],
                block_table=rcp_request_map.local_block_tables[local_mask],
                causal=False, return_softmax_lse=True,
            )

        # ---- Step 2: Padding + AllGather Q (仅 distributed_group) ----
        if dist_mask.any():
            dist_q = query[dist_mask]  # [B_dist, H, D]
            B_dist = dist_q.shape[0]

            # Pad 到 max_rcp_reqs，保证各 DP 通信 tensor 等长
            if B_dist < self.max_rcp_reqs:
                pad_size = self.max_rcp_reqs - B_dist
                pad_q = torch.zeros(pad_size, *dist_q.shape[1:],
                                    device=dist_q.device, dtype=dist_q.dtype)
                dist_q_padded = torch.cat([dist_q, pad_q], dim=0)
            else:
                dist_q_padded = dist_q
            # [max_rcp_reqs, H, D]

            query_ag = self.rcp_group.all_gather(
                dist_q_padded.contiguous(), dim=0)
            # [max_rcp_reqs * max_rcp_size, H, D]

            # ---- Step 3: Q 切片 ----
            # pad token 在所有 rank 上都没有 KV → 自动被跳过
            select_indices = rcp_request_map.dist_q_indices
            kv_lens = rcp_request_map.dist_kv_lens
            block_tables = rcp_request_map.dist_block_tables
            query_selected = query_ag[select_indices]

            # ---- Step 4: Distributed FA ----
            dist_attn_out, dist_lse = flash_attn_varlen_func(
                q=query_selected, k=key_cache, v=value_cache,
                seqused_k=kv_lens, block_table=block_tables,
                causal=False, return_softmax_lse=True,
            )

            # ---- Step 5: 归位 + LSE 校正 + ReduceScatter ----
            B_total = self.max_rcp_reqs * self.max_rcp_size
            out_buf = torch.zeros(B_total, *dist_attn_out.shape[1:],
                                  device=dist_attn_out.device,
                                  dtype=dist_attn_out.dtype)
            lse_buf = torch.full((dist_lse.shape[0], B_total),
                                 float('-inf'),
                                 device=dist_lse.device,
                                 dtype=dist_lse.dtype)
            # 有效位置填入 FA 结果，pad 和无 KV 位置保持 LSE=-inf
            out_buf[select_indices] = dist_attn_out
            lse_buf[:, select_indices] = dist_lse

            # GPU 端: allgather LSE + Triton 加权 + reduce_scatter
            # （与 vllm DCP 的 cp_lse_ag_out_rs 对齐）
            dist_out_padded, dist_lse_cor = cp_lse_ag_out_rs_dim0(
                out_buf, lse_buf.transpose(0, 1),
                self.rcp_group, return_lse=True,
            )
            # dist_out_padded: [max_rcp_reqs, H, D]

            # NPU 端替代实现（与 vllm-ascend DCP 对齐，详见附录 B）:
            # attn_out_lse = torch.cat([out_buf, lse_buf.T.unsqueeze(-1)], dim=-1)
            # attn_out_lse = attn_out_lse.permute([1, 2, 0]).contiguous()
            # dist.all_to_all_single(recv_buf, attn_out_lse, group=self.rcp_group)
            # dist_out_padded = npu_attention_update(...)

            # Unpad: 取前 B_dist 个有效结果，丢弃 pad 位置
            dist_out = dist_out_padded[:B_dist]  # [B_dist, H, D]
            dist_lse_out = dist_lse_cor[:B_dist]  # [B_dist, H]

        # ---- Step 6: 合并两组 Context Attention 结果 ----
        context_out = torch.empty_like(output)
        context_lse = torch.empty(attn_metadata.num_heads,
                                  output.shape[0], ...)
        if local_mask.any():
            context_out[local_mask] = local_out
            context_lse[:, local_mask] = local_lse
        if dist_mask.any():
            context_out[dist_mask] = dist_out
            context_lse[:, dist_mask] = dist_lse_out.transpose(0, 1)

        # ---- Step 7: Query Attention 计算与合并 ----
        # Query Attention: 对当前 step 新 token 的本地 FA（不参与 RCP 通信）
        query_attn_out, query_lse = flash_attn_varlen_func(
            q=query, k=key, v=value,
            cu_seqlens_q=attn_metadata.query_start_loc,
            cu_seqlens_k=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            max_seqlen_k=attn_metadata.max_query_len,
            causal=attn_metadata.causal,
            return_softmax_lse=True,
        )
        # 合并 context attention 和 query attention（online softmax）
        merge_attn_states(
            output,
            context_out, context_lse,
            query_attn_out, query_lse,
        )
```

### 8.8 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/v1/attention/backends/rcp_attention.py` | RcpAttentionExecutor，混合 rcp_size 的 Padding + AllGather Q + FA + ReduceScatter/All2All | ~200 行 |

### 8.9 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/v1/worker/gpu_model_runner.py` | attention forward 入口插入 RCP 分支判断 | ~10 行 |
| `vllm/distributed/parallel_state.py` | 新增 `init_rcp_group()` 和 `get_rcp_group()` 函数 | ~20 行 |

## 9. RCP 通信模块设计

### 9.1 文件：`vllm/distributed/rcp_comm.py`

### 9.2 设计细节

```python
class RcpCommunicator:
    """RCP 跨 DP 域通信原语封装"""

    def __init__(self, rcp_group: GroupCoordinator):
        self.rcp_group = rcp_group  # 专用 RCP 通信域，size=max_rcp_size

    def allgather_q(
        self, query: torch.Tensor, rcp_size: int
    ) -> torch.Tensor:
        """
        AllGather Q 到 RCP 域内的所有 rank。
        输入 query 应已 pad 到 max_rcp_reqs（详见 8.5 Step 2）。
        """
        return self.rcp_group.all_gather(query, dim=0)

    def reduce_scatter_output(
        self,
        attn_output: torch.Tensor,
        attn_lse: torch.Tensor,
        rcp_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        ReduceScatter attention 输出。
        使用 LSE (log-sum-exp) 进行正确的 online softmax 合并。
        参考 vLLM 现有 DCP 的 cp_lse_ag_out_rs 实现。
        """
        return cp_lse_ag_out_rs(
            attn_output, attn_lse, self.rcp_group
        )

    def sync_kv_cache_usage(
        self, local_usage: torch.Tensor
    ) -> torch.Tensor:
        """AllGather KV Cache 使用量到所有 DP rank"""
        return self.rcp_group.all_gather(local_usage, dim=0)
```

### 9.3 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/distributed/rcp_comm.py` | RcpCommunicator 跨 DP 域通信原语封装（allgather Q、reduce_scatter、sync KV usage） | ~50 行 |

### 9.4 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/distributed/parallel_state.py` | 新增 RCP 通信域初始化入口（与 8.9 节共享） | ~20 行 |

## 10. RCP Worker 协调模块设计

### 10.1 文件：`vllm/v1/worker/rcp_worker.py`

### 10.2 设计细节

```python
class RcpWorkerCoordinator:
    """
    协调 KV Cache 搬移与 forward 执行。
    支持串行和并行两种模式。
    """

    def __init__(self, rcp_config: RcpConfig, migrator: RcpKVCacheMigrator):
        self.config = rcp_config
        self.migrator = migrator

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        rcp_output: RcpSchedulerOutput,
        model_forward_fn,
    ):
        if self.config.rcp_migration_mode == "serial":
            return self._execute_serial(
                scheduler_output, rcp_output, model_forward_fn)
        else:
            return self._execute_parallel(
                scheduler_output, rcp_output, model_forward_fn)

    def _execute_serial(self, scheduler_output, rcp_output, model_forward_fn):
        """串行模式：先搬移，再 forward"""
        if rcp_output.has_upgrades:
            self._start_migrations(rcp_output.upgrade_requests)
            self.migrator.wait_all()
        return model_forward_fn(scheduler_output, rcp_output)

    def _execute_parallel(self, scheduler_output, rcp_output, model_forward_fn):
        """
        并行模式：搬移与 forward 在不同 stream 并行执行。
        搬移中的请求不参与本轮 forward。
        """
        # 启动搬移（异步，在专用 stream 上）
        if rcp_output.has_upgrades:
            self._start_migrations(rcp_output.upgrade_requests)

        # 过滤掉正在搬移的请求
        active_requests = self._filter_migrating_requests(scheduler_output)

        # 在默认 stream 上执行 forward
        return model_forward_fn(active_requests, rcp_output)
```

### 10.3 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/v1/worker/rcp_worker.py` | RcpWorkerCoordinator，协调 KV Cache 搬移与 forward 的串行/并行执行 | ~80 行 |

### 10.4 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/v1/worker/gpu_worker.py` | 在 `execute_model()` 中集成 RcpWorkerCoordinator | ~10 行 |

## 11. 对原有代码的最小化修改

### 11.1 修改原则

- 新增功能以独立文件呈现
- 对原有文件的修改限于必要的 hook 点
- 通过配置开关控制，`enable_rcp=False` 时零影响

### 11.2 需要修改的原有文件（最小改动）

| 文件 | 修改内容 |
|------|---------|
| `vllm/v1/core/sched/scheduler.py` | 在 `schedule()` 末尾调用 `RcpScheduler.schedule()`（约 5 行） |
| `vllm/v1/worker/gpu_model_runner.py` | 在 attention forward 入口处插入 RCP 分支（约 10 行） |
| `vllm/config/parallel.py` | 新增 `RcpConfig` 引用（约 3 行） |
| `vllm/engine/arg_utils.py` | 新增 RCP 相关命令行参数（约 15 行） |
| `vllm/distributed/parallel_state.py` | 新增 `init_rcp_group()` 和 `get_rcp_group()` 函数（约 20 行） |

### 11.3 vllm-ascend 修改（最小化）

#### 11.3.1 修改原则

- 仅新增文件，不修改现有文件（除必要的注册 hook）
- 通过 vLLM 的 platform 抽象层自动选择 GPU/NPU 实现
- 复用 vllm-ascend 现有的 HCCL 通信基础设施

#### 11.3.2 新增文件：`vllm_ascend/attention/rcp_attention_npu.py`

该文件是 RCP 在昇腾 NPU 上的 attention 适配层，主要差异点：

**1. 通信后端差异**

GPU 使用 NCCL，NPU 使用 HCCL（华为集合通信库）。RCP 通信域创建时需要通过 vllm-ascend 的 `pyhccl.py` 封装：

```python
# GPU 端 (NCCL)
rcp_group = init_model_parallel_group(group_ranks, backend="nccl", group_name="rcp")

# NPU 端 (HCCL) - 通过 vllm-ascend 的 distributed 层自动适配
# vllm-ascend/vllm_ascend/distributed/parallel_state.py 中
# init_ascend_model_parallel() 会自动使用 HCCL 后端
rcp_group = init_model_parallel_group(group_ranks, backend="hccl", group_name="rcp")
```

**2. Attention Kernel 差异**

GPU 使用 `flash_attn_varlen_func`，NPU 使用 `torch_npu.npu_fused_infer_attention_score`：

```python
class RcpAttentionNPU:
    def forward(self, query_ag, key_cache, value_cache, rcp_local_kv_lens, ...):
        # NPU 端使用华为 fused attention kernel
        attn_out, attn_lse = torch_npu.npu_fused_infer_attention_score(
            query_ag,                    # [bs, num_heads * max_rcp_size, head_dim]
            key_cache,
            value_cache,
            num_heads=self.num_heads * self.max_rcp_size,
            actual_seq_lengths_kv=rcp_local_kv_lens,  # per-request 本地 KV 长度
        )
        return attn_out, attn_lse
```

**3. LSE 合并方式差异**

GPU 端使用 Triton kernel（`cp_lse_ag_out_rs` 中的 `_merge_attn_states_kernel`），NPU 端使用 `torch_npu.npu_attention_update`：

```python
class RcpAttentionNPU:
    def _reduce_scatter_with_lse(self, attn_out, attn_lse):
        # Step 1: 拼接 output 和 LSE
        attn_out_lse = torch.cat([attn_out, attn_lse], dim=-1)
        # [bs, num_heads * max_rcp_size, head_dim + 1]

        # Step 2: AllToAll 交换（参照现有 DCP 的 Ascend 实现）
        attn_out_lse = attn_out_lse.permute([1, 2, 0])
        attn_out_lse_recv = torch.empty_like(attn_out_lse)
        dist.all_to_all_single(
            attn_out_lse_recv, attn_out_lse,
            group=self.rcp_group
        )
        attn_out_lse = attn_out_lse_recv.permute([2, 0, 1])

        # Step 3: NPU attention update（LSE 加权合并）
        # 将 max_rcp_size 个分片的结果合并
        x = attn_out_lse.view(self.max_rcp_size, -1, self.num_heads, self.head_dim + 1)
        out_flat, lse_flat = torch.split(x, [self.head_dim, 1], dim=-1)
        out_list = out_flat.flatten(1, 2).unbind(0)
        lse_list = lse_flat.flatten(1).unbind(0)
        attn_out, _ = torch_npu.npu_attention_update(lse_list, out_list, 0)
        return attn_out.view(-1, self.num_heads, self.head_dim)
```

**4. Batch Sequence Masking**

NPU 端需要显式 mask 无效序列（`rcp_size=1` 的请求在非 owner rank 上），GPU 端由 FA 的 `seqused_k=0` 自动处理：

```python
# NPU 端需要显式 mask
out_mask = (rcp_local_kv_lens == 0)[:, None, None]  # [bs, 1, 1]
attn_out = torch.where(out_mask, 0, attn_out)
attn_lse = torch.where(out_mask, -torch.inf, attn_lse)
```

**5. MLA 模型适配**

对于使用 MLA（Multi-Linear Attention）的模型（如 DeepSeek-V2），需要额外适配 `vllm_ascend/attention/mla_cp.py` 中的 RCP 逻辑。MLA 的 Q 包含 `q_nope` 和 `q_pe` 两部分，allgather 时需要分别处理：

```python
# MLA 场景下的 Q allgather
q_nope_ag = self.rcp_group.all_gather(q_nope, dim=1)  # nope 部分
q_pe_ag = self.rcp_group.all_gather(q_pe, dim=1)      # rope 部分
# 然后调用 npu_multi_head_latent_attention
```

#### 11.3.3 对 vllm-ascend 现有文件的最小修改

| 文件 | 修改内容 |
|------|---------|
| `vllm_ascend/attention/attention_v1.py` | 在 decode forward 入口添加 RCP 分支判断（约 5 行），委托给 `rcp_attention_npu.py` |
| `vllm_ascend/attention/mla_v1.py` | 同上，MLA 版本的 RCP 分支（约 5 行） |
| `vllm_ascend/distributed/parallel_state.py` | 在 `init_ascend_model_parallel()` 中添加 RCP group 初始化（约 10 行） |

## 12. 用户配置与使用指南

### 12.1 命令行参数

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

### 12.2 对比实验配置

#### 实验方案

| 方案 | 配置 | 说明 |
|------|------|------|
| (1) Baseline | DP2×TP8×EP16, 无 DCP, 无 RCP | 纯 DP 基线 |
| (2) Static DCP | DP2×TP8×EP16, DCP=4, 无 RCP | vLLM 原生静态 DCP |
| (3) Static RCP | DP2×TP8×EP16, 无 DCP, RCP static, max_rcp_reqs=8 | RCP 静态基线 |
| (4) Dynamic RCP | DP2×TP8×EP16, 无 DCP, RCP dynamic, max_rcp_reqs=8 | RCP 动态（推荐） |

#### 实验脚本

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

### 12.3 预期收益分析

#### 方案(1) Baseline：DP2×TP8×EP16, 无 DCP, 无 RCP

- **优势**：实现最简单，无额外通信开销
- **劣势**：长序列 KV Cache 受限于单卡显存；DP 间负载不均时 GPU 空转严重
- **适用场景**：短序列为主，序列长度分布均匀

#### 方案(2) Static DCP=4：DP2×TP8×EP16, DCP=4

- **优势**：长序列 KV Cache 分散到 4 张卡，缓解单卡显存压力
- **劣势**：DCP 在 TP 域内分片，不能跨 DP 借用空闲 GPU；所有序列（含短序列）都承担 4 路通信开销；无法解决 DP 间负载不均问题
- **预期收益**：长序列场景下相比 Baseline 有 20-40% 的显存节省，但短序列吞吐可能下降 10-20%

#### 方案(3) Static RCP：DP2×TP8×EP16, RCP static

- **优势**：跨 DP 域分片，长序列可借用所有 DP 的 GPU；长序列从一开始就享受最大并行度
- **劣势**：所有 decode 请求都 rcp_size=max，短序列承担不必要的跨 DP 通信开销
- **预期收益**：长序列场景下相比 DCP 有更好的加速效果（跨 DP 借用 GPU），但混合负载下短序列性能损失约 15-25%

#### 方案(4) Dynamic RCP（推荐）：DP2×TP8×EP16, RCP dynamic

- **优势**：短序列 rcp_size=1 零额外开销；长序列按需升级，自动适应负载变化；跨 DP 借用空闲 GPU，最大化资源利用率
- **劣势**：rcp_size 升级时有一次性 KV Cache 搬移开销；调度决策有信息延迟（定期同步）
- **预期收益**：
  - 相比 Baseline：长序列场景端到端吞吐提升 40-60%
  - 相比 Static DCP：混合负载下吞吐提升 20-30%（短序列无损 + 长序列跨 DP 加速）
  - 相比 Static RCP：混合负载下吞吐提升 15-25%（短序列无通信开销）
  - DP 间 GPU 空转率从约 50% 降低到 10% 以下

## 附录 A：Online Softmax 分布式合并公式

### A.1 背景

当 KV Cache 分布在多个 rank 上时，每个 rank 只能对局部 KV 分片计算 attention（部分结果）。需要一种数学上等价的方法，将多个 rank 的部分结果合并为对完整 KV 的正确 attention 输出。这就是 online softmax 技巧在分布式场景下的应用，也是 FlashAttention 论文中的核心思想。

### A.2 单 rank 的局部计算

每个 rank_i 持有 KV 的第 i 个分片 `(K_i, V_i)`，独立执行 FlashAttention：

```
scores_i = Q @ K_i^T                              # 局部 attention score
O_rank_i = softmax(scores_i) @ V_i                # 局部 attention output
lse_i = log(sum(exp(scores_i)))                    # 局部 log-sum-exp（softmax 分母的对数）
```

其中 `lse_i` 记录了该分片上所有 score 的 log-sum-exp，反映了该分片与 Q 的整体相关性强度。

### A.3 跨 rank 合并公式

目标：从 `{(O_rank_i, lse_i)}` 合并出等价于对完整 KV 做 attention 的结果。

```
# Step 1: 计算全局 log-sum-exp
lse_global = log(sum(exp(lse_i) for i in all_ranks))
           = log(exp(lse_0) + exp(lse_1) + ... + exp(lse_{n-1}))

# Step 2: 计算每个 rank 的合并权重
w_i = exp(lse_i - lse_global)

# Step 3: 加权合并
O_final = sum(w_i * O_rank_i for i in all_ranks)
        = w_0 * O_rank_0 + w_1 * O_rank_1 + ... + w_{n-1} * O_rank_{n-1}
```

### A.4 正确性证明

标准 attention 的定义：

```
O = softmax(Q @ K^T) @ V = (1 / sum_all) * sum_j(exp(s_j) * V_j)
```

其中 `sum_all = sum(exp(s_j))` 是全局 softmax 分母。

将 KV 按 rank 分片后：

```
sum_all = sum(exp(s_j) for j in rank0) + sum(exp(s_j) for j in rank1) + ...
        = exp(lse_0) + exp(lse_1) + ...
        = exp(lse_global)
```

每个 rank_i 的局部输出：

```
O_rank_i = (1 / exp(lse_i)) * sum(exp(s_j) * V_j for j in rank_i)
```

因此：

```
w_i * O_rank_i = exp(lse_i - lse_global) * (1 / exp(lse_i)) * sum(exp(s_j) * V_j for j in rank_i)
               = (1 / exp(lse_global)) * sum(exp(s_j) * V_j for j in rank_i)
```

对所有 rank 求和：

```
sum(w_i * O_rank_i) = (1 / exp(lse_global)) * sum(exp(s_j) * V_j for all j)
                    = softmax(Q @ K^T) @ V
                    = O_final  ✓
```

### A.5 特殊情况：LSE = -inf

当某个 rank 不持有某请求的 KV 时（如 8.6 节中 rank2 对请求 B），或者是 pad token（如 8.6 节中 DP1 的 PAD 位置），`lse_i = -inf`：

```
w_i = exp(-inf - lse_global) = 0
```

该 rank 的输出自动被零权重消除，不影响最终结果。这也是为什么 Step 5(a) 中无 KV 的位置填 `LSE=-inf` 即可保证正确性。

### A.6 在 RCP 中的实现

在 RCP 的 ReduceScatter 流程中（对应 8.5 节 Step 5）：

1. **AllGather LSE**：每个 rank 收集所有 rank 的 `lse_i`，计算 `lse_global` 和权重 `w_i`
2. **LSE 校正**：每个 rank 将自己的局部输出乘以权重 `w_i`，得到 `w_i * O_rank_i`
3. **ReduceScatter**：跨 rank 求和（Reduce）得到 `O_final = sum(w_i * O_rank_i)`，同时将结果按 dim=0 分发（Scatter）回各 DP

这三步合在一起，对应代码中的 `cp_lse_ag_out_rs_dim0()` 函数调用。

## 附录 B：DCP GPU/NPU 后处理流程对比及 all_to_all_single 说明

### B.1 GPU 端 DCP 后处理流程（vllm）

GPU 端使用 `cp_lse_ag_out_rs`（`vllm/attention/ops/common.py`），流程如下：

```
FA 后每个 rank 持有: out_i [B, H, D], lse_i [B, H]
（H = num_heads，所有 head，对本地 KV 分片的部分结果）

Step 1: AllGather LSE (dim=0)
  收集所有 rank 的 lse → lses [dcp_size, B, H]

Step 2: correct_attn_out (Triton kernel，纯本地计算)
  计算 lse_global = log(Σ exp(lse_i))
  对 rank_i: out_i = out_i * exp(lse_i - lse_global)
  每个 rank 只对自己的 out 乘以权重

Step 3: ReduceScatter (dim=1, head 维度)
  输入: 每个 rank 的加权 out [B, H, D]
  reduce(sum): 跨 rank 求和 → Σ(w_i * O_i) = O_final
  scatter: 按 head 维度切分，rank_i 得到自己的 head 子集
  输出: [B, H/dcp_size, D]
```

特点：求和发生在通信中（reduce_scatter 隐式完成），通信 2 次（allgather LSE + reduce_scatter out）。

### B.2 NPU 端 DCP 后处理流程（vllm-ascend）

NPU 端使用 `all_to_all_single` + `npu_attention_update`（`vllm_ascend/attention/mla_cp.py`），流程如下：

```
FA 后每个 rank 持有: out_i [B, H, D], lse_i [B, H, 1]

Step 1: 拼接 output 和 LSE
  attn_out_lse = cat([out, lse], dim=-1) → [B, H, D+1]

Step 2: All-to-All (按 head 维度重分布)
  permute → all_to_all_single → permute back
  效果: rank_i 收到所有 dcp_size 个 rank 对 rank_i 的 head 的部分结果
  输出: [B, H, D+1]（内部包含 dcp_size 份待合并的结果）

Step 3: npu_attention_update (纯本地计算)
  reshape 为 [dcp_size, B, H/dcp_size, D+1]
  split 出 out 和 lse，对 dcp_size 份做 LSE 加权合并
  输出: [B, H/dcp_size, D]
```

特点：求和发生在通信后（本地 npu_attention_update），通信 1 次（all_to_all_single）。

### B.3 两者等价性

两者最终都计算 `O_final[b, h] = Σ_i w_i[b,h] * O_i[b,h]`，数学上完全等价。区别在于：

| | GPU 端 | NPU 端 |
|---|---|---|
| 先做什么 | 先本地加权（Triton kernel） | 先通信重分布（all_to_all） |
| 通信内容 | 加权后的 out + 原始 LSE | 原始 out + LSE 打包 |
| 求和位置 | 通信中（reduce_scatter） | 通信后（npu_attention_update） |
| 通信次数 | 2 次 | 1 次 |
| 依赖 | Triton kernel | NPU 专用算子 |

NPU 端选择 all_to_all 的原因：
1. NPU 没有 Triton，无法用 GPU 端的加权 kernel
2. all_to_all 把 out 和 lse 打包传输，减少通信次数
3. `npu_attention_update` 是华为优化过的专用算子，效率高

### B.4 all_to_all_single vs all_to_all

PyTorch 提供两种 all-to-all API：

```python
# all_to_all_single: 输入输出都是单个 tensor
dist.all_to_all_single(output_tensor, input_tensor,
                       output_split_sizes=None,  # None=等分, list=变长
                       input_split_sizes=None,
                       group=group)

# all_to_all: 输入输出都是 tensor list
dist.all_to_all(output_tensor_list, input_tensor_list, group=group)
```

| | all_to_all_single | all_to_all |
|---|---|---|
| 输入格式 | 单个连续 tensor | tensor list（每个 rank 一个） |
| 变长支持 | 通过 split_sizes 参数 | 通过 list 中各 tensor 大小 |
| 性能 | 更高效（连续内存） | 可能有 list 开销 |

vllm-ascend DCP 使用 `all_to_all_single` 的等分模式（`split_sizes=None`）。RCP 同样使用等分模式，因为 Q 已 pad 到 `max_rcp_reqs`，各 rank 的 tensor 大小一致。

## 附录 C：RCP 通信方案选型——Padding vs 变长 All-to-All

### C.1 问题背景

RCP 跨 DP 域工作，各 DP 独立调度，每轮 `rcp_size>1` 的请求数（`B_dist`）可能不同。例如 DP0 有 2 个 distributed 请求，DP1 只有 1 个。标准 `allgather(dim=0)` 和 `reduce_scatter(dim=0)` 要求各 rank 在操作维度上的 tensor 大小相同，`B_dist` 不等时会出错。

注意：DCP 不存在此问题。DCP 在 TP 域内工作，所有 rank 处理同一批请求，batch 维度天然一致。且 DCP 的 allgather 在 dim=1（head 维度），由模型参数固定，所有 rank 完全相等。

### C.2 方案 A：Padding + 标准等分通信（最终选择）

用户配置 `max_rcp_reqs`（每个 DP 每 step 调度执行的 `rcp_size>1` 请求数上限），各 rank 将 `Q_dist` pad 到 `[max_rcp_reqs, H, D]`，使用标准等分 allgather/reduce_scatter。

```
DP0 B_dist=2: Q_dist=[2, H, D] → 无需 pad
DP1 B_dist=1: Q_dist=[1, H, D] → pad 1 个 dummy → [2, H, D]
DP2 B_dist=2: Q_dist=[2, H, D] → 无需 pad
DP3 B_dist=2: Q_dist=[2, H, D] → 无需 pad

AllGather dim=0 → Q_ag=[8, H, D]（等分，每份 2 个）
ReduceScatter dim=0 → 每个 rank 得到 [2, H, D]
DP1 取前 1 个有效结果，丢弃 pad 位置
```

pad 位置在所有 rank 上都没有 KV → Step 3 被跳过 → 不参与 FA 计算 → Step 5 归位时 LSE=-inf → reduce 时权重 w=0 → 不影响任何有效请求的结果。

### C.3 方案 B：变长通信（未采用）

不做 padding，使用变长通信原语：
- Q 分发：`all_gatherv`（变长 allgather，vllm 已有实现 `parallel_state.py:all_gatherv`）
- 结果回收：`reduce_scatterv` 或变长 `all_to_all_single(split_sizes=...)`

```
需要前置通信: allgather B_dist 标量 → [2, 1, 2, 2]
all_gatherv → Q_ag=[7, H, D]（不规则布局）
reduce_scatterv(split_sizes=[2,1,2,2]) → 各 rank 得到不等长结果
```

### C.4 选择 Padding 方案的理由

1. **通信次数更少**：Padding 方案零额外通信次数；变长方案需要额外 1 次 allgather 交换 B_dist。RCP 场景下 Q 通信量极小（decode 阶段每个请求只有 1 个 token 的 Q），通信的主要开销是 kernel launch 和静态开销，而非通信量本身
2. **通信原语优化成熟**：标准等分 allgather/reduce_scatter/all_to_all_single 在 NCCL 和 HCCL 上都有成熟优化；变长版本（all_gatherv、reduce_scatterv）优化程度可能不足
3. **实现简单**：与现有 DCP 通信模式完全对齐，GPU/NPU 端无需引入新的通信模式
4. **索引逻辑简单**：pad 后 Q_ag 布局规则（每个 DP 固定 max_rcp_reqs 个位置），Step 3 的索引计算简单；变长方案的 Q_ag 布局不规则，索引逻辑复杂度增加
5. **pad 开销可忽略**：decode 阶段每个 token 的 Q 只有 `H*D*sizeof(dtype)` 字节（如 8×128×2=2KB），pad 几个 dummy token 的带宽浪费极小，且不参与 FA 计算

### C.5 对比总结

| 维度 | Padding 方案 | 变长通信方案 |
|------|-------------|-------------|
| 额外通信次数 | 0 | +1（allgather B_dist） |
| 通信原语 | 标准等分（优化成熟） | 变长版本（优化可能不足） |
| 带宽浪费 | pad 位置（decode 下极小） | 零 |
| 用户配置 | 需要 max_rcp_reqs | 不需要 |
| 实现复杂度 | 低 | 中高（变长索引） |
| 与 DCP 对齐 | 完全对齐 | 需要新通信模式 |
