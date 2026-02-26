# RCP 调度器模块详细设计

> 返回 [主文档](./rcp_design_main.md)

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

## RCP 调度输出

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

> 配置参数定义请参考 [RCP 配置模块](./rcp_config.md)
