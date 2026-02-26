# KV Cache 管理模块详细设计

> 返回 [主文档](./rcp_design_main.md)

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

## RCP 通信原语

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

## RCP Worker 协调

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

> RCP 调度模块设计详见 [RCP 调度器模块](./rcp_scheduler.md)
