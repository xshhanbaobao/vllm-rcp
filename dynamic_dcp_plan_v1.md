# Per-Sequence 动态 DCP V1 设计蓝图

完整方案设计见 [dynamic_dcp_plan.md](./dynamic_dcp_plan.md)，处理流程示例见 [dynamic_dcp_example.md](./dynamic_dcp_example.md)。

## 0. 方案概览

### 0.1 问题与目标

RL 推理场景（GRPO, batch_size=1024, DP2×TP8×EP16）存在两个核心瓶颈：
1. **DP 间负载不均**：DP0 的长尾序列未完成时，DP1 的 GPU 空转（仅跑 dummy batch 配合 all-reduce 同步）
2. **DP 内 decode 尾部效率低**：80% 短序列完成后，剩余 20% 长序列独占 GPU，batch 缩小，利用率骤降

动态 DCP 的目标：**让每条序列根据自身长度独立决定 KV Cache 分片范围，长序列自动利用更多 GPU（包括跨 DP 借用空闲 GPU），最大化整体吞吐。**

### 0.2 核心设计要点

**① Per-Sequence 粒度的 DCP**
- 每条序列独立维护 `dcp_size ∈ {1, 2, 4, ..., total_gpus}`
- 短序列 dcp=1（无通信开销），长序列 dcp 逐级升高（KV Cache 分散到更多卡）
- 随序列增长动态升级，不需要重启或全局切换

**② DCP over TP×DP（跨 DP 借用）**
- DCP 在 TP 通信域内操作（attention 计算不依赖模型权重，只需 Q 和 KV Cache）
- 当 dcp_size > tp_size 时，DCP group 跨越 DP 边界，借用其他 DP group 的 GPU
- 被借用卡把借用序列和自己的序列**打包**进同一个 `flash_attn_varlen_func`，无需暂停自己的工作
- 对 EP/FFN 层完全透明，DCP 只影响 attention 层内部

**③ KV Cache 即时重分布（方案 b）**
- DCP 升级时立即按新 interleave 规则重新分配所有 KV block
- 搬移通信开销极小（微秒级，NVLink 下 2MB ≈ 3.3μs），且是低频操作
- 升级后立即均衡，attention kernel 逻辑简单（无需处理混合分布）

**④ 可插拔的 DCP 决策器**
- 抽象 `DCPDecisionMaker` 接口，解耦 when/how much/who 三个决策维度
- V1 默认混合策略（Hybrid），按优先级组合三种触发条件：
  - **A. 空闲驱动**（最高优先级）：检测到 GPU 空闲（KV 空间释放）→ 立即升级最有价值的序列
  - **B. 显存压力驱动**：某卡 KV 使用率 > 85% → 升级最长序列分散压力
  - **C. 阈值兜底**：序列长度超过预设阈值 → 逐级升级
- 序列选择（who）：按 `score = current_len × estimated_remaining_len` 降序，优先升级 score 最高的序列
- 剩余长度估计：默认使用 GRPO prompt group 关联估计（同 prompt 的已完成 rollout 长度分布），fallback 到 `max_tokens - current_len`

**⑤ 渐进式借用（优化 1）**
- 不等整个 DP group 空闲，每当有序列完成释放 KV 空间，立即评估是否可以借用
- 把"借用"从离散事件变成连续过程，最大化空间利用率

**⑥ 持续重评估（优化 2）**
- 决策器每 N 步（默认 32）或每次有序列完成时自动触发
- 状态持续变化（序列完成、KV 释放），及时响应新的借用机会

**⑦ 预创建通信 Group**
- 启动时预创建所有 2 的幂次 DCP group（dcp=1,2,4,...,total_gpus）
- 运行时按需选择，避免动态创建 NCCL group 的开销
- 以 16 卡为例，总计 31 个 group，一次性创建

**⑧ Eager 模式（不支持 CUDA Graph）**
- V1 采用 Eager 模式，sub-batch 大小可任意变化，无需 padding
- DCP 升级的搬移自然插入 forward 流程，无需考虑 graph 边界
- 调试和验证更方便，出问题容易定位

**⑨ 策略可组合配置 + 静态 DCP 等价**
- 三种触发策略（空闲驱动、压力驱动、阈值兜底）可通过 `--dynamic-dcp-triggers` 自由组合
- 每种策略有独立参数，支持精细调优
- 通过参数配置可退化为等价的静态 DCP 行为（如 `--dynamic-dcp-threshold-table "0:4" --dynamic-dcp-max-dcp-size 4` 等价于静态 dcp=4），无需单独实现，方便 benchmark 对比

### 0.3 涉及的模块

| 编号 | 模块 | 核心改动 |
|------|------|---------|
| 1 | parallel_state.py | `DynamicDCPGroupManager` 预创建所有 DCP group |
| 2 | block_table.py | per-sequence DCP 元数据 + `upgrade_dcp()` block 搬移计算 |
| 3 | scheduler + kv_cache_manager | per-GPU KV 追踪 + DCP 决策集成 + 渐进式借用 + 持续重评估 |
| 4 | dcp_decision_maker.py（新增） | 决策器接口 + 混合策略 + GRPO prompt group 估计器 |
| 5 | dcp_redistributor.py（新增） | KV Cache 跨 GPU 即时重分布（方案 b） |
| 6 | flash_attn.py | 按 DCP level 分组 attention + 跨 DP 打包计算 |
| 7 | gpu_model_runner.py | KV 重分布执行 + 动态 DCP metadata 构建 |
| 8 | SchedulerOutput | 新增 per-seq DCP 信息和升级动作字段 |

---

## 1. V1 范围

- **核心功能**：per-sequence 粒度的动态 DCP，每条序列根据自身长度独立决定 DCP size
- **优化 1**：渐进式借用——不等整个 DP group 空闲，每当有序列完成释放 KV 空间，立即借用
- **优化 2**：持续重评估——每 N 步或每次有序列完成时，重新运行决策器
- **实现路径**：路径 A（Eager 模式），不支持 CUDA Graph
- **目标模型**：MoE 模型（如 DeepSeek-R1, Qwen-MoE 等）
- **目标场景**：RL 推理最高吞吐（GRPO, batch_size=1024, 一次性灌入）

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    EngineCore 主循环                              │
│                                                                  │
│  每步 decode:                                                    │
│  1. Scheduler.schedule()                                         │
│     ├─ 检测序列完成，释放 KV 空间                                  │
│     ├─ DCPDecisionMaker.decide()  ← 持续重评估（优化2）            │
│     ├─ 执行 DCP 升级：KV Cache 即时重分布（方案b）                  │
│     └─ 返回 SchedulerOutput（含 per-seq DCP 信息）                │
│  2. Executor.execute_model()                                     │
│     └─ GPUModelRunner.execute_model()                            │
│        ├─ 按 DCP level 分组构建 sub-batch                        │
│        ├─ 跨 DP 序列: all-gather query → 打包 attention → reduce  │
│        └─ TP 内序列: 标准 DCP attention                           │
│  3. Scheduler.update_from_output()                               │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 数据流

```
SchedulerOutput 新增字段:
  per_seq_dcp_size: Dict[req_id, int]       # 每条序列的当前 DCP size
  per_seq_dcp_group: Dict[req_id, List[int]] # 每条序列的 DCP GPU group
  dcp_upgrades: List[DCPUpgradeAction]       # 本步需要执行的 DCP 升级
  cross_dp_borrowed_seqs: Dict[gpu_rank, List[req_id]]  # 每张被借用卡需要处理的跨 DP 序列

GPUModelRunner 新增处理:
  1. 执行 KV Cache 重分布（如有 dcp_upgrades）
  2. 按 DCP level 分组，构建 sub-batch attention metadata
  3. 跨 DP 序列的 query 广播和 partial output 归约
```

---

## 3. 模块 1：通信 Group 管理（parallel_state.py）

### 3.1 现状

当前 vLLM 在 `init_model_parallel_group()` 中创建固定的 DCP group（`get_dcp_group()`），DCP size 在启动时确定，所有序列共享同一个 DCP group。

```python
# distributed/parallel_state.py
class GroupCoordinator:
    # 现有: 固定的 dcp group
    def get_dcp_group() -> GroupCoordinator  # 全局唯一
```

### 3.2 V1 改动

预创建所有可能的 DCP group，运行时按需选择。

```python
# 新增: DynamicDCPGroupManager
class DynamicDCPGroupManager:
    """管理所有预创建的 DCP 通信 group"""

    def __init__(self, tp_size: int, dp_size: int):
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.total_gpus = tp_size * dp_size
        # 预创建所有 2 的幂次 DCP group
        # dcp_groups[dcp_size] = {start_gpu: GroupCoordinator}
        self.dcp_groups: Dict[int, Dict[int, GroupCoordinator]] = {}
        self._init_all_groups()

    def _init_all_groups(self):
        """预创建 dcp=1, 2, 4, ..., total_gpus 的所有 group"""
        dcp_size = 1
        while dcp_size <= self.total_gpus:
            self.dcp_groups[dcp_size] = {}
            # 每个 dcp_size 下，按 stride=dcp_size 划分 group
            for start in range(0, self.total_gpus, dcp_size):
                ranks = list(range(start, start + dcp_size))
                group = init_new_process_group(ranks, backend="nccl")
                self.dcp_groups[dcp_size][start] = GroupCoordinator(
                    group=group, ranks=ranks, ...)
            dcp_size *= 2

    def get_group(self, dcp_size: int, seq_home_gpu: int) -> GroupCoordinator:
        """获取指定 DCP size 和起始 GPU 的通信 group"""
        # seq_home_gpu: 序列原始所在的 TP group 的第一张卡
        start = (seq_home_gpu // dcp_size) * dcp_size
        return self.dcp_groups[dcp_size][start]

    def get_cross_dp_query_group(self, src_tp_group: int,
                                  dst_ranks: List[int]) -> GroupCoordinator:
        """获取跨 DP 的 query 广播 group（预创建）"""
        ...
```

### 3.3 Group 数量分析

以 16 卡（tp=4, dp=4）为例：
- dcp=1: 16 个 group（每卡一个，实际不需要通信）
- dcp=2: 8 个 group
- dcp=4: 4 个 group
- dcp=8: 2 个 group
- dcp=16: 1 个 group
- 总计: 31 个 NCCL group，预创建开销在启动时一次性付出

### 3.4 关键设计点

1. **Group 复用**：同一 DCP size 的不同序列如果映射到同一个 GPU 范围，共享同一个 group
2. **跨 DP group**：当 dcp_size > tp_size 时，group 自然跨越 DP 边界
3. **与现有 DCP 兼容**：当所有序列 dcp_size 相同时，退化为现有的全局 DCP 行为

---

## 4. 模块 2：Per-Sequence DCP 元数据（block_table.py）

### 4.1 现状

```python
# v1/worker/block_table.py
class BlockTable:
    def __init__(self, ...):
        self.dcp_world_size = dcp_world_size  # 全局固定
        self.dcp_rank = dcp_rank              # 全局固定
        self.cp_kv_cache_interleave_size = ...

    def compute_slot_mapping(self, ...):
        # 使用全局 dcp_world_size 计算 virtual_block_size
        virtual_block_size = self.block_size * self.dcp_world_size
```

### 4.2 V1 改动

BlockTable 支持 per-sequence DCP size，每条序列有独立的 interleave 策略。

```python
class BlockTable:
    def __init__(self, ...):
        # 移除全局 dcp_world_size，改为 per-request
        self.per_req_dcp_size: Dict[str, int] = {}   # req_id → dcp_size
        self.per_req_dcp_group: Dict[str, List[int]] = {}  # req_id → gpu ranks

    def set_dcp_info(self, req_id: str, dcp_size: int, dcp_group: List[int]):
        """设置/更新序列的 DCP 信息"""
        self.per_req_dcp_size[req_id] = dcp_size
        self.per_req_dcp_group[req_id] = dcp_group

    def compute_slot_mapping(self, req_id: str, ...):
        """使用 per-sequence DCP size 计算 slot mapping"""
        dcp_size = self.per_req_dcp_size.get(req_id, 1)
        virtual_block_size = self.block_size * dcp_size
        # 按 interleave 规则: block i 分配到 dcp_group[i % dcp_size]
        ...

    def upgrade_dcp(self, req_id: str, old_dcp: int, new_dcp: int,
                    new_dcp_group: List[int]) -> List[BlockMoveOp]:
        """DCP 升级时，计算需要搬移的 block 列表"""
        moves = []
        for block_idx, block_id in enumerate(self.block_table[req_id]):
            old_gpu = self.per_req_dcp_group[req_id][block_idx % old_dcp]
            new_gpu = new_dcp_group[block_idx % new_dcp]
            if old_gpu != new_gpu:
                moves.append(BlockMoveOp(
                    block_id=block_id,
                    src_gpu=old_gpu,
                    dst_gpu=new_gpu,
                ))
        self.set_dcp_info(req_id, new_dcp, new_dcp_group)
        return moves

@dataclass
class BlockMoveOp:
    block_id: int
    src_gpu: int
    dst_gpu: int
```

---

## 5. 模块 3：DCP 感知的资源管理（scheduler + kv_cache_manager）

### 5.1 现状

```python
# v1/core/kv_cache_manager.py
class KVCacheManager:
    def __init__(self, ...):
        self.dcp_world_size = dcp_world_size  # 全局固定
        # block 分配不感知 per-sequence DCP

    def allocate_slots(self, request, num_tokens, ...):
        # 按全局 dcp_world_size 分配 block
        ...

# v1/core/sched/scheduler.py
class Scheduler:
    def schedule(self) -> SchedulerOutput:
        # 不感知 per-sequence DCP
        ...
```

### 5.2 V1 改动

#### 5.2.1 KVCacheManager 扩展

```python
class KVCacheManager:
    def __init__(self, ...):
        # 新增: per-GPU KV 使用量追踪
        self.per_gpu_kv_usage: Dict[int, int] = {}  # gpu_rank → used_blocks
        self.per_gpu_kv_capacity: Dict[int, int] = {}  # gpu_rank → total_blocks

    def allocate_slots_with_dcp(self, request, num_tokens,
                                 dcp_size: int, dcp_group: List[int]):
        """DCP 感知的 block 分配"""
        # block 按 interleave 规则分配到 dcp_group 中的 GPU
        # 每张 GPU 只分配 1/dcp_size 的 block
        blocks_needed = ceildiv(num_tokens, self.block_size)
        per_gpu_blocks = ceildiv(blocks_needed, dcp_size)

        for gpu_rank in dcp_group:
            if self.per_gpu_kv_usage[gpu_rank] + per_gpu_blocks > \
               self.per_gpu_kv_capacity[gpu_rank]:
                return None  # 空间不足
        # 分配并更新 per_gpu_kv_usage
        ...

    def get_per_gpu_usage(self) -> Dict[int, float]:
        """返回每张卡的 KV Cache 使用率"""
        return {gpu: used / cap
                for gpu, (used, cap) in
                zip(self.per_gpu_kv_usage.items(),
                    self.per_gpu_kv_capacity.items())}

    def get_available_kv_space(self, gpu_ranks: List[int]) -> int:
        """返回指定 GPU 集合的可用 KV block 总数"""
        return sum(self.per_gpu_kv_capacity[r] - self.per_gpu_kv_usage[r]
                   for r in gpu_ranks)

    def execute_block_moves(self, moves: List[BlockMoveOp]):
        """执行跨 GPU 的 block 搬移（方案 b 即时重分布）"""
        # 按 (src, dst) 分组，批量搬移
        # 使用 NCCL send/recv 或 all-to-all
        ...
```

#### 5.2.2 Scheduler 扩展

```python
class Scheduler:
    def __init__(self, ...):
        # 新增
        self.dcp_decision_maker = DCPDecisionMaker(config)
        self.per_seq_dcp_info: Dict[str, SeqDCPInfo] = {}
        self.reeval_interval = 32  # 重评估间隔（步数）
        self.step_count = 0
        self.sequences_just_finished: List[str] = []

    def schedule(self) -> SchedulerOutput:
        self.step_count += 1

        # === DCP 决策（优化2：持续重评估）===
        should_reeval = (
            self.step_count % self.reeval_interval == 0 or
            len(self.sequences_just_finished) > 0
        )
        dcp_upgrades = []
        if should_reeval:
            state = self._build_dcp_state()
            actions = self.dcp_decision_maker.decide(state)
            for action in actions:
                moves = self._execute_dcp_upgrade(action)
                dcp_upgrades.extend(moves)
        self.sequences_just_finished.clear()

        # === 正常调度逻辑 ===
        scheduler_output = self._do_schedule()

        # === 附加 DCP 信息到 SchedulerOutput ===
        scheduler_output.per_seq_dcp_size = {
            req_id: info.dcp_size
            for req_id, info in self.per_seq_dcp_info.items()
        }
        scheduler_output.dcp_upgrades = dcp_upgrades
        scheduler_output.cross_dp_borrowed_seqs = \
            self._compute_cross_dp_assignments()
        return scheduler_output

    def update_from_output(self, output):
        # 检测刚完成的序列
        for req_id in output.finished_requests:
            self.sequences_just_finished.append(req_id)
            # 释放 DCP 信息
            if req_id in self.per_seq_dcp_info:
                del self.per_seq_dcp_info[req_id]
        # 正常的 update 逻辑
        ...

    def _build_dcp_state(self) -> DCPState:
        """构建决策器输入"""
        return DCPState(
            sequences=[
                SeqInfo(
                    seq_id=req_id,
                    current_len=req.num_computed_tokens,
                    current_dcp=self.per_seq_dcp_info[req_id].dcp_size,
                    prompt_group_id=req.prompt_group_id,  # GRPO 用
                )
                for req_id, req in self.running_requests.items()
            ],
            gpu_kv_usage=self.kv_cache_manager.get_per_gpu_usage(),
            total_gpus=self.total_gpus,
            tp_size=self.tp_size,
            dp_size=self.dp_size,
            completed_lengths=self._get_completed_lengths(),
        )

@dataclass
class SeqDCPInfo:
    dcp_size: int
    dcp_group: List[int]  # 参与的 GPU ranks
```

---

## 6. 模块 4：DCP 决策器（DCPDecisionMaker）

### 6.1 接口定义

```python
@dataclass
class DCPState:
    sequences: List[SeqInfo]
    gpu_kv_usage: Dict[int, float]  # gpu_rank → usage ratio
    total_gpus: int
    tp_size: int
    dp_size: int
    completed_lengths: List[int]  # 已完成序列的最终长度

@dataclass
class SeqInfo:
    seq_id: str
    current_len: int
    current_dcp: int
    prompt_group_id: Optional[int]  # GRPO prompt group

@dataclass
class DCPUpgradeAction:
    seq_id: str
    new_dcp_size: int  # 2 的幂, ≤ total_gpus

class DCPDecisionMaker(ABC):
    @abstractmethod
    def decide(self, state: DCPState) -> List[DCPUpgradeAction]:
        ...
```

### 6.2 V1 默认策略：混合策略（Hybrid）

V1 实现混合策略，组合空闲驱动 + 显存压力驱动 + 阈值兜底：

```python
class HybridDCPDecisionMaker(DCPDecisionMaker):
    def __init__(self, config):
        self.high_watermark = 0.85  # KV 使用率高水位
        self.prompt_group_tracker = PromptGroupTracker()  # GRPO 估计器
        self.threshold_table = self._compute_thresholds(config)

    def decide(self, state: DCPState) -> List[DCPUpgradeAction]:
        actions = []

        # 触发条件 A（空闲驱动，优先级最高）
        idle_gpus = self._find_idle_gpus(state)
        if idle_gpus:
            actions = self._idle_driven_upgrade(state, idle_gpus)

        # 触发条件 B（显存压力驱动）
        if not actions and max(state.gpu_kv_usage.values()) > self.high_watermark:
            actions = self._pressure_driven_upgrade(state)

        # 触发条件 C（阈值兜底）
        if not actions:
            actions = self._threshold_driven_upgrade(state)

        return actions

    def _idle_driven_upgrade(self, state, idle_gpus) -> List[DCPUpgradeAction]:
        """空闲 GPU 驱动：按 score 降序选择序列升级"""
        scored_seqs = self._score_sequences(state)
        actions = []
        available_space = self._calc_available_space(idle_gpus)

        for seq in scored_seqs:
            new_dcp = self._best_dcp_for_seq(seq, available_space, state)
            if new_dcp > seq.current_dcp:
                actions.append(DCPUpgradeAction(seq.seq_id, new_dcp))
                available_space -= self._space_needed(seq, new_dcp)
            if available_space <= 0:
                break
        return actions

    def _score_sequences(self, state: DCPState) -> List[SeqInfo]:
        """按 score 降序排列，默认使用 GRPO prompt group 估计"""
        scored = []
        for seq in state.sequences:
            remaining = self.prompt_group_tracker.estimate_remaining(
                seq.prompt_group_id, seq.current_len
            )
            score = seq.current_len * remaining
            scored.append((score, seq))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored]
```

### 6.3 GRPO Prompt Group 估计器

```python
class PromptGroupTracker:
    """利用同 prompt 的 rollout 关联性估计剩余长度"""

    def __init__(self):
        # prompt_group_id → list of completed lengths
        self.completed: Dict[int, List[int]] = defaultdict(list)

    def record_completion(self, prompt_group_id: int, final_len: int):
        self.completed[prompt_group_id].append(final_len)

    def estimate_remaining(self, prompt_group_id: int,
                           current_len: int) -> int:
        """用同 prompt 已完成 rollout 估计剩余长度"""
        if prompt_group_id is None:
            return self._fallback_estimate(current_len)

        completed = self.completed.get(prompt_group_id, [])
        longer = [l for l in completed if l >= current_len]
        if longer:
            expected_final = int(np.mean(longer))
        elif completed:
            # 当前序列比所有已完成的都长，用 max_tokens 兜底
            expected_final = self.max_tokens
        else:
            return self._fallback_estimate(current_len)
        return max(expected_final - current_len, 1)

    def _fallback_estimate(self, current_len: int) -> int:
        """无 GRPO 信息时的 fallback"""
        return self.max_tokens - current_len
```

---

## 7. 模块 5：KV Cache 跨 GPU 重分布

### 7.1 方案 b 即时重分布实现

```python
class KVCacheRedistributor:
    """DCP 升级时的 KV Cache 即时重分布"""

    def __init__(self, dcp_group_manager: DynamicDCPGroupManager):
        self.group_manager = dcp_group_manager
        self.move_stream = torch.cuda.Stream()  # 独立 stream，与 compute overlap

    def redistribute(self, req_id: str, block_table: BlockTable,
                     old_dcp: int, new_dcp: int,
                     new_dcp_group: List[int]) -> None:
        """执行即时重分布"""
        # 1. 计算需要搬移的 block
        moves = block_table.upgrade_dcp(req_id, old_dcp, new_dcp, new_dcp_group)

        if not moves:
            return

        # 2. 在独立 stream 上异步执行搬移
        with torch.cuda.stream(self.move_stream):
            # 按 (src, dst) pair 分组，批量 send/recv
            grouped_moves = self._group_by_pair(moves)
            for (src, dst), block_ids in grouped_moves.items():
                self._batch_move_blocks(src, dst, block_ids)

        # 3. 同步等待搬移完成（在 attention 计算前）
        self.move_stream.synchronize()

    def _batch_move_blocks(self, src: int, dst: int,
                           block_ids: List[int]) -> None:
        """批量搬移 block: src GPU → dst GPU"""
        # 使用 NCCL point-to-point send/recv
        if torch.distributed.get_rank() == src:
            for block_id in block_ids:
                data = self._read_kv_block(block_id)  # [block_size, num_kv_heads, head_dim, 2]
                torch.distributed.send(data, dst=dst)
        elif torch.distributed.get_rank() == dst:
            for block_id in block_ids:
                data = torch.empty(...)  # 预分配接收 buffer
                torch.distributed.recv(data, src=src)
                self._write_kv_block(block_id, data)
```

### 7.2 搬移开销分析

以 DeepSeek-R1（1 KV head, head_dim=128, block_size=16, fp16）为例：
- 1 个 block = 16 × 1 × 128 × 2(K+V) × 2(bytes) = 8 KB
- 4096 tokens = 256 blocks = 2 MB
- NVLink 600 GB/s → 搬 2 MB ≈ 3.3 μs
- 一步 decode 耗时 ≈ 数毫秒 → 搬移开销可忽略

---

## 8. 模块 6：Attention Backend 分组计算（flash_attn.py）

### 8.1 现状

```python
# v1/attention/backends/flash_attn.py
class FlashAttentionImpl:
    def _forward_with_dcp(self, ...):
        # 全局统一的 DCP: all-gather query → attention → reduce-scatter
        # 所有序列共享同一个 dcp_size
```

### 8.2 V1 改动

按 DCP level 分组，每组独立调用 attention kernel。跨 DP 序列打包到被借用卡的 batch 中。

```python
class DynamicDCPAttention:
    """动态 DCP 的 attention 分组计算"""

    def forward(self, query, key, value, attn_metadata):
        """
        按 DCP level 分组执行 attention:
        1. dcp ≤ tp_size 的序列: TP group 内标准 DCP
        2. dcp > tp_size 的序列: 跨 DP 通信 + 打包计算
        """
        outputs = {}

        # 按 dcp_size 分组
        groups = self._group_by_dcp_level(attn_metadata)

        for dcp_size, seq_ids in groups.items():
            if dcp_size == 1:
                # 无 DCP 通信，本地 attention
                out = self._local_attention(query, key, value, seq_ids)
            elif dcp_size <= self.tp_size:
                # TP group 内 DCP
                out = self._tp_dcp_attention(query, key, value,
                                             seq_ids, dcp_size)
            else:
                # 跨 DP 的 DCP
                out = self._cross_dp_dcp_attention(query, key, value,
                                                    seq_ids, dcp_size)
            outputs.update(out)

        return self._merge_outputs(outputs, attn_metadata)

    def _cross_dp_dcp_attention(self, query, key, value,
                                 seq_ids, dcp_size):
        """跨 DP 的 DCP attention"""
        my_rank = get_rank()
        my_tp_group = get_tp_group()

        # 1. 源 TP group: all-gather query 到所有参与卡
        for seq_id in seq_ids:
            dcp_group = get_dcp_group(seq_id)
            remote_ranks = [r for r in dcp_group if r not in my_tp_group]
            if my_rank in get_home_tp_group(seq_id):
                # 我是源卡，广播 query
                broadcast_query(query[seq_id], remote_ranks)

        # 2. 每张卡（包括被借用卡）执行本地 partial attention
        #    被借用卡把借用序列和自己的序列打包
        local_seqs = self._get_local_seqs(my_rank)
        borrowed_seqs = self._get_borrowed_seqs(my_rank)
        all_seqs = local_seqs + borrowed_seqs

        # 打包进一次 flash_attn_varlen_func 调用
        partial_out, lse = flash_attn_varlen_func(
            q=pack_queries(all_seqs),
            k=pack_keys(all_seqs),
            v=pack_values(all_seqs),
            cu_seqlens_q=...,
            cu_seqlens_k=...,
        )

        # 3. 借用序列的 partial output reduce 回源 TP group
        for seq_id in borrowed_seqs:
            reduce_partial_output(partial_out[seq_id], lse[seq_id],
                                  dst=get_home_tp_group(seq_id))

        return outputs
```

### 8.3 关键设计点

1. **打包计算**：被借用卡把借用序列和自己 DP group 的序列打包进同一个 `flash_attn_varlen_func`，无需暂停自己的工作
2. **partial output 合并**：使用 log-sum-exp (LSE) 数学保证正确性，与现有 DCP 的 `merge_attn_states` 逻辑一致
3. **query 通信量极小**：decode 时每条序列只有 1 个 token 的 query，几百字节

---

## 9. 模块 7：GPUModelRunner 适配（gpu_model_runner.py）

### 9.1 现状

```python
# v1/worker/gpu_model_runner.py
class GPUModelRunner:
    def __init__(self, ...):
        self.dcp_local_seq_lens = ...  # 全局 DCP 的本地序列长度

    def _build_attention_metadata(self, ...):
        # 构建全局统一的 DCP attention metadata
```

### 9.2 V1 改动

```python
class GPUModelRunner:
    def __init__(self, ...):
        # 新增
        self.dynamic_dcp_attention = DynamicDCPAttention(...)
        self.kv_redistributor = KVCacheRedistributor(...)

    def execute_model(self, scheduler_output: SchedulerOutput):
        # 1. 执行 KV Cache 重分布（如有 DCP 升级）
        if scheduler_output.dcp_upgrades:
            for upgrade in scheduler_output.dcp_upgrades:
                self.kv_redistributor.redistribute(
                    upgrade.seq_id,
                    self.block_table,
                    upgrade.old_dcp,
                    upgrade.new_dcp,
                    upgrade.new_dcp_group,
                )

        # 2. 构建 per-DCP-level 的 attention metadata
        attn_metadata = self._build_dynamic_dcp_metadata(scheduler_output)

        # 3. 执行 model forward（attention 层使用动态 DCP）
        hidden_states = self.model.forward(
            input_ids, positions, attn_metadata, ...)

        return hidden_states

    def _build_dynamic_dcp_metadata(self, scheduler_output):
        """构建动态 DCP 的 attention metadata"""
        metadata = DynamicDCPAttentionMetadata(
            per_seq_dcp_size=scheduler_output.per_seq_dcp_size,
            per_seq_dcp_group=scheduler_output.per_seq_dcp_group,
            cross_dp_borrowed_seqs=scheduler_output.cross_dp_borrowed_seqs,
            # 按 DCP level 分组的 sub-batch 信息
            dcp_level_groups=self._group_seqs_by_dcp_level(scheduler_output),
        )
        return metadata
```

---

## 10. 模块 8：SchedulerOutput 扩展

### 10.1 新增字段

```python
@dataclass
class SchedulerOutput:
    # ... 现有字段 ...

    # === 动态 DCP 新增 ===
    per_seq_dcp_size: Dict[str, int] = field(default_factory=dict)
    per_seq_dcp_group: Dict[str, List[int]] = field(default_factory=dict)
    dcp_upgrades: List[DCPUpgradeAction] = field(default_factory=list)
    cross_dp_borrowed_seqs: Dict[int, List[str]] = field(default_factory=dict)

@dataclass
class DCPUpgradeAction:
    seq_id: str
    old_dcp: int
    new_dcp: int
    new_dcp_group: List[int]
```

---

## 11. 每步 Decode 完整执行流程

```
1. EngineCore.step():
   │
   ├─ Scheduler.schedule():
   │   ├─ 检查 sequences_just_finished（上一步完成的序列）
   │   ├─ 判断是否需要重评估（每 32 步 or 有序列完成）
   │   ├─ if 需要重评估:
   │   │   ├─ 构建 DCPState（per-seq 信息 + per-GPU KV 使用率）
   │   │   ├─ DCPDecisionMaker.decide() → List[DCPUpgradeAction]
   │   │   └─ 记录升级动作到 SchedulerOutput
   │   ├─ 正常调度逻辑（can_schedule, allocate_slots 等）
   │   └─ 返回 SchedulerOutput（含 DCP 信息）
   │
   ├─ Executor.execute_model(scheduler_output):
   │   └─ GPUModelRunner.execute_model():
   │       ├─ [如有升级] KV Cache 即时重分布（独立 CUDA stream）
   │       ├─ 构建 DynamicDCPAttentionMetadata
   │       ├─ Model forward:
   │       │   ├─ Embedding
   │       │   ├─ For each transformer layer:
   │       │   │   ├─ QKV Projection（标准 TP，不受 DCP 影响）
   │       │   │   ├─ K/V append 到 KV Cache（按 per-seq interleave 规则）
   │       │   │   ├─ DynamicDCPAttention.forward():
   │       │   │   │   ├─ 按 DCP level 分组
   │       │   │   │   ├─ dcp=1: 本地 attention
   │       │   │   │   ├─ dcp=2,4: TP 内 all-gather + attention + reduce-scatter
   │       │   │   │   └─ dcp=8+: 跨 DP query 广播 + 打包 attention + reduce
   │       │   │   ├─ Output Projection → TP All-Reduce
   │       │   │   └─ MoE FFN（EP all-to-all，不受 DCP 影响）
   │       │   └─ LM Head → Logits → Sampling
   │       └─ 返回 ModelRunnerOutput
   │
   └─ Scheduler.update_from_output():
       ├─ 记录完成的序列到 sequences_just_finished
       ├─ 更新 PromptGroupTracker（记录完成长度）
       └─ 释放完成序列的 DCP 资源
```

---

## 12. 配置接口

### 12.1 基础参数

```python
--dynamic-dcp                          # 启用动态 DCP（默认关闭）
--dynamic-dcp-reeval-interval 32       # 重评估间隔（步数），0 表示仅事件触发
--dynamic-dcp-max-dcp-size 0           # 允许的最大 DCP size，0 表示自动（= total_gpus）
--dynamic-dcp-min-dcp-size 1           # 允许的最小 DCP size
```

### 12.2 策略组合配置

决策器的三种触发策略可自由组合，通过逗号分隔启用多个：

```python
--dynamic-dcp-triggers idle,pressure,threshold  # 启用的触发策略（可任意组合）
```

每种策略有独立的参数：

```python
# 空闲驱动策略参数
--dynamic-dcp-idle-enabled true                # 是否启用（也可通过 triggers 控制）
--dynamic-dcp-idle-score-method grpo           # 序列评分方法: grpo / current_len / remaining_upper

# 显存压力驱动策略参数
--dynamic-dcp-pressure-enabled true
--dynamic-dcp-pressure-high-watermark 0.85     # 触发升级的 KV 使用率阈值
--dynamic-dcp-pressure-low-watermark 0.70      # 升级目标：降到此水位以下

# 阈值兜底策略参数
--dynamic-dcp-threshold-enabled true
--dynamic-dcp-threshold-table "1024:2,2048:4,4096:8"  # len:dcp 映射表
--dynamic-dcp-threshold-auto false             # true 时根据单卡 KV 容量自动计算阈值
```

### 12.3 策略组合示例

```bash
# RL 场景推荐（默认）：三策略全开
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers idle,pressure,threshold

# 仅空闲驱动（最激进，GPU 空闲即借用）
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers idle

# 仅阈值（最保守，按长度逐级升级）
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers threshold \
    --dynamic-dcp-threshold-table "1024:2,2048:4,4096:8"

# 压力 + 阈值（在线推理场景，防 OOM + 兜底）
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers pressure,threshold
```

### 12.4 静态 DCP 等价配置

动态 DCP 框架可以通过参数配置退化为等价的静态 DCP 行为，无需单独实现静态 DCP，方便对比测试：

```bash
# 等价于静态 dcp=4：所有序列从 len=0 起就是 dcp=4，且不再升级
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers threshold \
    --dynamic-dcp-threshold-table "0:4" \
    --dynamic-dcp-max-dcp-size 4

# 等价于静态 dcp=8（跨 DP）：所有序列从 len=0 起就是 dcp=8
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers threshold \
    --dynamic-dcp-threshold-table "0:8" \
    --dynamic-dcp-max-dcp-size 8

# 等价于无 DCP：所有序列始终 dcp=1
vllm serve deepseek-r1 \
    --tensor-parallel-size 8 --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-triggers threshold \
    --dynamic-dcp-threshold-table "" \
    --dynamic-dcp-max-dcp-size 1
```

**等价原理**：
- `--dynamic-dcp-threshold-table "0:N"` → 所有序列从 len=0 起立即升级到 dcp=N（等价于启动时就是 dcp=N）
- `--dynamic-dcp-max-dcp-size N` → 限制 DCP 不超过 N，不会继续升级
- 只启用 `threshold` 策略 → 不会因空闲/压力触发额外升级
- 这样动态 DCP 的代码路径完全覆盖静态 DCP 的行为，benchmark 对比时只需改参数

---

## 13. 代码修改清单

| 文件 | 改动类型 | 说明 |
|------|---------|------|
| `vllm/distributed/parallel_state.py` | 新增 | `DynamicDCPGroupManager`，预创建所有 DCP group |
| `vllm/v1/worker/block_table.py` | 修改 | per-sequence DCP 元数据，`upgrade_dcp()` 方法 |
| `vllm/v1/core/kv_cache_manager.py` | 修改 | per-GPU KV 使用量追踪，DCP 感知的 block 分配 |
| `vllm/v1/core/sched/scheduler.py` | 修改 | DCP 决策集成，持续重评估，SchedulerOutput 扩展 |
| `vllm/v1/attention/backends/flash_attn.py` | 修改 | 分组 attention，跨 DP 打包计算 |
| `vllm/v1/worker/gpu_model_runner.py` | 修改 | KV 重分布执行，动态 DCP metadata 构建 |
| `vllm/v1/engine/core.py` | 微调 | 传递 DCP 相关信息 |
| `vllm/config/parallel.py` | 新增 | 动态 DCP 配置参数 |
| `vllm/v1/core/dcp_decision_maker.py` | 新增 | 决策器接口 + 混合策略实现 |
| `vllm/v1/core/dcp_redistributor.py` | 新增 | KV Cache 跨 GPU 重分布 |
| `vllm/v1/core/prompt_group_tracker.py` | 新增 | GRPO prompt group 长度估计 |

---

## 14. 实现顺序

```
Phase 1: 基础设施（1-2 周）
  ├─ DynamicDCPGroupManager（预创建 group）
  ├─ BlockTable per-sequence DCP 支持
  ├─ KVCacheManager per-GPU 使用量追踪
  └─ 配置参数和启动流程

Phase 2: 核心功能（2-3 周）
  ├─ DCPDecisionMaker 接口 + 固定阈值策略（最简单，先跑通）
  ├─ KV Cache 即时重分布（方案 b）
  ├─ Attention 分组计算（TP 内 DCP）
  └─ SchedulerOutput 扩展 + GPUModelRunner 适配

Phase 3: 跨 DP + 优化（2-3 周）
  ├─ 跨 DP query 广播 + 打包 attention + partial output reduce
  ├─ 混合决策策略（空闲驱动 + 压力驱动 + 阈值兜底）
  ├─ 渐进式借用（优化 1）
  ├─ 持续重评估（优化 2）
  └─ GRPO PromptGroupTracker

Phase 4: 测试与调优（1-2 周）
  ├─ 单元测试（各模块独立测试）
  ├─ 集成测试（端到端 RL 场景）
  ├─ 性能 benchmark（对比静态 DCP 和无 DCP）
  └─ 参数调优（阈值、重评估间隔、高水位等）
```

---

## 15. 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| NCCL group 预创建开销大 | 启动慢 | 惰性创建：只在首次使用某 dcp_size 时创建 |
| 跨 DP attention 正确性 | 结果错误 | 先用小模型 + 小 batch 验证数值正确性 |
| KV 重分布与 compute 竞争 | 性能下降 | 独立 CUDA stream + 提前触发 |
| 决策器开销 | 调度延迟 | 控制重评估频率（32 步），决策逻辑 O(N) |
| 与现有 DCP 代码冲突 | 兼容性 | `--dynamic-dcp` 开关隔离，不影响现有路径 |

---

## 16. 方案对比样例

通过一个简化样例，对比**无 DCP**、**静态 DCP**、**动态 DCP（本方案）**三种模式的行为差异。

### 16.1 设置

```
8 张 GPU, dp=2, tp=4, MoE 模型（1 KV head）

DP0 (GPU 0-3): 4 条序列
  seq_A: 将生成 8000 tokens（长尾）
  seq_B: 将生成 6000 tokens（长尾）
  seq_C: 将生成 1000 tokens（短）
  seq_D: 将生成 800 tokens（短）

DP1 (GPU 4-7): 4 条序列
  seq_E~H: 均生成 ~500 tokens（短）
```

### 16.2 模式 A：无 DCP（baseline）

```
每卡存完整 KV Cache（1 KV head, tp=4 → 4x 复制）

时间线:
  step 0~500:    DP0 跑 4 条, DP1 跑 4 条          GPU 利用率: 8/8 = 100%
  step 500:      DP1 全部完成, GPU 4-7 开始空转
  step 500~800:  DP0 跑 4 条, DP1 跑 dummy batch    GPU 利用率: 4/8 = 50%
  step 800:      seq_D 完成
  step 1000:     seq_C 完成
  step 1000~6000: DP0 跑 2 条, DP1 跑 dummy batch   GPU 利用率: 4/8 = 50%
  step 6000:     seq_B 完成
  step 6000~8000: DP0 跑 1 条, DP1 跑 dummy batch   GPU 利用率: 4/8 = 50%
  step 8000:     全部完成

KV Cache 瓶颈:
  GPU 0 存储: seq_A(8K) + seq_B(6K) + seq_C(1K) + seq_D(0.8K) = 15.8K tokens 全量 KV
  → 4x 复制，每卡都存 15.8K tokens，显存压力大

GPU 空闲统计:
  GPU 4-7 空闲时间: step 500 ~ 8000 = 7500 步
  总 GPU·步 = 8 × 8000 = 64000
  有效 GPU·步 = 4 × 8000 + 4 × 500 = 34000
  利用率 ≈ 53%
```

### 16.3 模式 B：静态 DCP（dcp=4，当前 vLLM）

```
KV Cache 在 TP group 内 4 路分片（dcp=4, 无复制）
每卡只存 1/4 KV Cache → 显存压力降为 1/4

时间线:
  step 0~500:    DP0 跑 4 条(dcp=4), DP1 跑 4 条(dcp=4)   GPU 利用率: 8/8 = 100%
  step 500:      DP1 全部完成, GPU 4-7 开始空转
  step 500~8000: DP0 跑剩余序列(dcp=4), DP1 跑 dummy batch  GPU 利用率: 4/8 = 50%
  step 8000:     全部完成

优势 vs 无 DCP:
  ✓ KV Cache 显存降为 1/4，可以支持更大 batch 或更长序列
  ✓ 每卡 attention 计算量降为 1/4（但增加 all-gather/reduce-scatter 通信）

局限:
  ✗ DCP 局限在 TP group 内（4 卡），无法利用 GPU 4-7
  ✗ GPU 4-7 从 step 500 开始空转，与无 DCP 一样
  ✗ 所有序列统一 dcp=4，短序列也付出 DCP 通信开销

GPU 空闲统计:
  GPU 4-7 空闲时间: step 500 ~ 8000 = 7500 步（与无 DCP 相同）
  利用率 ≈ 53%（与无 DCP 相同）
```

### 16.4 模式 C：假设静态 DCP（dcp=8，跨 DP）

当前 vLLM 的静态 DCP 局限在 TP group 内（tp=4 时 max dcp=4），无法设 dcp=8。这里假设静态 DCP 也支持跨 DP（所有序列统一 dcp=8），用于对比分析。等价配置：`--dynamic-dcp-triggers threshold --dynamic-dcp-threshold-table "0:8" --dynamic-dcp-max-dcp-size 8`

```
所有序列从一开始就 dcp=8，KV Cache 分片到全部 8 卡

时间线:
  step 0~500:    所有 8 条序列 dcp=8
                 每条序列的 KV Cache 分片到 8 卡，每卡存 1/8
                 每步 attention: 8 卡 all-gather query + partial attention + reduce-scatter
                 GPU 利用率: 8/8 = 100%

  step 500:      DP1 的 seq_E~H 完成，释放 KV 空间
                 DP0 的 4 条序列继续 dcp=8

  step 500~800:  seq_A(dcp=8) + seq_B(dcp=8) + seq_C(dcp=8) + seq_D(dcp=8)
                 全部 8 卡参与所有序列的 attention
                 GPU 利用率: 8/8 = 100%

  step 800:      seq_D 完成
  step 1000:     seq_C 完成
  step 1000~6000: seq_A(dcp=8) + seq_B(dcp=8), 8 卡参与
                  GPU 利用率: 8/8 = 100%
  step 6000~8000: seq_A(dcp=8), 8 卡参与
                  GPU 利用率: 8/8 = 100%
  step 8000:     全部完成

GPU 空闲统计:
  GPU 4-7 空闲时间: 0 步
  利用率 ≈ 100%

问题——短序列的无谓通信开销:
  step 0~500 期间，8 条序列 × 每步 8 卡 all-gather + reduce-scatter
  seq_E~H 只有 500 tokens，dcp=8 意味着每卡只存 ~63 tokens 的 KV
  → attention 计算量极小，但 8 卡通信开销是固定的（kernel launch + NCCL 延迟）
  → 通信延迟 > 计算时间，通信成为瓶颈
  → 短序列用 dcp=8 是"杀鸡用牛刀"，净效果为负

  量化估算（step 0~500 阶段）:
    dcp=1 时: 无 DCP 通信，每步 attention 纯计算
    dcp=8 时: 每步 8 条序列 × (all-gather + reduce-scatter) = 16 次 collective
    NCCL collective 最小延迟 ~5-10μs/次，16 次 ≈ 80-160μs 额外开销/步
    短序列 attention 计算本身可能只需 ~10-50μs
    → 通信开销是计算的 2-16 倍，严重拖慢 step 0~500 阶段
```

### 16.5 模式 D：动态 DCP（本方案）

```
per-sequence DCP, 混合策略, 渐进式借用

时间线:
  step 0~500:    所有序列 dcp=1, DP0 跑 4 条, DP1 跑 4 条
                 GPU 利用率: 8/8 = 100%

  step 500:      DP1 全部完成, GPU 4-7 KV 空间释放
                 决策器立即触发（空闲驱动）:
                   score(seq_A) = 500 × 7500 = 3750000  ← 最高，优先升级
                   score(seq_B) = 500 × 5500 = 2750000
                 → seq_A 升级 dcp=8（跨 DP, 全部 8 卡）
                 → seq_B 升级 dcp=8（跨 DP, 全部 8 卡）
                 KV Cache 即时重分布: 每卡搬 ~250 tokens KV ≈ 几十 KB, 微秒级完成

  step 500~800:  seq_A(dcp=8) + seq_B(dcp=8) + seq_C(dcp=1) + seq_D(dcp=1)
                 GPU 0-3: 本地 attention(seq_C,D) + partial attention(seq_A,B 的 1/8)
                 GPU 4-7: partial attention(seq_A,B 的 1/8)
                 GPU 利用率: 8/8 = 100%

  step 800:      seq_D 完成, 释放少量 KV 空间
  step 1000:     seq_C 完成, 释放少量 KV 空间
                 GPU 0-3 现在只跑 seq_A(dcp=8) + seq_B(dcp=8) 的 partial attention

  step 1000~6000: seq_A(dcp=8) + seq_B(dcp=8), 全部 8 卡参与
                  每卡只存 1/8 KV, 每卡只算 1/8 attention
                  GPU 利用率: 8/8 = 100%

  step 6000:     seq_B 完成, 释放 KV 空间
                 只剩 seq_A(dcp=8), 8 卡全部为 seq_A 服务

  step 6000~8000: seq_A(dcp=8), 8 卡并行
                  GPU 利用率: 8/8 = 100%

  step 8000:     全部完成

GPU 空闲统计:
  GPU 4-7 空闲时间: 0 步（从 step 500 起立即被借用）
  总 GPU·步 = 8 × 8000 = 64000
  有效 GPU·步 ≈ 64000（几乎无空闲）
  利用率 ≈ 100%
```

### 16.6 四种模式对比

```
                        无 DCP          静态 DCP(dcp=4)    静态 DCP(dcp=8)    动态 DCP(本方案)
                        ──────          ───────────────    ───────────────    ────────────────
GPU 利用率               ~53%            ~53%               ~100%              ~100%
GPU 4-7 空闲步数         7500            7500               0                  0
每卡 KV 存储(峰值)       全量(15.8K)     1/4(~4K)           1/8(~2K)           1/8(~2K)
seq_A 每步 attention     1 卡全量计算     4 卡各算 1/4       8 卡各算 1/8       8 卡各算 1/8
seq_A decode 速度        1x              ~2-3x              ~4-6x              ~4-6x
跨 DP 利用空闲 GPU       ✗               ✗                  ✓(但始终跨DP)       ✓(按需跨DP)
短序列额外通信开销        无              有(统一 dcp=4)      大(统一 dcp=8)      无(dcp=1)
step 0~500 效率          最优(无通信)     较差(无谓dcp=4)     最差(无谓dcp=8)     最优(无通信)
需要跨 DP DCP 支持       ✗               ✗                  ✓                  ✓
```

### 16.7 动态 DCP vs 静态 DCP(dcp=8) 的核心差异

静态 dcp=8 在 GPU 利用率上与动态 DCP 持平（都是 ~100%），但动态 DCP 仍有明确优势：

1. **短序列零通信开销**：step 0~500 期间 8 条短序列用 dcp=1，纯本地计算；静态 dcp=8 对所有序列强制 8 卡通信，短序列的通信延迟远超计算时间
2. **早期阶段更快**：step 0~500 是所有序列并行的高吞吐阶段，动态 DCP 在此阶段无 DCP 通信开销，每步 decode 更快；静态 dcp=8 每步都有 16 次 collective 通信
3. **灵活适配**：不同序列按需分配 DCP level，中等长度序列用 dcp=2 或 dcp=4 即可，不必全部拉到 dcp=8
4. **DP 独立性保留**：step 0~500 期间两个 DP group 完全独立运行，只在需要时才跨 DP；静态 dcp=8 从一开始就打破 DP 独立性

**结论**：静态 dcp=8 是"全程高 DCP"，在短序列阶段付出不必要的通信代价；动态 DCP 是"按需升级"，短序列快、长序列也快，整体吞吐更优。

### 16.8 关键收益总结

1. **GPU 利用率从 ~53% 提升到 ~100%**：DP1 完成后 GPU 4-7 立即被借用，零空闲
2. **长序列 decode 加速 4-6x**：dcp=8 时每卡只算 1/8 attention，8 卡并行
3. **KV Cache 峰值显存降低**：动态分片，长序列 KV 均摊到 8 卡，每卡峰值仅 1/8
4. **短序列零额外开销**：dcp=1 时无 DCP 通信，不像静态 DCP 对所有序列统一加通信
5. **渐进式借用**：不等 DP1 全部完成，每释放一份 KV 空间就立即借用
