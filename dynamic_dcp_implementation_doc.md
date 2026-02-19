# Dynamic DCP (Decode Context Parallelism) 实现文档

## 一、整体方案概述

### 1.1 背景与动机

vLLM 原有的 Decode Context Parallelism (DCP) 采用静态配置：所有序列使用相同的 `decode_context_parallel_size`，将 KV Cache 均匀分散到多个 GPU。这在混合负载场景（大量短序列 + 少量长序列）下存在资源浪费——短序列不需要多卡存储 KV Cache，却被迫占用多卡资源。

Dynamic DCP 允许每个序列在运行时独立选择 DCP 大小：短序列保持 dcp=1（单卡），长序列随着生成长度增长逐步升级到 dcp=2、4、8 等，将 KV Cache 动态扩展到更多 GPU。

### 1.2 核心设计思路

1. **按需升级**：序列初始 dcp=1，根据长度增长、GPU 压力、空闲资源等条件触发升级
2. **三级触发策略**：idle（空闲驱动）> pressure（压力驱动）> threshold（阈值驱动），优先级递减
3. **GRPO 感知**：通过 PromptGroupTracker 追踪同组 rollout 的完成长度，估算剩余生成量，优化升级决策
4. **物理 KV 迁移**：升级时通过 NCCL send/recv 将 KV block 从源 GPU 迁移到目标 GPU
5. **预创建通信组**：启动时预创建所有 power-of-2 大小的 NCCL 组，避免运行时创建开销

### 1.3 模块总览

| 模块 | 文件 | 职责 |
|------|------|------|
| 配置层 | `config/parallel.py`, `engine/arg_utils.py` | 定义 Dynamic DCP 参数与校验 |
| 决策层 | `v1/core/dcp_decision_maker.py` | 策略模式，决定何时/如何升级序列的 DCP |
| Prompt 追踪 | `v1/core/prompt_group_tracker.py` | GRPO 场景下追踪同组 rollout 完成长度 |
| 通信组管理 | `distributed/parallel_state.py` | 预创建/管理 Dynamic DCP NCCL 组 |
| KV Cache 管理 | `v1/core/kv_cache_manager.py` | Per-GPU KV block 使用量追踪与再分配 |
| 调度集成 | `v1/core/sched/scheduler.py` | 周期性评估升级、生成 DCPUpgradeAction |
| 调度输出 | `v1/core/sched/output.py` | 定义 DCPUpgradeAction 与扩展 SchedulerOutput |
| Block 迁移 | `v1/core/dcp_redistributor.py` | 执行物理 KV block 的 NCCL 迁移 |
| Worker 层 | `v1/worker/block_table.py` | Per-request DCP 追踪、slot mapping、block move 计算 |
| 模型执行 | `v1/worker/gpu_model_runner.py` | 执行迁移、传播 DCP 元数据到 attention |
| Attention | `v1/attention/backends/flash_attn.py` | 使用 per-seq DCP group 执行 attention |
| 可视化 | `tools/sched_visualizer/` | 调度可视化工具包 |

## 二、配置层

### 2.1 ParallelConfig 扩展 (`vllm/config/parallel.py`)

新增 10 个配置字段：

```python
dynamic_dcp: bool = False                          # 总开关
dynamic_dcp_triggers: str = "idle,pressure,threshold"  # 启用的触发策略
dynamic_dcp_reeval_interval: int = 32              # 每隔多少 decode step 重新评估
dynamic_dcp_max_dcp_size: int = 0                  # 最大 DCP（0=auto=total_gpus）
dynamic_dcp_min_dcp_size: int = 1                  # 最小 DCP
dynamic_dcp_pressure_high_watermark: float = 0.85  # 压力触发阈值
dynamic_dcp_pressure_low_watermark: float = 0.70   # 压力缓解目标
dynamic_dcp_threshold_table: str = "1024:2,2048:4,4096:8"  # 长度→DCP 映射表
dynamic_dcp_idle_score_method: str = "grpo"         # 空闲触发的评分方法
```

校验逻辑：启用时要求 `decode_context_parallel_size=1`（禁用静态 DCP），max/min 必须是 2 的幂，min ≤ max，high_watermark > low_watermark。此外还校验：
- `idle_score_method` 必须为 `grpo`、`current_len`、`remaining_upper` 之一
- `max_dcp_size`（非零时）必须能整除 `total_gpus`

### 2.2 CLI 参数 (`vllm/engine/arg_utils.py`)

在 `EngineArgs` 中添加对应的 9 个 `--dynamic-dcp-*` 命令行参数，并在 `_override_v1_engine_args` 中执行与 `ParallelConfig.__post_init__` 一致的校验。

## 三、决策层

### 3.1 核心数据结构 (`v1/core/dcp_decision_maker.py`)

```python
@dataclass
class SeqInfo:          # 单序列快照
    seq_id: str; current_len: int; current_dcp: int
    home_gpu: int; prompt_group_id: int | None

@dataclass
class SeqDCPInfo:       # 序列 DCP 状态
    dcp_size: int; dcp_group: list[int]

@dataclass
class DCPState:         # 系统级快照（传给决策器）
    sequences: list[SeqInfo]; per_gpu_kv_usage: dict[int, float]
    total_gpus: int; tp_size: int; dp_size: int

@dataclass
class DCPUpgradeDecision:  # 决策输出
    seq_id: str; new_dcp_size: int
```

### 3.2 策略模式

**抽象基类 `DCPDecisionMaker`**：定义 `decide(state) -> list[DCPUpgradeDecision]` 接口。

**ThresholdDCPDecisionMaker**：简单长度阈值策略，解析 `"1024:2,2048:4"` 格式的映射表，序列长度超过阈值即升级。用于测试和基线对比。

**HybridDCPDecisionMaker**（生产策略）：按优先级组合三种触发器：

1. **Idle-driven（空闲驱动）**：
   - 找到 KV 使用率 < 10% 的 GPU
   - 对 dcp=1 的序列按 `current_len × estimated_remaining` 评分
   - 贪心选择最高分序列升级，支持多级跳跃（1→4 或 1→8）
   - 代价估算使用按序列长度加权的 GPU 使用率份额（`home_usage × seq_len / total_len_on_home`），而非整个 GPU 使用率
   - 通过容量预算确保不超载目标 GPU

2. **Pressure-driven（压力驱动）**：
   - 当最大 GPU KV 使用率 > high_watermark (0.85) 时触发
   - 选择最长序列，将其 DCP 翻倍
   - 序列贡献估算使用按序列长度加权的份额（`home_usage × seq_len / total_len_on_home`），而非均匀分摊
   - 循环直到预估使用率降到 low_watermark (0.70) 以下

3. **Threshold-driven（阈值驱动）**：
   - 回退到长度阈值表匹配

### 3.3 PromptGroupTracker (`v1/core/prompt_group_tracker.py`)

为 GRPO 场景设计，追踪同一 prompt group 内已完成 rollout 的最终长度：

- `record_completion(group_id, final_len)`：记录完成的 rollout
- `estimate_remaining(group_id, current_len)`：用已完成且长度 ≥ current_len 的 rollout 均值估算剩余长度
- 无数据时回退到 `max_tokens - current_len`
- `_group_order` 使用 `collections.deque`（非 list），支持 O(1) 的 LRU 驱逐
- `clear_group()` 同步清理 `_group_order` 中的对应条目，防止残留

## 四、通信组管理 (`distributed/parallel_state.py`)

### 4.1 DynamicDCPGroupManager

启动时预创建所有 power-of-2 大小的 NCCL 通信组，避免运行时创建开销。

- 组的 key 为 `(dcp_size, start_gpu)`，其中 start_gpu 按 dcp_size 对齐
- 例如 8 GPU 系统：dcp=2 创建 (0,1), (2,3), (4,5), (6,7) 四个组；dcp=4 创建 (0,1,2,3), (4,5,6,7) 两个组
- `get_group(dcp_size, home_gpu)` → 返回对应的 `GroupCoordinator`
- `get_dcp_group_ranks(dcp_size, home_gpu)` → 返回 GPU rank 列表
- `is_cross_dp(dcp_size)` → 判断 DCP 组是否跨越 DP 边界（dcp_size > tp_size）

全局变量 `_DYNAMIC_DCP_MANAGER` 在 `initialize_model_parallel()` 中创建，`destroy_model_parallel()` 中销毁。

## 五、KV Cache 管理 (`v1/core/kv_cache_manager.py`)

### 5.1 Per-GPU 使用量追踪

新增实例变量：
- `_per_gpu_kv_blocks: dict[int, int]` — 每个 GPU 当前使用的 KV block 数
- `_per_gpu_kv_capacity: dict[int, int]` — 每个 GPU 的 KV block 总容量
- `_req_dcp_info: dict[str, SeqDCPInfo]` — 每个请求的 DCP 状态

关键方法：
- `init_per_gpu_tracking(total_gpus, blocks_per_gpu)` — 初始化追踪
- `get_per_gpu_usage() -> dict[int, float]` — 返回使用率，供决策器使用
- `check_per_gpu_capacity(dcp_group, blocks_needed) -> bool` — 检查 DCP 组内每个 GPU 是否有足够容量容纳其份额的 block（含精确余数分配）
- `redistribute_usage(home_gpu, old_dcp, new_dcp, num_blocks)` — DCP 升级时重新分配 block 计数；采用精确余数分配（前 N 个 GPU 各多分 1 block，N = num_blocks % dcp_size）

### 5.2 DCP 感知的 Block 分配

`allocate_slots()` 修改：新分配的 block 按 interleave 规则分配到 DCP group 的各 GPU（block_i → group[i % dcp_size]），更新对应 GPU 的使用计数。

`free()` 修改：释放时按 DCP group 反向扣减各 GPU 的使用计数。

## 六、调度集成 (`v1/core/sched/scheduler.py`)

### 6.1 初始化

- 创建 `HybridDCPDecisionMaker`（传入配置的 triggers、watermarks、threshold_table 等）
- 维护 `_per_seq_dcp_info: dict[str, SeqDCPInfo]` — 所有运行中序列的 DCP 状态
- `_dcp_step_counter` 计数器，每 `reeval_interval` 步触发一次评估

### 6.2 核心方法 `_evaluate_dcp_upgrades(scheduler_output)`

调用时机：`schedule()` 构建完 batch 之后。

流程：
1. 检查是否需要重新评估（周期性 or 事件触发）
2. 确保所有 running 请求都有 DCP info（新请求默认 dcp=1，`data_parallel_rank` 使用 `or 0` 空值保护）
3. 构建 `DCPState`：从 running 请求收集 `SeqInfo`，从 KVCacheManager 获取 per-GPU 使用率
4. 调用 `decision_maker.decide(state)` 获取升级决策
5. 将 `DCPUpgradeDecision` 转换为 `DCPUpgradeAction`（计算新的 dcp_group ranks）
6. 更新内部 `_per_seq_dcp_info`，同步 KVCacheManager 的 `set_request_dcp_info`，并调用 `redistribute_usage` 重新分配 per-GPU block 计数
7. 将 `per_seq_dcp_size`、`per_seq_dcp_group`、`dcp_upgrades` 附加到 `SchedulerOutput`

### 6.3 请求完成处理

在 `update_from_output()` 中，请求完成时：
- 调用 `prompt_group_tracker.record_completion()` 记录最终长度
- 清理 `_per_seq_dcp_info` 中的条目

## 七、调度输出 (`v1/core/sched/output.py`)

新增数据结构：

```python
@dataclass
class DCPUpgradeAction:
    seq_id: str
    old_dcp_size: int
    new_dcp_size: int
    new_dcp_group: list[int]
```

`SchedulerOutput` 新增 4 个字段：
- `per_seq_dcp_size: dict[str, int] | None` — 每个序列的当前 DCP 大小
- `per_seq_dcp_group: dict[str, list[int]] | None` — 每个序列的 GPU rank 列表
- `dcp_upgrades: list[DCPUpgradeAction] | None` — 本步需要执行的升级动作
- `cross_dp_borrowed_seqs: dict[int, list[str]] | None` — 跨 DP 借用的序列

## 八、物理 KV 迁移 (`v1/core/dcp_redistributor.py`)

### 8.1 KVCacheRedistributor

- 初始化时创建专用 `move_stream`（CUDA stream），用于与计算重叠
- `execute_moves(moves, kv_caches, block_size)`：按 (src, dst) 对分组，按 `sorted(grouped.keys())` 遍历确保所有 rank 以相同顺序处理 (src, dst) 对（防止 NCCL 死锁），在 move_stream 上执行，最后同步
- `_batch_move(src, dst, block_ids, kv_caches)`：对每个 layer 的每个 block，使用 NCCL `send/recv` 传输。直接 recv 到目标 kv_cache slot，避免额外拷贝
- 通过 `DynamicDCPGroupManager` 获取 NCCL process group

## 九、Worker 层

### 9.1 BlockTable (`v1/worker/block_table.py`)

新增：
- `per_req_dcp_size: np.ndarray` — 每行（每请求）的 DCP 大小
- `per_req_dcp_group: dict[int, list[int]]` — 每行的 GPU rank 列表
- `BlockMoveOp(block_id, src_gpu, dst_gpu)` — 描述单个 block 的迁移操作
- `my_global_rank` 改为 lazy property（延迟初始化），避免 BlockTable 在分布式初始化前构造时获取错误 rank；首次访问时从 `get_world_group()` 解析，失败则回退到 0

关键方法：
- `compute_block_moves(row_idx, old/new_dcp, old/new_group) -> list[BlockMoveOp]`：按 interleave 规则（block_i → group[i % dcp_size]）计算哪些 block 需要从旧 GPU 迁移到新 GPU
- `_compute_slot_mapping_per_seq_dcp()`：当 batch 中存在不同 DCP 大小的序列时，使用向量化 numpy 计算每个 token 的 slot mapping，考虑 virtual block size = physical_block_size × dcp_size

### 9.2 GPUModelRunner (`v1/worker/gpu_model_runner.py`)

- 初始化时检查 `parallel_config.dynamic_dcp`，创建 `KVCacheRedistributor`
- 收到 `SchedulerOutput` 后：
  1. 执行 `dcp_upgrades` 中的 block 迁移（调用 `KVCacheRedistributor.execute_moves`）
  2. 更新 `BlockTable` 中的 per-req DCP info
  3. 构建 attention metadata 时，将 `per_seq_dcp_size/group` 传入 `dynamic_dcp_groups` 字段

## 十、Attention 层 (`v1/attention/backends/flash_attn.py`)

FlashAttention 后端通过 attention metadata 中的 `dynamic_dcp_groups` 字段获取每个序列的 DCP 组信息，在执行 attention 计算时按序列的实际 DCP 配置进行 KV cache 访问。

## 十一、测试覆盖

| 测试文件 | 覆盖内容 | 测试数 |
|----------|----------|--------|
| `test_dcp_decision_maker.py` | 三种触发器、多级升级、跨 DP、长度加权代价 | 15 |
| `test_kv_cache_manager_dynamic_dcp.py` | Per-GPU 追踪、redistribute 余数、容量准入 | 12 |
| `test_prompt_group_tracker.py` | 基本估算、回退、清理、deque 验证 | 7 |
| `test_block_table_dynamic_dcp.py` | BlockMoveOp、slot mapping、lazy rank、多级升级 | 12 |
| `test_dcp_redistributor.py` | 排序保证、空列表、分组验证 | 3 |
| `test_dynamic_dcp.py` | 多 GPU 集成测试 | 3 |

## 十二、Benchmark (`benchmarks/dynamic_dcp_benchmark.py`)

对比四种配置：no_dcp、static_dcp_4、static_dcp_8、dynamic_dcp。生成双峰数据集（70% 短序列 128-512 tokens，30% 长序列 2048-8192 tokens），启动 vLLM server 运行 benchmark_serving.py，输出对比表格。

## 十三、数据流总览

```
用户请求到达
  → Scheduler.schedule() 构建 batch
  → Scheduler._evaluate_dcp_upgrades():
       构建 DCPState（序列信息 + KVCacheManager per-GPU 使用率）
       → HybridDCPDecisionMaker.decide() 返回升级决策
       → 转换为 DCPUpgradeAction，更新内部状态
       → 附加到 SchedulerOutput
  → SchedulerOutput 发送到 GPUModelRunner
  → GPUModelRunner:
       执行 block 迁移（KVCacheRedistributor → NCCL send/recv）
       → 更新 BlockTable per-req DCP info
       → BlockTable.compute_slot_mapping 按 per-seq DCP 计算 slot
       → 填充 attention metadata 的 dynamic_dcp_groups
  → FlashAttention 按 per-seq DCP group 执行 attention
  → 生成结果返回
```
