# Dynamic DCP Code Review

## 审查概要

- **需求文档**: `dynamic_dcp_plan_v1.md`
- **实现文档**: `dynamic_dcp_implementation_doc.md`
- **审查范围**: 9 个修改文件 + 3 个新增文件 + 5 个测试文件
- **审查结论**: 整体架构与需求文档一致，核心功能已实现。经深入代码审查后发现初始 review 中部分 "Critical Bug" 为误报（代码实际正确），真正需要修复的问题已全部修复。

---

## 一、需求覆盖度检查

| 需求项 | 状态 | 说明 |
|--------|------|------|
| ① Per-Sequence 粒度 DCP | ✅ 已实现 | BlockTable、Scheduler、DecisionMaker 均支持 per-seq DCP |
| ② DCP over TP×DP（跨 DP 借用） | ✅ 已实现 | `cp_lse_ag_out_rs` 在 line 19 已导入，`_cross_dp_dcp_attention` 完整实现 |
| ③ KV Cache 即时重分布（方案 b） | ✅ 已实现 | `KVCacheRedistributor` 通过 NCCL send/recv 执行 block 迁移 |
| ④ 可插拔决策器 | ✅ 已实现 | ABC 基类 + Threshold + Hybrid 三个实现 |
| ⑤ 渐进式借用（优化 1） | ✅ 已实现 | 空闲驱动策略在每次有序列完成时触发评估 |
| ⑥ 持续重评估（优化 2） | ✅ 已实现 | `_dcp_step_counter` + 事件触发双机制 |
| ⑦ 预创建通信 Group | ✅ 已实现 | `init_model_parallel_group` 返回单个 `GroupCoordinator`，代码正确 |
| ⑧ Eager 模式 | ✅ 已实现 | 无 CUDA Graph 依赖 |
| ⑨ 策略可组合 + 静态 DCP 等价 | ✅ 已实现 | `--dynamic-dcp-triggers` 支持自由组合 |
| 配置参数（12.1-12.4） | ✅ 已实现 | 9 个 CLI 参数全部对应 |

---

## 二、初始 Review 误报澄清

经深入代码审查，以下初始 review 中标记的 bug 实际为误报：

1. **原 Critical Bug #1** (`parallel_state.py` 返回值索引): `init_model_parallel_group()` 返回单个 `GroupCoordinator`（非列表），代码正确。
2. **原 Critical Bug #2** (`flash_attn.py` 缺少导入): `cp_lse_ag_out_rs` 在文件 line 19 已导入，代码正确。
3. **原 Medium Bug #4** (`coordinator.get_blocks()` 不存在): `KVCacheCoordinator.get_blocks()` 在 `kv_cache_coordinator.py:199` 已定义，代码正确。
4. **原 Medium Bug #8** (`_forward_with_dcp` 参数不匹配): `_forward_with_dcp` 签名包含 `q_descale`/`k_descale`/`v_descale` 可选参数，代码正确。

---

## 三、已修复的实际问题

### Fix #1: `block_table.py` — `my_global_rank` 延迟初始化 [已修复]

`__init__` 中 `get_world_group()` 可能在分布式初始化前调用。改为 lazy property，首次访问时解析。

### Fix #2: `scheduler.py` — `data_parallel_rank` 空值保护 [已修复]

`dp_rank = self.parallel_config.data_parallel_rank` 可能为 `None`，添加 `or 0` 兜底。

### Fix #3: `scheduler.py` — DCP 升级后调用 `redistribute_usage` [已修复]

升级决策执行后，现在正确调用 `kv_cache_manager.redistribute_usage()` 更新 per-GPU block 计数。

### Fix #4: `kv_cache_manager.py` — `redistribute_usage` 整数除法精度 [已修复]

改为精确分配：前 N 个 GPU 分 `num_blocks // dcp_size + 1`（余数部分），其余分 `num_blocks // dcp_size`。

### Fix #5: `kv_cache_manager.py` — 添加 per-GPU 容量准入控制 [已修复]

新增 `check_per_gpu_capacity()` 方法，检查 DCP group 中每张 GPU 是否有足够空间。

### Fix #6: `prompt_group_tracker.py` — `list.pop(0)` → `deque.popleft()` [已修复]

`_group_order` 改为 `collections.deque`，O(1) 出队。同时修复 `clear_group()` 未清理 `_group_order` 的问题。

### Fix #7: `dcp_redistributor.py` — NCCL send/recv 排序保证 [已修复]

`execute_moves` 中按 `sorted(grouped.keys())` 遍历，确保所有 rank 以相同顺序处理 (src, dst) 对。

### Fix #8: `config/parallel.py` — 配置校验增强 [已修复]

- 新增 `idle_score_method` 枚举校验（仅允许 grpo/current_len/remaining_upper）
- 新增 `max_dcp_size` 整除 `total_gpus` 校验

### Fix #9: `dcp_decision_maker.py` — 决策器代价估算优化 [已修复]

- 空闲驱动策略：改用序列长度加权的 GPU 使用率份额估算代价
- 压力驱动策略：改用序列长度加权的份额估算（替代均匀分摊假设）

---

## 四、测试覆盖度（修复后）

| 模块 | 单元测试 | 说明 |
|------|---------|------|
| DCPDecisionMaker | 15 个 | 三种策略 + 边界情况 + 长度加权代价估算 |
| PromptGroupTracker | 7 个 | 基本估算 + 回退 + 清理 + deque 验证 + clear_group 修复验证 |
| KVCacheManager DCP | 11 个 | per-GPU 追踪 + redistribute 余数处理 + 容量准入控制 |
| BlockTable DCP | 11 个 | move/swap/add + slot mapping + lazy rank + 多级升级 |
| KVCacheRedistributor | 3 个 | 排序保证 + 空列表 + 分组验证（mock-based） |
| **总计** | **49 个** | 全部通过 |

---

## 五、仍需关注的后续事项

1. FlashAttn `_forward_dynamic_dcp` 路径无单元测试（需 GPU 环境）
2. Scheduler `_evaluate_dcp_upgrades` 无独立单元测试
3. 集成测试未验证 DCP 升级是否真正触发（只验证 server 能启动）
4. 分组 attention 的 kernel launch 开销在 DCP size 种类多时可能显著
