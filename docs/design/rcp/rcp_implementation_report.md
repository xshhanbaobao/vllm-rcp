# RCP 实现总结报告

## 1. 实现范围

本次实现覆盖了 `docs/design/rcp` 中定义的 RCP 主链路：

- 配置与 CLI 参数
- Scheduler 决策与输出
- Attention 执行链路接入
- RCP 通信域初始化
- Worker 侧 KV 迁移协调
- vllm-ascend 接入点
- 测试、实验脚本、使用指南

## 2. 新增文件

### vLLM

- `vllm/config/rcp_config.py`
- `vllm/distributed/rcp_comm.py`
- `vllm/v1/attention/backends/rcp_attention.py`
- `vllm/v1/core/rcp_kv_cache_migrator.py`
- `vllm/v1/core/sched/rcp_output.py`
- `vllm/v1/core/sched/rcp_scheduler.py`
- `vllm/v1/worker/rcp_worker.py`
- `tests/v1/core/test_rcp_scheduler.py`
- `tests/v1/core/test_rcp_kv_cache_migrator.py`
- `benchmarks/rcp/rcp_benchmark.sh`
- `docs/features/rcp.md`

### vllm-ascend

- `vllm_ascend/attention/rcp_attention_npu.py`

## 3. 主要修改文件

### vLLM

- `vllm/config/__init__.py`
- `vllm/config/parallel.py`
- `vllm/engine/arg_utils.py`
- `vllm/distributed/parallel_state.py`
- `vllm/attention/ops/common.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/outputs.py`
- `vllm/v1/attention/backends/utils.py`
- `vllm/v1/attention/backends/flash_attn.py`
- `vllm/v1/worker/gpu_model_runner.py`
- `vllm/v1/worker/gpu_worker.py`
- `tests/v1/engine/test_engine_args.py`

### vllm-ascend

- `vllm_ascend/attention/attention_v1.py`
- `vllm_ascend/attention/mla_v1.py`
- `vllm_ascend/distributed/parallel_state.py`

## 4. 与设计文档差异

### 差异 1：`compute_migration_plan` sender 判定公式修正（设计缺陷修复）

- 设计文档原始写法按 `old_rcp_size` 分组，`old=1 -> new=2` 时会把所有 rank 都判定为 sender，且可能出现越界 mirror rank。
- 实现采用 `new_rcp_size` 分组：只允许新组前半区 rank 作为 sender，并增加 mirror 越界保护。
- 已同步修正文档：
  - `docs/design/rcp/rcp_kv_cache_management.md`
  - `docs/design/rcp_design.md`

### 差异 2：Static RCP 的升级节奏

- 设计描述是“静态策略直接使用 `max_rcp_size`”。
- 实现采用按步 `s -> 2s` 升级（每次最多翻倍），以与 KV 迁移模块的层级迁移语义保持一致，避免单步跨级迁移导致复杂同步问题。

### 差异 3：KV 迁移资源分配接口

- 设计描述 receiver 侧由 KVCacheManager 显式预分配 blocks。
- 现实现阶段在 worker 迁移器中提供了可插拔 `alloc_blocks_fn` 接口，并优先复用本地可用 block 表；在当前主流程中未引入 scheduler 侧新增分配协议，以控制对现有调度/缓存管理代码侵入。

### 差异 4：NPU RCP attention

- 设计目标是独立 RCP 通信+计算路径。
- 当前实现提供了 NPU 接入点与参数链路，默认复用已稳定的 NPU decode attention 路径（shim 方式），保证可运行性与最小侵入。

## 5. NPU 可运行性审计结论

在无 NPU 实机条件下，基于代码审计结论如下：

- RCP 配置、参数校验、通信域访问点已在 vllm 与 vllm-ascend 两侧接通。
- NPU attention backend 已有 RCP hook，不会破坏原有 decode 路径。
- RCP 打开后若通信域未初始化，会显式报错，避免 silent fallback。
- MLA 路径预留了 RCP 插入点，不影响现有行为。

## 6. 验证结果

执行了 RCP 相关定向测试：

- `tests/v1/core/test_rcp_scheduler.py`
- `tests/v1/core/test_rcp_kv_cache_migrator.py`
- `tests/v1/engine/test_engine_args.py -k rcp`

结果：通过。

## 7. 交付物

- 实验脚本：`benchmarks/rcp/rcp_benchmark.sh`
- 使用指南：`docs/features/rcp.md`
- 本实现总结：`docs/design/rcp/rcp_implementation_report.md`
