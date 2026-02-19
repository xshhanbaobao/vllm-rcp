# Dynamic DCP 部署指南

## 概述

Dynamic DCP（动态 Decode Context Parallelism）允许每个序列在 decode 阶段根据自身长度和系统资源状况独立决定 DCP 大小。与静态 DCP（所有序列使用固定 `decode_context_parallel_size`）不同，Dynamic DCP 在运行时动态升级单个序列的并行度。

典型使用场景：
- GRPO/RL 推理：同一 prompt 生成多条长度差异大的回复，短序列无需占用多卡资源
- 混合长度 batch：部分序列极长、部分较短，静态 DCP 会浪费短序列的 GPU 资源
- 显存压力波动大的在线服务

## 快速开始

最小启动命令（8 GPU，TP=8）：

```bash
vllm serve <model> \
    --tensor-parallel-size 8 \
    --dynamic-dcp \
    --enforce-eager
```

序列初始以 DCP=1 运行，随长度增长或显存压力升高自动升级。

## 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dynamic-dcp` | bool | `False` | 启用 Dynamic DCP。启用时 `--decode-context-parallel-size` 必须为 1 |
| `--dynamic-dcp-triggers` | str | `idle,pressure,threshold` | 逗号分隔的触发策略 |
| `--dynamic-dcp-reeval-interval` | int | `32` | 重新评估间隔（decode 步数）。0 = 仅事件触发 |
| `--dynamic-dcp-max-dcp-size` | int | `0` | 单序列最大 DCP。0 = 自动（总 GPU 数） |
| `--dynamic-dcp-min-dcp-size` | int | `1` | 单序列最小 DCP |
| `--dynamic-dcp-pressure-high-watermark` | float | `0.85` | KV cache 使用率触发阈值 |
| `--dynamic-dcp-pressure-low-watermark` | float | `0.70` | pressure 升级目标使用率 |
| `--dynamic-dcp-threshold-table` | str | `1024:2,2048:4,4096:8` | 长度→DCP 映射表 |
| `--dynamic-dcp-idle-score-method` | str | `grpo` | idle 评分：`grpo`/`current_len`/`remaining_upper` |

## 策略选择指南

三种触发策略按优先级执行：idle > pressure > threshold。

**threshold（长度阈值）** — 最简单，适合入门
- 序列长度超过阈值即升级，行为确定性强
- 适合序列长度分布已知的离线推理
- `--dynamic-dcp-triggers threshold`

**pressure（显存压力）** — 被动防御
- KV cache 使用率超过 high watermark 时，将最长序列的 DCP 翻倍
- 适合在线服务中防止 OOM 导致的抢占
- `--dynamic-dcp-triggers pressure`

**idle（空闲 GPU）** — 主动利用
- 检测到 GPU KV 使用率低于 10% 时，将评分最高的序列升级
- `grpo` 评分结合 prompt group 信息估算剩余长度，优先升级"又长又远"的序列
- `--dynamic-dcp-triggers idle`

推荐组合：
- GRPO/RL 场景：`idle,threshold`
- 在线服务：`pressure,threshold`
- 全部启用（默认）：`idle,pressure,threshold`

## 静态 DCP 等价配置

用 Dynamic DCP 框架模拟静态 DCP=4（便于 A/B 测试）：

```bash
vllm serve <model> \
    --tensor-parallel-size 8 \
    --dynamic-dcp \
    --dynamic-dcp-triggers threshold \
    --dynamic-dcp-threshold-table "0:4" \
    --dynamic-dcp-min-dcp-size 4 \
    --dynamic-dcp-max-dcp-size 4 \
    --enforce-eager
```

所有序列从第 0 个 token 起即以 DCP=4 运行，等价于 `--decode-context-parallel-size 4`。

## 性能调优

1. **reeval-interval**：值越小决策越灵敏但调度开销越大。推荐 16-64，GRPO 场景可设为 0。
2. **threshold-table**：根据模型 KV cache 占用量设置。70B 模型 8xA100-80G 可设 `"4096:2,8192:4"`。
3. **watermark**：high=0.80-0.90，low 比 high 低 10-15 个百分点。
4. **max-dcp-size**：设为 TP size 的一半可保证至少两个序列并行 decode。
5. **idle-score-method**：`grpo` 需要 prompt group 信息，无此信息时回退到 `current_len`。

## 限制与注意事项

- 必须使用 Eager 模式（`--enforce-eager`），不支持 CUDA Graph
- 不支持 Pipeline Parallelism（`pipeline_parallel_size` 必须为 1）
- DCP 只升不降：序列的 DCP 大小只会增加
- KV cache 重分布开销：升级 DCP 时有一次性数据搬运开销
- 与静态 DCP 互斥：`--dynamic-dcp` 时 `--decode-context-parallel-size` 必须为 1
- 实验性功能：API 和行为可能在后续版本中变更

## 跨 DP 场景配置

当 `dcp_size > tp_size` 时，DCP group 跨越 DP 边界。例如 TP=4, DP=2 环境下，序列可升级到 DCP=8，借用另一个 DP replica 的 GPU 参与 attention 计算。

```bash
# TP=4, DP=2, 允许跨 DP 升级到 DCP=8
vllm serve <model> \
    --tensor-parallel-size 4 \
    --data-parallel-size 2 \
    --dynamic-dcp \
    --dynamic-dcp-max-dcp-size 8 \
    --dynamic-dcp-triggers idle,threshold \
    --dynamic-dcp-threshold-table "4096:4,8192:8" \
    --enforce-eager
```

注意事项：
- 跨 DP 时被借用的 GPU 需要执行 query broadcast + partial attention + output reduce
- 通信开销比 intra-DP DCP 更高，建议仅在序列极长时使用
- `max-dcp-size` 设为 `tp_size` 可禁用跨 DP 升级

## 参数调优 Checklist

1. 确认 `--enforce-eager` 已启用
2. 根据模型大小和 GPU 显存设置 `threshold-table`
3. 在线服务优先启用 `pressure` 触发器防止 OOM
4. GRPO 场景启用 `idle` 触发器充分利用空闲 GPU
5. `reeval-interval` 设为 16-64（越小越灵敏，开销越大）
6. `max-dcp-size` 不超过总 GPU 数，设为 `tp_size` 可限制在 intra-DP
7. 监控 `gpu_kv_usage` 指标确认升级效果
8. 跨 DP 场景下确保两个 DP replica 的负载相对均衡
