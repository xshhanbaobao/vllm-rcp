# RCP 设计附录

> 返回 [主文档](./rcp_design_main.md)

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
