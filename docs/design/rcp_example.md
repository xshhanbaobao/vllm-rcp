# DCP FlashAttention 通信+计算流程详解

## 1. 流程总览

DCP 的 FA 部分执行流程为：

```
通信1: AllGather Q
  → 计算1: Context FA (对分布式历史 KV cache)
    → 通信2: LSE AllGather + 校正 + ReduceScatter
      → 计算2: Query FA (对本地新 K/V)
        → 合并: merge_attn_states
```

代码入口：`vllm/v1/attention/backends/flash_attn.py:741` 的 `_forward_with_dcp` 方法。

## 2. 逐步详解

### Step 1 — 通信1：AllGather Q

```python
# flash_attn.py:758-759
query = query.contiguous()
query_across_dcp = get_dcp_group().all_gather(query, dim=1)
```

在 heads 维度（dim=1）做 allgather，将本 rank 的 Q 广播到 DCP 组内所有 rank。

- 输入：`[num_tokens, num_heads, head_dim]`
- 输出：`[num_tokens, num_heads * dcp_size, head_dim]`

### Step 2 — 计算1：Context Attention

```python
# flash_attn.py:760-781
context_attn_out, context_lse = flash_attn_varlen_func(
    q=query_across_dcp,                          # allgather 后的完整 Q
    k=key_cache, v=value_cache,                  # 本 rank 的局部 KV cache
    seqused_k=attn_metadata.dcp_context_kv_lens, # 本 rank 的局部 KV 长度
    causal=False,                                # context attention 不需要 causal
    return_softmax_lse=True,
)
```

每个 rank 用完整的 Q 对自己本地的 KV cache 做 attention。`dcp_context_kv_lens` 由 `get_dcp_local_seq_lens` 计算，表示每个请求在本 rank 上存储的 KV 长度。

- context_attn_out：`[num_tokens, num_heads * dcp_size, head_dim]`
- context_lse：`[num_heads * dcp_size, num_tokens]`

### Step 3 — 通信2：LSE AllGather + 校正 + ReduceScatter

```python
# flash_attn.py:783-789 → common.py:181-231
context_attn_out_cor, context_lse_cor = cp_lse_ag_out_rs(
    context_attn_out,
    context_lse.transpose(0, 1),  # FA 返回 [H, B]，转为 [B, H]
    get_dcp_group(),
    return_lse=True,
)
```

`cp_lse_ag_out_rs`（`vllm/attention/ops/common.py:216`）内部分 3 小步：

```python
# (a) AllGather LSE: 收集所有 rank 的 LSE
lses = cp_group.all_gather(cp_attn_lse, dim=0)  # [world_size, B, H]

# (b) correct_attn_out: Triton kernel 做 LSE 校正
#     LSE_global = log(Σ exp(LSE_i))  对所有 rank i
#     O_corrected_local = exp(LSE_local - LSE_global) * O_local
out, lse = correct_attn_out(cp_attn_out, lses, rank)

# (c) ReduceScatter: 将校正后的 output 在 heads 维度 scatter 回各 rank
out = cp_group.reduce_scatter(out, dim=1)  # [B, H*N, D] → [B, H, D]
```

原理：每个 rank 持有部分 KV 的 attention 结果和 LSE。通过 allgather LSE 得到全局 LSE，然后每个 rank 用 `exp(LSE_local - LSE_global)` 对自己的 output 加权，最后 reduce_scatter 把所有 rank 的加权结果求和并 scatter 回本地 heads。

### Step 4 — 计算2：Query Attention

```python
# flash_attn.py:791-810
query_attn_out, query_lse = flash_attn_varlen_func(
    q=query, k=key, v=value,  # 本地的新 token Q/K/V
    causal=True,              # 新 token 之间需要 causal mask
    return_softmax_lse=True,
)
```

对当前 step 新产生的 token 做本地 causal attention，不涉及 DCP 通信。

### Step 5 — 合并

```python
# flash_attn.py:813-819
merge_attn_states(output, context_attn_out_cor, context_lse_cor,
                  query_attn_out, query_lse)
```

用 LSE 加权合并 context attention 和 query attention：

```
LSE_all = log(exp(LSE_ctx) + exp(LSE_qry))
O_final = exp(LSE_ctx - LSE_all) * O_ctx + exp(LSE_qry - LSE_all) * O_qry
```

## 3. 为什么需要两次 FA 而不是一次

核心原因：历史 KV cache 和当前 step 新产生的 K/V 的分布方式不同，无法放进同一次 FA 调用。

**历史 KV cache（context）**：被分片存储在不同 DCP rank 上，每个 rank 只有 `seq_len / dcp_size` 的 KV。需要跨 rank 通信才能得到完整 attention 结果。

**当前 step 新产生的 K/V（query）**：每个 rank 本地都有完整的副本（新 token 还没写入分布式 KV cache），不需要任何通信。

如果强行合并成一次 FA：
- 历史 KV 部分，每个 rank 只有 1/N → 需要 allgather LSE + reduce_scatter 来合并
- 新 K/V 部分，每个 rank 有完整副本 → 如果也参与 reduce_scatter，结果会被重复累加 N 次，算错

另外两次 FA 的 causal 语义也不同：
- Context FA 用 `causal=False`：decode token 对历史 context 做全量 attention，无需 causal mask
- Query FA 用 `causal=True`：新 token 之间需要 causal mask（chunked prefill 场景下有多个新 token）

在纯 decode 场景（每个请求只有 1 个新 token），query FA 其实就是 token attend to itself，计算量极小，开销可以忽略。真正的计算量在 context FA 那一次。

## 4. get_dcp_local_seq_lens 计算逻辑

```python
# vllm/v1/attention/backends/utils.py:1148-1185
def get_dcp_local_seq_lens(seq_lens, dcp_size, dcp_rank, cp_kv_cache_interleave_size):
    base = seq_lens // interleave_size // dcp_size * interleave_size
    remainder = seq_lens - base * dcp_size
    remainder = clip(remainder - rank * interleave_size, 0, interleave_size)
    return base + remainder
```

KV token 按 interleave_size 粒度交替分配到各 rank。当 `interleave_size=1` 时，token 0 → rank0, token 1 → rank1, token 2 → rank0, ...

## 5. 具体数值例子

### 设置

- `dcp_size=2`, `num_heads=4`, `head_dim=64`, `interleave_size=1`
- 2 个 decode 请求：

| 请求 | 总 seq_len | context 长度 | 新 token |
|------|-----------|-------------|---------|
| X | 100 | 99 | 1 |
| Y | 200 | 199 | 1 |

### KV 分布计算

由 `get_dcp_local_seq_lens` 计算（interleave=1，逐 token 交替）：

```
请求 X (context=99):
  base = 99 // 1 // 2 * 1 = 49
  remainder = 99 - 49*2 = 1
  rank0: 49 + clip(1 - 0*1, 0, 1) = 50
  rank1: 49 + clip(1 - 1*1, 0, 1) = 49

请求 Y (context=199):
  base = 199 // 1 // 2 * 1 = 99
  remainder = 199 - 99*2 = 1
  rank0: 99 + clip(1 - 0, 0, 1) = 100
  rank1: 99 + clip(1 - 1, 0, 1) = 99
```

### Step 1: AllGather Q

```
rank0 本地 Q: [2, 4, 64]  (请求 X 和 Y 各 1 token, 4 heads)
rank1 本地 Q: [2, 4, 64]

AllGather dim=1 (heads 维度):
rank0 Q_ag: [2, 8, 64]  = [rank0的4heads | rank1的4heads]
rank1 Q_ag: [2, 8, 64]  = [rank0的4heads | rank1的4heads]
```

### Step 2: Context FA

```
rank0: FA(Q_ag=[2,8,64], K=rank0_cache, V=rank0_cache, seqused_k=[50, 100])
  → ctx_out_0: [2, 8, 64]
  → ctx_lse_0: [8, 2]

rank1: FA(Q_ag=[2,8,64], K=rank1_cache, V=rank1_cache, seqused_k=[49, 99])
  → ctx_out_1: [2, 8, 64]
  → ctx_lse_1: [8, 2]
```

每个 rank 用完整 8 heads 的 Q 对自己本地的部分 KV 做 attention。

### Step 3: cp_lse_ag_out_rs

```
(a) AllGather LSE (dim=0):
  转置后 ctx_lse: [2, 8]  (B=2, H=8)
  AllGather 后每个 rank 得到 lses: [2, 2, 8]  (2个rank × batch=2 × 8 heads)

(b) correct_attn_out (Triton kernel):
  对请求 X 的 head h:
    LSE_global[X,h] = log(exp(lse_0[X,h]) + exp(lse_1[X,h]))
    rank0: out_0[X,h] *= exp(lse_0[X,h] - LSE_global[X,h])
    rank1: out_1[X,h] *= exp(lse_1[X,h] - LSE_global[X,h])

  对请求 Y 同理。

  校正后:
    rank0 out: [2, 8, 64]  (每个元素已乘以正确的 LSE 权重)
    rank1 out: [2, 8, 64]

(c) ReduceScatter (dim=1, heads 维度):
  reduce: rank0_out + rank1_out → 加权求和得到完整结果 [2, 8, 64]
  scatter: 按 heads 维度切分
    rank0 得到 heads 0-3: [2, 4, 64]
    rank1 得到 heads 4-7: [2, 4, 64]
```

此时每个 rank 的 `[2, 4, 64]` 就是对完整 KV cache 做 attention 的正确结果（仅限本 rank 负责的 heads）。

### Step 4: Query FA（本地）

```
rank0: FA(Q=[2,4,64], K=new_kv, V=new_kv, causal=True)
  → qry_out_0: [2, 4, 64]
  → qry_lse_0: [4, 2]

rank1: 同理
  → qry_out_1: [2, 4, 64]
  → qry_lse_1: [4, 2]
```

纯 decode 场景下每个请求只有 1 个新 token，query FA 就是 token attend to itself。

### Step 5: Merge

```
rank0:
  merge_attn_states(output, ctx_out=[2,4,64], ctx_lse, qry_out=[2,4,64], qry_lse)

  对每个 token t 和 head h:
    LSE_all = log(exp(LSE_ctx[t,h]) + exp(LSE_qry[t,h]))
    O[t,h] = exp(LSE_ctx[t,h] - LSE_all) * O_ctx[t,h]
           + exp(LSE_qry[t,h] - LSE_all) * O_qry[t,h]

  → output: [2, 4, 64]

rank1: 同理 → output: [2, 4, 64]
```

### 最终结果

每个 rank 得到 `[2, 4, 64]`（2 个请求 × 本地 4 个 heads × 64 维），数学上等价于用完整 KV cache 做标准 attention 的结果。

## 6. Tensor Shape 变化汇总

| 阶段 | Tensor | rank0 Shape | rank1 Shape |
|------|--------|-------------|-------------|
| 输入 Q | query | [2, 4, 64] | [2, 4, 64] |
| AllGather Q | query_ag | [2, 8, 64] | [2, 8, 64] |
| Context FA out | ctx_out | [2, 8, 64] | [2, 8, 64] |
| Context FA lse | ctx_lse | [8, 2] | [8, 2] |
| AllGather LSE | lses | [2, 2, 8] | [2, 2, 8] |
| 校正后 out | corrected | [2, 8, 64] | [2, 8, 64] |
| ReduceScatter | ctx_final | [2, 4, 64] | [2, 4, 64] |
| Query FA out | qry_out | [2, 4, 64] | [2, 4, 64] |
| Merge 输出 | output | [2, 4, 64] | [2, 4, 64] |

## 7. 通信原语汇总

| 操作 | 维度 | 输入 → 输出 | 用途 |
|------|------|------------|------|
| AllGather Q | dim=1 (heads) | [B,H,D] → [B,H*N,D] | 广播 Q 到所有 DCP rank |
| AllGather LSE | dim=0 | [B,H] → [N,B,H] | 收集所有 rank 的 LSE 用于校正 |
| ReduceScatter | dim=1 (heads) | [B,H*N,D] → [B,H,D] | 加权求和后 scatter 回本地 heads |
