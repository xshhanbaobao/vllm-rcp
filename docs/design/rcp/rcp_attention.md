# RCP Attention 模块详细设计

> 返回 [主文档](./rcp_design_main.md)

## 8.1 目标功能

在 FA 计算入口处，处理混合 `rcp_size` 的请求，统一执行 allgather Q + FA + reduce_scatter。完全参照现有 DCP 特性的 allgather + reduce_scatter 通信模式。

## 8.2 文件：`vllm/v1/attention/backends/rcp_attention.py`

## 8.3 通信域创建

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

## 8.4 RCP 与 DCP 通信语义的关键区别

在设计 RCP 的通信+计算流程之前，必须先明确 RCP 与 DCP 的本质区别：

| | DCP | RCP |
|---|---|---|
| 作用域 | TP 域内 | 跨 DP 域 |
| 各 rank 的请求 batch | **相同**（同一组请求） | **不同**（各 DP 有自己的请求） |
| AllGather Q 的语义 | 收集不同 rank 的不同 head 子集（dim=1） | 把本 DP 的 Q 发送到借用的其他 DP（dim=0） |
| 各 rank 的 KV cache 内容 | 同一组请求的 KV 按 rank 分片 | 各 DP 自己请求的 KV + 其他 DP 迁移过来的 KV 分片 |

因此，**RCP 不能直接套用 DCP 的 dim=1 (heads) allgather**。RCP 的 allgather 应在 **dim=0（batch/token 维度）**，目的是让 RCP 域内的其他 DP 收到本 DP 请求的 Q，从而帮忙对存储在那里的 KV 分片做 FA 计算。

此外，由于各 DP 独立调度，每轮 distributed 请求数（B_dist）可能不同，标准 allgather/reduce_scatter 要求各 rank 输入等长。因此 RCP 采用 Padding 方案：将 Q_dist pad 到用户配置的 `max_rcp_reqs`，使用标准等分通信原语（详见 8.5 和附录 C）。
## 8.5 核心执行流程详细设计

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

## 8.6 正确性论证：rcp_size=1,2,4 混合场景（Padding 方案）

### 样例设置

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

### KV Cache 分布总表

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

### 各 rank 本地存储的 KV 汇总

| rank | 存有 KV 的请求 |
|------|--------------|
| rank0 | A(own), B(own,前半), C(own,1/4), E(1/4), G(1/4), I(1/4) |
| rank1 | B(后半), C(1/4), D(own), E(own,1/4), G(1/4), I(1/4) |
| rank2 | C(1/4), E(1/4), F(own,前半), G(own,1/4), H(前半), I(1/4) |
| rank3 | C(1/4), E(1/4), F(后半), G(1/4), H(own,后半), I(own,1/4) |

### Step 0: 按 rcp_size 分组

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

## NPU 适配：`vllm_ascend/attention/rcp_attention_npu.py`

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

---

> 附录中的 Online Softmax 合并公式、Padding vs AllGatherV 方案选型等详细推导，请参见 [主文档附录](./rcp_design_main.md)。
