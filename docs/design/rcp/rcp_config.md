# RCP 配置模块详细设计

> 返回 [主文档](./rcp_design_main.md)

## 4. RCP 配置模块设计

### 4.1 目标功能

定义 RCP 特性的所有可配置参数，支持通过引擎参数或配置文件设置。

### 4.2 文件：`vllm/config/rcp_config.py`

### 4.3 设计细节

```python
@dataclass
class RcpConfig:
    # 是否启用 RCP
    enable_rcp: bool = False

    # RCP 最大 size（独立配置，不绑定 dp_size，必须 <= dp_size 且为 2 的幂）
    # 例如 dp_size=4 时可配置 max_rcp_size=2，只借用 2 个 DP 的卡
    max_rcp_size: int = 1

    # RCP 调度算法: "dynamic"（默认动态算法）| "static"（基线静态算法）
    rcp_schedule_policy: str = "dynamic"

    # KV Cache 使用量同步周期（每隔多少 step 做一次 DP allgather）
    rcp_kv_cache_sync_interval: int = 32

    # 序列长度升级阈值数组，每超过一个阈值可升级一次 rcp_size
    # 例如 [1024, 2048, 4096] 表示：
    #   seq_len >= 1024 → 可升级到 rcp_size=2
    #   seq_len >= 2048 → 可升级到 rcp_size=4
    #   seq_len >= 4096 → 可升级到 rcp_size=8
    rcp_upgrade_seq_len_thresholds: list[int] = field(
        default_factory=lambda: [1024, 2048, 4096]
    )

    # KV Cache 搬移与 forward 的执行模式: "serial" | "parallel"
    rcp_migration_mode: str = "serial"

    # KV Cache 搬移时每批传输的层数，默认 1（逐层传输）
    # 增大此值可减少 P2P 通信轮次，但会增加临时 buffer 大小（线性关系）
    # Buffer 大小 = layers_per_batch × num_blocks × block_size × num_heads × head_dim × dtype × 2(KV)
    rcp_migration_layers_per_batch: int = 1

    # 每个 DP 每 step 调度执行的 rcp_size>1 请求数上限
    # 调度器在选择本轮执行请求时，保证 rcp_size>1 的请求数 ≤ max_rcp_reqs
    # 超出的请求留在 running 队列等待下一轮调度，不做降级处理
    # 请求的 rcp_size 升级不受此参数影响，该升级照常升级
    # AllGather Q 和 ReduceScatter 时 pad 到此值，保证各 DP 通信 tensor 等长
    max_rcp_reqs: int = 8
```

### 4.4 新增文件汇总

| 文件 | 功能 | 行数 |
|------|------|------|
| `vllm/config/rcp_config.py` | RcpConfig 数据类定义 | ~30 行 |

### 4.5 对原有文件的修改汇总

| 文件 | 修改内容 | 行数 |
|------|---------|------|
| `vllm/config/parallel.py` | 新增 `RcpConfig` 引用，集成到 `ParallelConfig` | ~3 行 |
| `vllm/engine/arg_utils.py` | 新增 RCP 相关命令行参数（`--enable-rcp`, `--max-rcp-reqs` 等） | ~15 行 |
