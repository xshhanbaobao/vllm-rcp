# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import field
from typing import Literal

from pydantic import Field, model_validator
from pydantic.dataclasses import dataclass
from typing_extensions import Self

from vllm.config.utils import config

RcpSchedulePolicy = Literal["dynamic", "static"]
RcpMigrationMode = Literal["serial", "parallel"]


@config
@dataclass
class RcpConfig:
    """Configuration for rollout context parallelism (RCP)."""

    enable_rcp: bool = False
    """Whether RCP is enabled."""

    max_rcp_size: int = Field(default=1, ge=1)
    """Maximum number of DP ranks used by one request in RCP."""

    rcp_schedule_policy: RcpSchedulePolicy = "dynamic"
    """Policy for deciding per-request rcp_size."""

    rcp_kv_cache_sync_interval: int = Field(default=32, ge=1)
    """Scheduler steps between DP KV-cache usage synchronization."""

    rcp_upgrade_seq_len_thresholds: list[int] = field(
        default_factory=lambda: [1024, 2048, 4096]
    )
    """Monotonic sequence-length thresholds for rcp_size upgrades."""

    rcp_migration_mode: RcpMigrationMode = "serial"
    """Migration execution mode: serial or parallel."""

    rcp_migration_layers_per_batch: int = Field(default=1, ge=1)
    """Number of layers transferred per KV migration batch."""

    max_rcp_reqs: int = Field(default=8, ge=1)
    """Max number of rcp_size>1 requests scheduled per DP step."""

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.max_rcp_size & (self.max_rcp_size - 1):
            raise ValueError(
                "max_rcp_size must be a power of two, "
                f"got {self.max_rcp_size}."
            )
        if sorted(self.rcp_upgrade_seq_len_thresholds) != list(
            self.rcp_upgrade_seq_len_thresholds
        ):
            raise ValueError(
                "rcp_upgrade_seq_len_thresholds must be sorted in ascending order."
            )
        if any(th <= 0 for th in self.rcp_upgrade_seq_len_thresholds):
            raise ValueError("All rcp_upgrade_seq_len_thresholds must be > 0.")
        return self
