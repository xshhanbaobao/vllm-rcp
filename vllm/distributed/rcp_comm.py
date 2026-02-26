# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm.attention.ops.common import cp_lse_ag_out_rs_dim0
from vllm.distributed.parallel_state import GroupCoordinator


class RcpCommunicator:
    """RCP collective communication wrapper."""

    def __init__(self, rcp_group: GroupCoordinator):
        self.rcp_group = rcp_group

    def allgather_q(self, query: torch.Tensor) -> torch.Tensor:
        if self.rcp_group.world_size == 1:
            return query
        return self.rcp_group.all_gather(query, dim=0)

    def reduce_scatter_output(
        self,
        attn_output: torch.Tensor,
        attn_lse: torch.Tensor,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return cp_lse_ag_out_rs_dim0(
            attn_output, attn_lse, self.rcp_group, return_lse=return_lse
        )

    def sync_kv_cache_usage(self, local_usage: float) -> list[float]:
        if self.rcp_group.world_size == 1:
            return [float(local_usage)]
        gathered: list[float | None] = [None] * self.rcp_group.world_size
        dist.all_gather_object(
            gathered, float(local_usage), group=self.rcp_group.cpu_group
        )
        return [float(x or 0.0) for x in gathered]
