# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV Cache Redistributor for dynamic DCP.

Handles the physical movement of KV cache blocks between GPUs
when a sequence's DCP size is upgraded. Uses NCCL point-to-point
send/recv on a dedicated CUDA stream.
"""

from collections import defaultdict

import torch
import torch.distributed

from vllm.logger import init_logger
from vllm.v1.worker.block_table import BlockMoveOp

logger = init_logger(__name__)


class KVCacheRedistributor:
    """Executes KV cache block moves between GPUs for DCP upgrades.

    Moves are batched by (src, dst) pair and executed on a dedicated
    CUDA stream to overlap with compute when possible.
    Uses pre-created NCCL groups from DynamicDCPGroupManager.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.my_rank = torch.distributed.get_rank()
        self.move_stream = torch.cuda.Stream(device=device)
        self._process_groups: (
            dict[tuple[int, int], torch.distributed.ProcessGroup | None]
        ) = {}

    def _get_process_group(
        self, src: int, dst: int
    ) -> torch.distributed.ProcessGroup | None:
        """Get a process group containing both src and dst GPUs.

        Finds the smallest pre-created DCP group that contains both
        ranks, rather than assuming a fixed dcp_size=2 alignment.
        """
        key = (min(src, dst), max(src, dst))
        if key not in self._process_groups:
            try:
                from vllm.distributed.parallel_state import (
                    get_dynamic_dcp_manager,
                )
                manager = get_dynamic_dcp_manager()
                # Find smallest power-of-2 group containing both ranks
                lo, hi = key
                dcp_size = 2
                while dcp_size <= manager.total_gpus:
                    start = (lo // dcp_size) * dcp_size
                    if start + dcp_size > hi:
                        # This group covers both src and dst
                        group_coord = manager.get_group(
                            dcp_size=dcp_size, seq_home_gpu=lo)
                        self._process_groups[key] = (
                            group_coord.device_group)
                        break
                    dcp_size *= 2
                else:
                    # Fallback: no suitable group found
                    self._process_groups[key] = None
            except (AssertionError, KeyError):
                self._process_groups[key] = None
        return self._process_groups[key]

    def execute_moves(
        self,
        moves: list[BlockMoveOp],
        kv_caches: list[torch.Tensor],
        block_size: int,
    ) -> None:
        """Execute a list of block move operations.

        Args:
            moves: List of BlockMoveOp describing which blocks to move.
            kv_caches: The KV cache tensors (one per layer).
            block_size: Number of tokens per block.
        """
        if not moves:
            return

        # Group moves by (src, dst) pair for batching
        grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
        for move in moves:
            grouped[(move.src_gpu, move.dst_gpu)].append(move.block_id)

        with torch.cuda.stream(self.move_stream):
            # Sort by (src, dst) to ensure all ranks process pairs in the
            # same deterministic order, preventing NCCL send/recv deadlocks.
            for (src, dst) in sorted(grouped.keys()):
                block_ids = grouped[(src, dst)]
                self._batch_move(src, dst, block_ids, kv_caches)

        # Synchronize before attention computation
        self.move_stream.synchronize()

    def _batch_move(
        self,
        src: int,
        dst: int,
        block_ids: list[int],
        kv_caches: list[torch.Tensor],
    ) -> None:
        """Move blocks from src GPU to dst GPU using NCCL send/recv.

        Concatenates all blocks per layer into a single tensor for
        one NCCL send/recv per layer, minimizing NCCL call overhead.
        """
        group = self._get_process_group(src, dst)
        for kv_cache in kv_caches:
            # Gather all blocks into a single contiguous buffer
            # kv_cache shape: [2, num_blocks, block_size, num_kv_heads, ...]
            blocks = [kv_cache[:, bid] for bid in block_ids]
            # Stack into [num_blocks, 2, block_size, num_kv_heads, ...]
            batched = torch.stack(blocks, dim=0).contiguous()

            if self.my_rank == src:
                torch.distributed.send(batched, dst=dst, group=group)
            elif self.my_rank == dst:
                recv_buf = torch.empty_like(batched)
                torch.distributed.recv(recv_buf, src=src, group=group)
                # Scatter back into kv_cache slots
                for i, bid in enumerate(block_ids):
                    kv_cache[:, bid].copy_(recv_buf[i])
