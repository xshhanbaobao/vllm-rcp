# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import numpy as np
import torch

from vllm.distributed import get_dcp_group, get_pcp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.utils import CpuGpuBuffer

logger = init_logger(__name__)


@dataclass
class BlockMoveOp:
    """Describes a KV cache block move between GPUs."""
    block_id: int
    src_gpu: int
    dst_gpu: int


class BlockTable:
    def __init__(
        self,
        block_size: int,
        max_num_reqs: int,
        max_num_blocks_per_req: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        kernel_block_size: int,
        cp_kv_cache_interleave_size: int,
    ):
        """
        Args:
            block_size: Block size used for KV cache memory allocation
            max_num_reqs: Maximum number of concurrent requests supported.
            max_num_blocks_per_req: Maximum number of blocks per request.
            max_num_batched_tokens: Maximum number of tokens in a batch.
            pin_memory: Whether to pin memory for faster GPU transfers.
            device: Target device for the block table.
            kernel_block_size: The block_size of underlying attention kernel.
                Will be the same as `block_size` if `block_size` is supported
                by the attention kernel.
        """
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.pin_memory = pin_memory
        self.device = device

        if kernel_block_size == block_size:
            # Standard case: allocation and computation use same block size
            # No block splitting needed, direct mapping
            self.block_size = block_size
            self.blocks_per_kv_block = 1
            self.use_hybrid_blocks = False
        else:
            # Hybrid case: allocation block size differs from kernel block size
            # Memory blocks are subdivided to match kernel requirements
            # Example: 32-token memory blocks with 16-token kernel blocks
            # → Each memory block corresponds to 2 kernel blocks
            if block_size % kernel_block_size != 0:
                raise ValueError(
                    f"kernel_block_size {kernel_block_size} must divide "
                    f"kv_manager_block_size size {block_size} evenly"
                )

            self.block_size = kernel_block_size
            self.blocks_per_kv_block = block_size // kernel_block_size
            self.use_hybrid_blocks = True

        self.max_num_blocks_per_req = max_num_blocks_per_req * self.blocks_per_kv_block

        self.block_table = self._make_buffer(
            self.max_num_reqs, self.max_num_blocks_per_req, dtype=torch.int32
        )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)

        self.slot_mapping = self._make_buffer(
            self.max_num_batched_tokens, dtype=torch.int64
        )

        if self.use_hybrid_blocks:
            self._kernel_block_arange = np.arange(0, self.blocks_per_kv_block).reshape(
                1, -1
            )
        else:
            self._kernel_block_arange = None

        try:
            self.pcp_world_size = get_pcp_group().world_size
            self.pcp_rank = get_pcp_group().rank_in_group
        except AssertionError:
            # PCP might not be initialized in testing
            self.pcp_world_size = 1
            self.pcp_rank = 0
        try:
            self.dcp_world_size = get_dcp_group().world_size
            self.dcp_rank = get_dcp_group().rank_in_group
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
            self.dcp_rank = 0
        self.cp_kv_cache_interleave_size = cp_kv_cache_interleave_size

        # Lazy-initialized global rank for per-seq DCP rank computation.
        # Set to None here; resolved on first use via _get_global_rank()
        # to avoid issues when BlockTable is created before dist init.
        self._my_global_rank: int | None = None

        # Dynamic DCP: per-request DCP size tracking
        # Default all to 1 (no DCP). Updated when dynamic DCP is active.
        self.per_req_dcp_size = np.ones(max_num_reqs, dtype=np.int32)
        self.per_req_dcp_group: dict[int, list[int]] = {}  # row_idx -> gpu ranks

    @property
    def my_global_rank(self) -> int:
        """Lazily resolve global rank to handle BlockTable created before
        distributed initialization."""
        if self._my_global_rank is None:
            try:
                from vllm.distributed.parallel_state import get_world_group
                self._my_global_rank = get_world_group().rank_in_group
            except (AssertionError, ImportError):
                self._my_global_rank = 0
        return self._my_global_rank

    @my_global_rank.setter
    def my_global_rank(self, value: int) -> None:
        self._my_global_rank = value

    def append_row(
        self,
        block_ids: list[int],
        row_idx: int,
    ) -> None:
        if not block_ids:
            return

        if self.use_hybrid_blocks:
            block_ids = self.map_to_kernel_blocks(
                np.array(block_ids), self.blocks_per_kv_block, self._kernel_block_arange
            )

        num_blocks = len(block_ids)
        start = self.num_blocks_per_row[row_idx]
        self.num_blocks_per_row[row_idx] += num_blocks
        self.block_table.np[row_idx, start : start + num_blocks] = block_ids

    def add_row(self, block_ids: list[int], row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0
        # Reset DCP info for new row (default dcp=1)
        self.per_req_dcp_size[row_idx] = 1
        self.per_req_dcp_group.pop(row_idx, None)
        self.append_row(block_ids, row_idx)

    def move_row(self, src: int, tgt: int) -> None:
        num_blocks = self.num_blocks_per_row[src]
        block_table_np = self.block_table.np
        block_table_np[tgt, :num_blocks] = block_table_np[src, :num_blocks]
        self.num_blocks_per_row[tgt] = num_blocks
        # Sync dynamic DCP info
        self.per_req_dcp_size[tgt] = self.per_req_dcp_size[src]
        if src in self.per_req_dcp_group:
            self.per_req_dcp_group[tgt] = self.per_req_dcp_group.pop(src)

    def swap_row(self, src: int, tgt: int) -> None:
        src_tgt, tgt_src = [src, tgt], [tgt, src]
        self.num_blocks_per_row[src_tgt] = self.num_blocks_per_row[tgt_src]
        self.block_table.np[src_tgt] = self.block_table.np[tgt_src]
        # Sync dynamic DCP info
        self.per_req_dcp_size[src_tgt] = self.per_req_dcp_size[tgt_src]
        src_group = self.per_req_dcp_group.pop(src, None)
        tgt_group = self.per_req_dcp_group.pop(tgt, None)
        if tgt_group is not None:
            self.per_req_dcp_group[src] = tgt_group
        if src_group is not None:
            self.per_req_dcp_group[tgt] = src_group

    def compute_slot_mapping(
        self, req_indices: np.ndarray, positions: np.ndarray
    ) -> None:
        # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        # -> [0, 0, K, K, K + 1, K + 1, K + 2, 2 * K, 2 * K, 2 * K + 1]
        # where K is the max_num_blocks_per_req and the block size is 2.
        # NOTE(woosuk): We can't simply use `token_indices // block_size`
        # here because M (max_model_len) is not necessarily divisible by
        # block_size.
        total_cp_world_size = self.pcp_world_size * self.dcp_world_size
        total_cp_rank = self.pcp_rank * self.dcp_world_size + self.dcp_rank
        if total_cp_world_size > 1:
            # Check if any request has a per-seq DCP override
            unique_req_indices = np.unique(req_indices)
            per_seq_dcp_sizes = self.per_req_dcp_size[unique_req_indices]
            has_mixed_dcp = (
                np.any(per_seq_dcp_sizes != per_seq_dcp_sizes[0])
                or (per_seq_dcp_sizes[0] != self.dcp_world_size
                    and per_seq_dcp_sizes[0] != 1)
            )

            if has_mixed_dcp:
                # Per-sequence DCP: compute slot mapping per-token using
                # each request's own DCP size
                self._compute_slot_mapping_per_seq_dcp(
                    req_indices, positions)
                return

            # Note(hc): The DCP implement store kvcache with an interleave
            # style, the kvcache for the token whose token_idx is i is
            # always stored on the GPU whose dcp_rank equals i % cp_world_size:

            # Use a "virtual block" which equals to world_size * block_size
            # for block_table_indices calculation.
            virtual_block_size = self.block_size * total_cp_world_size
            block_table_indices = (
                req_indices * self.max_num_blocks_per_req
                + positions // virtual_block_size
            )

            block_numbers = self.block_table.np.ravel()[block_table_indices]
            # Use virtual_block_size for mask calculation, which marks local
            # tokens.
            virtual_block_offsets = positions % virtual_block_size
            mask = (
                virtual_block_offsets
                // self.cp_kv_cache_interleave_size
                % total_cp_world_size
                == total_cp_rank
            )
            # Calculate local block_offsets
            block_offsets = (
                virtual_block_offsets
                // (total_cp_world_size * self.cp_kv_cache_interleave_size)
                * self.cp_kv_cache_interleave_size
                + virtual_block_offsets % self.cp_kv_cache_interleave_size
            )
            # Calculate slot_mapping
            slot_mapping = block_numbers * self.block_size + block_offsets
            # Write final slots, use -1 for not-local
            self.slot_mapping.np[: req_indices.shape[0]] = np.where(
                mask, slot_mapping, -1
            )
        else:
            block_table_indices = (
                req_indices * self.max_num_blocks_per_req + positions // self.block_size
            )

            block_numbers = self.block_table.np.ravel()[block_table_indices]
            block_offsets = positions % self.block_size
            np.add(
                block_numbers * self.block_size,
                block_offsets,
                out=self.slot_mapping.np[: req_indices.shape[0]],
            )

    def _compute_slot_mapping_per_seq_dcp(
        self, req_indices: np.ndarray, positions: np.ndarray
    ) -> None:
        """Compute slot mapping when requests have different DCP sizes.

        Each request uses its own DCP size and DCP group for rank calculation.
        Tokens belonging to other DCP ranks get slot=-1.
        """
        n = req_indices.shape[0]
        # Get per-token DCP size from per-request array
        per_token_dcp = self.per_req_dcp_size[req_indices]

        # Compute per-token DCP rank based on each request's DCP group
        # For requests with a DCP group, find this GPU's rank within that group
        per_token_dcp_rank = np.zeros(n, dtype=np.int32)
        unique_reqs = np.unique(req_indices)
        for row_idx in unique_reqs:
            token_mask = req_indices == row_idx
            dcp_group = self.per_req_dcp_group.get(int(row_idx))
            if dcp_group is not None and self.my_global_rank in dcp_group:
                rank_in_group = dcp_group.index(self.my_global_rank)
            else:
                # Not in this seq's DCP group, or dcp=1 (use global rank)
                rank_in_group = self.dcp_rank
            per_token_dcp_rank[token_mask] = rank_in_group

        # Effective CP world size per token
        per_token_cp = self.pcp_world_size * per_token_dcp
        total_cp_rank = self.pcp_rank * per_token_dcp + per_token_dcp_rank

        # Virtual block size per token
        virtual_block_size = self.block_size * per_token_cp

        block_table_indices = (
            req_indices * self.max_num_blocks_per_req
            + positions // virtual_block_size
        )
        block_numbers = self.block_table.np.ravel()[block_table_indices]

        virtual_block_offsets = positions % virtual_block_size

        # Mask: token is local if its interleave rank matches this rank
        mask = (
            virtual_block_offsets
            // self.cp_kv_cache_interleave_size
            % per_token_cp
            == total_cp_rank
        )

        block_offsets = (
            virtual_block_offsets
            // (per_token_cp * self.cp_kv_cache_interleave_size)
            * self.cp_kv_cache_interleave_size
            + virtual_block_offsets % self.cp_kv_cache_interleave_size
        )

        slot_mapping = block_numbers * self.block_size + block_offsets
        self.slot_mapping.np[:n] = np.where(mask, slot_mapping, -1)

    def commit_block_table(self, num_reqs: int) -> None:
        self.block_table.copy_to_gpu(num_reqs)

    def commit_slot_mapping(self, num_tokens: int) -> None:
        self.slot_mapping.copy_to_gpu(num_tokens)

    def clear(self) -> None:
        self.block_table.gpu.fill_(0)
        self.block_table.cpu.fill_(0)

    @staticmethod
    def map_to_kernel_blocks(
        kv_manager_block_ids: np.ndarray,
        blocks_per_kv_block: int,
        kernel_block_arange: np.ndarray,
    ) -> np.ndarray:
        """Convert kv_manager_block_id IDs to kernel block IDs.

        Example:
            # kv_manager_block_ids: 32 tokens,
            # Kernel block size: 16 tokens
            # blocks_per_kv_block = 2
            >>> kv_manager_block_ids = np.array([0, 1, 2])
            >>> Result: [0, 1, 2, 3, 4, 5]

            # Each kv_manager_block_id maps to 2 kernel block id:
            # kv_manager_block_id 0 → kernel block id [0, 1]
            # kv_manager_block_id 1 → kernel block id [2, 3]
            # kv_manager_block_id 2 → kernel block id [4, 5]
        """
        if blocks_per_kv_block == 1:
            return kv_manager_block_ids

        kernel_block_ids = (
            kv_manager_block_ids.reshape(-1, 1) * blocks_per_kv_block
            + kernel_block_arange
        )

        return kernel_block_ids.reshape(-1)

    def get_device_tensor(self, num_reqs: int) -> torch.Tensor:
        """Returns the device tensor of the block table."""
        return self.block_table.gpu[:num_reqs]

    def get_cpu_tensor(self) -> torch.Tensor:
        """Returns the CPU tensor of the block table."""
        return self.block_table.cpu

    def get_numpy_array(self) -> np.ndarray:
        """Returns the numpy array of the block table."""
        return self.block_table.np

    def _make_buffer(
        self, *size: int | torch.SymInt, dtype: torch.dtype
    ) -> CpuGpuBuffer:
        return CpuGpuBuffer(
            *size, dtype=dtype, device=self.device, pin_memory=self.pin_memory
        )

    # === Dynamic DCP methods ===

    def set_req_dcp_info(
        self, row_idx: int, dcp_size: int, dcp_group: list[int]
    ) -> None:
        """Set/update the DCP info for a request at the given row index."""
        self.per_req_dcp_size[row_idx] = dcp_size
        self.per_req_dcp_group[row_idx] = dcp_group

    def get_req_dcp_size(self, row_idx: int) -> int:
        """Get the DCP size for a request at the given row index."""
        return int(self.per_req_dcp_size[row_idx])

    def compute_block_moves(
        self,
        row_idx: int,
        old_dcp_size: int,
        new_dcp_size: int,
        old_dcp_group: list[int],
        new_dcp_group: list[int],
    ) -> list[BlockMoveOp]:
        """Compute block moves needed when upgrading DCP for a request.

        Uses interleave rule: block i is assigned to
        dcp_group[i % dcp_size].
        """
        num_blocks = self.num_blocks_per_row[row_idx]
        block_table_np = self.block_table.np
        moves = []
        for block_idx in range(num_blocks):
            block_id = int(block_table_np[row_idx, block_idx])
            old_gpu = old_dcp_group[block_idx % old_dcp_size]
            new_gpu = new_dcp_group[block_idx % new_dcp_size]
            if old_gpu != new_gpu:
                moves.append(BlockMoveOp(
                    block_id=block_id,
                    src_gpu=old_gpu,
                    dst_gpu=new_gpu,
                ))
        # Update DCP info after computing moves
        self.set_req_dcp_info(row_idx, new_dcp_size, new_dcp_group)
        return moves

    def clear_req_dcp_info(self, row_idx: int) -> None:
        """Clear DCP info for a completed/freed request."""
        self.per_req_dcp_size[row_idx] = 1
        self.per_req_dcp_group.pop(row_idx, None)


class MultiGroupBlockTable:
    """The BlockTables for each KV cache group."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        block_sizes: list[int],
        kernel_block_sizes: list[int],
        num_speculative_tokens: int = 0,
        cp_kv_cache_interleave_size: int = 1,
    ) -> None:
        # Note(hc): each dcp rank only store
        # (max_model_len//dcp_world_size) tokens in kvcache,
        # so the block_size which used for calc max_num_blocks_per_req
        # must be multiplied by dcp_world_size.
        try:
            pcp_world_size = get_pcp_group().world_size
        except AssertionError:
            # PCP might not be initialized in testing
            pcp_world_size = 1
        try:
            dcp_world_size = get_dcp_group().world_size
        except AssertionError:
            # DCP might not be initialized in testing
            dcp_world_size = 1

        if len(kernel_block_sizes) != len(block_sizes):
            raise ValueError(
                f"kernel_block_sizes length ({len(kernel_block_sizes)}) "
                f"must match block_sizes length ({len(block_sizes)})"
            )

        total_cp_world_size = dcp_world_size * pcp_world_size

        self.block_tables = [
            BlockTable(
                block_size,
                max_num_reqs,
                max(
                    cdiv(max_model_len, block_size * total_cp_world_size),
                    1 + num_speculative_tokens,
                ),
                max_num_batched_tokens,
                pin_memory,
                device,
                kernel_block_size,
                cp_kv_cache_interleave_size,
            )
            for block_size, kernel_block_size in zip(block_sizes, kernel_block_sizes)
        ]

    def append_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        for i, block_table in enumerate(self.block_tables):
            block_table.append_row(block_ids[i], row_idx)

    def add_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        for i, block_table in enumerate(self.block_tables):
            block_table.add_row(block_ids[i], row_idx)

    def move_row(self, src: int, tgt: int) -> None:
        for block_table in self.block_tables:
            block_table.move_row(src, tgt)

    def swap_row(self, src: int, tgt: int) -> None:
        for block_table in self.block_tables:
            block_table.swap_row(src, tgt)

    def compute_slot_mapping(
        self, req_indices: np.ndarray, positions: np.ndarray
    ) -> None:
        for block_table in self.block_tables:
            block_table.compute_slot_mapping(req_indices, positions)

    def commit_block_table(self, num_reqs: int) -> None:
        for block_table in self.block_tables:
            block_table.commit_block_table(num_reqs)

    def commit_slot_mapping(self, num_tokens: int) -> None:
        for block_table in self.block_tables:
            block_table.commit_slot_mapping(num_tokens)

    def clear(self) -> None:
        for block_table in self.block_tables:
            block_table.clear()

    def __getitem__(self, idx: int) -> "BlockTable":
        """Returns the BlockTable for the i-th KV cache group."""
        return self.block_tables[idx]
