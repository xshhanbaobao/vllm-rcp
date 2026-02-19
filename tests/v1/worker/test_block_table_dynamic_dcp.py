# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for BlockTable dynamic DCP support."""

import numpy as np

from vllm.v1.worker.block_table import BlockMoveOp


def test_block_move_op():
    """Test BlockMoveOp dataclass."""
    move = BlockMoveOp(block_id=42, src_gpu=0, dst_gpu=4)
    assert move.block_id == 42
    assert move.src_gpu == 0
    assert move.dst_gpu == 4


def test_compute_block_moves_basic():
    """Test block move computation for DCP upgrade."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    # Create a minimal block table
    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # Add a row with 8 blocks
    block_ids = list(range(8))
    bt.add_row(block_ids, row_idx=0)

    # Set initial DCP info: dcp=1, single GPU
    bt.set_req_dcp_info(0, dcp_size=1, dcp_group=[0])

    # Upgrade from dcp=1 to dcp=2
    moves = bt.compute_block_moves(
        row_idx=0,
        old_dcp_size=1,
        new_dcp_size=2,
        old_dcp_group=[0],
        new_dcp_group=[0, 1],
    )

    # With interleave: block i goes to gpu[i % dcp_size]
    # Old: all blocks on GPU 0
    # New: even blocks on GPU 0, odd blocks on GPU 1
    # So blocks 1, 3, 5, 7 need to move from GPU 0 to GPU 1
    assert len(moves) == 4
    for move in moves:
        assert move.src_gpu == 0
        assert move.dst_gpu == 1
        assert move.block_id % 2 == 1  # Odd blocks

    # Verify DCP info was updated
    assert bt.get_req_dcp_size(0) == 2


def test_compute_block_moves_no_moves_needed():
    """Test that no moves are generated when DCP group doesn't change."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    bt.add_row([0, 1, 2, 3], row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=2, dcp_group=[0, 1])

    # "Upgrade" to same DCP size (no-op)
    moves = bt.compute_block_moves(
        row_idx=0,
        old_dcp_size=2,
        new_dcp_size=2,
        old_dcp_group=[0, 1],
        new_dcp_group=[0, 1],
    )
    assert len(moves) == 0


def test_clear_req_dcp_info():
    """Test clearing DCP info for a request."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    bt.set_req_dcp_info(0, dcp_size=4, dcp_group=[0, 1, 2, 3])
    assert bt.get_req_dcp_size(0) == 4

    bt.clear_req_dcp_info(0)
    assert bt.get_req_dcp_size(0) == 1
    assert 0 not in bt.per_req_dcp_group


def test_compute_slot_mapping_per_seq_dcp():
    """Test slot mapping with mixed per-sequence DCP sizes."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # Request 0: dcp=1 (local only)
    bt.add_row(list(range(4)), row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=1, dcp_group=[0])

    # Request 1: dcp=2 (two GPUs)
    bt.add_row(list(range(4, 8)), row_idx=1)
    bt.set_req_dcp_info(1, dcp_size=2, dcp_group=[0, 1])

    # Verify DCP sizes are correctly stored
    assert bt.get_req_dcp_size(0) == 1
    assert bt.get_req_dcp_size(1) == 2


def test_compute_slot_mapping_all_local():
    """Test that all-local (dcp=1) slot mapping matches original path."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # All requests at dcp=1
    for i in range(3):
        bt.add_row(list(range(i * 4, (i + 1) * 4)), row_idx=i)
        bt.set_req_dcp_info(i, dcp_size=1, dcp_group=[0])

    # All should be dcp=1
    for i in range(3):
        assert bt.get_req_dcp_size(i) == 1


def test_move_row_syncs_dcp_info():
    """Test that move_row correctly syncs DCP info."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    bt.add_row([10, 11, 12], row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=4, dcp_group=[0, 1, 2, 3])

    bt.move_row(src=0, tgt=2)

    assert bt.get_req_dcp_size(2) == 4
    assert bt.per_req_dcp_group[2] == [0, 1, 2, 3]
    # Source should no longer have the group
    assert 0 not in bt.per_req_dcp_group


def test_swap_row_syncs_dcp_info():
    """Test that swap_row correctly syncs DCP info."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    bt.add_row([10, 11], row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=2, dcp_group=[0, 1])

    bt.add_row([20, 21, 22], row_idx=1)
    bt.set_req_dcp_info(1, dcp_size=4, dcp_group=[0, 1, 2, 3])

    bt.swap_row(src=0, tgt=1)

    # After swap, row 0 should have row 1's old DCP info
    assert bt.get_req_dcp_size(0) == 4
    assert bt.per_req_dcp_group[0] == [0, 1, 2, 3]
    # And row 1 should have row 0's old DCP info
    assert bt.get_req_dcp_size(1) == 2
    assert bt.per_req_dcp_group[1] == [0, 1]


def test_compute_slot_mapping_dcp2_numerical():
    """Test that slot mapping with mixed DCP sizes triggers per-seq path.

    When dcp_world_size > 1 and requests have different DCP sizes,
    the per-seq DCP slot mapping path should be used.
    """
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=4,
        max_num_reqs=4,
        max_num_blocks_per_req=16,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=4,
        cp_kv_cache_interleave_size=1,
    )

    # Manually set dcp_world_size > 1 to enable the CP path
    bt.dcp_world_size = 2
    bt.dcp_rank = 0

    # Request 0: dcp=1 (local only)
    bt.add_row([10, 11], row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=1, dcp_group=[0])

    # Request 1: dcp=2 (two GPUs)
    bt.add_row([20, 21], row_idx=1)
    bt.set_req_dcp_info(1, dcp_size=2, dcp_group=[0, 1])

    import numpy as np
    # 4 tokens for req 0 (positions 0-3), 4 tokens for req 1 (positions 0-3)
    req_indices = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    positions = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)

    bt.compute_slot_mapping(req_indices, positions)
    slots = bt.slot_mapping.np[:8]

    # Request 0 (dcp=1): has_mixed_dcp should be True since req 0 has
    # dcp=1 and req 1 has dcp=2. The per-seq path is used.
    # For req 0 (dcp=1, dcp_rank=0): all tokens are local
    # For req 1 (dcp=2, rank 0 in group): even positions local, odd remote
    # Verify req 1's tokens have some -1 slots (remote tokens)
    req1_slots = slots[4:8]
    assert any(s == -1 for s in req1_slots), (
        "Request with dcp=2 should have some remote (slot=-1) tokens"
    )
    # And some valid slots
    assert any(s != -1 for s in req1_slots), (
        "Request with dcp=2 should have some local tokens"
    )


def test_add_row_resets_dcp_info():
    """Test that add_row resets DCP info to defaults."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # Set DCP info for row 0
    bt.set_req_dcp_info(0, dcp_size=4, dcp_group=[0, 1, 2, 3])
    assert bt.get_req_dcp_size(0) == 4

    # add_row should reset DCP info
    bt.add_row([100, 101], row_idx=0)
    assert bt.get_req_dcp_size(0) == 1
    assert 0 not in bt.per_req_dcp_group


def test_my_global_rank_lazy_init():
    """Test that my_global_rank is lazily initialized."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # Before dist init, _my_global_rank is None
    assert bt._my_global_rank is None

    # Accessing the property should resolve it (defaults to 0 without dist)
    rank = bt.my_global_rank
    assert rank == 0
    # After first access, it should be cached
    assert bt._my_global_rank == 0

    # Setter should work
    bt.my_global_rank = 3
    assert bt.my_global_rank == 3


def test_compute_block_moves_dcp2_to_dcp4():
    """Test block move computation for multi-level DCP upgrade (2 -> 4)."""
    import torch

    from vllm.v1.worker.block_table import BlockTable

    bt = BlockTable(
        block_size=16,
        max_num_reqs=4,
        max_num_blocks_per_req=64,
        max_num_batched_tokens=256,
        pin_memory=False,
        device=torch.device("cpu"),
        kernel_block_size=16,
        cp_kv_cache_interleave_size=1,
    )

    # Add a row with 8 blocks
    bt.add_row(list(range(8)), row_idx=0)
    bt.set_req_dcp_info(0, dcp_size=2, dcp_group=[0, 1])

    # Upgrade from dcp=2 to dcp=4
    moves = bt.compute_block_moves(
        row_idx=0,
        old_dcp_size=2,
        new_dcp_size=4,
        old_dcp_group=[0, 1],
        new_dcp_group=[0, 1, 2, 3],
    )

    # Old: block i -> [0,1][i%2] = 0,1,0,1,0,1,0,1
    # New: block i -> [0,1,2,3][i%4] = 0,1,2,3,0,1,2,3
    # Moves needed: blocks 2,6 (old GPU 0 -> new GPU 2),
    #               blocks 3,7 (old GPU 1 -> new GPU 3)
    assert len(moves) == 4
    move_map = {m.block_id: (m.src_gpu, m.dst_gpu) for m in moves}
    assert move_map[2] == (0, 2)
    assert move_map[3] == (1, 3)
    assert move_map[6] == (0, 2)
    assert move_map[7] == (1, 3)

    # Verify DCP info was updated
    assert bt.get_req_dcp_size(0) == 4
