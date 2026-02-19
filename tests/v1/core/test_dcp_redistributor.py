# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KVCacheRedistributor (mock-based, no GPU required)."""

from collections import defaultdict
from unittest.mock import MagicMock, patch

from vllm.v1.worker.block_table import BlockMoveOp


def test_execute_moves_sorted_order():
    """Test that moves are processed in sorted (src, dst) order.

    This ensures deterministic ordering across all ranks to prevent
    NCCL send/recv deadlocks.
    """
    # Track the order in which _batch_move is called
    call_order = []

    with patch("torch.distributed.get_rank", return_value=0), \
         patch("torch.cuda.Stream") as mock_stream_cls:
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream
        mock_stream.__enter__ = MagicMock(return_value=mock_stream)
        mock_stream.__exit__ = MagicMock(return_value=False)

        from vllm.v1.core.dcp_redistributor import KVCacheRedistributor

        device = MagicMock()
        redistributor = KVCacheRedistributor(device)

        # Patch _batch_move to record call order
        original_batch_move = redistributor._batch_move

        def tracking_batch_move(src, dst, block_ids, kv_caches):
            call_order.append((src, dst))

        redistributor._batch_move = tracking_batch_move

        # Create moves in non-sorted order
        moves = [
            BlockMoveOp(block_id=10, src_gpu=2, dst_gpu=3),
            BlockMoveOp(block_id=20, src_gpu=0, dst_gpu=1),
            BlockMoveOp(block_id=30, src_gpu=2, dst_gpu=3),
            BlockMoveOp(block_id=40, src_gpu=0, dst_gpu=2),
        ]

        redistributor.execute_moves(moves, kv_caches=[], block_size=16)

        # Verify sorted order
        assert call_order == [(0, 1), (0, 2), (2, 3)]


def test_execute_moves_empty():
    """Test that empty moves list is a no-op."""
    with patch("torch.distributed.get_rank", return_value=0), \
         patch("torch.cuda.Stream"):
        from vllm.v1.core.dcp_redistributor import KVCacheRedistributor

        device = MagicMock()
        redistributor = KVCacheRedistributor(device)
        # Should not raise
        redistributor.execute_moves([], kv_caches=[], block_size=16)


def test_execute_moves_groups_by_pair():
    """Test that moves are correctly grouped by (src, dst) pair."""
    grouped_calls = {}

    with patch("torch.distributed.get_rank", return_value=0), \
         patch("torch.cuda.Stream") as mock_stream_cls:
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream
        mock_stream.__enter__ = MagicMock(return_value=mock_stream)
        mock_stream.__exit__ = MagicMock(return_value=False)

        from vllm.v1.core.dcp_redistributor import KVCacheRedistributor

        device = MagicMock()
        redistributor = KVCacheRedistributor(device)

        def tracking_batch_move(src, dst, block_ids, kv_caches):
            grouped_calls[(src, dst)] = block_ids

        redistributor._batch_move = tracking_batch_move

        moves = [
            BlockMoveOp(block_id=1, src_gpu=0, dst_gpu=1),
            BlockMoveOp(block_id=2, src_gpu=0, dst_gpu=1),
            BlockMoveOp(block_id=3, src_gpu=0, dst_gpu=2),
        ]

        redistributor.execute_moves(moves, kv_caches=[], block_size=16)

        # Two groups: (0,1) with blocks [1,2] and (0,2) with block [3]
        assert (0, 1) in grouped_calls
        assert grouped_calls[(0, 1)] == [1, 2]
        assert (0, 2) in grouped_calls
        assert grouped_calls[(0, 2)] == [3]
