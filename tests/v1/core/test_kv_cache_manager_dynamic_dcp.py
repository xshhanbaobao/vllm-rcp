# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KVCacheManager dynamic DCP per-GPU tracking."""

from unittest.mock import patch

from vllm.v1.core.kv_cache_manager import KVCacheManager


def _make_manager(total_gpus: int = 4, blocks_per_gpu: int = 100):
    """Create a KVCacheManager with per-GPU tracking initialized."""
    with patch.object(KVCacheManager, "__init__", lambda self, **kw: None):
        mgr = KVCacheManager.__new__(KVCacheManager)
        mgr._per_gpu_kv_blocks = {}
        mgr._per_gpu_kv_capacity = {}
        mgr._dynamic_dcp_enabled = False
        mgr._req_dcp_info = {}
        mgr.init_per_gpu_tracking(total_gpus, blocks_per_gpu)
        return mgr


def test_per_gpu_tracking_init():
    """Test per-GPU tracking initialization."""
    mgr = _make_manager(total_gpus=8, blocks_per_gpu=1000)
    assert mgr._dynamic_dcp_enabled is True
    assert len(mgr._per_gpu_kv_blocks) == 8
    assert all(v == 0 for v in mgr._per_gpu_kv_blocks.values())
    assert all(v == 1000 for v in mgr._per_gpu_kv_capacity.values())


def test_per_gpu_usage_update_and_query():
    """Test per-GPU usage update, query, and available blocks."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)

    mgr.update_per_gpu_usage(0, 50)
    mgr.update_per_gpu_usage(1, 30)

    usage = mgr.get_per_gpu_usage()
    assert abs(usage[0] - 0.5) < 1e-6
    assert abs(usage[1] - 0.3) < 1e-6
    assert abs(usage[2] - 0.0) < 1e-6

    assert mgr.get_available_blocks([2, 3]) == 200


def test_per_gpu_usage_clamps_to_zero():
    """Test that usage never goes negative."""
    mgr = _make_manager(total_gpus=2, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, -50)
    assert mgr._per_gpu_kv_blocks[0] == 0


def test_per_gpu_tracking_disabled():
    """Test that per-GPU tracking returns empty when disabled."""
    with patch.object(KVCacheManager, "__init__", lambda self, **kw: None):
        mgr = KVCacheManager.__new__(KVCacheManager)
        mgr._per_gpu_kv_blocks = {}
        mgr._per_gpu_kv_capacity = {}
        mgr._dynamic_dcp_enabled = False
        assert mgr.get_per_gpu_usage() == {}
        assert mgr.get_available_blocks([0, 1]) == 0


def test_redistribute_usage_dcp1_to_dcp2():
    """Test per-GPU usage redistribution on DCP upgrade (1 -> 2)."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 80)

    mgr.redistribute_usage(home_gpu=0, old_dcp_size=1,
                           new_dcp_size=2, num_blocks=80)
    # 80 blocks spread across GPUs 0,1: each gets 40
    assert mgr._per_gpu_kv_blocks[0] == 40
    assert mgr._per_gpu_kv_blocks[1] == 40


def test_redistribute_usage_noop_on_downgrade():
    """Test that redistribute is a no-op when old >= new."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 50)
    mgr.redistribute_usage(home_gpu=0, old_dcp_size=2,
                           new_dcp_size=2, num_blocks=50)
    assert mgr._per_gpu_kv_blocks[0] == 50  # unchanged


def test_request_dcp_info_lifecycle():
    """Test set/get/clear request DCP info."""
    mgr = _make_manager()

    mgr.set_request_dcp_info("req1", 2, [0, 1], 0)
    assert mgr.get_request_dcp_info("req1") == (2, [0, 1], 0)
    assert mgr.get_request_dcp_info("nonexistent") is None

    mgr.set_request_dcp_info("req1", 4, [0, 1, 2, 3], 0)
    assert mgr.get_request_dcp_info("req1") == (4, [0, 1, 2, 3], 0)

    mgr.clear_request_dcp_info("req1")
    assert mgr.get_request_dcp_info("req1") is None
    # Clear non-existent should not raise
    mgr.clear_request_dcp_info("nonexistent")


def test_redistribute_usage_multi_level():
    """Test per-GPU usage redistribution for multi-level upgrade (1 -> 4)."""
    mgr = _make_manager(total_gpus=8, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 80)

    mgr.redistribute_usage(home_gpu=0, old_dcp_size=1,
                           new_dcp_size=4, num_blocks=80)
    # 80 blocks spread across GPUs 0,1,2,3: each gets 20
    for gpu in range(4):
        assert mgr._per_gpu_kv_blocks[gpu] == 20
    # GPUs 4-7 should be unchanged
    for gpu in range(4, 8):
        assert mgr._per_gpu_kv_blocks[gpu] == 0


def test_redistribute_usage_with_remainder():
    """Test that redistribute handles non-divisible block counts correctly."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 7)

    mgr.redistribute_usage(home_gpu=0, old_dcp_size=1,
                           new_dcp_size=4, num_blocks=7)
    # 7 blocks across 4 GPUs: 2,2,2,1 (remainder distributed to first GPUs)
    assert mgr._per_gpu_kv_blocks[0] == 2
    assert mgr._per_gpu_kv_blocks[1] == 2
    assert mgr._per_gpu_kv_blocks[2] == 2
    assert mgr._per_gpu_kv_blocks[3] == 1
    # Total should be preserved
    assert sum(mgr._per_gpu_kv_blocks[i] for i in range(4)) == 7


def test_check_per_gpu_capacity_sufficient():
    """Test per-GPU capacity check when space is sufficient."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 50)
    mgr.update_per_gpu_usage(1, 30)

    # Need 40 blocks across [0, 1]: 20 each, GPU 0 has 50 free, GPU 1 has 70
    assert mgr.check_per_gpu_capacity([0, 1], 40) is True


def test_check_per_gpu_capacity_insufficient():
    """Test per-GPU capacity check when space is insufficient."""
    mgr = _make_manager(total_gpus=4, blocks_per_gpu=100)
    mgr.update_per_gpu_usage(0, 95)

    # Need 20 blocks across [0, 1]: 10 each, GPU 0 only has 5 free
    assert mgr.check_per_gpu_capacity([0, 1], 20) is False


def test_check_per_gpu_capacity_disabled():
    """Test that capacity check returns True when tracking is disabled."""
    with patch.object(KVCacheManager, "__init__", lambda self, **kw: None):
        mgr = KVCacheManager.__new__(KVCacheManager)
        mgr._per_gpu_kv_blocks = {}
        mgr._per_gpu_kv_capacity = {}
        mgr._dynamic_dcp_enabled = False
        assert mgr.check_per_gpu_capacity([0, 1], 100) is True
