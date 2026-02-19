# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DCP decision makers (Threshold + Hybrid)."""

import pytest

from vllm.v1.core.dcp_decision_maker import (
    DCPState,
    HybridDCPDecisionMaker,
    SeqInfo,
    ThresholdDCPDecisionMaker,
    _parse_threshold_table,
)


# === Threshold table parsing ===

def test_parse_threshold_table():
    """Test threshold table parsing."""
    assert _parse_threshold_table("1024:2,2048:4,4096:8") == [
        (1024, 2), (2048, 4), (4096, 8)]
    assert _parse_threshold_table("") == []
    assert _parse_threshold_table("0:4") == [(0, 4)]
    # Unsorted input should be sorted
    assert _parse_threshold_table("4096:8,1024:2") == [(1024, 2), (4096, 8)]
    with pytest.raises(ValueError):
        _parse_threshold_table("invalid")


# === ThresholdDCPDecisionMaker ===

def test_threshold_basic_decisions():
    """Test ThresholdDCPDecisionMaker basic upgrade logic."""
    maker = ThresholdDCPDecisionMaker(
        threshold_table="1024:2,2048:4,4096:8",
        max_dcp_size=8, min_dcp_size=1, total_gpus=8,
    )
    state = DCPState(
        sequences=[], gpu_kv_usage={}, total_gpus=8,
        tp_size=4, dp_size=2,
    )

    # Short sequence: no upgrade
    state.sequences = [SeqInfo("s1", current_len=500, current_dcp=1, home_gpu=0)]
    assert len(maker.decide(state)) == 0

    # At 1024: upgrade to dcp=2
    state.sequences = [SeqInfo("s1", current_len=1024, current_dcp=1, home_gpu=0)]
    decisions = maker.decide(state)
    assert len(decisions) == 1 and decisions[0].new_dcp_size == 2

    # At 2048 already dcp=2: upgrade to dcp=4
    state.sequences = [SeqInfo("s1", current_len=2048, current_dcp=2, home_gpu=0)]
    decisions = maker.decide(state)
    assert len(decisions) == 1 and decisions[0].new_dcp_size == 4

    # Already at target: no upgrade
    state.sequences = [SeqInfo("s1", current_len=2048, current_dcp=4, home_gpu=0)]
    assert len(maker.decide(state)) == 0


def test_threshold_max_dcp_size():
    """Test that max_dcp_size caps the upgrade."""
    maker = ThresholdDCPDecisionMaker(
        threshold_table="0:8", max_dcp_size=4, total_gpus=8,
    )
    state = DCPState(
        sequences=[SeqInfo("s1", current_len=100, current_dcp=1, home_gpu=0)],
        gpu_kv_usage={}, total_gpus=8, tp_size=4, dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) == 1 and decisions[0].new_dcp_size == 4


def test_threshold_static_dcp_equivalence():
    """Threshold '0:N' + max_dcp_size=N is equivalent to static dcp=N."""
    maker = ThresholdDCPDecisionMaker(
        threshold_table="0:4", max_dcp_size=4, total_gpus=8,
    )
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=0, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=100, current_dcp=1, home_gpu=0),
            SeqInfo("s3", current_len=5000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={}, total_gpus=8, tp_size=4, dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) == 3
    assert all(d.new_dcp_size == 4 for d in decisions)


# === HybridDCPDecisionMaker ===

def test_hybrid_idle_driven():
    """Test idle-driven upgrade in HybridDCPDecisionMaker."""
    maker = HybridDCPDecisionMaker(
        triggers="idle",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
    )

    # GPUs 4-7 are idle (0% usage)
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=4000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=2000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={i: 0.5 if i < 4 else 0.0 for i in range(8)},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) > 0
    # Longest sequence should be upgraded first
    assert decisions[0].seq_id == "s1"


def test_hybrid_pressure_driven():
    """Test pressure-driven upgrade in HybridDCPDecisionMaker."""
    maker = HybridDCPDecisionMaker(
        triggers="pressure",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
        pressure_high_watermark=0.85,
    )

    # GPU 0 is under high pressure
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=6000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=1000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={0: 0.90, 1: 0.30, 2: 0.30, 3: 0.30},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) >= 1
    # Longest sequence should be upgraded first
    assert decisions[0].seq_id == "s1"


def test_hybrid_threshold_fallback():
    """Test threshold fallback in HybridDCPDecisionMaker."""
    maker = HybridDCPDecisionMaker(
        triggers="threshold",
        threshold_table="1024:2,4096:4",
        max_dcp_size=8,
        total_gpus=8,
    )

    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=5000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=500, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    # s1 should upgrade to dcp=4, s2 should not upgrade
    assert len(decisions) == 1
    assert decisions[0].seq_id == "s1"
    assert decisions[0].new_dcp_size == 4


def test_hybrid_no_triggers():
    """Test that no triggers means no decisions."""
    maker = HybridDCPDecisionMaker(
        triggers="",
        threshold_table="0:8",
        max_dcp_size=8,
        total_gpus=8,
    )

    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=5000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) == 0


def test_idle_driven_space_check():
    """Test that idle-driven upgrade stops when space is insufficient."""
    maker = HybridDCPDecisionMaker(
        triggers="idle",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
    )

    # GPUs 4-7 are idle but have very little capacity left
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=4000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=3000, current_dcp=1, home_gpu=0),
            SeqInfo("s3", current_len=2000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={i: 0.5 if i < 4 else 0.95 for i in range(8)},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    # With 95% usage on "idle" GPUs (only 5% free = 0.2 total capacity),
    # the idle-driven strategy should find very limited space.
    # GPUs 4-7 have usage >= idle_threshold (0.1), so they are NOT idle.
    # No idle GPUs means no idle-driven decisions.
    assert len(decisions) == 0


def test_cross_dp_upgrade():
    """Test that dcp_size > tp_size triggers cross-DP upgrade."""
    maker = HybridDCPDecisionMaker(
        triggers="threshold",
        threshold_table="0:8",
        max_dcp_size=8,
        total_gpus=8,
    )

    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=5000, current_dcp=4, home_gpu=0),
        ],
        gpu_kv_usage={},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    # Threshold says dcp=8 for all lengths, current is 4, should upgrade to 8
    assert len(decisions) == 1
    assert decisions[0].new_dcp_size == 8
    # dcp=8 > tp_size=4, this is a cross-DP upgrade
    assert decisions[0].new_dcp_size > state.tp_size


def test_idle_driven_multi_level_upgrade():
    """Test that idle-driven can upgrade beyond 2x (multi-level)."""
    maker = HybridDCPDecisionMaker(
        triggers="idle",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
    )

    # All GPUs 4-7 are completely idle
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=4000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={i: 0.3 if i < 4 else 0.0 for i in range(8)},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    assert len(decisions) == 1
    # With plenty of idle capacity, should upgrade beyond 2x
    assert decisions[0].new_dcp_size > 2


def test_pressure_driven_multi_seq():
    """Test that pressure-driven upgrades multiple sequences."""
    maker = HybridDCPDecisionMaker(
        triggers="pressure",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
        pressure_high_watermark=0.85,
        pressure_low_watermark=0.50,
    )

    # GPU 0 is under extreme pressure
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=6000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=4000, current_dcp=1, home_gpu=0),
            SeqInfo("s3", current_len=2000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={0: 0.95, 1: 0.30, 2: 0.30, 3: 0.30},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
)
    decisions = maker.decide(state)
    # With low_watermark=0.50 and high usage, should upgrade multiple seqs
    assert len(decisions) >= 2
    # Longest first
    assert decisions[0].seq_id == "s1"


def test_idle_score_method_current_len():
    """Test that idle_score_method='current_len' uses length-based scoring."""
    maker = HybridDCPDecisionMaker(
        triggers="idle",
        threshold_table="",
        max_dcp_size=8,
        total_gpus=8,
        idle_score_method="current_len",
    )

    # GPUs 4-7 are idle
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=1000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=5000, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={i: 0.3 if i < 4 else 0.0 for i in range(8)},
        total_gpus=8,
        tp_size=4,
        dp_size=2,
    )
    decisions = maker.decide(state)
    assert len(decisions) > 0
    # With current_len scoring, s2 (5000) should be prioritized over s1 (1000)
    assert decisions[0].seq_id == "s2"


def test_idle_driven_length_weighted_cost():
    """Test that idle-driven uses length-weighted cost estimation."""
    maker = HybridDCPDecisionMaker(
        triggers="idle",
        threshold_table="",
        max_dcp_size=4,
        total_gpus=4,
    )

    # GPU 0 has 2 sequences: one long (4000), one short (100)
    # GPU 0 usage is 0.5. With length-weighted cost:
    # s1's share = 0.5 * 4000/4100 ≈ 0.488
    # s2's share = 0.5 * 100/4100 ≈ 0.012
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=4000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=100, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0},
        total_gpus=4,
        tp_size=4,
        dp_size=1,
    )
    decisions = maker.decide(state)
    # Both should be upgraded since there's plenty of idle space
    assert len(decisions) >= 1
    # s1 should be first (higher score)
    assert decisions[0].seq_id == "s1"


def test_pressure_driven_length_weighted_share():
    """Test that pressure-driven uses length-weighted share estimation."""
    maker = HybridDCPDecisionMaker(
        triggers="pressure",
        threshold_table="",
        max_dcp_size=4,
        total_gpus=4,
        pressure_high_watermark=0.85,
        pressure_low_watermark=0.50,
    )

    # GPU 0 has one long seq (8000) and one short seq (200)
    # With length-weighted share, the long seq contributes ~97.6% of usage
    state = DCPState(
        sequences=[
            SeqInfo("s1", current_len=8000, current_dcp=1, home_gpu=0),
            SeqInfo("s2", current_len=200, current_dcp=1, home_gpu=0),
        ],
        gpu_kv_usage={0: 0.90, 1: 0.10, 2: 0.10, 3: 0.10},
        total_gpus=4,
        tp_size=4,
        dp_size=1,
    )
    decisions = maker.decide(state)
    assert len(decisions) >= 1
    # Longest sequence should be upgraded first
    assert decisions[0].seq_id == "s1"
