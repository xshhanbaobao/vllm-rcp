# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for PromptGroupTracker."""


def test_basic_estimation():
    """Test basic remaining length estimation."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192)

    # No data: fallback to max_tokens - current_len
    remaining = tracker.estimate_remaining(prompt_group_id=1, current_len=1000)
    assert remaining == 7192

    # Record some completions
    tracker.record_completion(prompt_group_id=1, final_len=3000)
    tracker.record_completion(prompt_group_id=1, final_len=4000)

    # Estimate for sequence at 1000 tokens
    remaining = tracker.estimate_remaining(prompt_group_id=1, current_len=1000)
    # Average of [3000, 4000] = 3500, remaining = 3500 - 1000 = 2500
    assert remaining == 2500


def test_no_prompt_group():
    """Test estimation without prompt group."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=4096)
    remaining = tracker.estimate_remaining(prompt_group_id=None, current_len=1000)
    assert remaining == 3096


def test_longer_than_completed():
    """Test when current sequence is longer than all completed ones."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192)
    tracker.record_completion(prompt_group_id=1, final_len=2000)
    tracker.record_completion(prompt_group_id=1, final_len=3000)

    # Current sequence at 5000, longer than all completed
    remaining = tracker.estimate_remaining(prompt_group_id=1, current_len=5000)
    # Falls back to max_tokens - current_len
    assert remaining == 3192


def test_clear_group():
    """Test clearing a prompt group."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192)
    tracker.record_completion(prompt_group_id=1, final_len=3000)
    tracker.clear_group(1)

    # After clearing, should fall back
    remaining = tracker.estimate_remaining(prompt_group_id=1, current_len=1000)
    assert remaining == 7192


def test_eviction_on_max_groups():
    """Test that oldest groups are evicted when max_groups is exceeded."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192, max_groups=3)

    # Add 3 groups
    tracker.record_completion(prompt_group_id=1, final_len=1000)
    tracker.record_completion(prompt_group_id=2, final_len=2000)
    tracker.record_completion(prompt_group_id=3, final_len=3000)
    assert len(tracker.completed) == 3

    # Adding a 4th group should evict group 1
    tracker.record_completion(prompt_group_id=4, final_len=4000)
    assert len(tracker.completed) == 3
    assert 1 not in tracker.completed
    assert 4 in tracker.completed

    # Group 1 should now fall back to max_tokens estimate
    remaining = tracker.estimate_remaining(prompt_group_id=1, current_len=500)
    assert remaining == 7692


def test_clear_group_removes_from_order():
    """Test that clear_group also removes from _group_order."""
    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192, max_groups=3)

    tracker.record_completion(prompt_group_id=1, final_len=1000)
    tracker.record_completion(prompt_group_id=2, final_len=2000)
    tracker.clear_group(1)

    # Group 1 should be removed from both completed and _group_order
    assert 1 not in tracker.completed
    assert 1 not in tracker._group_order

    # Adding 2 more groups should NOT evict group 2
    # (since group 1 was properly cleaned from _group_order)
    tracker.record_completion(prompt_group_id=3, final_len=3000)
    tracker.record_completion(prompt_group_id=4, final_len=4000)
    assert 2 in tracker.completed


def test_deque_performance():
    """Test that _group_order uses deque for O(1) popleft."""
    from collections import deque

    from vllm.v1.core.prompt_group_tracker import PromptGroupTracker

    tracker = PromptGroupTracker(max_tokens=8192, max_groups=100)
    assert isinstance(tracker._group_order, deque)
