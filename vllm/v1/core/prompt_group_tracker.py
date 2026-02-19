# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt Group Tracker for GRPO-based remaining length estimation.

In GRPO (Group Relative Policy Optimization), multiple rollouts share
the same prompt. By tracking completed rollout lengths within a prompt
group, we can estimate how long remaining rollouts will take.
"""

from collections import defaultdict, deque

from vllm.logger import init_logger

logger = init_logger(__name__)


class PromptGroupTracker:
    """Tracks completed rollout lengths per prompt group for GRPO.

    Uses completed rollout lengths from the same prompt group to
    estimate remaining generation length for active sequences.
    Automatically evicts oldest groups when max_groups is exceeded.
    """

    def __init__(self, max_tokens: int = 8192, max_groups: int = 10000):
        self.max_tokens = max_tokens
        self.max_groups = max_groups
        # prompt_group_id -> list of final lengths
        self.completed: dict[int, list[int]] = defaultdict(list)
        # Track insertion order for LRU eviction (O(1) popleft)
        self._group_order: deque[int] = deque()

    def record_completion(
        self, prompt_group_id: int | None, final_len: int
    ) -> None:
        """Record a completed rollout's final length."""
        if prompt_group_id is not None:
            if prompt_group_id not in self.completed:
                self._group_order.append(prompt_group_id)
            self.completed[prompt_group_id].append(final_len)
            # Evict oldest groups if over limit
            while len(self.completed) > self.max_groups:
                oldest = self._group_order.popleft()
                self.completed.pop(oldest, None)

    def estimate_remaining(
        self, prompt_group_id: int | None, current_len: int
    ) -> int:
        """Estimate remaining tokens for a sequence.

        Uses same-prompt completed rollouts if available,
        falls back to max_tokens - current_len.
        """
        if prompt_group_id is None:
            return max(self.max_tokens - current_len, 1)

        completed = self.completed.get(prompt_group_id, [])
        if not completed:
            return max(self.max_tokens - current_len, 1)

        # Use completed rollouts that were at least as long as current
        longer = [length for length in completed if length >= current_len]
        if longer:
            expected_final = sum(longer) // len(longer)
        else:
            # Current sequence is longer than all completed ones
            expected_final = self.max_tokens

        return max(expected_final - current_len, 1)

    def clear_group(self, prompt_group_id: int) -> None:
        """Clear tracking data for a completed prompt group."""
        self.completed.pop(prompt_group_id, None)
        # Remove from order tracking to prevent stale entries
        try:
            self._group_order.remove(prompt_group_id)
        except ValueError:
            pass
