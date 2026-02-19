# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP Decision Maker for per-sequence dynamic DCP.

Provides the abstract interface and concrete strategies for deciding
when and how to upgrade a sequence's DCP size.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class SeqInfo:
    """Information about a running sequence for DCP decisions."""
    seq_id: str
    current_len: int
    current_dcp: int
    home_gpu: int  # The GPU rank where this sequence originates
    prompt_group_id: int | None = None  # For GRPO prompt group tracking


@dataclass
class SeqDCPInfo:
    """Per-sequence DCP state maintained by the scheduler."""
    dcp_size: int = 1
    dcp_group: list[int] = field(default_factory=lambda: [0])
    home_gpu: int = 0  # Original home GPU rank (stable across upgrades)


@dataclass
class DCPState:
    """Snapshot of the system state for DCP decision making."""
    sequences: list[SeqInfo]
    gpu_kv_usage: dict[int, float]  # gpu_rank -> usage ratio [0, 1]
    total_gpus: int
    tp_size: int
    dp_size: int

@dataclass
class DCPUpgradeDecision:
    """A decision to upgrade a sequence's DCP size."""
    seq_id: str
    new_dcp_size: int


class DCPDecisionMaker(ABC):
    """Abstract base class for DCP decision strategies."""

    @abstractmethod
    def decide(self, state: DCPState) -> list[DCPUpgradeDecision]:
        """Given the current system state, return upgrade decisions."""
        ...


def _parse_threshold_table(table_str: str) -> list[tuple[int, int]]:
    """Parse 'len1:dcp1,len2:dcp2' into sorted list of (len, dcp) tuples."""
    if not table_str.strip():
        return []
    entries = []
    for entry in table_str.split(","):
        parts = entry.strip().split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid threshold table entry: {entry}")
        entries.append((int(parts[0]), int(parts[1])))
    entries.sort(key=lambda x: x[0])
    return entries


class ThresholdDCPDecisionMaker(DCPDecisionMaker):
    """Simple threshold-based DCP decision maker.

    Upgrades a sequence's DCP size when its length exceeds
    predefined thresholds. This is the simplest strategy,
    used to validate the pipeline end-to-end.
    """

    def __init__(
        self,
        threshold_table: str = "1024:2,2048:4,4096:8",
        max_dcp_size: int = 0,
        min_dcp_size: int = 1,
        total_gpus: int = 1,
    ):
        self.thresholds = _parse_threshold_table(threshold_table)
        self.max_dcp_size = max_dcp_size if max_dcp_size > 0 else total_gpus
        self.min_dcp_size = min_dcp_size

    def _target_dcp_for_length(self, seq_len: int) -> int:
        """Determine the target DCP size for a given sequence length."""
        target = self.min_dcp_size
        for threshold_len, dcp_size in self.thresholds:
            if seq_len >= threshold_len:
                target = max(target, dcp_size)
            else:
                break
        return min(target, self.max_dcp_size)

    def decide(self, state: DCPState) -> list[DCPUpgradeDecision]:
        decisions = []
        for seq in state.sequences:
            target = self._target_dcp_for_length(seq.current_len)
            if target > seq.current_dcp:
                decisions.append(
                    DCPUpgradeDecision(
                        seq_id=seq.seq_id,
                        new_dcp_size=target,
                    )
                )
        return decisions


class HybridDCPDecisionMaker(DCPDecisionMaker):
    """Hybrid DCP decision maker combining idle, pressure, and threshold.

    Evaluates triggers in priority order:
    1. Idle-driven: GPU idle space detected -> upgrade highest-score seqs
    2. Pressure-driven: KV usage > high watermark -> spread longest seqs
    3. Threshold: sequence length exceeds predefined thresholds
    """

    def __init__(
        self,
        triggers: str = "idle,pressure,threshold",
        threshold_table: str = "1024:2,2048:4,4096:8",
        max_dcp_size: int = 0,
        min_dcp_size: int = 1,
        total_gpus: int = 1,
        pressure_high_watermark: float = 0.85,
        pressure_low_watermark: float = 0.70,
        idle_score_method: str = "grpo",
        idle_threshold: float = 0.1,
    ):
        self.enabled_triggers = set(triggers.split(","))
        self.max_dcp_size = max_dcp_size if max_dcp_size > 0 else total_gpus
        self.min_dcp_size = min_dcp_size
        self.total_gpus = total_gpus
        self.high_watermark = pressure_high_watermark
        self.low_watermark = pressure_low_watermark
        self.idle_score_method = idle_score_method
        self.idle_threshold = idle_threshold
        self.thresholds = _parse_threshold_table(threshold_table)

        # Lazy import to avoid circular dependency
        self._prompt_group_tracker = None

    @property
    def prompt_group_tracker(self):
        if self._prompt_group_tracker is None:
            from vllm.v1.core.prompt_group_tracker import PromptGroupTracker
            self._prompt_group_tracker = PromptGroupTracker()
        return self._prompt_group_tracker

    def _score_sequence(self, seq: SeqInfo) -> float:
        """Score a sequence for upgrade priority.

        Supports multiple scoring methods:
        - grpo: current_len * estimated_remaining (using prompt group tracker)
        - current_len: just the current length
        - remaining_upper: max_tokens - current_len (upper bound on remaining)
        """
        if self.idle_score_method == "current_len":
            return float(seq.current_len)
        elif self.idle_score_method == "remaining_upper":
            # Use max_dcp_size as proxy for max_tokens when unavailable
            remaining = self.prompt_group_tracker.estimate_remaining(
                None, seq.current_len
            )
            return float(remaining)
        else:
            # Default: grpo — current_len * estimated_remaining
            remaining = self.prompt_group_tracker.estimate_remaining(
                seq.prompt_group_id, seq.current_len
            )
            return float(seq.current_len * remaining)

    def _find_idle_gpus(self, state: DCPState) -> list[int]:
        """Find GPUs with low KV usage (potential idle)."""
        if not state.gpu_kv_usage:
            return []
        return [
            gpu for gpu, usage in state.gpu_kv_usage.items()
            if usage < self.idle_threshold
        ]

    def _next_power_of_2(self, n: int) -> int:
        """Find next power of 2 >= n, capped at max_dcp_size."""
        p = 1
        while p < n:
            p *= 2
        return min(p, self.max_dcp_size)

    def _idle_driven(self, state: DCPState) -> list[DCPUpgradeDecision]:
        """Upgrade highest-score sequences when GPUs are idle.

        Supports multi-level upgrades (not limited to doubling).
        Estimates cost using sequence's actual block count on new GPUs.
        """
        idle_gpus = self._find_idle_gpus(state)
        if not idle_gpus:
            return []

        # Estimate available space on idle GPUs (in terms of usage headroom)
        available_capacity = sum(
            1.0 - state.gpu_kv_usage.get(gpu, 0.0)
            for gpu in idle_gpus
        )
        if available_capacity <= 0:
            return []

        # Pre-compute total blocks on each home GPU for proportional cost
        home_gpu_total_len: dict[int, int] = {}
        for seq in state.sequences:
            home_gpu_total_len[seq.home_gpu] = (
                home_gpu_total_len.get(seq.home_gpu, 0) + seq.current_len
            )

        scored = sorted(
            state.sequences,
            key=lambda s: self._score_sequence(s),
            reverse=True,
        )
        decisions = []
        remaining_capacity = available_capacity
        for seq in scored:
            if seq.current_dcp >= self.max_dcp_size:
                continue
            # Estimate this sequence's share of home GPU usage
            total_len_on_home = home_gpu_total_len.get(seq.home_gpu, 1)
            home_usage = state.gpu_kv_usage.get(seq.home_gpu, 0.0)
            seq_usage = (home_usage * seq.current_len
                         / max(total_len_on_home, 1))

            best_new_dcp = seq.current_dcp
            candidate = seq.current_dcp * 2
            while candidate <= self.max_dcp_size:
                # Cost: seq's KV spread to new GPUs
                new_gpus_needed = candidate - seq.current_dcp
                cost_per_new_gpu = seq_usage / max(candidate, 1)
                total_cost = cost_per_new_gpu * new_gpus_needed
                if total_cost <= remaining_capacity:
                    best_new_dcp = candidate
                    candidate *= 2
                else:
                    break
            if best_new_dcp > seq.current_dcp:
                new_gpus_needed = best_new_dcp - seq.current_dcp
                cost = (seq_usage / max(best_new_dcp, 1)) * new_gpus_needed
                remaining_capacity -= cost
                decisions.append(
                    DCPUpgradeDecision(seq.seq_id, best_new_dcp)
                )
        return decisions

    def _pressure_driven(self, state: DCPState) -> list[DCPUpgradeDecision]:
        """Upgrade longest sequences when KV pressure is high.

        Loops upgrading multiple sequences until estimated usage drops
        below low_watermark, not just one. Uses length-weighted share
        estimation for more accurate per-sequence contribution.
        """
        if not state.gpu_kv_usage:
            return []
        max_usage = max(state.gpu_kv_usage.values())
        if max_usage <= self.high_watermark:
            return []

        # Pre-compute total length per home GPU for proportional share
        home_gpu_total_len: dict[int, int] = {}
        for seq in state.sequences:
            home_gpu_total_len[seq.home_gpu] = (
                home_gpu_total_len.get(seq.home_gpu, 0) + seq.current_len
            )

        # Sort by current length descending (longest first)
        sorted_seqs = sorted(
            state.sequences,
            key=lambda s: s.current_len,
            reverse=True,
        )
        decisions = []
        estimated_usage = max_usage
        for seq in sorted_seqs:
            if estimated_usage <= self.low_watermark:
                break
            if seq.current_dcp >= self.max_dcp_size:
                continue
            new_dcp = min(seq.current_dcp * 2, self.max_dcp_size)
            # Estimate usage reduction using length-weighted share
            home_usage = state.gpu_kv_usage.get(seq.home_gpu, 0.0)
            total_len_on_home = home_gpu_total_len.get(seq.home_gpu, 1)
            seq_share = home_usage * seq.current_len / max(
                total_len_on_home, 1)
            usage_reduction = seq_share * (1.0 - seq.current_dcp / new_dcp)
            estimated_usage -= usage_reduction
            decisions.append(
                DCPUpgradeDecision(seq.seq_id, new_dcp)
            )
        return decisions

    def _threshold_driven(self, state: DCPState) -> list[DCPUpgradeDecision]:
        """Upgrade sequences that exceed length thresholds."""
        decisions = []
        for seq in state.sequences:
            target = self.min_dcp_size
            for threshold_len, dcp_size in self.thresholds:
                if seq.current_len >= threshold_len:
                    target = max(target, dcp_size)
                else:
                    break
            target = min(target, self.max_dcp_size)
            if target > seq.current_dcp:
                decisions.append(
                    DCPUpgradeDecision(seq.seq_id, target)
                )
        return decisions

    def decide(self, state: DCPState) -> list[DCPUpgradeDecision]:
        # Priority order: idle > pressure > threshold
        if "idle" in self.enabled_triggers:
            decisions = self._idle_driven(state)
            if decisions:
                return decisions

        if "pressure" in self.enabled_triggers:
            decisions = self._pressure_driven(state)
            if decisions:
                return decisions

        if "threshold" in self.enabled_triggers:
            return self._threshold_driven(state)

        return []