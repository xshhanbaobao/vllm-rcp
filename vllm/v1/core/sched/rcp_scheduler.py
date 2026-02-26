# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

import torch.distributed as dist

from vllm.config.rcp_config import RcpConfig
from vllm.distributed.parallel_state import get_dp_group
from vllm.logger import init_logger
from vllm.v1.core.sched.rcp_output import RcpSchedulerOutput
from vllm.v1.request import Request

logger = init_logger(__name__)


class RcpSchedulePolicy(ABC):
    """RCP scheduling policy interface."""

    @abstractmethod
    def decide_rcp_sizes(
        self,
        all_requests: list[Request],
        request_rcp_sizes: dict[str, int],
        local_kv_usage: float,
        all_dp_kv_usages: list[float],
        dp_rank: int,
        dp_size: int,
    ) -> dict[str, int]:
        """Return request_id -> new_rcp_size decisions."""
        raise NotImplementedError


class DynamicRcpPolicy(RcpSchedulePolicy):
    """Default dynamic policy described in RCP design."""

    def __init__(self, config: RcpConfig):
        self.config = config
        self.thresholds = tuple(config.rcp_upgrade_seq_len_thresholds)

    def _target_size_by_seq_len(self, seq_len: int) -> int:
        target = 1
        for threshold in self.thresholds:
            if seq_len >= threshold:
                target *= 2
            else:
                break
        return min(target, self.config.max_rcp_size)

    def decide_rcp_sizes(
        self,
        all_requests: list[Request],
        request_rcp_sizes: dict[str, int],
        local_kv_usage: float,
        all_dp_kv_usages: list[float],
        dp_rank: int,
        dp_size: int,
    ) -> dict[str, int]:
        if not all_requests:
            return {}

        max_usage = max(all_dp_kv_usages) if all_dp_kv_usages else local_kv_usage
        # Owner DP for upgrades: the most memory-pressured DP.
        if local_kv_usage + 1e-6 < max_usage:
            return {}

        out: dict[str, int] = {}
        for req in all_requests:
            old_size = request_rcp_sizes.get(req.request_id, 1)
            if old_size >= self.config.max_rcp_size:
                continue

            seq_len = req.num_tokens
            target_size = self._target_size_by_seq_len(seq_len)
            if target_size <= old_size:
                continue

            # Monotonic, one-level growth per decision.
            out[req.request_id] = min(old_size * 2, target_size)
        return out


class StaticRcpPolicy(RcpSchedulePolicy):
    """Static baseline: all eligible decode requests use max_rcp_size."""

    def __init__(self, config: RcpConfig):
        self.config = config

    def decide_rcp_sizes(
        self,
        all_requests: list[Request],
        request_rcp_sizes: dict[str, int],
        local_kv_usage: float,
        all_dp_kv_usages: list[float],
        dp_rank: int,
        dp_size: int,
    ) -> dict[str, int]:
        out: dict[str, int] = {}
        for req in all_requests:
            old_size = request_rcp_sizes.get(req.request_id, 1)
            if old_size >= self.config.max_rcp_size:
                continue
            out[req.request_id] = min(old_size * 2, self.config.max_rcp_size)
        return out


class RcpScheduler:
    """Scheduler-side RCP controller."""

    def __init__(self, rcp_config: RcpConfig, dp_rank: int, dp_size: int):
        self.config = rcp_config
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.step_counter = 0
        self.local_kv_usage = 0.0
        self.all_dp_kv_usages: list[float] = [0.0] * max(1, dp_size)

        self.request_rcp_sizes: dict[str, int] = {}
        self.migrating_request_ids: set[str] = set()
        self._current_step_upgrades: dict[str, int] = {}

        if rcp_config.rcp_schedule_policy == "dynamic":
            self.policy: RcpSchedulePolicy = DynamicRcpPolicy(rcp_config)
        elif rcp_config.rcp_schedule_policy == "static":
            self.policy = StaticRcpPolicy(rcp_config)
        else:
            raise ValueError(f"Unknown RCP schedule policy: {rcp_config.rcp_schedule_policy}")

    def pre_schedule(
        self, running_requests: list[Request], local_kv_usage: float
    ) -> set[str]:
        """Return request IDs that should be excluded in this step."""
        self.step_counter += 1
        self.local_kv_usage = local_kv_usage
        excluded: set[str] = set()
        self._current_step_upgrades = {}

        # 1) Exclude requests with unfinished migration.
        excluded.update(self.migrating_request_ids)

        # 2) Periodically synchronize per-DP KV usage.
        if self.step_counter % self.config.rcp_kv_cache_sync_interval == 0:
            self._sync_kv_usages()

        # 3) Decide upgrades for decode requests that are not currently migrating.
        eligible_requests = [
            r
            for r in running_requests
            if r.request_id not in excluded
            and r.num_computed_tokens >= r.num_prompt_tokens
        ]
        decisions = self.policy.decide_rcp_sizes(
            eligible_requests,
            self.request_rcp_sizes,
            self.local_kv_usage,
            self.all_dp_kv_usages,
            self.dp_rank,
            self.dp_size,
        )

        for req_id, new_size in decisions.items():
            old_size = self.request_rcp_sizes.get(req_id, 1)
            if new_size > old_size:
                self.request_rcp_sizes[req_id] = new_size
                self._current_step_upgrades[req_id] = new_size
                if self.config.rcp_migration_mode == "parallel":
                    excluded.add(req_id)
                    self.migrating_request_ids.add(req_id)

        # 4) Enforce max_rcp_reqs budget on running requests.
        dist_reqs = [
            r
            for r in running_requests
            if r.request_id not in excluded
            and self.request_rcp_sizes.get(r.request_id, 1) > 1
        ]
        if len(dist_reqs) > self.config.max_rcp_reqs:
            dist_reqs.sort(
                key=lambda r: (r.num_computed_tokens, r.request_id), reverse=True
            )
            for req in dist_reqs[self.config.max_rcp_reqs :]:
                excluded.add(req.request_id)

        return excluded

    def build_rcp_output(self, scheduled_reqs: list[Request]) -> RcpSchedulerOutput:
        return RcpSchedulerOutput(
            request_rcp_sizes={
                req.request_id: self.request_rcp_sizes.get(req.request_id, 1)
                for req in scheduled_reqs
            },
            upgrade_requests=dict(self._current_step_upgrades),
        )

    def mark_migrations_completed(self, request_ids: set[str]) -> None:
        if not request_ids:
            return
        self.migrating_request_ids -= request_ids

    def remove_request(self, request_id: str) -> None:
        self.request_rcp_sizes.pop(request_id, None)
        self.migrating_request_ids.discard(request_id)
        self._current_step_upgrades.pop(request_id, None)

    def _sync_kv_usages(self) -> None:
        if self.dp_size <= 1:
            self.all_dp_kv_usages = [self.local_kv_usage]
            return

        try:
            dp_group = get_dp_group()
            gathered: list[float | None] = [None] * dp_group.world_size
            dist.all_gather_object(
                gathered, float(self.local_kv_usage), group=dp_group.cpu_group
            )
            self.all_dp_kv_usages = [float(x or 0.0) for x in gathered]
        except Exception as e:
            logger.warning(
                "RCP KV usage sync failed, falling back to local-only usage: %s", e
            )
            self.all_dp_kv_usages = [self.local_kv_usage] * max(1, self.dp_size)
