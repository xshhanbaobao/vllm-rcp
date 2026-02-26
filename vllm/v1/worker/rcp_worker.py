# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Callable

from vllm.config.rcp_config import RcpConfig
from vllm.v1.core.rcp_kv_cache_migrator import RcpKVCacheMigrator
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.rcp_output import RcpSchedulerOutput


class RcpWorkerCoordinator:
    """Coordinate RCP migration lifecycle with model forward execution."""

    def __init__(self, rcp_config: RcpConfig, migrator: RcpKVCacheMigrator):
        self.config = rcp_config
        self.migrator = migrator

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        rcp_output: RcpSchedulerOutput,
        model_forward_fn: Callable[[SchedulerOutput], object],
    ) -> object:
        for req_id in scheduler_output.finished_req_ids:
            self.migrator.request_rcp_sizes.pop(req_id, None)
        if self.config.rcp_migration_mode == "serial":
            return self._execute_serial(scheduler_output, rcp_output, model_forward_fn)
        return self._execute_parallel(scheduler_output, rcp_output, model_forward_fn)

    def _execute_serial(
        self,
        scheduler_output: SchedulerOutput,
        rcp_output: RcpSchedulerOutput,
        model_forward_fn: Callable[[SchedulerOutput], object],
    ) -> object:
        if rcp_output.has_upgrades:
            self.migrator.coordinate_and_start(rcp_output.upgrade_requests)
            self.migrator.wait_all()
        return model_forward_fn(scheduler_output)

    def _execute_parallel(
        self,
        scheduler_output: SchedulerOutput,
        rcp_output: RcpSchedulerOutput,
        model_forward_fn: Callable[[SchedulerOutput], object],
    ) -> object:
        if rcp_output.has_upgrades:
            self.migrator.coordinate_and_start(rcp_output.upgrade_requests)
        return model_forward_fn(scheduler_output)

    def poll_completed_migrations(self) -> set[str]:
        return self.migrator.poll_completed()
