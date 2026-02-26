# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field


@dataclass
class RcpSchedulerOutput:
    """Per-step RCP scheduling output."""

    # request_id -> current rcp_size
    request_rcp_sizes: dict[str, int] = field(default_factory=dict)

    # request_id -> upgraded rcp_size in this step
    upgrade_requests: dict[str, int] = field(default_factory=dict)

    @property
    def has_upgrades(self) -> bool:
        return bool(self.upgrade_requests)

    @property
    def max_rcp_size(self) -> int:
        if not self.request_rcp_sizes:
            return 1
        return max(self.request_rcp_sizes.values())
