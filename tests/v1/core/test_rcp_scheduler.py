# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import RcpConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.rcp_scheduler import DynamicRcpPolicy, RcpScheduler
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _make_decode_requests(num_reqs: int, seq_len: int):
    requests: list[Request] = []
    sampling_params = SamplingParams(max_tokens=8)
    for i in range(num_reqs):
        req = Request(
            request_id=f"req-{i}",
            prompt_token_ids=[1] * seq_len,
            sampling_params=sampling_params,
            pooling_params=None,
            eos_token_id=2,
        )
        req.num_computed_tokens = req.num_prompt_tokens
        requests.append(req)
    return requests


def test_dynamic_policy_requires_hot_dp():
    req = _make_decode_requests(1, 32)[0]
    cfg = RcpConfig(enable_rcp=True, max_rcp_size=4, rcp_upgrade_seq_len_thresholds=[8, 16])
    policy = DynamicRcpPolicy(cfg)

    # Local DP is not the most memory-pressured rank.
    out = policy.decide_rcp_sizes(
        [req], {}, local_kv_usage=0.5, all_dp_kv_usages=[0.5, 0.9], dp_rank=0, dp_size=2
    )
    assert out == {}

    # Local DP is the most memory-pressured rank -> one-step growth 1->2.
    out = policy.decide_rcp_sizes(
        [req], {}, local_kv_usage=0.9, all_dp_kv_usages=[0.9, 0.5], dp_rank=0, dp_size=2
    )
    assert out[req.request_id] == 2

    # Next step grows 2->4, capped by max_rcp_size.
    out = policy.decide_rcp_sizes(
        [req],
        {req.request_id: 2},
        local_kv_usage=0.9,
        all_dp_kv_usages=[0.9, 0.5],
        dp_rank=0,
        dp_size=2,
    )
    assert out[req.request_id] == 4


def test_pre_schedule_applies_max_rcp_reqs_budget():
    cfg = RcpConfig(
        enable_rcp=True,
        max_rcp_size=2,
        rcp_schedule_policy="static",
        max_rcp_reqs=1,
    )
    rcp_scheduler = RcpScheduler(cfg, dp_rank=0, dp_size=2)
    req0, req1 = _make_decode_requests(2, 64)

    excluded = rcp_scheduler.pre_schedule([req0, req1], local_kv_usage=0.5)
    # Exactly one distributed request should be excluded by budget.
    assert len(excluded) == 1
    assert req0.request_id in excluded or req1.request_id in excluded

    kept = req1 if req0.request_id in excluded else req0
    out = rcp_scheduler.build_rcp_output([kept])
    assert out.request_rcp_sizes[kept.request_id] == 2
    assert out.upgrade_requests


def test_parallel_migration_marks_and_clears_state():
    cfg = RcpConfig(
        enable_rcp=True,
        max_rcp_size=2,
        rcp_schedule_policy="static",
        rcp_migration_mode="parallel",
    )
    rcp_scheduler = RcpScheduler(cfg, dp_rank=0, dp_size=2)
    req = _make_decode_requests(1, 64)[0]

    excluded = rcp_scheduler.pre_schedule([req], local_kv_usage=0.5)
    assert req.request_id in excluded
    assert req.request_id in rcp_scheduler.migrating_request_ids

    rcp_scheduler.mark_migrations_completed({req.request_id})
    assert req.request_id not in rcp_scheduler.migrating_request_ids

    rcp_scheduler.remove_request(req.request_id)
    assert req.request_id not in rcp_scheduler.request_rcp_sizes
