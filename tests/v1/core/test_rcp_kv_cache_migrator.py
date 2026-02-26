# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.config import RcpConfig
from vllm.v1.core.rcp_kv_cache_migrator import (
    RcpKVCacheMigrator,
    compute_migration_plan,
)


def test_compute_migration_plan_sender_receiver_roles():
    block_ids = [0, 1, 2, 3]

    # 1 -> 2: lower half rank is sender, upper half is receiver.
    plan = compute_migration_plan(
        request_id="r",
        local_block_ids=block_ids,
        old_rcp_size=1,
        new_rcp_size=2,
        rcp_rank=0,
    )
    assert plan is not None
    assert plan.blocks_to_keep == [0, 1]
    assert plan.blocks_to_send == [2, 3]
    assert plan.receiver_rank == 1

    receiver_plan = compute_migration_plan(
        request_id="r",
        local_block_ids=block_ids,
        old_rcp_size=1,
        new_rcp_size=2,
        rcp_rank=1,
    )
    assert receiver_plan is None

    # 2 -> 4: rank 1 is sender in group [0,1,2,3], rank 2 is receiver.
    plan_rank1 = compute_migration_plan(
        request_id="r",
        local_block_ids=block_ids,
        old_rcp_size=2,
        new_rcp_size=4,
        rcp_rank=1,
    )
    assert plan_rank1 is not None
    assert plan_rank1.receiver_rank == 3

    plan_rank2 = compute_migration_plan(
        request_id="r",
        local_block_ids=block_ids,
        old_rcp_size=2,
        new_rcp_size=4,
        rcp_rank=2,
    )
    assert plan_rank2 is None


def test_gather_and_scatter_blocks_kv_layout():
    migrator = RcpKVCacheMigrator(RcpConfig(enable_rcp=True, max_rcp_size=2))

    kv = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    gathered = migrator._gather_blocks(kv, [1, 4])
    assert gathered.shape == (2, 2, 3)

    replacement = torch.full((2, 2, 3), 7.0)
    migrator._scatter_blocks(kv, [1, 4], replacement)
    assert torch.all(kv[:, 1, :] == 7)
    assert torch.all(kv[:, 4, :] == 7)
