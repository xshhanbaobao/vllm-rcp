# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.distributed as dist

from vllm.config.rcp_config import RcpConfig
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger

logger = init_logger(__name__)

BlockIdsByGroup = tuple[list[int], ...]


@dataclass
class MigrationPlan:
    request_id: str
    old_rcp_size: int
    new_rcp_size: int
    blocks_to_keep: list[int] = field(default_factory=list)
    blocks_to_send: list[int] = field(default_factory=list)
    receiver_block_ids: list[int] = field(default_factory=list)
    sender_rank: int = 0
    receiver_rank: int = 0
    sender_num_blocks: int = 0


def compute_migration_plan(
    request_id: str,
    local_block_ids: list[int],
    old_rcp_size: int,
    new_rcp_size: int,
    rcp_rank: int,
) -> MigrationPlan | None:
    """Compute rank-local plan for hierarchical s->2s migration."""
    if old_rcp_size <= 0 or new_rcp_size <= old_rcp_size:
        return None
    if new_rcp_size != old_rcp_size * 2:
        return None

    new_group_start = (rcp_rank // new_rcp_size) * new_rcp_size
    if not (new_group_start <= rcp_rank < new_group_start + old_rcp_size):
        return None

    mirror_rank = rcp_rank + old_rcp_size
    if mirror_rank >= new_group_start + new_rcp_size:
        return None

    half = len(local_block_ids) // 2
    blocks_to_send = local_block_ids[half:]
    return MigrationPlan(
        request_id=request_id,
        old_rcp_size=old_rcp_size,
        new_rcp_size=new_rcp_size,
        blocks_to_keep=local_block_ids[:half],
        blocks_to_send=blocks_to_send,
        sender_rank=rcp_rank,
        receiver_rank=mirror_rank,
        sender_num_blocks=len(blocks_to_send),
    )


class RcpKVCacheMigrator:
    """Worker-side RCP KV migration executor."""

    def __init__(
        self,
        rcp_config: RcpConfig,
        rcp_group: GroupCoordinator | None = None,
        get_block_ids_fn: Callable[[str], BlockIdsByGroup | None] | None = None,
        set_block_ids_fn: Callable[[str, BlockIdsByGroup], bool] | None = None,
        get_kv_cache_tensors_fn: Callable[[], list[list[torch.Tensor]]] | None = None,
        alloc_blocks_fn: Callable[[str, int, int], list[int] | None] | None = None,
    ):
        self.config = rcp_config
        self.rcp_group = rcp_group
        self.get_block_ids_fn = get_block_ids_fn
        self.set_block_ids_fn = set_block_ids_fn
        self.get_kv_cache_tensors_fn = get_kv_cache_tensors_fn
        self.alloc_blocks_fn = alloc_blocks_fn

        self.rcp_rank = rcp_group.rank_in_group if rcp_group is not None else 0
        self.migrating_requests: set[str] = set()
        self.migration_events: dict[str, torch.cuda.Event] = {}
        self._completed_since_last_poll: set[str] = set()
        self._pending_block_id_updates: dict[str, BlockIdsByGroup] = {}
        self.request_rcp_sizes: dict[str, int] = {}

        if torch.cuda.is_available():
            self.migration_stream: torch.cuda.Stream | None = torch.cuda.Stream()
        else:
            self.migration_stream = None

    def coordinate_and_start(self, local_upgrades: dict[str, int]) -> None:
        if not local_upgrades:
            return

        all_upgrades = self._gather_upgrades(local_upgrades)
        merged_upgrades: dict[str, int] = {}
        for upgrades in all_upgrades:
            for req_id, new_size in upgrades.items():
                merged_upgrades[req_id] = max(new_size, merged_upgrades.get(req_id, 1))

        sender_block_counts = self._gather_sender_block_counts(merged_upgrades)
        for req_id, target_size in merged_upgrades.items():
            self._start_request_migration(req_id, target_size, sender_block_counts)

    def _start_request_migration(
        self,
        request_id: str,
        target_size: int,
        sender_block_counts: dict[str, int],
    ) -> None:
        old_size = self.request_rcp_sizes.get(request_id, 1)
        if target_size <= old_size:
            return

        # Keep a strict one-level step to match s->2s migration semantics.
        if target_size != old_size * 2:
            target_size = old_size * 2

        local_block_ids = self._get_local_block_ids(request_id)
        sender_plan: MigrationPlan | None = None
        if local_block_ids is not None and local_block_ids:
            sender_plan = compute_migration_plan(
                request_id=request_id,
                local_block_ids=local_block_ids[0],
                old_rcp_size=old_size,
                new_rcp_size=target_size,
                rcp_rank=self.rcp_rank,
            )

        if sender_plan is not None:
            target_block_ids = self._sender_target_block_ids(local_block_ids)
            if target_block_ids is None:
                self._mark_completed_without_transfer(request_id, target_size)
                return
            self._start_migration(sender_plan, local_block_ids, target_block_ids)
            self.request_rcp_sizes[request_id] = target_size
            return

        sender_num_blocks = sender_block_counts.get(request_id, 0)
        if sender_num_blocks <= 0:
            self._mark_completed_without_transfer(request_id, target_size)
            return

        receiver_blocks = self._receiver_target_block_ids(
            request_id, local_block_ids, sender_num_blocks
        )
        if receiver_blocks is None:
            self._mark_completed_without_transfer(request_id, target_size)
            return

        receiver_plan = self._build_receiver_plan(
            request_id=request_id,
            old_rcp_size=old_size,
            new_rcp_size=target_size,
            sender_num_blocks=sender_num_blocks,
        )
        if receiver_plan is None:
            self._mark_completed_without_transfer(request_id, target_size)
            return
        self._start_migration(receiver_plan, receiver_blocks, receiver_blocks)
        self.request_rcp_sizes[request_id] = target_size

    def _build_receiver_plan(
        self,
        request_id: str,
        old_rcp_size: int,
        new_rcp_size: int,
        sender_num_blocks: int,
    ) -> MigrationPlan | None:
        if new_rcp_size != old_rcp_size * 2:
            return None
        new_group_start = (self.rcp_rank // new_rcp_size) * new_rcp_size
        if not (
            new_group_start + old_rcp_size
            <= self.rcp_rank
            < new_group_start + new_rcp_size
        ):
            return None
        sender_rank = self.rcp_rank - old_rcp_size
        return MigrationPlan(
            request_id=request_id,
            old_rcp_size=old_rcp_size,
            new_rcp_size=new_rcp_size,
            sender_rank=sender_rank,
            receiver_rank=self.rcp_rank,
            sender_num_blocks=sender_num_blocks,
        )

    def _start_migration(
        self,
        plan: MigrationPlan,
        local_block_ids: BlockIdsByGroup,
        target_block_ids: BlockIdsByGroup,
    ) -> None:
        self.migrating_requests.add(plan.request_id)
        if self.migration_stream is None:
            try:
                self._execute_transfer(plan, local_block_ids)
            except Exception:
                logger.exception(
                    "RCP migration execution failed for request %s in sync mode.",
                    plan.request_id,
                )
            self._pending_block_id_updates[plan.request_id] = target_block_ids
            self._complete_request(plan.request_id)
            return

        event = torch.cuda.Event()
        with torch.cuda.stream(self.migration_stream):
            try:
                self._execute_transfer(plan, local_block_ids)
            except Exception:
                logger.exception(
                    "RCP migration execution failed for request %s in async mode.",
                    plan.request_id,
                )
            event.record(self.migration_stream)
        self.migration_events[plan.request_id] = event
        self._pending_block_id_updates[plan.request_id] = target_block_ids

    def wait_all(self) -> None:
        if self.migration_stream is not None:
            self.migration_stream.synchronize()
        for request_id in list(self.migrating_requests):
            self._apply_block_ids_update(request_id)
            self._complete_request(request_id)
        self.migration_events.clear()

    def poll_completed(self) -> set[str]:
        completed = set(self._completed_since_last_poll)
        self._completed_since_last_poll.clear()

        if self.migration_events:
            finished_ids = [rid for rid, event in self.migration_events.items() if event.query()]
            for rid in finished_ids:
                del self.migration_events[rid]
                self._apply_block_ids_update(rid)
                self._complete_request(rid)
                completed.add(rid)
        return completed

    def get_migrating_request_ids(self) -> set[str]:
        self.poll_completed()
        return set(self.migrating_requests)

    def _gather_upgrades(self, local_upgrades: dict[str, int]) -> list[dict[str, int]]:
        if (
            self.rcp_group is None
            or self.rcp_group.world_size == 1
            or not dist.is_initialized()
        ):
            return [local_upgrades]

        gathered: list[dict[str, int] | None] = [None] * self.rcp_group.world_size
        dist.all_gather_object(gathered, local_upgrades, group=self.rcp_group.cpu_group)
        return [entry or {} for entry in gathered]

    def _gather_sender_block_counts(
        self, merged_upgrades: dict[str, int]
    ) -> dict[str, int]:
        local_counts: dict[str, int] = {}
        for req_id, target_size in merged_upgrades.items():
            old_size = self.request_rcp_sizes.get(req_id, 1)
            if target_size != old_size * 2:
                continue
            local_block_ids = self._get_local_block_ids(req_id)
            if local_block_ids is None or not local_block_ids:
                continue
            sender_plan = compute_migration_plan(
                request_id=req_id,
                local_block_ids=local_block_ids[0],
                old_rcp_size=old_size,
                new_rcp_size=target_size,
                rcp_rank=self.rcp_rank,
            )
            if sender_plan is not None:
                local_counts[req_id] = sender_plan.sender_num_blocks

        if (
            self.rcp_group is None
            or self.rcp_group.world_size == 1
            or not dist.is_initialized()
        ):
            return local_counts

        gathered: list[dict[str, int] | None] = [None] * self.rcp_group.world_size
        dist.all_gather_object(gathered, local_counts, group=self.rcp_group.cpu_group)
        merged_counts: dict[str, int] = {}
        for entry in gathered:
            for req_id, count in (entry or {}).items():
                merged_counts[req_id] = max(count, merged_counts.get(req_id, 0))
        return merged_counts

    def _get_local_block_ids(self, request_id: str) -> BlockIdsByGroup | None:
        if self.get_block_ids_fn is None:
            return None
        block_ids = self.get_block_ids_fn(request_id)
        if block_ids is None:
            return None
        return tuple(list(group) for group in block_ids)

    def _sender_target_block_ids(
        self, local_block_ids: BlockIdsByGroup | None
    ) -> BlockIdsByGroup | None:
        if local_block_ids is None:
            return None
        return tuple(group[: len(group) // 2] for group in local_block_ids)

    def _receiver_target_block_ids(
        self,
        request_id: str,
        local_block_ids: BlockIdsByGroup | None,
        num_blocks: int,
    ) -> BlockIdsByGroup | None:
        if local_block_ids is not None and all(len(group) >= num_blocks for group in local_block_ids):
            return tuple(group[-num_blocks:] for group in local_block_ids)

        if self.alloc_blocks_fn is None:
            return None

        allocated: list[list[int]] = []
        num_groups = len(local_block_ids) if local_block_ids is not None else 1
        for group_idx in range(num_groups):
            block_ids = self.alloc_blocks_fn(request_id, group_idx, num_blocks)
            if block_ids is None or len(block_ids) != num_blocks:
                return None
            allocated.append(block_ids)
        return tuple(allocated)

    def _execute_transfer(
        self,
        plan: MigrationPlan,
        local_block_ids: BlockIdsByGroup,
    ) -> None:
        if (
            self.rcp_group is None
            or self.rcp_group.world_size == 1
            or self.get_kv_cache_tensors_fn is None
            or not dist.is_initialized()
        ):
            return

        kv_cache_groups = self.get_kv_cache_tensors_fn()
        if not kv_cache_groups:
            return

        is_sender = self.rcp_rank == plan.sender_rank
        num_blocks = len(local_block_ids[0]) // 2 if is_sender else plan.sender_num_blocks
        if num_blocks <= 0:
            return

        send_ids_by_group = tuple(group[len(group) // 2 :] for group in local_block_ids)
        recv_ids_by_group = tuple(group[-num_blocks:] for group in local_block_ids)

        for group_idx, layer_caches in enumerate(kv_cache_groups):
            if group_idx >= len(local_block_ids):
                break
            block_ids = send_ids_by_group[group_idx] if is_sender else recv_ids_by_group[group_idx]
            if not block_ids:
                continue

            for kv_cache in layer_caches:
                if is_sender:
                    send_buf = self._gather_blocks(kv_cache, block_ids)
                    dist.send(
                        send_buf,
                        dst=self.rcp_group.ranks[plan.receiver_rank],
                        group=self.rcp_group.device_group,
                    )
                else:
                    recv_buf = self._alloc_recv_buffer(kv_cache, len(block_ids))
                    dist.recv(
                        recv_buf,
                        src=self.rcp_group.ranks[plan.sender_rank],
                        group=self.rcp_group.device_group,
                    )
                    self._scatter_blocks(kv_cache, block_ids, recv_buf)

    @staticmethod
    def _resolve_block_dim(kv_cache: torch.Tensor) -> int:
        if kv_cache.ndim < 2:
            raise ValueError(f"Unsupported KV cache shape for migration: {kv_cache.shape}")
        if kv_cache.shape[0] == 2:
            return 1
        if kv_cache.shape[1] == 2:
            return 0
        raise ValueError(f"Unsupported KV cache layout for migration: {kv_cache.shape}")

    def _gather_blocks(self, kv_cache: torch.Tensor, block_ids: list[int]) -> torch.Tensor:
        block_dim = self._resolve_block_dim(kv_cache)
        block_tensor = torch.tensor(block_ids, device=kv_cache.device, dtype=torch.long)
        return kv_cache.index_select(block_dim, block_tensor).contiguous()

    def _alloc_recv_buffer(self, kv_cache: torch.Tensor, num_blocks: int) -> torch.Tensor:
        block_dim = self._resolve_block_dim(kv_cache)
        if block_dim == 1:
            shape = (kv_cache.shape[0], num_blocks, *kv_cache.shape[2:])
        else:
            shape = (num_blocks, kv_cache.shape[1], *kv_cache.shape[2:])
        return torch.empty(shape, dtype=kv_cache.dtype, device=kv_cache.device)

    def _scatter_blocks(
        self, kv_cache: torch.Tensor, block_ids: list[int], data: torch.Tensor
    ) -> None:
        block_dim = self._resolve_block_dim(kv_cache)
        block_tensor = torch.tensor(block_ids, device=kv_cache.device, dtype=torch.long)
        kv_cache.index_copy_(block_dim, block_tensor, data)

    def _apply_block_ids_update(self, request_id: str) -> None:
        if self.set_block_ids_fn is None:
            self._pending_block_id_updates.pop(request_id, None)
            return
        block_ids = self._pending_block_id_updates.pop(request_id, None)
        if block_ids is not None:
            self.set_block_ids_fn(request_id, block_ids)

    def _complete_request(self, request_id: str) -> None:
        self._completed_since_last_poll.add(request_id)
        self.migrating_requests.discard(request_id)

    def _mark_completed_without_transfer(self, request_id: str, target_size: int) -> None:
        logger.debug(
            "RCP migration skipped for request %s (insufficient local metadata).",
            request_id,
        )
        self.request_rcp_sizes[request_id] = target_size
        self._complete_request(request_id)
