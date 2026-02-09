# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Schedule tracing module for vLLM scheduler visualization.

This module provides non-invasive tracing of the vLLM scheduler by
monkey-patching key Scheduler methods to emit JSONL trace events.
No changes to the original scheduling logic are made.

Usage:
    # Enable tracing by setting environment variable:
    #   VLLM_SCHED_TRACE_PATH=/path/to/trace_dp{rank}.jsonl
    #
    # Or programmatically:
    #   from vllm.logging_utils.sched_tracer import install_sched_tracer
    #   install_sched_tracer("/path/to/trace.jsonl")
"""

import atexit
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_tracer_lock = threading.Lock()
_trace_file = None
_trace_path: str | None = None
_installed = False
_dp_rank: int = 0
_dp_size: int = 1
_current_wave: int = 0
_num_gpu_blocks: int = 0
_cached_engine_config: dict | None = None


def _get_trace_path() -> str | None:
    return os.environ.get("VLLM_SCHED_TRACE_PATH")


def _open_trace_file(path: str):
    global _trace_file, _trace_path
    _trace_path = path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _trace_file = open(p, "a", buffering=1)  # line-buffered
    atexit.register(_close_trace_file)


def _close_trace_file():
    global _trace_file
    if _trace_file is not None:
        _trace_file.close()
        _trace_file = None


def _write_metadata_header():
    """Re-emit metadata so a newly created file is self-contained."""
    _emit(
        "metadata",
        dp_rank=_dp_rank,
        dp_size=_dp_size,
        num_gpu_blocks=_num_gpu_blocks,
    )
    # Re-emit cached engine config if available
    if _cached_engine_config:
        _emit("engine_config", config=_cached_engine_config)


_emit_check_counter = 0
_EMIT_CHECK_INTERVAL = 100  # check file existence every N emits


def _reopen_if_needed():
    """Reopen the trace file if it was deleted (e.g. rm -f by user).

    On Linux, deleting a file while it's open keeps writing to the
    unlinked inode. Detect this by comparing st_nlink == 0 or by
    checking os.path.exists, and reopen the file so new data goes to
    a fresh file at the original path.
    """
    global _trace_file
    if _trace_file is None or _trace_path is None:
        return
    try:
        # Check if the fd's inode has been unlinked (nlink == 0)
        stat = os.fstat(_trace_file.fileno())
        if stat.st_nlink == 0:
            # File was deleted — close old handle and reopen
            _trace_file.close()
            p = Path(_trace_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            _trace_file = open(p, "a", buffering=1)
            logger.info("Trace file was deleted, reopened: %s", _trace_path)
            # Re-emit metadata header so the new file is self-contained
            _write_metadata_header()
    except Exception:
        # If anything fails, try a simple path check
        try:
            if not os.path.exists(_trace_path):
                _trace_file.close()
                p = Path(_trace_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                _trace_file = open(p, "a", buffering=1)
                logger.info(
                    "Trace file missing, recreated: %s", _trace_path
                )
                _write_metadata_header()
        except Exception:
            pass


def _emit(event: str, **kwargs: Any):
    """Write one JSON-line event to the trace file."""
    global _emit_check_counter
    if _trace_file is None:
        return
    # Periodically check if the file was deleted and reopen
    _emit_check_counter += 1
    if _emit_check_counter >= _EMIT_CHECK_INTERVAL:
        _emit_check_counter = 0
        _reopen_if_needed()
    record = {
        "ts": time.time(),
        "event": event,
        "dp_rank": _dp_rank,
        "wave": _current_wave,
        **kwargs,
    }
    try:
        line = json.dumps(record, default=str)
        with _tracer_lock:
            _trace_file.write(line + "\n")
    except Exception:
        # Never crash the serving path for tracing
        pass


# ---------------------------------------------------------------------------
# Public helpers called from patched methods
# ---------------------------------------------------------------------------

def trace_req_arrived(req_id: str):
    _emit("req_arrived", req_id=req_id)


def trace_req_scheduled(
    req_id: str,
    phase: str,
    num_tokens: int,
    num_computed_tokens: int,
    num_cached_tokens: int,
):
    _emit(
        "req_scheduled",
        req_id=req_id,
        phase=phase,
        num_tokens=num_tokens,
        num_computed_tokens=num_computed_tokens,
        num_cached_tokens=num_cached_tokens,
    )


def trace_req_preempted(req_id: str):
    _emit("req_preempted", req_id=req_id)


def trace_req_finished(req_id: str, finish_reason: str | None = None):
    _emit("req_finished", req_id=req_id, finish_reason=finish_reason)


def trace_iteration(
    iter_start: float,
    iter_end: float,
    scheduled_req_phases: dict[str, str],
    num_tokens_per_req: dict[str, int],
    total_tokens: int,
    num_waiting: int = 0,
    num_running: int = 0,
    num_scheduled: int = 0,
    num_prompt_tokens: int = 0,
    num_generation_tokens: int = 0,
    prefix_cache_hit_rate: float = -1.0,
    step: int = 0,
):
    """Record one scheduler iteration (forward pass)."""
    _emit(
        "iteration",
        iter_start=iter_start,
        iter_end=iter_end,
        scheduled_req_phases=scheduled_req_phases,
        num_tokens_per_req=num_tokens_per_req,
        total_tokens=total_tokens,
        num_waiting=num_waiting,
        num_running=num_running,
        num_scheduled=num_scheduled,
        num_prompt_tokens=num_prompt_tokens,
        num_generation_tokens=num_generation_tokens,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        step=step,
    )


def trace_kv_cache(usage: float, num_gpu_blocks: int, num_used_blocks: int):
    _emit(
        "kv_cache",
        usage=usage,
        num_gpu_blocks=num_gpu_blocks,
        num_used_blocks=num_used_blocks,
    )


def trace_wave_change(wave_id: int, state: str):
    global _current_wave
    _current_wave = wave_id
    _emit("wave_change", wave_id=wave_id, state=state)


def trace_engine_config(config: dict):
    """Record engine configuration read from runtime Scheduler."""
    global _cached_engine_config
    _cached_engine_config = config
    _emit("engine_config", config=config)


# ---------------------------------------------------------------------------
# Phase determination
# ---------------------------------------------------------------------------

def _determine_phase(
    req_id: str,
    new_req_ids: set[str],
    resumed_req_ids: set[str],
) -> str:
    """Determine whether a request is in prefill, decode, or recompute phase.

    We use the SchedulerOutput structure rather than request state because
    ``num_computed_tokens`` is already updated by the time ``schedule()``
    returns, making the old ``num_computed_tokens < num_prompt_tokens``
    check unreliable.

    Args:
        req_id: The request ID.
        new_req_ids: IDs from ``output.scheduled_new_reqs`` — these are
            requests being prefilled (first scheduling).
        resumed_req_ids: IDs from ``output.scheduled_cached_reqs.resumed_req_ids``
            — requests resumed after preemption (recompute).
    """
    if req_id in resumed_req_ids:
        return "recompute"
    if req_id in new_req_ids:
        return "prefill"
    return "decode"


# ---------------------------------------------------------------------------
# Monkey-patching installer
# ---------------------------------------------------------------------------

def install_sched_tracer(
    trace_path: str | None = None,
    dp_rank: int = 0,
    dp_size: int = 1,
    num_gpu_blocks: int = 0,
):
    """
    Install the scheduler tracer by monkey-patching key Scheduler methods.

    This is the ONLY integration point — minimal changes to vLLM source needed.
    All patching is idempotent.
    """
    global _installed, _dp_rank, _dp_size, _num_gpu_blocks

    if _installed:
        return

    path = trace_path or _get_trace_path()
    if path is None:
        return  # Tracing not enabled

    # Support per-rank files: "/tmp/trace_dp{rank}.jsonl"
    path = path.replace("{rank}", str(dp_rank))

    _dp_rank = dp_rank
    _dp_size = dp_size
    _num_gpu_blocks = num_gpu_blocks

    _open_trace_file(path)
    logger.info(
        "Sched tracer enabled: path=%s dp_rank=%d dp_size=%d",
        path, dp_rank, dp_size,
    )

    # Write a metadata header
    _emit(
        "metadata",
        dp_rank=dp_rank,
        dp_size=dp_size,
        num_gpu_blocks=num_gpu_blocks,
    )

    _patch_scheduler()
    _installed = True


def _patch_scheduler():
    """Monkey-patch Scheduler methods to emit trace events."""
    from vllm.v1.core.sched.scheduler import Scheduler

    # ------------------------------------------------------------------
    # 1. Patch add_request
    # ------------------------------------------------------------------
    _orig_add_request = Scheduler.add_request

    def _patched_add_request(self, request, *args, **kwargs):
        trace_req_arrived(request.request_id)
        return _orig_add_request(self, request, *args, **kwargs)

    Scheduler.add_request = _patched_add_request

    # ------------------------------------------------------------------
    # 2. Patch _preempt_request
    # ------------------------------------------------------------------
    _orig_preempt = Scheduler._preempt_request

    def _patched_preempt(self, request, *args, **kwargs):
        trace_req_preempted(request.request_id)
        return _orig_preempt(self, request, *args, **kwargs)

    Scheduler._preempt_request = _patched_preempt

    # ------------------------------------------------------------------
    # 3. Patch schedule (to capture iteration-level info)
    # ------------------------------------------------------------------
    _orig_schedule = Scheduler.schedule
    _step_counter = [0]  # mutable counter in closure
    _config_emitted = [False]

    def _patched_schedule(self):
        # Emit engine config once on first schedule call
        if not _config_emitted[0]:
            _config_emitted[0] = True
            try:
                cfg = {}
                if hasattr(self, 'parallel_config'):
                    pc = self.parallel_config
                    cfg['dp_size'] = getattr(pc, 'data_parallel_size', 1)
                    cfg['tp_size'] = getattr(
                        pc, 'tensor_parallel_size', 1)
                    cfg['pp_size'] = getattr(
                        pc, 'pipeline_parallel_size', 1)
                    cfg['enable_expert_parallel'] = getattr(
                        pc, 'enable_expert_parallel', False)
                if hasattr(self, 'scheduler_config'):
                    sc = self.scheduler_config
                    cfg['max_num_batched_tokens'] = getattr(
                        sc, 'max_num_batched_tokens', None)
                    cfg['max_long_partial_prefills'] = getattr(
                        sc, 'max_long_partial_prefills', None)
                    cfg['max_num_seqs'] = getattr(
                        sc, 'max_num_seqs', None)
                    cfg['enable_chunked_prefill'] = getattr(
                        sc, 'enable_chunked_prefill', None)
                cfg['max_model_len'] = getattr(
                    self, 'max_model_len', None)
                if hasattr(self, 'vllm_config'):
                    mc = getattr(self.vllm_config, 'model_config', None)
                    if mc:
                        cfg['dtype'] = str(getattr(mc, 'dtype', ''))
                if hasattr(self, 'cache_config'):
                    cc = self.cache_config
                    cfg['kv_cache_dtype'] = str(
                        getattr(cc, 'cache_dtype', ''))
                    cfg['gpu_memory_utilization'] = getattr(
                        cc, 'gpu_memory_utilization', None)
                trace_engine_config(cfg)
            except Exception:
                pass

        iter_start = time.time()
        output = _orig_schedule(self)
        iter_end = time.time()
        _step_counter[0] += 1

        # Build separate sets for phase determination
        new_req_ids: set[str] = set()
        for req_data in output.scheduled_new_reqs:
            new_req_ids.add(req_data.req_id)

        resumed_req_ids: set[str] = set()
        cached = output.scheduled_cached_reqs
        if cached is not None and hasattr(cached, 'resumed_req_ids'):
            resumed_req_ids = cached.resumed_req_ids

        # Determine phase for each scheduled request
        req_phases: dict[str, str] = {}
        num_prompt_tokens = 0
        num_generation_tokens = 0
        num_cached_tokens_total = 0
        num_prompt_tokens_total = 0
        for req_id, num_tokens in output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if request is not None:
                phase = _determine_phase(req_id, new_req_ids, resumed_req_ids)
                req_phases[req_id] = phase
                if phase == 'prefill':
                    num_prompt_tokens += num_tokens
                    cached = max(
                        getattr(request, 'num_cached_tokens', 0), 0
                    )
                    num_cached_tokens_total += cached
                    num_prompt_tokens_total += num_tokens
                elif phase == 'decode':
                    num_generation_tokens += num_tokens
                trace_req_scheduled(
                    req_id=req_id,
                    phase=phase,
                    num_tokens=num_tokens,
                    num_computed_tokens=request.num_computed_tokens,
                    num_cached_tokens=max(
                        getattr(request, 'num_cached_tokens', 0), 0
                    ),
                )

        # Count waiting requests
        num_waiting = len(getattr(self, 'waiting', []))

        # Prefix cache hit rate from kv_cache_manager
        prefix_cache_hit_rate = -1.0
        try:
            if hasattr(self, 'kv_cache_manager'):
                mgr = self.kv_cache_manager
                if hasattr(mgr, 'enable_caching') and mgr.enable_caching:
                    if num_prompt_tokens_total > 0:
                        prefix_cache_hit_rate = (
                            num_cached_tokens_total / num_prompt_tokens_total
                        )
                    else:
                        prefix_cache_hit_rate = 0.0
        except Exception:
            pass

        trace_iteration(
            iter_start=iter_start,
            iter_end=iter_end,
            scheduled_req_phases=req_phases,
            num_tokens_per_req=dict(output.num_scheduled_tokens),
            total_tokens=output.total_num_scheduled_tokens,
            num_waiting=num_waiting,
            num_running=len(getattr(self, 'running', [])),
            num_scheduled=len(output.num_scheduled_tokens),
            num_prompt_tokens=num_prompt_tokens,
            num_generation_tokens=num_generation_tokens,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
            step=_step_counter[0],
        )

        # KV cache stats
        try:
            usage = self.kv_cache_manager.usage
            num_gpu = 0
            if (hasattr(self, 'cache_config')
                    and self.cache_config.num_gpu_blocks):
                num_gpu = self.cache_config.num_gpu_blocks
            num_used = int(usage * num_gpu) if num_gpu else 0
            trace_kv_cache(
                usage=usage,
                num_gpu_blocks=num_gpu,
                num_used_blocks=num_used,
            )
        except Exception:
            pass

        return output

    Scheduler.schedule = _patched_schedule

    # ------------------------------------------------------------------
    # 4. Patch _free_request
    # ------------------------------------------------------------------
    _orig_free = Scheduler._free_request

    def _patched_free(self, request, *args, **kwargs):
        reason = None
        if hasattr(request, 'get_finished_reason'):
            fr = request.get_finished_reason()
            if fr is not None:
                reason = str(fr)
        trace_req_finished(request.request_id, finish_reason=reason)
        return _orig_free(self, request, *args, **kwargs)

    Scheduler._free_request = _patched_free

    # ------------------------------------------------------------------
    # 5. Patch make_stats (backup wave capture for completeness)
    # ------------------------------------------------------------------
    # NOTE: In the v1 scheduler, make_stats() returns SchedulerStats with
    # current_wave=0 (default). The actual current_wave is set by
    # DPEngineCoreProc (DP manager) AFTER make_stats returns, so this
    # patch alone won't capture wave changes for dp_size > 1.
    # For proper DP wave tracking, _patch_engine_core_dp() is used below.
    _orig_make_stats = Scheduler.make_stats

    def _patched_make_stats(self, *args, **kwargs):
        stats = _orig_make_stats(self, *args, **kwargs)
        if stats is not None:
            wave = getattr(stats, 'current_wave', 0)
            if wave != _current_wave:
                trace_wave_change(wave, "running")
        return stats

    Scheduler.make_stats = _patched_make_stats

    logger.info("Scheduler methods patched for tracing.")

    # ------------------------------------------------------------------
    # 6. Patch DPEngineCoreProc for wave tracking (dp_size > 1)
    # ------------------------------------------------------------------
    if _dp_size > 1:
        _patch_engine_core_dp()


def _patch_engine_core_dp():
    """Patch DPEngineCoreProc to capture wave changes in DP mode."""
    try:
        from vllm.v1.engine.core import DPEngineCoreProc
    except ImportError:
        logger.debug("DPEngineCoreProc not available, skipping DP wave patch.")
        return

    # Patch add_request to capture wave changes from request routing
    _orig_dp_add = DPEngineCoreProc.add_request

    def _patched_dp_add(self, request, request_wave=0, *args, **kwargs):
        result = _orig_dp_add(self, request, request_wave, *args, **kwargs)
        cur_wave = getattr(self, 'current_wave', 0)
        if cur_wave != _current_wave:
            trace_wave_change(cur_wave, "running")
        return result

    DPEngineCoreProc.add_request = _patched_dp_add

    # Patch _handle_client_request to capture wave changes from DP coordination
    _orig_dp_handle = DPEngineCoreProc._handle_client_request

    def _patched_dp_handle(self, request_type, request, *args, **kwargs):
        result = _orig_dp_handle(self, request_type, request, *args, **kwargs)
        cur_wave = getattr(self, 'current_wave', 0)
        if cur_wave != _current_wave:
            trace_wave_change(cur_wave, "running")
        return result

    DPEngineCoreProc._handle_client_request = _patched_dp_handle

    logger.info("DPEngineCoreProc patched for wave tracking.")
