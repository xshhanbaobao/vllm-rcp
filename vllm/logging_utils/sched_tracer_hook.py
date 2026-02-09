# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Auto-install hook for sched tracer.

Called from EngineCore.__init__ to install the tracer when the
VLLM_SCHED_TRACE_PATH environment variable is set.

The tracer is completely no-op when the env var is absent.
"""

import os


def try_install_from_config(vllm_config) -> None:
    """Install the sched tracer if the env var is set.

    Should be called once during EngineCore initialization,
    after the KV cache has been profiled (so num_gpu_blocks is known).
    """
    trace_path = os.environ.get("VLLM_SCHED_TRACE_PATH")
    if not trace_path:
        return

    from vllm.logging_utils.sched_tracer import install_sched_tracer

    dp_rank = 0
    dp_size = 1
    num_gpu_blocks = 0

    if vllm_config.parallel_config:
        dp_rank = getattr(
            vllm_config.parallel_config, 'data_parallel_rank', 0
        )
        dp_size = getattr(
            vllm_config.parallel_config, 'data_parallel_size', 1
        )

    if (vllm_config.cache_config
            and vllm_config.cache_config.num_gpu_blocks):
        num_gpu_blocks = vllm_config.cache_config.num_gpu_blocks

    install_sched_tracer(
        trace_path=trace_path,
        dp_rank=dp_rank,
        dp_size=dp_size,
        num_gpu_blocks=num_gpu_blocks,
    )
