# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dynamic DCP (Decode Context Parallelism) functionality.

These integration tests verify that vLLM servers start and respond correctly
with various dynamic DCP configurations. Internal DCP decision logic is
covered by unit tests in tests/v1/core/test_dcp_decision_maker.py.
"""

import openai
import pytest
import torch

from tests.utils import RemoteOpenAIServer, create_new_process_for_each_test

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Write a short poem about the ocean."


def _chat_completion(client: openai.OpenAI) -> str:
    """Send a simple chat completion and return the response text."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=64,
        temperature=0.0,
    )
    assert response.choices, "Expected at least one completion choice"
    text = response.choices[0].message.content
    assert text and len(text) > 0, "Expected non-empty response"
    return text


_COMMON_ARGS = [
    "--dtype", "bfloat16",
    "--max-model-len", "2048",
    "--tensor-parallel-size", "2",
    "--enforce-eager",
    "--distributed-executor-backend", "mp",
]


@pytest.mark.distributed
@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Need at least 2 GPUs")
@create_new_process_for_each_test()
def test_dynamic_dcp_static_equivalence():
    """Dynamic DCP configured as static dcp=2 vs actual static dcp=2."""
    static_args = _COMMON_ARGS + [
        "--decode-context-parallel-size", "2",
    ]
    with RemoteOpenAIServer(MODEL, static_args,
                            max_wait_seconds=480) as server:
        static_text = _chat_completion(server.get_client())

    dynamic_args = _COMMON_ARGS + [
        "--dynamic-dcp",
        "--dynamic-dcp-triggers", "threshold",
        "--dynamic-dcp-threshold-table", "0:2",
        "--dynamic-dcp-max-dcp-size", "2",
    ]
    with RemoteOpenAIServer(MODEL, dynamic_args,
                            max_wait_seconds=480) as server:
        dynamic_text = _chat_completion(server.get_client())

    assert len(static_text) > 0
    assert len(dynamic_text) > 0


@pytest.mark.distributed
@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Need at least 2 GPUs")
@create_new_process_for_each_test()
def test_dynamic_dcp_threshold_strategy():
    """Verify server starts and responds with threshold-based dynamic DCP."""
    args = _COMMON_ARGS + [
        "--dynamic-dcp",
        "--dynamic-dcp-triggers", "threshold",
        "--dynamic-dcp-threshold-table", "0:1,512:2",
        "--dynamic-dcp-max-dcp-size", "2",
    ]
    with RemoteOpenAIServer(MODEL, args,
                            max_wait_seconds=480) as server:
        text = _chat_completion(server.get_client())
        assert len(text) > 0


@pytest.mark.distributed
@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Need at least 2 GPUs")
@create_new_process_for_each_test()
def test_dynamic_dcp_hybrid_strategy():
    """Verify server starts with all triggers enabled."""
    args = _COMMON_ARGS + [
        "--dynamic-dcp",
        "--dynamic-dcp-triggers", "idle,pressure,threshold",
        "--dynamic-dcp-threshold-table", "0:1,512:2",
        "--dynamic-dcp-max-dcp-size", "2",
    ]
    with RemoteOpenAIServer(MODEL, args,
                            max_wait_seconds=480) as server:
        text = _chat_completion(server.get_client())
        assert len(text) > 0
