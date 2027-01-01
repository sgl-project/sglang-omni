# SPDX-License-Identifier: Apache-2.0
"""Prefill CUDA graph policy of the LLaDA3.0-Live Thinker."""

from unittest.mock import AsyncMock

import pytest

from sglang_omni.models.llada3_live.config import PREFILL_CUDA_GRAPH_TOKEN_COUNTS
from sglang_omni.models.llada3_live.engine import ThinkerBuilder
from sglang_omni.models.llada3_live.realtime import LiveSession, warmup
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)


@pytest.mark.parametrize(
    ("server_args_overrides", "backend", "token_counts"),
    [
        ({}, None, list(PREFILL_CUDA_GRAPH_TOKEN_COUNTS)),
        (
            {"cuda_graph_backend_prefill": "breakable"},
            "breakable",
            list(PREFILL_CUDA_GRAPH_TOKEN_COUNTS),
        ),
        (
            {
                "cuda_graph_backend_prefill": "breakable",
                "cuda_graph_bs_prefill": [20, 40],
            },
            "breakable",
            [20, 40],
        ),
    ],
)
def test_prefill_graph_is_opt_in(
    server_args_overrides: dict[str, str | list[int]],
    backend: str | None,
    token_counts: list[int],
) -> None:
    builder = ThinkerBuilder(max_sessions=8, tp_rank=0, nccl_port=None)
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    assert builder.supports_breakable_prefill_cuda_graph
    assert overrides.get("cuda_graph_backend_prefill") == backend
    assert overrides["cuda_graph_bs_prefill"] == token_counts


@pytest.mark.parametrize("sessions", range(1, 9))
@pytest.mark.parametrize("tokens_per_block", [17, 18, 19])
def test_audio_blocks_of_every_batch_replay_a_graph(
    sessions: int, tokens_per_block: int
) -> None:
    """SGLang prefills eagerly when no captured size fits or the smallest one that fits is more than twice the batch."""
    batch_tokens = sessions * tokens_per_block
    fitting = [
        count for count in PREFILL_CUDA_GRAPH_TOKEN_COUNTS if count >= batch_tokens
    ]
    assert fitting and min(fitting) <= 2 * batch_tokens


@pytest.mark.asyncio
async def test_warmup_compiles_the_eager_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With prefill graphs on, the first prompt longer than every captured size used to stall all calls while the eager kernels compiled."""
    opened = AsyncMock()
    monkeypatch.setattr(LiveSession, "open", opened)
    monkeypatch.setattr(LiveSession, "process", AsyncMock())
    monkeypatch.setattr(LiveSession, "close", AsyncMock())
    await warmup(AsyncMock(), capacity=2, timeout_s=1)
    prompts = [call.args[1].get("instructions") for call in opened.await_args_list]
    assert len(prompts[0].split()) > max(PREFILL_CUDA_GRAPH_TOKEN_COUNTS)
    assert prompts[1] is None
