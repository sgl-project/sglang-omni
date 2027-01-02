# SPDX-License-Identifier: Apache-2.0
"""Prefill CUDA graph policy of the LLaDA3.0-Live Thinker."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from sglang_omni.config.schema import EngineArgs
from sglang_omni.models.llada3_live.config import (
    PREFILL_CUDA_GRAPH_TOKEN_COUNTS,
    LLaDA3LivePipelineConfig,
)
from sglang_omni.models.llada3_live.engine import ThinkerBuilder
from sglang_omni.models.llada3_live.realtime import LiveSession, create_deployment
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.serve.realtime.types import Unit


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


@pytest.mark.parametrize(
    ("engine", "largest_graph"),
    [
        (None, max(PREFILL_CUDA_GRAPH_TOKEN_COUNTS)),
        ({}, max(PREFILL_CUDA_GRAPH_TOKEN_COUNTS)),
        ({"cuda_graph_bs_prefill": [20, 400]}, 400),
        ({"cuda_graph_max_bs_prefill": 300}, 300),
        ({"cuda_graph_config": {"prefill": {"bs": [20, 400]}}}, 400),
        ({"cuda_graph_config": {"prefill": {"max_bs": 300}}}, 300),
        (
            {"cuda_graph_backend_prefill": "breakable", "cuda_graph_bs_prefill": None},
            512,
        ),
        ({"disable_cuda_graph": True}, max(PREFILL_CUDA_GRAPH_TOKEN_COUNTS)),
    ],
)
@pytest.mark.asyncio
async def test_warmup_compiles_every_kind_of_eager_prefill(
    monkeypatch: pytest.MonkeyPatch,
    engine: dict[str, object] | None,
    largest_graph: int,
) -> None:
    """With prefill graphs on, the first prompts longer than every captured size used to stall all calls while the eager kernels compiled."""
    active: set[LiveSession] = set()
    opened: list[tuple[int, int]] = []
    blocks: list[int] = []

    async def open_session(
        session: LiveSession, session_id: str, config: dict, emit: object
    ) -> None:
        active.add(session)
        await asyncio.sleep(0)
        opened.append((len(config.get("instructions", "").split()), len(active)))

    async def close(session: LiveSession) -> None:
        active.discard(session)

    async def process(session: LiveSession, unit: Unit) -> None:
        blocks.append(unit.index)

    monkeypatch.setattr(LiveSession, "open", open_session)
    monkeypatch.setattr(LiveSession, "process", process)
    monkeypatch.setattr(LiveSession, "close", close)
    pipeline = LLaDA3LivePipelineConfig(model_path="unused", max_sessions=3)
    pipeline.stage_named("thinker").engine = (
        EngineArgs(**engine) if engine is not None else None
    )
    await create_deployment(AsyncMock(), pipeline).warmup(timeout_s=1)

    first = largest_graph + 1
    assert opened[:16] == [(first + n, 1) for n in range(16)]
    assert opened[16:19] == [(first, 3)] * 3
    assert opened[19:] == [(0, 1), (0, 2), (0, 3)]
    assert blocks == [0, 1, 0, 2, 1, 0]
    assert not active
