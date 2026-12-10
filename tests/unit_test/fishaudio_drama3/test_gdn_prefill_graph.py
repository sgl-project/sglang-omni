# SPDX-License-Identifier: Apache-2.0
"""The GDN extend captured in the breakable prefill graphs replays the eager
bits through the engine for mixed batches and the decodes that follow them."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
    buckets_keep_chunk_o_block_size,
)

from sglang_omni.models.fishaudio_drama3 import engine_builder
from sglang_omni.models.fishaudio_drama3.engine_builder import (
    PREFILL_CUDA_GRAPH_MAX_TOKENS,
    Drama3EngineBuilder,
)
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from tests.unit_test.fishaudio_drama3.graph_checks import (
    EnginePair,
    bit_problems,
    finite_problems,
    prefill_path_problems,
)
from tests.unit_test.fishaudio_drama3.graph_fixtures import (
    GraphEngineSpec,
    GraphRequestSpec,
    GraphScenario,
)
from tests.unit_test.fishaudio_drama3.mtp_fixtures import (
    PROMPTS,
    prompt_rows,
    write_synthetic_checkpoint,
)
from tests.unit_test.fishaudio_drama3.test_graph_engine import run_engine

accelerator = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the GDN chain runs on CUDA only"
)


@pytest.mark.parametrize(
    ("platform", "captures_the_extend"),
    [(XPUOmniPlatform(), False), (CUDAOmniPlatform(), True)],
)
def test_xpu_keeps_the_gdn_extend_out_of_the_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
    platform: XPUOmniPlatform | CUDAOmniPlatform,
    captures_the_extend: bool,
) -> None:
    """Drama 3 lost the device on XPU while capturing the 512-token prefill graph with the GDN extend, so the server never started."""
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    builder = object.__new__(Drama3EngineBuilder)
    builder.gdn_prefill_cuda_graphs = True

    assert builder.captures_gdn_extend_in_prefill_graphs() is captures_the_extend

    builder.gdn_prefill_cuda_graphs = False

    assert builder.captures_gdn_extend_in_prefill_graphs() is False


def test_default_prefill_buckets_keep_each_short_batchs_chunk_fwd_o_block() -> None:
    """The default buckets serve every short batch at its eager chunk_fwd_o
    block size, so the linear backend captures the GDN extend."""
    assert buckets_keep_chunk_o_block_size(
        generate_prefill_cuda_graph_batch_sizes(PREFILL_CUDA_GRAPH_MAX_TOKENS)
    )


# note (Wenyao Gao): prompt lengths the stock set lacks: 64 fills a bucket on its
# own, 96 and 100 cross the 64-token chunk boundary, 28 completes the 128 bucket
# after 100.
EXACT_PROMPT_LENGTHS = {"q28": 28, "q64": 64, "q96": 96, "q100": 100}
# note (Wenyao Gao): waves of one to five prompts fill the 64, 128 and 192 buckets exactly or land mid-bucket at 14, 27 and 69 tokens.
# note (charliechenye): without the 16-token bucket, short batches change the GDN chunk size and the backend disables captured extends.
GDN_PREFILL_CUDA_GRAPH_TOKEN_COUNTS = [8, 16, 32, 64, 128, 192]
EXACT_WAVES = [
    ["p5", "p9"],
    ["q64"],
    ["q100", "q28"],
    ["p5", "p9", "p13"],
    ["p2", "p23", "p31", "p40", "q96"],
    ["p60", "p9"],
]
EXACT_BUCKETS = {16, 32, 64, 128, 192}
DECODE_FRAMES_AFTER_PREFILL = 4


@accelerator
@pytest.mark.accelerator
@pytest.mark.benchmark
def test_mixed_batches_through_the_captured_extend_keep_the_eager_bits(
    tmp_path: Path,
) -> None:
    """Waves of one to five prompts prefilled on the captured GDN extend and
    then decoded: every linear-attention state digest, final conv and recurrent
    state, written KV cache, logit and frame equals that of the same engine
    prefilling eagerly."""
    checkpoint_dir = tmp_path / "checkpoint"
    write_synthetic_checkpoint(checkpoint_dir)
    prompts = {
        **PROMPTS,
        **{
            name: prompt_rows(length, seed=1000 + index)
            for index, (name, length) in enumerate(EXACT_PROMPT_LENGTHS.items())
        },
    }
    scenario = GraphScenario(
        name="exact_buckets",
        sampling_mode="greedy",
        waves=[
            [
                GraphRequestSpec(
                    prompt_name=name, max_new_tokens=DECODE_FRAMES_AFTER_PREFILL
                )
                for name in wave
            ]
            for wave in EXACT_WAVES
        ],
    )
    runs = {
        kind: run_engine(
            f"exact-{kind}",
            GraphEngineSpec(
                model_dir=str(checkpoint_dir),
                kind=kind,
                prefill_cuda_graph_token_counts=GDN_PREFILL_CUDA_GRAPH_TOKEN_COUNTS,
                prompts=prompts,
                scenarios=[scenario],
            ),
            tmp_path,
            {},
        )
        for kind in ("graph", "prefill_graph")
    }
    prefill_graph = runs["prefill_graph"]
    assert prefill_graph.facts.gdn_prefill_graph_status.startswith(
        "on"
    ), prefill_graph.facts.gdn_prefill_graph_status
    assert (
        prefill_graph.facts.prefill_capture_token_counts
        == GDN_PREFILL_CUDA_GRAPH_TOKEN_COUNTS
    )
    problems = prefill_path_problems(prefill_graph, GDN_PREFILL_CUDA_GRAPH_TOKEN_COUNTS)
    assert not problems, "\n".join(problems)
    replayed = {
        bucket
        for record in prefill_graph.forwards
        if record.is_extend
        for bucket in record.prefill_replay_buckets
    }
    assert replayed == EXACT_BUCKETS
    problems = finite_problems(prefill_graph)
    assert not problems, "\n".join(problems)
    problems = bit_problems(
        EnginePair(eager=runs["graph"], graph=prefill_graph, scenarios=[scenario])
    )
    assert not problems, "\n".join(problems)
