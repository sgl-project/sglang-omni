# SPDX-License-Identifier: Apache-2.0
"""Depformer graphs on Intel XPU: replayed frames keep the eager codes and random draws."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang_omni.models.personaplex.architecture import DEPFORMER, DepformerSpec
from sglang_omni.models.personaplex.components.depformer import Depformer
from sglang_omni.models.personaplex.components.depformer_cuda_graph import (
    DepformerCudaGraphRunner,
)
from sglang_omni.models.personaplex.sampling import (
    AudioSampling,
    SamplingRun,
    sample_token,
)

XPU_ONLY = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="Intel XPU is unavailable",
)
SPEC = DepformerSpec(
    dim=32, num_heads=4, num_layers=2, ffn_hidden=24, steps=8, input_dim=16
)
SAMPLING = AudioSampling(0.8, 25)
BUCKETS = (1, 2, 4)
FRAMES = 4


@pytest.mark.accelerator
@XPU_ONLY
@pytest.mark.parametrize(
    "model_spec",
    [SPEC, replace(DEPFORMER, num_layers=1, input_dim=SPEC.input_dim)],
    ids=["scaled", "production"],
)
@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_xpu_graph_replay_keeps_eager_codes_and_draws(
    model_spec: DepformerSpec, batch_size: int, dtype: torch.dtype
) -> None:
    device = torch.device("xpu", torch.xpu.current_device())
    torch.manual_seed(42)
    model = Depformer(model_spec).to(device=device, dtype=dtype)
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.05)
    runner = DepformerCudaGraphRunner(model, BUCKETS)
    runner.capture_graphs(SAMPLING, max_batch_size=batch_size)
    bucket_size = next(size for size in BUCKETS if size >= batch_size)
    assert ((bucket_size, SAMPLING),) in runner.graphs

    eager_generators = [
        torch.Generator(device=device).manual_seed(7 + row) if row % 2 == 0 else None
        for row in range(batch_size)
    ]
    graph_generators = [
        torch.Generator(device=device).manual_seed(7 + row) if row % 2 == 0 else None
        for row in range(batch_size)
    ]
    hidden_states = torch.empty(
        batch_size, model_spec.input_dim, device=device, dtype=dtype
    )
    text_tokens = torch.arange(batch_size, device=device)
    forced_codes = torch.full(
        (batch_size, model_spec.steps), -1, dtype=torch.long, device=device
    )
    outputs = []
    for frame in range(FRAMES):
        hidden_states.normal_()
        forced_codes[:, frame] = frame + 13
        padded_text_tokens = torch.zeros(bucket_size, dtype=torch.long, device=device)
        padded_text_tokens[:batch_size].copy_(text_tokens)
        padded_hidden_states = torch.zeros(
            bucket_size, model_spec.input_dim, dtype=dtype, device=device
        )
        padded_hidden_states[:batch_size].copy_(hidden_states)
        padded_forced_codes = torch.full(
            (bucket_size, model_spec.steps), -1, dtype=torch.long, device=device
        )
        padded_forced_codes[:batch_size].copy_(forced_codes)

        def sample_padded(logits: torch.Tensor) -> torch.Tensor:
            actual = sample_token(logits[:batch_size], SAMPLING, eager_generators)
            return torch.cat((actual, logits[batch_size:].argmax(dim=-1)))

        random_state = torch.xpu.get_rng_state()
        expected = model.generate(
            padded_text_tokens,
            padded_hidden_states,
            padded_forced_codes,
            sample_padded,
        )[:batch_size]
        expected_random_state = torch.xpu.get_rng_state()
        torch.xpu.set_rng_state(random_state)
        runs = [
            SamplingRun(
                row_slice=slice(0, batch_size),
                sampling=SAMPLING,
                generators=graph_generators,
            )
        ]
        with patch.object(model, "generate", side_effect=AssertionError):
            actual = runner.generate(text_tokens, hidden_states, forced_codes, runs)

        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.equal(torch.xpu.get_rng_state(), expected_random_state)
        for eager_generator, graph_generator in zip(
            eager_generators, graph_generators, strict=True
        ):
            if eager_generator is not None:
                assert torch.equal(
                    eager_generator.get_state(), graph_generator.get_state()
                )
            else:
                pass
        outputs.append((actual, actual.clone()))
    for output, snapshot in outputs:
        torch.testing.assert_close(output, snapshot, atol=0, rtol=0)
