# SPDX-License-Identifier: Apache-2.0
"""The CuTe DSL decode step against the model's own prefill."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.hf_config import GPTSoVITSConfig
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.decode_steps import (
        DecodeSteps,
        SamplerState,
    )
else:
    pass

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not supports_cute_dsl(torch.device("cuda", 0)),
        reason="CuTe DSL and an Ampere or newer GPU required",
    ),
    pytest.mark.usefixtures("each_kernel_target"),
]


@dataclass
class SlotPool:
    """The KV buffers of a pool with one slot a token."""

    keys: list[torch.Tensor]
    values: list[torch.Tensor]

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.keys[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.values[layer_id]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        locations: KVWriteLoc,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        self.keys[layer.layer_id][locations.loc] = keys
        self.values[layer.layer_id][locations.loc] = values


CONTEXT = 1200
POOL_ROWS = 70
EOS_TOKEN_ID = 1024


@pytest.mark.parametrize("rows", [1, 3, 8, 13, 32, 40, 70])
@torch.inference_mode()
def test_decode_step_matches_the_last_position_of_a_prefill(rows: int) -> None:
    """Prompts on both sides of the cached token window, one padding row, and draws that keep each request's own state."""
    device = torch.device("cuda", 0)
    torch.manual_seed(3)
    config = GPTSoVITSConfig(num_hidden_layers=3, eos_token_id=EOS_TOKEN_ID)
    model = GPTSoVITSTextToSemanticModel(config)
    for parameter in model.parameters():
        if parameter.ndim > 1:
            torch.nn.init.normal_(parameter, std=0.02)
        else:
            pass
    model = model.to(device, torch.float16).eval()
    model.allocate_request_state(POOL_ROWS)
    slots_per_row = CONTEXT + 1
    keys, values = (
        [
            torch.zeros(
                POOL_ROWS * slots_per_row + 1,
                16,
                32,
                dtype=torch.float16,
                device=device,
            )
            for _ in model.layers
        ]
        for _ in range(2)
    )
    pool = SlotPool(keys, values)
    slot_table = (
        torch.randperm(POOL_ROWS * slots_per_row, device=device)
        .view(POOL_ROWS, slots_per_row)
        .to(torch.int32)
        + 1
    )
    inputs = torch.zeros((4, rows + 1), dtype=torch.int64, device=device)
    inputs[0], inputs[2] = POOL_ROWS, 1
    expected = []
    for row in range(rows):
        phones, history = 40 + row, (5, 300, 700)[row % 3]
        length = phones + history
        semantic_ids = torch.randint(0, EOS_TOKEN_ID, (history + 1,), device=device)
        embeddings = model.embed_prompt(
            torch.randint(0, config.phone_vocab_size, (phones,), device=device),
            torch.randn(config.bert_feature_size, phones, device=device),
            semantic_ids,
        )
        pool_row = POOL_ROWS - 1 - row
        locations = slot_table[pool_row, : length + 1].to(torch.int64)
        expected.append(
            model.prefill(embeddings, [phones], [length + 1], pool, locations)
        )
        for buffer in (*keys, *values):
            buffer[locations[-1]] = 0
        model.request_phone_counts[pool_row] = phones
        inputs[:, row] = torch.stack(
            (
                torch.tensor(pool_row, device=device),
                semantic_ids[-1],
                torch.tensor(length + 1, device=device),
                locations[-1],
            )
        )
    state_rows = POOL_ROWS + 1
    counts = torch.zeros(state_rows, dtype=torch.int64, device=device)
    seen = torch.zeros((state_rows, config.vocab_size), dtype=torch.bool, device=device)
    steps = DecodeSteps(
        model,
        SamplerState(
            seen=seen,
            knobs=torch.ones((3, state_rows), device=device),
            top_ks=torch.ones(state_rows, dtype=torch.int64, device=device),
            seeds=torch.zeros(state_rows, dtype=torch.int64, device=device),
            seeded=torch.ones(state_rows, dtype=torch.bool, device=device),
            counts=counts,
            rng_counter=torch.ones(1, dtype=torch.int64, device=device),
        ),
    )
    logits = torch.empty((rows + 1, config.vocab_size), device=device)
    drawn = torch.empty(rows + 1, dtype=torch.int64, device=device)
    steps.launch(inputs, pool, slot_table, logits, drawn)

    reference = torch.cat(expected).float()
    divergence = torch.nn.functional.kl_div(
        logits[:rows].log_softmax(-1),
        reference.log_softmax(-1),
        reduction="none",
        log_target=True,
    ).sum(-1)
    assert divergence.max() < 1e-4
    assert torch.equal(drawn[:rows], logits[:rows].argmax(-1))
    pool_rows = inputs[0, :rows]
    assert counts[pool_rows].eq(1).all() and counts.sum() == rows
    assert seen[pool_rows, drawn[:rows]].all() and seen.sum() == rows
    assert not keys[0][0].any(), "the padding row wrote the padding slot"
