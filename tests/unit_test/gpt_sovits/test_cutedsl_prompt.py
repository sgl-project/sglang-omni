# SPDX-License-Identifier: Apache-2.0
"""The captured CuTe DSL prefill against the model's own embedding and prefill."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.hf_config import GPTSoVITSConfig
from sglang_omni.models.gpt_sovits.model_runner import (
    GPTSoVITSModelRunner,
    prefill_rows,
)
from sglang_omni.models.gpt_sovits.payload_types import TextToSemanticState
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.decode_steps import SamplerState
    from sglang_omni.models.gpt_sovits.cutedsl.prompt_steps import (
        PromptRow,
        PromptSteps,
    )
else:
    pass

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not supports_cute_dsl(torch.device("cuda", 0)),
        reason="CuTe DSL and an Ampere or newer GPU required",
    ),
]

POOL_ROWS = 20
EOS_TOKEN_ID = 1024
KEPT = 7
ROW_CAPACITIES = (1, 4, 6)
TOKEN_CAPACITIES = (320, 384)


class PromptBench:
    """A small model, its KV pool and the state of its request pool."""

    def __init__(self) -> None:
        self.device = torch.device("cuda", 0)
        torch.manual_seed(5)
        self.config = GPTSoVITSConfig(num_hidden_layers=2, eos_token_id=EOS_TOKEN_ID)
        model = GPTSoVITSTextToSemanticModel(self.config)
        for parameter in model.parameters():
            if parameter.ndim > 1:
                torch.nn.init.normal_(parameter, std=0.02)
            else:
                torch.nn.init.normal_(parameter, std=0.5)
        self.model = model.to(self.device, torch.float16).eval()
        self.model.allocate_request_state(POOL_ROWS)
        self.pool = MHATokenToKVPool(
            size=2600,
            page_size=1,
            dtype=torch.float16,
            head_num=self.config.num_attention_heads,
            head_dim=self.config.head_dim,
            layer_num=self.config.num_hidden_layers,
            device="cuda",
            enable_memory_saver=False,
            kv_cache_layout="nhd",
        )
        rows, device = POOL_ROWS + 1, self.device
        self.sampler = SamplerState(
            seen=torch.ones(
                (rows, self.config.vocab_size), dtype=torch.bool, device=device
            ),
            knobs=torch.full((3, rows), float(KEPT), device=device),
            top_ks=torch.full((rows,), KEPT, dtype=torch.int64, device=device),
            seeds=torch.full((rows,), KEPT, dtype=torch.int64, device=device),
            seeded=torch.zeros(rows, dtype=torch.bool, device=device),
            counts=torch.full((rows,), KEPT, dtype=torch.int64, device=device),
            rng_counter=torch.ones(1, dtype=torch.int64, device=device),
        )
        self.max_new_tokens = torch.full_like(self.sampler.counts, KEPT)
        self.finished = torch.ones(rows, dtype=torch.uint8, device=device)
        self.output = torch.zeros(ROW_CAPACITIES[-1], dtype=torch.int64, device=device)
        self.steps = PromptSteps(
            self.model,
            self.sampler,
            partial(prefill_rows, self.model, self.pool),
            max_new_tokens=self.max_new_tokens,
            finished=self.finished,
            output=self.output,
            row_capacities=ROW_CAPACITIES,
            token_capacities=TOKEN_CAPACITIES,
        )
        self.model.request_phone_counts.fill_(KEPT)

    def sentence(self, phones: int, history: int, index: int) -> TextToSemanticState:
        """A greedy sentence whose tensors are slices of longer ones."""
        device, config = self.device, self.config
        return TextToSemanticState(
            phone_ids=torch.randint(
                0, config.phone_vocab_size, (phones + 9,), device=device
            )[5 : 5 + phones],
            bert_features=torch.randn(
                config.bert_feature_size,
                phones + 9,
                device=device,
                dtype=torch.float16,
            )[:, 5 : 5 + phones],
            prompt_semantic_ids=torch.randint(
                0, EOS_TOKEN_ID, (history,), device=device
            ),
            top_k=1,
            top_p=0.5 + index / 100,
            temperature=1.0 + index,
            repetition_penalty=1.0 + index / 4,
            seed=(1 << 62) + index if index % 2 else None,
        )


@pytest.fixture(scope="module")
def bench() -> PromptBench:
    with torch.inference_mode():
        return PromptBench()


@pytest.mark.parametrize(
    "prompts",
    [
        [(1, 0)],
        [(150, 146)],
        [(180, 204)],
        [(120, 131), (64, 0), (33, 287)],
        [(17, 16), (90, 200), (200, 100), (256, 64), (1, 1), (300, 84)],
    ],
)
@torch.inference_mode()
def test_captured_prefill_matches_the_model(
    bench: PromptBench, prompts: list[tuple[int, int]]
) -> None:
    """Embeddings, KV, sampling state and first draws of prompts on both sides of the kernels' tiles, in slots that are not in order."""
    model, sampler, device = bench.model, bench.sampler, bench.device
    states = [
        bench.sentence(phones, history, index)
        for index, (phones, history) in enumerate(prompts)
    ]
    lengths = [phones + history for phones, history in prompts]
    slots = 1 + torch.randperm(bench.pool.size, device=device)[: sum(lengths)]
    buffers = [*bench.pool.k_buffer, *bench.pool.v_buffer]
    embeddings = [
        model.embed_prompt(
            state.phone_ids, state.bert_features, state.prompt_semantic_ids
        )
        for state in states
    ]
    logits = model.prefill(
        torch.cat(embeddings),
        [phones for phones, _ in prompts],
        lengths,
        bench.pool,
        slots,
    )
    expected = [buffer[slots] for buffer in buffers]
    for buffer in buffers:
        buffer.fill_(KEPT)
    for buffer in (sampler.counts, sampler.top_ks, bench.max_new_tokens):
        buffer.fill_(KEPT)
    model.request_phone_counts.fill_(KEPT)
    sampler.seen.fill_(True)
    bench.finished.fill_(1)
    starts = [sum(lengths[:index]) for index in range(len(lengths))]
    rows = [
        PromptRow(
            state=state,
            pool_row=POOL_ROWS - 1 - 2 * index,
            first_slot=starts[index],
            max_new_tokens=100 + index,
            temperature=state.temperature,
        )
        for index, state in enumerate(states)
    ]
    shape = bench.steps.shape(states)
    assert shape is not None
    drawn = bench.steps.launch(shape, rows, slots)
    touched = torch.zeros(POOL_ROWS + 1, dtype=torch.bool, device=device)
    for index, (row, state) in enumerate(zip(rows, states, strict=True)):
        start = index * shape[1]
        torch.testing.assert_close(
            bench.steps.embeddings[start : start + lengths[index]],
            embeddings[index],
            rtol=0.002,
            atol=0.002,
        )
        seen = torch.zeros(bench.config.vocab_size, dtype=torch.bool, device=device)
        seen[state.prompt_semantic_ids] = True
        penalized = torch.where(
            logits[index] < 0,
            logits[index] * state.repetition_penalty,
            logits[index] / state.repetition_penalty,
        )
        scores = torch.where(seen, penalized, logits[index])
        assert scores[drawn[index]] >= scores.amax() - 0.02
        seen[drawn[index]] = True
        pool_row = row.pool_row
        assert torch.equal(sampler.seen[pool_row], seen)
        assert model.request_phone_counts[pool_row] == state.phone_ids.numel()
        assert sampler.counts[pool_row] == 1
        assert sampler.top_ks[pool_row] == 1
        assert sampler.seeds[pool_row] == (state.seed or 0)
        assert sampler.seeded[pool_row] == (state.seed is not None)
        assert bench.max_new_tokens[pool_row] == 100 + index
        assert bench.finished[pool_row] == 0
        torch.testing.assert_close(
            sampler.knobs[:, pool_row],
            torch.tensor(
                [state.repetition_penalty, state.top_p, state.temperature],
                device=device,
            ),
        )
        touched[pool_row] = True
    untouched = ~touched
    for buffer in (sampler.counts, sampler.top_ks, bench.max_new_tokens):
        assert (buffer[untouched] == KEPT).all()
    assert sampler.seen[untouched].all() and bench.finished[untouched].all()
    unused = torch.ones(bench.pool.size + 1, dtype=torch.bool, device=device)
    unused[slots] = False
    for buffer, reference in zip(buffers, expected, strict=True):
        assert (buffer[unused] == KEPT).all()
        assert (
            F.cosine_similarity(
                buffer[slots].float().flatten(1), reference.float().flatten(1)
            ).amin()
            > 0.999
        )


@torch.inference_mode()
def test_only_prompts_within_a_capture_have_a_shape(bench: PromptBench) -> None:
    short, long = bench.sentence(20, 300, 0), bench.sentence(20, 365, 0)
    double = bench.sentence(20, 30, 0)
    double.bert_features = double.bert_features.float()
    assert bench.steps.shape([short]) == (1, 320)
    assert bench.steps.shape([bench.sentence(21, 300, 0), short]) == (4, 384)
    assert bench.steps.shape([short, long]) is None
    assert bench.steps.shape([short] * 7) is None
    assert bench.steps.shape([double]) is None


@torch.inference_mode()
def test_host_blocks_rotate_and_keep_what_the_device_reads(bench: PromptBench) -> None:
    states = [bench.sentence(40, 50, index) for index in range(5)]
    slots = torch.arange(1, 91, device=bench.device)
    for state in states:
        row = PromptRow(
            state=state, pool_row=0, first_slot=0, max_new_tokens=9, temperature=1.0
        )
        bench.steps.launch((1, 320), [row], slots)
    held = [block.rows[0].state for block in bench.steps.blocks]
    assert sorted(map(id, held)) == sorted(map(id, states[-len(held) :]))


@pytest.mark.parametrize("width,expected", [(1024, True), (768, False)])
@torch.inference_mode()
def test_other_bert_widths_take_the_triton_path(width: int, expected: bool) -> None:
    """The prefill kernels have 1024 features built in, and their captures run when the runner is made."""
    config = GPTSoVITSConfig(
        num_hidden_layers=1, eos_token_id=EOS_TOKEN_ID, bert_feature_size=width
    )
    model = GPTSoVITSTextToSemanticModel(config).to("cuda", torch.float16)
    model.allocate_request_state(POOL_ROWS)
    worker = SimpleNamespace(
        gpu_id=0,
        model_runner=SimpleNamespace(
            model=model, token_to_kv_pool=None, attn_backend=None
        ),
    )
    runner = GPTSoVITSModelRunner(
        worker,
        Mock(),
        model=model,
        compile_sampler=True,
        sampler_graph_batch_sizes=(1,),
    )
    assert runner.uses_cute_steps is expected
