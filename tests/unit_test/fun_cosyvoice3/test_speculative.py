# SPDX-License-Identifier: Apache-2.0
"""Fun-CosyVoice3 DSpark speculative decoding: sampling exactness and draft loading."""

from __future__ import annotations

import json
import os
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache import allocation_sizing
from sglang.srt.model_executor.forward_batch_info import ForwardMode, PPProxyTensors
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable
from sglang.srt.speculative.dspark_components import dspark_draft as sglang_dspark_draft
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.srt.utils import DynamicGradMode
from torch._dynamo.utils import counters

from sglang_omni.models.fun_cosyvoice3 import dspark_draft, dspark_worker
from sglang_omni.models.fun_cosyvoice3.decode_burst import reserve_burst_kv
from sglang_omni.models.fun_cosyvoice3.dspark_draft import (
    DECODE_BURST_ROUNDS,
    DRAFT_ARCHITECTURE,
    DRAFT_TOKENS_PER_STEP,
    MASK_TOKEN_ID,
    UNIFIED_MASK_TOKEN_ID,
    VERIFY_TOKENS_PER_STEP,
    MirroredMarkovHead,
    materialize_draft_checkpoint,
)
from sglang_omni.models.fun_cosyvoice3.dspark_sampling import (
    EMPTY_HISTORY_TOKEN,
    TOP_K_BOUND,
    DraftSamplingState,
    ExactAccept,
    exact_accept,
    sample_draft_block,
    target_probabilities,
)
from sglang_omni.models.fun_cosyvoice3.dspark_worker import (
    ExactVerifyExecutor,
    FunCosyVoice3DSparkWorker,
    RequestHistories,
    StaticFA3VerifyGraphRunner,
    build_step_sampling_state,
)
from sglang_omni.models.fun_cosyvoice3.engine_builder import FunCosyVoice3EngineBuilder
from sglang_omni.models.fun_cosyvoice3.exact_draft_graph import ExactDraftGraphSampler
from sglang_omni.models.fun_cosyvoice3.model_runner import (
    COSYVOICE3_RAS_WINDOW_SIZE,
    FunCosyVoice3ModelRunner,
)
from sglang_omni.models.fun_cosyvoice3.sglang_model import TOTAL_VOCAB_SIZE, VOCAB_SIZE
from sglang_omni.platforms import current_platform
from sglang_omni.sampling.speculative_noise import (
    ACCEPTANCE_NOISE_SEED_SALT,
    DRAFT_NOISE_SEED_SALT,
    LARGEST_FLOAT32_BELOW_ONE,
    RESIDUAL_NOISE_SEED_SALT,
    seeded_exponential_noise,
    seeded_uniform_noise,
    seeded_verify_noise,
)
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.speculative.dspark_sampling import verify_draft_block

REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the seeded noise hashes with a CUDA kernel"
)


@pytest.mark.parametrize(
    ("cuda", "mode", "overlap", "needs_cpu", "keep_lengths"),
    [
        (True, ForwardMode.DECODE, False, False, False),
        (True, ForwardMode.EXTEND, False, False, True),
        (True, ForwardMode.DECODE, True, False, True),
        (True, ForwardMode.DECODE, False, True, True),
        (False, ForwardMode.DECODE, False, False, True),
    ],
)
def test_speculative_decode_only_discards_rebuilt_host_lengths(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    mode: ForwardMode,
    overlap: bool,
    needs_cpu: bool,
    keep_lengths: bool,
) -> None:
    monkeypatch.setattr(dspark_worker.current_platform, "is_cuda", lambda: cuda)
    runner = object.__new__(FunCosyVoice3ModelRunner)
    backend = SimpleNamespace(needs_cpu_seq_lens=needs_cpu)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=backend)
    )
    lengths = torch.tensor([12])
    host_lengths = lengths.clone()
    batch = SimpleNamespace(
        forward_mode=mode,
        seq_lens=lengths,
        seq_lens_cpu=host_lengths,
        seq_lens_sum=12,
    )
    with get_context().override_server_args(disable_overlap_schedule=not overlap):
        runner.after_speculative_step(
            batch, is_prefill=mode.is_extend(), num_draft_tokens=VERIFY_TOKENS_PER_STEP
        )
    assert batch.seq_lens is lengths
    assert batch.seq_lens_cpu is (host_lengths if keep_lengths else None)
    assert batch.seq_lens_sum == (12 if keep_lengths else None)


def test_the_scheduler_keeps_kv_for_a_whole_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scheduler that imported SGLang's decode ahead before the draft worker started would keep one round's KV, and a burst would write past it."""
    monkeypatch.setattr(
        allocation_sizing,
        "max_speculative_num_draft_tokens",
        allocation_sizing.max_speculative_num_draft_tokens,
    )
    with get_context().override_server_args(
        page_size=1,
        speculative_algorithm=SpeculativeAlgorithm.DSPARK.name,
        speculative_num_draft_tokens=VERIFY_TOKENS_PER_STEP,
    ):
        round_ahead = omni_scheduler.get_decode_ahead()
        reserve_burst_kv()

        assert omni_scheduler.get_decode_ahead() == round_ahead * DECODE_BURST_ROUNDS


@pytest.mark.accelerator
@pytest.mark.skipif(
    not dspark_worker.current_platform.is_cuda(), reason="requires NVIDIA CUDA"
)
def test_static_verify_graph_refreshes_pages_after_bucket_and_slot_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = object.__new__(dspark_worker.FlashAttentionBackend)
    backend.fa_impl_ver = 3
    backend.topk = 1
    backend.is_encoder_decoder = backend.use_sliding_window_kv_pool = False
    backend.has_local_attention = False
    backend.runner_ids = SimpleNamespace(
        is_translating=False, reads_are_translated=False
    )
    runner = SimpleNamespace(
        attn_backend=backend, lora_manager=None, decode_graph_runner_cls=None
    )
    worker = object.__new__(FunCosyVoice3DSparkWorker)
    worker._target_worker = SimpleNamespace(
        model_runner=runner
    )  # noqa: leading-underscore  # SGLang graph runner contract
    worker.draft_model_runner = SimpleNamespace(
        attn_backend=None, decode_graph_runner_cls=None
    )
    monkeypatch.setattr(dspark_worker.DSparkWorkerV2, "init_attention_backends", Mock())
    worker.init_attention_backends()
    assert runner.decode_graph_runner_cls is StaticFA3VerifyGraphRunner
    assert worker.draft_model_runner.decode_graph_runner_cls is None

    backend.max_num_pages = 64
    backend.page_size = 1
    backend.speculative_num_draft_tokens = VERIFY_TOKENS_PER_STEP
    backend.req_to_token = torch.arange(4 * 64, device="cuda", dtype=torch.int32).view(
        4, 64
    )
    metadata = SimpleNamespace(
        cache_seqlens_int32=torch.zeros(2, device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.zeros(3, device="cuda", dtype=torch.int32),
        page_table=torch.zeros(2, 64, device="cuda", dtype=torch.int32),
        swa_page_table=None,
    )
    backend.target_verify_metadata = {2: metadata}
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=2,
        ragged_verify_layout=None,
        iteration_ids=None,
        req_pool_indices=torch.tensor([1, 3], device="cuda"),
        seq_lens=torch.tensor([8, 9], device="cuda"),
    )
    graph_runner = object.__new__(StaticFA3VerifyGraphRunner)
    graph_runner.attn_backend = backend
    graph_runner.backend = SimpleNamespace(supports_shared_read_events=False)
    graph_runner._run_in_graph_metadata_prep(
        backend, batch
    )  # noqa: leading-underscore  # SGLang graph runner contract
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_runner._run_in_graph_metadata_prep(
            backend, batch
        )  # noqa: leading-underscore  # SGLang graph runner contract

    for slots, lengths in [([2, 0], [56, 1]), ([3, 1], [3, 19])]:
        batch.req_pool_indices.copy_(torch.tensor(slots))
        batch.seq_lens.copy_(torch.tensor(lengths))
        backend.req_to_token.add_(1000)
        backend.forward_metadata = None
        graph_runner._init_replay_attn_metadata(  # noqa: leading-underscore  # SGLang graph runner contract
            batch,
            raw_bs=1 if slots[1] == 0 else 2,
            bs=2,
            num_tokens=16,
            glue_key=(2, "target_verify", ""),
            attention_variant=None,
        )
        graph.replay()
        assert backend.forward_metadata is metadata
        end = [length + VERIFY_TOKENS_PER_STEP for length in lengths]
        assert metadata.cache_seqlens_int32.tolist() == end
        assert metadata.cu_seqlens_k.tolist() == [0, end[0], sum(end)]
        for row, slot in enumerate(slots):
            assert torch.equal(
                metadata.page_table[row, : end[row]],
                backend.req_to_token[slot, : end[row]],
            )


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.parametrize("batch_size", [1, 3, 64])
@pytest.mark.parametrize("captured", [False, True])
def test_fused_seeded_noise_preserves_the_existing_draws(
    batch_size: int, captured: bool
) -> None:
    """Fusion must keep seeded proposals and acceptance decisions bit-identical."""
    seeds = torch.arange(batch_size * 2, device="cuda", dtype=torch.int64)[::2]
    output_lengths = torch.arange(batch_size, device="cuda", dtype=torch.int64) * 100003
    draft_columns = DRAFT_TOKENS_PER_STEP * TOTAL_VOCAB_SIZE

    def draw() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        draft = seeded_exponential_noise(
            seeds,
            output_lengths,
            salt=DRAFT_NOISE_SEED_SALT,
            column_count=draft_columns,
        )
        uniform, residual = seeded_verify_noise(
            seeds,
            output_lengths,
            draft_count=DRAFT_TOKENS_PER_STEP,
            vocab_size=TOTAL_VOCAB_SIZE,
        )
        return draft, residual, uniform

    if captured:
        draw()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual_draft, actual_residual, actual_uniform = draw()
    else:
        pass
    seeds[-1] = 2**31 - 1
    if batch_size >= 3:
        # note (ruiling): These counters hit acceptance hashes 0 and 2**32 - 1 at column zero.
        seeds[:2] = 0
        output_lengths[:2] = torch.tensor([1639430020, 284207454], device="cuda")
    else:
        pass
    if captured:
        graph.replay()
    else:
        actual_draft, actual_residual, actual_uniform = draw()
    expected_draft = (
        -seeded_uniform_noise(
            seeds,
            output_lengths,
            salt=DRAFT_NOISE_SEED_SALT,
            column_count=draft_columns,
        )
        .log()
        .float()
    )
    expected_residual = (
        -seeded_uniform_noise(
            seeds,
            output_lengths,
            salt=RESIDUAL_NOISE_SEED_SALT,
            column_count=TOTAL_VOCAB_SIZE,
        )
        .log()
        .float()
    )
    expected_uniform = (
        seeded_uniform_noise(
            seeds,
            output_lengths,
            salt=ACCEPTANCE_NOISE_SEED_SALT,
            column_count=DRAFT_TOKENS_PER_STEP,
        )
        .float()
        .clamp_(max=LARGEST_FLOAT32_BELOW_ONE)
    )
    assert torch.equal(actual_draft, expected_draft)
    assert torch.equal(actual_residual, expected_residual)
    assert torch.equal(actual_uniform, expected_uniform)
    assert torch.isfinite(actual_draft).all() and (actual_draft > 0).all()
    assert (actual_uniform > 0).all() and (actual_uniform < 1).all()
    if batch_size >= 3:
        assert actual_uniform[0, 0] == 2**-33
        assert actual_uniform[1, 0] == 1.0 - 2**-24
    else:
        pass


def stage_distribution(
    logits: torch.Tensor,
    *,
    presence_mask: torch.Tensor,
    stop_suppressed: bool,
    repetition_penalty: float,
    temperature: float,
    top_k: int,
    top_p: float,
    recent_tokens: list[int],
) -> torch.Tensor:
    """Enumerate the stage's sample-then-redraw procedure for one row exactly."""
    logits = logits.double().clone()
    if stop_suppressed:
        logits[VOCAB_SIZE:] = float("-inf")
    else:
        pass
    logits = torch.where(
        presence_mask,
        torch.where(
            logits < 0, logits * repetition_penalty, logits / repetition_penalty
        ),
        logits,
    )
    if top_k == 1:
        return torch.nn.functional.one_hot(logits.argmax(), TOTAL_VOCAB_SIZE).double()
    else:
        pass
    tempered = torch.softmax(logits / temperature, dim=-1)
    sorted_probabilities, sorted_ids = tempered.sort(descending=True)
    cumulative = sorted_probabilities.cumsum(dim=-1)
    distribution = torch.zeros(TOTAL_VOCAB_SIZE, dtype=torch.float64)
    nucleus_mass = 0.0
    candidates: list[tuple[int, float]] = []
    for rank in range(TOTAL_VOCAB_SIZE):
        probability = float(sorted_probabilities[rank])
        if rank >= top_k or float(cumulative[rank]) - probability > top_p:
            break
        else:
            candidates.append((int(sorted_ids[rank]), probability))
            nucleus_mass += probability
    window = set(recent_tokens)
    for candidate, probability in candidates:
        weight = probability / nucleus_mass
        if candidate < VOCAB_SIZE and candidate in window:
            redraw = tempered.clone()
            redraw[candidate] = 0.0
            if float(redraw.sum()) > 0:
                distribution += weight * redraw / redraw.sum()
            else:
                distribution[candidate] += weight
        else:
            distribution[candidate] += weight
    return distribution


@pytest.mark.parametrize("is_top_k_bounded", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_target_probabilities_match_the_stage_sampling_procedure(
    seed: int, is_top_k_bounded: bool
) -> None:
    generator = torch.Generator().manual_seed(seed)
    rows = 6
    logits = torch.randn(rows, TOTAL_VOCAB_SIZE, generator=generator) * 3
    # A few speech tokens dominate, as in real speech-token streams.
    hot_tokens = torch.randint(0, VOCAB_SIZE, (rows, 4), generator=generator)
    logits.scatter_(1, hot_tokens, 12.0)
    presence_mask = torch.rand(rows, TOTAL_VOCAB_SIZE, generator=generator) < 0.02
    presence_mask.scatter_(1, hot_tokens[:, :2], True)
    stop_suppressed = torch.tensor([True, False, False, True, False, False])
    repetition_penalties = torch.tensor([1.21, 1.1, 1.0, 1.3, 1.21, 1.21])
    temperatures = torch.tensor([0.7, 0.8, 1.0, 0.7, 0.7, 0.7])
    # The last row filters by top_p alone, or on the bounded path keeps exactly
    # TOP_K_BOUND tokens.
    top_ks = torch.tensor(
        [20, 15, 25, 1, 20, TOP_K_BOUND if is_top_k_bounded else TOTAL_VOCAB_SIZE]
    )
    top_ps = torch.tensor([0.8, 0.95, 0.9, 0.8, 1.0, 1.0 if is_top_k_bounded else 0.8])
    recent_tokens = torch.full((rows, COSYVOICE3_RAS_WINDOW_SIZE), EMPTY_HISTORY_TOKEN)
    recent_tokens[:, :4] = hot_tokens
    recent_tokens[:, 4] = hot_tokens[:, 0]
    recent_tokens[:, 5] = VOCAB_SIZE + 1

    probabilities = target_probabilities(
        logits,
        presence_mask=presence_mask,
        stop_suppressed=stop_suppressed,
        repetition_penalties=repetition_penalties,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        recent_tokens=recent_tokens,
        is_top_k_bounded=is_top_k_bounded,
    )

    for row in range(rows):
        expected = stage_distribution(
            logits[row],
            presence_mask=presence_mask[row],
            stop_suppressed=bool(stop_suppressed[row]),
            repetition_penalty=float(repetition_penalties[row]),
            temperature=float(temperatures[row]),
            top_k=int(top_ks[row]),
            top_p=float(top_ps[row]),
            recent_tokens=[int(token) for token in recent_tokens[row] if token >= 0],
        )
        torch.testing.assert_close(
            probabilities[row].double(), expected, atol=2e-5, rtol=0
        )


@pytest.mark.parametrize(
    ("logit_gap", "is_redraw_weight_above_float32"),
    [(28.0, False), (33.0, False), (70.0, True)],
)
def test_target_probabilities_redraw_a_repeated_token_that_holds_all_the_mass(
    logit_gap: float, is_redraw_weight_above_float32: bool
) -> None:
    logits = torch.zeros(1, TOTAL_VOCAB_SIZE)
    logits[0, 42] = logit_gap
    tempered = torch.softmax(logits / 0.7, dim=-1)
    tempered[0, 42] = 0.0
    redraw_weight = 1 / tempered.double().sum()
    assert bool(redraw_weight.isfinite())
    assert bool(redraw_weight.float().isinf()) == is_redraw_weight_above_float32
    arguments = dict(
        presence_mask=torch.zeros(1, TOTAL_VOCAB_SIZE, dtype=torch.bool),
        stop_suppressed=torch.tensor([False]),
        repetition_penalties=torch.tensor([1.0]),
        temperatures=torch.tensor([0.7]),
        top_ks=torch.tensor([20]),
        top_ps=torch.tensor([0.8]),
    )
    recent_tokens = torch.full((1, COSYVOICE3_RAS_WINDOW_SIZE), EMPTY_HISTORY_TOKEN)
    recent_tokens[0, -1] = 42

    probabilities = target_probabilities(
        logits, recent_tokens=recent_tokens, is_top_k_bounded=True, **arguments
    )

    expected = stage_distribution(
        logits[0],
        presence_mask=arguments["presence_mask"][0],
        stop_suppressed=False,
        repetition_penalty=1.0,
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        recent_tokens=[42],
    )
    torch.testing.assert_close(probabilities[0].double(), expected, atol=1e-6, rtol=0)
    assert float(probabilities[0, 42]) == 0.0


class StepNoise(Protocol):
    def __call__(
        self, draft_probabilities: torch.Tensor, samples: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def global_rng_step_noise(
    draft_probabilities: torch.Tensor, samples: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    draft_count, vocab_size = draft_probabilities.shape
    draft_tokens = torch.stack(
        [
            torch.multinomial(draft_probabilities[step], samples, replacement=True)
            for step in range(draft_count)
        ],
        dim=1,
    )
    return (
        draft_tokens,
        torch.rand(samples, draft_count),
        torch.empty(samples, vocab_size).exponential_(),
    )


def seeded_step_noise(
    draft_probabilities: torch.Tensor, samples: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One step per sample, each with its own seed and output length, as served."""
    draft_count, vocab_size = draft_probabilities.shape
    device = torch.device("cuda")
    seeds = torch.arange(samples, device=device)
    output_lengths = torch.randint(1, 2000, (samples,), device=device)
    draft_noise = seeded_exponential_noise(
        seeds,
        output_lengths,
        salt=DRAFT_NOISE_SEED_SALT,
        column_count=draft_count * vocab_size,
    ).view(samples, draft_count, vocab_size)
    # The exponential race sample_draft_block runs on the draft logits.
    draft_tokens = torch.argmax(draft_probabilities.to(device) / draft_noise, dim=2)
    uniform_noise = (
        seeded_uniform_noise(
            seeds,
            output_lengths,
            salt=ACCEPTANCE_NOISE_SEED_SALT,
            column_count=draft_count,
        )
        .float()
        .clamp_(max=LARGEST_FLOAT32_BELOW_ONE)
    )
    exponential_noise = seeded_exponential_noise(
        seeds, output_lengths, salt=RESIDUAL_NOISE_SEED_SALT, column_count=vocab_size
    )
    return draft_tokens.cpu(), uniform_noise.cpu(), exponential_noise.cpu()


@pytest.mark.parametrize(
    "step_noise",
    [
        global_rng_step_noise,
        pytest.param(seeded_step_noise, marks=[pytest.mark.accelerator, REQUIRES_CUDA]),
    ],
)
def test_rejection_sampling_reproduces_the_target_distribution(
    step_noise: StepNoise,
) -> None:
    torch.manual_seed(0)
    samples, vocab_size = 400_000, 5
    target_rows = torch.tensor(
        [
            [0.1, 0.4, 0.3, 0.2, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0],
            [0.0, 0.0, 0.5, 0.5, 0.0],
        ]
    )
    draft_logits_rows = torch.log(
        torch.tensor([[0.5, 0.1, 0.1, 0.2, 0.1], [0.1, 0.6, 0.1, 0.1, 0.1]])
    )
    draft_probabilities = torch.softmax(draft_logits_rows, dim=-1)
    draft_tokens, uniform_noise, exponential_noise = step_noise(
        draft_probabilities, samples
    )
    accepted_count, next_tokens = verify_draft_block(
        target_rows.expand(samples, -1, -1),
        draft_logits_rows.expand(samples, -1, -1),
        draft_tokens,
        torch.ones(samples),
        uniform_noise,
        exponential_noise,
    )
    first_tokens = torch.where(accepted_count > 0, draft_tokens[:, 0], next_tokens)
    first_distribution = torch.bincount(first_tokens, minlength=vocab_size) / samples
    torch.testing.assert_close(first_distribution, target_rows[0], atol=4e-3, rtol=0)
    # Acceptance of a sampled proposal is the overlap of the two distributions.
    expected_acceptance = torch.minimum(target_rows[0], draft_probabilities[0]).sum()
    assert (
        abs(float((accepted_count > 0).float().mean()) - float(expected_acceptance))
        < 4e-3
    )


def test_draft_block_draws_each_step_from_the_logits_it_returns() -> None:
    torch.manual_seed(0)
    rank, steps = 4, 3
    base_logits = torch.randn(2, steps, TOTAL_VOCAB_SIZE)
    # The first stop id would win every step without the minimum-length mask.
    base_logits[:, :, VOCAB_SIZE] = 50.0
    markov_embedding = torch.randn(TOTAL_VOCAB_SIZE, rank)
    markov_projection = torch.randn(TOTAL_VOCAB_SIZE, rank)
    presence_mask = torch.zeros(2, TOTAL_VOCAB_SIZE, dtype=torch.bool)
    presence_mask[:, 7] = True
    draft_tokens, shaped_logits = sample_draft_block(
        base_logits,
        torch.tensor([7, 9]),
        torch.empty(2, steps, TOTAL_VOCAB_SIZE).exponential_(),
        markov_embedding,
        markov_projection,
        presence_mask,
        torch.tensor([1.3, 1.0]),
        torch.tensor([4, 4]),
        torch.tensor([6, 0]),
        torch.tensor([0.8, 1.0]),
        torch.tensor([False, True]),
    )

    previous = torch.tensor([7, 9])
    history = presence_mask.clone()
    for step in range(steps):
        expected = (
            base_logits[:, step] + markov_embedding[previous] @ markov_projection.T
        )
        expected[0, VOCAB_SIZE:] = (
            float("-inf") if 4 + step < 6 else expected[0, VOCAB_SIZE:]
        )
        penalized = torch.where(expected < 0, expected * 1.3, expected / 1.3)
        expected[0] = torch.where(history[0], penalized[0], expected[0])
        torch.testing.assert_close(shaped_logits[:, step], expected)
        assert int(draft_tokens[1, step]) == int(expected[1].argmax())
        history.scatter_(1, draft_tokens[:, step : step + 1], True)
        previous = draft_tokens[:, step]
    # The masked stop id never wins while the minimum length is unmet.
    assert (draft_tokens[0, :2] != VOCAB_SIZE).all()


def test_low_temperature_breaks_a_penalty_tie_after_stop_suppression() -> None:
    """A repeated token won a tie despite worse noise after the repetition penalty."""
    logits = torch.zeros(1, 1, TOTAL_VOCAB_SIZE)
    logits[0, 0, [0, 1, VOCAB_SIZE]] = torch.tensor([40.0, 32.0, 50.0])
    presence = torch.zeros(1, TOTAL_VOCAB_SIZE, dtype=torch.bool)
    presence[0, 0] = True
    noise = torch.ones_like(logits)
    noise[0, 0, 1] = 0.5
    markov = torch.zeros(TOTAL_VOCAB_SIZE, 1)

    tokens, _ = sample_draft_block(
        logits,
        torch.tensor([0]),
        noise,
        markov,
        markov,
        presence_mask=presence,
        repetition_penalties=torch.tensor([1.25]),
        output_lengths=torch.tensor([1]),
        min_new_tokens=torch.tensor([2]),
        temperatures=torch.tensor([1e-6]),
        greedy=torch.tensor([False]),
    )

    assert tokens.item() == 1


def test_exact_accept_verifies_each_row_with_the_drafts_before_it() -> None:
    torch.manual_seed(0)
    batch, drafts = 2, 3
    rows = drafts + 1
    target_logits = torch.randn(batch * rows, TOTAL_VOCAB_SIZE)
    draft_tokens = torch.tensor([[11, 12, 13], [21, 22, 23]])
    for row in range(batch):
        for draft in range(drafts):
            target_logits[row * rows + draft, draft_tokens[row, draft]] = 20.0
    presence_mask = torch.zeros(batch, TOTAL_VOCAB_SIZE, dtype=torch.bool)
    presence_mask[:, 5] = True
    recent_tokens = torch.full((batch, COSYVOICE3_RAS_WINDOW_SIZE), EMPTY_HISTORY_TOKEN)
    recent_tokens[:, -1] = 5
    arguments = dict(
        presence_mask=presence_mask,
        repetition_penalties=torch.tensor([1.2, 1.0]),
        output_lengths=torch.tensor([3, 3]),
        min_new_tokens=torch.tensor([5, 0]),
        temperatures=torch.tensor([0.7, 0.9]),
        greedy=torch.tensor([False, False]),
        top_ks=torch.tensor([20, 15]),
        top_ps=torch.tensor([0.8, 0.95]),
        recent_tokens=recent_tokens,
    )
    # Accept every draft and draw the bonus from the last row, so that row's
    # distribution decides the next token.
    accepted_count, next_tokens = exact_accept(
        target_logits,
        torch.zeros(batch, drafts, TOTAL_VOCAB_SIZE),
        draft_tokens,
        **arguments,
        uniform_noise=torch.zeros(batch, drafts),
        exponential_noise=torch.ones(batch, TOTAL_VOCAB_SIZE),
        is_top_k_bounded=True,
    )

    assert accepted_count.tolist() == [drafts, drafts]
    for row in range(batch):
        history = presence_mask[row].clone()
        history[draft_tokens[row]] = True
        window = recent_tokens[row].tolist()[drafts:] + draft_tokens[row].tolist()
        expected = target_probabilities(
            target_logits[row * rows + drafts : row * rows + rows],
            presence_mask=history.unsqueeze(0),
            stop_suppressed=torch.tensor(
                [3 + drafts < int(arguments["min_new_tokens"][row])]
            ),
            repetition_penalties=arguments["repetition_penalties"][row : row + 1],
            temperatures=arguments["temperatures"][row : row + 1],
            top_ks=arguments["top_ks"][row : row + 1],
            top_ps=arguments["top_ps"][row : row + 1],
            recent_tokens=torch.tensor([window]),
            is_top_k_bounded=False,
        )
        assert int(next_tokens[row]) == int(expected.argmax())


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.parametrize(
    ("batch_size", "is_top_k_bounded"), [(1, True), (3, True), (3, False)]
)
def test_compiled_exact_accept_matches_eager(
    batch_size: int, is_top_k_bounded: bool
) -> None:
    """The worker compiles the verify into one graph, rejection sampling included."""
    generator = torch.Generator().manual_seed(batch_size)
    drafts = DRAFT_TOKENS_PER_STEP
    target_logits = torch.randn(batch_size, drafts + 1, TOTAL_VOCAB_SIZE) * 3
    distinct_tokens = torch.randperm(VOCAB_SIZE, generator=generator)
    draft_tokens = distinct_tokens[: batch_size * drafts].view(batch_size, drafts)
    window_tokens = distinct_tokens[
        batch_size * drafts : batch_size * drafts + COSYVOICE3_RAS_WINDOW_SIZE
    ]
    # A window token the target favors, so each bonus row takes the redraw.
    target_logits[:, :, window_tokens[0]] = 8.0
    # Accepted drafts hold nearly all the target mass and the first rejected one
    # almost none, so no acceptance sits near its threshold.
    expected_accepted = (torch.arange(batch_size) * 3 + 2) % (drafts + 1)
    for request in range(batch_size):
        for draft in range(drafts):
            token = draft_tokens[request, draft]
            if draft < expected_accepted[request]:
                target_logits[request, draft, token] = 20.0
            elif draft == expected_accepted[request]:
                target_logits[request, draft, token] = -20.0
            else:
                pass
    inputs = [
        target_logits.view(-1, TOTAL_VOCAB_SIZE),
        torch.zeros(batch_size, drafts, TOTAL_VOCAB_SIZE),
        draft_tokens,
        torch.rand(batch_size, TOTAL_VOCAB_SIZE, generator=generator) < 0.02,
        torch.full((batch_size,), 1.21),
        torch.full((batch_size,), 300),
        torch.zeros(batch_size, dtype=torch.long),
        torch.full((batch_size,), 0.7),
        torch.zeros(batch_size, dtype=torch.bool),
        torch.full((batch_size,), 20, dtype=torch.int32),
        torch.full((batch_size,), 0.8),
        window_tokens.expand(batch_size, -1).clone(),
        torch.rand(batch_size, drafts, generator=generator),
        torch.empty(batch_size, TOTAL_VOCAB_SIZE).exponential_(generator=generator),
    ]
    inputs = [tensor.cuda() for tensor in inputs]

    eager_accepted, eager_next_tokens = exact_accept(*inputs, is_top_k_bounded)
    compiled_accepted, compiled_next_tokens = torch.compile(exact_accept, dynamic=True)(
        *inputs, is_top_k_bounded
    )

    assert eager_accepted.tolist() == expected_accepted.tolist()
    assert compiled_accepted.tolist() == eager_accepted.tolist()
    assert compiled_next_tokens.tolist() == eager_next_tokens.tolist()


def seeded_step_request(
    request_id: str, seed: int | None, output_ids: list[int], slot: int
) -> SimpleNamespace:
    return SimpleNamespace(
        rid=request_id,
        kv=SimpleNamespace(req_pool_idx=slot),
        output_ids=array("q", output_ids),
        sampling_params=SimpleNamespace(
            repetition_penalty=1.0, min_new_tokens=0, sampling_seed=seed
        ),
    )


def run_speculative_step(
    requests: list[SimpleNamespace],
    markov_head: MirroredMarkovHead,
    base_logits: torch.Tensor,
    target_logits: torch.Tensor,
    accept_function: ExactAccept = exact_accept,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draft and verify one block per request, returning drafts, accepts and bonus."""
    device = base_logits.device
    request_count = len(requests)
    batch = SimpleNamespace(
        reqs=requests,
        req_pool_indices=torch.tensor(
            [request.kv.req_pool_idx for request in requests], device=device
        ),
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.full((request_count, 1), 0.8, device=device),
        top_ks=torch.full(
            (request_count,), TOTAL_VOCAB_SIZE, dtype=torch.int32, device=device
        ),
        top_ps=torch.ones(request_count, device=device),
        sampling_seeds=None,
        facts=SamplingFacts(),
    )
    state = build_step_sampling_state(
        batch, sampling_info, RequestHistories(slot_count=4, device=device)
    )
    markov_head.sampling_state = state.draft
    # As in serving, the anchor is a column of the step's token block.
    token_block = torch.tensor(
        [[request.output_ids[-1]] * VERIFY_TOKENS_PER_STEP for request in requests],
        device=device,
    )
    draft_tokens, shaped_logits = markov_head.draw_block(base_logits, token_block[:, 0])
    executor = object.__new__(ExactVerifyExecutor)
    executor.accept_function = accept_function
    executor.step_state = state
    executor.gamma = DRAFT_TOKENS_PER_STEP
    executor.verify_num_draft_tokens = VERIFY_TOKENS_PER_STEP
    accept = executor.accept_and_finalize(
        folded_accept=False,
        bs=request_count,
        verify_ids_2d=None,
        target_logits=target_logits,
        draft_block=SimpleNamespace(corrected_logits=shaped_logits),
        sampling_info=sampling_info,
        draft_input=None,
        layout=None,
        prefix_lens=torch.full((request_count,), 32, device=device),
        draft_tokens=draft_tokens,
    )
    return draft_tokens, accept.num_correct_drafts, accept.bonus_tokens


@pytest.mark.accelerator
@REQUIRES_CUDA
def test_the_first_requests_after_the_warm_up_compile_nothing() -> None:
    """The warm-up traced inputs laid out unlike serving's, so each server's first requests recompiled the draft block and the exact verify for seconds."""
    device = torch.device("cuda")
    markov_head = MirroredMarkovHead(vocab_size=TOTAL_VOCAB_SIZE, markov_rank=4).to(
        device
    )
    worker = object.__new__(FunCosyVoice3DSparkWorker)
    worker.device = device
    worker.gamma = DRAFT_TOKENS_PER_STEP
    worker.draft_model = SimpleNamespace(markov_head=markov_head)
    worker.exact_verify_executor = object.__new__(ExactVerifyExecutor)
    torch.compiler.reset()
    accept_function = torch.compile(exact_accept, dynamic=True)
    worker.exact_verify_executor.accept_function = accept_function
    markov_head.block_sampler = torch.compile(sample_draft_block, dynamic=True)
    worker.warm_up_compiled_sampling()
    compiled_graphs = counters["stats"]["unique_graphs"]

    with DynamicGradMode():
        for request_count in (1, 3):
            run_speculative_step(
                [
                    seeded_step_request(f"request-{slot}", None, [3, 4], slot=slot)
                    for slot in range(request_count)
                ],
                markov_head,
                torch.randn(
                    request_count,
                    DRAFT_TOKENS_PER_STEP,
                    TOTAL_VOCAB_SIZE,
                    device=device,
                ),
                torch.randn(
                    request_count * VERIFY_TOKENS_PER_STEP,
                    TOTAL_VOCAB_SIZE,
                    device=device,
                ),
                accept_function=accept_function,
            )

    assert counters["stats"]["unique_graphs"] == compiled_graphs


@pytest.mark.accelerator
@REQUIRES_CUDA
def test_a_seeded_request_steps_the_same_beside_any_other_request() -> None:
    """Every speculative draw used the global RNG, so a seed fixed only the first token."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    markov_head = MirroredMarkovHead(vocab_size=TOTAL_VOCAB_SIZE, markov_rank=4).to(
        device
    )
    rows = DRAFT_TOKENS_PER_STEP + 1
    # Near-flat draft and target overlap mostly, so the noise decides the drafts,
    # how many are accepted and the residual draw.
    seeded_base_logits = torch.randn(DRAFT_TOKENS_PER_STEP, TOTAL_VOCAB_SIZE) * 0.1
    seeded_target_logits = torch.randn(rows, TOTAL_VOCAB_SIZE) * 0.1

    def seeded_step(
        neighbor: SimpleNamespace, seeded_output_ids: list[int], seeded_first: bool
    ) -> tuple[int, ...]:
        seeded = seeded_step_request("seeded", 1234, seeded_output_ids, slot=0)
        requests = [seeded, neighbor] if seeded_first else [neighbor, seeded]
        row = 0 if seeded_first else 1
        base_logits = torch.randn(2, DRAFT_TOKENS_PER_STEP, TOTAL_VOCAB_SIZE)
        base_logits[row] = seeded_base_logits
        target_logits = torch.randn(2, rows, TOTAL_VOCAB_SIZE)
        target_logits[row] = seeded_target_logits
        draft_tokens, accepted_count, next_tokens = run_speculative_step(
            requests,
            markov_head,
            base_logits.to(device),
            target_logits.view(-1, TOTAL_VOCAB_SIZE).to(device),
        )
        return (
            *draft_tokens[row].tolist(),
            int(accepted_count[row]),
            int(next_tokens[row]),
        )

    beside_unseeded = seeded_step(
        seeded_step_request("unseeded", None, [3, 4], slot=1), [5, 6, 7], True
    )
    beside_seeded = seeded_step(
        seeded_step_request("other", 99, [8], slot=1), [5, 6, 7], False
    )
    # Same anchor and logits one committed token later: only the noise can differ.
    one_token_later = seeded_step(
        seeded_step_request("other", 99, [8], slot=1), [5, 6, 9, 7], False
    )

    assert beside_unseeded == beside_seeded
    assert (
        one_token_later[:DRAFT_TOKENS_PER_STEP] != beside_seeded[:DRAFT_TOKENS_PER_STEP]
    )


@pytest.mark.parametrize(
    ("request_seed", "installed_seeds", "is_top_k_bounded"),
    [(None, None, True), (1234, None, False), (None, torch.tensor([42]), False)],
)
def test_only_an_unseeded_batch_takes_the_bounded_top_k(
    request_seed: int | None,
    installed_seeds: torch.Tensor | None,
    is_top_k_bounded: bool,
) -> None:
    """The bounded top-k is a batch-wide path, so a seeded draw would depend on the
    neighbors' top_k; deterministic inference seeds every row without a request seed."""
    batch = SimpleNamespace(
        reqs=[seeded_step_request("a", request_seed, [7], slot=0)],
        req_pool_indices=torch.tensor([0]),
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.tensor([[0.7]]),
        top_ks=torch.tensor([20]),
        top_ps=torch.tensor([0.8]),
        sampling_seeds=installed_seeds,
        facts=SamplingFacts(need_top_p=True, need_top_k=True, max_top_k=20),
    )
    state = build_step_sampling_state(
        batch,
        sampling_info,
        RequestHistories(slot_count=1, device=torch.device("cpu")),
    )
    assert state.is_top_k_bounded == is_top_k_bounded


@pytest.mark.accelerator
@REQUIRES_CUDA
def test_sampling_state_upload_does_not_wait_for_the_decode_stream() -> None:
    device = torch.device("cuda")
    histories = RequestHistories(slot_count=4, device=device)
    batch = SimpleNamespace(
        reqs=[
            seeded_step_request("first", 123, [3, 3, 5], slot=2),
            seeded_step_request("other", None, [8], slot=0),
        ],
        req_pool_indices=torch.tensor([2, 0], device=device),
    )
    sampling = SimpleNamespace(
        temperatures=torch.ones(2, 1, device=device),
        top_ks=torch.full((2,), 20, device=device),
        top_ps=torch.ones(2, device=device),
        facts=SamplingFacts(need_top_p=True),
        sampling_seeds=None,
    )
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        first = build_step_sampling_state(batch, sampling, histories)
        batch.reqs[0].output_ids.append(7)
        batch.reqs[1] = seeded_step_request("new", None, [9], slot=0)
        second = build_step_sampling_state(batch, sampling, histories)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)

    assert first.draft.presence_mask.nonzero().tolist() == [[0, 3], [0, 5], [1, 8]]
    assert second.draft.presence_mask.nonzero().tolist() == [
        [0, 3],
        [0, 5],
        [0, 7],
        [1, 9],
    ]
    assert second.recent_tokens[0, -4:].tolist() == [3, 3, 5, 7]


def test_request_histories_track_each_slot_through_reuse() -> None:
    histories = RequestHistories(slot_count=4, device=torch.device("cpu"))

    def presence(*requests: SimpleNamespace) -> list[list[int]]:
        batch = SimpleNamespace(
            reqs=list(requests),
            req_pool_indices=torch.tensor(
                [request.kv.req_pool_idx for request in requests]
            ),
        )
        return [
            row.nonzero().flatten().tolist() for row in histories.presence_mask(batch)
        ]

    first = SimpleNamespace(
        rid="a", kv=SimpleNamespace(req_pool_idx=2), output_ids=array("q", [7, 9])
    )
    second = SimpleNamespace(
        rid="b", kv=SimpleNamespace(req_pool_idx=1), output_ids=array("q", [3])
    )
    assert presence(first, second) == [[7, 9], [3]]
    first.output_ids.extend([9, 11])
    assert presence(first) == [[7, 9, 11]]
    # A new request on a freed slot starts from an empty history.
    reused = SimpleNamespace(
        rid="c", kv=SimpleNamespace(req_pool_idx=2), output_ids=array("q", [5])
    )
    assert presence(reused, second) == [[5], [3]]
    # So does a new request that reuses a finished request's id and slot.
    same_id = SimpleNamespace(
        rid="b", kv=SimpleNamespace(req_pool_idx=1), output_ids=array("q", [4])
    )
    assert presence(same_id) == [[4]]


@pytest.mark.parametrize(
    ("top_k", "max_top_k"),
    [(TOTAL_VOCAB_SIZE, None), (TOP_K_BOUND + 1, TOP_K_BOUND + 1)],
)
def test_target_keeps_every_token_the_request_admits(
    top_k: int, max_top_k: int | None
) -> None:
    request = SimpleNamespace(
        rid="a",
        kv=SimpleNamespace(req_pool_idx=0),
        output_ids=array("q", [7]),
        sampling_params=SimpleNamespace(
            repetition_penalty=1.0, min_new_tokens=0, sampling_seed=None
        ),
    )
    batch = SimpleNamespace(reqs=[request], req_pool_indices=torch.tensor([0]))
    sampling_info = SimpleNamespace(
        temperatures=torch.tensor([[0.7]]),
        top_ks=torch.tensor([top_k]),
        top_ps=torch.tensor([1.0]),
        sampling_seeds=None,
        facts=SamplingFacts(need_top_k=max_top_k is not None, max_top_k=max_top_k),
    )
    state = build_step_sampling_state(
        batch,
        sampling_info,
        RequestHistories(slot_count=1, device=torch.device("cpu")),
    )
    logits = torch.randn(
        1, TOTAL_VOCAB_SIZE, generator=torch.Generator().manual_seed(0)
    )

    probabilities = target_probabilities(
        logits * 3,
        presence_mask=state.draft.presence_mask,
        stop_suppressed=torch.tensor([False]),
        repetition_penalties=state.draft.repetition_penalties,
        temperatures=state.draft.temperatures,
        top_ks=state.top_ks,
        top_ps=state.top_ps,
        recent_tokens=torch.full((1, COSYVOICE3_RAS_WINDOW_SIZE), EMPTY_HISTORY_TOKEN),
        is_top_k_bounded=state.is_top_k_bounded,
    )

    # With no top_k the stage samples the full softmax, tail included.
    assert int((probabilities > 0).sum()) == top_k
    expected = stage_distribution(
        logits[0] * 3,
        presence_mask=state.draft.presence_mask[0],
        stop_suppressed=False,
        repetition_penalty=1.0,
        temperature=0.7,
        top_k=top_k,
        top_p=float(state.top_ps[0]),
        recent_tokens=[],
    )
    torch.testing.assert_close(
        probabilities[0].double(), expected, atol=1e-8, rtol=1e-5
    )


def test_materialized_draft_names_the_stage_vocabulary_layout(tmp_path: Path) -> None:
    source = tmp_path / "speculators"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"weights")
    (source / "config.json").write_text(
        json.dumps(
            {
                "speculators_model_type": "dspark",
                "mask_token_id": UNIFIED_MASK_TOKEN_ID,
                "block_size": DRAFT_TOKENS_PER_STEP + 1,
                "aux_hidden_state_layer_ids": [2, 12, 21],
                "markov_rank": 256,
                "markov_head_type": "vanilla",
                "transformer_layer_config": {
                    "hidden_size": 896,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 14,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "layer_types": ["sliding_attention"] * 3,
                    "sliding_window": 2048,
                    "vocab_size": 158720,
                },
            }
        )
    )

    draft_checkpoint = materialize_draft_checkpoint(str(source), None)
    draft_dir = draft_checkpoint.name

    config = json.loads((Path(draft_dir) / "config.json").read_text())
    assert config["architectures"] == [DRAFT_ARCHITECTURE]
    assert config["model_type"] == "qwen3"
    assert config["vocab_size"] == TOTAL_VOCAB_SIZE
    assert config["dflash_config"]["target_layer_ids"] == [1, 11, 20]
    assert config["mask_token_id"] == MASK_TOKEN_ID == TOTAL_VOCAB_SIZE - 1
    assert config["block_size"] == DRAFT_TOKENS_PER_STEP
    assert config["sample_from_anchor"] is False
    assert config["layer_types"] == ["sliding_attention"] * 3
    assert os.path.realpath(Path(draft_dir) / "model.safetensors") == str(
        source / "model.safetensors"
    )


@pytest.mark.parametrize(
    ("config_key", "config_value"), [("mask_token_id", 151643), ("block_size", 16)]
)
def test_materialized_draft_refuses_another_vocabulary_or_block(
    tmp_path: Path, config_key: str, config_value: int
) -> None:
    source_config = {
        "speculators_model_type": "dspark",
        "markov_head_type": "vanilla",
        "mask_token_id": UNIFIED_MASK_TOKEN_ID,
        "block_size": DRAFT_TOKENS_PER_STEP + 1,
    }
    source_config[config_key] = config_value
    (tmp_path / "config.json").write_text(json.dumps(source_config))

    with pytest.raises(ValueError, match="vocabulary"):
        materialize_draft_checkpoint(str(tmp_path), None)


def dspark_overrides(
    **server_args_overrides: object,
) -> tuple[FunCosyVoice3EngineBuilder, dict[str, object]]:
    builder = FunCosyVoice3EngineBuilder()
    builder.device = "cuda:0"
    overrides = build_generation_batch_overrides(
        server_args_overrides=server_args_overrides,
        **builder.generation_defaults(dtype="bfloat16"),
    )
    builder.adjust_overrides(overrides)
    return builder, overrides


@pytest.fixture
def materialized_draft(monkeypatch: pytest.MonkeyPatch) -> str:
    draft_dir = "/tmp/materialized-draft"
    monkeypatch.setattr(
        dspark_draft,
        "materialize_draft_checkpoint",
        lambda draft_model_path, revision: SimpleNamespace(name=draft_dir),
    )
    return draft_dir


@pytest.mark.parametrize(
    ("server_args_overrides", "error"),
    [
        ({"speculative_algorithm": "DSPARK"}, "needs speculative_draft_model_path"),
        (
            {"speculative_algorithm": "EAGLE3", "speculative_draft_model_path": "d"},
            "supports DSPARK",
        ),
        (
            {"speculative_draft_model_path": "d", "speculative_dspark_block_size": 4},
            "tokens per step",
        ),
    ],
)
def test_engine_builder_refuses_what_the_dspark_draft_cannot_serve(
    server_args_overrides: dict[str, object], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        dspark_overrides(**server_args_overrides)


def test_dspark_draft_reserves_its_verify_windows_in_the_kv_pool_cap(
    materialized_draft: str,
) -> None:
    builder, overrides = dspark_overrides(
        speculative_draft_model_path="wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark"
    )

    assert overrides["speculative_algorithm"] == "DSPARK"
    assert overrides["speculative_draft_model_path"] == materialized_draft
    assert overrides["speculative_dspark_block_size"] == DRAFT_TOKENS_PER_STEP
    rounds = DECODE_BURST_ROUNDS if current_platform.is_cuda() else 1
    assert overrides["max_total_tokens"] == 32 * (
        builder.context_length + 2 * rounds * (DRAFT_TOKENS_PER_STEP + 1)
    )
    assert builder.infra_kwargs() == {
        "supports_speculative_decoding": True,
        "speculative_worker_class": FunCosyVoice3DSparkWorker,
        "enable_async_decode": True,
        "should_run_top_priority_stream": current_platform.is_cuda(),
    }


def test_scheduler_admits_the_default_repetition_penalty_under_dspark() -> None:
    """Every default request sets repetition_penalty, which the DSpark verify applies."""
    scheduler = object.__new__(OmniScheduler)
    scheduler.draft_worker = SimpleNamespace()
    scheduler.draft_algorithm = SpeculativeAlgorithm.DSPARK
    scheduler.model_runner = object.__new__(FunCosyVoice3ModelRunner)
    request = SimpleNamespace(
        sampling_params=SamplingParams(repetition_penalty=1.21),
        return_hidden_states=False,
    )

    with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
        assert (
            scheduler.speculative_request_error(
                request, SimpleNamespace(return_logprob=False)
            )
            is None
        )


def test_drafting_routes_only_a_mirrored_head_through_its_own_block_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGLang drafts through per-step biases, so a mirrored head draws its shaped
    block itself while every other head keeps SGLang's sampling."""
    forwarded_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        sglang_dspark_draft,
        "sample_draft_block",
        lambda **kwargs: forwarded_calls.append(
            (kwargs["markov_head"], kwargs["sharded_accept"])
        )
        or "sglang block",
    )
    monkeypatch.setattr(dspark_worker, "mirrored_draft_sampling_installed", False)
    dspark_worker.install_mirrored_draft_sampling()
    mirrored_head = dspark_draft.MirroredMarkovHead(vocab_size=6, markov_rank=2)
    drafted_tokens = torch.tensor([[3, 4]])
    shaped_logits = torch.ones(1, 2, 6)
    mirrored_head.sampling_state = SimpleNamespace(
        presence_mask=None,
        repetition_penalties=None,
        output_lengths=None,
        min_new_tokens=None,
        temperatures=None,
        greedy=None,
        seeds=None,
    )
    mirrored_head.block_sampler = lambda *args: (drafted_tokens, shaped_logits)
    other_head = SimpleNamespace()
    step_inputs = dict(
        base_logits=torch.zeros(1, 2, 6),
        anchor_tokens=torch.tensor([1]),
        draft_hidden=None,
        sampling_info=SimpleNamespace(
            temperatures=torch.tensor([0.7]), top_ks=torch.tensor([20])
        ),
        noise=None,
        device=torch.device("cpu"),
        tp_sync=None,
        greedy_draft=False,
        sharded_accept=True,
    )

    mirrored_block = sglang_dspark_draft.sample_draft_block(
        markov_head=mirrored_head, **step_inputs
    )
    other_block = sglang_dspark_draft.sample_draft_block(
        markov_head=other_head, **step_inputs
    )

    assert mirrored_block.draft_tokens is drafted_tokens
    assert mirrored_block.corrected_logits is shaped_logits
    assert mirrored_block.greedy_mask.tolist() == [False]
    assert other_block == "sglang block"
    assert forwarded_calls == [(other_head, True)]


def decode_step_worker(
    draft_model: SimpleNamespace | dspark_draft.FunCosyVoice3DSparkDraftModel,
    draft_sampler: SimpleNamespace | ExactDraftGraphSampler | None,
    device: torch.device,
) -> tuple[FunCosyVoice3DSparkWorker, SimpleNamespace]:
    """A worker reduced to its decode step, and the batch it steps."""
    worker = FunCosyVoice3DSparkWorker.__new__(FunCosyVoice3DSparkWorker)
    worker.draft_model = draft_model
    worker.request_histories = RequestHistories(slot_count=1, device=device)
    worker.exact_verify_executor = SimpleNamespace(step_state=None)
    worker._draft_sampler = (
        draft_sampler  # noqa: leading-underscore  # inherited sampler slot under test
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        return_logprob=False,
        reqs=[],
        sampling_info=SamplingBatchInfo(vocab_size=TOTAL_VOCAB_SIZE),
    )
    return worker, batch


def test_worker_restages_every_step_a_captured_graph_can_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consecutive decodes reused stale history when sampling tensor identities matched."""
    staged_states: list[int] = []
    sampler = SimpleNamespace(max_bs=2, stage_step_state=staged_states.append)
    worker, batch = decode_step_worker(
        SimpleNamespace(markov_head=SimpleNamespace(sampling_state=None)),
        sampler,
        torch.device("cpu"),
    )
    state_builder = Mock()
    monkeypatch.setattr(dspark_worker, "build_step_sampling_state", state_builder)
    monkeypatch.setattr(
        dspark_worker.DSparkWorkerV2, "forward_batch_generation", Mock()
    )

    for output_length, request_count in ((7, 1), (14, 2), (21, 3), (0, 2)):
        state_builder.return_value = SimpleNamespace(draft=output_length)
        batch.reqs = [None] * request_count
        worker.forward_batch_generation(batch)
        assert worker.exact_verify_executor.step_state is state_builder.return_value

    assert staged_states == [7, 14, 0]


def test_the_inherited_verify_leaves_the_output_penalties_to_the_exact_accept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact accept applies the output penalties, and a verify that did too would count them twice."""
    worker, batch = decode_step_worker(
        SimpleNamespace(markov_head=SimpleNamespace(sampling_state=None)),
        None,
        torch.device("cpu"),
    )
    batch.sampling_info.penalties = SimpleNamespace()
    batch.sampling_info.facts = SamplingFacts(need_top_k=True, penalties=True)
    monkeypatch.setattr(
        dspark_worker,
        "build_step_sampling_state",
        lambda *args: SimpleNamespace(draft=None),
    )

    def inherited_step(
        self: FunCosyVoice3DSparkWorker,
        batch: SimpleNamespace,
        on_publish: None,
        *,
        pp_proxy_tensors: None,
    ) -> SamplingBatchInfo:
        return batch.sampling_info

    monkeypatch.setattr(
        dspark_worker.DSparkWorkerV2, "forward_batch_generation", inherited_step
    )

    verified = worker.forward_batch_generation(batch)

    assert verified.penalties is None
    assert not verified.facts.edits_logits
    assert verified.facts.need_top_k


def exact_draft_sampler(
    graph_rows: int,
) -> tuple[dspark_draft.FunCosyVoice3DSparkDraftModel, ExactDraftGraphSampler]:
    model = dspark_draft.FunCosyVoice3DSparkDraftModel.__new__(
        dspark_draft.FunCosyVoice3DSparkDraftModel
    )
    torch.nn.Module.__init__(model)
    model.sample_from_anchor = False
    model.confidence_head = None
    model.lm_head = torch.nn.Linear(
        32, TOTAL_VOCAB_SIZE, bias=False, device="cuda", dtype=torch.bfloat16
    )
    model.markov_head = MirroredMarkovHead(
        vocab_size=TOTAL_VOCAB_SIZE, markov_rank=8
    ).to("cuda", torch.bfloat16)
    model.register_buffer(
        "unreachable_logits", torch.zeros(TOTAL_VOCAB_SIZE, device="cuda")
    )
    with get_context().override_server_args():
        sampling_params_table = SamplingParamsTable(graph_rows, torch.device("cuda"))
    sampler = ExactDraftGraphSampler(
        draft_model=model,
        gamma=7,
        max_batch_size=graph_rows,
        device=torch.device("cuda"),
        draft_noise=sglang_dspark_draft.DraftNoise(
            key=0, offset=torch.zeros((), device="cuda", dtype=torch.int64)
        ),
        tp_sync=SpecTpSync(SimpleNamespace(world_size=1)),
        sampling_params_table=sampling_params_table,
    )
    model.markov_head.block_sampler = sampler.compiled_sampler
    return model, sampler


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.parametrize("seed", [1234, None])
def test_single_decode_reuses_only_the_same_request(
    monkeypatch: pytest.MonkeyPatch, seed: int | None
) -> None:
    device = torch.device("cuda")
    model, sampler = exact_draft_sampler(graph_rows=2)
    worker, batch = decode_step_worker(model, sampler, device)
    worker.request_histories = RequestHistories(slot_count=2, device=device)
    monkeypatch.setattr(
        dspark_worker.DSparkWorkerV2, "forward_batch_generation", Mock()
    )
    first = seeded_step_request("a", seed, [4], slot=0)
    other = seeded_step_request("b", seed, [9, 8], slot=1)
    reused = seeded_step_request("a", seed, [7, 7], slot=0)
    for requests in ([first], [first, other], [first], [reused]):
        count = len(requests)
        batch.reqs = requests
        batch.req_pool_indices = torch.arange(count, device=device)
        sampling = batch.sampling_info
        sampling.temperatures = torch.full((count, 1), 0.8, device=device)
        sampling.top_ks = torch.full((count,), 20, dtype=torch.int32, device=device)
        sampling.top_ps = torch.ones(count, device=device)
        sampling.facts = SamplingFacts(need_top_p=True, need_top_k=True, max_top_k=20)
        sampling.sampling_seeds = None
        for tokens in ([], [1, 2, 1], list(range(10, 18)), [12], list(range(20, 34))):
            requests[0].output_ids.extend(tokens)
            expected = build_step_sampling_state(
                batch, sampling, RequestHistories(slot_count=2, device=device)
            )
            random_state = torch.cuda.get_rng_state()
            previous = worker.exact_verify_executor.step_state
            worker.forward_batch_generation(batch)
            actual = worker.exact_verify_executor.step_state
            if count == 1 and 0 < len(tokens) <= COSYVOICE3_RAS_WINDOW_SIZE:
                assert actual is previous
            else:
                assert actual is not previous
            assert torch.equal(actual.recent_tokens, expected.recent_tokens)
            for field in (
                "presence_mask",
                "output_lengths",
                "repetition_penalties",
                "min_new_tokens",
                "temperatures",
                "greedy",
            ):
                value = getattr(expected.draft, field)
                assert torch.equal(getattr(actual.draft, field), value)
                assert torch.equal(getattr(sampler, field)[:count], value)
            torch.cuda.set_rng_state(random_state)
            noise = torch.empty_like(sampler.exponential_noise[:count])
            dspark_draft.fill_draft_block_noise(noise, expected.draft)
            assert torch.equal(noise, sampler.exponential_noise[:count])


@pytest.mark.accelerator
@REQUIRES_CUDA
def test_a_draft_step_with_gradients_on_stages_logits_without_the_grad_flag() -> None:
    """Staged draft logits that require grad make the compiled exact verify recompile at the first served batch."""
    _, sampler = exact_draft_sampler(graph_rows=2)

    sampler(
        torch.randn(2 * 8, 32, device="cuda", dtype=torch.bfloat16),
        torch.randint(0, VOCAB_SIZE, (2 * 8,), device="cuda"),
        torch.arange(2, device="cuda"),
    )

    assert not sampler.step_logits.requires_grad


@pytest.mark.accelerator
@REQUIRES_CUDA
@pytest.mark.parametrize("graph_rows", [1, 4])
@pytest.mark.parametrize("seeded", [False, True])
def test_exact_draft_graph_refreshes_history_and_noise(
    graph_rows: int,
    seeded: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graph replay must use current histories after shrink, growth, and slot reuse."""
    torch.manual_seed(817)
    model, sampler = exact_draft_sampler(graph_rows)
    worker, batch = decode_step_worker(model, sampler, torch.device("cuda"))
    state_builder = Mock()
    monkeypatch.setattr(dspark_worker, "build_step_sampling_state", state_builder)

    def run_draft_step(
        batch: ScheduleBatch,
        on_publish: None,
        *,
        pp_proxy_tensors: PPProxyTensors | None,
    ) -> None:
        graph.replay()

    monkeypatch.setattr(
        dspark_worker.DSparkWorkerV2,
        "forward_batch_generation",
        Mock(side_effect=run_draft_step),
    )
    with torch.inference_mode():
        hidden_states = torch.randn(
            graph_rows * 8, 32, device="cuda", dtype=torch.bfloat16
        )
        input_tokens = torch.randint(0, VOCAB_SIZE, (graph_rows * 8,), device="cuda")
        slots = torch.arange(graph_rows, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                sampler(hidden_states, input_tokens, slots)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            sampler(hidden_states, input_tokens, slots)
        for step, request_count in enumerate(
            (graph_rows, graph_rows, max(1, graph_rows - 1), graph_rows, graph_rows)
        ):
            state = DraftSamplingState(
                presence_mask=torch.rand(request_count, TOTAL_VOCAB_SIZE, device="cuda")
                < 0.2,
                repetition_penalties=torch.full((request_count,), 1.2, device="cuda"),
                output_lengths=torch.full(
                    (request_count,), (step % 3) * 7, device="cuda", dtype=torch.long
                ),
                min_new_tokens=torch.full(
                    (request_count,), 12, device="cuda", dtype=torch.long
                ),
                temperatures=torch.full((request_count,), 0.8, device="cuda"),
                greedy=torch.arange(request_count, device="cuda") % 3 == step % 3,
                seeds=(
                    torch.arange(request_count, device="cuda") + 19 if seeded else None
                ),
            )
            state_builder.return_value = SimpleNamespace(draft=state)
            batch.reqs = [SimpleNamespace(output_ids=[]) for _ in range(request_count)]
            hidden_states.normal_()
            input_tokens.random_(0, VOCAB_SIZE)
            random_state = torch.cuda.get_rng_state()
            worker.forward_batch_generation(batch)
            actual_tokens = (
                sampler.out[: request_count * 7].view(request_count, 7).clone()
            )
            actual_logits = sampler.step_logits[:request_count].clone()
            base_logits, _ = model.compute_base_logits(
                hidden_states.view(graph_rows, 8, 32)[:request_count, 1:].reshape(
                    -1, 32
                )
            )
            torch.cuda.set_rng_state(random_state)
            expected_tokens, expected_logits = model.markov_head.draw_block(
                base_logits.view(request_count, 7, TOTAL_VOCAB_SIZE),
                input_tokens.view(graph_rows, 8)[:request_count, 0],
            )
            torch.testing.assert_close(actual_tokens, expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(
                actual_logits, expected_logits, rtol=1e-5, atol=1e-5
            )
