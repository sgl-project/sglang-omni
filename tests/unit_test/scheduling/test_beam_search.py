# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import math
from threading import RLock
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.beam_search import batch_tail
from sglang.srt.beam_search.beam_group import BeamResult
from sglang.srt.beam_search.fork import collect_orphan_slots
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.managers import scheduler as upstream_scheduler
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components import prefill_admission
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LogitsProcessorList,
    SuppressTokensAtBeginLogitsProcessor,
    WhisperTimeStampLogitsProcessor,
)

from sglang_omni.models.whisper_asr.beam_rules import WhisperBeamLogitRules
from sglang_omni.scheduling import beam_search
from sglang_omni.scheduling.beam_host_copy import HostCopyQueue
from sglang_omni.scheduling.beam_search import (
    BeamRepetitionPenalty,
    OmniBeamCoordinator,
    OmniBeamGroup,
    append_encoder_beam_tail,
    beam_hypotheses,
    capture_beam_logits,
    select_beam_candidates,
    select_final_beam_candidates,
    strip_encoder_beam_tail,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.state_slot_admission import (
    StateSlotPrefillAdder,
    StateSlotSessionPrefillAdder,
)
from sglang_omni.scheduling.types import BeamLogitRules, BeamSearchSettings
from sglang_omni.serve.openai_errors import generation_error_status_code
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig

EOS_TOKEN_ID = 3
PROMPT = [5, 7, 9]
NO_TIMESTAMPS_TOKEN_ID = 5
TIMESTAMP_BEGIN_ID = NO_TIMESTAMPS_TOKEN_ID + 1
# Hugging Face fills N-best slots that no hypothesis reached with entries scored near -1e9.
HUGGING_FACE_UNREACHED_SCORE = -1e8


def make_coordinator(
    *,
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.NONE,
    req_to_token_pool: SimpleNamespace | None = None,
    supports_mamba: bool = False,
) -> OmniBeamCoordinator:
    return OmniBeamCoordinator(
        model_config=DenseModelConfig(vocab_size=16),
        spec_algorithm=spec_algorithm,
        dllm_enabled=False,
        max_req_len=64,
        req_to_token_pool=req_to_token_pool
        or SimpleNamespace(size=8, device=torch.device("cpu")),
        token_to_kv_pool_allocator=None,
        tree_cache=SimpleNamespace(
            supports_swa=lambda: False, supports_mamba=lambda: supports_mamba
        ),
        future_map=None,
    )


def make_mamba_pool(
    *, available_state_slots: int, capacity: int | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        size=8,
        device=torch.device("cpu"),
        holds_state_slots=True,
        state_sub_pool="mamba",
        state=SimpleNamespace(
            slots=SimpleNamespace(
                size=capacity if capacity is not None else available_state_slots,
                available_size=lambda: available_state_slots,
            )
        ),
    )


def make_model(seed: int) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=16,
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=0,
        eos_token_id=EOS_TOKEN_ID,
        pad_token_id=EOS_TOKEN_ID,
    )
    model = GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        # Peaked, position-dependent distributions with a likely EOS exercise both early stopping and the length limit.
        model.transformer.wte.weight.normal_(0.0, 0.4)
        model.transformer.wpe.weight.normal_(0.0, 1.0)
        model.transformer.wte.weight[EOS_TOKEN_ID] *= 2.0
    return model


def run_beam_search(
    model: GPT2LMHeadModel,
    *,
    beam_width: int,
    max_new_tokens: int,
    logit_rules: BeamLogitRules | None = None,
    length_penalty: float = 1.0,
    early_stopping: bool | str = False,
    repetition_penalty: float = 1.0,
    lookahead: bool = False,
) -> tuple[OmniBeamGroup, list[BeamResult]]:
    """lookahead commits each step after the next one launched, as the async lookahead does, so the step a commit finishes on is followed by one more selection."""
    coordinator = make_coordinator()
    group = OmniBeamGroup(
        beam_width=beam_width,
        stop_token_ids=[EOS_TOKEN_ID],
        max_new_tokens=max_new_tokens,
        diversity_rate=0.0,
        logit_rules=logit_rules,
        device=torch.device("cpu"),
        host_copies=coordinator.host_copies,
        length_penalty=length_penalty,
        early_stopping=early_stopping,
        repetition_penalty=(
            BeamRepetitionPenalty(repetition_penalty, PROMPT, torch.device("cpu"))
            if repetition_penalty != 1.0
            else None
        ),
    )
    frontier = [list(PROMPT)]
    tick = 0
    is_finished = False
    while not is_finished:
        with torch.no_grad():
            logits = model(torch.tensor(frontier)).logits[:, -1, :]
        next_token_ids, parent_indices = coordinator.select_group_step(
            group, logits, tick
        )
        if not lookahead:
            is_finished = group.commit_pending()
        elif tick > 0:
            is_finished = group.commit_pending(tick - 1)
        else:
            pass
        if parent_indices is not None:
            frontier = [
                frontier[parent] + [token_id]
                for parent, token_id in zip(
                    parent_indices.tolist(), next_token_ids.tolist()
                )
            ]
        else:
            pass
        tick += 1
    results = group.finalize()
    group.final_results = results
    return group, results


def hugging_face_n_best(
    model: GPT2LMHeadModel,
    *,
    beam_width: int,
    max_new_tokens: int,
    logits_processor: LogitsProcessorList | None = None,
    length_penalty: float = 1.0,
    early_stopping: bool | str = False,
    repetition_penalty: float = 1.0,
) -> list[tuple[list[int], float]]:
    input_ids = torch.tensor([PROMPT])
    output = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        num_beams=beam_width,
        num_return_sequences=beam_width,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        early_stopping=early_stopping,
        length_penalty=length_penalty,
        repetition_penalty=repetition_penalty,
        output_scores=True,
        return_dict_in_generate=True,
        use_cache=False,
        logits_processor=logits_processor,
    )
    hypotheses = []
    for sequence, score in zip(
        output.sequences.tolist(), output.sequences_scores.tolist()
    ):
        generated = sequence[len(PROMPT) :]
        if EOS_TOKEN_ID in generated:
            generated = generated[: generated.index(EOS_TOKEN_ID) + 1]
        else:
            pass
        hypotheses.append((generated, score))
    return hypotheses


def sequence_token_logprobs(
    model: GPT2LMHeadModel,
    generated_tokens: list[int],
    *,
    repetition_penalty: float = 1.0,
) -> list[float]:
    sequence = list(PROMPT) + generated_tokens
    with torch.no_grad():
        logits = model(torch.tensor([sequence[:-1]])).logits[0]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
    first_generated_position = len(PROMPT) - 1
    seen = set(PROMPT)
    expected: list[float] = []
    for step_index, token_id in enumerate(generated_tokens):
        step_logprob = float(logprobs[first_generated_position + step_index, token_id])
        if repetition_penalty != 1.0 and token_id in seen:
            step_logprob = (
                step_logprob * repetition_penalty
                if step_logprob < 0.0
                else step_logprob / repetition_penalty
            )
        else:
            pass
        expected.append(step_logprob)
        seen.add(token_id)
    return expected


def test_beam_search_matches_hugging_face_generate() -> None:
    """The N-best, its order, its per-token log-probs and its length-normalized scores equal Hugging Face generate(num_beams=k, num_return_sequences=k)."""
    stopped_early = 0
    hit_length_limit = 0
    for seed, beam_width, max_new_tokens in itertools.product(range(6), (2, 4), (5, 9)):
        model = make_model(seed)
        group, results = run_beam_search(
            model, beam_width=beam_width, max_new_tokens=max_new_tokens
        )
        hypotheses = beam_hypotheses(group)
        expected = hugging_face_n_best(
            model, beam_width=beam_width, max_new_tokens=max_new_tokens
        )
        case = f"seed={seed} beam_width={beam_width} max_new_tokens={max_new_tokens}"
        assert [result.tokens for result in results] == [
            tokens for tokens, _ in expected
        ], case
        assert [result.beam_score for result in results] == pytest.approx(
            [score for _, score in expected], abs=1e-5
        ), case
        assert len(hypotheses) == len(results), case
        for hypothesis in hypotheses:
            expected_token_logprobs = sequence_token_logprobs(
                model, hypothesis.token_ids
            )
            assert len(hypothesis.token_logprobs) == len(hypothesis.token_ids), case
            assert hypothesis.token_logprobs == pytest.approx(
                expected_token_logprobs, abs=1e-5
            ), case
            assert sum(hypothesis.token_logprobs) == pytest.approx(
                hypothesis.cumulative_logprob, abs=1e-5
            ), case
        if group.num_committed < max_new_tokens:
            stopped_early += 1
        else:
            hit_length_limit += 1
    assert stopped_early > 0 and hit_length_limit > 0


@pytest.mark.parametrize(
    "length_penalty,early_stopping",
    [
        # TensorRT-LLM's defaults: early_stopping 1 and length_penalty 0, the raw cumulative log-prob.
        (0.0, True),
        (0.0, False),
        (0.0, "never"),
        (1.0, True),
        (1.0, "never"),
        (2.0, False),
        (2.0, "never"),
        (-1.0, "never"),
    ],
)
def test_length_penalty_and_early_stopping_match_hugging_face_generate(
    length_penalty: float, early_stopping: bool | str
) -> None:
    """With a length penalty and early_stopping set, the N-best, its order and its scores equal Hugging Face generate with the same two settings."""
    changed = 0
    for seed, beam_width, max_new_tokens in itertools.product(range(6), (2, 4), (5, 9)):
        model = make_model(seed)
        _, results = run_beam_search(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
        )
        expected = hugging_face_n_best(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
        )
        case = f"seed={seed} beam_width={beam_width} max_new_tokens={max_new_tokens}"
        assert [result.tokens for result in results] == [
            tokens for tokens, _ in expected
        ], case
        # A negative length penalty multiplies the cumulative log-prob by the length, so the float32 error grows with it.
        assert [result.beam_score for result in results] == pytest.approx(
            [score for _, score in expected], rel=1e-6, abs=1e-5
        ), case
        _, default_results = run_beam_search(
            model, beam_width=beam_width, max_new_tokens=max_new_tokens
        )
        changed += [result.tokens for result in results] != [
            result.tokens for result in default_results
        ]
    assert changed > 0


@pytest.mark.parametrize("repetition_penalty", [1.3, 2.0])
def test_repetition_penalty_matches_hugging_face_generate(
    repetition_penalty: float,
) -> None:
    """With a repetition penalty the N-best, its order and its scores equal Hugging Face generate's with the same penalty, which beam search applies to log-probs and counts the prompt."""
    changed = 0
    for seed, beam_width, max_new_tokens in itertools.product(range(6), (2, 4), (5, 9)):
        model = make_model(seed)
        group, results = run_beam_search(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
        )
        hypotheses = beam_hypotheses(group)
        expected = hugging_face_n_best(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
        )
        case = f"seed={seed} beam_width={beam_width} max_new_tokens={max_new_tokens}"
        assert [result.tokens for result in results] == [
            tokens for tokens, _ in expected
        ], case
        assert [result.beam_score for result in results] == pytest.approx(
            [score for _, score in expected], abs=1e-5
        ), case
        assert len(hypotheses) == len(results), case
        for hypothesis in hypotheses:
            assert hypothesis.token_logprobs == pytest.approx(
                sequence_token_logprobs(
                    model,
                    hypothesis.token_ids,
                    repetition_penalty=repetition_penalty,
                ),
                abs=1e-5,
            ), case
            assert sum(hypothesis.token_logprobs) == pytest.approx(
                hypothesis.cumulative_logprob, abs=1e-5
            ), case
        _, unpenalized = run_beam_search(
            model, beam_width=beam_width, max_new_tokens=max_new_tokens
        )
        changed += [result.tokens for result in results] != [
            result.tokens for result in unpenalized
        ]
    assert changed > 0


@pytest.mark.parametrize(
    "length_penalty,early_stopping,repetition_penalty",
    [(1.0, False, 1.0), (0.0, True, 1.0), (2.0, "never", 1.3)],
)
def test_committing_each_step_after_the_next_one_launched_keeps_the_n_best(
    length_penalty: float, early_stopping: bool | str, repetition_penalty: float
) -> None:
    """Under the async lookahead a step commits after the next one launched, and a group that a commit finishes has run one more selection; the N-best, its order and its scores equal the synchronous order's."""
    for seed, beam_width, max_new_tokens in itertools.product(range(6), (2, 4), (5, 9)):
        model = make_model(seed)
        expected_group, expected = run_beam_search(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            repetition_penalty=repetition_penalty,
        )
        group, results = run_beam_search(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            length_penalty=length_penalty,
            early_stopping=early_stopping,
            repetition_penalty=repetition_penalty,
            lookahead=True,
        )
        case = f"seed={seed} beam_width={beam_width} max_new_tokens={max_new_tokens}"
        assert results == expected, case
        assert beam_hypotheses(group) == beam_hypotheses(expected_group), case


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="needs a CUDA device"
                ),
            ],
        ),
    ],
)
def test_a_staged_host_copy_reads_the_values_it_was_staged_with(device: str) -> None:
    """A step commits after the next one launched; its copy keeps the values from when it was staged, integers exactly though they share a float64 buffer with floats."""
    queue = HostCopyQueue()
    num_survivors = torch.tensor(2, device=device)
    token_ids = torch.tensor([2**53 - 1, 7], device=device)
    cumulative_logprobs = torch.tensor([-0.1, -math.inf], device=device)
    expected = [[2], [2**53 - 1, 7], cumulative_logprobs.tolist()]

    staged = queue.stage(num_survivors, token_ids, cumulative_logprobs)
    token_ids.fill_(0)
    cumulative_logprobs.fill_(0.0)

    assert queue.read(staged) == expected


@pytest.mark.parametrize("max_new_tokens", [1, 6])
def test_masked_candidates_never_become_hypotheses(max_new_tokens: int) -> None:
    """With max_initial_timestamp_index=0 the timestamp rules allow one first token for five beams; the N-best held masked tokens scored -inf.

    Past the masked step the N-best equals Hugging Face's, without the placeholders Hugging Face fills unreached slots with.
    """
    config = SimpleNamespace(
        eos_token_id=EOS_TOKEN_ID,
        bos_token_id=0,
        no_timestamps_token_id=NO_TIMESTAMPS_TOKEN_ID,
        max_initial_timestamp_index=0,
    )
    for seed in range(3):
        model = make_model(seed)
        rules = WhisperBeamLogitRules(
            suppress_token_ids=[],
            begin_suppress_token_ids=[EOS_TOKEN_ID],
            timestamp_params={
                "segment_timestamps": True,
                "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
                "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
                "eos_token_id": EOS_TOKEN_ID,
                "max_initial_timestamp_index": 0,
                "__req__": SimpleNamespace(output_ids=[]),
            },
        )
        group, results = run_beam_search(
            model, beam_width=5, max_new_tokens=max_new_tokens, logit_rules=rules
        )
        hypotheses = beam_hypotheses(group)
        expected = [
            (tokens, score)
            for tokens, score in hugging_face_n_best(
                model,
                beam_width=5,
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList(
                    [
                        SuppressTokensAtBeginLogitsProcessor(
                            [EOS_TOKEN_ID], begin_index=len(PROMPT)
                        ),
                        WhisperTimeStampLogitsProcessor(
                            config, begin_index=len(PROMPT)
                        ),
                    ]
                ),
            )
            if score > HUGGING_FACE_UNREACHED_SCORE
        ]

        assert [result.tokens for result in results] == [
            tokens for tokens, _ in expected
        ], seed
        assert [result.beam_score for result in results] == pytest.approx(
            [score for _, score in expected], abs=1e-5
        ), seed
        for hypothesis in hypotheses:
            assert hypothesis.token_logprobs == pytest.approx(
                sequence_token_logprobs(model, hypothesis.token_ids), abs=1e-5
            ), seed


@pytest.mark.parametrize("repetition_penalty", [1.3, 2.0])
def test_timestamp_rules_see_the_penalized_scores(repetition_penalty: float) -> None:
    """With timestamps and a repetition penalty the N-best equals Hugging Face generate's, which penalizes the log-probs before the suppress and timestamp rules run, so the rule that forces a timestamp compares penalized scores."""
    config = SimpleNamespace(
        eos_token_id=EOS_TOKEN_ID,
        bos_token_id=0,
        no_timestamps_token_id=NO_TIMESTAMPS_TOKEN_ID,
        max_initial_timestamp_index=None,
    )
    for seed, beam_width, max_new_tokens in itertools.product(range(6), (2, 4), (5, 9)):
        model = make_model(seed)
        rules = WhisperBeamLogitRules(
            suppress_token_ids=[],
            begin_suppress_token_ids=[EOS_TOKEN_ID],
            timestamp_params={
                "segment_timestamps": True,
                "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
                "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
                "eos_token_id": EOS_TOKEN_ID,
                "max_initial_timestamp_index": None,
                "__req__": SimpleNamespace(output_ids=[]),
            },
        )
        _, results = run_beam_search(
            model,
            beam_width=beam_width,
            max_new_tokens=max_new_tokens,
            logit_rules=rules,
            repetition_penalty=repetition_penalty,
        )
        expected = [
            (tokens, score)
            for tokens, score in hugging_face_n_best(
                model,
                beam_width=beam_width,
                max_new_tokens=max_new_tokens,
                logits_processor=LogitsProcessorList(
                    [
                        SuppressTokensAtBeginLogitsProcessor(
                            [EOS_TOKEN_ID], begin_index=len(PROMPT)
                        ),
                        WhisperTimeStampLogitsProcessor(
                            config, begin_index=len(PROMPT)
                        ),
                    ]
                ),
                repetition_penalty=repetition_penalty,
            )
            if score > HUGGING_FACE_UNREACHED_SCORE
        ]
        case = f"seed={seed} beam_width={beam_width} max_new_tokens={max_new_tokens}"
        assert [result.tokens for result in results] == [
            tokens for tokens, _ in expected
        ], case
        assert [result.beam_score for result in results] == pytest.approx(
            [score for _, score in expected], abs=1e-5
        ), case


def test_diversity_rate_ranks_by_parent_beam_index_and_returns_raw_logprobs() -> None:
    """Diversity ranks a candidate by its parent beam's index; a bonus by rank within the parent picked other survivors. Step and cumulative log-probs stay raw."""
    candidate_logprobs = torch.tensor(
        [[-0.10, -0.20, -3.0, -4.0], [-0.15, -0.25, -3.0, -4.0]]
    )
    candidate_token_ids = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])
    stop_token_ids = torch.tensor([EOS_TOKEN_ID])
    without_bonus = select_beam_candidates(
        torch.zeros(2),
        candidate_logprobs,
        candidate_token_ids,
        stop_token_ids,
        beam_width=2,
        diversity_rate=0.0,
    )
    with_bonus = select_beam_candidates(
        torch.zeros(2),
        candidate_logprobs,
        candidate_token_ids,
        stop_token_ids,
        beam_width=2,
        diversity_rate=0.2,
    )

    by_rank = select_beam_candidates(
        torch.zeros(2),
        candidate_logprobs,
        candidate_token_ids,
        stop_token_ids,
        beam_width=2,
        diversity_rate=0.2,
        diversity_mode="rank",
    )

    assert without_bonus.next_tokens.tolist() == [10, 20]
    assert with_bonus.next_tokens.tolist() == [20, 21]
    assert with_bonus.parent_idx.tolist() == [1, 1]
    assert with_bonus.new_cum_logprobs.tolist() == pytest.approx([-0.15, -0.25])
    assert with_bonus.next_token_logprobs.tolist() == pytest.approx([-0.15, -0.25])
    # diversity_mode "rank" keeps the rule #4331 gave, rate * (rank within parent % beam_width).
    assert by_rank.next_tokens.tolist() == [11, 21]
    assert by_rank.parent_idx.tolist() == [0, 1]
    assert by_rank.new_cum_logprobs.tolist() == pytest.approx([-0.20, -0.25])
    assert by_rank.next_token_logprobs.tolist() == pytest.approx([-0.20, -0.25])


def test_final_step_ranks_by_the_requested_diversity_mode() -> None:
    """The step that reaches max_new_tokens ranks with the same bonus as every other step."""
    candidate_logprobs = torch.tensor(
        [[-0.10, -0.20, -3.0, -4.0], [-0.15, -0.25, -3.0, -4.0]]
    )
    candidate_token_ids = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])

    def final(mode: str) -> list[int]:
        return select_final_beam_candidates(
            torch.zeros(2),
            candidate_logprobs,
            candidate_token_ids,
            beam_width=2,
            diversity_rate=0.2,
            diversity_mode=mode,
        ).tokens.tolist()

    assert final("parent") == [20, 21]
    assert final("rank") == [11, 21]


def test_step_token_logprobs_preserve_confident_tokens_at_deep_cumulative_logprob() -> (
    None
):
    """Confident tokens at large negative cumulative log-probs keep full float32 precision instead of cancelling to zero."""
    group = OmniBeamGroup(
        beam_width=2,
        stop_token_ids=[EOS_TOKEN_ID],
        max_new_tokens=2,
        diversity_rate=0.0,
        logit_rules=None,
        device=torch.device("cpu"),
        host_copies=HostCopyQueue(),
    )
    step_one = select_beam_candidates(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([[-180.0, -185.0, -190.0, -195.0]], dtype=torch.float32),
        torch.tensor([[10, 11, 12, 13]]),
        group.stop_token_ids,
        beam_width=2,
        diversity_rate=0.0,
    )
    group.advance_frontier(step_one, tick=0)
    group.commit_pending()

    confident_logprob = -4e-6
    step_two = beam_search.select_final_beam_candidates(
        group.frontier_cum_logprobs,
        torch.tensor(
            [[confident_logprob, -1.0, -2.0, -3.0], [-0.5, -1.5, -2.5, -3.5]],
            dtype=torch.float32,
        ),
        torch.tensor([[EOS_TOKEN_ID, 12, 13, 14], [EOS_TOKEN_ID, 12, 13, 14]]),
        beam_width=2,
        diversity_rate=0.0,
    )
    group.advance_final_frontier(step_two, tick=1)
    group.commit_pending()
    group.final_results = group.finalize()

    hypotheses = beam_hypotheses(group)
    assert hypotheses[0].token_ids == [10, EOS_TOKEN_ID]
    assert hypotheses[0].token_logprobs[1] == pytest.approx(confident_logprob, rel=1e-6)

    # Aborted groups set final_results to an empty list without clearing completed.
    group.final_results = []
    assert beam_hypotheses(group) == []


def test_only_stops_in_the_top_beam_width_ranks_finish() -> None:
    """A stop ranked past beam_width does not finish, even with fewer than beam_width survivors ahead of it."""
    selection = select_beam_candidates(
        torch.zeros(2),
        torch.tensor([[-0.10, -0.12, -2.0, -2.1], [-0.13, -0.30, -2.2, -2.3]]),
        torch.tensor([[EOS_TOKEN_ID, 5, 8, 9], [EOS_TOKEN_ID, 6, 10, 11]]),
        torch.tensor([EOS_TOKEN_ID]),
        beam_width=2,
        diversity_rate=0.0,
    )

    assert int(selection.num_finished) == 1
    assert selection.fin_parent_idx[:1].tolist() == [0]
    assert selection.next_tokens.tolist() == [5, 6]


def test_repetition_penalty_scales_tokens_already_in_each_beam() -> None:
    """As TensorRT-LLM's penalty kernel: a token in the row's sequence, decoder prompt included, has a negative value multiplied and a positive one divided."""
    penalty = BeamRepetitionPenalty(2.0, [1, 2], torch.device("cpu"))
    leader_logits = torch.tensor([[4.0, -4.0, 4.0, 1.0, -1.0, 0.0]])

    penalty.apply(leader_logits)

    assert leader_logits.tolist() == [[4.0, -8.0, 2.0, 1.0, -1.0, 0.0]]

    # Two beams from the leader: beam 0 adds token 3, beam 1 token 4.
    penalty.advance(torch.tensor([0, 0]), torch.tensor([3, 4]))
    logits = torch.tensor([[1.0, 1.0, 1.0, 1.0, -1.0, 1.0]] * 2)
    penalty.apply(logits)

    assert logits.tolist() == [
        [1.0, 0.5, 0.5, 0.5, -1.0, 1.0],
        [1.0, 0.5, 0.5, 1.0, -2.0, 1.0],
    ]

    # Beam 0 of the next step continues the old beam 1, so it inherits token 4 and adds token 5.
    penalty.advance(torch.tensor([1, 0]), torch.tensor([5, 0]))
    logits = torch.ones(2, 6)
    penalty.apply(logits)

    assert logits.tolist() == [
        [1.0, 0.5, 0.5, 1.0, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
    ]


def test_beam_candidates_are_scored_after_the_repetition_penalty() -> None:
    """The penalty multiplies the log-probs of tokens already in the sequence and leaves the others unrenormalized, as TensorRT-LLM's beam search and Hugging Face do."""
    # Token 4 leads before the penalty and falls behind token 0 after it.
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0, 2.4, 0.0, 0.2, 0.1] + [0.0] * 8])
    group = OmniBeamGroup(
        beam_width=2,
        stop_token_ids=[EOS_TOKEN_ID],
        max_new_tokens=4,
        diversity_rate=0.0,
        logit_rules=None,
        device=torch.device("cpu"),
        host_copies=HostCopyQueue(),
        repetition_penalty=BeamRepetitionPenalty(1.5, [4, 3], torch.device("cpu")),
    )

    values, token_ids = OmniBeamCoordinator.candidate_logprobs(group, logits)

    penalized = logits.log_softmax(dim=-1)
    penalized[0, 4] *= 1.5
    penalized[0, 3] *= 1.5
    expected = penalized.topk(4, dim=-1)
    assert token_ids.tolist() == expected.indices.tolist() == [[0, 4, 1, 2]]
    assert values[0].tolist() == pytest.approx(expected.values[0].tolist())


def test_member_rows_take_their_leaders_encoder_length() -> None:
    """Decode allocation adds encoder_lens to seq_lens row by row, so member rows need their leader's encoder length."""
    group = SimpleNamespace(
        member_rows=torch.tensor([10, 11, 12]),
        member_rows_cpu=torch.tensor([10, 11, 12]),
        retired=False,
        num_member_rows=3,
    )
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(beam_group=None), SimpleNamespace(beam_group=group)],
        beam_tail=None,
        device=torch.device("cpu"),
        model_config=SimpleNamespace(is_encoder_decoder=True),
        req_pool_indices=torch.tensor([1, 2]),
        req_pool_indices_cpu=torch.tensor([1, 2]),
        seq_lens=torch.tensor([5, 7]),
        seq_lens_cpu=torch.tensor([5, 7]),
        orig_seq_lens=torch.tensor([5, 7]),
        seq_lens_sum=12,
        input_ids=None,
        out_cache_loc=None,
        encoder_lens=torch.tensor([1500, 1499]),
        encoder_lens_cpu=[1500, 1499],
    )

    append_encoder_beam_tail(batch)

    assert batch.encoder_lens.tolist() == [1500, 1499, 1499, 1499, 1499]
    assert batch.encoder_lens_cpu == [1500, 1499, 1499, 1499, 1499]
    assert batch.encoder_lens.shape == batch.seq_lens.shape

    strip_encoder_beam_tail(batch)

    assert batch.encoder_lens.tolist() == [1500, 1499]
    assert batch.encoder_lens_cpu == [1500, 1499]
    assert batch.req_pool_indices.tolist() == [1, 2]


def test_member_rows_are_appended_as_sglang_appends_them() -> None:
    """One gather per tensor builds the rows, lengths and tail entries of SGLang's append_beam_tail, skipping retired and unspawned groups."""

    def make_batch() -> SimpleNamespace:
        groups = [
            SimpleNamespace(
                member_rows=torch.tensor(member_rows),
                member_rows_cpu=torch.tensor(member_rows),
                retired=retired,
                num_member_rows=len(member_rows),
            )
            for member_rows, retired in (
                ([10, 11], False),
                ([12, 13, 14], False),
                ([15], True),
            )
        ]
        unspawned = SimpleNamespace(
            member_rows=None, member_rows_cpu=None, retired=False, num_member_rows=0
        )
        return SimpleNamespace(
            reqs=[
                SimpleNamespace(beam_group=group)
                for group in (groups[0], None, groups[1], groups[2], unspawned)
            ],
            beam_tail=None,
            device=torch.device("cpu"),
            model_config=SimpleNamespace(is_encoder_decoder=False),
            req_pool_indices=torch.tensor([1, 2, 3, 4, 5]),
            req_pool_indices_cpu=torch.tensor([1, 2, 3, 4, 5]),
            seq_lens=torch.tensor([5, 6, 7, 8, 9]),
            seq_lens_cpu=torch.tensor([5, 6, 7, 8, 9]),
            orig_seq_lens=torch.tensor([6, 7, 8, 9, 10]),
            seq_lens_sum=35,
        )

    expected = make_batch()
    batch_tail.append_beam_tail(expected)
    batch = make_batch()
    append_encoder_beam_tail(batch)

    for field_name in (
        "req_pool_indices",
        "req_pool_indices_cpu",
        "seq_lens",
        "seq_lens_cpu",
        "orig_seq_lens",
    ):
        assert (
            getattr(batch, field_name).tolist()
            == getattr(expected, field_name).tolist()
        ), field_name
    assert batch.seq_lens_sum is None
    assert batch.beam_tail.num_base_rows == expected.beam_tail.num_base_rows
    assert [
        (entry.leader_idx, entry.start, entry.end) for entry in batch.beam_tail.entries
    ] == [
        (entry.leader_idx, entry.start, entry.end)
        for entry in expected.beam_tail.entries
    ]


@pytest.mark.parametrize("is_decode", [True, False])
def test_beam_logits_capture_matches_sglang_and_survives_sampling(
    is_decode: bool,
) -> None:
    """The kept rows equal SGLang's capture, and sampling's in-place writes to the request rows leave them unchanged."""

    def make_inputs() -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
        torch.manual_seed(0)
        groups = [SimpleNamespace(), SimpleNamespace()]
        # A decode batch holds three request rows, then the member rows of the leaders in rows 0 and 2.
        beam_tail = (
            batch_tail.BeamTail(
                num_base_rows=3,
                entries=[
                    batch_tail.BeamTailEntry(groups[0], 0, 0, 2),
                    batch_tail.BeamTailEntry(groups[1], 2, 2, 4),
                ],
            )
            if is_decode
            else None
        )
        num_rows = 7 if is_decode else 3
        batch = SimpleNamespace(
            beam_tail=beam_tail,
            reqs=[
                SimpleNamespace(beam_group=groups[0]),
                SimpleNamespace(beam_group=None),
                SimpleNamespace(beam_group=groups[1]),
            ],
            forward_mode=SimpleNamespace(
                is_extend=lambda: not is_decode, is_mixed=lambda: False
            ),
        )
        forward_batch = SimpleNamespace(
            positions=torch.arange(num_rows),
            forward_mode=SimpleNamespace(is_extend=lambda: not is_decode),
        )
        logits_output = SimpleNamespace(
            next_token_logits=torch.randn(num_rows, 16),
            hidden_states=torch.randn(num_rows, 4),
            beam=None,
            beam_normalizer=None,
        )
        return batch, forward_batch, logits_output

    expected_batch, expected_forward_batch, expected_output = make_inputs()
    capture_pre_sample_logits(expected_batch, expected_forward_batch, expected_output)
    batch, forward_batch, logits_output = make_inputs()
    capture_beam_logits(batch, forward_batch, logits_output)

    assert torch.equal(
        logits_output.next_token_logits, expected_output.next_token_logits
    )
    assert torch.equal(logits_output.hidden_states, expected_output.hidden_states)
    assert torch.equal(forward_batch.positions, expected_forward_batch.positions)
    logits_output.next_token_logits.fill_(0.0)
    assert torch.equal(
        logits_output.beam.leader_logits, expected_output.beam.leader_logits
    )
    assert logits_output.beam.leader_rows == expected_output.beam.leader_rows
    if is_decode:
        assert torch.equal(
            logits_output.beam.tail_logits, expected_output.beam.tail_logits
        )
    else:
        assert logits_output.beam.tail_logits is None


def test_remaps_free_their_orphaned_slots_once_their_tick_commits() -> None:
    """Each remap frees the slots no row references after it, the slots SGLang's collect_orphan_slots finds, and only once its tick commits."""
    freed_slots: list[list[int]] = []
    coordinator = make_coordinator()
    coordinator.req_to_token_pool = SimpleNamespace(
        size=8,
        device=torch.device("cpu"),
        req_to_token=torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16),
    )
    coordinator.token_to_kv_pool_allocator = SimpleNamespace(
        storage=None, free=lambda slots: freed_slots.append(slots.tolist())
    )
    coordinator.future_map = SimpleNamespace(stash=lambda rows, payload: None)
    group = OmniBeamGroup(
        beam_width=3,
        stop_token_ids=[EOS_TOKEN_ID],
        max_new_tokens=8,
        diversity_rate=0.0,
        logit_rules=None,
        device=torch.device("cpu"),
        host_copies=coordinator.host_copies,
    )
    group.prompt_len = 4
    group.all_rows = torch.tensor([0, 5, 6])
    leader = RunningRequest(kv=SimpleNamespace(kv_committed_len=7), output_ids=[])
    group.leader = leader
    expected: list[list[int]] = []
    for tick, parent_rows in enumerate(([0, 0, 1], [2, 2, 2])):
        coordinator._apply_survivors(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
            group, torch.tensor([1, 2, 3]), torch.tensor(parent_rows), tick
        )
        remap = group.pending_orphans[-1]
        expected.append(
            collect_orphan_slots(remap.old_mapping, remap.new_mapping).tolist()
        )
        leader.kv.kv_committed_len += 1

    coordinator._reclaim_orphans(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        group, 0
    )
    assert freed_slots == expected[:1]
    coordinator._reclaim_orphans(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        group
    )
    assert freed_slots == expected
    assert group.slots_freed == sum(len(slots) for slots in expected)


def make_leader() -> RunningRequest:
    sampling_params = SamplingParams(
        max_new_tokens=20, temperature=0.0, stop_token_ids=[EOS_TOKEN_ID]
    )
    sampling_params.normalize(tokenizer=None)
    return RunningRequest(
        sampling_params=sampling_params,
        origin_input_ids=list(range(10)),
        session_id=None,
        lora_id=None,
        return_logprob=False,
        return_hidden_states=False,
        eos_token_ids=None,
        tokenizer=None,
        custom_logit_processor="timestamp processor",
        skip_radix_cache_insert=False,
        beam_group=None,
    )


@pytest.fixture
def single_gpu_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(beam_search, "get_parallel", lambda: SimpleNamespace(pp_size=1))
    monkeypatch.setattr(
        beam_search, "get_schedule", lambda: SimpleNamespace(page_size=1)
    )
    monkeypatch.setattr(
        beam_search,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=False,
            enable_hisparse=False,
            disable_radix_cache=True,
        ),
    )


def test_beam_requests_are_rejected_on_a_speculative_server_as_a_caller_error(
    single_gpu_runtime: None,
) -> None:
    settings = BeamSearchSettings(beam_width=5, diversity_rate=0.0, logit_rules=None)
    speculative = make_coordinator(spec_algorithm=SpeculativeAlgorithm.STANDALONE)

    error = speculative.beam_request_error(make_leader(), settings)

    assert error == "beam_width > 1 does not support speculative decoding."
    assert generation_error_status_code(ValueError(error)) == 400
    assert make_coordinator().beam_request_error(make_leader(), settings) is None


def test_beam_requests_reject_mamba_when_the_radix_cache_is_enabled(
    single_gpu_runtime: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        beam_search,
        "get_memory",
        lambda: SimpleNamespace(
            enable_hierarchical_cache=False,
            enable_hisparse=False,
            disable_radix_cache=False,
        ),
    )
    settings = BeamSearchSettings(beam_width=3, diversity_rate=0.0, logit_rules=None)
    coordinator = make_coordinator(
        req_to_token_pool=make_mamba_pool(available_state_slots=16),
        supports_mamba=True,
    )

    error = coordinator.beam_request_error(make_leader(), settings)

    assert error is not None and "mamba caches" in error
    assert generation_error_status_code(ValueError(error)) == 400


def test_beam_requests_need_recurrent_state_slots_for_members_and_scratch(
    single_gpu_runtime: None,
) -> None:
    settings = BeamSearchSettings(beam_width=5, diversity_rate=0.0, logit_rules=None)
    coordinator = make_coordinator(
        req_to_token_pool=make_mamba_pool(available_state_slots=8),
        supports_mamba=True,
    )

    error = coordinator.beam_request_error(make_leader(), settings)

    assert error is not None
    assert "needs 10 recurrent state slots" in error
    assert "holds only 8" in error
    assert generation_error_status_code(ValueError(error)) == 400


@pytest.mark.parametrize(
    "length_penalty", [float("inf"), float("nan"), 1000.0, -1000.0, 10.5]
)
def test_beam_requests_need_a_bounded_length_penalty(
    single_gpu_runtime: None, length_penalty: float
) -> None:
    """At three tokens 3 ** 1000.0 overflows and 3 ** -1000.0 is 0.0, so a finished beam's score would raise mid-decode."""
    settings = BeamSearchSettings(
        beam_width=5,
        diversity_rate=0.0,
        logit_rules=None,
        length_penalty=length_penalty,
    )

    error = make_coordinator().beam_request_error(make_leader(), settings)

    assert error == (
        "beam_width > 1 needs a beam_search_length_penalty from -10 to 10, "
        f"got {length_penalty}."
    )
    assert generation_error_status_code(ValueError(error)) == 400


@pytest.mark.parametrize("length_penalty", [-10.0, 10.0])
def test_the_largest_length_penalties_score_at_the_full_context(
    single_gpu_runtime: None, length_penalty: float
) -> None:
    settings = BeamSearchSettings(
        beam_width=5,
        diversity_rate=0.0,
        logit_rules=None,
        length_penalty=length_penalty,
    )
    coordinator = make_coordinator()
    leader = make_leader()

    assert coordinator.beam_request_error(leader, settings) is None
    coordinator.attach_group(leader, settings)
    group = leader.beam_group
    for num_tokens in (1, 3, coordinator.max_req_len):
        score = group.beam_score(-5.0, num_tokens)
        assert math.isfinite(score) and score < 0.0


def test_attached_leader_samples_greedily_and_leaves_finishing_to_its_group(
    single_gpu_runtime: None,
) -> None:
    """The leader's own sample is discarded; it must not run the request's logit processor or stop by itself."""
    coordinator = make_coordinator()
    leader = make_leader()

    coordinator.attach_group(
        leader,
        BeamSearchSettings(
            beam_width=5,
            diversity_rate=0.3,
            logit_rules=None,
            length_penalty=0.0,
            early_stopping=True,
        ),
    )

    group = leader.beam_group
    assert coordinator.has_live_groups
    assert group.leader is leader and group.prompt_len == 10
    assert group.max_new_tokens == 20 and group.diversity_rate == 0.3
    assert group.diversity_mode == "parent"
    assert group.length_penalty == 0.0 and group.early_stopping is True
    assert group.stop_token_ids.tolist() == [EOS_TOKEN_ID]
    assert leader.sampling_params.top_k == 1
    assert leader.sampling_params.ignore_eos
    assert leader.sampling_params.max_new_tokens > group.max_new_tokens
    assert leader.custom_logit_processor is None
    assert leader.skip_radix_cache_insert
    assert group.repetition_penalty is None


def test_attached_group_carries_the_repetition_penalty_and_the_decoder_prompt(
    single_gpu_runtime: None,
) -> None:
    leader = make_leader()

    make_coordinator().attach_group(
        leader,
        BeamSearchSettings(
            beam_width=5,
            diversity_rate=0.0,
            repetition_penalty=1.3,
            prompt_token_ids=(8, 9),
            logit_rules=None,
        ),
    )

    penalty = leader.beam_group.repetition_penalty
    assert penalty.penalty == 1.3
    assert penalty.prompt_token_ids == [8, 9]


def admission_candidate(beam_width: int | None) -> SimpleNamespace:
    group = (
        None
        if beam_width is None
        else SimpleNamespace(beam_width=beam_width, member_rows=None, retired=False)
    )
    return SimpleNamespace(
        beam_group=group,
        kv=SimpleNamespace(holds_kv=False),
        finished=lambda: False,
    )


@pytest.mark.parametrize(
    "free_rows,running_widths,candidate_widths,admitted",
    [
        # A leader and its four member rows fill five rows; the greedy request after it waits.
        (5, [], [5, None], 1),
        (6, [], [5, None], 2),
        (6, [], [5, 2], 1),
        # A running leader whose members have not spawned yet keeps its four rows.
        (5, [5], [None, None], 1),
    ],
)
def test_prefill_admission_keeps_rows_for_the_member_rows_of_admitted_leaders(
    single_gpu_runtime: None,
    free_rows: int,
    running_widths: list[int],
    candidate_widths: list[int | None],
    admitted: int,
) -> None:
    coordinator = make_coordinator()
    coordinator.attach_group(
        make_leader(),
        BeamSearchSettings(beam_width=2, diversity_rate=0.0, logit_rules=None),
    )
    running_batch = SimpleNamespace(
        reqs=[admission_candidate(width) for width in running_widths]
    )
    scheduler = SimpleNamespace(
        enable_plain_fallback=False,
        session_bridge=None,
        beam_coordinator=coordinator,
        get_admission_cap=lambda: 64,
        running_batch=running_batch,
        req_to_token_pool=SimpleNamespace(available_size=lambda: free_rows),
    )
    candidates = [admission_candidate(width) for width in candidate_widths]
    can_run_list: list[SimpleNamespace] = []

    for req in candidates:
        if len(can_run_list) >= OmniScheduler.get_num_allocatable_reqs(
            scheduler,
            len(running_batch.reqs),
            None if req.beam_group is None else req.beam_group.beam_width,
            running_batch=running_batch,
            admitted_reqs=can_run_list,
        ):
            break
        else:
            can_run_list.append(req)

    assert [id(req) for req in can_run_list] == [
        id(req) for req in candidates[:admitted]
    ]


class RunningRequest:
    """A stand-in for a running Req, compared and hashed by identity like one."""

    def __init__(self, **fields: object) -> None:
        self.__dict__.update(fields)


def running_request(
    *, beam_group: SimpleNamespace | None, wait_queue_entry_time: float
) -> RunningRequest:
    return RunningRequest(
        beam_group=beam_group,
        priority=0,
        time_stats=SimpleNamespace(wait_queue_entry_time=wait_queue_entry_time),
        sampling_params=SimpleNamespace(
            ignore_eos=beam_group is not None, max_new_tokens=100
        ),
        output_ids=[],
        kv=SimpleNamespace(holds_kv=True),
        finished=lambda: False,
    )


def test_priority_preemption_skips_beam_leaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Priority preemption that releases a running beam leader leaves its member rows held and requeues a group that cannot be rebuilt."""
    monkeypatch.setattr(
        prefill_admission,
        "get_schedule",
        lambda: SimpleNamespace(schedule_low_priority_values_first=False),
    )
    retracted_requests: list[RunningRequest] = []
    # The newest request is preempted first, so the leader would be the first pick.
    leader = running_request(
        beam_group=SimpleNamespace(
            beam_width=5, member_rows=torch.tensor([4, 5, 6, 7]), retired=False
        ),
        wait_queue_entry_time=2.0,
    )
    greedy = running_request(beam_group=None, wait_queue_entry_time=1.0)

    def retract(
        request: RunningRequest, *, evict_for_req_count: int, offload_kv: bool
    ) -> bool:
        retracted_requests.append(request)
        return True

    def filter_batch(keep_indices: list[int]) -> None:
        running_batch.reqs = [running_batch.reqs[index] for index in keep_indices]

    running_batch = SimpleNamespace(reqs=[leader, greedy], filter_batch=filter_batch)
    adder = object.__new__(PrefillAdder)
    adder.chunked_req_waits = False
    adder.preempt_list = []
    adder.running_batch = running_batch
    adder.token_to_kv_pool_allocator = SimpleNamespace(
        request_slot_reserve=lambda **kwargs: 0
    )
    adder.memory_budget = SimpleNamespace(remaining_total=0, total_offset=0)
    adder.new_token_ratio = 1.0
    adder.priority_scheduling_preemption_threshold = 0
    urgent = SimpleNamespace(
        beam_group=None,
        priority=10,
        full_untruncated_fill_ids=[0] * 8,
        prefix_len=0,
        sampling_params=SimpleNamespace(max_new_tokens=8),
        kv=SimpleNamespace(holds_kv=False, req_pool_idx=None),
    )

    assert adder.preempt_to_schedule(urgent, SimpleNamespace(retract=retract))

    assert retracted_requests == [greedy]
    assert running_batch.reqs == [leader]
    assert adder.preempt_list == [greedy]


def test_aborting_a_group_frees_its_member_rows_before_the_leader_releases(
    single_gpu_runtime: None,
) -> None:
    """An abort outside the commit path frees the member rows and the decode KV they share, and rewinds the leader to its prompt."""
    freed_rows: list[int] = []
    freed_slots: list[int] = []
    coordinator = make_coordinator()
    coordinator.req_to_token_pool = SimpleNamespace(
        size=8,
        device=torch.device("cpu"),
        req_to_token=torch.arange(8 * 16).reshape(8, 16),
        free_rows=freed_rows.extend,
    )
    coordinator.token_to_kv_pool_allocator = SimpleNamespace(
        storage=None, free=lambda slots: freed_slots.extend(slots.tolist())
    )
    leader = make_leader()
    coordinator.attach_group(
        leader, BeamSearchSettings(beam_width=3, diversity_rate=0.0, logit_rules=None)
    )
    group = leader.beam_group
    leader.kv = ReqKvInfo(req_pool_idx=0, kv_committed_len=13, kv_allocated_len=13)
    group.member_rows = torch.tensor([5, 6])
    group.member_rows_cpu = torch.tensor([5, 6])
    group.all_rows = torch.tensor([0, 5, 6])

    coordinator.abort_group(leader)
    coordinator.abort_group(leader)

    decode_slots = coordinator.req_to_token_pool.req_to_token[[0, 5, 6], 10:13]
    assert freed_rows == [5, 6]
    assert sorted(freed_slots) == decode_slots.flatten().tolist()
    assert leader.kv.kv_allocated_len == group.prompt_len == 10
    assert group.retired and not coordinator.has_live_groups


def test_hybrid_beam_spawn_exhaustion_aborts_the_leader_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = make_coordinator()
    leader = make_leader()
    coordinator.attach_group(
        leader, BeamSearchSettings(beam_width=3, diversity_rate=0.0, logit_rules=None)
    )
    group = leader.beam_group

    def select_step(self, group, logits, tick):
        del self, group, logits, tick
        return torch.zeros(1, dtype=torch.long), None

    def exhausted_spawn(self, group, leader):
        del self, group, leader
        raise beam_search.BeamStateSlotsExhausted(
            "no recurrent state slots"
        )  # noqa: leading-underscore

    monkeypatch.setattr(OmniBeamCoordinator, "select_group_step", select_step)
    monkeypatch.setattr(OmniBeamCoordinator, "_spawn_member_rows", exhausted_spawn)
    logits_output = SimpleNamespace(
        beam=SimpleNamespace(leader_logits=torch.zeros(1, 16))
    )

    coordinator.select_leader_prefill(leader, 0, logits_output, tick=0)

    assert isinstance(leader.to_finish, FINISH_ABORT)
    assert "no recurrent state slots" in leader.to_finish.message
    assert isinstance(
        leader.omni_abort_error,  # noqa: leading-underscore
        beam_search.BeamStateSlotsExhausted,
    )
    assert group.all_rows is None


class FakeStateSlotAllocator:
    """Free-list state slots shared by the hybrid beam and admission tests."""

    def __init__(self, capacity: int) -> None:
        self.size = capacity
        self.free = list(range(1, capacity + 1))
        self.allocated: set[int] = set()

    def available_size(self) -> int:
        return len(self.free)

    def alloc(self, count: int) -> torch.Tensor | None:
        if count <= 0:
            return torch.empty(0, dtype=torch.int64)
        if count > len(self.free):
            return None
        slots = self.free[:count]
        del self.free[:count]
        self.allocated.update(slots)
        return torch.tensor(slots, dtype=torch.int64)

    def free_slots(self, slots: torch.Tensor) -> None:
        ids = [int(slot) for slot in slots.reshape(-1).tolist()]
        for slot in ids:
            assert slot in self.allocated, f"double free of state slot {slot}"
            self.allocated.remove(slot)
        self.free.extend(ids)


class FakeMambaState:
    def __init__(self, allocator: FakeStateSlotAllocator) -> None:
        self.slots = allocator

    def pending_request_slots(self, table, req) -> int:
        del table
        kv = getattr(req, "kv", None)
        if kv is not None and getattr(kv, "holds_mamba", False):
            return 0
        return 1


def make_hybrid_pool(
    capacity: int, *, free: int | None = None
) -> tuple[SimpleNamespace, FakeStateSlotAllocator]:
    allocator = FakeStateSlotAllocator(capacity)
    if free is not None:
        allocator.free = list(range(1, free + 1))
    pool = SimpleNamespace(
        size=8,
        device=torch.device("cpu"),
        holds_state_slots=True,
        state_sub_pool="mamba",
        state=FakeMambaState(allocator),
        req_to_token=torch.zeros(8, 16, dtype=torch.int32),
        req_index_to_mamba_index_mapping=torch.zeros(8, dtype=torch.int32),
    )
    return pool, allocator


@pytest.fixture
def fake_base_add_one_req(monkeypatch: pytest.MonkeyPatch) -> None:
    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        del has_chunked_req, truncation_align_size
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE

    monkeypatch.setattr(PrefillAdder, "add_one_req", add_one_req)


def make_admission_adder(
    pool: SimpleNamespace,
    coordinator: OmniBeamCoordinator | None = None,
    *,
    cached_states: int = 0,
) -> StateSlotPrefillAdder:
    adder = object.__new__(StateSlotPrefillAdder)
    adder.can_run_list = []
    adder.tree_cache = SimpleNamespace(
        req_to_token_pool=pool, mamba_evictable_size=lambda: cached_states
    )
    adder.request_retirer = SimpleNamespace(beam_coordinator=coordinator)
    adder.omni_init_state_slot_admission()  # noqa: leading-underscore
    return adder


def make_gate_request(
    rid: str, *, beam_width: int | None = None, owns_state: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        kv=SimpleNamespace(holds_mamba=owns_state),
        beam_group=(
            None
            if beam_width is None
            else SimpleNamespace(beam_width=beam_width, owned_state_slots=None)
        ),
    )


def test_scheduler_uses_state_slot_aware_prefill_adders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.session_bridge = None
    monkeypatch.setattr(
        upstream_scheduler.Scheduler,
        "get_prefill_adder_class",
        lambda self: PrefillAdder,
    )

    assert scheduler.get_prefill_adder_class() is StateSlotPrefillAdder

    scheduler.session_bridge = SimpleNamespace()
    assert scheduler.get_prefill_adder_class() is StateSlotSessionPrefillAdder


def test_beam_request_error_uses_static_state_slot_capacity(
    single_gpu_runtime: None,
) -> None:
    settings = BeamSearchSettings(beam_width=3, diversity_rate=0.0, logit_rules=None)
    busy = make_coordinator(
        req_to_token_pool=make_mamba_pool(available_state_slots=5, capacity=16),
        supports_mamba=True,
    )

    assert busy.beam_request_error(make_leader(), settings) is None

    too_small = make_coordinator(
        req_to_token_pool=make_mamba_pool(available_state_slots=5, capacity=5),
        supports_mamba=True,
    )
    error = too_small.beam_request_error(make_leader(), settings)

    assert error is not None
    assert "needs 6 recurrent state slots" in error
    assert "holds only 5" in error


def test_state_slot_admission_queues_beam_while_slots_are_busy(
    fake_base_add_one_req: None,
) -> None:
    pool, _ = make_hybrid_pool(6, free=5)
    adder = make_admission_adder(pool)
    beam = make_gate_request("beam", beam_width=3)

    assert adder.add_one_req(beam, False, None) == AddReqResult.NO_TOKEN
    assert adder.can_run_list == []


def test_state_slot_admission_counts_cached_states_as_free(
    fake_base_add_one_req: None,
) -> None:
    """A pool full of cached prefixes left every new request waiting."""
    pool, _ = make_hybrid_pool(4, free=0)
    adder = make_admission_adder(pool, cached_states=1)
    first = make_gate_request("first")
    second = make_gate_request("second")

    assert adder.add_one_req(first, False, None) == AddReqResult.CONTINUE
    assert adder.add_one_req(second, False, None) == AddReqResult.NO_TOKEN
    assert adder.can_run_list == [first]


def test_state_slot_admission_handles_two_beam3_groups(
    fake_base_add_one_req: None,
) -> None:
    both_pool, _ = make_hybrid_pool(12)
    both = make_admission_adder(both_pool)
    first = make_gate_request("first", beam_width=3)
    second = make_gate_request("second", beam_width=3)
    assert both.add_one_req(first, False, None) == AddReqResult.CONTINUE
    assert both.add_one_req(second, False, None) == AddReqResult.CONTINUE

    one_short_pool, _ = make_hybrid_pool(11)
    one_short = make_admission_adder(one_short_pool)
    first = make_gate_request("first", beam_width=3)
    second = make_gate_request("second", beam_width=3)
    assert one_short.add_one_req(first, False, None) == AddReqResult.CONTINUE
    assert one_short.add_one_req(second, False, None) == AddReqResult.NO_TOKEN
    assert one_short.can_run_list == [first]


def test_aborted_beam_request_reports_its_state_slot_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = object.__new__(OmniScheduler)
    scheduler.request_admission_lock = RLock()
    scheduler.aborted_request_ids = set()
    scheduler.first_emit_done = set()
    events: list[tuple[str, str, object]] = []
    scheduler.run_abort_callback = lambda rid: events.append(("cleanup", rid, None))
    scheduler.emit_model_path_end_once = lambda rid, *, status: events.append(
        ("end", rid, status)
    )
    scheduler.emit_request_error = lambda rid, error: events.append(
        ("error", rid, error)
    )
    error = beam_search.BeamStateSlotsExhausted("no recurrent state slots")
    request = SimpleNamespace(
        rid="beam-1",
        finished=lambda: True,
        finished_reason=FINISH_ABORT("no recurrent state slots"),
        omni_data=None,
    )
    request.omni_abort_error = error  # noqa: leading-underscore

    scheduler.stream_output([request])

    assert ("end", "beam-1", "error") in events
    assert ("error", "beam-1", error) in events
    assert ("end", "beam-1", "aborted") not in events


def test_capture_beam_logits_keeps_member_hidden_rows_and_selects_the_winner() -> None:
    """A member row winning the step must supply the leader's emitted hidden state."""
    hidden = torch.arange(6, dtype=torch.float32).view(3, 2)
    logits_output = SimpleNamespace(
        next_token_logits=torch.zeros(3, 4),
        hidden_states=hidden,
        beam=None,
        beam_normalizer=None,
    )
    batch = SimpleNamespace(
        beam_tail=batch_tail.BeamTail(
            num_base_rows=2,
            entries=[batch_tail.BeamTailEntry(SimpleNamespace(), 0, 0, 1)],
        ),
        reqs=[SimpleNamespace(beam_group=None), SimpleNamespace(beam_group=None)],
    )
    forward_batch = SimpleNamespace(
        positions=torch.arange(3),
        forward_mode=SimpleNamespace(is_extend=lambda: False),
    )

    capture_beam_logits(batch, forward_batch, logits_output)

    assert torch.equal(logits_output.hidden_states, hidden[:2])
    assert torch.equal(logits_output.beam_hidden_tail, hidden[2:])
    entry = SimpleNamespace(leader_idx=0, start=0, end=1)
    OmniBeamCoordinator.select_leader_hidden(entry, logits_output, torch.tensor([1]))
    assert torch.equal(logits_output.hidden_states[0], hidden[2])
    assert torch.equal(logits_output.hidden_states[1], hidden[1])


def test_beam_tail_extends_and_strips_multimodal_inputs_with_member_rows() -> None:
    """Co-batched decode hands _compute_mrope_positions_decode one mm input per row."""
    group = SimpleNamespace(
        member_rows=torch.tensor([5, 6]),
        member_rows_cpu=torch.tensor([5, 6]),
        retired=False,
        num_member_rows=2,
    )
    multimodal = object()
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(beam_group=group, multimodal_inputs=multimodal),
            SimpleNamespace(beam_group=None, multimodal_inputs=None),
        ],
        beam_tail=None,
        device=torch.device("cpu"),
        model_config=SimpleNamespace(is_encoder_decoder=False),
        req_pool_indices=torch.tensor([1, 2]),
        req_pool_indices_cpu=torch.tensor([1, 2]),
        seq_lens=torch.tensor([5, 6]),
        seq_lens_cpu=torch.tensor([5, 6]),
        orig_seq_lens=torch.tensor([5, 6]),
        seq_lens_sum=11,
        input_ids=None,
        out_cache_loc=None,
        multimodal_inputs=[multimodal, None],
    )

    append_encoder_beam_tail(batch)

    assert batch.multimodal_inputs == [multimodal, None, multimodal, multimodal]
    assert batch.seq_lens.tolist() == [5, 6, 5, 5]
    strip_encoder_beam_tail(batch)
    assert batch.multimodal_inputs == [multimodal, None]
    assert batch.seq_lens.tolist() == [5, 6]


def test_state_slot_admission_queues_a_second_beam2_request(
    fake_base_add_one_req: None,
) -> None:
    """Instantaneous availability queues a concurrent beam2 request instead of rejecting it."""
    pool, allocator = make_hybrid_pool(4)
    allocator.alloc(1)  # the running request holds one of four state slots
    adder = make_admission_adder(pool)
    first = make_gate_request("first", beam_width=2)
    second = make_gate_request("second", beam_width=2)

    assert adder.add_one_req(first, False, None) == AddReqResult.NO_TOKEN
    assert adder.can_run_list == []
    assert adder.add_one_req(second, False, None) == AddReqResult.NO_TOKEN
