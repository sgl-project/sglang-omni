# SPDX-License-Identifier: Apache-2.0
"""CFG synthesis and the sampling arithmetic, on CPU tensors."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.chatterbox.model_runner import (
    ChatterboxModelRunner,
    ChatterboxRequestData,
    min_p_filter_,
    phrase_repeats,
    repetition_penalty_,
    sampling_rows,
    top_p_filter_,
)
from sglang_omni.scheduling.types import SchedulerRequest

torch.manual_seed(0)


def request_data(
    *,
    request_id: str = "r1",
    is_cfg_uncond: bool = False,
    cfg_scale: float = 0.0,
    cfg_uncond: ChatterboxRequestData | None = None,
    output_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    temperature: float = 1.0,
    min_p: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    generated_tokens: int = 0,
) -> ChatterboxRequestData:
    data = ChatterboxRequestData()
    data.stage_payload = None
    data.is_cfg_uncond = is_cfg_uncond
    data.cfg_scale = cfg_scale
    data.cfg_uncond = cfg_uncond
    data.repetition_penalty = repetition_penalty
    data.temperature = temperature
    data.min_p = min_p
    data.top_p = top_p
    data.seed = seed
    data.generated_tokens = generated_tokens
    data.req = Mock(rid=request_id, output_ids=output_ids or [])
    return data


def runner() -> ChatterboxModelRunner:
    return ChatterboxModelRunner.__new__(ChatterboxModelRunner)


def run_sample(
    requests: list[SchedulerRequest], logits: torch.Tensor
) -> SimpleNamespace:
    result = SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=logits))
    runner().sample(result, requests)
    return result


def scheduler_request(request_id: str, data: ChatterboxRequestData) -> SchedulerRequest:
    return SchedulerRequest(request_id=request_id, data=data)


def test_sampling_rows_pairs_cfg_twins_by_identity() -> None:
    cond = request_data(cfg_scale=0.5)
    uncond = request_data(request_id="r1-cfg", is_cfg_uncond=True)
    cond.cfg_uncond = uncond
    rows = sampling_rows(
        [
            scheduler_request("r1", cond),
            scheduler_request("r1-cfg", uncond),
        ]
    )
    assert len(rows) == 1
    assert rows[0].conditional_row_index == 0
    assert rows[0].unconditional_row_index == 1


def test_a_twin_without_its_request_fails_loudly() -> None:
    uncond = request_data(request_id="r1-cfg", is_cfg_uncond=True)
    with pytest.raises(RuntimeError, match="CFG row"):
        sampling_rows([scheduler_request("r1-cfg", uncond)])


def test_cfg_synthesis_extrapolates_the_cond_row() -> None:
    # note: the synthesized row's argmax (0) must differ from both the cond and
    # uncond argmaxes (1), so interpolation would draw the wrong token.
    cond = request_data(cfg_scale=0.5, temperature=0.01)
    uncond = request_data(request_id="r1-cfg", is_cfg_uncond=True)
    cond.cfg_uncond = uncond
    logits = torch.tensor([[10.0, 40.0], [0.0, 100.0]])
    result = run_sample(
        [scheduler_request("r1", cond), scheduler_request("r1-cfg", uncond)], logits
    )
    # note: synthesis is cond + 0.5 * (cond - uncond) = [20.0, -10.0].
    assert result.next_token_ids.tolist() == [0, 0]


def test_cfg_twins_receive_the_same_token() -> None:
    cond = request_data(cfg_scale=0.5, temperature=0.01)
    uncond = request_data(request_id="r1-cfg", is_cfg_uncond=True)
    cond.cfg_uncond = uncond
    logits = torch.tensor([[10.0, 0.0], [0.0, -10.0]])
    result = run_sample(
        [scheduler_request("r1", cond), scheduler_request("r1-cfg", uncond)], logits
    )
    assert result.next_token_ids.tolist() == [0, 0]


def test_repetition_penalty_follows_the_hf_rule() -> None:
    logits = torch.tensor([[2.0, -2.0, 0.5]])
    repetition_penalty_(logits, torch.tensor([0, 1, 2]), penalty=2.0)
    assert torch.allclose(logits, torch.tensor([[1.0, -4.0, 0.25]]))


def test_min_p_drops_the_tail_below_the_best_times_min_p() -> None:
    logits = torch.tensor([[10.0, 2.0, -20.0]])
    min_p_filter_(logits, min_p=0.5)
    probabilities = torch.softmax(logits, dim=-1)
    # note: token 1's softmax probability is below half of token 0's, so it is filtered.
    assert probabilities[0, 0] > 0.999
    assert probabilities[0, 1] < 0.001


def test_top_p_keeps_the_tokens_that_reach_the_mass() -> None:
    logits = torch.tensor([[10.0, 9.0, -20.0]])
    top_p_filter_(logits, top_p=0.6)
    probabilities = torch.softmax(logits, dim=-1)
    assert probabilities[0, 2] == 0.0
    assert probabilities[0, 0] + probabilities[0, 1] == pytest.approx(1.0)


def test_a_seeded_row_draws_the_same_token_for_the_same_seed() -> None:
    instance = runner()
    data = request_data(seed=11)
    logits = torch.randn(1, 100)
    draws = {
        instance.sample_row(logits.clone(), data, torch.device("cpu")).item()
        for _ in range(3)
    }
    assert len(draws) == 1


def test_two_repeated_tokens_force_an_eos_draw() -> None:
    # note: the token-level branch of upstream's AlignmentStreamAnalyzer forces
    # the speech EOS once the last two generated tokens repeat.
    cond = request_data(output_ids=[5, 5], temperature=0.01)
    logits = torch.full((1, 6563), -1.0)
    logits[0, 0] = 10.0
    result = run_sample([scheduler_request("r1", cond)], logits)
    assert result.next_token_ids.tolist() == [6562]


def test_repetition_guard_stays_idle_without_repeats() -> None:
    cond = request_data(output_ids=[5, 6], temperature=0.01)
    logits = torch.full((1, 6563), -1.0)
    logits[0, 0] = 10.0
    result = run_sample([scheduler_request("r1", cond)], logits)
    assert result.next_token_ids.tolist() == [0]


def test_a_repeated_suffix_forces_an_eos_draw() -> None:
    # note: approximates the attention-based repetition branch, which cannot run
    # under FlashInfer attention: the last 20 tokens repeating exactly cannot be
    # legitimate speech.
    half = [7, 8, 9] * 6 + [10, 11]
    cond = request_data(output_ids=half + half, temperature=0.01)
    logits = torch.full((1, 6563), -1.0)
    logits[0, 0] = 10.0
    result = run_sample([scheduler_request("r1", cond)], logits)
    assert result.next_token_ids.tolist() == [6562]


def test_a_partial_suffix_overlap_does_not_trigger() -> None:
    tail = list(range(20))
    history = tail + [99] + tail[:19]
    cond = request_data(output_ids=history, temperature=0.01)
    logits = torch.full((1, 6563), -1.0)
    logits[0, 0] = 10.0
    result = run_sample([scheduler_request("r1", cond)], logits)
    assert result.next_token_ids.tolist() == [0]


def test_a_repeated_phrase_fires_even_when_the_tail_drifts() -> None:
    # note: the es-style loop re-reads an earlier phrase and drifts at the end of
    # that pass, so the adjacent suffix check stays idle while the fresh re-read
    # still matches the opening phrase.
    phrase = [3, 1, 4, 1, 5] * 5  # 25 tokens
    history = phrase + phrase[:22] + [99, 98] + phrase[:24]
    assert phrase_repeats(history, 24)


def test_a_fresh_phrase_stays_idle() -> None:
    history = list(range(30))
    assert not phrase_repeats(history, 24)


def test_a_short_stream_stays_idle() -> None:
    assert not phrase_repeats([1, 2, 3], 24)


def test_a_repeated_phrase_forces_an_eos_draw() -> None:
    phrase = [7, 8, 9] * 8  # 24 tokens
    history = phrase + phrase + [7, 8]
    cond = request_data(output_ids=history, temperature=0.01)
    logits = torch.full((1, 6563), -1.0)
    logits[0, 0] = 10.0
    result = run_sample([scheduler_request("r1", cond)], logits)
    assert result.next_token_ids.tolist() == [6562]
