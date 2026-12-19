# SPDX-License-Identifier: Apache-2.0
"""Point-mass speculative sampling for argmax drafts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_tp_sync import SpecTpSync

from sglang_omni.sampling.speculative_noise import (
    LARGEST_FLOAT32_BELOW_ONE,
    seeded_verify_noise,
)
from sglang_omni.speculative import min_p_dflash
from sglang_omni.speculative.dflash_draft import ReducedVocabularyDFlashWorker
from sglang_omni.speculative.output_penalties import apply_verify_repetition_penalty
from tests.unit_test.fixtures.accelerator import require_cuda


def make_verify_worker(
    worker_class: type[min_p_dflash.MinPDFlashWorker], block_size: int
) -> min_p_dflash.MinPDFlashWorker:
    worker = object.__new__(worker_class)
    worker.block_size = block_size
    worker._selector_sample = None  # noqa: leading-underscore  # upstream spelling
    worker._tp_sync = SpecTpSync(
        SimpleNamespace(world_size=1)
    )  # noqa: leading-underscore  # upstream spelling
    return worker


@pytest.fixture
def target_rows() -> torch.Tensor:
    return torch.tensor(
        [[0.5, 0.3, 0.2, 0.0], [0.1, 0.0, 0.6, 0.3], [0.25, 0.25, 0.25, 0.25]]
    )


def test_argmax_draft_verify_commits_tokens_drawn_from_the_target_rows(
    target_rows: torch.Tensor,
) -> None:
    """Each committed token must follow its conditional target distribution."""
    request_count = 200_000
    candidates = torch.tensor([[3, 1, 2]]).expand(request_count, -1)

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        accepted_count, bonus = min_p_dflash.verify_argmax_drafts(
            candidates,
            target_rows.expand(request_count, -1, -1),
            threshold_single=1.0,
            threshold_acc=1.0,
        )

    first_tokens = torch.where(accepted_count >= 1, 1, bonus)
    torch.testing.assert_close(
        torch.bincount(first_tokens, minlength=4) / request_count,
        target_rows[0],
        atol=0.01,
        rtol=0,
    )
    after_first_draft = accepted_count >= 1
    second_tokens = torch.where(
        accepted_count[after_first_draft] >= 2, 2, bonus[after_first_draft]
    )
    torch.testing.assert_close(
        torch.bincount(second_tokens, minlength=4) / second_tokens.numel(),
        target_rows[1],
        atol=0.01,
        rtol=0,
    )
    assert torch.equal(
        bonus[accepted_count == 2].unique(), torch.arange(4)
    ), "full acceptance draws from the last row"


def test_seeded_verify_excludes_only_the_first_rejected_draft(
    target_rows: torch.Tensor,
) -> None:
    """A full acceptance can repeat the last draft as the bonus."""
    candidates = torch.tensor([[3, 1, 2]]).expand(3, -1)
    uniforms = torch.tensor([[0.3, 0.0], [0.2, 0.6], [0.2, 0.59]])
    exponentials = torch.tensor(
        [[1.0, 0.001, 0.1, 1.0], [1.0, 1.0, 0.001, 0.2], [1.0, 1.0, 0.1, 1.0]]
    )
    counts, bonus = min_p_dflash.verify_argmax_drafts(
        candidates,
        target_rows.expand(3, -1, -1),
        (uniforms, exponentials),
        threshold_single=1.0,
        threshold_acc=1.0,
    )
    assert counts.tolist() == [0, 1, 2]
    assert bonus.tolist() == [2, 3, 2]


def test_anchor_only_block_can_repeat_the_anchor() -> None:
    counts, bonus = min_p_dflash.verify_argmax_drafts(
        torch.tensor([[1]]),
        torch.tensor([[[0.25, 0.75]]]),
        (torch.empty(1, 0), torch.ones(1, 2)),
        threshold_single=1.0,
        threshold_acc=1.0,
    )
    assert (counts.item(), bonus.item()) == (0, 1)


@pytest.mark.parametrize(
    ("threshold_single", "threshold_acc", "expected_count"),
    [(1.0, 1.0, 1), (0.5, 1.0, 2), (1.0, 0.5, 2), (0.0, 1.0, 2), (1.0, 0.0, 2)],
)
def test_acceptance_thresholds_never_admit_zero_probability(
    threshold_single: float, threshold_acc: float, expected_count: int
) -> None:
    """Relaxed thresholds can only change the acceptance of the middle draft."""
    probabilities = torch.tensor([[[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]]])
    counts, bonus = min_p_dflash.verify_argmax_drafts(
        torch.tensor([[0, 1, 1, 1]]),
        probabilities,
        (torch.full((1, 3), LARGEST_FLOAT32_BELOW_ONE), torch.ones(1, 2)),
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
    )
    assert (counts.item(), bonus.item()) == (expected_count, 0)


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        "greedy",
        "selector",
        "simulate",
        "target_predict",
        "verify_shard",
        "cutoff_verify_lens",
    ],
)
def test_specialized_verify_stays_with_the_native_worker(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Other proposals and partial layouts require native verification."""
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, 2)
    candidates = torch.tensor([[0, 1]])
    worker._selector_sample = (  # noqa: leading-underscore  # native proposal
        candidates if mode == "selector" else None
    )
    monkeypatch.setattr(min_p_dflash, "SIMULATE_ACC_LEN", int(mode == "simulate"))
    sampling = SimpleNamespace(
        is_all_greedy=mode == "greedy",
        sampling_seed=None,
        need_min_p_sampling=mode != "plain",
    )
    inputs = dict(
        candidates=candidates,
        next_token_logits=torch.zeros(2, 2),
        sampling_info=sampling,
        draft_input=DFlashDraftInputV2.create_idle_input(candidates.device),
        prefix_lens=torch.tensor([7]),
        bs=1,
        target_predict=candidates if mode == "target_predict" else None,
        verify_shard=candidates if mode == "verify_shard" else None,
        cutoff_verify_lens=torch.tensor([1]) if mode == "cutoff_verify_lens" else None,
    )
    accept = worker._accept_block  # noqa: leading-underscore  # native entry point
    sentinel = (
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([3]),
        torch.tensor([[1, 3]]),
        None,
        None,
    )
    with patch.object(
        DFlashWorkerV2, "_accept_block", autospec=True, return_value=sentinel
    ) as native:
        actual = accept(**inputs)
    native.assert_called_once_with(worker, **inputs)
    assert actual == sentinel


def cuda_sampling_batch(
    parameters: list[SamplingParams], seeds: torch.Tensor | None
) -> SamplingBatchInfo:
    batch = ScheduleBatch(
        reqs=[Req(str(i), "", [1], params) for i, params in enumerate(parameters)],
        device="cuda",
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
    )
    sampling = SamplingBatchInfo.from_schedule_batch(batch, 5)
    sampling.sampling_seed = seeds
    return sampling


@pytest.mark.accelerator
def test_unseeded_min_p_still_filters_drafts_and_bonus() -> None:
    """A filtered draft cannot be committed even when the single threshold is zero."""
    require_cuda()
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, 2)
    candidates = torch.tensor([[0, 1]], device="cuda")
    draft = DFlashDraftInputV2.create_idle_input(candidates.device)
    with (
        get_context().override_server_args(
            speculative_algorithm="DFLASH", speculative_accept_threshold_single=0.0
        ),
        torch.random.fork_rng(devices=[candidates.device]),
    ):
        torch.cuda.manual_seed(7)
        counts, _, bonus, _, _, _ = (
            worker._accept_block(  # noqa: leading-underscore  # native entry point
                candidates=candidates,
                next_token_logits=torch.eye(2, 5, device="cuda"),
                sampling_info=cuda_sampling_batch([SamplingParams(min_p=0.5)], None),
                draft_input=draft,
                prefix_lens=torch.tensor([3], device="cuda"),
                bs=1,
            )
        )
    assert (counts.item(), bonus.item()) == (0, 0)


@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("worker_class", "min_p", "single", "accumulated", "acceptance"),
    [
        (min_p_dflash.MinPDFlashWorker, 0.5, 1.0, 1.0, 1 / 3),
        (ReducedVocabularyDFlashWorker, 0.0, 1.0, 0.5, 2 / 3),
        (min_p_dflash.MinPDFlashWorker, 0.5, 0.3, 1.0, 1.0),
    ],
)
def test_seeded_verify_commits_filtered_rows_and_preserves_greedy_ties(
    worker_class: type[min_p_dflash.MinPDFlashWorker],
    min_p: float,
    single: float,
    accumulated: float,
    acceptance: float,
) -> None:
    """After the penalty, top-k, top-p or min_p leaves three equally likely tokens."""
    require_cuda()
    worker = make_verify_worker(worker_class, 3)
    seeds = torch.tensor([0, 2, 8, 9, 0, 0], device="cuda")
    positions = torch.tensor([17, 17, 17, 17, 20, 17], dtype=torch.int32, device="cuda")
    row_count = seeds.numel()
    candidates = torch.ones((row_count, 3), dtype=torch.long, device="cuda")
    candidates[:, 0] = 0
    candidates[-1] = 0
    logits = torch.tensor([2.0, 2.0, 1.0, 0.0, -1.0], device="cuda").repeat(
        row_count, 3, 1
    )
    committed = torch.zeros((row_count, 5), dtype=torch.bool, device="cuda")
    committed[:, :2] = True
    apply_verify_repetition_penalty(
        logits, candidates, committed, torch.full_like(seeds, 2.0, dtype=torch.float32)
    )
    with get_context().override_server_args(
        speculative_algorithm="DFLASH",
        speculative_accept_threshold_single=single,
        speculative_accept_threshold_acc=accumulated,
    ):
        parameters = [
            SamplingParams(top_k=4 if min_p else 3, min_p=min_p),
            SamplingParams(top_k=3),
            SamplingParams(top_k=3),
            SamplingParams(top_k=-1, top_p=0.8),
            SamplingParams(top_k=3),
            SamplingParams(temperature=0.0),
        ]
        sampling = cuda_sampling_batch(parameters, seeds)
        draft = DFlashDraftInputV2.create_idle_input(seeds.device)
        draft.max_top_k = 5
        state = torch.cuda.get_rng_state()
        counts, lengths, bonus, tokens, _, _ = (
            worker._accept_block(  # noqa: leading-underscore  # native entry point
                candidates=candidates,
                next_token_logits=logits.flatten(0, 1),
                sampling_info=sampling,
                draft_input=draft,
                prefix_lens=positions,
                bs=row_count,
            )
        )
        assert torch.equal(state, torch.cuda.get_rng_state())

    uniforms, exponentials = seeded_verify_noise(
        seeds, positions, draft_count=2, vocab_size=5
    )
    first, second = (uniforms < acceptance).unbind(1)
    expected_counts = first.int() + (first & second).int()
    expected_counts[-1] = 2
    exponentials[expected_counts < 2, 1] = torch.inf
    expected_bonus = exponentials[:, :3].argmin(1)
    expected_bonus[-1] = 0
    torch.testing.assert_close(counts, expected_counts)
    torch.testing.assert_close(lengths, expected_counts + 1)
    torch.testing.assert_close(bonus, expected_bonus)
    for row, count in enumerate(expected_counts.tolist()):
        assert tokens[row, : count + 1].tolist() == [
            *candidates[row, 1 : count + 1].tolist(),
            expected_bonus[row].item(),
        ]


@pytest.mark.accelerator
@pytest.mark.serial
def test_seeded_verify_graph_replays_with_new_positions_and_seeds() -> None:
    """Replay must read live positions and seeds without advancing the global RNG."""
    require_cuda()
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, 3)
    seeds = torch.arange(4, device="cuda")
    positions = torch.full((4,), 12, dtype=torch.int32, device="cuda")
    candidates = torch.zeros((4, 3), dtype=torch.long, device="cuda")
    logits = torch.tensor([2.0, 1.0, 1.0, 0.0, -1.0], device="cuda").repeat(12, 1)
    draft = DFlashDraftInputV2.create_idle_input(seeds.device)
    draft.max_top_k = draft.uniform_top_k_value = 4

    def verify() -> tuple[torch.Tensor, torch.Tensor]:
        counts, _, bonus, _, _, _ = (
            worker._accept_block(  # noqa: leading-underscore  # native entry point
                candidates=candidates,
                next_token_logits=logits,
                sampling_info=sampling,
                draft_input=draft,
                prefix_lens=positions,
                bs=4,
            )
        )
        return counts, bonus

    with get_context().override_server_args(speculative_algorithm="DFLASH"):
        sampling = cuda_sampling_batch(
            [SamplingParams(top_k=4, top_p=0.95, min_p=0.25) for _ in range(4)],
            seeds,
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            initial = verify()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = verify()
        state = torch.cuda.get_rng_state()
        graph.replay()
        torch.testing.assert_close(captured, initial)
        positions.add_(4)
        graph.replay()
        advanced = verify()
        torch.testing.assert_close(captured, advanced)
        assert not torch.equal(initial[0], advanced[0])
        assert not torch.equal(initial[1], advanced[1])
        seeds.copy_(seeds.flip(0))
        graph.replay()
        assert not torch.equal(captured[0], advanced[0])
        for actual, expected in zip(captured, advanced, strict=True):
            torch.testing.assert_close(actual, expected.flip(0))
        assert torch.equal(state, torch.cuda.get_rng_state())


@pytest.mark.accelerator
@pytest.mark.serial
def test_seeded_verify_matches_alone_and_beside_full_vocab_neighbor() -> None:
    """A seeded top_k request must keep identical outputs alone or beside a full-vocab peer in either order."""
    require_cuda()
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, 3)
    # Three-way tie at the top with top_k=2: sparse radix_topk drops token 2 (p=0),
    # while dense top_k_renorm_prob retains all three tied leaders (p=1/3).
    # Mixing with a full-vocab + min_p neighbor verifies both sparse-path and min_p=0 isolation.
    target_logits = torch.tensor(
        [
            [2.0, 2.0, 2.0, -5.0, -5.0, -5.0],
            [2.0, 2.0, 2.0, -5.0, -5.0, -5.0],
            [2.0, 2.0, 2.0, -5.0, -5.0, -5.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    neighbor_logits = torch.tensor(
        [
            [0.4, 0.3, 0.2, 0.1, 0.0, -0.1],
            [0.2, 0.4, 0.1, 0.3, 0.0, -0.2],
            [0.1, 0.2, 0.4, 0.3, 0.0, -0.1],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    target_candidates = torch.tensor([[0, 2, 2]], dtype=torch.long, device="cuda")
    neighbor_candidates = torch.tensor([[0, 3, 4]], dtype=torch.long, device="cuda")
    target_params = SamplingParams(temperature=1.0, top_k=2, top_p=1.0, min_p=0.0)
    neighbor_params = SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, min_p=0.25)
    accept = worker._accept_block  # noqa: leading-underscore  # native entry point

    with get_context().override_server_args(speculative_algorithm="DFLASH"):
        solo_draft = DFlashDraftInputV2.create_idle_input(target_logits.device)
        solo_draft.max_top_k = 2
        solo_draft.uniform_top_k_value = 2
        accepted_any_tied_candidate = False
        for seed in range(16):
            solo_sampling = cuda_sampling_batch(
                [target_params], torch.tensor([seed], dtype=torch.int64, device="cuda")
            )
            solo_counts, solo_lengths, solo_bonus, solo_tokens, _, _ = accept(
                candidates=target_candidates,
                next_token_logits=target_logits,
                sampling_info=solo_sampling,
                draft_input=solo_draft,
                prefix_lens=torch.tensor([17], dtype=torch.int32, device="cuda"),
                bs=1,
            )
            if solo_counts[0].item() > 0 or solo_bonus[0].item() == 2:
                accepted_any_tied_candidate = True
            else:
                pass

            for target_index in (0, 1):
                if target_index == 0:
                    params_list = [target_params, neighbor_params]
                    seeds = torch.tensor(
                        [seed, 99999], dtype=torch.int64, device="cuda"
                    )
                    candidates = torch.cat(
                        (target_candidates, neighbor_candidates), dim=0
                    )
                    logits = torch.cat((target_logits, neighbor_logits), dim=0)
                    positions = torch.tensor([17, 29], dtype=torch.int32, device="cuda")
                else:
                    params_list = [neighbor_params, target_params]
                    seeds = torch.tensor(
                        [99999, seed], dtype=torch.int64, device="cuda"
                    )
                    candidates = torch.cat(
                        (neighbor_candidates, target_candidates), dim=0
                    )
                    logits = torch.cat((neighbor_logits, target_logits), dim=0)
                    positions = torch.tensor([29, 17], dtype=torch.int32, device="cuda")
                mixed_draft = DFlashDraftInputV2.create_idle_input(target_logits.device)
                mixed_draft.max_top_k = target_logits.shape[-1]
                mixed_draft.uniform_top_k_value = None
                mixed_sampling = cuda_sampling_batch(params_list, seeds)
                counts, lengths, bonus, tokens, _, _ = accept(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=mixed_sampling,
                    draft_input=mixed_draft,
                    prefix_lens=positions,
                    bs=2,
                )
                assert counts[target_index].item() == solo_counts[0].item()
                assert lengths[target_index].item() == solo_lengths[0].item()
                assert bonus[target_index].item() == solo_bonus[0].item()
                torch.testing.assert_close(tokens[target_index], solo_tokens[0])
        assert accepted_any_tied_candidate
