# SPDX-License-Identifier: Apache-2.0
"""Point-mass speculative sampling for argmax drafts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.srt.environ import envs
from sglang.srt.layers.sampler import top_k_top_p_min_p_sampling_from_probs_torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_context, get_resources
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
    worker.selector = worker.lilicorr = None
    worker._target_worker = SimpleNamespace(
        verify_requests=[]
    )  # noqa: leading-underscore  # native target
    worker._verify_planner = None  # noqa: leading-underscore  # native planner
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
        "wide_top_k",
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
        need_min_p_sampling=mode not in ("plain", "wide_top_k"),
    )
    monkeypatch.setattr(min_p_dflash.MinPDFlashWorker, "supports_request_seed", True)
    draft = DFlashDraftInputV2.create_idle_input(candidates.device)
    draft.max_top_k = 2049 if mode == "wide_top_k" else 1
    inputs = dict(
        candidates=candidates,
        next_token_logits=torch.zeros(2, 4096),
        sampling_info=sampling,
        draft_input=draft,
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
    parameters: list[SamplingParams], seeds: torch.Tensor | None, vocab_size: int
) -> SamplingBatchInfo:
    batch = ScheduleBatch(
        reqs=[Req(str(i), "", [1], params) for i, params in enumerate(parameters)],
        device="cuda",
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
    )
    sampling = SamplingBatchInfo.from_schedule_batch(batch, vocab_size)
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
                sampling_info=cuda_sampling_batch([SamplingParams(min_p=0.5)], None, 5),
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
        sampling = cuda_sampling_batch(parameters, seeds, logits.shape[-1])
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
            logits.shape[-1],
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


def verify_reqs(params_list: list[SamplingParams]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(data=SimpleNamespace(req=SimpleNamespace(sampling_params=p)))
        for p in params_list
    ]


def reference_probabilities(
    logits: torch.Tensor, sampling: SamplingBatchInfo
) -> torch.Tensor:
    """Recover the distribution actually used by the seeded, non-speculative sampler."""
    positions = torch.full(
        (logits.shape[0],), 17, dtype=torch.int32, device=logits.device
    )
    _, weights, token_ids, _ = top_k_top_p_min_p_sampling_from_probs_torch(
        (logits / sampling.temperatures).softmax(-1),
        sampling.top_ks.expand(logits.shape[0]),
        sampling.top_ps.expand(logits.shape[0]),
        sampling.min_ps.expand(logits.shape[0]),
        sampling.need_min_p_sampling,
        sampling.sampling_seed.expand(logits.shape[0]),
        positions,
        return_filtered_probs=True,
    )
    result = torch.zeros_like(weights).scatter_(1, token_ids.long(), weights)
    return result / result.sum(-1, keepdim=True)


@pytest.mark.accelerator
@pytest.mark.serial
@pytest.mark.parametrize(
    ("top_k", "top_p", "leader"), [(2, 1.0, 2.0), (2, 1.0, 2.25), (-1, 0.5, 2.0)]
)
def test_seeded_verify_respects_tied_cutoff_alone_and_in_a_batch(
    top_k: int, top_p: float, leader: float
) -> None:
    """A tied token excluded by the target sampler must never be accepted or sampled as the bonus."""
    require_cuda()
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, 3)
    logits = torch.tensor([leader, 2.0, 2.0, -5.0, -5.0, -5.0], device="cuda").repeat(
        3, 1
    )
    neighbor_logits = torch.arange(6, device="cuda", dtype=torch.float32).repeat(3, 1)
    target = SamplingParams(top_k=top_k, top_p=top_p, sampling_seed=0)
    neighbor = SamplingParams(temperature=0.8, min_p=0.25, sampling_seed=99999)
    draft = DFlashDraftInputV2.create_idle_input(logits.device)
    accept = worker._accept_block  # noqa: leading-underscore  # native entry point
    with get_context().override_server_args(speculative_algorithm="DFLASH"):
        solo = cuda_sampling_batch(
            [target], torch.zeros(1, dtype=torch.long, device="cuda"), logits.shape[-1]
        )
        reference = reference_probabilities(logits, solo)
        actual = min_p_dflash.build_verify_target_probabilities(logits, solo, 3)
        torch.testing.assert_close(actual[0], reference)
        assert (reference[0] > 0).sum() == 2
        excluded = int((reference[0, :3] == 0).nonzero().item())
        candidates = torch.tensor([[0, excluded, excluded]], device="cuda")
        positions = torch.tensor([17], dtype=torch.int32, device="cuda")
        for seed in range(16):
            solo.sampling_seed.fill_(seed)
            draft.max_top_k = draft.uniform_top_k_value = target.top_k
            worker.target_worker.verify_requests = verify_reqs([target])
            outputs = accept(
                candidates=candidates,
                next_token_logits=logits,
                sampling_info=solo,
                draft_input=draft,
                prefix_lens=positions,
                bs=1,
            )[:4]
            counts, _, bonus, tokens = outputs
            assert counts.item() == 0
            assert reference[0, bonus.item()] > 0
            assert tokens[0, 0] == bonus[0]
            for row in (0, 1):
                params = [target, neighbor] if row == 0 else [neighbor, target]
                worker.target_worker.verify_requests = verify_reqs(params)
                draft.max_top_k = neighbor.top_k
                draft.uniform_top_k_value = None
                seeds = [seed, 99999] if row == 0 else [99999, seed]
                mixed = cuda_sampling_batch(
                    params, torch.tensor(seeds, device="cuda"), logits.shape[-1]
                )
                mixed_logits = torch.cat(
                    (logits, neighbor_logits) if row == 0 else (neighbor_logits, logits)
                )
                mixed_positions = torch.tensor(
                    [17, 29] if row == 0 else [29, 17], device="cuda", dtype=torch.int32
                )
                results = accept(
                    candidates=candidates.repeat(2, 1),
                    next_token_logits=mixed_logits,
                    sampling_info=mixed,
                    draft_input=draft,
                    prefix_lens=mixed_positions,
                    bs=2,
                )
                for result, expected in zip(results[:4], outputs, strict=True):
                    torch.testing.assert_close(result[row], expected[0])


@pytest.mark.accelerator
@pytest.mark.serial
def test_seeded_verify_repeats_at_top_p_boundary() -> None:
    """A floating-point nucleus boundary used to change the first committed token for identical inputs."""
    require_cuda()
    worker = make_verify_worker(ReducedVocabularyDFlashWorker, 8)
    generator = torch.Generator(device="cuda").manual_seed(246)
    logits = torch.randn(151936, generator=generator, device="cuda")
    weights, indices = logits.softmax(-1).sort(descending=True)
    cutoff = weights[:100000].sum().item()
    candidates = indices[100000].repeat(1, 8)
    candidates[:, 0] = 0
    positions = torch.tensor([17], dtype=torch.int32, device="cuda")
    params = SamplingParams(top_p=cutoff, sampling_seed=365005)
    draft = DFlashDraftInputV2.create_idle_input(logits.device)
    draft.max_top_k = draft.uniform_top_k_value = params.top_k
    worker.target_worker.verify_requests = verify_reqs([params])
    with get_context().override_server_args(
        speculative_algorithm="DFLASH", enable_deterministic_inference=False
    ):
        sampling = cuda_sampling_batch(
            [params], torch.tensor([365005], device="cuda"), logits.numel()
        )
        rows = logits.repeat(8, 1)
        reference = reference_probabilities(rows, sampling)
        probabilities = min_p_dflash.build_verify_target_probabilities(
            rows, sampling, 8
        )
        torch.testing.assert_close(probabilities[0], reference, rtol=0, atol=0)
        peers = [params] + [SamplingParams(top_k=32, min_p=0.01)] * 7
        mixed = cuda_sampling_batch(
            peers, sampling.sampling_seed.repeat(8), logits.numel()
        )
        batched = min_p_dflash.build_verify_target_probabilities(
            rows.repeat(8, 1), mixed, 8, verify_reqs(peers)
        )
        assert torch.equal(batched[0], probabilities[0])
        accept = worker._accept_block  # noqa: leading-underscore  # native entry point
        inputs = dict(
            candidates=candidates,
            next_token_logits=rows,
            sampling_info=sampling,
            draft_input=draft,
            prefix_lens=positions,
            bs=1,
        )
        expected = accept(**inputs)[:4]
        for _ in range(31):
            actual = accept(**inputs)[:4]
            for result, initial in zip(actual, expected, strict=True):
                assert torch.equal(result, initial)
        assert torch.equal(rows, logits.expand_as(rows))


@pytest.mark.accelerator
def test_greedy_neighbor_needs_no_sort() -> None:
    """Adding greedy rows must not trigger a top-k kernel or a full sort for an unfiltered request."""
    require_cuda()
    worker = make_verify_worker(ReducedVocabularyDFlashWorker, 3)
    params = [SamplingParams(sampling_seed=7), SamplingParams(temperature=0)]
    worker.target_worker.verify_requests = verify_reqs(params)
    logits = torch.ones(6, 8, device="cuda")
    draft = DFlashDraftInputV2.create_idle_input(logits.device)
    draft.max_top_k = params[0].top_k
    with get_context().override_server_args(speculative_algorithm="DFLASH"):
        sampling = cuda_sampling_batch(
            params, torch.tensor([7, 9], device="cuda"), logits.shape[-1]
        )
        sampling.rows_with_seed = [True, False]
        with (
            patch(
                "sglang.srt.speculative.dflash_utils.radix_topk",
                side_effect=AssertionError("unexpected sparse top-k"),
            ),
            patch.object(
                torch.Tensor,
                "sort",
                side_effect=AssertionError("unexpected dense sort"),
            ),
        ):
            counts, _, bonus, _, _, _ = (
                worker._accept_block(  # noqa: leading-underscore  # native entry point
                    candidates=torch.zeros((2, 3), dtype=torch.long, device="cuda"),
                    next_token_logits=logits,
                    sampling_info=sampling,
                    draft_input=draft,
                    prefix_lens=torch.tensor(
                        [17, 29], dtype=torch.int32, device="cuda"
                    ),
                    bs=2,
                )
            )
        assert (counts[1].item(), bonus[1].item()) == (2, 0)


def test_apply_min_p_in_place_matches_reference_and_preserves_zero_rows() -> None:
    probs = torch.tensor(
        [
            [[0.6, 0.3, 0.1, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[0.5, 0.3, 0.2, 0.0], [0.7, 0.2, 0.1, 0.0]],
        ]
    )
    expected = probs.clone()
    min_ps = torch.tensor([0.25, 0.0])
    sampling = SamplingBatchInfo(
        temperatures=torch.ones(2, 1),
        top_ps=torch.ones(2),
        top_ks=torch.full((2,), probs.shape[-1]),
        min_ps=min_ps,
        vocab_size=probs.shape[-1],
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=True,
    )
    min_p_dflash.filter_verify_probabilities(probs, sampling)
    assert torch.allclose(probs[0, 0], torch.tensor([2 / 3, 1 / 3, 0.0, 0.0]))
    assert torch.equal(probs[0, 1], torch.zeros(4))
    assert torch.equal(probs[1], expected[1])


@pytest.mark.accelerator
@pytest.mark.serial
@pytest.mark.parametrize("seeded_top_k", [2, -1])
def test_mixed_rows_keep_top_p_one_tail_and_exact_top_k(
    seeded_top_k: int,
) -> None:
    require_cuda()
    vocab = 131072
    logits = torch.full((6, vocab), float("-inf"), device="cuda")
    logits[:3, 0], logits[:3, 1] = 0.0, -18.0
    logits[3:, 0] = logits[3:, 1] = logits[3:, 2] = 0.0
    p_seeded = SamplingParams(
        temperature=1.0, top_k=seeded_top_k, top_p=1.0, sampling_seed=7
    )
    p_unseeded = SamplingParams(temperature=1.0, top_k=2, top_p=0.9, sampling_seed=None)
    reqs = verify_reqs([p_seeded, p_unseeded])
    with get_context().override_server_args(
        speculative_algorithm="DFLASH",
        speculative_accept_threshold_single=1e-8,
        speculative_accept_threshold_acc=1.0,
    ):
        sampling = cuda_sampling_batch(
            [p_seeded, p_unseeded],
            torch.tensor([7, 99], dtype=torch.int64, device="cuda"),
            vocab,
        )
        sampling.rows_with_seed = [True, False]
        probs = min_p_dflash.build_verify_target_probabilities(
            next_token_logits=logits,
            sampling_info=sampling,
            block_size=3,
            verify_requests=reqs,
        )
        assert float(probs[0, 0, 1]) > 1e-8
        assert int((probs[1, 0] > 0).sum().item()) == 2
        assert torch.allclose(probs[1, 0].sum(), torch.tensor(1.0, device="cuda"))


@pytest.mark.accelerator
@pytest.mark.serial
@pytest.mark.parametrize(
    ("batch_size", "block_size", "vocab_size", "pool_mib"),
    [
        (1, 8, 151936, 24),
        (2, 8, 151936, 48),
        (4, 8, 65536, 128),
        (8, 8, 151936, 112),
        (32, 8, 151936, 352),
        (32, 16, 131072, 576),
    ],
)
def test_verify_fits_rehearsed_graph_pool(
    batch_size: int,
    block_size: int,
    vocab_size: int,
    pool_mib: int,
) -> None:
    """Seeded and min_p verification must fit the rehearsed pool, even for wide top-k."""
    require_cuda()
    worker = make_verify_worker(min_p_dflash.MinPDFlashWorker, block_size)
    logits = torch.randn((batch_size * block_size, vocab_size), device="cuda")
    candidates = torch.zeros((batch_size, block_size), dtype=torch.long, device="cuda")
    positions = torch.arange(batch_size, dtype=torch.int32, device="cuda") + 17
    seeds = torch.arange(batch_size, dtype=torch.long, device="cuda")
    draft = DFlashDraftInputV2.create_idle_input(logits.device)
    seeded = SamplingParams(top_k=32, top_p=0.95, min_p=0.25, sampling_seed=0)
    full = SamplingParams(top_p=0.9, sampling_seed=0)
    wide = SamplingParams(top_k=vocab_size - 1, top_p=0.9)
    seeded_wide = SamplingParams(top_k=vocab_size - 1, top_p=0.9, sampling_seed=0)
    cases = {
        "seeded": [seeded] * batch_size,
        "seeded_wide": [seeded_wide] * batch_size,
        "sparse_min_p": [SamplingParams(top_k=50, min_p=0.05)] * batch_size,
        "sparse_nucleus": [SamplingParams(top_k=50, top_p=0.95, min_p=0.05)]
        * batch_size,
        "sparse_limit": [SamplingParams(top_k=2048, top_p=0.95, min_p=0.05)]
        * batch_size,
        "wide_min_p": [SamplingParams(top_k=vocab_size - 1, min_p=0.1)] * batch_size,
    }
    if batch_size > 1:
        cases["mixed"] = [full] + [wide] * (batch_size - 1)
        cases["mixed_no_nucleus"] = [SamplingParams(sampling_seed=0)] + [
            SamplingParams(top_k=vocab_size - 1)
        ] * (batch_size - 1)
        cases["small_k_peer"] = [
            SamplingParams(top_p=0.95, sampling_seed=0)
        ] * batch_size
        cases["small_k_peer"][batch_size // 2] = SamplingParams(top_k=32)

    def verify() -> tuple[torch.Tensor, ...]:
        return worker._accept_block(  # noqa: leading-underscore  # native entry point
            candidates=candidates,
            next_token_logits=logits,
            sampling_info=sampling,
            draft_input=draft,
            prefix_lens=positions,
            bs=batch_size,
        )[:4]

    with get_context().override_server_args(speculative_algorithm="DFLASH"):
        rehearsal = cuda_sampling_batch(
            [SamplingParams(top_p=0.95)] * batch_size, None, vocab_size
        )
        inputs = dict(
            candidates=candidates, target_logits=logits, sampling_info=rehearsal
        )
        with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False):
            worker._measure_sampling_peak(
                **inputs
            )  # noqa: leading-underscore  # initialize native buffers
            native_peak = DFlashWorkerV2._measure_sampling_peak(
                worker, **inputs
            )  # noqa: leading-underscore  # native baseline
            measured_peak = worker._measure_sampling_peak(
                **inputs
            )  # noqa: leading-underscore  # startup budget
        assert measured_peak <= native_peak
        resources = get_resources()
        saved = resources.graph_pool_borrow, resources.graph_memory_pool
        resources.graph_pool_borrow = resources.graph_memory_pool = None
        graph = torch.cuda.CUDAGraph()
        try:
            with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True):
                pool_id = pool.get_or_create_global_graph_memory_pool(torch.cuda)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph, pool=pool_id, stream=stream):
                    scratch = torch.empty(
                        pool_mib << 20, dtype=torch.uint8, device="cuda"
                    )
                    scratch.fill_(7)
                    del scratch
                torch.cuda.synchronize()
                assert pool.graph_pool_borrow_enabled()
                assert pool.graph_pool_borrow_largest_run() == pool_mib << 20
                worker._measure_sampling_peak(
                    **inputs
                )  # noqa: leading-underscore  # actual borrowed prewarm
                peaks = {}
                for case, params in cases.items():
                    top_ks = [p.top_k for p in params]
                    draft.max_top_k = max(top_ks)
                    draft.uniform_top_k_value = (
                        top_ks[0] if len(set(top_ks)) == 1 else None
                    )
                    seeded_rows = [p.sampling_seed is not None for p in params]
                    sampling = cuda_sampling_batch(
                        params, seeds if any(seeded_rows) else None, vocab_size
                    )
                    sampling.rows_with_seed = seeded_rows if any(seeded_rows) else None
                    worker.target_worker.verify_requests = verify_reqs(params)
                    with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False):
                        verify()
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        eager = verify()
                        peak = torch.cuda.max_memory_allocated() - base
                        peaks[case] = round(peak / (1 << 20), 2)
                        assert peak <= native_peak, (case, peak, native_peak)
                    outputs = verify()
                    if any(seeded_rows):
                        for actual, expected in zip(outputs, eager, strict=True):
                            assert torch.equal(actual, expected)
                    saved_outputs = tuple(t.clone() for t in outputs)
                    with pool.graph_pool_replay_scope():
                        graph.replay()
                    torch.cuda.synchronize()
                    for actual, expected in zip(outputs, saved_outputs, strict=True):
                        assert torch.equal(actual, expected)
                state = (
                    pool._get_graph_pool_borrow_state()
                )  # noqa: leading-underscore  # native diagnostics
                assert state.mem_pool is not None and state.largest_logged_borrow > 0
                print(
                    f"POOL_CHECK batch={batch_size} block={block_size} vocab={vocab_size} "
                    f"pool={pool_mib} native={native_peak / (1 << 20):.2f} peaks_MiB={peaks}"
                )
        finally:
            if resources.graph_pool_borrow is not None:
                pool._teardown_borrow_pool()  # noqa: leading-underscore  # native teardown
            del graph
            torch.cuda.synchronize()
            resources.graph_pool_borrow, resources.graph_memory_pool = saved
