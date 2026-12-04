# SPDX-License-Identifier: Apache-2.0
"""Base-runner _install_sampling_seeds: wire a request seed to the sampler."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import create_sampler
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.sglang_model_runner import (
    FlashInferSeededSampler,
    PyTorchSeededSampler,
    install_flashinfer_rng_range_reservation,
    register_flashinfer_seeded_sampler,
    register_pytorch_seeded_sampler,
)
from sglang_omni.platforms import current_platform
from sglang_omni.sampling.seed import derive_sampling_seed, resolve_row_seed

if current_platform.is_cuda():
    from flashinfer.sampling import top_k_top_p_sampling_from_probs
else:
    pass

VOCAB_SIZE = 3072
TOP_K = 50


def req(seed, request_id="req"):
    sp = SimpleNamespace(sampling_seed=seed)
    return SimpleNamespace(
        request_id=request_id,
        data=SimpleNamespace(req=SimpleNamespace(sampling_params=sp)),
    )


def seed_runner(sampler: object | None = None) -> ModelRunner:
    runner = object.__new__(ModelRunner)
    runner.sampling_seed_batch_key = ()
    runner.sampling_seed_batch_tensor = None
    runner.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(sampler=sampler))
    return runner


def make_fb(sampling_seed=None, *, top_p=False, top_k=False, min_p=False, device="cpu"):
    return SimpleNamespace(
        sampling_info=SimpleNamespace(
            device=device,
            sampling_seed=sampling_seed,
            need_top_p_sampling=top_p,
            need_top_k_sampling=top_k,
            need_min_p_sampling=min_p,
        )
    )


def test_installs_per_row_seeds_and_noops_without_one():
    runner = seed_runner()
    # seeded rows -> per-row int64 seed tensor; mixed unseeded rows get a
    # rank-shared fallback derived from the request id.
    fb = make_fb()
    requests = [req(42, "seeded"), req(None, "unseeded")]
    runner.install_sampling_seeds(fb, requests)
    ss = fb.sampling_info.sampling_seed
    assert isinstance(ss, torch.Tensor) and ss.dtype == torch.long
    assert int(ss[0]) == 42 and ss.shape == (2,)
    assert int(ss[1]) == derive_sampling_seed("sglang-omni-unseeded-row", "unseeded")
    assert requests[1].data.req.sampling_params.sampling_seed is None
    # no seed anywhere -> left unseeded (preserves random sampling)
    fb2 = make_fb()
    runner.install_sampling_seeds(fb2, [req(None), req(None)])
    assert fb2.sampling_info.sampling_seed is None


def test_does_not_clobber_subclass_installed_seed():
    runner = seed_runner()
    preset = torch.tensor([1, 2, 3])
    fb = make_fb(sampling_seed=preset)
    runner.install_sampling_seeds(fb, [req(42), req(42), req(42)])
    assert fb.sampling_info.sampling_seed is preset


def test_preinstalled_seed_requires_sampling_mode_contract():
    runner = seed_runner()
    preset = torch.tensor([1, 2])
    fb = make_fb(sampling_seed=preset, min_p=True)
    with pytest.raises(ValueError, match="min_p"):
        runner.install_sampling_seeds(fb, [req(42), req(42)])


def test_rejects_seeded_min_p_before_upstream_sampler():
    runner = seed_runner()
    with pytest.raises(ValueError, match="min_p"):
        runner.install_sampling_seeds(make_fb(min_p=True), [req(42)])


@pytest.mark.parametrize(
    "sampler_class", [FlashInferSeededSampler, PyTorchSeededSampler]
)
def test_installs_seeded_min_p_when_the_sampler_applies_it(sampler_class):
    """A seeded request can share a batch with a min_p one under either seeded sampler."""
    runner = seed_runner(object.__new__(sampler_class))
    fb = make_fb(min_p=True)
    runner.install_sampling_seeds(fb, [req(42, "seeded"), req(None, "min_p")])
    assert fb.sampling_info.sampling_seed.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "min_p"),
    ]


def test_installs_seeded_top_k_and_top_p_on_flashinfer() -> None:
    runner = seed_runner()
    fb = make_fb(top_p=True, top_k=True)
    with get_context().override_server_args(sampling_backend="flashinfer"):
        runner.install_sampling_seeds(fb, [req(42)])
    assert int(fb.sampling_info.sampling_seed[0]) == 42


def test_reuses_seed_tensor_while_batch_is_unchanged() -> None:
    runner = seed_runner()
    requests = [req(42, "first"), req(7, "second")]
    fb = make_fb()
    runner.install_sampling_seeds(fb, requests)
    fb_next = make_fb()
    runner.install_sampling_seeds(fb_next, requests)
    assert fb_next.sampling_info.sampling_seed is fb.sampling_info.sampling_seed


def test_reuses_seed_tensor_after_normalizing_an_out_of_range_seed() -> None:
    runner = seed_runner()
    requests = [req(-1, "negative"), req(1 << 40, "wide")]
    fb = make_fb()
    runner.install_sampling_seeds(fb, requests)
    assert fb.sampling_info.sampling_seed.tolist() == [
        resolve_row_seed(-1),
        resolve_row_seed(1 << 40),
    ]
    fb_next = make_fb()
    runner.install_sampling_seeds(fb_next, requests)
    assert fb_next.sampling_info.sampling_seed is fb.sampling_info.sampling_seed


def test_rebuilds_seed_tensor_when_batch_changes() -> None:
    runner = seed_runner()
    first, second = req(42, "first"), req(7, "second")
    runner.install_sampling_seeds(make_fb(), [first, second])
    fb = make_fb()
    runner.install_sampling_seeds(fb, [second])
    assert fb.sampling_info.sampling_seed.tolist() == [7]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_installs_cuda_seeds_without_a_host_wait() -> None:
    runner = seed_runner()
    fb = make_fb(device="cuda")
    torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
    runner.install_sampling_seeds(fb, [req(42, "seeded"), req(None, "unseeded")])
    assert not torch.cuda.current_stream().query()
    assert fb.sampling_info.sampling_seed.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "unseeded"),
    ]


def sampling_info_for(
    rows: int,
    sampling_seeds: list[int] | None,
    *,
    top_k: int = TOP_K,
    top_p: float = 1.0,
    min_ps: list[float] | None = None,
    sampling_mask_rows: list[int] | None = None,
) -> SamplingBatchInfo:
    min_ps = min_ps or [0.0] * rows
    return SamplingBatchInfo(
        temperatures=torch.full((rows, 1), 0.9, device="cuda"),
        top_ps=torch.full((rows,), top_p, device="cuda"),
        top_ks=torch.full((rows,), top_k, dtype=torch.int32, device="cuda"),
        min_ps=torch.tensor(min_ps, device="cuda"),
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_p_sampling=top_p < 1.0,
        need_top_k_sampling=True,
        need_min_p_sampling=any(min_ps),
        vocab_size=VOCAB_SIZE,
        sampling_seed=(
            None
            if sampling_seeds is None
            else torch.tensor(sampling_seeds, dtype=torch.long, device="cuda")
        ),
        sampling_mask_batch_indices=(
            None
            if sampling_mask_rows is None
            else torch.tensor(sampling_mask_rows, dtype=torch.long, device="cuda")
        ),
        device="cuda",
    )


def draw(
    sampling_backend: str,
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
) -> tuple[list[int], LogitsProcessorOutput]:
    rows = logits.shape[0]
    logits_output = LogitsProcessorOutput(next_token_logits=logits.clone())
    with (
        get_context().override_server_args(sampling_backend=sampling_backend),
        get_parallel().override(tp_group=SimpleNamespace(device_group=None)),
    ):
        token_ids = create_sampler()(
            logits_output,
            sampling_info,
            False,
            [0] * rows,
            [[] for _ in range(rows)],
            positions,
        )
    return token_ids.view(-1).tolist(), logits_output


def served_logits(rows: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(0)
    return (torch.randn(rows, VOCAB_SIZE, generator=generator) * 4).to(
        "cuda", torch.bfloat16
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_seeded_rows_draw_the_pytorch_backend_tokens_in_any_order() -> None:
    register_flashinfer_seeded_sampler()
    logits = served_logits(4)
    seeds = [11, 22, 33, 44]
    positions = torch.tensor([3, 17, 5, 40], device="cuda")
    reversed_rows = torch.tensor([3, 2, 1, 0], device="cuda")

    pytorch_tokens, _ = draw("pytorch", logits, sampling_info_for(4, seeds), positions)
    flashinfer_tokens, _ = draw(
        "flashinfer", logits, sampling_info_for(4, seeds), positions
    )
    reversed_tokens, _ = draw(
        "flashinfer",
        logits[reversed_rows],
        sampling_info_for(4, seeds[::-1]),
        positions[reversed_rows],
    )

    assert flashinfer_tokens == pytorch_tokens
    assert reversed_tokens == pytorch_tokens[::-1]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_unseeded_rows_draw_with_flashinfer_keeping_top_k_ties() -> None:
    register_flashinfer_seeded_sampler()
    rows = 64
    tied_tokens = {7, 300, 2048}
    logits = torch.full((rows, VOCAB_SIZE), -20.0, device="cuda")
    logits[:, sorted(tied_tokens)] = 10.0
    positions = torch.arange(rows, device="cuda")

    unseeded_tokens, _ = draw(
        "flashinfer", logits, sampling_info_for(rows, None, top_k=1), positions
    )
    seeded_tokens, _ = draw(
        "flashinfer",
        logits,
        sampling_info_for(rows, list(range(1, rows + 1)), top_k=1),
        positions,
    )

    assert set(unseeded_tokens) == tied_tokens
    assert len(set(seeded_tokens)) == 1
    assert set(seeded_tokens) <= tied_tokens


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_seeded_rows_return_the_pytorch_backend_sampling_mask() -> None:
    """A seeded FlashInfer batch that asks for the sampling mask gets the PyTorch
    backend's mask."""
    register_flashinfer_seeded_sampler()
    logits = served_logits(3)
    seeds = [11, 22, 33]
    positions = torch.tensor([3, 17, 5], device="cuda")

    pytorch_tokens, pytorch_output = draw(
        "pytorch",
        logits,
        sampling_info_for(3, seeds, sampling_mask_rows=[0, 2]),
        positions,
    )
    flashinfer_tokens, flashinfer_output = draw(
        "flashinfer",
        logits,
        sampling_info_for(3, seeds, sampling_mask_rows=[0, 2]),
        positions,
    )
    pytorch_mask = pytorch_output.sampling_mask_output
    flashinfer_mask = flashinfer_output.sampling_mask_output

    assert flashinfer_tokens == pytorch_tokens
    assert torch.equal(flashinfer_mask.token_ids, pytorch_mask.token_ids)
    assert torch.equal(flashinfer_mask.lengths, pytorch_mask.lengths)
    assert torch.equal(
        flashinfer_mask.selected_logprobs, pytorch_mask.selected_logprobs
    )
    assert torch.equal(flashinfer_mask.statuses, pytorch_mask.statuses)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_min_p_batches_keep_the_pytorch_backend_support_on_every_row() -> None:
    register_flashinfer_seeded_sampler()
    logits = torch.full((2, VOCAB_SIZE), float("-inf"), device="cuda")
    logits[:, :4] = torch.tensor([0.4, 0.3, 0.2, 0.1], device="cuda").log()
    positions = torch.tensor([3, 17], device="cuda")

    masks = {
        sampling_backend: draw(
            sampling_backend,
            logits,
            sampling_info_for(
                2,
                None,
                top_k=2,
                top_p=0.5,
                min_ps=[0.01, 0.0],
                sampling_mask_rows=[0, 1],
            ),
            positions,
        )[1].sampling_mask_output
        for sampling_backend in ("pytorch", "flashinfer")
    }

    assert masks["flashinfer"].lengths.tolist() == [2, 2]
    assert torch.equal(masks["flashinfer"].token_ids, masks["pytorch"].token_ids)
    assert torch.equal(masks["flashinfer"].lengths, masks["pytorch"].lengths)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_seeded_min_p_rows_keep_the_pytorch_backend_unseeded_support() -> None:
    """A seeded draw on either backend applies min_p and keeps the tokens the
    PyTorch backend keeps without a seed, after top-k and top-p."""
    register_flashinfer_seeded_sampler()
    register_pytorch_seeded_sampler()
    logits = torch.full((2, VOCAB_SIZE), float("-inf"), device="cuda")
    logits[:, :4] = torch.tensor([0.4, 0.3, 0.2, 0.1], device="cuda").log()
    positions = torch.tensor([3, 17], device="cuda")

    def support(sampling_backend: str, sampling_seeds: list[int] | None):
        tokens, logits_output = draw(
            sampling_backend,
            logits,
            sampling_info_for(
                2,
                sampling_seeds,
                top_k=4,
                top_p=0.75,
                min_ps=[0.6, 0.0],
                sampling_mask_rows=[0, 1],
            ),
            positions,
        )
        mask = logits_output.sampling_mask_output
        kept = [
            mask.token_ids[row, :length].tolist()
            for row, length in enumerate(mask.lengths.tolist())
        ]
        return tokens, kept

    _, unseeded_kept = support("pytorch", None)

    # note (wilsonzheng0327): at temperature 0.9 top-p keeps tokens 0-2 and min_p 0.6
    # of the top probability keeps 0-1.
    assert unseeded_kept == [[0, 1], [0, 1, 2]]
    for sampling_backend in ("flashinfer", "pytorch"):
        seeded_tokens, seeded_kept = support(sampling_backend, [11, 22])
        assert seeded_kept == unseeded_kept
        assert all(
            token in kept
            for token, kept in zip(seeded_tokens, seeded_kept, strict=True)
        )


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
def test_a_pytorch_draw_after_a_flashinfer_sample_is_independent_of_it() -> None:
    """A draft verify's acceptance uniform drawn right after the prefill's FlashInfer sample repeated that sample's uniform, so the first verify round under-accepted."""
    install_flashinfer_rng_range_reservation()
    vocab_size = 1000
    uniform_probs = torch.full((1, vocab_size), 1 / vocab_size, device="cuda")
    repeats = 0
    for _ in range(200):
        token_id = int(
            top_k_top_p_sampling_from_probs(
                uniform_probs, vocab_size, 1.0, filter_apply_order="joint"
            )
        )
        next_uniform = float(torch.rand(1, device="cuda"))
        # Inverse CDF of the uniform distribution: the token a repeated uniform would pick.
        repeats += token_id == int(next_uniform * vocab_size)
    assert repeats < 10
