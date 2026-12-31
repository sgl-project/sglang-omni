# SPDX-License-Identifier: Apache-2.0
"""Base-runner install_sampling_seeds: wire a request seed to the sampler."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.platforms import current_platform
from sglang_omni.sampling.seed import derive_sampling_seed
from tests.unit_test.fixtures.accelerator import require_cuda

if current_platform.is_cuda():
    from flashinfer.sampling import top_k_top_p_sampling_from_probs
else:
    top_k_top_p_sampling_from_probs = None

VOCAB_SIZE = 3072


def req(seed: int | None, request_id: str = "req") -> SimpleNamespace:
    sp = SimpleNamespace(sampling_seed=seed)
    return SimpleNamespace(
        request_id=request_id,
        data=SimpleNamespace(req=SimpleNamespace(sampling_params=sp)),
    )


def seed_runner() -> ModelRunner:
    runner = object.__new__(ModelRunner)
    runner.sampling_seed_batch_key = ()
    runner.sampling_seed_batch_tensor = None
    return runner


def make_forward_batch(
    sampling_seed: torch.Tensor | None = None,
    *,
    top_p: bool = False,
    top_k: bool = False,
    min_p: bool = False,
    device: str = "cpu",
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_info=SimpleNamespace(
            device=device,
            sampling_seed=sampling_seed,
            rows_with_seed=None,
            need_top_p_sampling=top_p,
            need_top_k_sampling=top_k,
            need_min_p_sampling=min_p,
        )
    )


@pytest.mark.parametrize("min_p", [False, True])
def test_mixed_batch_uses_a_rank_shared_fallback_only_when_seeded(min_p: bool) -> None:
    runner = seed_runner()
    batch = make_forward_batch(min_p=min_p)
    requests = [req(42, "seeded"), req(None, "unseeded")]
    runner.install_sampling_seeds(batch, requests)
    seeds = batch.sampling_info.sampling_seed
    assert seeds.dtype == torch.long
    assert seeds.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "unseeded"),
    ]
    assert requests[1].data.req.sampling_params.sampling_seed is None

    unseeded = make_forward_batch(min_p=min_p)
    runner.install_sampling_seeds(unseeded, [req(None), req(None)])
    assert unseeded.sampling_info.sampling_seed is None


@pytest.mark.parametrize("min_p", [False, True])
def test_does_not_clobber_subclass_installed_seed(min_p: bool) -> None:
    preset = torch.tensor([1, 2])
    batch = make_forward_batch(sampling_seed=preset, min_p=min_p)
    seed_runner().install_sampling_seeds(batch, [req(42), req(42)])
    assert batch.sampling_info.sampling_seed is preset


def test_installs_seeded_top_k_and_top_p_on_flashinfer() -> None:
    runner = seed_runner()
    batch = make_forward_batch(top_p=True, top_k=True)
    with get_context().override_server_args(sampling_backend="flashinfer"):
        runner.install_sampling_seeds(batch, [req(42)])
    assert int(batch.sampling_info.sampling_seed[0]) == 42


def test_seed_tensor_cache_tracks_normalized_seeds_and_batch_changes() -> None:
    runner = seed_runner()
    first, second = req(-1, "first"), req(1 << 40, "second")

    def install(*requests: SimpleNamespace) -> torch.Tensor:
        batch = make_forward_batch()
        runner.install_sampling_seeds(batch, list(requests))
        return batch.sampling_info.sampling_seed

    seeds = install(first, second)
    assert seeds.tolist() == [2**31 - 1, 0]
    assert second.data.req.sampling_params.sampling_seed == 0
    assert install(first, second) is seeds
    assert install(req(42, "first"), second).tolist() == [42, 0]
    assert install(second).tolist() == [0]


@pytest.mark.accelerator
@pytest.mark.serial
def test_installs_cuda_seeds_without_a_host_wait() -> None:
    require_cuda()
    runner = seed_runner()
    batch = make_forward_batch(device="cuda")
    requests = [req(42, "seeded"), req(None, "unseeded")]
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        runner.install_sampling_seeds(batch, requests)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    assert batch.sampling_info.sampling_seed.is_cuda
    assert batch.sampling_info.sampling_seed.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "unseeded"),
    ]


def test_replaces_seeds_the_batch_builder_filled() -> None:
    """Seeds the batch builder filled give way to masked user seeds and rank-shared unseeded seeds."""
    seeds_by_rank = []
    for filler_seed in (11, 12):
        requests = [req(-1, "negative"), req(1 << 40, "wide"), req(None, "unseeded")]
        forward_batch = SimpleNamespace(
            sampling_info=SamplingBatchInfo(
                temperatures=torch.full((3, 1), 0.9),
                top_ps=torch.ones(3),
                top_ks=torch.full((3,), 50, dtype=torch.int32),
                min_ps=torch.zeros(3),
                is_all_greedy=False,
                is_any_greedy=False,
                need_top_p_sampling=False,
                need_top_k_sampling=True,
                need_min_p_sampling=False,
                vocab_size=VOCAB_SIZE,
                sampling_seed=torch.tensor(
                    [-1, 1 << 40, filler_seed], dtype=torch.long
                ),
                rows_with_seed=[True, True, False],
                device="cpu",
            )
        )
        seed_runner().install_sampling_seeds(forward_batch, requests)
        seeds_by_rank.append(forward_batch.sampling_info.sampling_seed.tolist())
    assert (
        seeds_by_rank[0]
        == seeds_by_rank[1]
        == [
            2**31 - 1,
            0,
            derive_sampling_seed("sglang-omni-unseeded-row", "unseeded"),
        ]
    )


@pytest.mark.accelerator
def test_a_pytorch_draw_after_a_flashinfer_sample_is_independent_of_it() -> None:
    """A draft verify's acceptance uniform drawn right after the prefill's FlashInfer sample repeated that sample's uniform, so the first verify round under-accepted."""
    if top_k_top_p_sampling_from_probs is None:
        pytest.skip("FlashInfer sampling requires the CUDA backend")
    else:
        require_cuda()
    vocab_size = 1000
    uniform_probs = torch.full((1, vocab_size), 1 / vocab_size, device="cuda")
    repeats = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(0)
        for _ in range(200):
            token_id = int(
                top_k_top_p_sampling_from_probs(
                    uniform_probs, vocab_size, 1.0, filter_apply_order="joint"
                )
            )
            next_uniform = float(torch.rand(1, device="cuda"))
            repeats += token_id == int(next_uniform * vocab_size)
    assert repeats < 10
