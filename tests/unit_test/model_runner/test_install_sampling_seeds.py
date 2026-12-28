# SPDX-License-Identifier: Apache-2.0
"""Base-runner install_sampling_seeds: wire a request seed to the sampler."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.platforms import current_platform
from sglang_omni.sampling.seed import derive_sampling_seed, resolve_row_seed

if current_platform.is_cuda():
    from flashinfer.sampling import top_k_top_p_sampling_from_probs
else:
    pass

VOCAB_SIZE = 3072


@pytest.fixture(autouse=True)
def published_config() -> Iterator[None]:
    with get_context().override_server_args(enable_deterministic_inference=False):
        yield


def req(seed, request_id="req"):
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


def make_fb(
    sampling_seeds=None, *, top_p=False, top_k=False, min_p=False, device="cpu"
):
    return SimpleNamespace(
        sampling_info=SimpleNamespace(
            device=device,
            sampling_seeds=sampling_seeds,
            facts=SamplingFacts(need_top_p=top_p, need_top_k=top_k, need_min_p=min_p),
        )
    )


def test_installs_per_row_seeds_and_noops_without_one():
    runner = seed_runner()
    # seeded rows -> per-row int64 seed tensor; mixed unseeded rows get a
    # rank-shared fallback derived from the request id.
    fb = make_fb()
    requests = [req(42, "seeded"), req(None, "unseeded")]
    runner.install_sampling_seeds(fb, requests)
    ss = fb.sampling_info.sampling_seeds
    assert isinstance(ss, torch.Tensor) and ss.dtype == torch.long
    assert int(ss[0]) == 42 and ss.shape == (2,)
    assert int(ss[1]) == derive_sampling_seed("sglang-omni-unseeded-row", "unseeded")
    assert fb.sampling_info.facts.seeded
    assert requests[1].data.req.sampling_params.sampling_seed is None
    # no seed anywhere -> left unseeded (preserves random sampling)
    fb2 = make_fb()
    runner.install_sampling_seeds(fb2, [req(None), req(None)])
    assert fb2.sampling_info.sampling_seeds is None


@pytest.mark.parametrize("min_p", [False, True])
def test_keeps_the_seeds_of_deterministic_inference(min_p: bool) -> None:
    """Deterministic inference seeds every row itself, and other seeds would change its output."""
    runner = seed_runner()
    preset = torch.tensor([42, 42])
    fb = make_fb(sampling_seeds=preset, min_p=min_p)
    with get_context().override_server_args(enable_deterministic_inference=True):
        runner.install_sampling_seeds(fb, [req(42), req(None)])
    assert fb.sampling_info.sampling_seeds is preset


def test_installs_seeds_on_a_min_p_batch():
    """A seeded request shares a batch with a min_p one."""
    runner = seed_runner()
    fb = make_fb(min_p=True)
    runner.install_sampling_seeds(fb, [req(42, "seeded"), req(None, "min_p")])
    assert fb.sampling_info.sampling_seeds.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "min_p"),
    ]


def test_installs_seeded_top_k_and_top_p_on_flashinfer() -> None:
    runner = seed_runner()
    fb = make_fb(top_p=True, top_k=True)
    with get_context().override_server_args(sampling_backend="flashinfer"):
        runner.install_sampling_seeds(fb, [req(42)])
    assert int(fb.sampling_info.sampling_seeds[0]) == 42


def test_reuses_seed_tensor_while_batch_is_unchanged() -> None:
    runner = seed_runner()
    requests = [req(42, "first"), req(7, "second")]
    fb = make_fb()
    runner.install_sampling_seeds(fb, requests)
    fb_next = make_fb()
    runner.install_sampling_seeds(fb_next, requests)
    assert fb_next.sampling_info.sampling_seeds is fb.sampling_info.sampling_seeds


def test_reuses_seed_tensor_after_normalizing_an_out_of_range_seed() -> None:
    runner = seed_runner()
    requests = [req(-1, "negative"), req(1 << 40, "wide")]
    fb = make_fb()
    runner.install_sampling_seeds(fb, requests)
    assert fb.sampling_info.sampling_seeds.tolist() == [
        resolve_row_seed(-1),
        resolve_row_seed(1 << 40),
    ]
    fb_next = make_fb()
    runner.install_sampling_seeds(fb_next, requests)
    assert fb_next.sampling_info.sampling_seeds is fb.sampling_info.sampling_seeds


def test_rebuilds_seed_tensor_when_batch_changes() -> None:
    runner = seed_runner()
    first, second = req(42, "first"), req(7, "second")
    runner.install_sampling_seeds(make_fb(), [first, second])
    fb = make_fb()
    runner.install_sampling_seeds(fb, [second])
    assert fb.sampling_info.sampling_seeds.tolist() == [7]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_installs_cuda_seeds_without_a_host_wait() -> None:
    runner = seed_runner()
    fb = make_fb(device="cuda")
    torch.cuda._sleep(1_000_000_000)  # noqa: leading-underscore  # upstream name
    runner.install_sampling_seeds(fb, [req(42, "seeded"), req(None, "unseeded")])
    assert not torch.cuda.current_stream().query()
    assert fb.sampling_info.sampling_seeds.tolist() == [
        42,
        derive_sampling_seed("sglang-omni-unseeded-row", "unseeded"),
    ]


def test_replaces_the_seeds_of_the_batch() -> None:
    """The batch seeds every unseeded row with 0, so two of them would draw the same tokens."""
    requests = [
        req(-1, "negative"),
        req(1 << 40, "wide"),
        req(None, "first"),
        req(None, "second"),
    ]
    forward_batch = SimpleNamespace(
        sampling_info=SamplingBatchInfo(
            vocab_size=VOCAB_SIZE,
            device="cpu",
            temperatures=torch.full((4, 1), 0.9),
            top_ps=torch.ones(4),
            top_ks=torch.full((4,), 50, dtype=torch.int32),
            min_ps=torch.zeros(4),
            sampling_seeds=torch.tensor([-1, 1 << 40, 0, 0], dtype=torch.long),
            facts=SamplingFacts(need_top_k=True, seeded=True),
        )
    )
    seed_runner().install_sampling_seeds(forward_batch, requests)
    assert forward_batch.sampling_info.sampling_seeds.tolist() == [
        resolve_row_seed(-1),
        resolve_row_seed(1 << 40),
        derive_sampling_seed("sglang-omni-unseeded-row", "first"),
        derive_sampling_seed("sglang-omni-unseeded-row", "second"),
    ]


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
def test_a_pytorch_draw_after_a_flashinfer_sample_is_independent_of_it() -> None:
    """A draft verify's acceptance uniform drawn right after the prefill's FlashInfer sample repeated that sample's uniform, so the first verify round under-accepted."""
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
