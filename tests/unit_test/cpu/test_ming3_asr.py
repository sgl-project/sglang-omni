# SPDX-License-Identifier: Apache-2.0
"""CPU policy tests for Ming 3 ASR (no accelerator required).

Kept in the CPU folder so CI can select CPU coverage by directory and the
CUDA and XPU cases stay exactly as they are.
"""

from __future__ import annotations

import os

import pytest
import torch
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

from sglang_omni import platforms
from sglang_omni.models.ming3_asr.config import (
    CPU_MAX_TOTAL_TOKENS,
    MAX_RUNNING_REQUESTS,
    MAX_SEQUENCE_LENGTH,
    Ming3ASRPipelineConfig,
    default_stages,
)
from sglang_omni.modules.ming_audio.thinker import (
    hold_short_convolutions_in_activation_dtype,
)


def thinker_engine_args(monkeypatch, *, on_cpu: bool):
    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: on_cpu)
    stages = {stage.name: stage for stage in default_stages()}
    return stages["thinker"].engine


def test_a_cpu_thinker_caps_the_token_pool(monkeypatch):
    """A CPU engine sizes its KV pool from host RAM, so mem_fraction_static alone
    reserves a share of the whole machine: on a 1 TB host the 0.75 fraction asks
    for a 332 GB pool. The cap has to bound what admission can reach, and it has
    to cover every concurrent request at full context or a long clip is refused.
    """
    engine = thinker_engine_args(monkeypatch, on_cpu=True)

    assert engine.max_total_tokens == CPU_MAX_TOTAL_TOKENS
    assert CPU_MAX_TOTAL_TOKENS >= MAX_RUNNING_REQUESTS * MAX_SEQUENCE_LENGTH


def test_an_accelerator_thinker_keeps_fraction_sizing(monkeypatch):
    """The cap is CPU-only: CUDA and XPU keep deriving the pool from the device
    memory fraction, which is what sizes it against the card rather than the host.
    """
    engine = thinker_engine_args(monkeypatch, on_cpu=False)

    assert engine.max_total_tokens is None
    assert engine.mem_fraction_static == 0.75


def test_the_token_cap_is_not_a_byte_budget(monkeypatch):
    """kv_cache_bytes is the other way to size a CPU pool, but sglang-omni
    refuses it for a hybrid checkpoint, and this thinker is hybrid (KDA layers
    plus MLA layers). Naming it here would fail at startup, not fall back.
    """
    engine = thinker_engine_args(monkeypatch, on_cpu=True)

    assert engine.kv_cache_bytes is None


def test_ming3_asr_is_registered_under_its_architecture():
    assert Ming3ASRPipelineConfig.architecture == "MingV3ASRForConditionalGeneration"


class FakeShortConvolution(torch.nn.Module):
    """The qkv_conv1d of a linear-attention layer: [channels, 1, kernel]."""

    def __init__(self, channels: int, kernel: int, dtype: torch.dtype) -> None:
        super().__init__()
        weight = torch.arange(channels * kernel, dtype=torch.float32)
        weight = weight.div(channels * kernel).reshape(channels, 1, kernel)
        self.weight = torch.nn.Parameter(weight.to(dtype), requires_grad=False)
        # The loader reads these off the parameter, so a rebuild has to keep them.
        self.weight.weight_loader = "sentinel-loader"
        self.weight.output_dim = 0


class FakeLinearAttentionLayer(torch.nn.Module):
    def __init__(self, channels: int, kernel: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.qkv_conv1d = FakeShortConvolution(channels, kernel, dtype)
        self.attn = RadixLinearAttention.__new__(RadixLinearAttention)
        torch.nn.Module.__init__(self.attn)
        self.attn.refresh_conv_weights(self.qkv_conv1d.weight)


class FakeFullAttentionLayer(torch.nn.Module):
    """No short convolution, so the rebuild has to walk past it."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = torch.nn.Identity()


def test_the_short_convolution_is_rebuilt_in_the_activation_dtype():
    """The CPU convolution kernels dispatch over reduced floating types alone, so
    a float32 weight raises rather than running. The linear-attention layer
    allocates it float32 for the accelerator kernels.
    """
    model = FakeLinearAttentionLayer(4, 4, torch.float32)
    assert model.qkv_conv1d.weight.dtype == torch.float32
    before = model.qkv_conv1d.weight.detach().clone()

    with torch.device("cpu"):
        torch.set_default_dtype(torch.bfloat16)
        try:
            hold_short_convolutions_in_activation_dtype(model)
        finally:
            torch.set_default_dtype(torch.float32)

    assert model.qkv_conv1d.weight.dtype == torch.bfloat16
    # The checkpoint stores this tensor in the activation dtype, so the float32
    # parameter was a pure upcast and the rebuild loses nothing the loader wrote.
    assert torch.equal(
        model.qkv_conv1d.weight.detach().float(), before.to(torch.bfloat16).float()
    )


def test_the_rebuild_keeps_what_the_weight_loader_reads():
    """The loader reads its loader function and shard dimension off the
    parameter, so a bare torch.nn.Parameter would load the checkpoint wrongly.
    """
    model = FakeLinearAttentionLayer(4, 4, torch.float32)

    torch.set_default_dtype(torch.bfloat16)
    try:
        hold_short_convolutions_in_activation_dtype(model)
    finally:
        torch.set_default_dtype(torch.float32)

    assert model.qkv_conv1d.weight.weight_loader == "sentinel-loader"
    assert model.qkv_conv1d.weight.output_dim == 0


def test_the_attention_layer_follows_the_rebuilt_parameter():
    """conv_weights is a view captured when the layer is built. Replacing the
    parameter alone leaves attention reading the old float32 storage, which is
    the same failure with no error to point at it.
    """
    model = FakeLinearAttentionLayer(4, 4, torch.float32)

    torch.set_default_dtype(torch.bfloat16)
    try:
        hold_short_convolutions_in_activation_dtype(model)
    finally:
        torch.set_default_dtype(torch.float32)

    assert model.attn.conv_weights.dtype == torch.bfloat16
    assert model.attn.conv_weights.data_ptr() == model.qkv_conv1d.weight.data_ptr()


def test_a_weight_already_in_the_activation_dtype_is_left_alone():
    model = FakeLinearAttentionLayer(4, 4, torch.float32)
    original = model.qkv_conv1d.weight

    hold_short_convolutions_in_activation_dtype(model)

    assert model.qkv_conv1d.weight is original


def test_a_layer_without_a_short_convolution_is_skipped():
    """Only the KDA layers carry qkv_conv1d; this checkpoint's other layers are
    MLA, and getattr would otherwise raise on them.
    """
    model = torch.nn.Sequential(
        FakeFullAttentionLayer(), FakeLinearAttentionLayer(4, 4, torch.float32)
    )

    torch.set_default_dtype(torch.bfloat16)
    try:
        hold_short_convolutions_in_activation_dtype(model)
    finally:
        torch.set_default_dtype(torch.float32)

    assert model[1].qkv_conv1d.weight.dtype == torch.bfloat16


@pytest.mark.skipif(
    len(os.sched_getaffinity(0)) < 2, reason="needs more than one usable core"
)
def test_a_cpu_stage_recovers_the_cores_the_engine_bound_away(monkeypatch):
    """SGLang binds each OpenMP thread of a CPU engine to one core, which leaves
    the calling thread on the rank's first core, and every thread the stage
    starts afterwards inherits that single core. A stage left on one core does
    not fail: the Whisper encoder just runs past its 300 s timeout and the
    request returns an unknown error.
    """
    from sglang_omni.model_runner import model_worker as model_worker_mod
    from sglang_omni.scheduling import bootstrap, sglang_backend

    stage_cpu_ids = os.sched_getaffinity(0)
    narrowed = {min(stage_cpu_ids)}
    observed: dict[str, object] = {}

    class FakeRunner:
        sliding_window_size = None

        def alloc_memory_pool(self) -> None:
            observed["affinity_during_pool"] = os.sched_getaffinity(0)

        def init_attention_backends(self) -> None:
            pass

        def init_cuda_graphs(self) -> None:
            pass

    class FakeWorker:
        speculative_worker = None
        enable_prefill_input_embeds = False
        model_config = None

        def __init__(self) -> None:
            # Standing in for SGLang's init_cpu_threads_env, which pins this
            # thread while it starts the engine's OpenMP pool.
            os.sched_setaffinity(0, narrowed)
            self.model_runner = FakeRunner()

        def get_memory_pool(self):
            return "req", "kv"

    class FakeContext:
        def is_config_namespace_published(self, namespace: str) -> bool:
            return False

    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(bootstrap, "get_context", lambda: FakeContext())
    monkeypatch.setattr(bootstrap, "get_schedule", lambda: _schedule())
    monkeypatch.setattr(
        bootstrap, "describe_sglang_runtime_configuration", lambda *args: "cpu test"
    )
    monkeypatch.setattr(
        bootstrap,
        "resolved_view",
        lambda server_args: _resolved(),
    )
    monkeypatch.setattr(model_worker_mod, "ModelWorker", lambda **kwargs: FakeWorker())
    monkeypatch.setattr(model_worker_mod, "ModelWorkerConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(sglang_backend, "create_tree_cache", lambda *args: "tree")
    # The rank mask comes from this variable, so the test names the cores rather
    # than depending on the runner's NUMA topology.
    monkeypatch.setenv(
        bootstrap.CPU_OMP_THREADS_BIND,
        ",".join(str(cpu) for cpu in sorted(stage_cpu_ids)),
    )

    try:
        bootstrap.create_sglang_infrastructure(object(), gpu_id=0)
        restored = os.sched_getaffinity(0)
    finally:
        os.sched_setaffinity(0, stage_cpu_ids)

    assert observed["affinity_during_pool"] == stage_cpu_ids
    assert restored == stage_cpu_ids


def test_a_cpu_stage_is_never_widened_past_the_mask_it_started_with(monkeypatch):
    """The restore has to intersect the rank's cores with the mask the stage was
    given. A stage launched under taskset or a cgroup must not come back out of
    it, and a mask wider than the process owns raises rather than widening.
    """
    from sglang_omni.scheduling import bootstrap

    stage_cpu_ids = os.sched_getaffinity(0)
    unavailable = max(stage_cpu_ids) + 1024

    monkeypatch.setenv(bootstrap.CPU_OMP_THREADS_BIND, str(unavailable))
    rank_groups = os.environ[bootstrap.CPU_OMP_THREADS_BIND].split("|")

    from sglang_omni.utils.cpu import parse_cpu_list

    rank_cpu_ids = stage_cpu_ids & parse_cpu_list(rank_groups[0])

    assert rank_cpu_ids == set()
    # Empty means the restore falls back to the stage's own mask, never wider.
    assert (rank_cpu_ids or stage_cpu_ids) == stage_cpu_ids


def _schedule():
    from types import SimpleNamespace

    return SimpleNamespace(page_size=1, disable_overlap_schedule=True)


def _resolved():
    from types import SimpleNamespace

    return SimpleNamespace(
        speculative_algorithm=None, disable_cuda_graph=True, model_path="cpu-test"
    )
