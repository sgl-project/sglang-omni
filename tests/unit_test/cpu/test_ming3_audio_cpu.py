# SPDX-License-Identifier: Apache-2.0
"""CPU contract of the Ming-3.0-audio stages.

Every case monkeypatches ``current_platform`` instead of reading the host, so
both the CPU and the accelerator branch are checked wherever this file runs and
the CUDA defaults stay pinned (RFC #1310: "Preserve existing CUDA behavior").
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from sglang_omni import platforms


class ConvWeightRecorder:
    """Stands in for the attention's cached short-convolution view."""

    def __init__(self) -> None:
        self.refreshed: list[nn.Parameter] = []

    def refresh_conv_weights(self, weight: nn.Parameter) -> None:
        self.refreshed.append(weight)


def fake_kda_thinker(layer_group_size: int, layer_count: int) -> SimpleNamespace:
    """A thinker shaped only where the dtype pass reaches into it."""
    layers = []
    for _ in range(layer_count):
        layers.append(
            SimpleNamespace(
                attention=SimpleNamespace(
                    o_proj=SimpleNamespace(
                        weight=torch.zeros(2, 2, dtype=torch.bfloat16)
                    ),
                    qkv_conv1d=SimpleNamespace(
                        weight=nn.Parameter(
                            torch.zeros(6, 1, 4, dtype=torch.float32),
                            requires_grad=False,
                        )
                    ),
                    attn=ConvWeightRecorder(),
                )
            )
        )
    return SimpleNamespace(layers=layers, layer_group_size=layer_group_size)


def thinker_overrides(
    monkeypatch, *, is_cpu: bool, declared: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the server-args overrides the thinker stage would build."""
    from sglang_omni.models.ming3_audio import stages

    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: is_cpu)

    captured: dict[str, Any] = {}

    class StopBeforeEngine(Exception):
        pass

    def fake_build_server_args(model_path: str, **kwargs: Any) -> Any:
        captured.update(kwargs)
        raise StopBeforeEngine

    monkeypatch.setattr(stages, "build_sglang_server_args", fake_build_server_args)
    with pytest.raises(StopBeforeEngine):
        # device=None, because the device resolver reads the real host and
        # refuses a spec it cannot provide; only the override matters here.
        stages.create_thinker_executor(
            "/nonexistent/ming3-audio",
            max_seq_len=512,
            enable_async_decode=False,
            server_args_overrides=declared,
        )
    return captured


def test_the_cpu_thinker_stage_turns_the_decode_graph_off(monkeypatch):
    """The stage default asks for a decode graph. A CPU engine cannot record
    one, and the stage default would otherwise only fail during capture, after
    the whole thinker has been loaded.
    """
    overrides = thinker_overrides(monkeypatch, is_cpu=True)

    assert overrides["disable_cuda_graph"] is True


def test_an_accelerator_thinker_stage_still_decides_the_graph_itself(monkeypatch):
    """The CPU branch must not reach the accelerator path, where the stage
    config — not this override — owns ``disable_cuda_graph``.
    """
    overrides = thinker_overrides(monkeypatch, is_cpu=False)

    assert "disable_cuda_graph" not in overrides
    assert "max_total_tokens" not in overrides


def test_the_cpu_thinker_stage_caps_the_kv_pool_at_its_admission_limit(monkeypatch):
    """A CPU engine sizes the KV pool from free host RAM, which reserved 427 GB
    on a 1 TB host for a stage that admits 8 requests of 8192 tokens.
    """
    overrides = thinker_overrides(
        monkeypatch, is_cpu=True, declared={"max_running_requests": 8}
    )

    assert overrides["max_total_tokens"] == 512 * 8


def test_a_declared_token_cap_outranks_the_cpu_default(monkeypatch):
    """The cap is a default for an unconfigured CPU host, not a ceiling: a
    config file that names its own budget keeps it.
    """
    overrides = thinker_overrides(
        monkeypatch,
        is_cpu=True,
        declared={"max_running_requests": 8, "max_total_tokens": 4096},
    )

    assert overrides["max_total_tokens"] == 4096


def test_cpu_stage_defaults_leave_the_talker_graph_off(monkeypatch):
    """The talker builds its decode graph during construction, so a CPU host
    has to decide before serving rather than at the first request.
    """
    from sglang_omni.models.ming3_audio import config

    monkeypatch.setattr(config.current_platform, "is_cpu", lambda: True)
    stages = {stage.name: stage for stage in config.default_stages()}

    assert stages["talker"].factory.enable_cuda_graph is False
    # The thinker's KV pool keeps its fraction: a byte budget is refused for
    # hybrid linear-attention models (OmniKVCacheConfigurator), and a token cap
    # is refused beside one (tests/unit_test/pipeline/test_kv_budget_contract).
    assert stages["thinker"].engine.mem_fraction_static == 0.93
    assert stages["thinker"].engine.max_total_tokens is None


def test_accelerator_stage_defaults_keep_the_talker_graph(monkeypatch):
    """Same defaults read on an accelerator: the graph stays on."""
    from sglang_omni.models.ming3_audio import config

    monkeypatch.setattr(config.current_platform, "is_cpu", lambda: False)
    stages = {stage.name: stage for stage in config.default_stages()}

    assert stages["talker"].factory.enable_cuda_graph is True


def test_kda_short_convolutions_take_their_layer_activation_dtype():
    """SGLang allocates the KDA short convolution in float32, which the CPU
    convolution kernel does not implement; the softmax layers have no such
    convolution and must be left alone.
    """
    from sglang.srt.models.bailing_moe_v3 import is_linear_layer

    from sglang_omni.modules.ming_audio.thinker import (
        cast_short_convolutions_to_activation_dtype,
    )

    group_size, layer_count = 4, 8
    model = fake_kda_thinker(group_size, layer_count)

    cast_short_convolutions_to_activation_dtype(model)

    linear_indices = [
        index for index in range(layer_count) if is_linear_layer(index, group_size)
    ]
    assert linear_indices == [0, 1, 2, 4, 5, 6]
    for index, layer in enumerate(model.layers):
        attention = layer.attention
        if index in linear_indices:
            assert attention.qkv_conv1d.weight.dtype == torch.bfloat16
            assert attention.attn.refreshed == [attention.qkv_conv1d.weight]
        else:
            assert attention.qkv_conv1d.weight.dtype == torch.float32
            assert attention.attn.refreshed == []


def test_a_cpu_talker_forks_no_device_generator():
    """``fork_rng`` defaults to the CUDA device type, so a CPU talker that
    passed its own device would ask a CUDA-less build for a CUDA generator.
    """
    from sglang_omni.models.ming3_audio.talker import rng_fork_devices

    assert rng_fork_devices(torch.device("cpu")) == []
    assert rng_fork_devices(torch.device("cuda", 1)) == [torch.device("cuda", 1)]
