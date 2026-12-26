# SPDX-License-Identifier: Apache-2.0
"""Engine defaults: the talker's attention backend and the decode graph per stage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs

import sglang_omni.models.nemotron_voicechat.engine_builder as engine_builder
from sglang_omni.models.nemotron_voicechat.duplex_stages import (
    TalkerBuilder,
    ThinkerBuilder,
)
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)


def generation_defaults_on(
    monkeypatch: pytest.MonkeyPatch,
    builder,
    *,
    is_cuda: bool,
    sm_version: int | None,
    is_xpu: bool = False,
    is_npu: bool = False,
) -> dict:
    monkeypatch.setattr(engine_builder.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(engine_builder.current_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(
        engine_builder, "get_visible_gpu_sm_version", lambda gpu_id: sm_version
    )
    builder.gpu_id = 0
    return builder.generation_defaults(dtype="bfloat16")


@pytest.mark.parametrize(
    ("is_cuda", "sm_version", "expected_backend"),
    [
        pytest.param(True, 90, None, id="sm90-fa3"),
        pytest.param(True, 100, "triton", id="sm100-trtllm-mha"),
        pytest.param(True, 120, "triton", id="sm120-flashinfer"),
        pytest.param(False, None, None, id="non-cuda"),
    ],
)
def test_talker_default_attention_backend(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    sm_version: int | None,
    expected_backend: str | None,
) -> None:
    builder = engine_builder.NemotronVoiceChatTalkerEngineBuilder()
    defaults = generation_defaults_on(
        monkeypatch, builder, is_cuda=is_cuda, sm_version=sm_version
    )

    assert defaults.get("attention_backend") == expected_backend


@pytest.mark.parametrize(
    "builder_class",
    [engine_builder.NemotronVoiceChatTalkerEngineBuilder, TalkerBuilder],
)
@pytest.mark.parametrize("is_npu", [False, True])
def test_talker_ascend_prefill(
    monkeypatch: pytest.MonkeyPatch, builder_class: type, is_npu: bool
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_npu", lambda: is_npu)
    backend = SimpleNamespace(use_native_sdpa=False)
    worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=backend))
    builder_class().setup_model(
        model_worker=worker,
        checkpoint_dir=None,
        device=None,
        gpu_id=0,
        server_args=None,
    )
    assert backend.use_native_sdpa is is_npu


def test_operator_attention_backend_overrides_talker_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = engine_builder.NemotronVoiceChatTalkerEngineBuilder()
    defaults = generation_defaults_on(
        monkeypatch, builder, is_cuda=True, sm_version=120
    )

    overrides = build_generation_batch_overrides(
        **defaults, server_args_overrides={"attention_backend": "flashinfer"}
    )

    assert overrides["attention_backend"] == "flashinfer"


def test_duplex_talker_keeps_triton_on_hopper(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = generation_defaults_on(
        monkeypatch, TalkerBuilder(), is_cuda=True, sm_version=90
    )

    assert defaults["attention_backend"] == "triton"


@pytest.mark.parametrize(
    ("is_cuda", "is_xpu", "sm_version"),
    [
        pytest.param(True, False, 90, id="sm90"),
        pytest.param(True, False, 120, id="sm120"),
        pytest.param(False, True, None, id="xpu"),
    ],
)
def test_only_the_talker_captures_decode_graphs_on_cuda_and_xpu(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    is_xpu: bool,
    sm_version: int | None,
) -> None:
    thinker = generation_defaults_on(
        monkeypatch,
        engine_builder.NemotronVoiceChatEngineBuilder(),
        is_cuda=is_cuda,
        sm_version=sm_version,
        is_xpu=is_xpu,
    )
    talker = generation_defaults_on(
        monkeypatch,
        engine_builder.NemotronVoiceChatTalkerEngineBuilder(),
        is_cuda=is_cuda,
        sm_version=sm_version,
        is_xpu=is_xpu,
    )

    assert thinker["disable_cuda_graph"] is True
    assert talker["disable_cuda_graph"] is False


def test_talker_decodes_eagerly_off_cuda_and_xpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    talker = generation_defaults_on(
        monkeypatch,
        engine_builder.NemotronVoiceChatTalkerEngineBuilder(),
        is_cuda=False,
        sm_version=None,
    )

    assert talker["disable_cuda_graph"] is True


@pytest.mark.parametrize("builder_class", [ThinkerBuilder, TalkerBuilder])
def test_duplex_stages_capture_decode_graphs_only_on_cuda_and_xpu(
    monkeypatch: pytest.MonkeyPatch, builder_class
) -> None:
    on_cuda = generation_defaults_on(
        monkeypatch, builder_class(), is_cuda=True, sm_version=90
    )
    on_xpu = generation_defaults_on(
        monkeypatch, builder_class(), is_cuda=False, sm_version=None, is_xpu=True
    )
    off_cuda_and_xpu = generation_defaults_on(
        monkeypatch, builder_class(), is_cuda=False, sm_version=None
    )

    assert on_cuda["disable_cuda_graph"] is False
    assert on_cuda["cuda_graph_backend_prefill"] == CudaGraphBackend.DISABLED
    assert on_xpu["disable_cuda_graph"] is False
    assert off_cuda_and_xpu["disable_cuda_graph"] is True


@pytest.mark.parametrize(
    "builder_class",
    [engine_builder.NemotronVoiceChatTalkerEngineBuilder, TalkerBuilder],
)
def test_talker_keeps_one_full_kv_pool(builder_class: type) -> None:
    server_args = ServerArgs(model_path="dummy")
    assert resolved_view(server_args).disable_hybrid_swa_memory is False

    builder_class().customize_server_args(server_args)

    assert resolved_view(server_args).disable_hybrid_swa_memory is True


@pytest.mark.parametrize("builder_class", [ThinkerBuilder, TalkerBuilder])
def test_ascend_duplex_requires_paged_attention(
    monkeypatch: pytest.MonkeyPatch, builder_class: type
) -> None:
    builder = builder_class()
    defaults = generation_defaults_on(
        monkeypatch, builder, is_cuda=False, sm_version=None, is_npu=True
    )
    assert defaults["attention_backend"] == "ascend"
    assert defaults["page_size"] == 128
    with pytest.raises(ValueError, match="requires paged KV"):
        builder.validate_before_infrastructure(
            ServerArgs(model_path="dummy", page_size=1)
        )
