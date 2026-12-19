# SPDX-License-Identifier: Apache-2.0
"""Engine option handling without model weights or CUDA initialization."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from torch import nn

import sglang_omni.models.nemotron_transcribe.engine_builder as engine_builder
import sglang_omni.models.nemotron_transcribe.stages as stages
import sglang_omni.models.weight_loader as weight_loader
from sglang_omni.models.nemotron_transcribe.config import (
    EncoderCompileMode,
    NemotronTranscribePipelineConfig,
)
from sglang_omni.models.nemotron_transcribe.engine_builder import (
    NemotronTranscribeEngineBuilder,
)
from sglang_omni.models.nemotron_transcribe.fp8_linear import (
    FP8_DTYPE,
    Fp8Linear,
    attach_fp8_linears,
)
from sglang_omni.models.nemotron_transcribe.hf_config import NemotronTranscribeConfig
from sglang_omni.models.nemotron_transcribe.mtp_draft import NemotronTranscribeMTPDraft
from sglang_omni.models.nemotron_transcribe.speech_transformer import (
    SpeechTransformerEncoder,
)
from sglang_omni.models.nemotron_transcribe.stages import (
    create_nemotron_transcribe_executor,
)
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)


def make_builder(
    compile_perception: bool = False, cuda_graphs: bool = False, tp_size: int = 1
) -> NemotronTranscribeEngineBuilder:
    configuration = NemotronTranscribePipelineConfig(model_path="unused")
    parameters = configuration.stages[0].factory.model_dump(exclude_none=True)
    parameters.pop("dtype")
    parameters.update(
        compile_perception=compile_perception,
        perception_cuda_graphs=cuda_graphs,
        mem_fraction_static=None,
        checkpoint_revision=None,
        tp_rank=0,
        tp_size=tp_size,
        nccl_port=None,
        mm_embedding_cache_size_bytes=None,
    )
    return NemotronTranscribeEngineBuilder(**parameters)


class RecordingEncoder(SpeechTransformerEncoder):
    def __init__(self) -> None:
        super().__init__(
            feat_in=4, d_model=16, n_heads=2, n_layers=1, subsampling_factor=2
        )
        self.dynamic_batches: bool | None = None

    def compile_layers(
        self, mode: EncoderCompileMode, cuda_graphs: bool, dynamic: bool
    ) -> None:
        self.dynamic_batches = dynamic


def test_decoder_defaults_keep_cuda_graphs_and_disable_compilation() -> None:
    defaults = make_builder().generation_defaults(dtype="bfloat16")
    assert defaults["enable_torch_compile"] is False
    assert defaults["disable_radix_cache"] is True


@pytest.mark.parametrize(
    ("device", "requested", "checkpoint_quantization", "sidecar", "expected_backend"),
    [
        ("npu:0", {}, {}, None, "ascend"),
        ("npu:0", {"moe_runner_backend": "auto"}, {}, None, "ascend"),
        ("npu:0", {"moe_runner_backend": "triton"}, {}, None, "triton"),
        ("npu:0", {"quantization": "modelslim"}, {}, None, None),
        ("npu:0", {}, {"quantization_config": {"quant_method": "fp8"}}, None, None),
        (
            "npu:0",
            {},
            {"compression_config": {"quant_method": "compressed-tensors"}},
            None,
            None,
        ),
        ("npu:0", {}, {}, "hf_quant_config.json", None),
        ("npu:0", {}, {}, "quant_model_description.json", None),
        ("npu:0", {"dtype": "float16"}, {}, None, None),
        ("npu:0", {"moe_a2a_backend": "ascend_ops"}, {}, None, None),
        ("npu:0", {"speculative_algorithm": "NEXTN"}, {}, None, None),
        ("cuda:0", {}, {}, None, None),
        (None, {}, {}, None, None),
    ],
)
def test_ascend_bf16_moe_default_is_scoped_to_unquantized_decoding(
    tmp_path: Path,
    device: str | None,
    requested: dict[str, str],
    checkpoint_quantization: dict[str, dict[str, str]],
    sidecar: str | None,
    expected_backend: str | None,
) -> None:
    builder = make_builder()
    builder.device = device
    builder.hf_config = NemotronTranscribeConfig(**checkpoint_quantization)
    builder.checkpoint_dir = str(tmp_path)
    if sidecar is not None:
        (tmp_path / sidecar).write_text("{}")
    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides=requested,
    )

    builder.adjust_overrides(overrides)

    assert overrides.get("moe_runner_backend") == expected_backend


def test_engine_revision_selects_the_checkpoint_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An engine revision used to be dropped, so a pinned MTP launch loaded the latest snapshot."""
    revision = "c17667641642c4265ff2b7037dd101b7d4567634"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "llm_config": {},
                "eos_token_id": [11],
                "perception": {},
                "pe_encoder_config": {},
            }
        )
    )
    downloads: list[tuple[str, str | None]] = []

    def download_snapshot(
        repo_id: str, *, local_files_only: bool, revision: str | None
    ) -> str:
        downloads.append((repo_id, revision))
        return str(tmp_path)

    monkeypatch.setattr(weight_loader, "snapshot_download", download_snapshot)
    monkeypatch.setattr(
        stages.NemotronTranscribeEngineBuilder,
        "build",
        lambda builder, model_path, **options: builder.resolve_checkpoint(model_path),
    )
    factory_options = (
        NemotronTranscribePipelineConfig(model_path="unused")
        .stages[0]
        .factory.model_dump(exclude_none=True)
    )
    stages.create_nemotron_transcribe_executor(
        "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        server_args_overrides={"revision": revision},
        **factory_options,
    )
    assert downloads == [("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", revision)]


def test_mtp_draft_stays_unregistered_without_speculative_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        engine_builder.ModelRegistry,
        "models",
        dict(engine_builder.ModelRegistry.models),
    )
    registered_draft = engine_builder.ModelRegistry.models.get(
        "NemotronHForCausalLMMTP"
    )
    builder = make_builder()
    builder.checkpoint_dir = "/checkpoints/nemotron"
    overrides: dict[str, object] = {"enable_mixed_chunk": True}
    builder.adjust_overrides(overrides)
    assert overrides == {"enable_mixed_chunk": True}
    assert builder.infra_kwargs() == {"tp_rank": 0, "nccl_port": None}
    assert (
        engine_builder.ModelRegistry.models.get("NemotronHForCausalLMMTP")
        is registered_draft
    )


@pytest.mark.parametrize(
    ("requested", "num_steps", "num_draft_tokens"),
    [
        ({"speculative_algorithm": "NEXTN"}, 3, 4),
        ({"speculative_algorithm": "EAGLE", "speculative_num_steps": 7}, 7, 8),
        (
            {
                "speculative_algorithm": "nextn",
                "revision": "c17667641642c4265ff2b7037dd101b7d4567634",
                "speculative_draft_model_revision": (
                    "c17667641642c4265ff2b7037dd101b7d4567634"
                ),
                "speculative_eagle_topk": 1,
                "speculative_num_steps": 2,
                "speculative_num_draft_tokens": 3,
                "enable_mixed_chunk": False,
            },
            2,
            3,
        ),
    ],
    ids=["defaults", "eagle-alias-with-steps", "explicit-chain"],
)
def test_supported_mtp_configurations_serve_the_bundled_draft(
    monkeypatch: pytest.MonkeyPatch,
    requested: dict[str, object],
    num_steps: int,
    num_draft_tokens: int,
) -> None:
    monkeypatch.setattr(
        engine_builder.ModelRegistry,
        "models",
        dict(engine_builder.ModelRegistry.models),
    )
    builder = make_builder()
    builder.checkpoint_dir = "/checkpoints/nemotron"
    overrides = dict(requested)
    builder.adjust_overrides(overrides)
    assert overrides["speculative_draft_model_path"] == "/checkpoints/nemotron"
    assert overrides["speculative_draft_model_revision"] is None
    assert overrides["speculative_eagle_topk"] == 1
    assert overrides["speculative_num_steps"] == num_steps
    assert overrides["speculative_num_draft_tokens"] == num_draft_tokens
    assert overrides["enable_mixed_chunk"] is False
    assert builder.infra_kwargs() == {
        "tp_rank": 0,
        "nccl_port": None,
        "supports_speculative_decoding": True,
    }
    assert (
        engine_builder.ModelRegistry.models["NemotronHForCausalLMMTP"]
        is NemotronTranscribeMTPDraft
    )


@pytest.mark.parametrize(
    ("requested", "message"),
    [
        ({"speculative_algorithm": "EAGLE3"}, "set speculative_algorithm NEXTN"),
        (
            {
                "speculative_algorithm": "NEXTN",
                "speculative_draft_model_path": "org/external-draft",
            },
            "leave speculative_draft_model_path unset",
        ),
        (
            {
                "speculative_algorithm": "NEXTN",
                "revision": "target-revision",
                "speculative_draft_model_revision": "draft-revision",
            },
            "set revision instead",
        ),
        (
            {"speculative_algorithm": "NEXTN", "speculative_eagle_topk": 4},
            "speculative_eagle_topk must be 1, got 4",
        ),
        (
            {"speculative_algorithm": "NEXTN", "speculative_num_steps": 0},
            "positive integer, got 0",
        ),
        (
            {
                "speculative_algorithm": "NEXTN",
                "speculative_num_steps": 3,
                "speculative_num_draft_tokens": 8,
            },
            "must be 4 for speculative_num_steps 3, got 8",
        ),
        (
            {"speculative_algorithm": "NEXTN", "speculative_num_draft_tokens": 8},
            "must be 4 for speculative_num_steps 3, got 8",
        ),
        (
            {"speculative_algorithm": "NEXTN", "enable_multi_layer_eagle": True},
            "enable_multi_layer_eagle is unsupported",
        ),
        (
            {"speculative_algorithm": "NEXTN", "enable_mixed_chunk": True},
            "enable_mixed_chunk off",
        ),
    ],
    ids=[
        "separate-draft-algorithm",
        "external-draft",
        "draft-revision",
        "topk",
        "steps",
        "draft-tokens",
        "draft-tokens-against-default-steps",
        "multi-layer",
        "mixed-chunk",
    ],
)
def test_unsupported_mtp_configurations_name_the_setting_to_change(
    monkeypatch: pytest.MonkeyPatch, requested: dict[str, object], message: str
) -> None:
    monkeypatch.setattr(
        engine_builder.ModelRegistry,
        "models",
        dict(engine_builder.ModelRegistry.models),
    )
    registered_draft = engine_builder.ModelRegistry.models.get(
        "NemotronHForCausalLMMTP"
    )
    builder = make_builder()
    builder.checkpoint_dir = "/checkpoints/nemotron"
    with pytest.raises(ValueError, match=message):
        builder.adjust_overrides(dict(requested))
    assert builder.infra_kwargs() == {"tp_rank": 0, "nccl_port": None}
    assert (
        engine_builder.ModelRegistry.models.get("NemotronHForCausalLMMTP")
        is registered_draft
    )


def test_decoder_compilation_has_an_actionable_error() -> None:
    with pytest.raises(ValueError, match="compile_perception"):
        make_builder().customize_server_args(SimpleNamespace(enable_torch_compile=True))


def test_encoder_graphs_require_encoder_compilation() -> None:
    with pytest.raises(ValueError, match="requires compile_perception"):
        make_builder(cuda_graphs=True)


@pytest.mark.parametrize("decoder_slots,expected_dynamic", [(1, False), (16, True)])
def test_encoder_compilation_uses_resolved_decoder_concurrency(
    monkeypatch: pytest.MonkeyPatch, decoder_slots: int, expected_dynamic: bool
) -> None:
    monkeypatch.setattr(
        engine_builder, "init_mm_embedding_cache", lambda size_bytes: None
    )
    encoder = RecordingEncoder()
    model = SimpleNamespace(perception=nn.Sequential(encoder), encoder_max_batch_size=0)
    make_builder(compile_perception=True).setup_model_resources(
        model,
        SimpleNamespace(max_running_requests=decoder_slots),
        generation_cuda_graph_enabled=True,
    )
    assert encoder.dynamic_batches is expected_dynamic
    assert model.encoder_max_batch_size == 8
    assert _unsupported_derived_weight_cache_error(model.perception) is None


@pytest.mark.parametrize(
    "perception_fp8,compile_perception,gemm_supported,keeps_fp8",
    [
        (True, False, True, True),
        (True, True, True, True),
        (True, False, False, False),
        (False, False, True, False),
    ],
)
def test_fp8_encoder_linears_need_the_option_and_fp8_gemms(
    monkeypatch: pytest.MonkeyPatch,
    perception_fp8: bool,
    compile_perception: bool,
    gemm_supported: bool,
    keeps_fp8: bool,
) -> None:
    monkeypatch.setattr(
        engine_builder, "init_mm_embedding_cache", lambda size_bytes: None
    )
    monkeypatch.setattr(
        engine_builder, "fp8_gemm_supported", lambda device: gemm_supported
    )
    linear = Fp8Linear.replacing(nn.Linear(16, 16, dtype=torch.bfloat16))
    model = SimpleNamespace(perception=nn.Sequential(linear), encoder_max_batch_size=0)
    builder = make_builder(compile_perception=compile_perception)
    builder.perception_fp8 = perception_fp8
    builder.setup_model_resources(
        model,
        SimpleNamespace(max_running_requests=1),
        generation_cuda_graph_enabled=True,
    )
    assert isinstance(model.perception[0], Fp8Linear) is keeps_fp8
    assert isinstance(model.perception[0], nn.Linear) is not keeps_fp8
    rejects_updates = _unsupported_derived_weight_cache_error(model.perception)
    assert (rejects_updates is not None) is keeps_fp8


@pytest.mark.parametrize("checkpoint_fp8", [False, True])
def test_fp8_weights_loaded_after_encoder_setup_stay_dense(
    monkeypatch: pytest.MonkeyPatch, checkpoint_fp8: bool
) -> None:
    monkeypatch.setattr(
        engine_builder, "init_mm_embedding_cache", lambda size_bytes: None
    )
    dense = nn.Linear(16, 16, dtype=torch.bfloat16)
    linear = Fp8Linear.replacing(dense) if checkpoint_fp8 else dense
    model = SimpleNamespace(perception=nn.Sequential(linear), encoder_max_batch_size=0)
    builder = make_builder()
    builder.perception_fp8 = False
    builder.setup_model_resources(
        model,
        SimpleNamespace(max_running_requests=1),
        generation_cuda_graph_enabled=True,
    )
    dense = model.perception[0]
    weight = torch.randn(16, 16).to(FP8_DTYPE)
    scale = torch.tensor(0.5)
    loadable = attach_fp8_linears(
        model.perception,
        {"0.weight": weight, "0.weight_scale": scale, "0.input_scale": scale},
    )

    assert model.perception[0] is dense
    assert loadable.keys() == {"0.weight"}
    assert torch.equal(loadable["0.weight"], weight.float() * scale)


def test_pre_lm_encoder_starts_after_model_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, object] = {}

    class Service:
        def __init__(self, model: object, **kwargs: object) -> None:
            created["model"] = model
            created["kwargs"] = kwargs

        def close(self) -> None:
            created["closed"] = True

    monkeypatch.setattr(
        engine_builder, "NemotronTranscribePreLMEncoderService", Service
    )
    monkeypatch.setattr(
        engine_builder,
        "build_cache_namespace",
        lambda model, *, model_path: f"{model_path}:ns",
    )
    builder = make_builder()
    builder.checkpoint_dir = "checkpoint"
    model = SimpleNamespace()
    builder.setup_runtime_resources(model, SimpleNamespace())
    assert created["model"] is model
    assert created["kwargs"] == {
        "cache_namespace": "checkpoint:ns",
        "cache_max_entries": 128,
        "cache_max_bytes": 2 * 1024**3,
        "max_batch_size": 8,
        "max_batch_wait_ms": 0,
    }
    builder.cleanup_build_failure()
    assert created["closed"] is True
    assert builder.audio_encoder_service is None


def test_disabled_pre_lm_encoder_does_not_start_a_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("encoder service must stay stopped")

    monkeypatch.setattr(engine_builder, "NemotronTranscribePreLMEncoderService", fail)
    builder = make_builder()
    builder.enable_pre_lm_encoder = False
    builder.setup_runtime_resources(SimpleNamespace(), SimpleNamespace())
    assert builder.audio_encoder_service is None


def test_multi_rank_pre_lm_encoder_does_not_start_a_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("encoder service must stay stopped")

    monkeypatch.setattr(engine_builder, "NemotronTranscribePreLMEncoderService", fail)
    monkeypatch.setattr(
        engine_builder,
        "build_cache_namespace",
        lambda model, *, model_path: f"{model_path}:ns",
    )
    builder = make_builder(tp_size=4)
    builder.checkpoint_dir = "checkpoint"
    assert builder.enable_pre_lm_encoder
    builder.setup_runtime_resources(SimpleNamespace(), SimpleNamespace())
    assert builder.audio_encoder_service is None


@pytest.mark.parametrize(
    ("tp_size", "configured_bytes", "expected_bytes"),
    [
        (1, None, 0),
        (4, None, engine_builder.MULTI_RANK_EMBEDDING_CACHE_BYTES),
        (4, 0, 0),
        (4, 7, 7),
    ],
)
def test_dropped_pre_lm_encoder_keeps_an_embedding_cache(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    configured_bytes: int | None,
    expected_bytes: int,
) -> None:
    cache_sizes_bytes: list[int] = []
    monkeypatch.setattr(
        engine_builder,
        "init_mm_embedding_cache",
        lambda size_bytes: cache_sizes_bytes.append(size_bytes),
    )
    builder = make_builder(tp_size=tp_size)
    builder.mm_embedding_cache_size_bytes = configured_bytes
    model = SimpleNamespace(perception=nn.Sequential(), encoder_max_batch_size=0)
    builder.setup_model_resources(
        model,
        SimpleNamespace(max_running_requests=1),
        generation_cuda_graph_enabled=True,
    )
    assert cache_sizes_bytes == [expected_bytes]


@dataclass(kw_only=True)
class CapturedBuildCall:
    server_args_overrides: dict[str, int]
    infra_kwargs: InfrastructureOptions


@pytest.mark.parametrize(
    ("tp_rank", "tp_size", "nccl_port"),
    [(2, 4, 29501), (0, 1, None)],
)
def test_tensor_parallel_arguments_reach_server_args_and_infrastructure(
    monkeypatch: pytest.MonkeyPatch,
    tp_rank: int,
    tp_size: int,
    nccl_port: int | None,
) -> None:
    captured: list[CapturedBuildCall] = []

    def fake_build(
        self: NemotronTranscribeEngineBuilder,
        model_path: str,
        *,
        device: str | None,
        gpu_id: int | None,
        dtype: str,
        server_args_overrides: dict[str, int],
    ) -> str:
        captured.append(
            CapturedBuildCall(
                server_args_overrides=dict(server_args_overrides),
                infra_kwargs=self.infra_kwargs(),
            )
        )
        return "scheduler"

    monkeypatch.setattr(NemotronTranscribeEngineBuilder, "build", fake_build)
    configuration = NemotronTranscribePipelineConfig(model_path="unused")
    create_nemotron_transcribe_executor(
        "dummy",
        **configuration.stages[0].factory.model_dump(exclude_none=True),
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
        server_args_overrides={"max_running_requests": 8},
    )

    (call,) = captured
    assert call.server_args_overrides == {
        "max_running_requests": 8,
        "tp_size": tp_size,
    }
    assert call.infra_kwargs == {"tp_rank": tp_rank, "nccl_port": nccl_port}


@pytest.mark.parametrize("decoder_slots", [None, 1, 16])
def test_engine_defaults_merge_with_operator_concurrency(
    decoder_slots: int | None,
) -> None:
    configuration = NemotronTranscribePipelineConfig(model_path="unused")
    expected_slots = (
        decoder_slots or configuration.stages[0].engine.max_running_requests
    )
    overrides = build_generation_batch_overrides(
        **make_builder().generation_defaults(dtype="bfloat16"),
        server_args_overrides=(
            {"max_running_requests": decoder_slots} if decoder_slots is not None else {}
        ),
    )
    assert overrides["max_running_requests"] == expected_slots
    assert overrides["cuda_graph_max_bs"] == expected_slots
    assert overrides["torch_compile_max_bs"] == expected_slots
