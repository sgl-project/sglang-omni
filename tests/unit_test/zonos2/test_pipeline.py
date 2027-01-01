# SPDX-License-Identifier: Apache-2.0

import binascii
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.client import Client
from sglang_omni.config import resolve_stage_factory_args
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.config.schema import StageConfig
from sglang_omni.models.zonos2 import callbacks
from sglang_omni.models.zonos2 import engine_builder as eb
from sglang_omni.models.zonos2 import stages
from sglang_omni.models.zonos2.components import text_frontend
from sglang_omni.models.zonos2.config import (
    Zonos2MultiGPUPipelineConfig,
    Zonos2PipelineConfig,
)
from sglang_omni.models.zonos2.engine_builder import (
    ZONOS2_DEFAULT_MEM_FRACTION_STATIC,
    Zonos2EngineBuilder,
)
from sglang_omni.models.zonos2.payload_types import Zonos2State
from sglang_omni.models.zonos2.request_builders import (
    build_zonos2_state,
    build_zonos2_stream_metadata,
)
from sglang_omni.models.zonos2.sglang_model import Zonos2SGLangModel
from sglang_omni.models.zonos2.streaming_contract import (
    DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM
from sglang_omni.serve.speech_service import SpeechRequestValidator
from tests.unit_test.pipeline.helpers import build_compiled_process_topology


def test_zonos2_decode_buffers_pad_async_lookahead_rows() -> None:
    feedback = torch.arange(12, dtype=torch.float32).reshape(6, 2)

    class Pool:
        feedback_embeds = feedback

        def release_inactive(self, request_ids: set[str]) -> None:
            assert request_ids == {"r0", "r1"}

        def prepare_active_rows(self, requests: list) -> torch.Tensor:
            assert [request.request_id for request in requests] == ["r0", "r1"]
            return torch.tensor([1, 4])

    weight = torch.full((4, 2), -1.0)
    runner = SimpleNamespace(
        model=SimpleNamespace(
            decode_input_embedding=SimpleNamespace(weight=weight),
            decode_state_pool=Pool(),
        )
    )
    forward_batch = SimpleNamespace(batch_size=4, input_ids=None, input_embeds=object())
    requests = [
        SimpleNamespace(request_id="r0"),
        SimpleNamespace(request_id="r1"),
    ]

    callbacks.write_zonos2_buffers(runner, forward_batch, None, requests)

    assert torch.equal(weight[:2], feedback[torch.tensor([1, 4])])
    assert torch.count_nonzero(weight[2:]) == 0
    assert torch.equal(forward_batch.input_ids, torch.arange(4))
    assert forward_batch.input_embeds is None


def test_zonos2_streaming_pipeline_routes_chunks_to_vocoder() -> None:
    config = Zonos2PipelineConfig(model_path="fake-model")
    stages_by_name = {stage.name: stage for stage in config.stages}

    assert stages_by_name["tts_engine"].stream_to == ["vocoder"]
    assert stages_by_name["vocoder"].can_accept_stream_before_payload is True
    # The first-flush row count is the factory signature's default now; the
    # config leaves it unset.
    assert stages_by_name["tts_engine"].factory.model_extra in (None, {})
    assert DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS == 58


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"stream": True}, None),
        ({"stream": True, INITIAL_CODEC_CHUNK_FRAMES_PARAM: 0}, 0),
        ({"stream": True, INITIAL_CODEC_CHUNK_FRAMES_PARAM: 5}, 5),
    ],
)
def test_zonos2_stream_metadata_preserves_request_override_provenance(
    params: dict, expected: int | None
) -> None:
    payload = StagePayload(
        request_id="req",
        request=OmniRequest(inputs="", params=params),
        data={},
    )

    metadata = build_zonos2_stream_metadata(payload, n_codebooks=9)

    if expected is None:
        assert INITIAL_CODEC_CHUNK_FRAMES_PARAM not in metadata
    else:
        assert metadata[INITIAL_CODEC_CHUNK_FRAMES_PARAM] == expected


def test_zonos2_multi_gpu_uses_typed_gpu_one_process() -> None:
    config = Zonos2MultiGPUPipelineConfig(model_path="fake-model")
    stages_by_name = {stage.name: stage for stage in config.stages}
    topology = build_compiled_process_topology(config)

    for stage_name in ("speaker_encode", "vocoder"):
        stage = stages_by_name[stage_name]
        assert stage.gpu == 1
        assert stage.process == "auxiliary"
        assert topology.stage_to_process[stage_name] == "auxiliary"
        args = resolve_stage_factory_args(stage, config)
        assert args["gpu_id"] == 1
        assert "device" not in args

    assert stages_by_name["preprocessing"].gpu == 0
    assert stages_by_name["tts_engine"].gpu == 0
    assert topology.stage_to_process["preprocessing"] == "pipeline"
    assert topology.stage_to_process["tts_engine"] == "pipeline"


def speech_payload(payload: dict) -> StagePayload:
    validator = SpeechRequestValidator(default_model="Zyphra/zonos2")
    prepared = validator.parse_generation_request(payload)
    generation_request = validator.build_generate_request(
        prepared.request,
        validate=False,
        reference_descriptors=prepared.reference_descriptors,
    )
    return StagePayload(
        request_id="request",
        request=Client.build_omni_request(generation_request),
        data={},
    )


@pytest.mark.parametrize(
    ("language", "nemo_language"),
    [("english", "en"), ("chinese", "zh")],
)
def test_speech_language_reaches_prompt_normalization(
    monkeypatch, language: str, nemo_language: str
) -> None:
    calls: list[str] = []
    normalizer = text_frontend.TTSTextNormalizer()

    class FakeNemoNormalizer:
        def __init__(self, lang: str) -> None:
            self.lang = lang

        def normalize(self, text: str, *, punct_post_process: bool) -> str:
            return f"{self.lang}:{text}"

    def get(lang: str):
        calls.append(lang)
        return FakeNemoNormalizer(lang)

    monkeypatch.setattr(normalizer, "get", get)
    monkeypatch.setattr(text_frontend, "_NORMALIZER", normalizer)
    state = build_zonos2_state(
        speech_payload({"input": f"{language} prompt", "language": language})
    )
    rows = text_frontend.build_prompt_rows(state.text, language=state.language)
    expected = text_frontend.text_to_byte_ids(f"{nemo_language}:{language} prompt")

    assert state.language == language.title()
    assert calls == [nemo_language]
    assert rows[: len(expected), -1].tolist() == expected


@pytest.mark.parametrize("language", ["auto", "russian"])
def test_auto_and_unsupported_normalization_keep_raw_prompt(
    monkeypatch, language: str
) -> None:
    class FailingNormalizer:
        def normalize(self, text: str, language: str) -> str:
            raise AssertionError("normalizer should not be called")

    monkeypatch.setattr(text_frontend, "_NORMALIZER", FailingNormalizer())
    text = f"{language} raw prompt"
    state = build_zonos2_state(speech_payload({"input": text, "language": language}))
    rows = text_frontend.build_prompt_rows(state.text, language=state.language)
    expected = text_frontend.text_to_byte_ids(text)

    assert rows[: len(expected), -1].tolist() == expected


def test_speech_seed_is_rejected_until_request_rng_is_supported() -> None:
    with pytest.raises(ValueError, match="does not support seed"):
        build_zonos2_state(speech_payload({"input": "seeded prompt", "seed": 17}))


def test_zonos2_engine_builder_disables_chunked_prefill() -> None:
    """The per-frame feedback/EOS state machine has no rollback, so the builder
    must disable chunked prefill regardless of the ServerArgs default."""
    from sglang.srt.arg_groups.overrides import resolution_result
    from sglang.srt.server_args import ServerArgs

    server_args = ServerArgs(model_path="dummy", chunked_prefill_size=8192)
    server_args.resolve_once()
    Zonos2EngineBuilder().customize_server_args(server_args)
    assert resolution_result(server_args, "chunked_prefill_size") == 0


def test_an_operator_fp8_override_is_refused_where_experts_cannot_use_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An FP8 override on XPU would quantize expert weights that the checkpoint never fills."""
    monkeypatch.setattr(eb, "current_platform", XPUOmniPlatform())
    with pytest.raises(ValueError, match="fp8 is not supported on xpu"):
        Zonos2EngineBuilder().adjust_overrides(
            {"cuda_graph_max_bs": 16, "quantization": "fp8"}
        )


def test_zonos2_engine_builder_declares_model_arch_override() -> None:
    assert Zonos2EngineBuilder.model_arch_override == "Zonos2SGLangModel"
    assert Zonos2EngineBuilder.model_arch_override == Zonos2SGLangModel.__name__


def test_zonos2_engine_builder_resolves_context_length(monkeypatch) -> None:
    monkeypatch.setattr(eb, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        eb,
        "load_zonos2_pretrained_config",
        lambda path: SimpleNamespace(max_seqlen=6144),
    )
    monkeypatch.setattr(eb, "build_config_shim", lambda path, cfg: "/tmp/shim")

    builder = Zonos2EngineBuilder()
    assert builder.resolve_checkpoint("fake-zonos2") == "/tmp/shim"
    assert builder.context_length == 6144


@pytest.mark.parametrize(
    ("platform_class", "device", "captures"),
    [
        (XPUOmniPlatform, "xpu:0", True),
        (XPUOmniPlatform, "cpu", False),
        (CPUOmniPlatform, "cpu", False),
    ],
)
def test_zonos2_shipped_frame_graph_default_captures_only_where_its_device_records(
    monkeypatch: pytest.MonkeyPatch,
    platform_class: type[OmniPlatform],
    device: str,
    captures: bool,
) -> None:
    monkeypatch.setattr(eb, "current_platform", platform_class())

    stage_factory_kwargs = Zonos2PipelineConfig(
        model_path="fake-model"
    ).stage_factory_kwargs("tts_engine")
    assert stage_factory_kwargs["frame_graph"] is True
    builder = Zonos2EngineBuilder(**stage_factory_kwargs)
    captured: list[list[int]] = []
    model = SimpleNamespace(
        device=torch.device(device),
        capture_tail_graphs=lambda buckets, params, graph_backend: captured.append(
            buckets
        ),
    )

    builder.post_cuda_graph_setup(model, server_args=None)

    assert bool(captured) is captures


@pytest.mark.parametrize(
    ("fp8", "configured_fraction", "expected_fraction"),
    [
        (True, None, 0.85),
        (False, None, 0.85),
        (True, 0.6, 0.6),
        (False, 0.95, 0.95),
    ],
)
def test_zonos2_bf16_static_pool_floor_lifts_only_an_unset_stage_fraction(
    monkeypatch: pytest.MonkeyPatch,
    fp8: bool,
    configured_fraction: float | None,
    expected_fraction: float,
) -> None:
    monkeypatch.setattr(eb, "current_platform", XPUOmniPlatform())
    builder = Zonos2EngineBuilder(fp8=fp8, mem_fraction_static=configured_fraction)
    builder.device = "xpu:0"

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert "quantization" not in defaults
    assert defaults["mem_fraction_static"] == expected_fraction


def test_zonos2_bf16_experts_keep_the_stage_default_where_no_floor_is_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eb, "current_platform", CPUOmniPlatform())
    builder = Zonos2EngineBuilder(fp8=False)
    builder.device = "cpu"

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert "quantization" not in defaults
    assert defaults["mem_fraction_static"] == ZONOS2_DEFAULT_MEM_FRACTION_STATIC


def test_zonos2_fp8_experts_leave_the_stage_default_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eb, "current_platform", CUDAOmniPlatform())
    builder = Zonos2EngineBuilder(fp8=True)

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["quantization"] == "fp8"
    assert defaults["mem_fraction_static"] == ZONOS2_DEFAULT_MEM_FRACTION_STATIC


def test_zonos2_engine_builder_keeps_power_of_two_cuda_graph_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eb, "current_platform", CUDAOmniPlatform())
    overrides = {"cuda_graph_max_bs": 16}
    Zonos2EngineBuilder(cuda_graph_max_bs=16).adjust_overrides(overrides)
    assert overrides["cuda_graph_bs"] == [1, 2, 4, 8, 16]


def test_zonos2_factories_reject_unknown_config_options() -> None:
    """A catch-all **kwargs here once made the config validator accept options
    the factory silently discarded (e.g. factory.max_new_tokens)."""
    import pytest

    from sglang_omni.config.runtime import apply_typed_stage_kwargs
    from sglang_omni.models.zonos2 import stages

    with pytest.raises(ValueError, match="max_new_tokens"):
        apply_typed_stage_kwargs(
            stages.create_sglang_omni_tts_engine_executor,
            {},
            {"max_new_tokens": 100},
            stage_name="tts_engine",
        )


def test_factory_config_reaches_the_speaker_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speaker_encoder_kwargs: dict[str, str | int | bool | None] = {}

    class Recorder:
        def __init__(
            self,
            *,
            device: str,
            cache_max_items: int,
            compile_forward: bool,
            speaker_embedding_model_name_or_path: str | None,
        ) -> None:
            speaker_encoder_kwargs.update(
                {
                    "device": device,
                    "cache_max_items": cache_max_items,
                    "compile_forward": compile_forward,
                    "speaker_embedding_model_name_or_path": (
                        speaker_embedding_model_name_or_path
                    ),
                }
            )

    monkeypatch.setattr(
        "sglang_omni.models.zonos2.components.speaker_encoder.SpeakerEncoder",
        Recorder,
    )
    stage = StageConfig(
        name="speaker_encode",
        factory_path="sglang_omni.models.zonos2.stages.create_speaker_encode_executor",
        factory={
            "speaker_embedding_model_name_or_path": ("/models/qwen3_voice_embedding")
        },
    )

    stages.create_speaker_encode_executor(
        "/models/zonos2",
        device="cpu",
        **resolve_stage_typed_kwargs(stage),
    )

    assert (
        speaker_encoder_kwargs["speaker_embedding_model_name_or_path"]
        == "/models/qwen3_voice_embedding"
    )


TENSOR_REFERENCE = torch.zeros(4)


@pytest.mark.parametrize(
    ("ref_audio", "expected"),
    [
        ("voice.wav", "voice.wav"),
        (b"RIFF", b"RIFF"),
        (TENSOR_REFERENCE, TENSOR_REFERENCE),
        ("data:audio/wav;base64,UklGRg==", b"RIFF"),
        ("data:audio/wav;base64,UklGR", binascii.Error),
    ],
)
def test_zonos2_speaker_stage_decodes_only_data_uri_references(
    monkeypatch: pytest.MonkeyPatch, ref_audio: object, expected: object
) -> None:
    received: list[object] = []

    class Encoder:
        def __init__(self, **kwargs: object) -> None:
            pass

        def encode_with_fingerprint(self, ref: object) -> tuple[torch.Tensor, str]:
            received.append(ref)
            return torch.ones(2), "fingerprint"

    monkeypatch.setattr(
        "sglang_omni.models.zonos2.components.speaker_encoder.SpeakerEncoder",
        Encoder,
    )
    speaker = stages.create_speaker_encode_executor("model", device="cpu").fn
    payload = StagePayload(
        "r",
        request=OmniRequest(inputs={}, params={}),
        data=Zonos2State(ref_audio=ref_audio).to_dict(),
    )

    if expected is binascii.Error:
        with pytest.raises(binascii.Error):
            speaker(payload)
        assert received == []
    elif isinstance(ref_audio, str) and ref_audio.startswith("data:"):
        speaker(payload)
        assert received == [expected]
    else:
        speaker(payload)
        assert len(received) == 1 and received[0] is ref_audio
