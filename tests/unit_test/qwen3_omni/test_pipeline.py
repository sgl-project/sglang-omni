# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import inspect
import threading
import wave
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
import typer
from PIL import Image
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.layers.rotary_embedding.mrope_rope_index import (
    get_rope_index_qwen3_omni,
)
from tokenizers.normalizers import NFC

import sglang_omni.models.qwen3_omni.bootstrap as qwen_bootstrap
import sglang_omni.models.qwen3_omni.stages as qwen_stages
from sglang_omni.cli.serve import (
    apply_tensor_parallel_engine_overrides,
    patches_from_broadcast_flags,
)
from sglang_omni.client.client import extract_inputs
from sglang_omni.client.types import GenerateRequest, Message
from sglang_omni.config import (
    PipelineConfig,
    StageConfig,
    build_stage_placement_plan,
    resolve_stage_factory_args,
)
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.resolver import ConfigResolver
from sglang_omni.models.ming_omni.config import (
    MingOmniPipelineConfig,
    MingOmniSpeechPipelineConfig,
    MingOmniStreamingSpeechPipelineConfig,
)
from sglang_omni.models.qwen3_omni import thinker_session_runner
from sglang_omni.models.qwen3_omni.components import preprocessor as preprocessor_mod
from sglang_omni.models.qwen3_omni.config import (
    Qwen3OmniPipelineConfig,
    Qwen3OmniSpeechColocatedPipelineConfig,
    Qwen3OmniSpeechPipelineConfig,
)
from sglang_omni.models.qwen3_omni.merge import decode_events, merge_for_thinker
from sglang_omni.models.qwen3_omni.mrope_positions import feat_extract_output_lengths
from sglang_omni.models.qwen3_omni.payload_types import (
    NO_SPEECH,
    Qwen3OmniPipelineState,
)
from sglang_omni.models.qwen3_omni.request_builders import (
    apply_thinker_result,
    build_sglang_thinker_request,
    compute_mrope_positions,
    merge_for_talker,
    project_encoder_to_talker_ar,
    project_preprocessing_to_mm_aggregate,
    project_talker_to_code2wav,
    project_thinker_to_decode,
    resolve_mm_aggregate_wait_sources,
    resolve_preprocessing_next_stages,
    resolve_preprocessing_next_stages_speech,
)
from sglang_omni.preprocessing import video as video_mod
from sglang_omni.preprocessing.audio import decode_audio_bytes, ensure_audio_list_async
from sglang_omni.preprocessing.resource_connector import (
    FramePool,
    MultiModalResourceConnector,
)
from sglang_omni.preprocessing.text import split_content_parts
from sglang_omni.profiler.event_recorder import get_active_stage, set_active_stage
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    apply_encoder_mem_reserve,
    build_sglang_server_args,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.qwen_fakes import (
    FakeQwenTokenizer,
    make_qwen_payload,
    make_qwen_state,
)
from tests.unit_test.pipeline.helpers import build_compiled_process_topology
from tests.unit_test.qwen3_omni.test_mrope_positions import (
    AUDIO_START_TOKEN_ID,
    AUDIO_TOKEN_ID,
    IMAGE_TOKEN_ID,
    POSITION_ID_PER_SECONDS,
    SPATIAL_MERGE_SIZE,
    VIDEO_TOKEN_ID,
    VISION_START_TOKEN_ID,
    audio_in_video_span,
    thinker_config_ns,
)


def make_stage(config: PipelineConfig, name: str):
    return next(stage for stage in config.stages if stage.name == name)


def server_args_overrides(config: PipelineConfig, name: str) -> dict[str, object]:
    engine = make_stage(config, name).engine
    return engine.overrides() if engine is not None else {}


def engine_mem_fraction_static(config, name: str) -> float | None:
    engine = make_stage(config, name).engine
    return None if engine is None else engine.mem_fraction_static


def test_qwen_pipeline_config_and_state_contracts() -> None:
    """Preserves Qwen text/speech topology and Qwen3OmniPipelineState coercion behavior."""
    text_config = Qwen3OmniPipelineConfig(model_path="model")
    speech_config = Qwen3OmniSpeechPipelineConfig(model_path="model")
    colocated_config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="model")

    assert [stage.name for stage in text_config.stages] == [
        "preprocessing",
        "image_encoder",
        "audio_encoder",
        "mm_aggregate",
        "thinker",
        "decode",
    ]
    assert speech_config.terminal_stages == ["decode", "code2wav"]
    assert (
        speech_config.terminal_stages_fn
        == "sglang_omni.models.qwen3_omni.request_builders.resolve_terminal_stages"
    )
    speech_thinker = make_stage(speech_config, "thinker")
    speech_talker = make_stage(speech_config, "talker_ar")
    text_thinker = make_stage(text_config, "thinker")
    preprocessing = make_stage(speech_config, "preprocessing")
    request_builders_path = "sglang_omni.models.qwen3_omni.request_builders"
    assert "mm_aggregate" not in {stage.name for stage in speech_config.stages}
    assert preprocessing.next == [
        "image_encoder",
        "audio_encoder",
        "thinker",
        "talker_ar",
    ]
    assert preprocessing.route_fn == (
        f"{request_builders_path}.resolve_preprocessing_next_stages_speech"
    )
    for join_stage in (speech_thinker, speech_talker):
        assert join_stage.wait_for == [
            "preprocessing",
            "image_encoder",
            "audio_encoder",
        ]
        assert join_stage.wait_for_fn == (
            f"{request_builders_path}.resolve_mm_aggregate_wait_sources"
        )
    assert speech_thinker.merge_fn == (
        "sglang_omni.models.qwen3_omni.merge.merge_for_thinker"
    )
    assert speech_talker.merge_fn == f"{request_builders_path}.merge_for_talker"
    for encoder_name in ("image_encoder", "audio_encoder"):
        encoder = make_stage(speech_config, encoder_name)
        assert encoder.next == ["thinker", "talker_ar"]
        assert encoder.route_fn == (
            f"{request_builders_path}.resolve_encoder_next_stages"
        )
        assert encoder.project_payload == {
            "thinker": f"{request_builders_path}.project_encoder_to_mm_aggregate",
            "talker_ar": f"{request_builders_path}.project_encoder_to_talker_ar",
        }
    assert speech_thinker.stream_to == ["talker_ar", "decode"]
    assert speech_thinker.route_fn == (
        f"{request_builders_path}.resolve_thinker_next_stages"
    )
    assert speech_thinker.stream_done_to_fn == (
        f"{request_builders_path}.resolve_thinker_stream_done_targets"
    )
    assert speech_thinker.project_payload["decode"] == (
        f"{request_builders_path}.project_thinker_to_decode"
    )
    assert text_thinker.project_payload["decode"] == (
        f"{request_builders_path}.project_thinker_to_decode"
    )
    assert speech_talker.project_payload["code2wav"] == (
        f"{request_builders_path}.project_talker_to_code2wav"
    )
    assert text_thinker.stream_to == ["decode"]
    assert make_stage(text_config, "decode").can_accept_stream_before_payload
    assert make_stage(speech_config, "decode").can_accept_stream_before_payload
    assert make_stage(speech_config, "talker_ar").can_accept_stream_before_payload
    assert make_stage(speech_config, "code2wav").can_accept_stream_before_payload
    assert text_config.env_defaults == {"SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0"}
    assert speech_config.env_defaults == {"SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0"}
    assert colocated_config.env_defaults == {
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "OMP_NUM_THREADS": "8",
        "TOKENIZERS_PARALLELISM": "false",
    }

    assert "talker_ar" in preprocessing.project_payload
    assert make_stage(speech_config, "thinker").next == "decode"

    text_aggregate = make_stage(text_config, "mm_aggregate")
    assert text_aggregate.next == "thinker"
    assert text_aggregate.wait_for == [
        "preprocessing",
        "image_encoder",
        "audio_encoder",
    ]
    assert text_aggregate.wait_for_fn == (
        f"{request_builders_path}.resolve_mm_aggregate_wait_sources"
    )
    assert make_stage(text_config, "preprocessing").next == [
        "image_encoder",
        "audio_encoder",
        "mm_aggregate",
    ]
    assert make_stage(text_config, "preprocessing").route_fn == (
        f"{request_builders_path}.resolve_preprocessing_next_stages"
    )
    assert make_stage(text_config, "thinker").next == "decode"
    assert text_thinker.wait_for is None

    state = Qwen3OmniPipelineState.from_dict(
        {
            "prompt": {"input_ids": torch.tensor([1, 2]), "prompt_text": "hi"},
            "mm_inputs": "bad",
            "encoder_inputs": {"image_encoder": {"cache_key": "img"}},
            "thinker_out": {"output_ids": [3], "is_final": True},
        }
    )
    assert torch.equal(state.prompt["input_ids"], torch.tensor([1, 2]))
    assert state.mm_inputs == {}
    assert state.encoder_inputs["image_encoder"]["cache_key"] == "img"
    assert state.thinker_out["is_final"] is True


def test_qwen_thinker_to_decode_projection_drops_multimodal_tensors() -> None:
    audio_embeds = torch.ones(2, 3, device="cpu")
    hidden_states = torch.ones(4, device="cpu")
    payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs="hi"),
        data={
            "raw_inputs": [{"role": "user", "content": "hi"}],
            "prompt": {"input_ids": torch.tensor([1, 2]), "prompt_text": "hi"},
            "mm_inputs": {"audio": {"audio_feature_lengths": torch.tensor([2])}},
            "thinker_inputs": {
                "model_inputs": {
                    "audio_embeds": audio_embeds,
                    "audio_feature_lengths": torch.tensor([2]),
                }
            },
            "thinker_out": {
                "output_ids": [3],
                "step": 1,
                "is_final": True,
                "extra_model_outputs": {"hidden_states": hidden_states},
            },
            "engine_outputs": {
                "thinker": {
                    "output_ids": [3],
                    "extra_model_outputs": {"hidden_states": hidden_states},
                }
            },
        },
    )

    projected = project_thinker_to_decode(payload)
    state = Qwen3OmniPipelineState.from_dict(projected.data)

    assert set(projected.data) == {"prompt", "thinker_out", "engine_outputs"}
    assert torch.equal(state.prompt["input_ids"], torch.tensor([1, 2]))
    assert state.thinker_inputs == {}
    assert state.thinker_out["output_ids"] == [3]
    assert state.thinker_out["extra_model_outputs"] == {}
    assert isinstance(state.engine_outputs["thinker"], dict)
    assert state.engine_outputs["thinker"]["output_ids"] == [3]
    assert state.engine_outputs["thinker"]["extra_model_outputs"] == {}


def test_qwen_thinker_to_decode_projection_isolates_stream_state() -> None:
    stream_state = {"token_ids": [1, 2], "text": "hi", "emitted_text": ""}
    payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs="hi"),
        data={
            "prompt": {"input_ids": torch.tensor([1, 2]), "prompt_text": "hi"},
            "stream_state": stream_state,
            "thinker_out": {"output_ids": [3], "is_final": False},
        },
    )

    projected = project_thinker_to_decode(payload)

    assert projected.data["stream_state"] == stream_state
    assert projected.data["stream_state"] is not stream_state
    assert projected.data["stream_state"]["token_ids"] is not stream_state["token_ids"]


def test_qwen_apply_thinker_result_preserves_empty_logprob_list() -> None:
    state = Qwen3OmniPipelineState()
    result = SimpleNamespace(
        output_ids=[],
        extra_model_outputs={},
        finish_reason=None,
        weight_version=None,
        spec_tokens_details=None,
        output_token_logprobs=[],
    )

    thinker_out = apply_thinker_result(state, stage_name="thinker", result=result)

    assert thinker_out["output_token_logprobs"] == []
    assert state.thinker_out["output_token_logprobs"] == []
    assert isinstance(state.engine_outputs["thinker"], dict)
    assert state.engine_outputs["thinker"]["output_token_logprobs"] == []


def test_qwen_apply_thinker_result_omits_missing_optional_fields() -> None:
    state = Qwen3OmniPipelineState()
    result = SimpleNamespace(
        output_ids=[8], extra_model_outputs={}, spec_tokens_details=None
    )

    thinker_out = apply_thinker_result(state, stage_name="thinker", result=result)

    assert "finish_reason" not in thinker_out
    assert "weight_version" not in thinker_out
    assert "spec_tokens_details" not in thinker_out
    assert "output_token_logprobs" not in thinker_out
    assert state.thinker_out is thinker_out
    assert state.engine_outputs["thinker"] is thinker_out


def test_qwen_preprocess_pretokenized_builds_state_and_releases_inputs() -> None:
    # Miles RL rollout sends pre-tokenized input_ids; they must reach the thinker
    # directly (no chat template / re-tokenize), with encoders skipped.
    from sglang_omni.models.qwen3_omni.components.preprocessor import (
        Qwen3OmniPreprocessor,
        is_pretokenized_prompt,
    )

    assert is_pretokenized_prompt([5, 6, 7]) is True
    assert is_pretokenized_prompt([]) is False
    assert is_pretokenized_prompt([{"role": "user", "content": "hi"}]) is False
    assert is_pretokenized_prompt("hi") is False

    pre = object.__new__(Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    payload = SimpleNamespace(
        request=OmniRequest(
            inputs=[5, 6, 7],
            params={"max_new_tokens": 16},
            metadata={
                "audios": ["raw-audio"],
                "images": ["raw-image"],
                "videos": ["raw-video"],
                "output_modalities": ["text"],
                "trace": "keep",
            },
        ),
        request_id="r1",
        data=None,
    )

    out = asyncio.run(pre(payload))

    state = Qwen3OmniPipelineState.from_dict(out.data)
    assert state.prompt["input_ids"].tolist() == [5, 6, 7]
    assert state.prompt["attention_mask"].tolist() == [1, 1, 1]
    assert state.encoder_inputs["image_encoder"]["_skip"] is True
    assert state.encoder_inputs["audio_encoder"]["_skip"] is True
    assert out.request.inputs is None
    assert out.request.params == {"max_new_tokens": 16}
    assert out.request.metadata == {
        "output_modalities": ["text"],
        "trace": "keep",
    }


@pytest.mark.parametrize("missing", [None, np.array([], dtype=np.float32)])
def test_merge_extracted_video_audio_rejects_mixed_audio_presence(missing) -> None:
    from sglang_omni.models.qwen3_omni.components.preprocessor import (
        merge_extracted_video_audio,
    )

    with pytest.raises(ValueError, match="every video"):
        merge_extracted_video_audio([], [np.ones(3), missing])


@pytest.mark.parametrize("total_pixels", [None, 28 * 28 * 8])
@pytest.mark.parametrize("sampled_fps", [[2.0, 2.0], [2.0, 4.0]])
def test_qwen_preprocessor_two_videos_and_audio_with_real_processor(
    monkeypatch, sampled_fps, total_pixels
) -> None:
    """Keep audio features and tokens aligned through the real processor call."""
    from transformers import (
        Qwen2Tokenizer,
        Qwen2VLImageProcessor,
        Qwen2VLVideoProcessor,
        WhisperFeatureExtractor,
    )
    from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
        Qwen3OmniMoeProcessor,
    )

    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )

    tokens = {
        "image_token": "<image>",
        "audio_token": "<audio>",
        "video_token": "<video>",
        "vision_bos_token": "<vision_start>",
        "vision_eos_token": "<vision_end>",
        "audio_bos_token": "<audio_start>",
        "audio_eos_token": "<audio_end>",
    }
    tokenizer = Qwen2Tokenizer(extra_special_tokens=tokens)
    template = (
        "{% for message in messages %}{% for part in message['content'] %}"
        "{% if part['type'] == 'video' %}<vision_start><video><vision_end>"
        "{% elif part['type'] == 'audio' %}<audio_start><audio><audio_end>"
        "{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endfor %}"
    )
    processor = Qwen3OmniMoeProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(),
        video_processor=Qwen2VLVideoProcessor(),
        feature_extractor=WhisperFeatureExtractor(feature_size=128),
        chat_template=template,
    )
    embedded = [np.ones(3200, dtype=np.float32), np.ones(6400, dtype=np.float32)]
    explicit = np.ones(9600, dtype=np.float32)

    async def decoded_videos(*_args, **_kwargs):
        return [torch.zeros((4, 3, 28, 28))] * 2, sampled_fps, embedded

    monkeypatch.setattr(preprocessor_mod, "ensure_video_list_async", decoded_videos)
    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    pre.default_video_fps = None
    pre.default_video_max_frames = None
    pre.default_video_min_pixels = 28 * 28
    pre.default_video_max_pixels = 28 * 28
    pre.default_video_total_pixels = total_pixels
    pre.video_decode_threads = 16
    pre.processor = processor
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    payload = StagePayload(
        request_id="two-videos-and-audio",
        request=OmniRequest(
            inputs={
                "messages": [
                    {"role": "user", "content": "Describe the video and audio."}
                ],
                "videos": ["first.mp4", "second.mp4"],
                "audios": [explicit],
                "use_audio_in_video": True,
            }
        ),
        data={},
    )
    if sampled_fps[0] != sampled_fps[1]:
        with pytest.raises(ValueError, match="same sampled FPS"):
            asyncio.run(pre(payload))
        return

    state = Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)
    assert state.mm_inputs["video"]["video_second_per_grid"].tolist() == [1.0, 1.0]
    assert state.mm_inputs["video"]["video_grid_thw"].shape[0] == 2
    mask = state.encoder_inputs["audio_encoder"]["feature_attention_mask"]
    assert mask.sum(-1).tolist() == [20, 40, 60]
    decoded = tokenizer.decode(state.prompt["input_ids"])
    spans = decoded.split(tokens["audio_eos_token"])[:3]
    assert [span.count(tokens["audio_token"]) for span in spans] == [3, 5, 8]


@pytest.mark.parametrize(
    ("explicit", "embedded", "requested", "expected_audio", "expected_video_audio"),
    [
        ([], ["embedded"], True, ["embedded"], True),
        ([], [None], True, None, False),
        (["explicit"], [None], True, ["explicit"], False),
        (["explicit"], ["embedded"], True, ["embedded", "explicit"], True),
        ([], None, False, None, False),
        ([], None, None, None, None),
    ],
)
def test_qwen_preprocessor_passes_embedded_video_audio_to_processor(
    monkeypatch,
    explicit,
    embedded,
    requested,
    expected_audio,
    expected_video_audio,
) -> None:
    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )

    processor_calls = []

    class FakeProcessor:
        def apply_chat_template(self, *_args, **_kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            processor_calls.append(kwargs)
            result = {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
                "pixel_values_videos": torch.ones((1, 3)),
                "video_grid_thw": torch.tensor([[1, 1, 1]]),
            }
            if kwargs["audio"] is not None:
                result["input_features"] = torch.ones((len(kwargs["audio"]), 2, 3))
            return result

    async def fake_images(_value, **_kwargs):
        return []

    async def fake_videos(_value, **kwargs):
        assert kwargs["extract_audio"] is bool(requested)
        return ["video"], [1.0], embedded

    async def fake_audios(_value, **_kwargs):
        return explicit

    monkeypatch.setattr(preprocessor_mod, "ensure_image_list_async", fake_images)
    monkeypatch.setattr(preprocessor_mod, "ensure_video_list_async", fake_videos)
    monkeypatch.setattr(preprocessor_mod, "ensure_audio_list_async", fake_audios)
    monkeypatch.setattr(preprocessor_mod, "compute_image_cache_key", lambda _v: None)
    monkeypatch.setattr(preprocessor_mod, "compute_video_cache_key", lambda _v: None)
    monkeypatch.setattr(preprocessor_mod, "compute_audio_cache_key", lambda _v: None)

    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    pre.default_video_fps = None
    pre.default_video_max_frames = None
    pre.default_video_min_pixels = None
    pre.default_video_max_pixels = None
    pre.default_video_total_pixels = None
    pre.video_decode_threads = 16
    pre.processor = FakeProcessor()
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    payload = StagePayload(
        request_id="embedded-audio",
        request=OmniRequest(
            inputs={
                "messages": [{"role": "user", "content": "hello"}],
                "videos": ["video.mp4"],
                "audios": ["explicit.wav"] if explicit else None,
                "use_audio_in_video": requested,
            }
        ),
        data={},
    )

    state = Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)

    assert processor_calls[0]["audio"] == expected_audio
    assert (
        processor_calls[0]["videos_kwargs"].get("use_audio_in_video")
        is expected_video_audio
    )
    assert state.mm_inputs["video"].get("use_audio_in_video") is expected_video_audio


def test_qwen_accepts_miles_audio_video_processor_tensors() -> None:
    from sglang_omni.client import Client
    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )
    from sglang_omni.serve.openai_api import build_rollout_generate_request
    from sglang_omni.serve.protocol import RolloutGenerateRequest

    def encode(tensor: torch.Tensor) -> dict[str, object]:
        tensor = tensor.contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "data": base64.b64encode(raw).decode("ascii"),
        }

    processor_tensors = {
        "input_features": torch.ones((1, 2, 3)),
        "feature_attention_mask": torch.ones((1, 2), dtype=torch.long),
        "pixel_values_videos": torch.ones((2, 2, 3), dtype=torch.bfloat16),
        "video_grid_thw": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "video_second_per_grid": torch.tensor([0.5]),
    }
    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None

    def preprocess(tensors: dict[str, torch.Tensor]) -> Qwen3OmniPipelineState:
        request = RolloutGenerateRequest(
            input_ids=[7, 102, 103, 8],
            multimodal_train_inputs={
                "tensors": {name: encode(tensor) for name, tensor in tensors.items()},
            },
        )
        payload = StagePayload(
            request_id="req-processed-mm",
            request=Client.build_omni_request(build_rollout_generate_request(request)),
            data={},
        )
        return Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)

    state = preprocess(processor_tensors)

    assert state.prompt["input_ids"].tolist() == [7, 102, 103, 8]
    audio_inputs = state.encoder_inputs["audio_encoder"]
    video_inputs = state.encoder_inputs["image_encoder"]
    assert torch.equal(
        audio_inputs["input_features"], processor_tensors["input_features"]
    )
    assert torch.equal(
        audio_inputs["feature_attention_mask"],
        processor_tensors["feature_attention_mask"],
    )
    assert torch.equal(
        video_inputs["pixel_values_videos"],
        processor_tensors["pixel_values_videos"],
    )
    assert torch.equal(
        video_inputs["video_grid_thw"], processor_tensors["video_grid_thw"]
    )
    assert audio_inputs["cache_key"].startswith("processed:")
    assert video_inputs["cache_key"].startswith("processed:")

    changed_tensors = {
        **processor_tensors,
        "pixel_values_videos": torch.zeros_like(
            processor_tensors["pixel_values_videos"]
        ),
    }
    changed_state = preprocess(changed_tensors)
    assert (
        changed_state.encoder_inputs["image_encoder"]["cache_key"]
        != video_inputs["cache_key"]
    )


def test_qwen_preprocessor_limit_is_the_checkpoint_thinker_context(
    tmp_path, monkeypatch
) -> None:
    """Without an explicit max_seq_len the prompt check uses the thinker context sglang
    derives from the checkpoint."""
    import json

    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_omni_moe",
                "thinker_config": {"text_config": {"max_position_embeddings": 65536}},
            }
        )
    )
    monkeypatch.setattr(
        preprocessor_mod.Qwen3OmniMoeProcessor,
        "from_pretrained",
        lambda model_dir, **kwargs: SimpleNamespace(
            tokenizer=SimpleNamespace(
                chat_template=None,
                get_vocab=lambda: {"token": 0},
                backend_tokenizer=SimpleNamespace(normalizer=NFC()),
            ),
            chat_template=None,
        ),
    )
    monkeypatch.setattr(preprocessor_mod, "ensure_chat_template", lambda *_, **__: None)

    assert (
        preprocessor_mod.Qwen3OmniPreprocessor(
            str(tmp_path), video_decode_threads=16
        ).max_seq_len
        == 65536
    )
    assert (
        preprocessor_mod.Qwen3OmniPreprocessor(
            str(tmp_path), max_seq_len=4096, video_decode_threads=16
        ).max_seq_len
        == 4096
    )


def test_qwen_preprocessor_retries_without_special_token_compat(
    tmp_path, monkeypatch
) -> None:
    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )

    (tmp_path / "tokenizer_config.json").write_text(
        '{"image_token": "<|image_pad|>", "audio_token": "<|audio_pad|>"}'
    )
    calls = []

    def fake_from_pretrained(model_dir, **kwargs):
        calls.append(kwargs)
        if "extra_special_tokens" in kwargs:
            raise TypeError("old transformers does not accept extra_special_tokens")
        return SimpleNamespace(
            tokenizer=SimpleNamespace(
                chat_template=None,
                get_vocab=lambda: {"token": 0},
                backend_tokenizer=SimpleNamespace(normalizer=NFC()),
            ),
            chat_template=None,
        )

    monkeypatch.setattr(
        preprocessor_mod.Qwen3OmniMoeProcessor,
        "from_pretrained",
        fake_from_pretrained,
    )
    monkeypatch.setattr(preprocessor_mod, "ensure_chat_template", lambda *_, **__: None)

    preprocessor_mod.Qwen3OmniPreprocessor(
        str(tmp_path), max_seq_len=8192, video_decode_threads=16
    )

    assert calls[0]["extra_special_tokens"] == {
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
    }
    assert "extra_special_tokens" not in calls[1]


@pytest.mark.parametrize(
    ("prompt_text", "rejection"),
    [
        pytest.param(
            "x" * 221,
            "Requested token count exceeds the model's maximum context length "
            "of 64 tokens. The input messages need at least 56 tokens",
            id="normalized",
        ),
        pytest.param(
            "x" * 100_000,
            "The input (at least 6250 tokens) is longer than the model's "
            "context length (64 tokens).",
            id="past-the-nfc-bound",
        ),
        pytest.param("e\u0301" * 220, None, id="decomposed-text-that-nfc-halves"),
    ],
)
def test_qwen_preprocessor_rejects_text_too_long_to_fit_before_tokenizing(
    prompt_text: str, rejection: str | None
) -> None:
    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )

    tokenized_prompts: list[str] = []

    class FakeProcessor:
        def apply_chat_template(self, *_args, **_kwargs):
            return prompt_text

        def __call__(self, *, text, **_kwargs):
            tokenized_prompts.append(text)
            return {"input_ids": torch.tensor([[1, 2]])}

    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    # Room for (64 - 8 - 1) * 4 = 220 characters of NFC prompt text.
    pre.max_seq_len = 64
    pre.max_token_chars = 4
    pre.normalizer = NFC()
    for name in ("fps", "max_frames", "min_pixels", "max_pixels", "total_pixels"):
        setattr(pre, "default_video_" + name, None)
    pre.video_decode_threads = 16
    pre.processor = FakeProcessor()
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    payload = StagePayload(
        request_id="long-text",
        request=OmniRequest(
            inputs={"messages": [{"role": "user", "content": "hello"}]},
            params={"max_new_tokens": 8},
        ),
        data={},
    )

    if rejection is None:
        asyncio.run(pre(payload))
        assert tokenized_prompts == [prompt_text]
    else:
        with pytest.raises(ValueError) as exc_info:
            asyncio.run(pre(payload))
        assert str(exc_info.value).startswith(rejection)
        assert is_bad_request_error(exc_info.value)
        assert tokenized_prompts == []


def test_qwen_preprocessor_rejects_text_too_long_to_fit_before_loading_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template_messages = []

    class FakeProcessor:
        def apply_chat_template(self, messages, **_kwargs):
            template_messages.extend(messages)
            return "x" * 100_000

    async def load_media(*_args, **_kwargs):
        raise AssertionError("media loaded before the prompt text length check")

    for loader_name in (
        "ensure_image_list_async",
        "ensure_video_list_async",
        "ensure_audio_list_async",
    ):
        monkeypatch.setattr(preprocessor_mod, loader_name, load_media)
    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = 64
    pre.max_token_chars = 4
    pre.normalizer = NFC()
    for name in ("fps", "max_frames", "min_pixels", "max_pixels", "total_pixels"):
        setattr(pre, "default_video_" + name, None)
    pre.processor = FakeProcessor()
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    payload = StagePayload(
        request_id="long-text-with-media",
        request=OmniRequest(
            inputs={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video_url",
                                "video_url": {"url": "https://example.com/clip.mp4"},
                            },
                            {"type": "text", "text": "Describe the clip."},
                        ],
                    }
                ],
                "images": "https://example.com/frame.png",
                "audios": ["https://example.com/speech.wav"],
            },
            params={"max_new_tokens": 8},
        ),
        data={},
    )

    with pytest.raises(ValueError) as exc_info:
        asyncio.run(pre(payload))

    assert str(exc_info.value).startswith(
        "The input (at least 6250 tokens) is longer than the model's "
        "context length (64 tokens)."
    )
    assert is_bad_request_error(exc_info.value)
    assert [part["type"] for part in template_messages[-1]["content"]] == [
        "video",
        "text",
        "image",
        "audio",
    ]


def test_qwen_talker_to_code2wav_projection_keeps_only_request_latch() -> None:
    payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs="hi", params={"stream": False}),
        data={
            "prompt": {"input_ids": torch.tensor([1, 2]), "prompt_text": "hi"},
            "thinker_inputs": {
                "model_inputs": {
                    "audio_embeds": torch.ones(2, 3),
                }
            },
            "thinker_out": {
                "extra_model_outputs": {"hidden_states": torch.ones(4)},
            },
        },
    )

    projected = project_talker_to_code2wav(payload)

    assert projected.request_id == payload.request_id
    assert projected.request is payload.request
    assert projected.data == {}
    payload.data[NO_SPEECH] = True
    assert project_talker_to_code2wav(payload).data == {NO_SPEECH: True}


def test_qwen_speech_config_wires_request_granular_active_subgraph() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="model")
    image_encoder = make_stage(config, "image_encoder")
    thinker = make_stage(config, "thinker")
    encoder_route_fn = import_string(image_encoder.route_fn)
    route_fn = import_string(thinker.route_fn)
    stream_done_to_fn = import_string(thinker.stream_done_to_fn)
    terminal_stages_fn = import_string(config.terminal_stages_fn)

    text_payload = StagePayload(
        request_id="text",
        request=OmniRequest(inputs=[], metadata={"output_modalities": ["text"]}),
        data={},
    )
    audio_payload = StagePayload(
        request_id="audio",
        request=OmniRequest(inputs=[], metadata={"output_modalities": ["audio"]}),
        data={},
    )
    default_payload = StagePayload(
        request_id="default",
        request=OmniRequest(inputs=[]),
        data={},
    )

    assert encoder_route_fn("text", text_payload) == "thinker"
    assert route_fn("text", text_payload) == "decode"
    assert stream_done_to_fn("text", text_payload) == ["decode"]
    assert terminal_stages_fn(text_payload.request) == ["decode"]

    assert encoder_route_fn("audio", audio_payload) == ["thinker", "talker_ar"]
    assert route_fn("audio", audio_payload) == "decode"
    assert stream_done_to_fn("audio", audio_payload) == ["talker_ar", "decode"]
    assert terminal_stages_fn(audio_payload.request) == ["decode", "code2wav"]

    assert encoder_route_fn("default", default_payload) == ["thinker", "talker_ar"]
    assert route_fn("default", default_payload) == "decode"
    assert stream_done_to_fn("default", default_payload) == ["talker_ar", "decode"]
    assert terminal_stages_fn(default_payload.request) == ["decode", "code2wav"]


def test_qwen_preprocessing_routes_only_active_encoder_branches() -> None:
    def make_payload(encoder_inputs):
        return make_qwen_payload(make_qwen_state(encoder_inputs=encoder_inputs))

    cases = [
        (
            {
                "image_encoder": {"_skip": True, "_result": {}},
                "audio_encoder": {"_skip": True, "_result": {}},
            },
            ["mm_aggregate"],
            ["preprocessing"],
        ),
        (
            {"audio_encoder": {}},
            ["mm_aggregate"],
            ["preprocessing"],
        ),
        (
            {"audio_encoder": {"cache_key": "audio-cache"}},
            ["mm_aggregate"],
            ["preprocessing"],
        ),
        (
            {
                "audio_encoder": {
                    "_active": False,
                    "input_features": torch.ones((1, 2, 3)),
                }
            },
            ["mm_aggregate"],
            ["preprocessing"],
        ),
        (
            {"image_encoder": {}},
            ["mm_aggregate"],
            ["preprocessing"],
        ),
        (
            {"audio_encoder": {"input_features": torch.ones((1, 2, 3))}},
            ["audio_encoder", "mm_aggregate"],
            ["preprocessing", "audio_encoder"],
        ),
        (
            {"image_encoder": {"pixel_values": torch.ones((1, 3))}},
            ["image_encoder", "mm_aggregate"],
            ["preprocessing", "image_encoder"],
        ),
        (
            {"image_encoder": {"pixel_values_videos": torch.ones((1, 3))}},
            ["image_encoder", "mm_aggregate"],
            ["preprocessing", "image_encoder"],
        ),
        (
            {
                "image_encoder": {"pixel_values": torch.ones((1, 3))},
                "audio_encoder": {"input_features": torch.ones((1, 2, 3))},
            },
            ["image_encoder", "audio_encoder", "mm_aggregate"],
            ["preprocessing", "image_encoder", "audio_encoder"],
        ),
    ]

    for encoder_inputs, expected_next, expected_wait in cases:
        payload = make_payload(encoder_inputs)
        assert resolve_preprocessing_next_stages(payload.request_id, payload) == (
            expected_next
        )
        expected_speech_next = [
            stage for stage in expected_next if stage != "mm_aggregate"
        ] + ["thinker", "talker_ar"]
        assert resolve_preprocessing_next_stages_speech(
            payload.request_id, payload
        ) == (expected_speech_next)
        aggregate_payload = project_preprocessing_to_mm_aggregate(payload)
        assert (
            resolve_mm_aggregate_wait_sources(
                aggregate_payload.request_id,
                "preprocessing",
                aggregate_payload,
            )
            == expected_wait
        )
        assert (
            resolve_mm_aggregate_wait_sources(
                aggregate_payload.request_id,
                "audio_encoder",
                aggregate_payload,
            )
            is None
        )


def test_qwen_aggregate_projection_marks_uncached_active_encoder_inputs() -> None:
    state = make_qwen_state(
        encoder_inputs={
            "audio_encoder": {"input_features": torch.ones((1, 2, 3))},
            "image_encoder": {"_skip": True, "_result": {}},
        }
    )

    projected = project_preprocessing_to_mm_aggregate(make_qwen_payload(state))
    projected_state = Qwen3OmniPipelineState.from_dict(projected.data)

    assert projected_state.encoder_inputs == {
        "audio_encoder": {"_active": True},
        "image_encoder": {"_skip": True},
    }
    assert resolve_mm_aggregate_wait_sources(
        projected.request_id,
        "preprocessing",
        projected,
    ) == ["preprocessing", "audio_encoder"]


def test_qwen_builder_omits_mem_fraction_static_by_default() -> None:
    server_args = build_sglang_server_args(
        "dummy",
        context_length=8192,
        tp_size=2,
        random_seed=777,
    )

    assert server_args.mem_fraction_static is None
    assert server_args.context_length == 8192
    assert server_args.tp_size == 2
    assert server_args.random_seed == 777
    assert server_args.cuda_graph_backend_prefill == "disabled"


def test_qwen_builder_maps_legacy_cuda_graph_knobs_to_decode() -> None:
    server_args = build_sglang_server_args(
        "dummy",
        context_length=8192,
        cuda_graph_max_bs=16,
        cuda_graph_bs=[1, 2, 4, 8, 12, 16],
    )

    assert server_args.cuda_graph_max_bs_decode == 16
    assert server_args.cuda_graph_bs_decode == [1, 2, 4, 8, 12, 16]
    assert server_args.cuda_graph_backend_prefill == "disabled"


def test_qwen_builder_rejects_conflicting_decode_cuda_graph_knobs() -> None:
    with pytest.raises(ValueError, match="Conflicting cuda_graph_max_bs"):
        build_sglang_server_args(
            "dummy",
            context_length=8192,
            cuda_graph_max_bs=16,
            cuda_graph_max_bs_decode=32,
        )


def test_qwen_builder_forwards_explicit_mem_fraction_static() -> None:
    server_args = build_sglang_server_args(
        "dummy",
        context_length=4096,
        mem_fraction_static=0.82,
        dtype="bfloat16",
    )

    assert server_args.mem_fraction_static == 0.82
    assert server_args.dtype == "bfloat16"


def test_qwen_encoder_mem_reserve_applies_only_to_valid_auto_values() -> None:
    server_args = SimpleNamespace(mem_fraction_static=0.929)

    apply_encoder_mem_reserve(server_args, 0.05)

    assert resolution_result(server_args, "mem_fraction_static") == 0.879

    apply_encoder_mem_reserve(server_args, 0.0)
    assert resolution_result(server_args, "mem_fraction_static") == 0.879

    with pytest.raises(ValueError, match="below the safe floor"):
        apply_encoder_mem_reserve(SimpleNamespace(mem_fraction_static=0.15), 0.10)

    for invalid_reserve in (-0.01, 1.0):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            apply_encoder_mem_reserve(
                SimpleNamespace(mem_fraction_static=0.929),
                invalid_reserve,
            )


def resolve_broadcast_mem_fraction(config, value):
    """Apply the broadcast --mem-fraction-static the way `sgl-omni serve` does."""
    return (
        ConfigResolver(config)
        .resolve(
            patches_from_broadcast_flags(
                config,
                mem_fraction_static=value,
            )
        )
        .config
    )


def test_qwen_broadcast_mem_fraction_targets_only_engine_stages() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")

    resolved = resolve_broadcast_mem_fraction(config, 0.80)

    assert engine_mem_fraction_static(resolved, "thinker") == 0.80
    assert engine_mem_fraction_static(resolved, "talker_ar") == 0.80
    for non_ar_stage in ("image_encoder", "audio_encoder", "code2wav"):
        assert server_args_overrides(resolved, non_ar_stage) == {}


def test_qwen_partial_dotted_override_falls_back_to_the_broadcast() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    patches = patches_from_broadcast_flags(
        config,
        mem_fraction_static=0.80,
    )
    merged = ConfigManager(config).merge_config(
        [("thinker.engine.mem_fraction_static", "0.70")],
        extra_patches=patches,
    )

    assert engine_mem_fraction_static(merged, "thinker") == 0.70
    assert engine_mem_fraction_static(merged, "talker_ar") == 0.80


def test_qwen_broadcast_mem_fraction_keeps_other_engine_settings() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    merged = ConfigManager(config).merge_config(
        [("thinker.engine.disable_cuda_graph", "true")],
        extra_patches=patches_from_broadcast_flags(
            config,
            mem_fraction_static=0.80,
        ),
    )

    resolved = resolve_stage_factory_args(make_stage(merged, "thinker"), merged)
    assert resolved["server_args_overrides"]["mem_fraction_static"] == 0.80
    assert resolved["server_args_overrides"]["disable_cuda_graph"] is True


def test_qwen_broadcast_rejects_invalid_mem_fraction_without_partial_write() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    original = config.model_dump()

    # Range is the schema's rule: the flag builds patches, and resolution
    # refuses the out-of-range value without touching the source config.
    patches = patches_from_broadcast_flags(config, mem_fraction_static=1.0)
    with pytest.raises(ValueError, match="mem_fraction_static"):
        ConfigManager(config).merge_config([], extra_patches=patches)

    assert config.model_dump() == original


def test_qwen_broadcast_rejects_pipelines_without_an_engine_stage() -> None:
    config = PipelineConfig(
        model_path="dummy",
        stages=[
            StageConfig(
                name="preprocessing",
                process="pipeline",
                factory_path=(
                    "sglang_omni.models.qwen3_omni.stages."
                    "create_preprocessing_executor"
                ),
                terminal=True,
            )
        ],
    )

    with pytest.raises(typer.BadParameter, match="engine stage"):
        patches_from_broadcast_flags(
            config,
            mem_fraction_static=0.80,
        )


def test_qwen_encoder_mem_reserve_routes_as_scheduler_group_value() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")

    merged = ConfigManager(config).merge_config(
        [("thinker.factory.encoder_mem_reserve", "0.15")]
    )

    thinker_args = resolve_stage_factory_args(make_stage(merged, "thinker"), merged)
    assert thinker_args["encoder_mem_reserve"] == 0.15
    assert "encoder_mem_reserve" not in thinker_args.get("server_args_overrides", {})
    assert make_stage(merged, "talker_ar").factory.encoder_mem_reserve is None


@pytest.mark.parametrize(
    ("speech_enabled", "execution_mode", "has_draft"),
    [
        (False, "request", False),
        (True, "request", False),
        (False, "session", False),
        (True, "session", False),
        (True, "session", True),
    ],
)
def test_qwen_thinker_cuda_graph_capture_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    speech_enabled: bool,
    execution_mode: str,
    has_draft: bool,
) -> None:
    from sglang.srt.arg_groups import model_override_base
    from sglang.srt.utils import hf_transformers_utils

    from sglang_omni.model_runner import thinker_model_runner
    from sglang_omni.models.qwen3_omni import bootstrap, request_builders
    from sglang_omni.models.qwen3_omni import (
        thinker_model_runner as qwen_thinker_runner,
    )
    from sglang_omni.scheduling import bootstrap as scheduling_bootstrap
    from sglang_omni.scheduling import omni_scheduler, sglang_backend
    from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
    from sglang_omni.vendor.sglang import server_args as server_args_module

    server_args = SimpleNamespace(
        enable_streaming_session=True,
        disable_cuda_graph=False,
        speculative_algorithm=None,
        enable_return_hidden_states=False,
        return_hidden_states_mode=None,
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=CudaGraphBackend.DISABLED)
        ),
    )
    infrastructure_saw_graph_disabled: list[bool] = []
    infrastructure_saw_return_hidden: list[bool] = []
    infrastructure_kwargs: list[dict] = []
    graph_init_workers: list[tuple[object, bool, str | None]] = []
    generic_runner_calls: list[tuple[object, object]] = []
    qwen_runner_calls: list[tuple[object, object]] = []
    output_proc = object()
    prompt_hidden_store = SimpleNamespace(destroy=lambda: None)
    events: list[str] = []

    class FakeThinker:
        def set_talker_layers_to_capture(self) -> None:
            events.append("layers")

    class FakeModelRunner:
        model = FakeThinker()

        def init_cuda_graphs(self) -> None:
            raise AssertionError("Qwen bootstrap must use the shared graph helper")

    monkeypatch.setattr(model_override_base, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        server_args_module,
        "override_server_args",
        lambda args, source, **fields: [
            setattr(args, name, value) for name, value in fields.items()
        ],
    )

    model_config = SimpleNamespace(
        model_path="model",
        vocab_size=10,
        hf_config=SimpleNamespace(thinker_config=object()),
    )
    model_worker = SimpleNamespace(
        speculative_worker=object() if has_draft else None,
        model_runner=FakeModelRunner(),
        model_config=model_config,
        # Real ModelWorker always carries this; init_sglang_cuda_graphs reads
        # it to decide whether to apply the prefill embeds view.
        enable_prefill_input_embeds=False,
    )

    def fake_create_infrastructure(*args, **kwargs):
        infrastructure_saw_graph_disabled.append(bool(args[0].disable_cuda_graph))
        infrastructure_saw_return_hidden.append(
            bool(args[0].enable_return_hidden_states)
        )
        infrastructure_kwargs.append(dict(kwargs))
        return (
            model_worker,
            object(),
            object(),
            object(),
            model_config,
        )

    monkeypatch.setattr(
        scheduling_bootstrap,
        "create_sglang_infrastructure",
        fake_create_infrastructure,
    )

    def fake_init_sglang_cuda_graphs(worker: object) -> None:
        assert server_args.disable_cuda_graph is False
        events.append("graphs")
        graph_init_workers.append(
            (
                worker,
                server_args.enable_return_hidden_states,
                server_args.return_hidden_states_mode,
            )
        )

    monkeypatch.setattr(
        scheduling_bootstrap,
        "init_sglang_cuda_graphs",
        fake_init_sglang_cuda_graphs,
    )
    monkeypatch.setattr(
        hf_transformers_utils, "get_tokenizer", lambda *a, **k: object()
    )
    ordinary_request_builder = Mock()
    ordinary_result_adapter = Mock()
    ordinary_stream_builder = Mock()
    make_adapters = Mock(
        return_value=(ordinary_request_builder, ordinary_result_adapter)
    )
    make_stream_builder = Mock(return_value=ordinary_stream_builder)
    monkeypatch.setattr(
        request_builders, "make_thinker_scheduler_adapters", make_adapters
    )
    monkeypatch.setattr(
        request_builders,
        "make_thinker_stream_output_builder",
        make_stream_builder,
    )
    monkeypatch.setattr(
        sglang_backend, "SGLangOutputProcessor", lambda **kwargs: output_proc
    )
    monkeypatch.setattr(
        thinker_model_runner,
        "ThinkerModelRunner",
        lambda model_worker, output_proc, *, capture_prompt_hidden_states: (
            generic_runner_calls.append(
                (model_worker, output_proc, capture_prompt_hidden_states)
            )
            or SimpleNamespace(prompt_hidden_store=prompt_hidden_store)
        ),
    )
    monkeypatch.setattr(
        qwen_thinker_runner,
        "Qwen3OmniThinkerModelRunner",
        lambda model_worker, output_proc, *, capture_prompt_hidden_states: (
            qwen_runner_calls.append(
                (model_worker, output_proc, capture_prompt_hidden_states)
            )
            or SimpleNamespace(prompt_hidden_store=prompt_hidden_store)
        ),
    )
    monkeypatch.setattr(
        omni_scheduler,
        "OmniScheduler",
        lambda **kwargs: SimpleNamespace(outbox=Mock(), **kwargs),
    )

    session_runner = Mock()
    session_adapter = Mock()
    monkeypatch.setattr(
        thinker_session_runner, "QwenSessionThinkerModelRunner", session_runner
    )
    monkeypatch.setattr(bootstrap, "QwenThinkerSessionAdapter", session_adapter)
    scheduler = bootstrap.create_thinker_scheduler(
        server_args,
        speech_enabled=speech_enabled,
        execution_mode=execution_mode,
        enable_async_decode=False,
    )

    is_capturing = speech_enabled and execution_mode == "request"
    assert infrastructure_saw_graph_disabled == [False]
    assert infrastructure_kwargs[0]["enable_async_decode"] is False
    assert scheduler.enable_async_decode is False
    assert infrastructure_kwargs[0]["defer_cuda_graph_capture"] is is_capturing
    assert infrastructure_saw_return_hidden == [is_capturing]
    assert graph_init_workers == (
        [(model_worker, True, "full")] if is_capturing else []
    )
    assert events == (["layers", "graphs"] if is_capturing else [])
    assert server_args.enable_return_hidden_states is False
    assert server_args.return_hidden_states_mode is None
    assert server_args.disable_cuda_graph is False
    assert scheduler.server_args is server_args
    assert scheduler.request_builder is ordinary_request_builder
    assert scheduler.result_adapter is ordinary_result_adapter
    assert scheduler.stream_output_builder is ordinary_stream_builder
    make_adapters.assert_called_once()
    assert make_adapters.call_args.kwargs["capture_prompt_hidden_states"] is (
        speech_enabled and execution_mode == "request"
    )
    assert make_adapters.call_args.kwargs["is_speculative"] is has_draft
    make_stream_builder.assert_called_once_with(
        speech_enabled=speech_enabled,
        prompt_hidden_store=scheduler.model_runner.prompt_hidden_store,
    )
    assert (
        scheduler.shutdown_callback
        is scheduler.model_runner.prompt_hidden_store.destroy
    )
    if execution_mode == "request":
        assert generic_runner_calls == (
            [(model_worker, output_proc, True)] if speech_enabled else []
        )
        assert qwen_runner_calls == (
            [] if speech_enabled else [(model_worker, output_proc, False)]
        )
        assert getattr(scheduler, "session_adapter", None) is None
    else:
        assert generic_runner_calls == qwen_runner_calls == []
        session_runner.assert_called_once_with(
            model_worker, output_proc, capture_prompt_hidden_states=False
        )
        assert scheduler.model_runner is session_runner.return_value
        assert scheduler.session_adapter is session_adapter.return_value
        assert session_adapter.call_args.kwargs["is_speculative"] is has_draft
        assert session_adapter.return_value.outbox is scheduler.outbox


def test_qwen_thinker_enables_and_attests_breakable_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.srt.arg_groups import model_override_base
    from sglang.srt.utils import hf_transformers_utils

    from sglang_omni.models.qwen3_omni import bootstrap, request_builders
    from sglang_omni.models.qwen3_omni import (
        thinker_model_runner as qwen_thinker_runner,
    )
    from sglang_omni.scheduling import bootstrap as scheduling_bootstrap
    from sglang_omni.scheduling import omni_scheduler, sglang_backend
    from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
    from sglang_omni.utils import cuda_graph_batch_validator
    from sglang_omni.vendor.sglang import server_args as server_args_module

    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        speculative_algorithm=None,
        enable_return_hidden_states=False,
        return_hidden_states_mode=None,
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=CudaGraphBackend.BREAKABLE)
        ),
    )
    captured: dict[str, object] = {}
    attest_calls: list[tuple[object, object]] = []
    graph_init_workers: list[object] = []
    output_proc_kwargs: list[dict[str, object]] = []
    qwen_runner_calls: list[tuple[object, object]] = []
    events: list[str] = []
    model = SimpleNamespace(
        set_talker_layers_to_capture=lambda: events.append("layers")
    )
    output_proc = object()
    monkeypatch.setattr(model_override_base, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        server_args_module,
        "override_server_args",
        lambda args, source, **fields: [
            setattr(args, name, value) for name, value in fields.items()
        ],
    )
    model_config = SimpleNamespace(
        model_path="model",
        vocab_size=10,
        hf_config=SimpleNamespace(thinker_config=object()),
    )
    model_worker = SimpleNamespace(
        speculative_worker=None,
        model_runner=SimpleNamespace(model=model),
        model_config=model_config,
    )

    def fake_create_infrastructure(*args, **kwargs):
        captured.update(kwargs)
        return (
            model_worker,
            object(),
            object(),
            object(),
            model_config,
        )

    monkeypatch.setattr(
        scheduling_bootstrap,
        "create_sglang_infrastructure",
        fake_create_infrastructure,
    )

    monkeypatch.setattr(
        scheduling_bootstrap,
        "init_sglang_cuda_graphs",
        lambda worker: events.append("graphs") or graph_init_workers.append(worker),
    )
    monkeypatch.setattr(
        cuda_graph_batch_validator,
        "attest_prefill_cuda_graphs",
        lambda runner, *, operator_selected: events.append("attest")
        or attest_calls.append((runner, operator_selected)),
    )
    monkeypatch.setattr(
        hf_transformers_utils, "get_tokenizer", lambda *a, **k: object()
    )
    monkeypatch.setattr(
        request_builders,
        "make_thinker_scheduler_adapters",
        lambda **kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        request_builders,
        "make_thinker_stream_output_builder",
        lambda *, speech_enabled, prompt_hidden_store: object(),
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: output_proc_kwargs.append(kwargs) or output_proc,
    )
    monkeypatch.setattr(
        qwen_thinker_runner,
        "Qwen3OmniThinkerModelRunner",
        lambda model_worker, output_proc, *, capture_prompt_hidden_states: (
            qwen_runner_calls.append(
                (model_worker, output_proc, capture_prompt_hidden_states)
            )
            or SimpleNamespace(prompt_hidden_store=None)
        ),
    )
    monkeypatch.setattr(omni_scheduler, "OmniScheduler", SimpleNamespace)

    scheduler = bootstrap.create_thinker_scheduler(
        server_args, speech_enabled=True, enable_async_decode=False
    )

    assert captured["enable_prefill_input_embeds"] is True
    assert captured["defer_cuda_graph_capture"] is True
    assert graph_init_workers == [model_worker]
    assert events == ["layers", "graphs", "attest"]
    assert attest_calls == [(model_worker.model_runner, False)]
    assert output_proc_kwargs == [{}]
    assert qwen_runner_calls == [(model_worker, output_proc, True)]
    assert scheduler.server_args is server_args


@pytest.mark.parametrize("prefill_backend", ["breakable", "disabled"])
@pytest.mark.parametrize("execution_mode", ["request", "session"])
def test_qwen_talker_enables_and_attests_breakable_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch, prefill_backend: str, execution_mode: str
) -> None:
    from sglang.srt.utils import hf_transformers_utils

    from sglang_omni.models.qwen3_omni import (
        bootstrap,
        request_builders,
        talker_model_runner,
        talker_scheduler,
    )
    from sglang_omni.scheduling import bootstrap as scheduling_bootstrap
    from sglang_omni.scheduling import sglang_backend
    from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
    from sglang_omni.utils import cuda_graph_batch_validator

    server_args = SimpleNamespace(
        enable_streaming_session=True,
        disable_cuda_graph=False,
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=prefill_backend)
        ),
    )
    captured = {}
    attest_calls = []
    graph_init_samplers = []
    talker_config = SimpleNamespace(
        text_config=SimpleNamespace(vocab_size=3072),
        codec_bos_id=1,
        codec_eos_token_id=2,
        codec_nothink_id=3,
        codec_think_bos_id=4,
        codec_think_eos_id=5,
        codec_pad_id=6,
        speaker_id={"ethan": 0},
    )
    model_config = SimpleNamespace(
        model_path="model",
        vocab_size=10,
        hf_config=SimpleNamespace(
            thinker_config=SimpleNamespace(
                audio_token_id=7, image_token_id=8, video_token_id=9
            ),
            talker_config=talker_config,
            tts_bos_token_id=10,
            tts_eos_token_id=11,
            tts_pad_token_id=12,
            im_start_token_id=13,
            im_end_token_id=14,
            system_token_id=15,
            user_token_id=16,
            assistant_token_id=17,
        ),
    )
    model_runner = SimpleNamespace(
        model=SimpleNamespace(), sampler=object(), model_config=model_config
    )
    model_worker = SimpleNamespace(model_runner=model_runner, model_config=model_config)

    def fake_create_infrastructure(*args, **kwargs):
        captured.update(kwargs)
        return (model_worker, object(), object(), object(), model_config)

    class FakeTalkerScheduler(SimpleNamespace):
        outbox = object()

        def bind_model_runner(self, runner) -> None:
            self.model_runner = runner

    monkeypatch.setattr(
        talker_scheduler, "configure_talker_server_args", lambda *a, **k: True
    )
    monkeypatch.setattr(
        scheduling_bootstrap, "create_sglang_infrastructure", fake_create_infrastructure
    )
    monkeypatch.setattr(
        scheduling_bootstrap,
        "init_sglang_cuda_graphs",
        lambda worker: graph_init_samplers.append(worker.model_runner.model.sampler),
    )
    monkeypatch.setattr(
        cuda_graph_batch_validator,
        "attest_prefill_cuda_graphs",
        lambda runner, *, operator_selected: attest_calls.append(
            (runner, operator_selected, len(graph_init_samplers))
        ),
    )
    monkeypatch.setattr(
        hf_transformers_utils, "get_tokenizer", lambda *a, **k: object()
    )
    ordinary_request_builder = Mock()
    ordinary_result_adapter = Mock()
    ordinary_chunk_handler = Mock()
    ordinary_done_handler = Mock()
    make_adapters = Mock(
        return_value=(
            ordinary_request_builder,
            ordinary_result_adapter,
            ordinary_chunk_handler,
            ordinary_done_handler,
        )
    )
    monkeypatch.setattr(
        request_builders, "make_talker_scheduler_adapters", make_adapters
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", lambda: object())
    monkeypatch.setattr(talker_scheduler, "QwenTalkerScheduler", FakeTalkerScheduler)
    monkeypatch.setattr(
        talker_model_runner,
        "QwenTalkerModelRunner",
        lambda *args, **kwargs: object(),
    )

    session_adapter = Mock()
    monkeypatch.setattr(bootstrap, "QwenTalkerSessionAdapter", session_adapter)
    monkeypatch.setattr(bootstrap, "TalkerPrefillBuilder", Mock())
    scheduler = bootstrap.create_talker_scheduler(
        server_args,
        execution_mode=execution_mode,
        operator_selected_prefill_backend=True,
        enable_partial_start=True,
    )
    assert scheduler.enable_partial_start is True
    if execution_mode == "request":
        assert getattr(scheduler, "session_adapter", None) is None
        assert scheduler.request_builder is ordinary_request_builder
        assert scheduler.result_adapter is ordinary_result_adapter
        assert scheduler.stream_chunk_handler is ordinary_chunk_handler
        assert scheduler.stream_done_handler is ordinary_done_handler
        make_adapters.assert_called_once()
    else:
        adapter = session_adapter.return_value
        assert scheduler.session_adapter is adapter
        assert adapter.outbox is scheduler.outbox
        assert scheduler.request_builder is None
        assert scheduler.stream_chunk_handler is adapter.append_text_chunk
        assert scheduler.stream_done_handler is adapter.mark_thinker_done
        make_adapters.assert_not_called()

    is_breakable = prefill_backend == CudaGraphBackend.BREAKABLE
    assert captured["enable_prefill_input_embeds"] is is_breakable
    assert captured["defer_cuda_graph_capture"] is True
    assert graph_init_samplers == [model_runner.sampler]
    assert attest_calls == ([(model_runner, True, 1)] if is_breakable else [])


def test_qwen_cli_thinker_tp_override_applies_tp_size_and_gpus() -> None:
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")

    merged = ConfigManager(config).merge_config(
        [("thinker.tp_size", "2"), ("thinker.gpu", "[0, 1]")]
    )

    thinker = make_stage(merged, "thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]


def test_qwen_text_thinker_tp_builds_topology_without_memory_fractions() -> None:
    config = Qwen3OmniPipelineConfig(model_path="dummy")

    resolved = resolve_broadcast_mem_fraction(config, 0.82)
    merged = ConfigManager(resolved).merge_config(
        [
            ("thinker.process", "thinker"),
            ("thinker.tp_size", "2"),
            ("thinker.gpu", "[0, 1]"),
        ]
    )

    build_stage_placement_plan(merged)
    topology = build_compiled_process_topology(merged)

    thinker = make_stage(merged, "thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert thinker.gpu_memory_fraction is None
    assert topology.tp_stage_to_processes["thinker"] == ("thinker_tp0", "thinker_tp1")


def test_qwen_thinker_tp_disables_custom_all_reduce_across_configs() -> None:
    """TP>1 thinker must drop the custom all-reduce kernel (parity w/ MingOmni).

    Regression guard for issue #760: a ``sglang_omni serve`` launch (not just the
    example script) must auto-inject ``disable_custom_all_reduce`` for the
    multi-process thinker TP path.
    """
    for cls in (
        Qwen3OmniPipelineConfig,
        Qwen3OmniSpeechPipelineConfig,
        Qwen3OmniSpeechColocatedPipelineConfig,
    ):
        assert cls.tensor_parallel_server_args_overrides(
            stage_name="thinker", tp_size=2
        ) == {"disable_custom_all_reduce": True}
        assert (
            cls.tensor_parallel_server_args_overrides(stage_name="thinker", tp_size=1)
            == {}
        )
        for stage_name in ("audio_encoder", "image_encoder", "talker_ar", "code2wav"):
            assert (
                cls.tensor_parallel_server_args_overrides(
                    stage_name=stage_name, tp_size=4
                )
                == {}
            )


def test_thinker_tp_disable_custom_all_reduce_uses_shared_config_hook() -> None:
    classes = (
        Qwen3OmniPipelineConfig,
        Qwen3OmniSpeechPipelineConfig,
        Qwen3OmniSpeechColocatedPipelineConfig,
        MingOmniPipelineConfig,
        MingOmniSpeechPipelineConfig,
        MingOmniStreamingSpeechPipelineConfig,
    )

    for cls in classes:
        assert "tensor_parallel_server_args_overrides" not in cls.__dict__
        assert cls.tensor_parallel_server_args_overrides(
            stage_name="thinker",
            tp_size=2,
        ) == {"disable_custom_all_reduce": True}


def test_qwen_cli_serve_applies_thinker_tp_override_to_server_args(monkeypatch) -> None:
    """End-to-end: the TP pass writes disable_custom_all_reduce into the
    thinker stage engine args when TP>1 is configured (issue #760)."""
    monkeypatch.setattr(
        "sglang_omni.cli.serve.should_disable_custom_all_reduce_for_gpus",
        lambda *args, **kwargs: True,
    )
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    merged = ConfigManager(config).merge_config(
        [("thinker.tp_size", "2"), ("thinker.gpu", "[0, 1]")]
    )
    resolved = apply_tensor_parallel_engine_overrides(merged)

    assert (
        server_args_overrides(resolved, "thinker")["disable_custom_all_reduce"] is True
    )
    assert "disable_custom_all_reduce" not in server_args_overrides(
        resolved, "audio_encoder"
    )


def test_qwen_cli_serve_enables_custom_all_reduce_on_p2p_mesh(monkeypatch) -> None:
    monkeypatch.setattr(
        "sglang_omni.cli.serve.should_disable_custom_all_reduce_for_gpus",
        lambda *args, **kwargs: False,
    )
    config = Qwen3OmniSpeechPipelineConfig(model_path="dummy")
    merged = ConfigManager(config).merge_config(
        [("thinker.tp_size", "2"), ("thinker.gpu", "[0, 1]")]
    )
    resolved = apply_tensor_parallel_engine_overrides(merged)

    assert (
        server_args_overrides(resolved, "thinker")["disable_custom_all_reduce"] is False
    )


def test_qwen_thinker_auto_path_applies_encoder_reserve() -> None:
    server_args = SimpleNamespace(mem_fraction_static=0.929)

    applied = qwen_stages.apply_qwen_thinker_encoder_reserve(
        server_args,
        has_explicit_mem_fraction_static=False,
        encoder_mem_reserve=0.05,
    )

    assert applied is True
    assert resolution_result(server_args, "mem_fraction_static") == 0.879


def test_qwen_thinker_explicit_pin_bypasses_encoder_reserve() -> None:
    server_args = SimpleNamespace(mem_fraction_static=0.70)

    applied = qwen_stages.apply_qwen_thinker_encoder_reserve(
        server_args,
        has_explicit_mem_fraction_static=True,
        encoder_mem_reserve=0.20,
    )

    assert applied is False
    assert server_args.mem_fraction_static == 0.70


def test_qwen_mm_aggregate_keeps_lightweight_inputs_and_prunes_after_merge() -> None:
    """Preserves lightweight fan-in payloads and prunes consumed encoder tensors."""
    state = make_qwen_state(
        mm_inputs={
            "image": {
                "pixel_values": torch.ones((2, 3)),
                "image_grid_thw": torch.tensor([[1, 1, 2]]),
            },
            "audio": {
                "feature_attention_mask": torch.ones((1, 2), dtype=torch.long),
                "audio_feature_lengths": torch.tensor([2]),
            },
        },
        encoder_inputs={
            "image_encoder": {
                "cache_key": "image-cache",
                "pixel_values": torch.ones((2, 3)),
            },
            "audio_encoder": {
                "cache_key": "audio-cache",
                "input_features": torch.ones((1, 2, 3)),
            },
        },
    )

    projected = project_preprocessing_to_mm_aggregate(make_qwen_payload(state))
    projected_state = Qwen3OmniPipelineState.from_dict(projected.data)
    assert "pixel_values" not in projected_state.mm_inputs["image"]
    assert projected_state.encoder_inputs == {
        "image_encoder": {"cache_key": "image-cache", "_active": True},
        "audio_encoder": {"cache_key": "audio-cache", "_active": True},
    }

    image_state = Qwen3OmniPipelineState(
        encoder_outs={"image_encoder": {"image_embeds": torch.ones((2, 2))}}
    )
    audio_state = Qwen3OmniPipelineState(
        encoder_outs={
            "audio_encoder": {
                "audio_embeds": torch.ones((2, 2)),
                "audio_feature_lengths": torch.tensor([2]),
            }
        }
    )
    merged = merge_for_thinker(
        {
            "preprocessing": projected,
            "image_encoder": make_qwen_payload(image_state),
            "audio_encoder": make_qwen_payload(audio_state),
        }
    )
    merged_state = Qwen3OmniPipelineState.from_dict(merged.data)
    assert merged_state.encoder_inputs == {}
    assert merged_state.encoder_outs == {}
    assert "image_embeds" in merged_state.thinker_inputs["model_inputs"]
    assert "audio_embeds" in merged_state.thinker_inputs["model_inputs"]
    assert "pixel_values" not in merged_state.mm_inputs["image"]
    assert "input_features" not in merged_state.mm_inputs["audio"]
    assert merged_state.thinker_inputs["media_cache_keys"] == {
        "image": "image:image-cache",
        "video": "video:image-cache",
        "audio": "audio:audio-cache",
    }


def test_qwen_speech_preprocessing_route_excludes_talker_for_text_output() -> None:
    payload = StagePayload(
        request_id="req-text",
        request=OmniRequest(inputs=[], metadata={"output_modalities": ["text"]}),
        data=make_qwen_state(
            encoder_inputs={"audio_encoder": {"input_features": torch.ones((1, 2, 3))}}
        ).to_dict(),
    )

    assert resolve_preprocessing_next_stages_speech("req-text", payload) == [
        "audio_encoder",
        "thinker",
    ]


def test_qwen_talker_merge_carries_mrope_metadata_without_features() -> None:
    state = make_qwen_state(
        encoder_inputs={
            "image_encoder": {
                "cache_key": "image-cache",
                "pixel_values": torch.ones((2, 3)),
            },
        },
    )
    image_state = Qwen3OmniPipelineState(
        encoder_outs={
            "image_encoder": {
                "image_embeds": torch.ones((2, 2)),
                "image_grid_thw": torch.ones((1, 3), dtype=torch.long),
                "deepstack_visual_embeds_image": [torch.ones((2, 2))],
            }
        }
    )

    talker_merged = merge_for_talker(
        {
            "preprocessing": project_preprocessing_to_mm_aggregate(
                make_qwen_payload(state)
            ),
            "image_encoder": project_encoder_to_talker_ar(
                make_qwen_payload(image_state)
            ),
        }
    )

    talker_state = Qwen3OmniPipelineState.from_dict(talker_merged.data)
    assert list(talker_state.thinker_inputs["model_inputs"]) == ["image_grid_thw"]
    assert talker_state.prompt["input_ids"].tolist() == [11, 12, 13]
    assert talker_state.encoder_outs == {}
    assert talker_state.mm_inputs == {}


def test_qwen_talker_merge_of_audio_in_video_serves_the_reference_positions() -> None:
    grid, audio_feature_length, seconds_per_grid = [4, 4, 4], 300, 0.37
    input_ids = torch.tensor(
        [7, 8] + audio_in_video_span(grid, audio_feature_length) + [9], dtype=torch.long
    )
    video_tokens = (grid[0] * grid[1] * grid[2]) // SPATIAL_MERGE_SIZE**2
    audio_tokens = feat_extract_output_lengths(audio_feature_length)
    state = make_qwen_state(
        prompt={
            "prompt_text": "watch",
            "input_ids": input_ids,
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        },
        mm_inputs={
            "video": {
                "video_grid_thw": torch.tensor([grid], dtype=torch.long),
                "video_second_per_grid": torch.tensor([seconds_per_grid]),
                "use_audio_in_video": True,
            },
            "audio": {
                "feature_attention_mask": torch.ones(
                    (1, audio_feature_length), dtype=torch.long
                ),
                "audio_feature_lengths": torch.tensor([audio_feature_length]),
            },
        },
    )
    video_state = Qwen3OmniPipelineState(
        encoder_outs={
            "image_encoder": {
                "video_embeds": torch.ones((video_tokens, 2)),
                "video_grid_thw": torch.tensor([grid], dtype=torch.long),
                "deepstack_visual_embeds_video": [torch.ones((video_tokens, 2))],
            }
        }
    )
    audio_state = Qwen3OmniPipelineState(
        encoder_outs={
            "audio_encoder": {
                "audio_embeds": torch.ones((audio_tokens, 2)),
                "audio_feature_lengths": torch.tensor([audio_feature_length]),
                "audio_output_lengths": torch.tensor([audio_tokens]),
            }
        }
    )

    talker_merged = merge_for_talker(
        {
            "preprocessing": project_preprocessing_to_mm_aggregate(
                make_qwen_payload(state)
            ),
            "image_encoder": project_encoder_to_talker_ar(
                make_qwen_payload(video_state)
            ),
            "audio_encoder": project_encoder_to_talker_ar(
                make_qwen_payload(audio_state)
            ),
        }
    )

    talker_state = Qwen3OmniPipelineState.from_dict(talker_merged.data)
    model_inputs = talker_state.thinker_inputs["model_inputs"]
    positions, delta = compute_mrope_positions(
        talker_state.prompt["input_ids"], model_inputs, thinker_config_ns()
    )
    reference_positions, reference_delta = get_rope_index_qwen3_omni(
        spatial_merge_size=SPATIAL_MERGE_SIZE,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        tokens_per_second=None,
        input_ids=input_ids.unsqueeze(0),
        image_grid_thw=None,
        video_grid_thw=torch.tensor([grid], dtype=torch.long),
        second_per_grid_ts=torch.tensor([seconds_per_grid]),
        audio_token_id=AUDIO_TOKEN_ID,
        audio_start_token_id=AUDIO_START_TOKEN_ID,
        position_id_per_seconds=POSITION_ID_PER_SECONDS,
        use_audio_in_video=True,
        audio_seqlens=torch.tensor([audio_feature_length]),
    )
    served = reference_positions.squeeze(1).float().floor()
    assert not any(key.endswith("embeds") for key in model_inputs)
    assert torch.equal(positions.float(), served)
    assert torch.equal(delta.float(), reference_delta.float().floor())


def test_qwen_thinker_request_and_decode_contracts() -> None:
    """Preserves incremental text deltas, replacement-char suppression, and final text."""
    stream_state = Qwen3OmniPipelineState()
    tokenizer = FakeQwenTokenizer(pieces={1: "A", 2: "\ufffd", 3: "B"})
    first = list(
        decode_events(
            thinker_out={"output_ids": [1]},
            state=stream_state,
            tokenizer=tokenizer,
            eos_token_id=99,
            step=1,
        )
    )
    dropped = list(
        decode_events(
            thinker_out={"output_ids": [2]},
            state=stream_state,
            tokenizer=tokenizer,
            eos_token_id=99,
            step=2,
        )
    )
    final = list(
        decode_events(
            thinker_out={"output_ids": [1, 3, 99], "is_final": True},
            state=stream_state,
            tokenizer=FakeQwenTokenizer(pieces={1: "A", 3: "B"}),
            eos_token_id=99,
            step=3,
        )
    )
    assert first[0].payload == {"text": "A"}
    assert dropped == []
    assert final[0].type == "text_final"
    assert final[0].payload == {"text": "AB"}


def test_qwen_sglang_request_hashes_media_tokens_without_changing_mrope_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves hashed media pad tokens while M-RoPE still sees original ids."""
    captured: dict[str, torch.Tensor] = {}

    def fake_mrope(input_ids, model_inputs, thinker_config):
        del model_inputs, thinker_config
        captured["input_ids"] = input_ids.clone()
        return torch.zeros((3, input_ids.numel()), dtype=torch.long), torch.tensor(0)

    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.normalize",
        lambda self, tokenizer: None,
    )
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.verify",
        lambda self, vocab_size: None,
    )
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.request_builders.compute_mrope_positions",
        fake_mrope,
    )

    audio_token_id = 77
    input_ids = torch.tensor([10, audio_token_id, 11], dtype=torch.long)
    state = make_qwen_state(
        prompt={"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)},
        thinker_inputs={
            "model_inputs": {"audio_embeds": torch.ones((1, 4))},
            "media_cache_keys": {"audio": "audio:cache"},
        },
    )
    req_data = build_sglang_thinker_request(
        state,
        params={"max_new_tokens": 3, "seed": 123},
        tokenizer=FakeQwenTokenizer(),
        vocab_size=256,
        request_id="rid-1",
        thinker_config=SimpleNamespace(
            image_token_id=55,
            video_token_id=66,
            audio_token_id=audio_token_id,
        ),
        capture_prompt_hidden_states=False,
        speaks=False,
    )

    pad_values = req_data.req.omni_model_inputs["pad_values"]
    assert pad_values["audio"] >= 256
    assert int(req_data.input_ids[1]) == pad_values["audio"]
    assert captured["input_ids"].tolist() == input_ids.tolist()


def test_qwen_sglang_request_records_mm_token_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build records per-modality placeholder positions so the thinker prefill
    merge never has to derive placement from GPU tensors."""
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.normalize",
        lambda self, tokenizer: None,
    )
    monkeypatch.setattr(
        "sglang.srt.sampling.sampling_params.SamplingParams.verify",
        lambda self, vocab_size: None,
    )
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.request_builders.compute_mrope_positions",
        lambda input_ids, model_inputs, thinker_config: (
            torch.zeros((3, input_ids.numel()), dtype=torch.long),
            torch.tensor(0),
        ),
    )

    image_token_id, audio_token_id = 55, 77
    input_ids = torch.tensor(
        [10, image_token_id, image_token_id, 11, audio_token_id, 12],
        dtype=torch.long,
    )
    state = make_qwen_state(
        prompt={"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)},
        thinker_inputs={
            "model_inputs": {
                "image_embeds": torch.ones((2, 4)),
                "audio_embeds": torch.ones((1, 4)),
            },
            "media_cache_keys": {"audio": "audio:cache"},
        },
    )
    req_data = build_sglang_thinker_request(
        state,
        params={"max_new_tokens": 3},
        tokenizer=FakeQwenTokenizer(),
        vocab_size=256,
        request_id="rid-mm-pos",
        thinker_config=SimpleNamespace(
            image_token_id=image_token_id,
            video_token_id=66,
            audio_token_id=audio_token_id,
        ),
        capture_prompt_hidden_states=False,
        speaks=False,
    )

    positions = (
        req_data.req._omni_mm_positions
    )  # noqa: leading-underscore  # production name
    assert {k: v.tolist() for k, v in positions.items()} == {
        "image": [1, 2],
        "video": [],
        "audio": [4],
    }
    assert all(v.dtype == torch.int64 and not v.is_cuda for v in positions.values())


def encode_processed_tensor(tensor: torch.Tensor) -> dict[str, object]:
    tensor = tensor.contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
        "data": base64.b64encode(raw).decode("ascii"),
    }


def processed_bundle_state(
    tensors: dict[str, torch.Tensor],
) -> Qwen3OmniPipelineState:
    from sglang_omni.client import Client
    from sglang_omni.models.qwen3_omni.components import (
        preprocessor as preprocessor_mod,
    )
    from sglang_omni.serve.openai_api import build_rollout_generate_request
    from sglang_omni.serve.protocol import RolloutGenerateRequest

    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    request = RolloutGenerateRequest(
        input_ids=[7, 101, 103, 8],
        multimodal_train_inputs={
            "tensors": {
                name: encode_processed_tensor(tensor)
                for name, tensor in tensors.items()
            },
        },
    )
    payload = StagePayload(
        request_id="req-processed-guards",
        request=Client.build_omni_request(build_rollout_generate_request(request)),
        data={},
    )
    return Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)


def test_qwen_accepts_miles_image_processor_tensors() -> None:
    tensors = {
        "pixel_values": torch.ones((4, 3), dtype=torch.float32),
        "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }

    state = processed_bundle_state(tensors)

    image_inputs = state.encoder_inputs["image_encoder"]
    assert torch.equal(image_inputs["pixel_values"], tensors["pixel_values"])
    assert torch.equal(image_inputs["image_grid_thw"], tensors["image_grid_thw"])
    assert image_inputs["cache_key"].startswith("processed:")
    assert state.encoder_inputs["audio_encoder"] == {"_skip": True, "_result": {}}


def test_qwen_rejects_metadata_only_processed_bundle() -> None:
    with pytest.raises(ValueError, match="without pixel_values"):
        processed_bundle_state(
            {"video_grid_thw": torch.tensor([[1, 2, 3]], dtype=torch.long)}
        )


def test_qwen_rejects_unknown_processed_tensor_names() -> None:
    with pytest.raises(ValueError, match="unknown multimodal_train_inputs"):
        processed_bundle_state({"pixel_values_video": torch.ones((2, 2))})


@pytest.fixture
def decoded_audio_preprocessor(monkeypatch):
    import numpy as np

    from sglang_omni.models.qwen3_omni.components import preprocessor as mod

    class Processor:
        def __init__(self):
            self.audio_calls = []

        def apply_chat_template(self, *args, **kwargs):
            return "audio prompt"

        def __call__(self, *, audio, **kwargs):
            self.audio_calls.append(audio)
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "input_features": torch.ones(1, 2, 4),
                "feature_attention_mask": torch.ones(1, 4, dtype=torch.long),
            }

    pre = object.__new__(mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    pre.processor = Processor()
    pre.thread_processors = mod.ThreadProcessors(pre.processor, copies=0)
    for name in ("fps", "max_frames", "min_pixels", "max_pixels", "total_pixels"):
        setattr(pre, "default_video_" + name, None)
    pre.video_decode_threads = 16
    loaded = {"audio": [np.zeros(10000, dtype=np.float32)], "video": [], "loads": 0}

    async def audio_loader(raw, **kwargs):
        loaded["loads"] += 1
        return loaded["audio"] if raw else []

    async def video_loader(raw, **kwargs):
        return ([], None, loaded["video"])

    monkeypatch.setattr(mod, "ensure_audio_list_async", audio_loader)
    monkeypatch.setattr(mod, "ensure_video_list_async", video_loader)

    def run(
        *, audio=True, video=False, sr=16000, path="https://audio.invalid/same.wav"
    ):
        inputs = {
            "messages": [{"role": "user", "content": "hello"}],
            "audio_target_sr": sr,
        }
        if audio:
            inputs["audio"] = [path]
        if video:
            inputs.update(
                videos=["https://video.invalid/same.mp4"], use_audio_in_video=True
            )
        payload = StagePayload(
            request_id="cache-key", request=OmniRequest(inputs=inputs), data={}
        )
        state = Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)
        return state.encoder_inputs["audio_encoder"].get("cache_key")

    return pre, loaded, run


@pytest.mark.parametrize("audio,video", [(True, False), (False, True), (True, True)])
def test_qwen_audio_cache_key_tracks_decoded_content(
    decoded_audio_preprocessor, audio, video
):
    import numpy as np

    pre, loaded, run = decoded_audio_preprocessor
    if video:
        loaded["video"] = [np.zeros(10000, dtype=np.float32)]
    before = run(audio=audio, video=video)
    assert run(audio=audio, video=video) == before
    track = loaded["video" if video else "audio"][0]
    track[5000] = 0.5
    after = run(audio=audio, video=video)
    assert after != before
    assert run(audio=audio, video=video, sr=8000) != after
    assert loaded["loads"] == 4
    assert pre.processor.audio_calls[-1][0] is track


def test_qwen_audio_cache_key_distinguishes_unsampled_file_content(
    decoded_audio_preprocessor, tmp_path
):
    import wave

    import numpy as np

    from sglang_omni.preprocessing.cache_key import hash_file_sampled

    _, loaded, run = decoded_audio_preprocessor
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    keys = []
    for index, path in enumerate(paths):
        samples = np.zeros(10000, dtype=np.int16)
        samples[5000] = index * 1000
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, len(samples), "NONE", "not compressed"))
            wav.writeframes(samples.tobytes())
        loaded["audio"] = [samples.astype(np.float32) / 32768]
        keys.append(run(path=str(path)))
    assert hash_file_sampled(paths[0]) == hash_file_sampled(paths[1])
    assert keys[0] != keys[1]


def test_qwen_audio_cache_key_requires_complete_content(decoded_audio_preprocessor):
    import numpy as np

    _, loaded, run = decoded_audio_preprocessor
    a, b = np.zeros(5, dtype=np.float32), np.ones(5, dtype=np.float32)
    loaded["audio"] = [a, b]
    forward = run()
    loaded["audio"] = [b, a]
    assert run() != forward
    loaded["video"] = [[object()]]
    assert run(video=True) is None


@pytest.mark.parametrize("changed", ["image", "video"])
def test_qwen_visual_cache_key_tracks_decoded_content(
    decoded_audio_preprocessor, monkeypatch, changed
):
    from PIL import Image

    from sglang_omni.models.qwen3_omni.components import preprocessor as mod

    pre, _, _ = decoded_audio_preprocessor
    media = {"image": Image.new("RGB", (2, 2), "red"), "video": torch.zeros(4, 3, 2, 2)}

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return "visual prompt"

        def __call__(self, **kwargs):
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "pixel_values": torch.ones(1, 3),
            }

    async def image_loader(raw, **kwargs):
        return [media["image"]]

    async def video_loader(raw, **kwargs):
        return [media["video"]], [2.0], None

    pre.processor = Processor()
    pre.thread_processors = mod.ThreadProcessors(pre.processor, copies=0)
    monkeypatch.setattr(mod, "ensure_image_list_async", image_loader)
    monkeypatch.setattr(mod, "ensure_video_list_async", video_loader)

    def run(name="same"):
        inputs = {
            "messages": [{"role": "user", "content": "hello"}],
            "images": [f"https://media.invalid/{name}.png"],
            "videos": [f"https://media.invalid/{name}.mp4"],
        }
        payload = StagePayload(
            request_id="visual-cache", request=OmniRequest(inputs=inputs), data={}
        )
        state = Qwen3OmniPipelineState.from_dict(asyncio.run(pre(payload)).data)
        return state.encoder_inputs["image_encoder"]["cache_key"]

    before = run()
    assert run() == before
    # New content behind the same URL must not reuse the previous entry.
    media[changed] = (
        Image.new("RGB", (2, 2), "blue")
        if changed == "image"
        else torch.ones(4, 3, 2, 2)
    )
    after = run()
    assert after != before
    # Identical content at another address shares the entry.
    assert run("other") == after


class VideoProcessorProtocol(Protocol):
    def __call__(
        self,
        *,
        text: str,
        images: list[Image.Image] | None,
        videos: list[torch.Tensor] | None,
        audio: list[np.ndarray] | None,
        add_special_tokens: bool,
        return_tensors: str,
        videos_kwargs: preprocessor_mod.VideoProcessorKwargs,
    ) -> dict[str, torch.Tensor]: ...


class VideoCacheKeyProtocol(Protocol):
    def __call__(self, videos: list[torch.Tensor]) -> str | None: ...


def single_thread_video_lane(
    lane_executor: ThreadPoolExecutor,
) -> preprocessor_mod.VideoLane:
    return preprocessor_mod.VideoLane(
        media_executor=lane_executor,
        frame_pool=FramePool(
            decode_executor=lane_executor, frame_executor=lane_executor, frame_workers=1
        ),
        decode_threads=16,
    )


def run_video_request(
    pre: preprocessor_mod.Qwen3OmniPreprocessor,
    monkeypatch: pytest.MonkeyPatch,
    frames: torch.Tensor,
    process: VideoProcessorProtocol,
    video_cache_key: VideoCacheKeyProtocol,
    video_lane: preprocessor_mod.VideoLane | None,
) -> StagePayload:
    class Processor:
        def apply_chat_template(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            add_generation_prompt: bool,
            tokenize: bool,
        ) -> str:
            return "video prompt"

        __call__ = staticmethod(process)

    async def video_loader(
        videos: list[str],
        *,
        fps: float | None,
        max_frames: int | None,
        min_pixels: int | None,
        max_pixels: int | None,
        total_pixels: int | None,
        extract_audio: bool,
        audio_target_sr: int,
        resource_connector: MultiModalResourceConnector,
        video_decode_threads: int,
        video_frame_pool: FramePool | None,
    ) -> tuple[list[torch.Tensor], list[float], None]:
        return [frames], [2.0], None

    pre.processor = Processor()
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    monkeypatch.setattr(preprocessor_mod, "ensure_video_list_async", video_loader)
    monkeypatch.setattr(preprocessor_mod, "compute_video_cache_key", video_cache_key)
    payload = StagePayload(
        request_id="video-cache",
        request=OmniRequest(
            inputs={
                "messages": [{"role": "user", "content": "hello"}],
                "videos": ["https://media.invalid/clip.mp4"],
            }
        ),
        data={},
    )
    return asyncio.run(
        pre.process(payload, preprocessor_mod.read_request_inputs(payload), video_lane)
    )


@pytest.mark.parametrize("on_video_lane", [False, True])
def test_qwen_video_cache_key_is_hashed_while_the_processor_runs(
    decoded_audio_preprocessor, monkeypatch, on_video_lane: bool
):
    pre, _, _ = decoded_audio_preprocessor
    frames = torch.zeros(4, 3, 2, 2)
    processor_entered = threading.Event()
    hash_finished = threading.Event()
    hash_saw_processor: list[bool] = []
    processor_saw_hash: list[bool] = []
    processor_threads: list[str] = []
    compute_video_cache_key = preprocessor_mod.compute_video_cache_key

    def video_cache_key(videos: list[torch.Tensor]) -> str | None:
        hash_saw_processor.append(processor_entered.wait(timeout=5))
        key = compute_video_cache_key(videos)
        hash_finished.set()
        return key

    def process(
        *,
        text: str,
        images: list[Image.Image] | None,
        videos: list[torch.Tensor] | None,
        audio: list[np.ndarray] | None,
        add_special_tokens: bool,
        return_tensors: str,
        videos_kwargs: preprocessor_mod.VideoProcessorKwargs,
    ) -> dict[str, torch.Tensor]:
        processor_threads.append(threading.current_thread().name)
        processor_entered.set()
        processor_saw_hash.append(hash_finished.wait(timeout=5))
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "pixel_values_videos": torch.ones(1, 3),
        }

    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="video-lane"
    ) as lane_executor:
        state = Qwen3OmniPipelineState.from_dict(
            run_video_request(
                pre,
                monkeypatch,
                frames,
                process,
                video_cache_key,
                single_thread_video_lane(lane_executor) if on_video_lane else None,
            ).data
        )

    assert hash_saw_processor == [True]
    assert processor_saw_hash == [True]
    assert [name.startswith("video-lane") for name in processor_threads] == [
        on_video_lane
    ]
    assert state.encoder_inputs["image_encoder"]["cache_key"].startswith(
        compute_video_cache_key([frames])
    )


def test_qwen_video_cache_key_hash_ends_with_a_failed_request(
    decoded_audio_preprocessor, monkeypatch
):
    """A request whose processor call failed surfaced its error while its video hash still read the frames."""
    pre, _, _ = decoded_audio_preprocessor
    trace: list[str] = []
    hash_started = threading.Event()
    request_cleanup = threading.Event()
    compute_video_cache_key = preprocessor_mod.compute_video_cache_key

    class RequestExecutor(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            request_cleanup.set()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def video_cache_key(videos: list[torch.Tensor]) -> str | None:
        trace.append("hash started")
        hash_started.set()
        request_cleanup.wait(timeout=10)
        key = compute_video_cache_key(videos)
        trace.append("hash finished")
        return key

    def process(
        *,
        text: str,
        images: list[Image.Image] | None,
        videos: list[torch.Tensor] | None,
        audio: list[np.ndarray] | None,
        add_special_tokens: bool,
        return_tensors: str,
        videos_kwargs: preprocessor_mod.VideoProcessorKwargs,
    ) -> dict[str, torch.Tensor]:
        hash_started.wait(timeout=10)
        trace.append("processor failed")
        raise RuntimeError("processor failed")

    monkeypatch.setattr(preprocessor_mod, "ThreadPoolExecutor", RequestExecutor)
    with pytest.raises(RuntimeError, match="processor failed"):
        run_video_request(
            pre, monkeypatch, torch.zeros(4, 3, 2, 2), process, video_cache_key, None
        )
    trace.append("request failed")

    assert trace == [
        "hash started",
        "processor failed",
        "hash finished",
        "request failed",
    ]


def test_qwen_video_lane_request_fails_after_its_processor_stops_reading_frames(
    decoded_audio_preprocessor, monkeypatch
):
    """A video lane request whose frame hash failed surfaced its error while the HF processor still read its frames on a frame thread."""
    pre, _, _ = decoded_audio_preprocessor
    trace: list[str] = []
    request_waits = threading.Event()
    wait_for_futures = preprocessor_mod.wait

    def wait_for_processor(futures: list[Future[dict[str, torch.Tensor]]]) -> None:
        request_waits.set()
        wait_for_futures(futures)

    def video_cache_key(videos: list[torch.Tensor]) -> str | None:
        trace.append("hash failed")
        raise RuntimeError("hash failed")

    def process(
        *,
        text: str,
        images: list[Image.Image] | None,
        videos: list[torch.Tensor] | None,
        audio: list[np.ndarray] | None,
        add_special_tokens: bool,
        return_tensors: str,
        videos_kwargs: preprocessor_mod.VideoProcessorKwargs,
    ) -> dict[str, torch.Tensor]:
        request_waits.wait(timeout=5)
        trace.append("processor finished")
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "pixel_values_videos": torch.ones(1, 3),
        }

    monkeypatch.setattr(preprocessor_mod, "wait", wait_for_processor)
    with ThreadPoolExecutor(max_workers=1) as lane_executor:
        with pytest.raises(RuntimeError, match="hash failed"):
            run_video_request(
                pre,
                monkeypatch,
                torch.zeros(4, 3, 2, 2),
                process,
                video_cache_key,
                single_thread_video_lane(lane_executor),
            )
        trace.append("request failed")

    assert trace == ["hash failed", "processor finished", "request failed"]


RequestInputs = preprocessor_mod.TrainRequestInputs | preprocessor_mod.ChatRequestInputs


class RequestBuilder(Protocol):
    def __call__(self, request_id: str) -> IncomingMessage: ...


def text_request(request_id: str) -> IncomingMessage:
    return IncomingMessage(
        request_id=request_id,
        type="new_request",
        data=make_qwen_payload(
            request_id=request_id,
            inputs={"messages": [{"role": "user", "content": "hello"}]},
        ),
    )


def video_request(request_id: str) -> IncomingMessage:
    return IncomingMessage(
        request_id=request_id,
        type="new_request",
        data=make_qwen_payload(
            request_id=request_id,
            inputs={
                "messages": [{"role": "user", "content": "describe"}],
                "videos": ["https://media.invalid/clip.mp4"],
            },
        ),
    )


@pytest.mark.parametrize(
    "inputs",
    [
        {"messages": [], "videos": ["clip.mp4"]},
        {"messages": [], "video": "clip.mp4"},
        [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "file:///clip.mp4"}}
                ],
            }
        ],
    ],
)
def test_read_request_inputs_finds_every_form_of_video(
    inputs: dict[str, object] | list[dict[str, object]],
) -> None:
    request_inputs = preprocessor_mod.read_request_inputs(
        make_qwen_payload(inputs=inputs)
    )
    assert isinstance(request_inputs, preprocessor_mod.ChatRequestInputs)
    assert request_inputs.has_video


@pytest.mark.parametrize(
    "inputs",
    [
        {"messages": [{"role": "user", "content": "hello"}]},
        {"messages": [], "videos": []},
        {"messages": [], "videos": [], "video": "clip.mp4"},
        {"messages": [], "audio": ["voice.wav"]},
    ],
)
def test_read_request_inputs_finds_no_video_where_preprocessing_reads_none(
    inputs: dict[str, object],
) -> None:
    request_inputs = preprocessor_mod.read_request_inputs(
        make_qwen_payload(inputs=inputs)
    )
    assert isinstance(request_inputs, preprocessor_mod.ChatRequestInputs)
    assert not request_inputs.has_video


def test_read_request_inputs_reads_token_ids_and_rejects_malformed_messages() -> None:
    assert isinstance(
        preprocessor_mod.read_request_inputs(make_qwen_payload(inputs=[1, 2, 3])),
        preprocessor_mod.TrainRequestInputs,
    )
    with pytest.raises(ValueError):
        preprocessor_mod.read_request_inputs(
            make_qwen_payload(
                inputs={
                    "messages": [{"role": "user", "content": [{"type": "unknown"}]}]
                }
            )
        )


def test_preprocessing_video_holds_up_no_request_behind_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_entered, video_release = threading.Event(), threading.Event()

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            if payload.request_id == "video":
                video_entered.set()
                assert video_release.wait(timeout=5)
            else:
                pass
            return payload.request_id

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    config = Qwen3OmniSpeechColocatedPipelineConfig(model_path="model")
    scheduler = qwen_stages.create_preprocessing_executor(
        "model",
        max_running_video_requests=config.stage_named(
            "preprocessing"
        ).factory.max_running_video_requests,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("video"))
        assert video_entered.wait(timeout=5)
        scheduler.inbox.put(text_request("text"))
        assert scheduler.outbox.get(timeout=5).data == "text"
        video_release.set()
        assert scheduler.outbox.get(timeout=5).data == "video"
    finally:
        video_release.set()
        scheduler.stop()
        worker.join(timeout=3)
    assert not worker.is_alive()


def test_preprocessing_audio_request_decodes_while_a_video_holds_its_media_threads(
    decoded_audio_preprocessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video's loads ran on the media decode pool requests without video share, so held video loads kept an audio data URL request, and every request behind it, waiting for the video."""
    pre, _, _ = decoded_audio_preprocessor
    held_video_loads = 16
    video_loads_submitted = threading.Event()
    video_loads_release = threading.Event()
    wav_bytes = BytesIO()
    with wave.open(wav_bytes, "wb") as wav:
        wav.setparams((1, 2, 16000, 1600, "NONE", "not compressed"))
        wav.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
    wav_url = "data:audio/wav;base64," + base64.b64encode(wav_bytes.getvalue()).decode()

    class HeldVideoMediaIO:
        def load_base64(
            self, media_type: str, data: str
        ) -> tuple[torch.Tensor, float, None]:
            assert video_loads_release.wait(timeout=5)
            return torch.zeros(1, 3, 2, 2), 2.0, None

    async def video_loader(
        videos: list[str],
        *,
        fps: float | None,
        max_frames: int | None,
        min_pixels: int | None,
        max_pixels: int | None,
        total_pixels: int | None,
        extract_audio: bool,
        audio_target_sr: int,
        resource_connector: MultiModalResourceConnector,
        video_decode_threads: int,
        video_frame_pool: FramePool | None,
    ) -> tuple[list[torch.Tensor], list[float] | None, None]:
        if not videos:
            return [], None, None
        else:
            pass
        video_loads = [
            asyncio.ensure_future(
                resource_connector.load_resource_async(
                    "data:video/mp4;base64,AAAA", HeldVideoMediaIO()
                )
            )
            for _ in range(held_video_loads)
        ]
        await asyncio.sleep(0)
        video_loads_submitted.set()
        loaded_videos = await asyncio.gather(*video_loads)
        return [loaded_videos[0][0]], [2.0], None

    monkeypatch.setattr(
        preprocessor_mod, "ensure_audio_list_async", ensure_audio_list_async
    )
    monkeypatch.setattr(preprocessor_mod, "ensure_video_list_async", video_loader)
    scheduler = qwen_stages.PreprocessingScheduler(
        pre,
        video_request_worker_count=2,
        stage_intraop_threads=torch.get_num_threads(),
        stage_cpu_count=2,
        video_decode_threads=None,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("video"))
        assert video_loads_submitted.wait(timeout=5)
        scheduler.inbox.put(
            IncomingMessage(
                request_id="audio",
                type="new_request",
                data=make_qwen_payload(
                    request_id="audio",
                    inputs={
                        "messages": [{"role": "user", "content": "hello"}],
                        "audio": [wav_url],
                    },
                ),
            )
        )
        scheduler.inbox.put(text_request("text"))
        answered = [scheduler.outbox.get(timeout=5) for _ in range(2)]
        video_loads_release.set()
        answered.append(scheduler.outbox.get(timeout=5))
    finally:
        video_loads_release.set()
        scheduler.stop()
        worker.join(timeout=3)

    assert [(message.request_id, message.type) for message in answered] == [
        ("audio", "result"),
        ("text", "result"),
        ("video", "result"),
    ]


@pytest.mark.parametrize(
    ("max_running_video_requests", "build_request"),
    [(2, text_request), (0, video_request)],
)
def test_preprocessing_serial_requests_keep_arrival_order_on_the_scheduler_thread(
    monkeypatch: pytest.MonkeyPatch,
    max_running_video_requests: int,
    build_request: RequestBuilder,
) -> None:
    calls: list[tuple[str, int]] = []

    class Preprocessor:
        async def __call__(self, payload: StagePayload) -> str:
            return await self.process(
                payload, preprocessor_mod.read_request_inputs(payload), None
            )

        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            calls.append((payload.request_id, threading.get_ident()))
            return payload.request_id

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    scheduler = qwen_stages.create_preprocessing_executor(
        "model", max_running_video_requests=max_running_video_requests
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        for request_id in ("first", "second", "third"):
            scheduler.inbox.put(build_request(request_id))
        results = [scheduler.outbox.get(timeout=5).data for _ in range(3)]
    finally:
        scheduler.stop()
        worker.join(timeout=3)

    assert results == ["first", "second", "third"]
    assert [call[0] for call in calls] == results
    assert {call[1] for call in calls} == {worker.ident}


@pytest.mark.parametrize(
    ("max_running_video_requests", "max_concurrency", "scheduler_type"),
    [
        (0, 1, SimpleScheduler),
        (0, 2, ThreadedSimpleScheduler),
        (2, 1, qwen_stages.PreprocessingScheduler),
        (2, 2, qwen_stages.PreprocessingScheduler),
    ],
)
def test_preprocessing_executor_threads_requests_without_video_above_one(
    monkeypatch: pytest.MonkeyPatch,
    max_running_video_requests: int,
    max_concurrency: int,
    scheduler_type: type,
) -> None:
    """Requests without video always ran on the scheduler thread, and max_concurrency, which threaded them, failed at startup."""
    monkeypatch.setattr(qwen_stages, "Qwen3OmniPreprocessor", lambda **_: object())
    scheduler = qwen_stages.create_preprocessing_executor(
        "model",
        max_running_video_requests=max_running_video_requests,
        max_concurrency=max_concurrency,
    )
    try:
        assert type(scheduler) is scheduler_type
        if scheduler_type is qwen_stages.PreprocessingScheduler:
            assert (scheduler.request_executor is None) == (max_concurrency == 1)
        else:
            pass
    finally:
        scheduler.stop()


@pytest.mark.parametrize("max_running_video_requests", [0, 2])
def test_preprocessing_request_threads_keep_results_errors_and_running_abort(
    monkeypatch: pytest.MonkeyPatch, max_running_video_requests: int
) -> None:
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    class Preprocessor:
        async def __call__(self, payload: StagePayload) -> str:
            return await self.process(
                payload, preprocessor_mod.read_request_inputs(payload), None
            )

        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            if payload.request_id == "slow":
                entered.set()
                assert release.wait(timeout=5)
                finished.set()
            elif payload.request_id == "error":
                raise ValueError("invalid preprocessing input")
            else:
                pass
            return payload.request_id

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    scheduler = qwen_stages.create_preprocessing_executor(
        "model",
        max_running_video_requests=max_running_video_requests,
        max_concurrency=2,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(text_request("slow"))
        assert entered.wait(timeout=5)
        scheduler.inbox.put(text_request("fast"))
        result = scheduler.outbox.get(timeout=5)
        assert (result.request_id, result.type, result.data) == (
            "fast",
            "result",
            "fast",
        )
        scheduler.abort("slow")
        release.set()
        assert finished.wait(timeout=5)
        scheduler.inbox.put(text_request("error"))
        error = scheduler.outbox.get(timeout=5)
        assert (error.request_id, error.type) == ("error", "error")
        assert isinstance(error.data, ValueError)
        scheduler.inbox.put(text_request("after"))
        result = scheduler.outbox.get(timeout=5)
        assert (result.request_id, result.data) == ("after", "after")
    finally:
        release.set()
        scheduler.stop()
        worker.join(timeout=3)
    assert not worker.is_alive()


def test_thread_processors_give_each_calling_thread_its_own_copy_then_the_shared_one() -> (
    None
):
    """Every preprocessing thread ran the one shared HF processor at once, so a processor that writes its own state while it runs would mix requests."""
    shared = {"chat_template": "template"}
    thread_processors = preprocessor_mod.ThreadProcessors(shared, copies=2)
    taken: list[tuple[dict[str, str], dict[str, str]]] = []
    all_hold_one = threading.Barrier(3)

    def take() -> None:
        first = thread_processors.get()
        all_hold_one.wait(timeout=5)
        taken.append((first, thread_processors.get()))

    threads = [threading.Thread(target=take) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    processors = [first for first, _ in taken]
    assert all(first is again for first, again in taken)
    assert len({id(processor) for processor in processors}) == 3
    assert sum(processor is shared for processor in processors) == 1
    assert all(processor == shared for processor in processors)


@pytest.mark.parametrize(
    ("max_running_video_requests", "max_concurrency", "processor_copies"),
    [(0, 1, 0), (0, 3, 2), (2, 1, 2), (2, 3, 4)],
)
def test_preprocessing_executor_copies_the_processor_for_every_calling_thread_but_one(
    monkeypatch: pytest.MonkeyPatch,
    max_running_video_requests: int,
    max_concurrency: int,
    processor_copies: int,
) -> None:
    built: dict[str, object] = {}

    def build_preprocessor(**kwargs: object) -> object:
        built.update(kwargs)
        return object()

    monkeypatch.setattr(qwen_stages, "Qwen3OmniPreprocessor", build_preprocessor)
    scheduler = qwen_stages.create_preprocessing_executor(
        "model",
        max_running_video_requests=max_running_video_requests,
        max_concurrency=max_concurrency,
    )
    try:
        assert built["processor_copies"] == processor_copies
    finally:
        scheduler.stop()


def test_image_encoder_batches_images_together_and_each_video_alone() -> None:
    """Videos preprocessed at once shared image encoder batches up to its fixed cost budget, so their activations together outgrew the memory a colocated card leaves the encoder."""
    model = SimpleNamespace(
        spatial_merge_size=2,
        out_hidden_size=8,
        deepstack_layers=3,
        visual_dtype_bytes=2,
    )

    def encoder_request(request_id: str, pixels_key: str) -> IncomingMessage:
        grid_key = (
            "image_grid_thw" if pixels_key == "pixel_values" else "video_grid_thw"
        )
        encoder_inputs = {
            pixels_key: torch.ones(16, 4),
            grid_key: torch.tensor([[1, 4, 4]]),
        }
        return IncomingMessage(
            request_id=request_id,
            type="new_request",
            data=StagePayload(
                request_id=request_id,
                request=OmniRequest(inputs="hi"),
                data={"encoder_inputs": {"image_encoder": encoder_inputs}},
            ),
        )

    scheduler = SimpleScheduler(
        lambda payload: payload,
        batch_compute_fn=lambda payloads: payloads,
        max_batch_size=32,
        request_cost_fn=qwen_stages.create_image_encoder_request_cost_fn(model),
        max_batch_cost=qwen_stages.QWEN3_IMAGE_ENCODER_BATCH_BUDGET_BYTES,
    )
    for request_id, pixels_key in [
        ("image-1", "pixel_values"),
        ("image-2", "pixel_values"),
        ("video-1", "pixel_values_videos"),
        ("video-2", "pixel_values_videos"),
        ("image-3", "pixel_values"),
        ("image-4", "pixel_values"),
    ]:
        scheduler.inbox.put(encoder_request(request_id, pixels_key))
    batches = []
    while scheduler.pending_messages or not scheduler.inbox.empty():
        batch = scheduler.collect_batch(scheduler.next_message())
        batches.append([message.request_id for message in batch])

    assert batches == [
        ["image-1", "image-2"],
        ["video-1"],
        ["video-2"],
        ["image-3", "image-4"],
    ]


@pytest.mark.parametrize(
    ("video_request_worker_count", "stage_cpu_count"), [(2, 8), (4, 2)]
)
def test_preprocessing_runs_no_more_videos_than_its_limit_or_the_stage_cpus(
    video_request_worker_count: int, stage_cpu_count: int
) -> None:
    """A stage with fewer CPUs than its video request limit ran a video for each request up to the limit, each opening its own decoders on CPUs the running videos already filled."""
    entered = threading.Semaphore(0)
    release = threading.Event()

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            if video_lane is not None:
                entered.release()
                assert release.wait(timeout=5)
            else:
                pass
            return payload.request_id

    threads_before = set(threading.enumerate())
    scheduler = qwen_stages.PreprocessingScheduler(
        Preprocessor(),
        video_request_worker_count=video_request_worker_count,
        stage_intraop_threads=1,
        stage_cpu_count=stage_cpu_count,
        video_decode_threads=None,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        for index in range(4):
            scheduler.inbox.put(video_request(f"video-{index}"))
        scheduler.inbox.put(text_request("text"))
        assert scheduler.outbox.get(timeout=5).data == "text"
        assert entered.acquire(timeout=5) and entered.acquire(timeout=5)
        video_threads = [
            thread
            for thread in threading.enumerate()
            if thread not in threads_before and thread.name.startswith("prep-video")
        ]
        release.set()
        results = {scheduler.outbox.get(timeout=5).data for _ in range(4)}
    finally:
        release.set()
        scheduler.stop()
        worker.join(timeout=3)

    assert results == {f"video-{index}" for index in range(4)}
    assert len(video_threads) == 2


@pytest.mark.parametrize(
    (
        "stage_intraop_threads",
        "stage_cpu_count",
        "video_decode_threads",
        "decode_threads",
        "frame_workers",
        "lane_intraop_threads",
    ),
    [
        (8, 6, None, (6, 3), 2, 3),
        (2, 64, 5, (5, 5), 2, 2),
        (8, 2, None, (2, 1), 2, 1),
    ],
)
def test_preprocessing_video_lane_splits_the_stage_cpus_among_its_threads(
    stage_intraop_threads: int,
    stage_cpu_count: int,
    video_decode_threads: int | None,
    decode_threads: tuple[int, int],
    frame_workers: int,
    lane_intraop_threads: int,
) -> None:
    first_entered, first_release = threading.Event(), threading.Event()
    lanes: dict[str, tuple[int, int, int, int]] = {}

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            assert video_lane is not None
            lanes[payload.request_id] = (
                video_lane.decode_threads,
                video_lane.frame_pool.frame_workers,
                video_lane.frame_pool.frame_executor.submit(
                    torch.get_num_threads
                ).result(),
                video_lane.media_executor.submit(torch.get_num_threads).result(),
            )
            if payload.request_id == "first":
                first_entered.set()
                assert first_release.wait(timeout=5)
            else:
                pass
            return payload.request_id

    scheduler = qwen_stages.PreprocessingScheduler(
        Preprocessor(),
        video_request_worker_count=2,
        stage_intraop_threads=stage_intraop_threads,
        stage_cpu_count=stage_cpu_count,
        video_decode_threads=video_decode_threads,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("first"))
        assert first_entered.wait(timeout=5)
        scheduler.inbox.put(video_request("second"))
        assert scheduler.outbox.get(timeout=5).data == "second"
        first_release.set()
        assert scheduler.outbox.get(timeout=5).data == "first"
    finally:
        first_release.set()
        scheduler.stop()
        worker.join(timeout=3)

    assert lanes == {
        request_id: (
            request_decode_threads,
            frame_workers,
            lane_intraop_threads,
            lane_intraop_threads,
        )
        for request_id, request_decode_threads in zip(
            ("first", "second"), decode_threads
        )
    }


def test_preprocessing_video_lane_leaves_later_threads_the_process_intraop_threads() -> (
    None
):
    """Video requests set the process-wide intra-op thread count, so a thread started after them took a video's count instead of the stage's."""
    with ThreadPoolExecutor(max_workers=1) as earlier_executor:
        process_intraop_threads = earlier_executor.submit(
            torch.get_num_threads
        ).result()
    lane_intraop_threads = process_intraop_threads + 1
    intraop_threads_seen: dict[str, int] = {}

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            if video_lane is None:
                intraop_threads_seen["scheduler"] = torch.get_num_threads()
            else:
                intraop_threads_seen["frames"] = (
                    video_lane.frame_pool.frame_executor.submit(
                        torch.get_num_threads
                    ).result()
                )
                intraop_threads_seen["decode"] = (
                    video_lane.frame_pool.decode_executor.submit(
                        torch.get_num_threads
                    ).result()
                )
                intraop_threads_seen["media"] = video_lane.media_executor.submit(
                    torch.get_num_threads
                ).result()
            return payload.request_id

    scheduler = qwen_stages.PreprocessingScheduler(
        Preprocessor(),
        video_request_worker_count=2,
        stage_intraop_threads=lane_intraop_threads,
        stage_cpu_count=2 * lane_intraop_threads,
        video_decode_threads=None,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("video"))
        assert scheduler.outbox.get(timeout=5).data == "video"
        scheduler.inbox.put(text_request("text"))
        assert scheduler.outbox.get(timeout=5).data == "text"
    finally:
        scheduler.stop()
        worker.join(timeout=3)
    with ThreadPoolExecutor(max_workers=1) as later_executor:
        intraop_threads_seen["later"] = later_executor.submit(
            torch.get_num_threads
        ).result()

    assert intraop_threads_seen == {
        "frames": lane_intraop_threads,
        "decode": 1,
        "media": lane_intraop_threads,
        "scheduler": process_intraop_threads,
        "later": process_intraop_threads,
    }


def test_preprocessing_video_answers_a_failure_outside_its_preprocessing_and_frees_its_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes: dict[str, int] = {}
    lanes_built: list[int] = []
    video_lane_type = preprocessor_mod.VideoLane

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            assert video_lane is not None
            lanes[payload.request_id] = video_lane.decode_threads
            return payload.request_id

    def build_video_lane(
        *,
        media_executor: ThreadPoolExecutor,
        frame_pool: FramePool,
        decode_threads: int,
    ) -> preprocessor_mod.VideoLane:
        lanes_built.append(decode_threads)
        if len(lanes_built) == 1:
            raise RuntimeError("lane failed")
        else:
            pass
        return video_lane_type(
            media_executor=media_executor,
            frame_pool=frame_pool,
            decode_threads=decode_threads,
        )

    monkeypatch.setattr(qwen_stages, "VideoLane", build_video_lane)
    scheduler = qwen_stages.PreprocessingScheduler(
        Preprocessor(),
        video_request_worker_count=2,
        stage_intraop_threads=8,
        stage_cpu_count=6,
        video_decode_threads=None,
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("broken"))
        error = scheduler.outbox.get(timeout=5)
        scheduler.inbox.put(video_request("after"))
        result = scheduler.outbox.get(timeout=5)
    finally:
        scheduler.stop()
        worker.join(timeout=3)

    assert (error.request_id, error.type) == ("broken", "error")
    assert isinstance(error.data, RuntimeError)
    assert (result.request_id, result.data) == ("after", "after")
    assert lanes == {"after": 6}


def test_preprocessing_video_threads_see_the_stage_bound_to_the_scheduler_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str | None:
            return get_active_stage()

    def run_scheduler() -> None:
        set_active_stage("preprocessing")
        scheduler.start()

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    scheduler = qwen_stages.create_preprocessing_executor(
        "model", max_running_video_requests=2
    )
    worker = threading.Thread(target=run_scheduler, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("video"))
        result = scheduler.outbox.get(timeout=5)
    finally:
        scheduler.stop()
        worker.join(timeout=3)

    assert (result.type, result.data) == ("result", "preprocessing")


def test_preprocessing_video_reports_errors_and_drops_aborted_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Semaphore(0)
    running_release = threading.Event()
    started: list[str] = []

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            started.append(payload.request_id)
            if payload.request_id.startswith("running"):
                entered.release()
                assert running_release.wait(timeout=5)
            elif payload.request_id == "error":
                raise ValueError("invalid preprocessing input")
            else:
                pass
            return payload.request_id

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    scheduler = qwen_stages.create_preprocessing_executor(
        "model", max_running_video_requests=2
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("running-kept"))
        scheduler.inbox.put(video_request("running-aborted"))
        assert entered.acquire(timeout=5) and entered.acquire(timeout=5)
        scheduler.inbox.put(video_request("queued"))
        scheduler.inbox.put(text_request("text"))
        assert scheduler.outbox.get(timeout=5).data == "text"
        scheduler.abort("queued")
        scheduler.abort("running-aborted")
        running_release.set()
        assert scheduler.outbox.get(timeout=5).data == "running-kept"
        scheduler.inbox.put(video_request("error"))
        error = scheduler.outbox.get(timeout=5)
        assert (error.request_id, error.type) == ("error", "error")
        assert isinstance(error.data, ValueError)
        scheduler.inbox.put(video_request("after"))
        result = scheduler.outbox.get(timeout=5)
        assert (result.request_id, result.data) == ("after", "after")
    finally:
        running_release.set()
        scheduler.stop()
        worker.join(timeout=3)

    assert "queued" not in started
    assert not worker.is_alive()


def test_preprocessing_stop_drops_videos_still_waiting_for_a_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Semaphore(0)
    running_release = threading.Event()
    started: list[str] = []

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> str:
            started.append(payload.request_id)
            if payload.request_id.startswith("running"):
                entered.release()
                assert running_release.wait(timeout=5)
            else:
                pass
            return payload.request_id

    monkeypatch.setattr(
        qwen_stages, "Qwen3OmniPreprocessor", lambda **_: Preprocessor()
    )
    scheduler = qwen_stages.create_preprocessing_executor(
        "model", max_running_video_requests=2
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        scheduler.inbox.put(video_request("running-first"))
        scheduler.inbox.put(video_request("running-second"))
        assert entered.acquire(timeout=5) and entered.acquire(timeout=5)
        scheduler.inbox.put(video_request("queued"))
        scheduler.inbox.put(text_request("text"))
        assert scheduler.outbox.get(timeout=5).data == "text"
    finally:
        scheduler.stop()
        worker.join(timeout=3)
        running_release.set()
    scheduler.video_executor.shutdown(wait=True)

    assert sorted(started) == ["running-first", "running-second", "text"]
    assert not worker.is_alive()


def test_preprocessing_stop_lets_a_running_video_finish_its_queued_frame_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Stopping the stage cancelled frame jobs a running video waited on, and concurrent.futures.wait never returns for a job cancelled in a pool's queue, so the video's threads never ended and the stage process could not exit."""
    frames = torch.zeros(4, 3, 4, 4, dtype=torch.uint8)
    monkeypatch.setattr(
        video_mod.qwen_vision, "get_video_reader_backend", lambda: "torchvision"
    )
    monkeypatch.setitem(
        video_mod.qwen_vision.VIDEO_READER_BACKENDS,
        "torchvision",
        lambda video_options: (frames, 2.0),
    )
    expected, _ = video_mod.load_video_path(tmp_path / "video.mp4", decode_threads=16)
    slices_submitted = threading.Event()
    wait_for_futures = video_mod.wait

    def wait_for_slices(futures: list[Future[None]]) -> object:
        slices_submitted.set()
        return wait_for_futures(futures, timeout=5)

    monkeypatch.setattr(video_mod, "wait", wait_for_slices)

    class Preprocessor:
        async def process(
            self,
            payload: StagePayload,
            request_inputs: RequestInputs,
            video_lane: preprocessor_mod.VideoLane | None,
        ) -> torch.Tensor:
            assert video_lane is not None

            def load_video() -> tuple[torch.Tensor, float]:
                return video_mod.load_video_path(
                    tmp_path / "video.mp4",
                    decode_threads=16,
                    frame_pool=video_lane.frame_pool,
                )

            resized, _ = await asyncio.get_running_loop().run_in_executor(
                video_lane.media_executor, load_video
            )
            return resized

    scheduler = qwen_stages.PreprocessingScheduler(
        Preprocessor(),
        video_request_worker_count=2,
        stage_intraop_threads=1,
        stage_cpu_count=2,
        video_decode_threads=None,
    )
    frame_threads_held = threading.Barrier(3, timeout=5)
    frame_threads_release = threading.Event()

    def hold_frame_thread() -> None:
        frame_threads_held.wait()
        assert frame_threads_release.wait(timeout=5)

    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        held = [
            scheduler.frame_pool.frame_executor.submit(hold_frame_thread)
            for _ in range(2)
        ]
        frame_threads_held.wait()
        scheduler.inbox.put(video_request("video"))
        assert slices_submitted.wait(timeout=5)
    finally:
        scheduler.stop()
        worker.join(timeout=3)
        frame_threads_release.set()
    result = scheduler.outbox.get(timeout=10)
    for executor in (
        scheduler.video_executor,
        scheduler.media_executor,
        scheduler.frame_pool.decode_executor,
        scheduler.frame_pool.frame_executor,
    ):
        executor.shutdown(wait=True)

    assert (result.request_id, result.type) == ("video", "result")
    assert torch.equal(result.data, expected)
    assert all(future.result() is None for future in held)
    assert not worker.is_alive()


@pytest.mark.parametrize("cancel", [False, True])
def test_preprocessing_stops_media_loaders_before_closing_connection(
    decoded_audio_preprocessor, monkeypatch, cancel
):
    from sglang_omni.models.qwen3_omni.components import preprocessor as mod

    pre, _, _ = decoded_audio_preprocessor
    stopped = closed = False

    async def run():
        entered = asyncio.Event()

        async def load_image(*args, **kwargs):
            nonlocal stopped
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped = True

        async def load_audio(*args, **kwargs):
            await entered.wait()
            if cancel:
                await asyncio.Event().wait()
            raise ValueError("invalid audio")

        async def close(connection):
            nonlocal closed
            assert stopped
            closed = True

        monkeypatch.setattr(mod, "ensure_image_list_async", load_image)
        monkeypatch.setattr(mod, "ensure_audio_list_async", load_audio)
        monkeypatch.setattr(mod.ResourceHTTPConnection, "close", close)
        task = asyncio.create_task(pre(make_qwen_payload(inputs={"messages": []})))
        if cancel:
            await entered.wait()
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else ValueError):
            await task
        assert closed

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_preprocessing_stops_video_siblings_before_closing_connection(
    decoded_audio_preprocessor, monkeypatch, cancel
):
    from sglang_omni.models.qwen3_omni.components import preprocessor as mod
    from sglang_omni.preprocessing.resource_connector import MultiModalResourceConnector
    from sglang_omni.preprocessing.video import (
        VideoDecodeError,
        ensure_video_list_async,
    )

    pre, _, _ = decoded_audio_preprocessor
    monkeypatch.setattr(mod, "ensure_video_list_async", ensure_video_list_async)

    async def run():
        entered = asyncio.Event()
        stopped = asyncio.Event()
        closed = asyncio.Event()

        async def fetch_video(connector, url, **kwargs):
            if url.endswith("bad.mp4"):
                await entered.wait()
                if cancel:
                    await asyncio.Event().wait()
                raise VideoDecodeError("invalid video")
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def close(connection):
            assert stopped.is_set()
            closed.set()

        monkeypatch.setattr(
            MultiModalResourceConnector, "fetch_video_async", fetch_video
        )
        monkeypatch.setattr(mod.ResourceHTTPConnection, "close", close)
        payload = make_qwen_payload(
            inputs={
                "messages": [],
                "videos": ["https://example/slow.mp4", "https://example/bad.mp4"],
            }
        )
        task = asyncio.create_task(pre(payload))
        await asyncio.wait_for(entered.wait(), timeout=5)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else VideoDecodeError):
            await asyncio.wait_for(task, timeout=5)
        assert closed.is_set()

    asyncio.run(run())


def test_preprocessing_repeated_cancellation_drains_and_closes(
    decoded_audio_preprocessor, monkeypatch
):
    from sglang_omni.models.qwen3_omni.components import preprocessor as mod
    from sglang_omni.preprocessing.resource_connector import MultiModalResourceConnector
    from sglang_omni.preprocessing.video import VideoMediaIO, ensure_video_list_async

    pre, _, _ = decoded_audio_preprocessor
    monkeypatch.setattr(mod, "ensure_video_list_async", ensure_video_list_async)

    async def run():
        started = asyncio.Event()
        release_decoder = threading.Event()
        decoder_finished = threading.Event()
        closing = asyncio.Event()
        release_close = asyncio.Event()
        closed = asyncio.Event()
        loop = asyncio.get_running_loop()

        def decode(self, data: bytes, media_type: str | None) -> None:
            loop.call_soon_threadsafe(started.set)
            release_decoder.wait(timeout=10)
            decoder_finished.set()

        async def load_http_bytes(
            self, url: str, *, timeout: float, max_bytes: int | None
        ) -> tuple[bytes, str]:
            return b"video", "video/mp4"

        async def close(connection):
            assert decoder_finished.is_set()
            closing.set()
            await release_close.wait()
            closed.set()

        monkeypatch.setattr(
            MultiModalResourceConnector, "load_http_bytes_async", load_http_bytes
        )
        monkeypatch.setattr(VideoMediaIO, "load_http_bytes", decode)
        monkeypatch.setattr(mod.ResourceHTTPConnection, "close", close)
        task = asyncio.create_task(
            pre(
                make_qwen_payload(
                    inputs={"messages": [], "videos": ["https://example/video.mp4"]}
                )
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done()
            assert not closing.is_set()
            release_decoder.set()
            await asyncio.wait_for(closing.wait(), timeout=5)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
            assert not task.done()
            assert not closed.is_set()
            release_close.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert closed.is_set()
        finally:
            release_decoder.set()
            release_close.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_threaded_preprocessing_loads_repeated_remote_images(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from io import BytesIO

    from PIL import Image

    from sglang_omni.models.qwen3_omni.components import preprocessor as mod
    from sglang_omni.preprocessing import resource_connector as resources

    image_bytes = BytesIO()
    Image.new("RGB", (2, 2), color=(12, 34, 56)).save(image_bytes, format="PNG")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            body = image_bytes.getvalue()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return "image prompt"

        def __call__(self, *, images, **kwargs):
            assert images[0].getpixel((0, 0)) == (12, 34, 56)
            return {"input_ids": torch.tensor([[1, 2]])}

    pre = object.__new__(mod.Qwen3OmniPreprocessor)
    pre.max_seq_len = None
    pre.processor = Processor()
    pre.thread_processors = mod.ThreadProcessors(pre.processor, copies=0)
    for name in ("fps", "max_frames", "min_pixels", "max_pixels", "total_pixels"):
        setattr(pre, "default_video_" + name, None)
    pre.video_decode_threads = 16
    monkeypatch.setattr(qwen_stages, "Qwen3OmniPreprocessor", lambda **_: pre)
    monkeypatch.setattr(
        mod.ChatRequestInputs, "has_video", property(lambda request_inputs: True)
    )
    # Isolate the old global client so this catches cross-request loop reuse.
    monkeypatch.setattr(
        resources,
        "_global_connector",
        resources.MultiModalResourceConnector(
            connection=resources.ResourceHTTPConnection()
        ),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_worker = threading.Thread(target=server.serve_forever, daemon=True)
    http_worker.start()
    scheduler = qwen_stages.create_preprocessing_executor(
        "model", max_running_video_requests=2
    )
    worker = threading.Thread(target=scheduler.start, daemon=True)
    worker.start()
    try:
        for index in range(3):
            request_id = f"remote-{index}"
            payload = make_qwen_payload(
                request_id=request_id,
                inputs={
                    "messages": [{"role": "user", "content": "describe"}],
                    "images": [f"http://127.0.0.1:{server.server_port}/image.png"],
                },
            )
            scheduler.inbox.put(
                IncomingMessage(request_id=request_id, type="new_request", data=payload)
            )
            result = scheduler.outbox.get(timeout=10)
            assert result.type == "result", repr(result.data)
            assert result.request_id == request_id
            state = Qwen3OmniPipelineState.from_dict(result.data.data)
            assert state.prompt["input_ids"].tolist() == [1, 2]
    finally:
        scheduler.stop()
        worker.join(timeout=3)
        server.shutdown()
        server.server_close()
        http_worker.join(timeout=3)
    assert not worker.is_alive()


def test_speech_talker_clamps_frames_to_the_context_a_long_prompt_leaves() -> None:
    """A spoken prompt the speech pipeline admits at its front reaches the talker with its
    frame cap cut to the context left, instead of failing after the thinker answered."""
    from collections import deque
    from queue import Queue

    from sglang.srt.runtime_context import get_context

    from sglang_omni.models.qwen3_omni.components.talker_input import (
        build_prefill_input,
    )
    from sglang_omni.models.qwen3_omni.request_builders import (
        build_sglang_talker_request,
    )
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler
    from tests.unit_test.pipeline.test_scheduler import (
        init_sync_request_build_state,
        new_stage_payload,
    )

    checkpoint_context = 65536
    config = Qwen3OmniSpeechPipelineConfig(model_path="model")
    contexts = {}
    for name in ("preprocessing", "talker_ar"):
        stage = make_stage(config, name)
        factory = import_string(stage.factory_path)
        factory_default = inspect.signature(factory).parameters["max_seq_len"].default
        contexts[name] = (
            resolve_stage_factory_args(stage, config).get(
                "max_seq_len", factory_default
            )
            or checkpoint_context
        )
    ids = torch.tensor([1, 2, 3] + [4] * 62444 + [1, 5, 3, 6])
    preprocessor_mod.validate_prompt_seq_len(ids, max_seq_len=contexts["preprocessing"])
    embeddings = torch.zeros(ids.numel(), 2)
    prefill = build_prefill_input(
        thinker_embed=embeddings,
        thinker_hidden=embeddings,
        thinker_input_ids=ids,
        multimodal_mask=torch.zeros(ids.numel(), dtype=torch.bool),
        text_projection=torch.nn.Identity(),
        hidden_projection=torch.nn.Identity(),
        codec_embed_fn=torch.nn.Embedding(16, 2),
        tts_bos_embed=torch.zeros(1, 2),
        tts_eos_embed=torch.zeros(1, 2),
        tts_pad_embed=torch.zeros(1, 2),
        im_start_token_id=1,
        system_token_id=7,
        user_token_id=2,
        assistant_token_id=5,
        speaker_id=8,
        codec_nothink_id=9,
        codec_think_bos_id=10,
        codec_think_eos_id=11,
        codec_pad_id=12,
        codec_bos_id=13,
        tts_pad_token_id=14,
    )
    talker = build_sglang_talker_request(
        torch.empty(0),
        tokenizer=None,
        codec_vocab_size=3072,
        max_new_tokens=4096,
        talker_input_embeds=prefill["input_embeds"],
        talker_input_ids=prefill["input_ids"],
        input_embeds_are_projected=True,
    )
    scheduler = object.__new__(OmniScheduler)
    scheduler.outbox = Queue()
    scheduler.waiting_queue = []
    scheduler.pending_stream_ingress = {}
    scheduler.deferred_request_payloads = {}
    scheduler.dirty_deferred_request_ids = set()
    scheduler.aborted_request_ids = set()
    scheduler.aborted_request_id_order = deque()
    scheduler.max_req_len = contexts["talker_ar"] - 1
    scheduler.max_req_input_len = scheduler.max_req_len - 1
    scheduler.max_new_tokens_limit = None
    scheduler.page_size = 1
    scheduler.max_total_num_tokens = 2 * checkpoint_context
    init_sync_request_build_state(scheduler)
    scheduler.request_builder = lambda payload: talker

    with get_context().override_server_args():
        scheduler.process_input_requests([new_stage_payload(talker.req.rid)])

    assert scheduler.outbox.empty()
    assert scheduler.waiting_queue == [talker.req]
    assert talker.max_new_tokens == (
        scheduler.max_req_len - len(talker.req.origin_input_ids) - 1
    )


class ProcessorCalled(Exception):
    pass


def bare_preprocessor(processor: Mock) -> preprocessor_mod.Qwen3OmniPreprocessor:
    pre = object.__new__(preprocessor_mod.Qwen3OmniPreprocessor)
    pre.processor = processor
    pre.thread_processors = preprocessor_mod.ThreadProcessors(pre.processor, copies=0)
    pre.max_seq_len = None
    for name in (
        "default_video_fps",
        "default_video_max_frames",
        "default_video_min_pixels",
        "default_video_max_pixels",
        "default_video_total_pixels",
    ):
        setattr(pre, name, None)
    pre.video_decode_threads = 16
    return pre


def image_part(url: str) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": url}}


def test_chat_content_parts_become_placeholders_where_they_stood() -> None:
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "first.png", "detail": "low"},
                },
                {"type": "text", "text": "and"},
                {"type": "input_image", "image_url": "second.png"},
                {"type": "video_url", "video_url": {"url": "clip.mp4"}},
            ],
        },
        {"role": "assistant", "content": None},
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "speech.wav"}},
                {
                    "type": "input_audio",
                    "input_audio": {"data": "UklG", "format": "wav"},
                },
                {
                    "type": "input_audio",
                    "input_audio": {"data": "SUQz", "format": "mp3"},
                },
                {"type": "input_text", "text": "What is said?"},
            ],
        },
    ]

    template_messages, media = split_content_parts(messages)

    assert template_messages == [
        {"role": "system", "content": "Answer briefly."},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "and"},
                {"type": "image"},
                {"type": "video"},
            ],
        },
        {"role": "assistant", "content": ""},
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "audio"},
                {"type": "audio"},
                {"type": "text", "text": "What is said?"},
            ],
        },
    ]
    assert media.images == ["first.png", "second.png"]
    assert media.videos == ["clip.mp4"]
    assert media.audios == [
        "speech.wav",
        "data:audio/wav;base64,UklG",
        "data:audio/mpeg;base64,SUQz",
    ]


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ([{"type": "model_private", "value": 1}], "Unsupported chat content part type"),
        ([7], "chat content part must be an object"),
        (
            [{"type": "video_url", "video_url": {}}],
            "video_url chat content part requires",
        ),
        ([{"type": "text", "text": 3}], "text chat content part requires a string"),
        (
            [{"type": "input_audio", "input_audio": {"data": "AA", "format": "flac"}}],
            "input_audio chat content part format must be one of",
        ),
        ([{"type": "input_audio", "input_audio": {}}], "requires base64 data"),
        ({"type": "text", "text": "a dict"}, "a list of chat content parts"),
    ],
)
def test_malformed_chat_content_is_a_bad_request(content: object, error: str) -> None:
    with pytest.raises(ValueError, match=error) as excinfo:
        split_content_parts([{"role": "user", "content": content}])

    assert is_bad_request_error(excinfo.value)


@pytest.mark.parametrize("top_level", [None, "extra.png", ["extra.png"]])
def test_image_parts_reach_processor_in_conversation_order(
    monkeypatch, top_level: str | list[str] | None
) -> None:
    messages = [
        {"role": "user", "content": [image_part("first.png")]},
        {"role": "assistant", "content": "The first image."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare it with "},
                image_part("second.png"),
                {"type": "text", "text": " and this image."},
                image_part("third.png"),
            ],
        },
    ]
    original = deepcopy(messages)
    request = GenerateRequest(
        messages=[Message(**message) for message in messages],
        metadata={"images": top_level} if top_level is not None else {},
    )
    inputs = extract_inputs(request)
    if top_level is None:
        assert inputs == messages
    else:
        assert inputs == {"messages": messages, "images": top_level}

    loader = AsyncMock(side_effect=lambda images, **kwargs: images or [])
    monkeypatch.setattr(preprocessor_mod, "ensure_image_list_async", loader)
    monkeypatch.setattr(
        preprocessor_mod, "ensure_audio_list_async", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        preprocessor_mod,
        "ensure_video_list_async",
        AsyncMock(return_value=([], None, [])),
    )
    processor = Mock(return_value={"input_ids": torch.tensor([[1, 2]])})
    processor.apply_chat_template.return_value = "chat prompt"
    payload = StagePayload(
        request_id="image-parts",
        request=OmniRequest(inputs=inputs, params={"max_new_tokens": 2}),
        data={},
    )

    asyncio.run(bare_preprocessor(processor)(payload))

    expected_images = ["first.png", "second.png", "third.png"]
    if top_level is not None:
        expected_images.append("extra.png")
    else:
        pass
    assert loader.await_args.args == (expected_images,)
    assert processor.call_args.kwargs["images"] == expected_images
    templated = processor.apply_chat_template.call_args.args[0]
    assert templated[0] == {"role": "user", "content": [{"type": "image"}]}
    assert templated[1] == messages[1]
    expected_parts = [
        {"type": "text", "text": "Compare it with "},
        {"type": "image"},
        {"type": "text", "text": " and this image."},
        {"type": "image"},
    ]
    if top_level is not None:
        expected_parts.append({"type": "image"})
    else:
        pass
    assert templated[2] == {"role": "user", "content": expected_parts}
    assert messages == original


def test_audio_and_video_parts_reach_processor_in_placeholder_order(
    monkeypatch,
) -> None:
    """With use_audio_in_video each video's audio is read where its placeholder stands."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "question.wav"}},
                {"type": "video_url", "video_url": {"url": "clip.mp4"}},
                {"type": "text", "text": "Answer the question about the clip."},
            ],
        }
    ]
    question, clip_track, top_level = (
        np.full(4, value, dtype=np.float32) for value in (1.0, 2.0, 3.0)
    )
    video_loader = AsyncMock(return_value=(["clip frames"], None, [clip_track]))
    audio_loader = AsyncMock(return_value=[question, top_level])
    monkeypatch.setattr(
        preprocessor_mod, "ensure_image_list_async", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(preprocessor_mod, "ensure_video_list_async", video_loader)
    monkeypatch.setattr(preprocessor_mod, "ensure_audio_list_async", audio_loader)
    for name in (
        "compute_audio_cache_key",
        "compute_image_cache_key",
        "compute_video_cache_key",
    ):
        monkeypatch.setattr(preprocessor_mod, name, lambda media: None)
    processor = Mock(side_effect=ProcessorCalled)
    processor.apply_chat_template.return_value = "chat prompt"
    payload = StagePayload(
        request_id="audio-video-parts",
        request=OmniRequest(
            inputs={
                "messages": messages,
                "audios": ["top.wav"],
                "use_audio_in_video": True,
            },
            params={"max_new_tokens": 2},
        ),
        data={},
    )

    with pytest.raises(ProcessorCalled):
        asyncio.run(bare_preprocessor(processor)(payload))

    assert video_loader.await_args.args == (["clip.mp4"],)
    assert audio_loader.await_args.args == (["question.wav", "top.wav"],)
    assert processor.apply_chat_template.call_args.args[0] == [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "video"},
                {"type": "text", "text": "Answer the question about the clip."},
                {"type": "audio"},
            ],
        }
    ]
    assert [audio[0] for audio in processor.call_args.kwargs["audio"]] == [
        1.0,
        2.0,
        3.0,
    ]


def test_unknown_chat_content_parts_are_rejected_before_any_media_loads(
    monkeypatch,
) -> None:
    loader = AsyncMock(return_value=[])
    monkeypatch.setattr(preprocessor_mod, "ensure_image_list_async", loader)
    payload = StagePayload(
        request_id="unknown-part",
        request=OmniRequest(
            inputs=[
                {
                    "role": "user",
                    "content": [image_part("one.png"), {"type": "model_private"}],
                }
            ],
            params={},
        ),
        data={},
    )

    with pytest.raises(ValueError, match="Unsupported chat content part type"):
        asyncio.run(bare_preprocessor(Mock())(payload))
    loader.assert_not_awaited()


def test_top_level_media_precede_plain_text() -> None:
    messages, media = split_content_parts(
        [{"role": "user", "content": "Describe the media."}]
    )

    assert media.images == []
    assert bare_preprocessor(Mock()).build_multimodal_messages(
        messages, num_images=1, num_audios=1, num_videos=1
    ) == [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "video"},
                {"type": "audio"},
                {"type": "text", "text": "Describe the media."},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("config_cls", "modalities", "talker_max_new_tokens"),
    [
        (Qwen3OmniPipelineConfig, ["text"], None),
        (Qwen3OmniSpeechPipelineConfig, ["text", "audio"], 8),
    ],
)
def test_server_warmup_request_carries_an_image_and_a_second_of_audio(
    config_cls: type[Qwen3OmniPipelineConfig | Qwen3OmniSpeechPipelineConfig],
    modalities: list[str],
    talker_max_new_tokens: int | None,
) -> None:
    config = config_cls(model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    request = import_string(config_cls.server_warmup_request_factory)(config)

    _, media = split_content_parts(
        [message.model_dump() for message in request.messages]
    )
    audio, sample_rate = decode_audio_bytes(
        base64.b64decode(media.audios[0].split(",", 1)[1])
    )
    image = Image.open(BytesIO(base64.b64decode(media.images[0].split(",", 1)[1])))
    image.load()

    assert request.modalities == modalities
    assert (request.max_tokens, request.talker_max_new_tokens) == (
        8,
        talker_max_new_tokens,
    )
    assert (len(media.images), len(media.audios), len(media.videos)) == (1, 1, 0)
    assert len(audio) == sample_rate


@pytest.mark.parametrize(
    ("algorithm", "is_cuda", "penalty_owner"),
    [
        ("DFLASH", True, "verify_logits"),
        ("EAGLE3", True, None),
        ("DFLASH", False, None),
        (None, True, None),
    ],
)
def test_a_dflash_thinker_applies_repetition_penalty_in_verify_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str | None,
    is_cuda: bool,
    penalty_owner: str | None,
) -> None:
    """DFlash verifies one linear block per request; an EAGLE3 tree does not."""
    server_args = SimpleNamespace(
        disable_cuda_graph=True, speculative_algorithm=algorithm
    )
    model_config = SimpleNamespace(
        model_path="model", vocab_size=8, hf_config=SimpleNamespace(thinker_config=None)
    )
    worker = SimpleNamespace(speculative_worker=None)
    monkeypatch.setattr(
        "sglang.srt.arg_groups.model_override_base.resolved_view", lambda value: value
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.generation_batch_policy.get_prefill_cuda_graph_backend",
        lambda server_args: CudaGraphBackend.DISABLED,
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.bootstrap.create_sglang_infrastructure",
        Mock(return_value=(worker, None, None, None, model_config)),
    )
    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", Mock())
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.thinker_model_runner.Qwen3OmniThinkerModelRunner",
        lambda *args, **kwargs: SimpleNamespace(
            speculative_repetition_penalty_owner=None, prompt_hidden_store=None
        ),
    )
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.request_builders.make_thinker_scheduler_adapters",
        Mock(return_value=(None, None)),
    )
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_omni.request_builders.make_thinker_stream_output_builder",
        Mock(),
    )
    monkeypatch.setattr(
        "sglang_omni.scheduling.omni_scheduler.OmniScheduler",
        lambda **kwargs: SimpleNamespace(model_runner=kwargs["model_runner"]),
    )
    monkeypatch.setattr(
        "sglang_omni.platforms.current_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda),
    )

    scheduler = qwen_bootstrap.create_thinker_scheduler(
        server_args, enable_async_decode=False
    )
    assert scheduler.model_runner.speculative_repetition_penalty_owner == penalty_owner
