# SPDX-License-Identifier: Apache-2.0
"""Contract tests for AmphionLive-1.0 pipeline configs, realtime mapping, and RMS VAD."""

from __future__ import annotations

import base64
import io
import wave
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import JsonValue

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.amphionlive.config import (
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.models.amphionlive.perception_audio import (
    LISTENING_RMS_THRESHOLD,
    TALKING_OVER_RMS_THRESHOLD,
    SpeechActivityDetector,
)
from sglang_omni.models.amphionlive.realtime import (
    AmphionLiveRealtimeAdapter,
    build_session_request,
    decode_reference_wav_to_pcm16,
    discover_packaged_voices,
)
from sglang_omni.models.amphionlive.realtime_events import (
    AmphionLiveOutputConverter,
    native_terminal_for_reason,
)
from sglang_omni.models.amphionlive.realtime_feedback import (
    AmphionLiveControlProxyClient,
)
from sglang_omni.models.amphionlive.talker_utils import resolve_voice_path
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.proto.session import OutputChunk, SessionIdentity, SessionLimits
from sglang_omni.serve.realtime.output import ResponseFinished, ResponseStarted
from sglang_omni.serve.realtime.schema import AudioReference
from sglang_omni.serve.realtime.types import ProtocolError

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "examples" / "configs"
PATCH_BYTES_48K = OUTPUT_SAMPLE_RATE_HZ * 160 // 1000 * PCM16_BYTES_PER_SAMPLE


def make_reference_audio(
    samples: int, channels: int = 1, *, silent: bool = False
) -> AudioReference:
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as writer:
        writer.setparams((channels, 2, 24000, samples, "NONE", "not compressed"))
        frame = b"\x00\x10" if channels == 1 else b"\x00\x08\x00\x18"
        writer.writeframes(bytes(samples * channels * 2) if silent else frame * samples)
    return AudioReference(
        media_type="audio/wav",
        data=base64.b64encode(wav_buffer.getvalue()).decode("ascii"),
    )


def make_frame_payload(
    frame_index: int,
    *,
    reply_started: bool = False,
    reply_finished: bool = False,
    reply_done_reason: str | None = None,
    yield_fired: bool = False,
) -> dict[str, JsonValue | list[bytes]]:
    return {
        "frame_index": frame_index,
        "talker_speaking": not reply_finished,
        "reply_id": 1,
        "reply_started": reply_started,
        "reply_forced": False,
        "reply_text_delta": "Hello " if reply_started else "",
        "reply_text": "Hello world" if reply_finished else "Hello ",
        "reply_finished": reply_finished,
        "reply_done_reason": reply_done_reason,
        "previous_reply_finished": False,
        "previous_reply_id": None,
        "previous_reply_text": "",
        "previous_reply_done_reason": None,
        "micro_timings": {},
        "yield_fired": yield_fired,
        "yield_prob": 0.01,
        "tool_calls": [],
        "pcm_patches": [bytes([1]) * PATCH_BYTES_48K],
        "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
    }


@pytest.mark.parametrize(
    ("yaml_filename", "expected_cls", "bundle_name"),
    [
        ("amphionlive_9b.yaml", AmphionLive9BPipelineConfig, "exported-amphionlive-9b"),
        ("amphionlive_4b.yaml", AmphionLive4BPipelineConfig, "exported-amphionlive-4b"),
        (
            "amphionlive_1_7b.yaml",
            AmphionLive17BPipelineConfig,
            "exported-amphionlive-1.7b",
        ),
    ],
)
def test_pipeline_registry_and_launch_yamls(
    yaml_filename: str,
    expected_cls: type[AmphionLivePipelineConfig],
    bundle_name: str,
) -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("AmphionLiveForConditionalGeneration")
        is AmphionLivePipelineConfig
    )
    config = ConfigManager.from_file(str(CONFIGS_DIR / yaml_filename)).config
    assert isinstance(config, expected_cls)
    assert Path(config.model_path) == Path(bundle_name)
    assert (
        round(sum(float(stage.gpu_memory_fraction or 0) for stage in config.stages), 6)
        <= 0.90
    )
    assert config.output_sample_rate_hz == 48000
    no_graph = expected_cls(model_path=bundle_name, enable_cuda_graph=False)
    assert no_graph.stage_factory_kwargs("perception")["enable_cuda_graph"] is False
    assert (
        no_graph.stage_factory_kwargs("thinker")["enable_prefill_cuda_graph"] is False
    )
    assert no_graph.stage_factory_kwargs("talker")["enable_cuda_graph"] is False


@pytest.mark.asyncio
async def test_realtime_reference_audio_and_packaged_voices(tmp_path: Path) -> None:
    reference = make_reference_audio(48000, channels=2)
    pcm16_bytes = decode_reference_wav_to_pcm16(reference.data)
    assert len(pcm16_bytes) == 32000 * 2
    request = build_session_request(
        AmphionLive9BPipelineConfig(model_path="AmphionLive/AmphionLive-1.0-9B"),
        {"sglang": {"reference_audio": reference}},
    )
    assert request.params["voice"] == "clone"
    assert request.params["voice_sample_pcm16"] == pcm16_bytes

    adapter = AmphionLiveRealtimeAdapter(
        AmphionLiveControlProxyClient(Mock()),
        AmphionLive9BPipelineConfig(model_path="amphionlive"),
        SessionLimits(),
    )
    with pytest.raises(ProtocolError) as error:
        await adapter.build_open_request(
            {"sglang": {"reference_audio": make_reference_audio(48000, silent=True)}}
        )
    assert error.value.code == "invalid_request"

    assert discover_packaged_voices(str(tmp_path / "missing")) == ()
    voices_dir = tmp_path / "bundle" / "voices"
    voices_dir.mkdir(parents=True)
    assert discover_packaged_voices(str(tmp_path / "bundle")) == ()
    (voices_dir / "serena_en_ref_16k.wav").touch()
    assert discover_packaged_voices(str(tmp_path / "bundle")) == ("serena",)
    assert (
        resolve_voice_path("serena", voices_dir) == voices_dir / "serena_en_ref_16k.wav"
    )


@pytest.mark.parametrize(
    ("raw_reason", "yield_fired", "expected_status", "expected_reason"),
    [
        ("eos", False, "completed", "stop"),
        ("eos", True, "incomplete", "max_output_tokens"),
        ("yield", False, "incomplete", "max_output_tokens"),
        ("max_patches", False, "incomplete", "max_output_tokens"),
        ("eos_drain_timeout", False, "incomplete", "max_output_tokens"),
    ],
)
def test_output_converter_contract(
    raw_reason: str,
    yield_fired: bool,
    expected_status: Literal["completed", "incomplete"],
    expected_reason: Literal["stop", "max_output_tokens"],
) -> None:
    if not yield_fired:
        assert native_terminal_for_reason(raw_reason) == (
            expected_status,
            expected_reason,
        )
    else:
        pass
    converter = AmphionLiveOutputConverter()
    chunk = OutputChunk(
        session_identity=SessionIdentity("conv-session"),
        seq=0,
        input_seq=0,
        modality="audio",
        t_start_ms=0.0,
        duration_ms=float(FRAME_DURATION_MS),
        payload=b"bad",
        format=AMPHIONLIVE_OUTPUT_FORMAT,
        eos=False,
    )
    with pytest.raises(ValueError):
        list(converter(chunk))
    start_events = list(
        converter(replace(chunk, payload=make_frame_payload(2, reply_started=True)))
    )
    assert isinstance(start_events[0], ResponseStarted)
    end_events = [
        event
        for event in converter(
            replace(
                chunk,
                seq=1,
                input_seq=1,
                payload=make_frame_payload(
                    8,
                    reply_finished=True,
                    reply_done_reason=raw_reason,
                    yield_fired=yield_fired,
                ),
            )
        )
        if isinstance(event, ResponseFinished)
    ]
    assert len(end_events) == 1
    assert (end_events[0].status, end_events[0].reason) == (
        expected_status,
        expected_reason,
    )


def test_rms_speech_activity_detector_thresholds() -> None:
    detector = SpeechActivityDetector(use_silero_vad=False)
    silence = detector.evaluate_block(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    quiet = detector.evaluate_block(
        np.full(
            FRAME_SAMPLES,
            (LISTENING_RMS_THRESHOLD + TALKING_OVER_RMS_THRESHOLD) * 0.5,
            dtype=np.float32,
        )
    )
    loud = detector.evaluate_block(
        np.full(FRAME_SAMPLES, TALKING_OVER_RMS_THRESHOLD * 2.0, dtype=np.float32)
    )
    assert not silence.is_listening_speech and not silence.is_talking_over_speech
    assert quiet.is_listening_speech and not quiet.is_talking_over_speech
    assert loud.is_listening_speech and loud.is_talking_over_speech
