# SPDX-License-Identifier: Apache-2.0
"""End-to-end pipeline wiring and dual-protocol equivalence tests for AmphionLive-1.0."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import wave
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import JsonValue
from starlette.testclient import WebSocketTestSession

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.amphionlive.config import (
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.perception import PerceptionHooks
from sglang_omni.models.amphionlive.realtime import (
    AmphionLiveControlProxyClient,
    AmphionLiveOutputConverter,
    AmphionLiveRealtimeAdapter,
    TalkerSpeakingFeedbackState,
    build_session_request,
    create_realtime_deployment,
    decode_reference_wav_to_pcm16,
    discover_packaged_voices,
    native_terminal_for_reason,
    sync_talker_speaking_to_thinker,
)
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
    DecodePresetSpec,
    FrontendContract,
    SessionPromptLayout,
)
from sglang_omni.models.amphionlive.talker import TalkerHooks
from sglang_omni.models.amphionlive.talker_utils import resolve_voice_path
from sglang_omni.models.amphionlive.thinker_state import (
    AmphionLiveSessionState as ThinkerSessionState,
)
from sglang_omni.models.amphionlive.thinker_state import checked_tool_call
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.scheduling.session import SessionContext
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.control import Drained, UnitCompleted
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    FunctionCallFinished,
    ResponseFinished,
    ResponseStarted,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import AudioReference, JsonObject
from sglang_omni.serve.realtime.types import ProtocolError, Unit
from tests.unit_test.fixtures.amphionlive_tokenizer import MinimalChatTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "examples" / "configs"
FRAME_BYTES = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE
PATCH_DURATION_MS = 160
PATCH_BYTES_48K = (
    OUTPUT_SAMPLE_RATE_HZ * PATCH_DURATION_MS // 1000 * PCM16_BYTES_PER_SAMPLE
)


def make_pcm_patch(fill_byte: int) -> bytes:
    return bytes([fill_byte]) * PATCH_BYTES_48K


def scripted_frame_payload(frame_index: int) -> dict[str, JsonValue | list[bytes]]:
    if frame_index == 2:
        return {
            "frame_index": frame_index,
            "talker_speaking": True,
            "reply_id": 1,
            "reply_started": True,
            "reply_forced": False,
            "text_delta": "Hello ",
            "reply_text": "Hello ",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.01,
            "tool_calls": [],
            "pcm_patches": [make_pcm_patch(1)],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 12.0, "vocoder_ms": 4.5},
        }
    elif frame_index == 3:
        return {
            "frame_index": frame_index,
            "talker_speaking": True,
            "reply_id": 1,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "world",
            "reply_text": "Hello world",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.02,
            "tool_calls": [
                checked_tool_call(
                    "<tool_call><function=search_docs><parameter=query>amphionlive</parameter></function></tool_call>"
                ).to_payload_dict()
            ],
            "pcm_patches": [make_pcm_patch(2)],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 14.0, "vocoder_ms": 4.2},
        }
    elif frame_index == 4:
        return {
            "frame_index": frame_index,
            "reply_id": 1,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "",
            "reply_text": "Hello world",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "pcm_patches": [],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 9.5},
            "talker_speaking": True,
        }
    elif frame_index == 5:
        return {
            "frame_index": frame_index,
            "talker_speaking": False,
            "reply_id": 1,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "",
            "reply_text": "Hello world",
            "reply_finished": True,
            "reply_done_reason": "yield",
            "yield_fired": True,
            "yield_prob": 0.87,
            "tool_calls": [],
            "pcm_patches": [],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 11.5},
        }
    elif frame_index == 7:
        return {
            "frame_index": frame_index,
            "talker_speaking": True,
            "reply_id": 2,
            "reply_started": True,
            "reply_forced": False,
            "text_delta": "Sure thing!",
            "reply_text": "Sure thing!",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "pcm_patches": [make_pcm_patch(3)],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 13.0, "vocoder_ms": 4.1},
        }
    elif frame_index == 8:
        return {
            "frame_index": frame_index,
            "reply_id": 2,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "",
            "reply_text": "Sure thing!",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "pcm_patches": [],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 9.5},
            "talker_speaking": True,
        }
    elif frame_index == 9:
        return {
            "frame_index": frame_index,
            "talker_speaking": False,
            "reply_id": 2,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "",
            "reply_text": "Sure thing!",
            "reply_finished": True,
            "reply_done_reason": "eos",
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "pcm_patches": [],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 10.0},
        }
    else:
        return {
            "frame_index": frame_index,
            "reply_id": None,
            "reply_started": False,
            "reply_forced": False,
            "text_delta": "",
            "reply_text": "",
            "reply_finished": False,
            "reply_done_reason": None,
            "yield_fired": False,
            "yield_prob": 0.0,
            "tool_calls": [],
            "pcm_patches": [],
            "output_sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
            "micro_timings": {"thinker_step_ms": 9.0},
        }


class ScriptedAmphionLiveClient:
    """In-process deterministic session client backing both realtime and Amphion WS."""

    def __init__(self) -> None:
        self.opened_requests: list[OmniRequest] = []
        self.opened_limits: list[SessionLimits | None] = []
        self.appended_chunks: list[TimedChunk] = []
        self.ready_observations: list[tuple[int | None, str | None]] = []
        self.control_events: list[tuple[TimedChunk, list[str] | None, bool]] = []
        self.closed_sessions: int = 0
        self.queues: dict[SessionIdentity, asyncio.Queue[OutputChunk | None]] = {}
        self.audio_frame_counts: dict[SessionIdentity, int] = {}
        self.open_counter: int = 0

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
    ) -> SessionIdentity:
        assert limits is None or isinstance(limits, SessionLimits)
        self.opened_limits.append(limits)
        self.open_counter += 1
        resolved_id = session_id if session_id is not None else f"s-{self.open_counter}"
        identity = SessionIdentity(resolved_id, open_index=self.open_counter)
        self.opened_requests.append(request)
        self.queues[identity] = asyncio.Queue()
        self.audio_frame_counts[identity] = 0
        return identity

    def tool_payload(
        self, identity: SessionIdentity, insert: TimedChunk
    ) -> dict[str, JsonValue | list[bytes]]:
        return {
            "frame_index": -1,
            "pcm_patches": [make_pcm_patch(7)],
            "talker_speaking": False,
            "reply_id": 1,
        }

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        assert ready_timestamp_ns is None or isinstance(ready_timestamp_ns, int)
        assert ready_run_id is None or isinstance(ready_run_id, str)
        self.ready_observations.append((ready_timestamp_ns, ready_run_id))
        self.appended_chunks.append(chunk)
        output_queue = self.queues[session_identity]
        if chunk.modality == "audio" and chunk.payload:
            frame_index = self.audio_frame_counts[session_identity]
            self.audio_frame_counts[session_identity] = frame_index + 1
            payload = scripted_frame_payload(frame_index)
        elif (
            chunk.format == AMPHIONLIVE_INSERT_FORMAT
            and self.audio_frame_counts[session_identity]
        ):
            payload = self.tool_payload(session_identity, chunk)
        else:
            payload = None
        if payload is not None:
            data_chunk = OutputChunk(
                session_identity=session_identity,
                seq=chunk.seq,
                input_seq=chunk.seq,
                modality="audio",
                t_start_ms=chunk.t_start_ms,
                duration_ms=chunk.duration_ms,
                payload=payload,
                format=AMPHIONLIVE_OUTPUT_FORMAT,
                eos=chunk.eos,
            )
            await output_queue.put(data_chunk)
        else:
            pass
        done_chunk = OutputChunk(
            session_identity=session_identity,
            seq=chunk.seq,
            input_seq=chunk.seq,
            modality=chunk.modality,
            t_start_ms=chunk.t_start_ms,
            duration_ms=chunk.duration_ms,
            payload=None,
            format=AMPHIONLIVE_OUTPUT_FORMAT,
            eos=chunk.eos,
            kind="input_done",
        )
        await output_queue.put(done_chunk)
        return chunk.seq

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        assert session_identity in self.queues
        self.control_events.append((event, stages, should_preempt))

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        output_queue = self.queues[session_identity]
        while True:
            output_chunk = await output_queue.get()
            if output_chunk is None:
                break
            else:
                yield output_chunk

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.closed_sessions += 1
        output_queue = self.queues.pop(session_identity, None)
        self.audio_frame_counts.pop(session_identity, None)
        if output_queue is not None:
            await output_queue.put(None)
        else:
            pass


def send_realtime_event(
    websocket: WebSocketTestSession,
    event_type: str,
    **fields: JsonValue,
) -> None:
    websocket.send_json({"type": event_type, "event_id": event_type, **fields})


def receive_realtime_until(
    websocket: WebSocketTestSession,
    target_type: str,
) -> list[JsonObject]:
    collected: list[JsonObject] = []
    while not collected or collected[-1]["type"] != target_type:
        event = websocket.receive_json()
        assert event["type"] != "error", event
        collected.append(event)
    return collected


def test_model_registration_without_dots_tts(tmp_path: Path) -> None:
    """A missing native speech package must not prevent registration."""
    program = """
import sys
from unittest.mock import patch

import pytest

sys.modules["dots_tts"] = None
from sglang_omni.models.dots_tts import compat

with patch.object(compat, "import_dots_tts", side_effect=AssertionError("early dots.tts import")) as bridge:
    from sglang.srt.models.registry import ModelRegistry
    from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
    from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
    from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
    from sglang_omni.models.amphionlive.config import AmphionLivePipelineConfig
    from sglang_omni.models.amphionlive.talker import create_talker_scheduler

    SGLModelRunner.register_omni_model(SGLModelRunner)
    assert ModelRegistry.models["DotsTTSForConditionalGeneration"] is DotsTTSSGLangModel
    assert PIPELINE_CONFIG_REGISTRY.get_config("AmphionLiveForConditionalGeneration") is AmphionLivePipelineConfig
    bridge.assert_not_called()
    assert not any(name.startswith("dots_tts.") for name in sys.modules)
    assert "sglang_omni.models.amphionlive.native_talker" not in sys.modules
    for module in ("codec", "tail", "vocoder_slot_pool"):
        assert f"sglang_omni.models.dots_tts.{module}" not in sys.modules

with pytest.raises(ModuleNotFoundError, match="dots_tts"):
    create_talker_scheduler(sys.argv[1], device="cpu")
"""
    for filename in (
        "model.safetensors",
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
        "latent_stats.pt",
    ):
        (tmp_path / filename).touch()
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


def test_pipeline_config_registry_and_variants() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("AmphionLiveForConditionalGeneration")
        is AmphionLivePipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("AmphionLive9BPipelineConfig")
        is AmphionLive9BPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("AmphionLive4BPipelineConfig")
        is AmphionLive4BPipelineConfig
    )
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name("AmphionLive17BPipelineConfig")
        is AmphionLive17BPipelineConfig
    )
    no_graph_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        enable_cuda_graph=False,
    )
    assert (
        no_graph_config.stage_factory_kwargs("perception")["enable_cuda_graph"] is False
    )
    assert (
        no_graph_config.stage_factory_kwargs("thinker")["enable_prefill_cuda_graph"]
        is False
    )
    assert no_graph_config.stage_factory_kwargs("talker")["enable_cuda_graph"] is False

    config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        ode_steps=6,
        quantization="awq",
        idle_pause=True,
    )
    perception_stage = config.stage_named("perception")
    assert perception_stage.factory.dtype == "float32"
    thinker_kwargs = config.stage_factory_kwargs("thinker")
    assert thinker_kwargs["idle_pause"] is True
    assert thinker_kwargs["quantization"] == "awq"
    assert thinker_kwargs["enable_prefill_cuda_graph"] is True
    server_overrides = thinker_kwargs["server_args_overrides"]
    assert isinstance(server_overrides, dict)
    assert server_overrides["attention_backend"] == "triton"
    assert server_overrides["page_size"] == 1
    assert server_overrides["disable_radix_cache"] is True
    assert server_overrides["enable_return_hidden_states"] is True
    assert server_overrides["enable_streaming_session"] is True
    assert server_overrides["quantization"] == "awq"
    talker_kwargs = config.stage_factory_kwargs("talker")
    assert talker_kwargs["ode_steps"] == 6
    assert talker_kwargs["output_sample_rate_hz"] == 48000


@pytest.mark.parametrize("coalesce_ms", [25.0, 0.0])
def test_thinker_receives_configured_prefill_coalesce_wait(coalesce_ms: float) -> None:
    """The configured coalesce_ms never reached the Thinker scheduler, which kept its own default wait."""
    pipeline_config = AmphionLivePipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B", coalesce_ms=coalesce_ms
    )
    thinker_kwargs = pipeline_config.stage_factory_kwargs("thinker")
    assert thinker_kwargs["prefill_coalesce_wait_ms"] == coalesce_ms


@pytest.mark.asyncio
async def test_reference_open_keeps_active_session_responsive() -> None:
    client = ScriptedAmphionLiveClient()
    config = AmphionLive9BPipelineConfig(model_path="AmphionLive/AmphionLive-1.0-9B")
    active, opening = [
        AmphionLiveRealtimeAdapter(
            AmphionLiveControlProxyClient(client), config, SessionLimits()
        )
        for _ in range(2)
    ]
    audio = {"input": {"format": {"rate": 16000}}}
    await active.open("active", {"audio": audio}, AsyncMock())
    reference = make_reference_audio(48000)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def slow_decode(data: bytes) -> bytes:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        return decode_reference_wav_to_pcm16(data)

    with patch(
        "sglang_omni.models.amphionlive.realtime.decode_reference_wav_to_pcm16",
        slow_decode,
    ):
        task = asyncio.create_task(
            opening.open(
                "clone",
                {"audio": audio, "sglang": {"tts_reference_audio": reference}},
                AsyncMock(),
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            await asyncio.sleep(FRAME_DURATION_MS / 1000)
            assert not task.done()
            unit = Unit(
                index=0,
                start_sample=0,
                pcm=bytes(FRAME_BYTES),
                real_samples=FRAME_SAMPLES,
            )
            assert (
                await asyncio.wait_for(active.process(unit), timeout=1) == FRAME_SAMPLES
            )
            assert len(client.appended_chunks) == 1
        finally:
            release.set()
            await task
            await opening.close()
            await active.close()
    assert len(client.opened_requests[-1].params["voice_sample_pcm16"]) == 64000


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("samples", "silent", "field"),
    [
        (2400, False, "reference_audio"),
        (312000, False, "tts_reference_audio"),
        (48000, True, "reference_audio"),
    ],
)
async def test_bad_reference_audio_allows_retry(
    samples: int, silent: bool, field: str
) -> None:
    client = ScriptedAmphionLiveClient()
    config = AmphionLive9BPipelineConfig(model_path="amphionlive")
    adapter = AmphionLiveRealtimeAdapter(
        AmphionLiveControlProxyClient(client), config, SessionLimits()
    )
    with pytest.raises(ProtocolError) as error:
        await adapter.build_open_request(
            {"sglang": {field: make_reference_audio(samples, silent=silent)}}
        )
    assert error.value.code == "invalid_request"
    assert error.value.param == f"session.sglang.{field}"
    request = await adapter.build_open_request(
        {"sglang": {field: make_reference_audio(48000)}}
    )
    assert request.params["voice"] == "clone"


@pytest.mark.parametrize("channels", [1, 2])
def test_realtime_reference_audio_decodes_wav_to_16k_pcm16(channels: int) -> None:
    reference = make_reference_audio(48000, channels)
    pcm16_bytes = decode_reference_wav_to_pcm16(reference.data)
    assert len(pcm16_bytes) == 32000 * 2
    assert abs(int.from_bytes(pcm16_bytes[1600:1602], "little") - 4096) <= 2

    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B"
    )
    request = build_session_request(
        pipeline_config,
        {"sglang": {"reference_audio": reference}},
    )
    assert request.params["voice"] == "clone"
    assert request.params["voice_sample_pcm16"] == pcm16_bytes


@pytest.mark.parametrize(
    ("yaml_filename", "expected_cls", "bundle_name"),
    [
        (
            "amphionlive_9b.yaml",
            AmphionLive9BPipelineConfig,
            "exported-amphionlive-9b",
        ),
        (
            "amphionlive_4b.yaml",
            AmphionLive4BPipelineConfig,
            "exported-amphionlive-4b",
        ),
        (
            "amphionlive_1_7b.yaml",
            AmphionLive17BPipelineConfig,
            "exported-amphionlive-1.7b",
        ),
    ],
)
def test_launch_yamls_load_via_config_manager(
    yaml_filename: str,
    expected_cls: type[AmphionLivePipelineConfig],
    bundle_name: str,
) -> None:
    yaml_path = CONFIGS_DIR / yaml_filename
    manager = ConfigManager.from_file(str(yaml_path))
    config = manager.config
    assert isinstance(config, expected_cls)
    assert Path(config.model_path) == Path(bundle_name)
    defaults = expected_cls(model_path=config.model_path)
    assert [stage.gpu_memory_fraction for stage in config.stages] == [
        stage.gpu_memory_fraction for stage in defaults.stages
    ]
    assert config.max_sessions == defaults.max_sessions == 1
    assert config.output_sample_rate_hz == 48000
    assert config.idle_pause is False


@pytest.mark.parametrize(
    ("config_cls", "expected_talker_fraction"),
    [
        (AmphionLive9BPipelineConfig, 0.25),
        (AmphionLive4BPipelineConfig, 0.38),
        (AmphionLive17BPipelineConfig, 0.50),
    ],
)
def test_tiered_colocated_gpu_memory_fractions(
    config_cls: type[AmphionLivePipelineConfig],
    expected_talker_fraction: float,
) -> None:
    config = config_cls(model_path="AmphionLive/AmphionLive-1.0-9B")
    fractions_by_stage = {
        stage.name: float(stage.gpu_memory_fraction) for stage in config.stages
    }
    assert fractions_by_stage["talker"] == pytest.approx(expected_talker_fraction)
    assert round(sum(fractions_by_stage.values()), 6) <= 0.90


def test_tool_only_frames_have_distinct_answerable_calls() -> None:
    converter = AmphionLiveOutputConverter()
    identity = SessionIdentity("tool-only")
    calls: list[FunctionCallFinished] = []
    for sequence in range(2):
        chunk = OutputChunk(
            session_identity=identity,
            seq=sequence,
            input_seq=sequence,
            modality="audio",
            t_start_ms=sequence * FRAME_DURATION_MS,
            duration_ms=FRAME_DURATION_MS,
            payload={"tool_calls": scripted_frame_payload(3)["tool_calls"]},
            format=AMPHIONLIVE_OUTPUT_FORMAT,
        )
        events = list(converter(chunk))
        assert isinstance(events[0], ResponseStarted)
        assert isinstance(events[-1], ResponseFinished) and not events[-1].text
        (call,) = [event for event in events if isinstance(event, FunctionCallFinished)]
        assert events[0].response_id == call.response_id == events[-1].response_id
        calls.append(call)
    assert calls[0].call_id != calls[1].call_id


def test_realtime_function_output_reaches_thinker_once() -> None:
    """Oversized results must leave the call answerable and the audio stream usable."""
    tokenizer = MinimalChatTokenizer()
    thinker = object.__new__(AmphionLiveThinkerAdapter)
    thinker.scheduler = None
    thinker.spec = Mock(speech_delay_frames=1)
    thinker.layout = SessionPromptLayout(
        tokenizer,
        FrontendContract(
            protocol="duplex_v5_1",
            system_prompt="",
            qa_system_prompt="",
            tool_schemas=(),
            sha256="",
            qa_sha256="",
        ),
    )
    state = ThinkerSessionState(
        mode="delegation",
        decode_preset=DecodePresetSpec(),
        system_ids=[1],
        prev_token_id=0,
        is_idle_paused=True,
        force_result_frames=1,
    )
    state.pending_replay_users = [torch.zeros(1, 32, 4)]
    thinker.context_length = 650
    perception = object.__new__(PerceptionHooks)
    talker = object.__new__(TalkerHooks)

    class ToolClient(ScriptedAmphionLiveClient):
        def tool_payload(
            self, identity: SessionIdentity, insert: TimedChunk
        ) -> dict[str, JsonValue | list[bytes]]:
            perception.states = {identity: Mock()}
            thinker.states = {identity: state}
            emit = Mock()
            context = SessionContext(
                session_identity=identity, cancelled=threading.Event(), emit=emit
            )
            payload = perception.append(
                insert,
                StagePayload("tool-result", self.opened_requests[0], None),
                context,
            )
            assert thinker.prepare_unit(identity, insert, payload).bypass_generation
            result = thinker.complete_without_generation(identity, insert, payload)
            if result.data.get("tool_output_rejected"):
                assert not state.pending_inserts and state.is_idle_paused
                talker.append(insert, result, context)
                return emit.call_args.args[0].payload
            else:
                return super().tool_payload(identity, insert)

    client = ToolClient()
    config = AmphionLive9BPipelineConfig(
        model_path="amphionlive", default_mode="delegation"
    )
    app = create_app(
        client,
        model_name="amphionlive",
        enable_realtime=True,
        realtime_deployment=create_realtime_deployment(client, config),
    )
    output = "result done: 找到文档"
    with (
        TestClient(app) as http_client,
        http_client.websocket_connect("/v1/realtime") as websocket,
    ):
        receive_realtime_until(websocket, "session.created")
        send_realtime_event(
            websocket, "session.update", session={"output_modalities": ["audio"]}
        )
        receive_realtime_until(websocket, "session.updated")
        for frame_index in range(5):
            send_realtime_event(
                websocket,
                "input_audio_buffer.append",
                audio=base64.b64encode(bytes(FRAME_BYTES)).decode("ascii"),
                sglang={"seq": frame_index},
            )
            events = receive_realtime_until(websocket, "sglang.unit.done")
            if frame_index == 3:
                (call,) = [
                    event
                    for event in events
                    if event["type"] == "response.function_call_arguments.done"
                ]
                assert call["output_index"] == 1
                assert call["name"] == "search_docs"
                assert json.loads(call["arguments"]) == {"query": "amphionlive"}
                assert not any(event["type"] == "response.done" for event in events)
                result = {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": output,
                }
                for oversized in ["x" * 3001, "x" * 55]:
                    send_realtime_event(
                        websocket,
                        "conversation.item.create",
                        item={**result, "output": oversized},
                    )
                    error = websocket.receive_json()["error"]
                    assert (
                        error["code"] == "invalid_request"
                        and error["param"] == "item.output"
                    )
                send_realtime_event(websocket, "conversation.item.create", item=result)
                patch = websocket.receive_json()
                assert patch["type"] == "response.output_audio.delta"
                assert patch["response_id"] == call["response_id"]
                assert base64.b64decode(patch["delta"]) == make_pcm_patch(7)
                send_realtime_event(websocket, "conversation.item.create", item=result)
                error = websocket.receive_json()["error"]
                assert (
                    error["code"] == "invalid_request"
                    and error["param"] == "item.call_id"
                )
            else:
                pass
        send_realtime_event(websocket, "session.close")
        receive_realtime_until(websocket, "session.closed")

    assert [chunk.seq for chunk in client.appended_chunks] == list(range(7))
    insert, next_audio = client.appended_chunks[-2:]
    assert insert.modality == "text" and insert.format == AMPHIONLIVE_INSERT_FORMAT
    assert insert.duration_ms == 0 and not insert.eos
    assert insert.t_start_ms == next_audio.t_start_ms == 4 * FRAME_DURATION_MS
    assert insert.payload == {"role": "tool", "text": output, "spoken": None}
    assert client.control_events[-1][0].t_start_ms == 3 * FRAME_DURATION_MS

    assert state.pending_inserts == [
        tokenizer(f"<|im_start|>tool\n{output}<|im_end|>").input_ids
    ]
    assert not state.is_idle_paused and state.result_wait_frames == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("end_first", [False, True], ids=["queued-audio", "after-end"])
async def test_realtime_call_output_during_first_frame(end_first: bool) -> None:
    """A tool result could overtake queued audio or be accepted after input ended."""
    first_frame_started = asyncio.Event()
    release_first_frame = asyncio.Event()

    class GatedClient(ScriptedAmphionLiveClient):
        async def session_outputs(
            self, session_identity: SessionIdentity
        ) -> AsyncIterator[OutputChunk]:
            async for chunk in super().session_outputs(session_identity):
                if chunk.kind != "input_done":
                    continue
                elif chunk.input_seq == 0:
                    first_frame_started.set()
                    await release_first_frame.wait()
                else:
                    pass
                yield chunk

    client = GatedClient()
    deployment = create_realtime_deployment(
        client, AmphionLive9BPipelineConfig(model_path="amphionlive")
    )
    runtime = SessionRuntime(
        "amphionlive",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    await runtime.update({"output_modalities": ["audio"]}, "open")
    try:
        assert isinstance(runtime.adapter, AmphionLiveRealtimeAdapter)
        unanswered = runtime.adapter.output_converter.unanswered_call_ids
        unanswered.add("call")
        await runtime.append(
            bytes(FRAME_BYTES * (1 if end_first else 2)), 0, None, "first"
        )
        await asyncio.wait_for(first_frame_started.wait(), 2)
        if end_first:
            await runtime.end("end")
            with pytest.raises(ProtocolError, match="input has ended") as error:
                await asyncio.wait_for(runtime.answer_call("call", "result"), 2)
            assert error.value.code == "invalid_state"
            assert "call" in unanswered
        else:
            cancelled = asyncio.create_task(runtime.answer_call("call", "cancelled"))
            await asyncio.sleep(0)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            answer = asyncio.create_task(runtime.answer_call("call", "result"))
            await asyncio.sleep(0)
            await asyncio.wait_for(
                runtime.append(bytes(FRAME_BYTES), 1, None, "later"), 2
            )
            release_first_frame.set()
            await asyncio.wait_for(answer, 2)
            await runtime.end("end")
        release_first_frame.set()
        assert runtime.pump_task is not None
        await asyncio.wait_for(runtime.pump_task, 2)
        if end_first:
            assert "call" in unanswered
            assert [
                (chunk.modality, chunk.eos) for chunk in client.appended_chunks
            ] == [("audio", False), ("audio", True)]
        else:
            assert "call" not in unanswered
            assert client.appended_chunks[2].payload["text"] == "result"
            assert [
                (chunk.seq, chunk.modality, chunk.t_start_ms, chunk.eos)
                for chunk in client.appended_chunks
            ] == [
                (0, "audio", 0, False),
                (1, "audio", 80, False),
                (2, "text", 160, False),
                (3, "audio", 160, False),
                (4, "audio", 240, True),
            ]
    finally:
        release_first_frame.set()
        await runtime.close("client_closed")


def test_realtime_stream_over_shared_client() -> None:
    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        max_sessions=4,
    )
    frame_count = 26
    input_frames = [
        bytes([frame_index + 1, 0]) * 1280 for frame_index in range(frame_count)
    ]
    input_pcm = b"".join(input_frames)

    realtime_client = ScriptedAmphionLiveClient()
    realtime_app = create_app(
        realtime_client,
        model_name="amphionlive-9b",
        enable_realtime=True,
        realtime_deployment=create_realtime_deployment(
            realtime_client, pipeline_config
        ),
    )

    realtime_spoken_replies: list[str] = []
    realtime_audio_bytes = bytearray()
    realtime_yield_reasons: list[str] = []
    realtime_tool_calls: list[dict[str, JsonValue]] = []
    realtime_transcripts_by_id: dict[str, str] = {}
    realtime_unit_done_count = 0

    with TestClient(realtime_app) as http_client:
        capabilities_response = http_client.get("/v1/realtime/capabilities")
        assert capabilities_response.status_code == 200
        capabilities = capabilities_response.json()
        assert capabilities["interaction"] == "native"
        assert capabilities["native_unit_ms"] == 80
        assert capabilities["output_audio_format"]["rate"] == 48000

        with http_client.websocket_connect("/v1/realtime") as websocket:
            receive_realtime_until(websocket, "session.created")
            send_realtime_event(
                websocket,
                "session.update",
                session={"output_modalities": ["audio"]},
            )
            receive_realtime_until(websocket, "session.updated")
            for frame_index in range(frame_count):
                frame_slice = input_pcm[
                    frame_index * FRAME_BYTES : (frame_index + 1) * FRAME_BYTES
                ]
                send_realtime_event(
                    websocket,
                    "input_audio_buffer.append",
                    audio=base64.b64encode(frame_slice).decode("ascii"),
                    sglang={
                        "seq": frame_index,
                        "t_start_ms": float(frame_index * FRAME_DURATION_MS),
                    },
                )
                unit_events = receive_realtime_until(websocket, "sglang.unit.done")
                realtime_unit_done_count += 1
                for event in unit_events:
                    event_type = event["type"]
                    if event_type == "response.output_audio.delta":
                        realtime_audio_bytes.extend(base64.b64decode(event["delta"]))
                    elif event_type == "response.output_audio_transcript.done":
                        realtime_transcripts_by_id[event["response_id"]] = event[
                            "transcript"
                        ]
                    elif event_type == "response.output_text.done":
                        realtime_transcripts_by_id[event["response_id"]] = event["text"]
                    elif event_type == "response.function_call_arguments.done":
                        realtime_tool_calls.append(
                            {
                                "name": event["name"],
                                "arguments": json.loads(event["arguments"]),
                            }
                        )
                    elif event_type == "response.done":
                        response_body = event["response"]
                        response_id = response_body["id"]
                        reason = response_body["status_details"]["reason"]
                        status = response_body["status"]
                        output_items = response_body["output"]
                        transcript = realtime_transcripts_by_id.get(response_id, "")
                        if not transcript and output_items:
                            for content_part in output_items[0]["content"]:
                                if "transcript" in content_part:
                                    transcript = content_part["transcript"]
                                elif "text" in content_part:
                                    transcript = content_part["text"]
                                else:
                                    pass
                        else:
                            pass
                        realtime_spoken_replies.append(transcript)
                        if status == "incomplete" and reason == "max_output_tokens":
                            realtime_yield_reasons.append(reason)
                        else:
                            assert status == "completed" and reason == "stop"
                    else:
                        pass
            send_realtime_event(websocket, "sglang.input_audio.end")
            receive_realtime_until(websocket, "sglang.input_audio.drained")
            send_realtime_event(websocket, "session.close")
            receive_realtime_until(websocket, "session.closed")

    assert realtime_unit_done_count == frame_count
    assert realtime_client.closed_sessions == 1

    assert realtime_spoken_replies == ["Hello world", "Sure thing!"]
    assert len(realtime_audio_bytes) == 3 * 15360
    assert len(realtime_yield_reasons) == 1
    assert realtime_tool_calls == [
        {"name": "search_docs", "arguments": {"query": "amphionlive"}}
    ]
    expected_control_payloads = [
        {
            "type": "amphionlive.talker_speaking",
            "talker_speaking": True,
            "reply_id": 1,
        },
        {
            "type": "amphionlive.talker_speaking",
            "talker_speaking": False,
            "reply_id": 1,
        },
        {
            "type": "amphionlive.talker_speaking",
            "talker_speaking": True,
            "reply_id": 2,
        },
        {
            "type": "amphionlive.talker_speaking",
            "talker_speaking": False,
            "reply_id": 2,
        },
    ]
    assert [
        event.payload for event, _, _ in realtime_client.control_events
    ] == expected_control_payloads
    assert all(
        stages == ["thinker"] and not preempt
        for _, stages, preempt in realtime_client.control_events
    )


@pytest.mark.asyncio
async def test_padded_unit_ack_precedes_eos_audio_and_drained() -> None:
    """Final real input previously waited for the Talker EOS drain."""
    eos_started = asyncio.Event()
    release_eos = asyncio.Event()

    class GatedTailClient(ScriptedAmphionLiveClient):
        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            if chunk.eos:
                first_patch = OutputChunk(
                    session_identity=session_identity,
                    seq=chunk.seq,
                    input_seq=chunk.seq,
                    modality="audio",
                    format=AMPHIONLIVE_OUTPUT_FORMAT,
                    t_start_ms=chunk.t_start_ms,
                    duration_ms=0,
                    eos=False,
                    payload={"pcm_patches": [make_pcm_patch(1)]},
                )
                await self.queues[session_identity].put(first_patch)
                eos_started.set()
                await release_eos.wait()
                await self.queues[session_identity].put(
                    replace(
                        first_patch,
                        seq=chunk.seq + 1,
                        eos=True,
                        payload={
                            "pcm_patches": [make_pcm_patch(2)],
                            "reply_finished": True,
                        },
                    )
                )
            else:
                pass
            return await super().append_session(
                session_identity,
                chunk,
                ready_timestamp_ns=ready_timestamp_ns,
                ready_run_id=ready_run_id,
            )

    client = GatedTailClient()
    deployment = create_realtime_deployment(
        client, AmphionLive9BPipelineConfig(model_path="AmphionLive/AmphionLive-1.0-9B")
    )
    runtime = SessionRuntime(
        "amphionlive",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    await runtime.update({"output_modalities": ["audio"]}, "open")
    try:
        await runtime.append(bytes(FRAME_BYTES // 2), 0, None, "append")
        await runtime.end("end")
        await asyncio.wait_for(eos_started.wait(), 2)
        before = []
        async with asyncio.timeout(2):
            async for envelope in runtime.outputs():
                before.append(envelope.event)
                if isinstance(envelope.event, AudioDelta):
                    break
                else:
                    pass
        assert before[-1].pcm == make_pcm_patch(1)
        assert not any(isinstance(event, ResponseFinished) for event in before)
        assert [
            event.unit_id for event in before if isinstance(event, UnitCompleted)
        ] == ["unit_0"]
        assert not any(isinstance(event, Drained) for event in before)
        release_eos.set()
        assert runtime.pump_task is not None
        await asyncio.wait_for(runtime.pump_task, 2)
        after = []
        while (envelope := runtime.output_buffer.dequeue()) is not None:
            after.append(envelope.event)
        assert [event.pcm for event in after if isinstance(event, AudioDelta)] == [
            make_pcm_patch(2)
        ]
        assert sum(isinstance(event, ResponseFinished) for event in after) == 1
        assert isinstance(after[-2], ResponseFinished)
        assert after[-1] == Drained(40, 40, 0, 40, "end")
        assert not any(isinstance(event, UnitCompleted) for event in after)
        assert [(chunk.payload, chunk.eos) for chunk in client.appended_chunks] == [
            (bytes(FRAME_BYTES), False),
            (b"", True),
        ]
    finally:
        release_eos.set()
        await runtime.close("client_closed")


@pytest.mark.asyncio
async def test_control_proxy_forwards_session_limits_and_append_readiness() -> None:
    client = ScriptedAmphionLiveClient()
    proxy = AmphionLiveControlProxyClient(client)
    limits = SessionLimits(max_pending_chunks=3)
    request = OmniRequest(inputs=None)
    identity = await proxy.open_session(request, limits=limits, session_id="voice-chat")
    assert identity.id == "voice-chat"
    assert client.opened_requests == [request]
    assert client.opened_limits == [limits]

    chunk = TimedChunk(
        seq=7,
        modality="audio",
        t_start_ms=560.0,
        duration_ms=80.0,
        format="pcm16",
        payload=bytes(2560),
    )
    sequence = await proxy.append_session(
        identity, chunk, ready_timestamp_ns=123456, ready_run_id="voice-run"
    )
    assert sequence == 7
    assert client.appended_chunks == [chunk]
    assert client.ready_observations == [(123456, "voice-run")]
    await proxy.close_session(identity)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("next_frame_index", "expected_speaking", "expected_reply_id"),
    [(5, False, 1), (7, True, 2)],
)
async def test_speaking_transition_during_control_send_is_not_lost(
    next_frame_index: int, expected_speaking: bool, expected_reply_id: int
) -> None:
    """A second speaking transition could disappear while the first control was in flight."""
    control_started = asyncio.Event()
    release_control = asyncio.Event()

    class PausedControlClient(ScriptedAmphionLiveClient):
        async def control_session(
            self,
            session_identity: SessionIdentity,
            event: TimedChunk,
            *,
            stages: list[str] | None = None,
            should_preempt: bool = False,
        ) -> None:
            control_started.set()
            await release_control.wait()
            await super().control_session(
                session_identity, event, stages=stages, should_preempt=should_preempt
            )

    client = PausedControlClient()
    identity = await client.open_session(OmniRequest(inputs=None))
    feedback = TalkerSpeakingFeedbackState()
    feedback.observe(scripted_frame_payload(2), 2)
    async with asyncio.timeout(2.0), asyncio.TaskGroup() as control_tasks:
        control_tasks.create_task(
            sync_talker_speaking_to_thinker(client, identity, feedback)
        )
        await control_started.wait()
        feedback.observe(scripted_frame_payload(next_frame_index), next_frame_index)
        release_control.set()

    await sync_talker_speaking_to_thinker(client, identity, feedback)
    await sync_talker_speaking_to_thinker(client, identity, feedback)
    assert [event.payload for event, stages, preempt in client.control_events] == [
        {"type": "amphionlive.talker_speaking", "talker_speaking": True, "reply_id": 1},
        {
            "type": "amphionlive.talker_speaking",
            "talker_speaking": expected_speaking,
            "reply_id": expected_reply_id,
        },
    ]
    await client.close_session(identity)


@pytest.mark.parametrize(
    "invalid_payload",
    [
        b"not-a-dict",
        {"frame_index": "zero"},
        {"pcm_patches": [b"\x00"]},
        {"tool_calls": "bad"},
    ],
)
def test_output_converter_rejects_invalid_payload(
    invalid_payload: bytes | dict[str, str | list[bytes]],
) -> None:
    converter = AmphionLiveOutputConverter()
    bad_chunk = OutputChunk(
        session_identity=SessionIdentity("bad-session"),
        seq=0,
        input_seq=0,
        modality="audio",
        t_start_ms=0.0,
        duration_ms=float(FRAME_DURATION_MS),
        payload=invalid_payload,
        format=AMPHIONLIVE_OUTPUT_FORMAT,
        eos=False,
    )
    with pytest.raises(ValueError):
        list(converter(bad_chunk))
    valid_chunk = replace(
        bad_chunk,
        payload=scripted_frame_payload(2),
    )
    events = list(converter(valid_chunk))
    assert isinstance(events[0], ResponseStarted)


@pytest.mark.parametrize("yield_fired", [False, True])
@pytest.mark.parametrize(
    ("raw_reason", "expected_status", "expected_reason"),
    [
        ("eos", "completed", "stop"),
        ("session_end", "completed", "stop"),
        ("next_reply", "completed", "stop"),
        ("input_audio_ended", "completed", "stop"),
        ("stop", "completed", "stop"),
        (None, "completed", "stop"),
        ("yield", "incomplete", "max_output_tokens"),
        ("max_patches", "incomplete", "max_output_tokens"),
        ("eos_drain_timeout", "incomplete", "max_output_tokens"),
    ],
)
def test_output_converter_maps_terminal_reasons_for_native_oracle(
    yield_fired: bool,
    raw_reason: str | None,
    expected_status: Literal["completed", "incomplete"],
    expected_reason: Literal["stop", "max_output_tokens"],
) -> None:
    assert native_terminal_for_reason(raw_reason) == (expected_status, expected_reason)
    converter = AmphionLiveOutputConverter()
    session_identity = SessionIdentity("terminal-reason-session")
    start_chunk = OutputChunk(
        session_identity=session_identity,
        seq=0,
        input_seq=0,
        modality="audio",
        t_start_ms=0.0,
        duration_ms=float(FRAME_DURATION_MS),
        payload=scripted_frame_payload(2),
        format=AMPHIONLIVE_OUTPUT_FORMAT,
        eos=False,
    )
    assert any(isinstance(event, ResponseStarted) for event in converter(start_chunk))
    terminal_payload = dict(scripted_frame_payload(3))
    terminal_payload["frame_index"] = 8
    terminal_payload["tool_calls"] = []
    terminal_payload["reply_finished"] = True
    terminal_payload["reply_done_reason"] = raw_reason
    terminal_payload["reply_text"] = "Hello world"
    terminal_payload["yield_fired"] = yield_fired
    terminal_chunk = replace(start_chunk, seq=1, input_seq=1, payload=terminal_payload)
    terminal_events = [
        event
        for event in converter(terminal_chunk)
        if isinstance(event, ResponseFinished)
    ]
    assert len(terminal_events) == 1
    if yield_fired:
        assert (terminal_events[0].status, terminal_events[0].reason) == (
            "incomplete",
            "max_output_tokens",
        )
    else:
        assert (terminal_events[0].status, terminal_events[0].reason) == (
            expected_status,
            expected_reason,
        )


def test_output_converter_maps_open_response_on_eos_chunk() -> None:
    converter = AmphionLiveOutputConverter()
    session_identity = SessionIdentity("eos-chunk-session")
    open_chunk = OutputChunk(
        session_identity=session_identity,
        seq=0,
        input_seq=0,
        modality="audio",
        t_start_ms=0.0,
        duration_ms=float(FRAME_DURATION_MS),
        payload=scripted_frame_payload(2),
        format=AMPHIONLIVE_OUTPUT_FORMAT,
        eos=False,
    )
    list(converter(open_chunk))
    eos_payload = dict(scripted_frame_payload(3))
    eos_payload["frame_index"] = 4
    eos_payload["tool_calls"] = []
    eos_chunk = replace(open_chunk, seq=1, input_seq=1, payload=eos_payload, eos=True)
    terminal_events = [
        event for event in converter(eos_chunk) if isinstance(event, ResponseFinished)
    ]
    assert len(terminal_events) == 1
    assert terminal_events[0].status == "completed"
    assert terminal_events[0].reason == "stop"


def test_create_realtime_deployment_sets_amphionlive_output_budget() -> None:
    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        max_sessions=4,
    )
    client = ScriptedAmphionLiveClient()
    default_deployment = create_realtime_deployment(client, pipeline_config)
    assert default_deployment.session_limits.max_output_chunks == 1024
    assert default_deployment.session_limits.max_output_bytes == 32 * 1024 * 1024
    custom_limits = SessionLimits(
        max_output_chunks=256, max_output_bytes=8 * 1024 * 1024
    )
    custom_deployment = create_realtime_deployment(
        client, pipeline_config, session_limits=custom_limits
    )
    assert custom_deployment.session_limits == custom_limits


def test_discover_packaged_voices_handles_missing_empty_and_populated_dirs(
    tmp_path: Path,
) -> None:
    assert discover_packaged_voices(str(tmp_path / "missing")) == ()

    model_dir = tmp_path / "bundle"
    voices_dir = model_dir / "voices"
    voices_dir.mkdir(parents=True)
    assert discover_packaged_voices(str(model_dir)) == ()

    files_by_voice = {
        "ono_anna": "ono_anna_zh_ref_16k.wav",
        "ryan": "ryan.wav",
        "serena": "serena_en_ref_16k.wav",
        "sohee": "sohee_ref.wav",
        "vivian": "vivian_ref_16k.wav",
    }
    for filename in files_by_voice.values():
        (voices_dir / filename).touch()
    voices = discover_packaged_voices(str(model_dir))
    assert voices == tuple(sorted(files_by_voice))
    for voice in voices:
        expected_path = voices_dir / files_by_voice[voice]
        assert resolve_voice_path(voice, voices_dir) == expected_path
