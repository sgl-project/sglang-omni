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
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import JsonValue
from starlette.testclient import WebSocketTestSession
from starlette.types import Message

from sglang_omni.admission import QueueFullError
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.amphionlive import amphion_ws as amphion_ws_module
from sglang_omni.models.amphionlive.amphion_ws import (
    FRAME_BYTES,
    AmphionLiveSessionState,
    AmphionLiveWebSocketAdapter,
    FrameWaveCoalescer,
    build_wire_messages_for_frame,
    create_amphion_ws_app,
)
from sglang_omni.models.amphionlive.config import (
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLiveFlashTTSPipelineConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.perception import PerceptionHooks
from sglang_omni.models.amphionlive.realtime import (
    AmphionLiveControlProxyClient,
    AmphionLiveFrameOutput,
    AmphionLiveOutputConverter,
    AmphionLiveRealtimeAdapter,
    TalkerSpeakingFeedbackState,
    build_session_request,
    create_realtime_deployment,
    decode_reference_wav_to_pcm16,
    discover_packaged_voices,
    native_terminal_for_reason,
    parse_amphionlive_output_chunk,
    sync_talker_speaking_to_thinker,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
    DecodePresetSpec,
    FrontendContract,
    SessionPromptLayout,
)
from sglang_omni.models.amphionlive.talker_utils import resolve_voice_path
from sglang_omni.models.amphionlive.thinker import (
    AmphionLiveSessionState as ThinkerSessionState,
)
from sglang_omni.models.amphionlive.thinker import (
    AmphionLiveThinkerAdapter,
    checked_tool_call,
)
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
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.amphionlive_tokenizer import MinimalChatTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "examples" / "configs"
AMPHIONLIVE_PACKAGE_DIR = REPO_ROOT / "sglang_omni" / "models" / "amphionlive"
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


def scripted_frame_output(frame_index: int) -> AmphionLiveFrameOutput:
    return parse_amphionlive_output_chunk(
        OutputChunk(
            session_identity=SessionIdentity("scripted-session"),
            seq=frame_index,
            input_seq=frame_index,
            modality="audio",
            t_start_ms=frame_index * 80.0,
            duration_ms=80.0,
            payload=scripted_frame_payload(frame_index),
            format="amphionlive",
        )
    )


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
            payload = {
                "frame_index": -1,
                "pcm_patches": [make_pcm_patch(7)],
                "talker_speaking": False,
                "reply_id": 1,
            }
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


def test_model_registration_and_flash_talker_without_dots_tts() -> None:
    """A missing native speech package must not prevent registration or Flash TTS startup."""
    program = """
import sys
from unittest.mock import patch

import pytest

sys.modules["dots_tts"] = None
from sglang_omni.scheduling.dots_tts import compat

with patch.object(compat, "import_dots_tts", side_effect=AssertionError("early dots.tts import")) as bridge:
    from sglang.srt.models.registry import ModelRegistry
    from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
    from sglang_omni.scheduling.dots_tts.sglang_model import DotsTTSSGLangModel
    from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
    from sglang_omni.models.amphionlive.config import AmphionLivePipelineConfig
    from sglang_omni.models.amphionlive.talker import create_talker_scheduler

    SGLModelRunner.register_omni_model(SGLModelRunner)
    assert ModelRegistry.models["DotsTTSForConditionalGeneration"] is DotsTTSSGLangModel
    assert PIPELINE_CONFIG_REGISTRY.get_config("AmphionLiveForConditionalGeneration") is AmphionLivePipelineConfig
    scheduler = create_talker_scheduler(
        "unused", device="cpu", talker_backend="flash_tts", flash_tts_model_path="http://localhost"
    )
    scheduler.stop()
    bridge.assert_not_called()
    assert not any(name.startswith("dots_tts.") for name in sys.modules)
    assert "sglang_omni.models.amphionlive.native_talker" not in sys.modules
    for module in ("codec", "tail", "vocoder_slot_pool"):
        assert f"sglang_omni.scheduling.dots_tts.{module}" not in sys.modules

with pytest.raises(ModuleNotFoundError, match="dots_tts"):
    create_talker_scheduler("unused", device="cpu", talker_backend="native_dots")
"""
    subprocess.run([sys.executable, "-c", program], check=True)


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
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config_cls_by_name(
            "AmphionLiveFlashTTSPipelineConfig"
        )
        is AmphionLiveFlashTTSPipelineConfig
    )

    default_flash_config = AmphionLiveFlashTTSPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B"
    )
    assert default_flash_config.talker_backend == "flash_tts"
    assert default_flash_config.flash_tts_model_path is None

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

    flash_config = AmphionLiveFlashTTSPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        flash_tts_model_path="http://127.0.0.1:9000",
        ode_steps=6,
        quantization="awq",
        idle_pause=True,
    )
    perception_stage = flash_config.stage_named("perception")
    assert perception_stage.factory.dtype == "float32"
    thinker_kwargs = flash_config.stage_factory_kwargs("thinker")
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
    talker_kwargs = flash_config.stage_factory_kwargs("talker")
    assert talker_kwargs["talker_backend"] == "flash_tts"
    assert talker_kwargs["ode_steps"] == 6
    assert talker_kwargs["output_sample_rate_hz"] == 24000


@pytest.mark.parametrize("coalesce_ms", [25.0, 0.0])
def test_thinker_receives_configured_prefill_coalesce_wait(coalesce_ms: float) -> None:
    """The configured coalesce_ms never reached the Thinker scheduler, which kept its own default wait."""
    pipeline_config = AmphionLivePipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B", coalesce_ms=coalesce_ms
    )
    thinker_kwargs = pipeline_config.stage_factory_kwargs("thinker")
    assert thinker_kwargs["prefill_coalesce_wait_ms"] == coalesce_ms


def test_realtime_reference_audio_decodes_wav_to_16k_pcm16() -> None:
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as writer:
        writer.setparams((2, 2, 24000, 2400, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10\x00\x10" * 2400)
    wav_bytes = wav_buffer.getvalue()
    pcm16_bytes = decode_reference_wav_to_pcm16(wav_bytes)
    assert len(pcm16_bytes) == 1600 * 2

    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B"
    )
    reference = AudioReference(
        media_type="audio/wav",
        data=base64.b64encode(wav_bytes).decode("ascii"),
    )
    request = build_session_request(
        pipeline_config,
        {"sglang": {"reference_audio": reference}},
    )
    assert request.params["voice"] == "clone"
    assert request.params["voice_sample_pcm16"] == pcm16_bytes


@pytest.mark.parametrize(
    ("yaml_filename", "expected_cls", "expected_max_sessions"),
    [
        ("amphionlive_9b.yaml", AmphionLive9BPipelineConfig, 8),
        ("amphionlive_4b.yaml", AmphionLive4BPipelineConfig, 16),
        ("amphionlive_1_7b.yaml", AmphionLive17BPipelineConfig, 24),
    ],
)
def test_launch_yamls_load_via_config_manager(
    yaml_filename: str,
    expected_cls: type[AmphionLivePipelineConfig],
    expected_max_sessions: int,
) -> None:
    yaml_path = CONFIGS_DIR / yaml_filename
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "/F00120260003" not in yaml_text
    assert "/Users/" not in yaml_text
    manager = ConfigManager.from_file(str(yaml_path))
    config = manager.config
    assert isinstance(config, expected_cls)
    assert config.max_sessions == expected_max_sessions
    assert config.output_sample_rate_hz == 48000
    assert config.idle_pause is False
    assert config.talker_backend == "native_dots"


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


def test_library_files_contain_no_hardcoded_private_paths() -> None:
    for module_name in ("config.py", "realtime.py", "amphion_ws.py"):
        source_text = (AMPHIONLIVE_PACKAGE_DIR / module_name).read_text(
            encoding="utf-8"
        )
        assert "/F00120260003" not in source_text
        assert "/Users/" not in source_text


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
    """Tool results used to be rejected by the realtime adapter before perception."""
    client = ScriptedAmphionLiveClient()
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
        (identity,) = client.queues
        send_realtime_event(websocket, "session.close")
        receive_realtime_until(websocket, "session.closed")

    assert [chunk.seq for chunk in client.appended_chunks] == list(range(6))
    insert, next_audio = client.appended_chunks[-2:]
    assert insert.modality == "text" and insert.format == AMPHIONLIVE_INSERT_FORMAT
    assert insert.duration_ms == 0 and not insert.eos
    assert insert.t_start_ms == next_audio.t_start_ms == 4 * FRAME_DURATION_MS
    assert insert.payload == {"role": "tool", "text": output, "spoken": None}
    assert client.control_events[-1][0].t_start_ms == 3 * FRAME_DURATION_MS

    perception = object.__new__(PerceptionHooks)
    perception.states = {identity: Mock()}
    payload = perception.append(
        insert,
        StagePayload("tool-result", client.opened_requests[0], None),
        SessionContext(
            session_identity=identity, cancelled=threading.Event(), emit=Mock()
        ),
    )
    tokenizer = MinimalChatTokenizer()
    thinker = object.__new__(AmphionLiveThinkerAdapter)
    thinker.scheduler = None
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
    thinker.states = {identity: state}
    assert thinker.prepare_unit(identity, insert, payload).bypass_generation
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


def test_dual_protocol_equivalence_over_shared_client() -> None:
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

    amphion_client = ScriptedAmphionLiveClient()
    amphion_app = create_amphion_ws_app(
        client=amphion_client,
        pipeline_config=pipeline_config,
    )

    amphion_spoken_replies: list[str] = []
    amphion_audio_bytes = bytearray()
    amphion_yield_frames: list[int] = []
    amphion_tool_calls: list[dict[str, JsonValue]] = []
    amphion_stats_events: list[dict[str, JsonValue]] = []

    with TestClient(amphion_app) as http_client:
        health_response = http_client.get("/healthz")
        assert health_response.status_code == 200
        assert health_response.json() == {"ok": True}
        status_response = http_client.get("/status")
        assert status_response.status_code == 200
        assert status_response.json()["capacity"] == 4

        with http_client.websocket_connect("/") as websocket:
            websocket.send_json(
                {"type": "session.start", "mode": "qa", "voice": "serena"}
            )
            ready = websocket.receive_json()
            assert ready["type"] == "session.ready"
            assert ready["input_sample_rate"] == 16000
            assert ready["output_sample_rate"] == 48000
            assert ready["frame_ms"] == 80

            packet_bytes = 1279
            for offset in range(0, len(input_pcm), packet_bytes):
                websocket.send_bytes(input_pcm[offset : offset + packet_bytes])
            websocket.send_json({"type": "session.end"})

            while True:
                raw_message = websocket.receive()
                if raw_message["type"] == "websocket.close":
                    break
                elif raw_message.get("bytes") is not None:
                    amphion_audio_bytes.extend(raw_message["bytes"])
                elif raw_message.get("text") is not None:
                    event = json.loads(raw_message["text"])
                    event_type = event["type"]
                    if event_type == "reply.done":
                        amphion_spoken_replies.append(event["text"])
                    elif event_type == "yield":
                        amphion_yield_frames.append(event["frame"])
                    elif event_type == "tool_call":
                        assert (
                            event["text"]
                            == "<tool_call><function=search_docs><parameter=query>amphionlive</parameter></function></tool_call>"
                        )
                        amphion_tool_calls.append(
                            {
                                "name": event["name"],
                                "arguments": event["arguments"],
                            }
                        )
                    elif event_type == "stats":
                        amphion_stats_events.append(event)
                    else:
                        pass
                else:
                    pass

    assert amphion_client.closed_sessions == 1
    appended_payloads = [chunk.payload for chunk in amphion_client.appended_chunks]
    assert appended_payloads == [*input_frames, b""]
    assert amphion_client.appended_chunks[-1].eos
    assert (
        amphion_spoken_replies
        == realtime_spoken_replies
        == [
            "Hello world",
            "Sure thing!",
        ]
    )
    assert bytes(amphion_audio_bytes) == bytes(realtime_audio_bytes)
    assert len(amphion_audio_bytes) == 3 * 15360
    assert len(amphion_yield_frames) == len(realtime_yield_reasons) == 1
    assert amphion_yield_frames == [5]
    assert (
        amphion_tool_calls
        == realtime_tool_calls
        == [{"name": "search_docs", "arguments": {"query": "amphionlive"}}]
    )
    assert len(amphion_stats_events) == 1
    assert amphion_stats_events[0]["frame"] == 25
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
    assert [
        event.payload for event, _, _ in amphion_client.control_events
    ] == expected_control_payloads
    assert all(
        stages == ["thinker"] and not preempt
        for _, stages, preempt in realtime_client.control_events
    )
    assert all(
        stages == ["thinker"] and not preempt
        for _, stages, preempt in amphion_client.control_events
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
                eos_started.set()
                await release_eos.wait()
                await self.queues[session_identity].put(
                    OutputChunk(
                        session_identity=session_identity,
                        seq=chunk.seq,
                        input_seq=chunk.seq,
                        modality="audio",
                        format=AMPHIONLIVE_OUTPUT_FORMAT,
                        t_start_ms=chunk.t_start_ms,
                        duration_ms=0,
                        eos=True,
                        payload={"pcm_patches": [make_pcm_patch(1)]},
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
        while (envelope := runtime.output_buffer.dequeue()) is not None:
            before.append(envelope.event)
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
            make_pcm_patch(1)
        ]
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
    feedback.observe(scripted_frame_output(2))
    async with asyncio.timeout(2.0), asyncio.TaskGroup() as control_tasks:
        control_tasks.create_task(
            sync_talker_speaking_to_thinker(client, identity, feedback)
        )
        await control_started.wait()
        feedback.observe(scripted_frame_output(next_frame_index))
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


def test_amphion_ws_wire_order_at_reply_boundaries() -> None:
    frame = replace(
        scripted_frame_output(7),
        previous_reply_finished=True,
        previous_reply_id=1,
        previous_reply_done_reason="next_reply",
        reply_finished=True,
        reply_done_reason="eos",
        pcm_patches=(b"\x01\x00", b"\x02\x00"),
    )
    session = AmphionLiveSessionState(
        session_id="voice-chat", is_speaking=True, active_reply_text="Hello world"
    )
    assert build_wire_messages_for_frame(frame, session) == [
        {
            "type": "reply.done",
            "frame": 7,
            "reason": "next_reply",
            "text": "Hello world",
        },
        {"type": "reply.started", "frame": 7},
        {"type": "reply.text", "frame": 7, "delta": "Sure thing!"},
        b"\x01\x00",
        b"\x02\x00",
        {"type": "reply.done", "frame": 7, "reason": "eos", "text": "Sure thing!"},
    ]


@pytest.mark.asyncio
async def test_amphion_ws_idle_opening_expires_and_releases_session_slot() -> None:
    client = ScriptedAmphionLiveClient()
    adapter = AmphionLiveWebSocketAdapter(
        client,
        AmphionLive9BPipelineConfig(model_path="voice-bundle", max_sessions=1),
        session_limits=SessionLimits(operation_timeout_s=0.01),
    )
    incoming: asyncio.Queue[Message] = asyncio.Queue()
    outgoing: asyncio.Queue[Message] = asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})
    websocket = WebSocket({"type": "websocket"}, incoming.get, outgoing.put)

    await asyncio.wait_for(adapter.handle_websocket(websocket), timeout=2.0)
    assert outgoing.get_nowait()["type"] == "websocket.accept"
    error_message = outgoing.get_nowait()
    assert error_message["type"] == "websocket.send"
    assert json.loads(error_message["text"]) == {
        "type": "error",
        "message": "Timed out waiting for session.start",
    }
    assert outgoing.get_nowait()["type"] == "websocket.close"
    assert not adapter.active_sessions
    assert not client.opened_requests


def test_amphion_ws_rejects_dangling_pcm_byte_at_session_end() -> None:
    client = ScriptedAmphionLiveClient()
    app = create_amphion_ws_app(
        client=client,
        pipeline_config=AmphionLive9BPipelineConfig(model_path="voice-bundle"),
    )
    with (
        TestClient(app) as http_client,
        http_client.websocket_connect("/") as websocket,
    ):
        websocket.send_json({"type": "session.start"})
        assert websocket.receive_json()["type"] == "session.ready"
        websocket.send_bytes(b"\x01\x00\x02")
        websocket.send_json({"type": "session.end"})
        assert websocket.receive_json() == {
            "type": "error",
            "message": "Trailing incomplete PCM16 sample at session.end",
        }
        assert websocket.receive()["type"] == "websocket.close"
    assert not client.appended_chunks
    assert client.closed_sessions == 1


def test_amphion_ws_input_text_voice_clone_and_capacity_limit() -> None:
    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        max_sessions=1,
    )
    client = ScriptedAmphionLiveClient()
    app = create_amphion_ws_app(client=client, pipeline_config=pipeline_config)
    sample_pcm = b"\x02\x00" * (INPUT_SAMPLE_RATE_HZ * 2)

    with TestClient(app) as http_client:
        with http_client.websocket_connect("/ws/amphionlive") as primary_ws:
            primary_ws.send_json(
                {
                    "type": "session.start",
                    "mode": "delegation",
                    "voice_sample": base64.b64encode(sample_pcm).decode("ascii"),
                    "memories": ["prefers concise answers"],
                }
            )
            ready = primary_ws.receive_json()
            assert ready["type"] == "session.ready"
            assert ready["voice"] == "clone"
            assert client.opened_requests[0].params["voice_sample_pcm16"] == sample_pcm

            with http_client.websocket_connect("/ws/amphionlive") as rejected_ws:
                error_event = rejected_ws.receive_json()
                assert error_event == {"type": "error", "message": "server full"}

            primary_ws.send_json(
                {"type": "input.text", "role": "user", "text": "check status"}
            )
            primary_ws.send_json(
                {
                    "type": "input.text",
                    "role": "tool",
                    "text": "result done\nall green",
                    "spoken": "Everything looks green.",
                }
            )
            primary_ws.send_json({"type": "session.end"})
            while primary_ws.receive()["type"] != "websocket.close":
                pass

    insert_chunks = [
        chunk
        for chunk in client.appended_chunks
        if chunk.format == "amphionlive_insert"
    ]
    assert len(insert_chunks) == 2
    assert insert_chunks[0].payload == {
        "role": "user",
        "text": "check status",
        "spoken": None,
    }
    assert insert_chunks[1].payload == {
        "role": "tool",
        "text": "result done\nall green",
        "spoken": "Everything looks green.",
    }


def test_amphion_ws_slot_cleanup_on_queue_full_timeout_and_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify QueueFullError, full-backlog TimeoutError, and abrupt disconnect never leak slots."""
    monkeypatch.setattr(amphion_ws_module, "SESSION_DRAIN_TIMEOUT_S", 0.08)
    monkeypatch.setattr(amphion_ws_module, "SESSION_CLOSE_TIMEOUT_S", 0.5)

    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        max_sessions=2,
        coalesce_ms=0.0,
    )
    assert pipeline_config.ode_steps == 10
    thinker_kwargs = pipeline_config.stage_factory_kwargs("thinker")
    server_overrides = thinker_kwargs["server_args_overrides"]
    assert isinstance(server_overrides, dict)
    assert (
        int(server_overrides["max_running_requests"])
        >= pipeline_config.max_sessions + 4
    )
    assert int(server_overrides["max_queued_requests"]) >= 64

    class FaultInjectingAmphionClient(ScriptedAmphionLiveClient):
        def __init__(self) -> None:
            super().__init__()
            self.fail_open_queue_full = False
            self.stall_append = False
            self.block_dispatch: bool = False
            self.dispatch_started: threading.Event = threading.Event()
            self.dispatch_cancelled: threading.Event = threading.Event()

        async def open_session(
            self,
            request: OmniRequest,
            *,
            limits: SessionLimits | None = None,
            session_id: str | None = None,
        ) -> SessionIdentity:
            if self.fail_open_queue_full:
                raise QueueFullError()
            else:
                return await super().open_session(
                    request, limits=limits, session_id=session_id
                )

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            if self.stall_append:
                self.appended_chunks.append(chunk)
                return chunk.seq
            else:
                if self.block_dispatch:
                    self.dispatch_started.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        self.dispatch_cancelled.set()
                        raise
                else:
                    pass
                return await super().append_session(
                    session_identity,
                    chunk,
                    ready_timestamp_ns=ready_timestamp_ns,
                    ready_run_id=ready_run_id,
                )

    fault_client = FaultInjectingAmphionClient()
    adapter = AmphionLiveWebSocketAdapter(fault_client, pipeline_config)
    app = FastAPI()

    @app.websocket("/ws/amphionlive")
    async def fault_ws_endpoint(websocket: WebSocket) -> None:
        await adapter.handle_websocket(websocket)

    frame_bytes = b"\x01\x00" * FRAME_SAMPLES

    with TestClient(app) as http_client:
        # 1. Backend QueueFullError on open_session sheds cleanly with 0 leaked slots.
        fault_client.fail_open_queue_full = True
        with http_client.websocket_connect("/ws/amphionlive") as ws_full:
            ws_full.send_json({"type": "session.start", "mode": "qa"})
            err_msg = ws_full.receive_json()
            assert err_msg == {"type": "error", "message": "server full"}
        assert len(adapter.active_sessions) == 0
        assert len(adapter.wave_coalescer.streaming_sessions) == 0
        fault_client.fail_open_queue_full = False

        # 2. Stalled append hitting TimeoutError with queued backlog must NOT deadlock or leak slots.
        fault_client.stall_append = True
        with http_client.websocket_connect("/ws/amphionlive") as ws_timeout:
            ws_timeout.send_json({"type": "session.start", "mode": "qa"})
            ready = ws_timeout.receive_json()
            assert ready["type"] == "session.ready"
            for _ in range(32):
                ws_timeout.send_bytes(frame_bytes)
            timeout_err = ws_timeout.receive_json()
            assert timeout_err["type"] == "error"
        assert len(adapter.active_sessions) == 0
        assert len(adapter.wave_coalescer.streaming_sessions) == 0
        assert fault_client.closed_sessions == 1
        fault_client.stall_append = False

        # 3. Abrupt disconnect cancels queued frames immediately instead of draining dead backlog.
        fault_client.block_dispatch = True
        before_chunks = len(fault_client.appended_chunks)
        with http_client.websocket_connect("/ws/amphionlive") as ws_drop:
            ws_drop.send_json({"type": "session.start", "mode": "qa"})
            ready_drop = ws_drop.receive_json()
            assert ready_drop["type"] == "session.ready"
            ws_drop.send_bytes(frame_bytes)
            assert fault_client.dispatch_started.wait(timeout=5)
            for _ in range(19):
                ws_drop.send_bytes(frame_bytes)
        assert len(adapter.active_sessions) == 0
        assert len(adapter.wave_coalescer.streaming_sessions) == 0
        assert fault_client.dispatch_cancelled.is_set()
        assert len(fault_client.appended_chunks) == before_chunks
        assert fault_client.closed_sessions == 2
        fault_client.block_dispatch = False

        # 4. Subsequent healthy session succeeds with zero residual wedging.
        with http_client.websocket_connect("/ws/amphionlive") as ws_ok:
            ws_ok.send_json({"type": "session.start", "mode": "qa"})
            ready_ok = ws_ok.receive_json()
            assert ready_ok["type"] == "session.ready"
            ws_ok.send_bytes(frame_bytes)
            ws_ok.send_json({"type": "session.end"})
            while ws_ok.receive()["type"] != "websocket.close":
                pass
        assert len(adapter.active_sessions) == 0
        assert fault_client.closed_sessions == 3


@pytest.mark.asyncio
async def test_frame_wave_coalescer_batches_concurrent_sessions_without_leaks() -> None:
    coalescer = FrameWaveCoalescer(coalesce_ms=60_000.0)
    session_ids = ("s0", "s1", "s2", "s3")
    coalescer.register_session("s0")
    assert not await coalescer.enter_wave("s0")
    for session_id in session_ids[1:]:
        coalescer.register_session(session_id)

    for wave_index in range(3):
        pending_entries = [
            asyncio.create_task(coalescer.enter_wave(session_id))
            for session_id in session_ids[:-1]
        ]
        entries_scheduled = asyncio.Event()
        asyncio.get_running_loop().call_soon(entries_scheduled.set)
        await entries_scheduled.wait()
        assert not any(entry.done() for entry in pending_entries), wave_index
        joined = await asyncio.wait_for(
            asyncio.gather(*pending_entries, coalescer.enter_wave(session_ids[-1])),
            timeout=2.0,
        )
        assert joined == [True, True, True, True]
        assert coalescer.in_flight_count == 4
        for session_id in session_ids:
            coalescer.leave_wave()
        assert coalescer.wave_idle.is_set()

    for session_id in session_ids:
        coalescer.unregister_session(session_id)
    assert not coalescer.streaming_sessions
    assert not coalescer.waiting_futures
    assert coalescer.in_flight_count == 0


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
