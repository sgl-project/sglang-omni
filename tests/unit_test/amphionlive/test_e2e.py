# SPDX-License-Identifier: Apache-2.0
"""End-to-end pipeline wiring and dual-protocol equivalence tests for AmphionLive-1.0."""

from __future__ import annotations

import asyncio
import base64
import importlib
import io
import json
import os
import socket
import urllib.request
import wave
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import JsonValue
from starlette.testclient import WebSocketTestSession

from sglang_omni.admission import QueueFullError
from sglang_omni.client.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.amphionlive import amphion_ws as amphion_ws_module
from sglang_omni.models.amphionlive.amphion_ws import (
    FRAME_BYTES,
    AmphionLiveWebSocketAdapter,
    FrameWaveCoalescer,
    create_amphion_ws_app,
    mount_amphion_ws,
)
from sglang_omni.models.amphionlive.config import (
    AMPHIONLIVE_ARCHITECTURE,
    TALKER_STAGE,
    THINKER_STAGE,
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLiveFlashTTSPipelineConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.realtime import (
    AMPHIONLIVE_MAX_OUTPUT_BYTES,
    AMPHIONLIVE_MAX_OUTPUT_CHUNKS,
    TALKER_SPEAKING_CONTROL_TYPE,
    AmphionLiveOutputConverter,
    build_session_request,
    create_realtime_deployment,
    decode_reference_wav_to_pcm16,
    native_terminal_for_reason,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
    AmphionLiveSpec,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.output import ResponseFinished, ResponseStarted
from sglang_omni.serve.realtime.schema import AudioReference, JsonObject

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "examples" / "configs"
AMPHIONLIVE_PACKAGE_DIR = REPO_ROOT / "sglang_omni" / "models" / "amphionlive"
PATCH_DURATION_MS = 160
PATCH_BYTES_48K = (
    OUTPUT_SAMPLE_RATE_HZ * PATCH_DURATION_MS // 1000 * PCM16_BYTES_PER_SAMPLE
)


def make_pcm_patch(fill_byte: int) -> bytes:
    return bytes([fill_byte]) * PATCH_BYTES_48K


def scripted_frame_payload(frame_index: int) -> dict[str, object]:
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
                {
                    "name": "search_docs",
                    "arguments": {"query": "amphionlive"},
                    "text": "<tool_call><function=search_docs><parameter=query>amphionlive</parameter></function></tool_call>",
                }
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
        self.appended_chunks: list[TimedChunk] = []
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
        self.appended_chunks.append(chunk)
        output_queue = self.queues[session_identity]
        if chunk.modality == "audio" and chunk.payload:
            frame_index = self.audio_frame_counts[session_identity]
            self.audio_frame_counts[session_identity] = frame_index + 1
            payload = scripted_frame_payload(frame_index)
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


def test_pipeline_config_registry_and_variants() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(AMPHIONLIVE_ARCHITECTURE)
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
        no_graph_config.stage_factory_kwargs("thinker")["enable_prefill_cuda_graph"]
        is False
    )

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
    thinker_kwargs = pipeline_config.stage_factory_kwargs(THINKER_STAGE)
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
    assert config.output_sample_rate_hz == OUTPUT_SAMPLE_RATE_HZ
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
    assert fractions_by_stage[TALKER_STAGE] == pytest.approx(expected_talker_fraction)
    assert round(sum(fractions_by_stage.values()), 6) <= 0.90


def test_library_files_contain_no_hardcoded_private_paths() -> None:
    for module_name in ("config.py", "realtime.py", "amphion_ws.py"):
        source_text = (AMPHIONLIVE_PACKAGE_DIR / module_name).read_text(
            encoding="utf-8"
        )
        assert "/F00120260003" not in source_text
        assert "/Users/" not in source_text


def test_dual_protocol_equivalence_over_shared_client() -> None:
    pipeline_config = AmphionLive9BPipelineConfig(
        model_path="AmphionLive/AmphionLive-1.0-9B",
        max_sessions=4,
    )
    frame_count = 26
    input_pcm = b"\x01\x00" * (FRAME_SAMPLES * frame_count)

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
        assert capabilities["native_unit_ms"] == FRAME_DURATION_MS
        assert capabilities["output_audio_format"]["rate"] == OUTPUT_SAMPLE_RATE_HZ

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
                        if reason == "tool_call":
                            realtime_tool_calls.append(json.loads(transcript))
                        else:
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
            assert ready["input_sample_rate"] == INPUT_SAMPLE_RATE_HZ
            assert ready["output_sample_rate"] == OUTPUT_SAMPLE_RATE_HZ
            assert ready["frame_ms"] == FRAME_DURATION_MS

            # Send arbitrary 1280-byte half-frame packets to verify internal 80 ms re-framing.
            packet_size = FRAME_BYTES // 2
            for offset in range(0, len(input_pcm), packet_size):
                websocket.send_bytes(input_pcm[offset : offset + packet_size])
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
                        amphion_tool_calls.append(
                            {
                                "type": "tool_call",
                                "name": event["name"],
                                "arguments": event["arguments"],
                                "text": event["text"],
                            }
                        )
                    elif event_type == "stats":
                        amphion_stats_events.append(event)
                    else:
                        pass
                else:
                    pass

    assert amphion_client.closed_sessions == 1
    assert (
        amphion_spoken_replies
        == realtime_spoken_replies
        == [
            "Hello world",
            "Sure thing!",
        ]
    )
    assert bytes(amphion_audio_bytes) == bytes(realtime_audio_bytes)
    assert len(amphion_audio_bytes) == 3 * PATCH_BYTES_48K
    assert len(amphion_yield_frames) == len(realtime_yield_reasons) == 1
    assert amphion_yield_frames == [5]
    assert amphion_tool_calls == realtime_tool_calls
    assert len(amphion_stats_events) == 1
    assert amphion_stats_events[0]["frame"] == 25
    expected_control_payloads = [
        {
            "type": TALKER_SPEAKING_CONTROL_TYPE,
            "talker_speaking": True,
            "reply_id": 1,
        },
        {
            "type": TALKER_SPEAKING_CONTROL_TYPE,
            "talker_speaking": False,
            "reply_id": 1,
        },
        {
            "type": TALKER_SPEAKING_CONTROL_TYPE,
            "talker_speaking": True,
            "reply_id": 2,
        },
        {
            "type": TALKER_SPEAKING_CONTROL_TYPE,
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
        stages == [THINKER_STAGE] and not preempt
        for _, stages, preempt in realtime_client.control_events
    )
    assert all(
        stages == [THINKER_STAGE] and not preempt
        for _, stages, preempt in amphion_client.control_events
    )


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
        if chunk.format == AMPHIONLIVE_INSERT_FORMAT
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
            self.append_delay_s = 0.0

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
            self, session_identity: SessionIdentity, chunk: TimedChunk
        ) -> int:
            if self.stall_append:
                self.appended_chunks.append(chunk)
                return chunk.seq
            else:
                if self.append_delay_s > 0.0:
                    await asyncio.sleep(self.append_delay_s)
                else:
                    pass
                return await super().append_session(session_identity, chunk)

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
        fault_client.append_delay_s = 0.05
        before_chunks = len(fault_client.appended_chunks)
        with http_client.websocket_connect("/ws/amphionlive") as ws_drop:
            ws_drop.send_json({"type": "session.start", "mode": "qa"})
            ready_drop = ws_drop.receive_json()
            assert ready_drop["type"] == "session.ready"
            for _ in range(20):
                ws_drop.send_bytes(frame_bytes)
        assert len(adapter.active_sessions) == 0
        assert len(adapter.wave_coalescer.streaming_sessions) == 0
        assert len(fault_client.appended_chunks) - before_chunks < 20
        assert fault_client.closed_sessions == 2
        fault_client.append_delay_s = 0.0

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


def test_frame_wave_coalescer_batches_concurrent_sessions_without_leaks() -> None:
    """Verify FrameWaveCoalescer bypasses N=1 and synchronizes N=4 concurrent waves cleanly."""

    async def exercise_coalescer() -> tuple[bool, list[int]]:
        coalescer = FrameWaveCoalescer(coalesce_ms=25.0)
        coalescer.register_session("s0")
        bypassed_single = not await coalescer.enter_wave("s0")
        coalescer.unregister_session("s0")

        session_ids = ["s0", "s1", "s2", "s3"]
        for sid in session_ids:
            coalescer.register_session(sid)

        wave_sizes: list[int] = []
        active_in_step = 0

        async def run_worker(worker_index: int, sid: str) -> None:
            nonlocal active_in_step
            await asyncio.sleep(worker_index * 0.002)
            for _ in range(3):
                joined = await coalescer.enter_wave(sid)
                assert joined is True
                try:
                    active_in_step += 1
                    await asyncio.sleep(0.01)
                    wave_sizes.append(active_in_step)
                finally:
                    active_in_step -= 1
                    coalescer.leave_wave()

        await asyncio.gather(
            *(run_worker(idx, sid) for idx, sid in enumerate(session_ids))
        )
        for sid in session_ids:
            coalescer.unregister_session(sid)
        assert len(coalescer.streaming_sessions) == 0
        assert len(coalescer.waiting_futures) == 0
        assert coalescer.in_flight_count == 0
        assert coalescer.wave_idle.is_set()
        return bypassed_single, wave_sizes

    bypassed_single, wave_sizes = asyncio.run(exercise_coalescer())
    assert bypassed_single is True
    assert max(wave_sizes) == 4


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
    invalid_payload: bytes | dict[str, object],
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


@pytest.mark.parametrize(
    ("raw_reason", "expected_status", "expected_reason"),
    [
        ("eos", "completed", "stop"),
        ("next_reply", "completed", "stop"),
        ("input_audio_ended", "completed", "stop"),
        ("stop", "completed", "stop"),
        (None, "completed", "stop"),
        ("yield", "incomplete", "max_output_tokens"),
    ],
)
def test_output_converter_maps_terminal_reasons_for_native_oracle(
    raw_reason: str | None,
    expected_status: str,
    expected_reason: str,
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
    terminal_payload["yield_fired"] = raw_reason == "yield"
    terminal_chunk = replace(start_chunk, seq=1, input_seq=1, payload=terminal_payload)
    terminal_events = [
        event
        for event in converter(terminal_chunk)
        if isinstance(event, ResponseFinished)
    ]
    assert len(terminal_events) == 1
    assert terminal_events[0].status == expected_status
    assert terminal_events[0].reason == expected_reason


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
    assert (
        default_deployment.session_limits.max_output_chunks
        == AMPHIONLIVE_MAX_OUTPUT_CHUNKS
    )
    assert (
        default_deployment.session_limits.max_output_bytes
        == AMPHIONLIVE_MAX_OUTPUT_BYTES
    )
    custom_limits = SessionLimits(
        max_output_chunks=256, max_output_bytes=8 * 1024 * 1024
    )
    custom_deployment = create_realtime_deployment(
        client, pipeline_config, session_limits=custom_limits
    )
    assert custom_deployment.session_limits == custom_limits


def load_pcm16_16khz_input(wav_path: Path | None) -> bytes:
    if wav_path is None:
        return b"\x00\x00" * (FRAME_SAMPLES * 25)
    else:
        waveform, sample_rate_hz = soundfile.read(str(wav_path), dtype="float32")
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        else:
            pass
        if sample_rate_hz != INPUT_SAMPLE_RATE_HZ:
            target_length = int(
                round(len(waveform) * INPUT_SAMPLE_RATE_HZ / sample_rate_hz)
            )
            source_positions = np.linspace(0.0, 1.0, len(waveform), endpoint=False)
            target_positions = np.linspace(0.0, 1.0, target_length, endpoint=False)
            waveform = np.interp(target_positions, source_positions, waveform).astype(
                np.float32
            )
        else:
            pass
        clipped = np.clip(waveform, -1.0, 1.0)
        pcm16 = np.round(clipped * (PCM16_AMPLITUDE_SCALE - 1.0)).astype("<i2")
        return pcm16.tobytes()


def allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound_socket:
        bound_socket.bind(("127.0.0.1", 0))
        return int(bound_socket.getsockname()[1])


def all_amphionlive_stages_available() -> bool:
    for submodule_name in ("perception", "thinker", "talker"):
        try:
            importlib.import_module(f"sglang_omni.models.amphionlive.{submodule_name}")
        except ModuleNotFoundError:
            return False
    return True


@pytest.mark.accelerator
def test_live_pipeline_dual_protocol_equivalence() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA accelerator required for live AmphionLive E2E test")
    else:
        pass
    model_dir_env = os.environ.get("AMPHIONLIVE_E2E_MODEL_DIR")
    if not model_dir_env or not Path(model_dir_env).is_dir():
        pytest.skip(
            "Set AMPHIONLIVE_E2E_MODEL_DIR to an exported AmphionLive model dir"
        )
    else:
        pass
    if not all_amphionlive_stages_available():
        pytest.skip(
            "AmphionLive perception, thinker, and talker stages are not all present yet"
        )
    else:
        pass

    wav_env = os.environ.get("AMPHIONLIVE_E2E_WAV_PATH")
    wav_path = Path(wav_env) if wav_env else None
    input_pcm = load_pcm16_16khz_input(wav_path)
    max_frames_env = int(os.environ.get("AMPHIONLIVE_E2E_MAX_FRAMES", "136"))
    total_frames = min(max_frames_env, len(input_pcm) // FRAME_BYTES)
    assert total_frames > 0
    clipped_pcm = input_pcm[: total_frames * FRAME_BYTES]

    spec = AmphionLiveSpec.from_model_dir(model_dir_env)
    pipeline_config: AmphionLivePipelineConfig
    if spec.is_hybrid_backbone:
        pipeline_config = AmphionLive9BPipelineConfig(
            model_path=model_dir_env,
            max_sessions=2,
            idle_pause=False,
        )
    elif spec.hidden_size >= 2560:
        pipeline_config = AmphionLive4BPipelineConfig(
            model_path=model_dir_env,
            max_sessions=2,
            idle_pause=False,
        )
    else:
        pipeline_config = AmphionLive17BPipelineConfig(
            model_path=model_dir_env,
            max_sessions=2,
            idle_pause=False,
        )

    startup_timeout_s = float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "600"))

    async def run_live_check() -> None:
        runner = MultiProcessPipelineRunner(pipeline_config)
        await runner.start(timeout=startup_timeout_s)
        port = allocate_loopback_port()
        server: uvicorn.Server | None = None
        server_task: asyncio.Task[None] | None = None
        try:
            coordinator: Coordinator = runner.coordinator
            client = Client(coordinator)
            app = create_app(
                client,
                model_name="amphionlive-live",
                enable_realtime=True,
                realtime_deployment=create_realtime_deployment(client, pipeline_config),
            )
            mount_amphion_ws(
                app,
                client=client,
                pipeline_config=pipeline_config,
                path="/ws/amphionlive",
            )
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            )
            server_task = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.05)

            def fetch_json(url: str) -> dict[str, JsonValue]:
                with urllib.request.urlopen(url, timeout=10) as response:
                    return json.loads(response.read().decode("utf-8"))

            capabilities = await asyncio.to_thread(
                fetch_json, f"http://127.0.0.1:{port}/v1/realtime/capabilities"
            )
            assert capabilities["interaction"] == "native"
            assert capabilities["native_unit_ms"] == FRAME_DURATION_MS
            assert capabilities["output_audio_format"]["rate"] == OUTPUT_SAMPLE_RATE_HZ

            healthz = await asyncio.to_thread(
                fetch_json, f"http://127.0.0.1:{port}/healthz"
            )
            assert healthz == {"ok": True}

            realtime_text_parts: list[str] = []
            realtime_audio = bytearray()
            realtime_yield_count = 0
            realtime_units_done = 0

            def collect_realtime_event(
                event: dict[str, JsonValue],
                *,
                count_unit_done: bool = True,
            ) -> bool:
                """Accumulate realtime audio/text/yield events; return whether a unit completed."""
                nonlocal realtime_yield_count
                nonlocal realtime_units_done
                assert event["type"] != "error", event
                event_type = event["type"]
                if event_type == "response.output_audio.delta":
                    realtime_audio.extend(base64.b64decode(str(event["delta"])))
                elif event_type == "response.output_audio_transcript.delta":
                    realtime_text_parts.append(str(event["delta"]))
                elif event_type == "response.done":
                    response_body = event["response"]
                    if isinstance(response_body, dict):
                        status = response_body.get("status")
                        details = response_body.get("status_details")
                        reason = (
                            details.get("reason") if isinstance(details, dict) else None
                        )
                        if status == "incomplete" and reason == "max_output_tokens":
                            realtime_yield_count += 1
                        else:
                            assert status == "completed" and reason in (
                                "stop",
                                "tool_call",
                            ), response_body
                    else:
                        pass
                elif event_type == "sglang.unit.done":
                    if count_unit_done:
                        realtime_units_done += 1
                    else:
                        pass
                    return True
                else:
                    pass
                return False

            async with websockets.connect(
                f"ws://127.0.0.1:{port}/v1/realtime",
                max_size=8 * 1024 * 1024,
            ) as websocket:
                created = json.loads(await websocket.recv())
                assert created["type"] == "session.created"
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "event_id": "upd-1",
                            "session": {"output_modalities": ["audio"]},
                        }
                    )
                )
                while True:
                    event = json.loads(await websocket.recv())
                    assert event["type"] != "error", event
                    if event["type"] == "session.updated":
                        break
                    else:
                        pass

                for frame_index in range(total_frames):
                    frame_slice = clipped_pcm[
                        frame_index * FRAME_BYTES : (frame_index + 1) * FRAME_BYTES
                    ]
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "event_id": f"app-{frame_index}",
                                "audio": base64.b64encode(frame_slice).decode("ascii"),
                                "sglang": {
                                    "seq": frame_index,
                                    "t_start_ms": float(
                                        frame_index * FRAME_DURATION_MS
                                    ),
                                },
                            }
                        )
                    )
                    while True:
                        event = json.loads(await websocket.recv())
                        if collect_realtime_event(event):
                            break
                        else:
                            pass

                await websocket.send(
                    json.dumps({"type": "sglang.input_audio.end", "event_id": "end-1"})
                )
                while True:
                    event = json.loads(await websocket.recv())
                    collect_realtime_event(event, count_unit_done=False)
                    if event["type"] == "sglang.input_audio.drained":
                        break
                    else:
                        pass
                await websocket.send(
                    json.dumps({"type": "session.close", "event_id": "cls-1"})
                )
                while True:
                    event = json.loads(await websocket.recv())
                    collect_realtime_event(event, count_unit_done=False)
                    if event["type"] == "session.closed":
                        break
                    else:
                        pass

            assert realtime_units_done == total_frames

            amphion_text_parts: list[str] = []
            amphion_audio = bytearray()
            amphion_yield_count = 0

            async with websockets.connect(
                f"ws://127.0.0.1:{port}/ws/amphionlive",
                max_size=8 * 1024 * 1024,
            ) as websocket:
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.start",
                            "mode": "qa",
                            "voice": "serena",
                        }
                    )
                )
                ready = json.loads(await websocket.recv())
                assert ready["type"] == "session.ready"
                assert ready["output_sample_rate"] == OUTPUT_SAMPLE_RATE_HZ

                async def send_all_frames() -> None:
                    for frame_index in range(total_frames):
                        await websocket.send(
                            clipped_pcm[
                                frame_index
                                * FRAME_BYTES : (frame_index + 1)
                                * FRAME_BYTES
                            ]
                        )
                    await websocket.send(json.dumps({"type": "session.end"}))

                sender_task = asyncio.create_task(send_all_frames())
                try:
                    async for raw_message in websocket:
                        if isinstance(raw_message, bytes):
                            amphion_audio.extend(raw_message)
                        else:
                            event = json.loads(raw_message)
                            assert event["type"] != "error", event
                            if event["type"] == "reply.text":
                                amphion_text_parts.append(event["delta"])
                            elif event["type"] == "yield":
                                amphion_yield_count += 1
                            else:
                                pass
                finally:
                    await sender_task

            realtime_transcript = "".join(realtime_text_parts)
            amphion_transcript = "".join(amphion_text_parts)
            assert realtime_transcript.strip()
            assert amphion_transcript == realtime_transcript
            assert amphion_yield_count == realtime_yield_count
            assert len(realtime_audio) > 0
            assert len(amphion_audio) > 0
            # Stochastic DiT ODE initial noise can shift lead silence trim by up to one 160 ms patch.
            assert abs(len(amphion_audio) - len(realtime_audio)) <= PATCH_BYTES_48K
        finally:
            if server is not None:
                server.should_exit = True
            else:
                pass
            if server_task is not None:
                await server_task
            else:
                pass
            await runner.stop()

    asyncio.run(run_live_check())
