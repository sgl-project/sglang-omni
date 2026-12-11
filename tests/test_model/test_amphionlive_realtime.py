# SPDX-License-Identifier: Apache-2.0
"""Model-level live AmphionLive-1.0 test over /v1/realtime and /ws/amphionlive."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import os
import socket
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile
import uvicorn
import websockets
from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.amphion_ws import FRAME_BYTES, mount_amphion_ws
from sglang_omni.models.amphionlive.config import (
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.realtime import create_realtime_deployment
from sglang_omni.models.amphionlive.spec import (
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
    AmphionLiveSpec,
)
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.serve.openai_api import create_app
from tests.unit_test.fixtures.accelerator import require_cuda

PATCH_DURATION_MS = 160
PATCH_BYTES_48K = (
    OUTPUT_SAMPLE_RATE_HZ * PATCH_DURATION_MS // 1000 * PCM16_BYTES_PER_SAMPLE
)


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
@pytest.mark.benchmark
@pytest.mark.serial
def test_live_pipeline_dual_protocol_equivalence() -> None:
    require_cuda()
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
