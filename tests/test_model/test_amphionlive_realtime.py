# SPDX-License-Identifier: Apache-2.0
"""Model-level live AmphionLive-1.0 test over /v1/realtime."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile
import uvicorn
import websockets
from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.config import (
    AmphionLive4BPipelineConfig,
    AmphionLive9BPipelineConfig,
    AmphionLive17BPipelineConfig,
    AmphionLivePipelineConfig,
    AmphionLiveWindow,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.models.amphionlive.realtime import create_realtime_deployment
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.serve.openai_api import create_app
from sglang_omni.utils.connection import find_available_port
from tests.unit_test.fixtures.accelerator import require_cuda

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAME_BYTES = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE
MIN_4B_HIDDEN_SIZE = 2560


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


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
@pytest.mark.parametrize(
    "speech", [True, False], ids=["speech-whole", "silence-partial"]
)
def test_live_pipeline_realtime_stream(speech: bool) -> None:
    require_cuda()
    model_dir_env = os.environ.get("AMPHIONLIVE_E2E_MODEL_DIR")
    if not model_dir_env or not Path(model_dir_env).is_dir():
        pytest.skip(
            "Set AMPHIONLIVE_E2E_MODEL_DIR to an exported AmphionLive model dir"
        )
    else:
        pass
    question = (
        REPO_ROOT
        / "benchmarks/duplex/assets/minicpmo_baseline_clips/capital_question.wav"
    )
    reference = REPO_ROOT / "docs/_static/audio/ref_voice.wav"
    reference_audio = {
        "media_type": "audio/wav",
        "data": base64.b64encode(reference.read_bytes()).decode("ascii"),
    }
    if speech:
        wav_path = Path(os.environ.get("AMPHIONLIVE_E2E_WAV_PATH", question))
        input_pcm = load_pcm16_16khz_input(wav_path)
        total_frames = int(os.environ.get("AMPHIONLIVE_E2E_MAX_FRAMES", "136"))
        clipped_pcm = input_pcm[: total_frames * FRAME_BYTES].ljust(
            total_frames * FRAME_BYTES, b"\x00"
        )
    else:
        clipped_pcm = load_pcm16_16khz_input(None) + bytes(FRAME_BYTES // 2)
        total_frames = (len(clipped_pcm) + FRAME_BYTES - 1) // FRAME_BYTES
    assert total_frames > 0

    spec = AmphionLiveSpec.from_model_dir(model_dir_env)
    silent_frames = 0
    pipeline_config: AmphionLivePipelineConfig
    if spec.is_hybrid_backbone:
        pipeline_config = AmphionLive9BPipelineConfig(
            model_path=model_dir_env,
            max_sessions=2,
            idle_pause=False,
        )
        if speech:
            # note (wangzihao): Without a cut, 256 frames plus the reserved decode burst exceed 768 tokens before the question.
            pipeline_config.stage_named("thinker").engine.context_length = 768
            pipeline_config.window = AmphionLiveWindow(
                sliding_window_mode="basic",
                window_high_tokens=128,
                window_low_tokens=64,
            )
            silent_frames = 256
            clipped_pcm = bytes(silent_frames * FRAME_BYTES) + clipped_pcm
            total_frames += silent_frames
        else:
            pass
    elif spec.hidden_size >= MIN_4B_HIDDEN_SIZE:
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

    expected_unit_ids = [f"unit_{index}" for index in range(total_frames)]
    question_units = set(expected_unit_ids[silent_frames:])
    startup_timeout_s = float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "600"))

    async def run_live_check() -> None:
        runner = MultiProcessPipelineRunner(pipeline_config)
        await runner.start(timeout=startup_timeout_s)
        port = find_available_port(host="127.0.0.1")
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
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            )
            server_task = asyncio.create_task(server.serve())
            async with asyncio.timeout(startup_timeout_s):
                while not server.started:
                    if server_task.done():
                        await server_task
                        pytest.fail("Realtime server exited before startup")
                    else:
                        await asyncio.sleep(0.05)

            def fetch_json(url: str) -> dict[str, JsonValue]:
                with urllib.request.urlopen(url, timeout=10) as response:
                    return json.loads(response.read().decode("utf-8"))

            capabilities = await asyncio.to_thread(
                fetch_json, f"http://127.0.0.1:{port}/v1/realtime/capabilities"
            )
            assert capabilities["native_full_duplex"] is True
            assert capabilities["native_unit_ms"] == FRAME_DURATION_MS
            assert capabilities["output_audio_format"]["rate"] == OUTPUT_SAMPLE_RATE_HZ

            realtime_text_parts: list[str] = []
            realtime_audio = bytearray()
            completed_unit_ids: list[str] = []

            def collect_realtime_event(event: dict[str, JsonValue]) -> None:
                assert event["type"] != "error", event
                event_type = event["type"]
                if event_type == "response.output_audio.delta":
                    audio_delta = event["delta"]
                    assert isinstance(audio_delta, str), event
                    if (
                        not silent_frames
                        or event["sglang"]["unit_id"] in question_units
                    ):
                        realtime_audio.extend(base64.b64decode(audio_delta))
                    else:
                        pass
                elif event_type == "response.output_audio_transcript.delta":
                    transcript_delta = event["delta"]
                    assert isinstance(transcript_delta, str), event
                    realtime_text_parts.append(transcript_delta)
                elif event_type == "response.done":
                    response_body = event["response"]
                    assert isinstance(response_body, dict), event
                    status = response_body["status"]
                    details = response_body["status_details"]
                    assert isinstance(details, dict), response_body
                    reason = details["reason"]
                    assert (status, reason) in (
                        ("incomplete", "max_output_tokens"),
                        ("completed", "stop"),
                        ("completed", "tool_call"),
                    ), response_body
                elif event_type == "sglang.unit.done":
                    unit_id = event["unit_id"]
                    assert isinstance(unit_id, str), event
                    completed_unit_ids.append(unit_id)
                else:
                    pass

            async with websockets.connect(
                f"ws://127.0.0.1:{port}/v1/realtime",
                max_size=8 * 1024 * 1024,
            ) as websocket:

                async def receive_event() -> dict[str, JsonValue]:
                    if server_task.done():
                        await server_task
                        pytest.fail("Realtime server exited before session close")
                    else:
                        return json.loads(
                            await asyncio.wait_for(websocket.recv(), timeout=60)
                        )

                created = await receive_event()
                assert created["type"] == "session.created"
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "event_id": "upd-1",
                            "session": {
                                "output_modalities": ["audio"],
                                "sglang": {"reference_audio": reference_audio},
                            },
                        }
                    )
                )
                while True:
                    event = await receive_event()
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
                    if len(frame_slice) < FRAME_BYTES:
                        break
                    else:
                        pass
                    while True:
                        event = await receive_event()
                        collect_realtime_event(event)
                        if event["type"] == "sglang.unit.done":
                            assert completed_unit_ids[-1] == f"unit_{frame_index}"
                            break
                        else:
                            pass

                await websocket.send(
                    json.dumps({"type": "sglang.input_audio.end", "event_id": "end-1"})
                )
                while True:
                    event = await receive_event()
                    collect_realtime_event(event)
                    if event["type"] == "sglang.input_audio.drained":
                        break
                    else:
                        pass
                assert completed_unit_ids == expected_unit_ids
                await websocket.send(
                    json.dumps({"type": "session.close", "event_id": "cls-1"})
                )
                while True:
                    event = await receive_event()
                    collect_realtime_event(event)
                    if event["type"] == "session.closed":
                        break
                    else:
                        pass

            assert completed_unit_ids == expected_unit_ids
            if speech:
                assert "".join(realtime_text_parts).strip()
                assert any(realtime_audio) if silent_frames else len(realtime_audio) > 0
            else:
                pass
        finally:
            if server is not None:
                server.should_exit = True
            else:
                pass
            try:
                if server_task is not None:
                    await asyncio.wait_for(server_task, timeout=30)
                else:
                    pass
            finally:
                await runner.stop()

    asyncio.run(run_live_check())
