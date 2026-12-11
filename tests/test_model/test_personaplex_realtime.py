# SPDX-License-Identifier: Apache-2.0
"""Hold a multi-turn PersonaPlex call through the public realtime endpoint."""

import asyncio
import base64
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from websockets.asyncio.client import ClientConnection, connect

from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.realtime import QUIET_FRAME_RMS
from sglang_omni.serve.realtime.projection import ServerEvent
from sglang_omni.serve.realtime.session_bridge import pcm16_of
from sglang_omni.utils import find_available_port
from sglang_omni.utils.audio import load_audio
from tests.utils import REPO_ROOT, server_log_file, start_server_from_cmd, stop_server

UNIT_BYTES = SAMPLES_PER_FRAME * 2
CALLER_CLIPS = (
    REPO_ROOT / "tests/data/query_to_cars.wav",
    REPO_ROOT / "tests/data/query_to_draw.wav",
)
# note (Zhiyuan Liang): Long enough for the first answer to end before the second question starts.
SILENCE_BETWEEN_TURNS_S = 12
SILENCE_AFTER_CALL_S = 12
# note (Zhiyuan Liang): Units sent ahead of sglang.unit.done, well under the server's input budget.
SEND_AHEAD_UNITS = 25
# note (Zhiyuan Liang): Moshi's audio codes trail its text token, so speech audio lags its transcript.
SPEECH_LAG_UNITS = 3
LISTENING_MARGIN_UNITS = 25


@pytest.fixture(scope="module")
def personaplex_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    model_path = os.environ.get("PERSONAPLEX_MODEL_PATH")
    if model_path is None:
        pytest.skip("set PERSONAPLEX_MODEL_PATH to a local nvidia/personaplex-7b-v1")
    else:
        pass
    assert Path(model_path).is_dir()
    port = find_available_port()
    process = start_server_from_cmd(
        [
            sys.executable,
            "-m",
            "sglang_omni.cli",
            "serve",
            "--model-path",
            model_path,
            "--variant",
            "session",
            "--enable-realtime",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        server_log_file(tmp_path_factory, "personaplex_realtime"),
        port,
    )
    try:
        yield f"ws://127.0.0.1:{port}/v1/realtime"
    finally:
        stop_server(process)


def caller_turns() -> Iterator[bytes]:
    """Two spoken questions at 24 kHz mono PCM16, each followed by the caller's silence."""
    for clip_path, silence_s in zip(
        CALLER_CLIPS, (SILENCE_BETWEEN_TURNS_S, SILENCE_AFTER_CALL_S)
    ):
        speech = load_audio(clip_path.read_bytes(), target_sample_rate=SAMPLE_RATE)
        yield pcm16_of(speech.tobytes()) + bytes(silence_s * SAMPLE_RATE * 2)


async def receive(websocket: ClientConnection) -> ServerEvent:
    event = json.loads(await websocket.recv())
    assert event["type"] not in ("error", "session.closed"), event
    return event


async def run_call(url: str, pcm: bytes) -> list[ServerEvent]:
    events: list[ServerEvent] = []
    async with connect(url, proxy=None, max_size=None) as websocket:
        assert (await receive(websocket))["type"] == "session.created"
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": "configure",
                    "session": {
                        "type": "realtime",
                        "output_modalities": ["audio"],
                        "sglang": {"sampling": {"seed": 47}},
                    },
                }
            )
        )
        while (await receive(websocket))["type"] != "session.updated":
            pass
        acknowledged_unit_count = 0
        for sequence in range(-(-len(pcm) // UNIT_BYTES)):
            while sequence - acknowledged_unit_count >= SEND_AHEAD_UNITS:
                events.append(await receive(websocket))
                if events[-1]["type"] == "sglang.unit.done":
                    acknowledged_unit_count += 1
                else:
                    pass
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": f"audio-{sequence}",
                        "sglang": {"seq": sequence},
                        "audio": base64.b64encode(
                            pcm[sequence * UNIT_BYTES : (sequence + 1) * UNIT_BYTES]
                        ).decode(),
                    }
                )
            )
        await websocket.send(
            json.dumps({"type": "sglang.input_audio.end", "event_id": "end"})
        )
        while not events or events[-1]["type"] != "sglang.input_audio.drained":
            events.append(await receive(websocket))
        await websocket.send(json.dumps({"type": "session.close", "event_id": "close"}))
        while json.loads(await websocket.recv())["type"] != "session.closed":
            pass
        await websocket.wait_closed()
    return events


@pytest.mark.accelerator
@pytest.mark.asyncio
async def test_a_personaplex_call_answers_each_turn_in_its_own_response(
    personaplex_server: str,
) -> None:
    first_turn, second_turn = caller_turns()
    second_question_ms = len(first_turn) * 1000 / (2 * SAMPLE_RATE)
    async with asyncio.timeout(600):
        events = await run_call(personaplex_server, first_turn + second_turn)

    created_ids = [
        event["response"]["id"]
        for event in events
        if event["type"] == "response.created"
    ]
    done_responses = [
        event["response"] for event in events if event["type"] == "response.done"
    ]
    streamed_text = {response_id: "" for response_id in created_ids}
    first_answer_ids: set[str] = set()
    second_answer_ids: set[str] = set()
    # Each audio delta is one unit; a transcript delta belongs to the unit whose audio follows it.
    unit_rms: list[float] = []
    text_units: list[int] = []
    for event in events:
        if event["type"] == "response.output_audio_transcript.delta":
            response_id = event["response_id"]
            streamed_text[response_id] += event["delta"]
            if not event["delta"].strip():
                pass
            elif event["sglang"]["media_time"]["t_start_ms"] < second_question_ms:
                first_answer_ids.add(response_id)
            else:
                second_answer_ids.add(response_id)
            text_units.append(len(unit_rms))
        elif event["type"] == "response.output_audio.delta":
            samples = np.frombuffer(base64.b64decode(event["delta"]), dtype="<i2")
            unit_rms.append(
                float(np.sqrt(np.mean(np.square(samples.astype(np.float32)))))
            )
        else:
            pass
    speech_rms = [
        rms
        for unit_index, rms in enumerate(unit_rms)
        if any(
            0 <= unit_index - text_unit <= SPEECH_LAG_UNITS for text_unit in text_units
        )
    ]
    listening_rms = [
        rms
        for unit_index, rms in enumerate(unit_rms)
        if all(
            abs(unit_index - text_unit) > LISTENING_MARGIN_UNITS
            for text_unit in text_units
        )
    ]
    listening_p99 = (
        float(np.percentile(listening_rms, 99)) if listening_rms else float("nan")
    )
    speech_median = float(np.median(speech_rms)) if speech_rms else float("nan")
    # note (Zhiyuan Liang): Printed before any assertion so a failing run still reports the numbers that set QUIET_FRAME_RMS.
    print(
        f"PersonaPlex output RMS: listening p99 {listening_p99:.1f} over "
        f"{len(listening_rms)} units, speech median {speech_median:.1f} over "
        f"{len(speech_rms)} units, QUIET_FRAME_RMS {QUIET_FRAME_RMS}, "
        f"{len(done_responses)} responses"
    )

    assert len(set(created_ids)) == len(created_ids)
    assert [response["id"] for response in done_responses] == created_ids
    assert any(
        (response["status"], response["status_details"]["reason"])
        == ("completed", "pause")
        for response in done_responses
    ), [response["status_details"] for response in done_responses]
    for response in done_responses:
        transcript = "".join(
            part["transcript"]
            for part in response["output"][0]["content"]
            if part["type"] == "output_audio"
        )
        assert streamed_text[response["id"]] == transcript
    # A greeting, a backchannel or a long pause may add responses to a turn, but no response spans both answers.
    assert first_answer_ids and second_answer_ids, (first_answer_ids, second_answer_ids)
    assert first_answer_ids.isdisjoint(second_answer_ids)
    assert len(speech_rms) >= 10 and len(listening_rms) >= LISTENING_MARGIN_UNITS
    assert listening_p99 < QUIET_FRAME_RMS < speech_median
