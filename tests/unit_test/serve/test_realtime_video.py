# SPDX-License-Identifier: Apache-2.0
"""Video frames keep their own media clock and close with their response."""

import base64
from dataclasses import replace

import pytest

from sglang_omni.serve.realtime.control import Closed
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
    VideoDelta,
    VideoFinished,
)
from sglang_omni.serve.realtime.output_buffer import OutputBuffer
from sglang_omni.serve.realtime.schema import VideoFrameFormat
from sglang_omni.serve.realtime.types import (
    Capabilities,
    OutputBudgetError,
    RuntimeLimits,
)
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.serve.test_realtime_duplex_session import (
    UNIT_BYTES,
    append_audio,
    build_test_client,
    receive_until,
    send_event,
)

FRAME = b"\xff\xd8frame"
FRAME_MS = 40.0


@pytest.mark.parametrize(
    "modalities",
    [("video",), ("audio", "video"), ("text", "audio", "video"), ("audio",)],
)
@pytest.mark.parametrize("frame_format", ["image/jpeg", "image/png"])
def test_video_wire_keeps_the_producer_clock_and_granted_content(
    modalities: tuple[str, ...], frame_format: VideoFrameFormat
) -> None:
    adapter = ScriptedAdapter(
        reply=[
            ResponseStarted("response"),
            TextDelta("response", "item", "hello"),
            VideoDelta("response", "item", FRAME, frame_format, 1000.0, FRAME_MS),
            AudioDelta("response", "item", b"\0\0" * 160, 1000.0, 10.0),
            VideoDelta("response", "item", FRAME, frame_format, 1040.0, FRAME_MS),
            VideoFinished("response", "item"),
            AudioFinished("response", "item"),
            TextFinished("response", "item", "hello"),
            ResponseFinished(
                "response", "item", "hello", True, "completed", "stop", has_video=True
            ),
        ]
    )
    capabilities = Capabilities(
        output_modalities=("text", "audio", "video"),
        max_granted_modalities=3,
        output_video_format=frame_format,
    )
    client = build_test_client(adapter, capabilities=capabilities)
    with client.websocket_connect("/v1/realtime") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        send_event(
            websocket, "session.update", session={"output_modalities": list(modalities)}
        )
        updated = receive_until(websocket, "session.updated")[-1]
        assert updated["session"]["output_modalities"] == list(modalities)
        assert updated["session"]["sglang"]["granted"]["output_video_format"] == {
            "type": frame_format
        }
        append_audio(websocket, b"\0" * UNIT_BYTES, 0)
        events = receive_until(websocket, "response.done")
    frames = [
        event for event in events if event["type"] == "sglang.response.video.delta"
    ]
    assert len(frames) == (2 if "video" in modalities else 0)
    for frame_index, frame in enumerate(frames):
        assert base64.b64decode(frame["delta"]) == FRAME
        assert frame["format"] == frame_format
        assert frame["sglang"]["media_time"] == {
            "t_start_ms": 1000.0 + frame_index * FRAME_MS,
            "duration_ms": FRAME_MS,
        }
        assert frame["sglang"]["unit_id"] == "unit_0"
    audio_deltas = [
        event for event in events if event["type"] == "response.output_audio.delta"
    ]
    if "audio" in modalities:
        assert audio_deltas[0]["sglang"]["media_time"] == {
            "t_start_ms": 1000.0,
            "duration_ms": 10.0,
        }
    else:
        assert not audio_deltas
    content = events[-1]["response"]["output"][0]["content"]
    assert [part["type"] for part in content] == [
        f"output_{modality}"
        for modality in ("text", "audio", "video")
        if modality in modalities
    ]
    assert sum(event["type"] == "sglang.response.video.done" for event in events) == (
        1 if "video" in modalities else 0
    )
    if modalities == ("video",):
        assert not any("output_text" in event["type"] for event in events)
    else:
        pass


def test_audio_delta_without_its_own_clock_takes_the_unit_time() -> None:
    adapter = ScriptedAdapter(
        reply=[
            ResponseStarted("response"),
            AudioDelta("response", "item", b"\0\0" * 160),
            ResponseFinished("response", "item", "", True, "completed", "stop"),
        ]
    )
    capabilities = Capabilities(output_modalities=("audio",))
    client = build_test_client(adapter, capabilities=capabilities)
    with client.websocket_connect("/v1/realtime") as websocket:
        websocket.receive_json()
        send_event(websocket, "session.update", session={})
        append_audio(websocket, b"\0" * UNIT_BYTES, 0)
        events = receive_until(websocket, "response.done")
    audio = next(
        event for event in events if event["type"] == "response.output_audio.delta"
    )
    assert audio["sglang"]["media_time"] == {"t_start_ms": 0.0, "duration_ms": 20.0}
    assert [
        part["type"] for part in events[-1]["response"]["output"][0]["content"]
    ] == ["output_audio"]


def test_audio_deployment_does_not_grant_video() -> None:
    capabilities = Capabilities(
        output_modalities=("text", "audio"), max_granted_modalities=2
    )
    client = build_test_client(ScriptedAdapter(), capabilities=capabilities)
    with client.websocket_connect("/v1/realtime") as websocket:
        websocket.receive_json()
        send_event(
            websocket, "session.update", session={"output_modalities": ["video"]}
        )
        assert (
            receive_until(websocket, "error")[-1]["error"]["code"] == "invalid_request"
        )
        send_event(
            websocket,
            "session.update",
            session={"output_modalities": ["audio", "video"]},
        )
        updated = receive_until(websocket, "session.updated")[-1]
    granted = updated["session"]["sglang"]["granted"]
    assert updated["session"]["output_modalities"] == ["audio"]
    assert granted["rejections"][0]["field"] == "output_modalities"
    assert "output_video_format" not in granted


def test_queued_video_counts_its_base64_bytes_against_the_budget() -> None:
    buffer = OutputBuffer(RuntimeLimits(max_output_bytes=1024))
    buffer.emit(ResponseStarted("response"), None, ("video",))
    buffer.dequeue()
    with pytest.raises(OutputBudgetError):
        buffer.emit(
            VideoDelta("response", "item", FRAME * 100, "image/jpeg", 0.0, FRAME_MS),
            None,
            ("video",),
        )
    assert buffer.queued_bytes == 0


def test_cancellation_drops_only_the_cancelled_response_video() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    for response_id in ("first", "second"):
        buffer.emit(ResponseStarted(response_id), None, ("video",))
        buffer.emit(
            VideoDelta(response_id, response_id, FRAME, "image/jpeg", 0.0, FRAME_MS),
            None,
            ("video",),
        )
    buffer.emit(
        ResponseFinished(
            "first", "first", "", False, "cancelled", "interrupted", has_video=True
        ),
        None,
        ("video",),
    )
    remaining_video = []
    while (envelope := buffer.dequeue()) is not None:
        if isinstance(envelope.event, VideoDelta):
            remaining_video.append(envelope.event.response_id)
        else:
            pass
    assert remaining_video == ["second"]
    assert buffer.queued_bytes == 0


def test_close_finishes_visible_video_and_purges_unsent_frames() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    buffer.emit(ResponseStarted("response"), None, ("video",))
    buffer.before_send(buffer.dequeue())
    frame = VideoDelta("response", "item", FRAME, "image/jpeg", 0.0, FRAME_MS)
    buffer.emit(frame, None, ("video",))
    buffer.before_send(buffer.dequeue())
    buffer.emit(replace(frame, t_start_ms=FRAME_MS), None, ("video",))
    buffer.finish_responses("cancelled", "client_closed")
    buffer.finish_responses("cancelled", "client_closed")
    buffer.enqueue_terminal(Closed("client_closed"))
    events = []
    while (envelope := buffer.dequeue()) is not None:
        events.append(envelope.event)
    assert [type(event) for event in events] == [
        VideoFinished,
        ResponseFinished,
        Closed,
    ]
    assert events[1].has_video


def test_active_response_keeps_video_across_modality_update() -> None:
    buffer = OutputBuffer(RuntimeLimits())
    buffer.emit(ResponseStarted("video_response"), None, ("video",))
    buffer.emit(
        VideoDelta("video_response", "item", FRAME, "image/jpeg", 0.0, FRAME_MS),
        None,
        ("audio",),
    )
    buffer.emit(ResponseStarted("audio_response"), None, ("audio",))
    buffer.emit(
        VideoDelta("audio_response", "item", FRAME, "image/jpeg", FRAME_MS, FRAME_MS),
        None,
        ("audio",),
    )
    frames = []
    while (envelope := buffer.dequeue()) is not None:
        if isinstance(envelope.event, VideoDelta):
            frames.append(envelope.event.response_id)
        else:
            pass
    assert frames == ["video_response"]
