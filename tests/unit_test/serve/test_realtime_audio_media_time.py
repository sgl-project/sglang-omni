# SPDX-License-Identifier: Apache-2.0
"""An audio delta timed by its producer keeps that time on the wire; one without takes its unit's time."""

from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
)
from sglang_omni.serve.realtime.types import Capabilities
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.serve.test_realtime_duplex_session import (
    UNIT_BYTES,
    append_audio,
    build_test_client,
    receive_until,
    send_event,
)


def test_audio_media_time_is_the_producer_clock_when_it_has_one() -> None:
    adapter = ScriptedAdapter(
        reply=[
            ResponseStarted("response"),
            AudioDelta("response", "item", b"\0\0" * 160, 1000.0, 10.0),
            AudioDelta("response", "item", b"\0\0" * 160),
            ResponseFinished("response", "item", "", True, "completed", "stop"),
        ]
    )
    client = build_test_client(
        adapter, capabilities=Capabilities(output_modalities=("audio",))
    )
    with client.websocket_connect("/v1/realtime") as websocket:
        websocket.receive_json()
        send_event(websocket, "session.update", session={})
        append_audio(websocket, b"\0" * UNIT_BYTES, 0)
        events = receive_until(websocket, "response.done")
    assert [
        event["sglang"]["media_time"]
        for event in events
        if event["type"] == "response.output_audio.delta"
    ] == [
        {"t_start_ms": 1000.0, "duration_ms": 10.0},
        {"t_start_ms": 0.0, "duration_ms": 20.0},
    ]
