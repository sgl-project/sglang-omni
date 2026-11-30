# SPDX-License-Identifier: Apache-2.0
"""Plugin ports over /v1/realtime: advertised only when a Session declares them, forwarded to the client as they are."""

import asyncio
import base64
from dataclasses import replace

import pytest

from sglang_omni.client.client import Client
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    IMAGE,
    PCM16,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    PluginPort,
)
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.output import (
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.output_buffer import OutputBuffer
from sglang_omni.serve.realtime.session_bridge import capabilities_of
from sglang_omni.serve.realtime.types import Capabilities, RuntimeLimits
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.fixtures.session_client import PORTS
from tests.unit_test.serve.test_realtime_coordinator_adapter import (
    PROCESS_TIMEOUT_S,
    SESSION_CONFIG,
    RecordingSink,
    SessionCoordinator,
    build_request,
    build_unit,
    convert_output,
)
from tests.unit_test.serve.test_realtime_duplex_session import (
    UNIT_BYTES,
    append_audio,
    build_test_client,
    events_of_type,
    open_session,
    receive_until,
    send_event,
)
from tests.unit_test.serve.test_session_bridge import Harness, settle

# A plugin media format and an instant one, as a model package would declare them.
MOTION = PluginPort("motion", "smplx_motion", {"fps": 25})
IMAGE_ASSET = PluginPort(IMAGE, "image_asset")
MOTION_DICT = {"modality": "motion", "format": "smplx_motion", "params": {"fps": 25}}
IMAGE_ASSET_DICT = {"modality": "image", "format": "image_asset", "params": {}}
PLUGIN_PORTS = Capabilities(plugin_output_ports=(MOTION, IMAGE_ASSET))


def motion_output(
    identity: SessionIdentity, t_start_ms: float, turn: int | None
) -> OutputChunk:
    return OutputChunk(
        identity,
        0,
        0,
        "motion",
        t_start_ms,
        80.0,
        b"pose",
        "smplx_motion",
        turn=turn,
    )


def test_only_declared_plugin_ports_are_advertised_beside_the_granted_formats():
    assert capabilities_of(PORTS).plugin_ports() == {}
    pasting = replace(PORTS, plugin_output=(IMAGE_ASSET,))
    assert capabilities_of(pasting).plugin_ports() == {
        "plugin_output_ports": [IMAGE_ASSET_DICT]
    }
    assert (
        capabilities_of(pasting).to_granted_capabilities()
        == capabilities_of(PORTS).to_granted_capabilities()
    )


@pytest.mark.asyncio
async def test_plugin_outputs_are_published_as_they_are_within_their_turn():
    h = Harness(replace(PORTS, plugin_output=(MOTION, IMAGE_ASSET)))
    await h.open()
    h.client.control(TURN_STARTED, turn=1)
    h.client.outputs.put_nowait(motion_output(h.client.identity, 600.0, 1))
    h.client.emit(IMAGE, "image_asset", {"url": "a.png"}, turn=1)
    h.client.control(TURN_DONE, turn=1)
    h.client.emit(IMAGE, "image_asset", {"url": "b.png"})
    await settle()
    assert h.published == [
        ResponseStarted("resp_0"),
        PluginChunk("resp_0", "motion", "smplx_motion", 600.0, 80.0, 1, b"pose"),
        PluginChunk("resp_0", IMAGE, "image_asset", 0, 0, 1, {"url": "a.png"}),
        TextFinished("resp_0", "item_0", ""),
        ResponseFinished("resp_0", "item_0", "", False, "completed", "stop"),
        PluginChunk(None, IMAGE, "image_asset", 0, 0, None, {"url": "b.png"}),
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_plugin_chunk_carries_its_own_turn_s_response_and_opens_none():
    """Avatar frames trail the reply audio, so they arrive after their turn's turn.done and while the next turn is open."""
    h = Harness(replace(PORTS, plugin_output=(MOTION,)))
    await h.open()
    h.client.control(TURN_STARTED, turn=1)
    h.client.control(TURN_DONE, turn=1)
    h.client.outputs.put_nowait(motion_output(h.client.identity, 0, 1))
    h.client.control(TURN_STARTED, turn=2)
    for turn in (1, 3, 2):
        h.client.outputs.put_nowait(motion_output(h.client.identity, 0, turn))
    await settle()
    chunks = [e for e in h.published if isinstance(e, PluginChunk)]
    assert [(c.turn, c.response_id) for c in chunks] == [
        (1, "resp_0"),
        (1, "resp_0"),
        (3, None),
        (2, "resp_1"),
    ]
    assert [e.response_id for e in h.published if isinstance(e, ResponseStarted)] == [
        "resp_0",
        "resp_1",
    ]
    await h.bridge.close()


@pytest.mark.asyncio
async def test_a_cancelled_reply_s_plugin_chunks_that_arrive_after_it_are_dropped():
    """A node the interrupt does not reach keeps publishing the interrupted turn's frames for a while after the reply's cancelled response.done."""
    h = Harness(replace(PORTS, plugin_output=(MOTION,)))
    await h.open()
    h.client.control(TURN_STARTED, turn=1)
    h.client.outputs.put_nowait(motion_output(h.client.identity, 0, 1))
    h.client.control(TURN_INTERRUPTED, turn=1)
    h.client.outputs.put_nowait(motion_output(h.client.identity, 80, 1))
    h.client.outputs.put_nowait(motion_output(h.client.identity, 160, None))
    await settle()
    chunks = [e for e in h.published if isinstance(e, PluginChunk)]
    assert [(c.t_start_ms, c.response_id) for c in chunks] == [
        (0, "resp_0"),
        (160, None),
    ]
    await h.bridge.close()


def test_a_cancelled_response_drops_its_queued_plugin_chunks() -> None:
    """A cancelled response.done drops the reply's plugin chunks still queued for a slow socket and keeps a chunk of no response."""
    buffer = OutputBuffer(RuntimeLimits())
    idle = PluginChunk(None, "motion", "smplx_motion", 0.0, 80.0, None, b"idle")
    cancelled = ResponseFinished(
        "resp_0", "item_0", "", False, "cancelled", "interrupted"
    )
    for event in (
        ResponseStarted("resp_0"),
        PluginChunk("resp_0", "motion", "smplx_motion", 80.0, 80.0, 1, b"pose"),
        idle,
        cancelled,
    ):
        buffer.emit(event, None, ("text", "audio"))
    drained = []
    while (envelope := buffer.dequeue()) is not None:
        drained.append(envelope.event)
    assert drained == [ResponseStarted("resp_0"), idle, cancelled]


def test_declared_plugin_ports_are_advertised_in_events_and_capabilities() -> None:
    client = build_test_client(ScriptedAdapter(), capabilities=PLUGIN_PORTS)
    with client.websocket_connect("/v1/realtime") as websocket:
        created = websocket.receive_json()
        send_event(websocket, "session.update", session={})
        updated = websocket.receive_json()
    capabilities = client.get("/v1/realtime/capabilities").json()
    ports = {"plugin_output_ports": [MOTION_DICT, IMAGE_ASSET_DICT]}
    assert created["session"]["sglang"] == {"granted": None, **ports}
    for advertised in (updated["session"]["sglang"], capabilities):
        assert {key: advertised[key] for key in ports} == ports


def test_a_session_without_plugin_ports_advertises_none() -> None:
    client = build_test_client(ScriptedAdapter())
    with client.websocket_connect("/v1/realtime") as websocket:
        created = websocket.receive_json()
        send_event(websocket, "session.update", session={})
        updated = websocket.receive_json()
    capabilities = client.get("/v1/realtime/capabilities").json()
    assert created["session"]["sglang"] == {"granted": None}
    for advertised in (updated["session"]["sglang"], capabilities):
        assert "plugin_output_ports" not in advertised


def test_plugin_output_chunks_go_out_as_output_chunk_events() -> None:
    adapter = ScriptedAdapter(
        reply=[
            PluginChunk("resp_0", "motion", "smplx_motion", 600.0, 80.0, 1, b"pose"),
            PluginChunk(None, "image", "image_asset", 0.0, 0.0, None, {"url": "a"}),
        ]
    )
    with build_test_client(adapter, capabilities=PLUGIN_PORTS).websocket_connect(
        "/v1/realtime"
    ) as websocket:
        open_session(websocket)
        append_audio(websocket, b"\0" * UNIT_BYTES, 0)
        events = receive_until(websocket, "sglang.unit.done")
    published = events_of_type(events, "sglang.output_chunk")
    assert [
        {
            key: value
            for key, value in event.items()
            if key not in ("event_id", "sglang")
        }
        for event in published
    ] == [
        {
            "type": "sglang.output_chunk",
            "response_id": "resp_0",
            "modality": "motion",
            "format": "smplx_motion",
            "t_start_ms": 600.0,
            "duration_ms": 80.0,
            "turn": 1,
            "payload_b64": base64.b64encode(b"pose").decode(),
        },
        {
            "type": "sglang.output_chunk",
            "response_id": None,
            "modality": "image",
            "format": "image_asset",
            "t_start_ms": 0.0,
            "duration_ms": 0.0,
            "turn": None,
            "payload": {"url": "a"},
        },
    ]
    assert published[0]["sglang"]["unit_id"] == "unit_0"


def plugin_adapter(
    coordinator: SessionCoordinator, ports: tuple[PluginPort, ...]
) -> CoordinatorAdapter:
    return CoordinatorAdapter(
        Client(coordinator),
        request_builder=build_request,
        output_converter=convert_output,
        atomic_consumption=True,
        plugin_output_ports=ports,
    )


@pytest.mark.asyncio
async def test_a_native_duplex_adapter_sends_plugin_chunks_as_they_arrive_and_converts_only_the_reply():
    """A gesture node beside the speech node publishes turnless motion during a unit, after its input_done and under the next input's seq; an empty chunk holds its place on the timeline and an empty eos chunk carries nothing to send."""
    coordinator = SessionCoordinator([])

    def answer(chunk: TimedChunk) -> None:
        coordinator.emit("motion", "smplx_motion", b"pose", input_seq=chunk.seq)
        coordinator.emit("text", None, b"hi", input_seq=chunk.seq)

    coordinator.answer = answer
    sink = RecordingSink()
    adapter = plugin_adapter(coordinator, (MOTION,))
    await adapter.open("sess_1", SESSION_CONFIG, sink)
    unit = build_unit(0)
    await asyncio.wait_for(adapter.process(unit), PROCESS_TIMEOUT_S)
    coordinator.emit("motion", "smplx_motion", b"late", input_seq=0)
    coordinator.emit("motion", "smplx_motion", b"next", input_seq=1)
    coordinator.emit("motion", "smplx_motion", b"", input_seq=1)
    coordinator.outputs.put_nowait(
        OutputChunk(
            coordinator.identity, 0, 1, "motion", 0, 0, b"", "smplx_motion", eos=True
        )
    )
    await asyncio.sleep(0.01)
    await adapter.close()

    def motion(payload: bytes) -> tuple[PluginChunk, None]:
        return PluginChunk(None, "motion", "smplx_motion", 0, 0, None, payload), None

    assert sink.published == [
        motion(b"pose"),
        (TextDelta("resp", "item", "hi"), unit),
        motion(b"late"),
        motion(b"next"),
        motion(b""),
    ]


@pytest.mark.asyncio
async def test_a_plugin_port_of_the_input_s_own_format_leaves_the_unit_s_input_done_alone():
    coordinator = SessionCoordinator([])
    coordinator.auto_done = False

    def answer(chunk: TimedChunk) -> None:
        coordinator.emit("text", None, b"hi", input_seq=chunk.seq)
        coordinator.outputs.put_nowait(
            OutputChunk(
                coordinator.identity,
                0,
                chunk.seq,
                AUDIO,
                0,
                0,
                None,
                PCM16,
                kind="input_done",
            )
        )

    coordinator.answer = answer
    sink = RecordingSink()
    adapter = plugin_adapter(coordinator, (PluginPort(AUDIO, PCM16),))
    await adapter.open("sess_1", SESSION_CONFIG, sink)
    unit = build_unit(0)
    await asyncio.wait_for(adapter.process(unit), PROCESS_TIMEOUT_S)
    await adapter.close()
    assert sink.published == [(TextDelta("resp", "item", "hi"), unit)]
