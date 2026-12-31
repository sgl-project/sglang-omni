# SPDX-License-Identifier: Apache-2.0
"""SGLive gateway bridge integration on CPU fakes."""

from __future__ import annotations

import asyncio

import pytest

from sglang_omni.agent.adapters.sglive_bridge import SGLiveBridge
from sglang_omni.agent.backend import AgentStreamSink
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.mock_backend import MockAgentBackend
from sglang_omni.agent.session import TakeoverOwner
from tests.unit_test.fixtures.agent_fakes import RecordingSGLivePort


class TwoTurnBehavior:
    def __init__(self) -> None:
        self.calls = 0
        self.entered_second = asyncio.Event()
        self.second_release = asyncio.Event()

    async def __call__(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None:
        self.calls += 1
        if self.calls == 1:
            await sink.emit_text("Opening Stickies.", epoch)
            await sink.emit_action(
                "type_text", '{"text": "hello"}', "act1", "c1", epoch
            )
        else:
            self.entered_second.set()
            await self.second_release.wait()
            await sink.emit_action(
                "type_text", '{"text": "stale"}', "act2", "c2", epoch
            )


@pytest.mark.asyncio
async def test_sglive_bridge_delivers_committed_actions_and_cancels_on_takeover():
    behavior = TwoTurnBehavior()
    backend = MockAgentBackend(behavior=behavior)
    coordinator = AsyncAgentCoordinator(backend)
    port = RecordingSGLivePort()
    bridge = SGLiveBridge("sglive_s1", coordinator, port)
    await bridge.start()

    stream_id = await bridge.on_utterance_final("type hello into stickies")
    await coordinator.wait_stream(stream_id)
    await asyncio.wait_for(port.action_received.wait(), timeout=5.0)

    assert port.captions == ["Opening Stickies."]
    assert len(port.actions) == 1
    assert port.actions[0][1] == "type_text" and port.actions[0][2] == {"text": "hello"}

    await bridge.on_screen_observation(
        "obs1", "frame1", "Stickies window open", "AX tree of Stickies"
    )
    snapshot = await coordinator.sessions.get_snapshot("sglive_s1")
    assert (
        snapshot.observation_id == "obs1"
        and snapshot.screen_summary == "Stickies window open"
    )

    await bridge.on_utterance_final("keep typing more notes")
    await asyncio.wait_for(behavior.entered_second.wait(), timeout=5.0)
    await bridge.on_physical_input()
    behavior.second_release.set()
    await asyncio.wait_for(port.interrupted_event.wait(), timeout=5.0)
    for _ in range(5):
        await asyncio.sleep(0)

    state = await coordinator.sessions.get_snapshot("sglive_s1")
    assert state.takeover_owner == TakeoverOwner.HUMAN
    assert len(port.actions) == 1

    await bridge.close()
    assert coordinator.arbiter.active_task_count("sglive_s1") == 0
