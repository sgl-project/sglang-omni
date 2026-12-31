# SPDX-License-Identifier: Apache-2.0
"""Bridge between a SGLive gateway front end and AsyncAgentCoordinator.

The concrete SGLive gateway implements SGLiveOutputPort with its client, speaker,
confirmation card, and desktop/browser executor callbacks.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Protocol

from sglang_omni.agent.backend import OutputEvent, OutputEventKind
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.event import EventKind, Priority
from sglang_omni.agent.transaction import CommitDecision

logger = logging.getLogger(__name__)


class SGLiveOutputPort(Protocol):
    async def on_caption(self, text_delta: str) -> None: ...

    async def on_committed_action(
        self, action_id: str, tool_name: str, arguments: dict[str, object]
    ) -> None: ...

    async def on_confirmation_required(
        self, action_id: str, tool_name: str, arguments_json: str
    ) -> None: ...

    async def on_interrupted(self, reason: str) -> None: ...

    async def on_tool_status(
        self, action_id: str, status: str, detail: str
    ) -> None: ...


class SGLiveBridge:
    """Translates SGLive gateway events to coordinator inputs and back."""

    def __init__(
        self,
        session_id: str,
        coordinator: AsyncAgentCoordinator,
        port: SGLiveOutputPort,
    ) -> None:
        self.session_id = session_id
        self.coordinator = coordinator
        self.port = port
        self.output_queue: asyncio.Queue[OutputEvent] | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self.closed = False

    async def start(self) -> None:
        await self.coordinator.create_session(self.session_id)
        self.output_queue = self.coordinator.subscribe_output(self.session_id)
        self.pump_task = asyncio.create_task(self.run_pump())

    async def run_pump(self) -> None:
        queue = self.output_queue
        if queue is None:
            raise RuntimeError("SGLiveBridge.start must run before run_pump")
        else:
            pass
        while not self.closed:
            output = await queue.get()
            await self.dispatch_output(output)

    async def dispatch_output(self, output: OutputEvent) -> None:
        kind = output.kind
        if kind == OutputEventKind.TEXT_DELTA:
            await self.port.on_caption(output.text)
        elif kind == OutputEventKind.ACTION_COMMITTED:
            try:
                decoded = json.loads(output.arguments_json)
            except json.JSONDecodeError:
                logger.info(
                    f"Skipping non-JSON committed arguments for {output.action_id}"
                )
                return
            if isinstance(decoded, dict):
                arguments: dict[str, object] = {str(k): v for k, v in decoded.items()}
                await self.port.on_committed_action(
                    output.action_id, output.tool_name, arguments
                )
            else:
                pass
        elif kind == OutputEventKind.ACTION_CONFIRMATION_NEEDED:
            await self.port.on_confirmation_required(
                output.action_id, output.tool_name, output.arguments_json
            )
        elif kind == OutputEventKind.INTERRUPTED:
            await self.port.on_interrupted(output.status)
        elif kind in (OutputEventKind.ACTION_WITHDRAWN, OutputEventKind.TOOL_RESULT):
            await self.port.on_tool_status(output.action_id, output.status, output.text)
        else:
            pass

    async def on_speech_partial(self, text: str) -> None:
        await self.coordinator.emit_typed_event(
            self.coordinator.stamped_event(
                self.session_id, EventKind.SPEECH_PARTIAL, Priority.P1, {"text": text}
            )
        )

    async def on_utterance_final(self, text: str) -> str:
        await self.coordinator.emit_typed_event(
            self.coordinator.stamped_event(
                self.session_id, EventKind.SPEECH_ENDED, Priority.P1
            )
        )
        return await self.coordinator.submit_user_input(self.session_id, text)

    async def on_voice_stop(self) -> None:
        await self.coordinator.interrupt(self.session_id, EventKind.USER_STOP)

    async def on_user_steer(self, text: str) -> None:
        await self.coordinator.interrupt(self.session_id, EventKind.USER_STEER, text)

    async def on_physical_input(self) -> None:
        await self.coordinator.interrupt(self.session_id, EventKind.MOUSE_USER_TAKEOVER)

    async def on_screen_observation(
        self,
        observation_id: str,
        frame_id: str,
        summary: str,
        text: str,
    ) -> None:
        await self.coordinator.append_observation(
            self.session_id, observation_id, frame_id, summary, text
        )

    async def on_executor_result(
        self, call_id: str, output: str, is_error: bool = False
    ) -> None:
        await self.coordinator.receive_tool_result(
            self.session_id, call_id, output, is_error
        )

    async def on_user_confirm(self, action_id: str) -> CommitDecision:
        return await self.coordinator.confirm_action(self.session_id, action_id)

    async def close(self) -> None:
        if self.closed:
            return
        else:
            pass
        self.closed = True
        task = self.pump_task
        self.pump_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass
        await self.coordinator.close_session(self.session_id)
        if self.output_queue is not None:
            self.coordinator.unsubscribe_output(self.session_id, self.output_queue)
        else:
            pass
