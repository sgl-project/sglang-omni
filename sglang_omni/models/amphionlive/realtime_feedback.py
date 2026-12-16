# SPDX-License-Identifier: Apache-2.0
"""Relay asynchronous speech and synchronize speaking state before each input."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    TALKER_SPEAKING_CONTROL_TYPE,
    TalkerStepPayload,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, SESSION_CONTROL


@dataclass(kw_only=True)
class TalkerSpeakingFeedbackState:
    """Track Stage 2 talker speaking state and emit Stage 1 control updates on transitions."""

    observed_speaking: bool = False
    observed_reply_id: int | None = None
    observed_frame_index: int = 0
    source_sequence: int = -1
    synced_speaking: bool = False
    synced_reply_id: int | None = None
    control_sequence: int = 0

    def observe(self, frame: TalkerStepPayload) -> None:
        if frame["source_seq"] < self.source_sequence:
            return
        else:
            self.source_sequence = frame["source_seq"]
        self.observed_speaking = frame["talker_speaking"]
        self.observed_reply_id = frame["reply_id"]
        self.observed_frame_index = max(self.observed_frame_index, frame["frame_index"])

    def build_pending_control_chunk(self) -> tuple[TimedChunk, bool, int | None] | None:
        speaking_changed = self.observed_speaking != self.synced_speaking
        reply_changed = (
            self.observed_speaking and self.observed_reply_id != self.synced_reply_id
        )
        if not speaking_changed and not reply_changed:
            return None
        else:
            pass
        chunk = TimedChunk(
            modality=CONTROL,
            t_start_ms=float(self.observed_frame_index * FRAME_DURATION_MS),
            duration_ms=0.0,
            seq=self.control_sequence,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": self.observed_speaking,
                "reply_id": self.observed_reply_id,
            },
            format=SESSION_CONTROL,
            eos=False,
        )
        self.control_sequence += 1
        return chunk, self.observed_speaking, self.observed_reply_id


async def sync_talker_speaking_to_thinker(
    client: Client,
    session_identity: SessionIdentity,
    feedback_state: TalkerSpeakingFeedbackState,
) -> None:
    """Forward Stage 2 talker speaking transitions to Stage 1 Thinker before the next frame."""
    pending_control = feedback_state.build_pending_control_chunk()
    if pending_control is None:
        return
    else:
        pass
    control_chunk, speaking, reply_id = pending_control
    await client.control_session(
        session_identity,
        control_chunk,
        should_preempt=False,
    )
    feedback_state.synced_speaking = speaking
    feedback_state.synced_reply_id = reply_id


class SpeechPublisher(Protocol):
    async def __call__(self, output: OutputChunk) -> None: ...


class AmphionLiveControlProxyClient:
    """Proxy Client for CoordinatorAdapter that relays Stage 2 talker_speaking to Stage 1."""

    def __init__(self, client: Client) -> None:
        self.client: Client = client
        self.publish: SpeechPublisher
        self.feedback_by_session: dict[SessionIdentity, TalkerSpeakingFeedbackState] = (
            {}
        )

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
    ) -> SessionIdentity:
        session_identity = await self.client.open_session(
            request, limits=limits, session_id=session_id
        )
        self.feedback_by_session[session_identity] = TalkerSpeakingFeedbackState()
        return session_identity

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        feedback_state = self.feedback_by_session.get(session_identity)
        if feedback_state is not None:
            await sync_talker_speaking_to_thinker(
                self.client, session_identity, feedback_state
            )
        else:
            pass
        return await self.client.append_session(
            session_identity,
            chunk,
            ready_timestamp_ns=ready_timestamp_ns,
            ready_run_id=ready_run_id,
        )

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        feedback_state = self.feedback_by_session.get(session_identity)
        async for output_chunk in self.client.session_outputs(session_identity):
            if (
                output_chunk.kind == "data"
                and output_chunk.format == AMPHIONLIVE_OUTPUT_FORMAT
            ):
                assert feedback_state is not None
                feedback_state.observe(output_chunk.payload)
                # note (bianyutong): Speech arrives after its input unit is done, and the adapter drops outputs of finished units.
                await self.publish(output_chunk)
            else:
                yield output_chunk

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        await self.client.control_session(
            session_identity,
            event,
            stages=stages,
            should_preempt=should_preempt,
        )

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.feedback_by_session.pop(session_identity, None)
        await self.client.close_session(session_identity)

    def health(self) -> dict[str, JsonValue]:
        return self.client.health()


__all__ = [
    "AmphionLiveControlProxyClient",
    "TalkerSpeakingFeedbackState",
    "sync_talker_speaking_to_thinker",
]
