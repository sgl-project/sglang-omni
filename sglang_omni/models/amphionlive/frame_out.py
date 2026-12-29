# SPDX-License-Identifier: Apache-2.0
"""Publish completed Thinker frames without waiting for acoustic generation."""

from __future__ import annotations

from dataclasses import replace

from sglang_omni.models.amphionlive.config import (
    SPEECH_FRAME_FORMAT,
    TOOL_REJECTION_FORMAT,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    ThinkerFramePayload,
    ToolRejectionPayload,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)


class FrameOutput(SessionHooks):
    """Tag even empty text frames with the turn whose audio they advance."""

    def __init__(self) -> None:
        self.turns: dict[SessionIdentity, int | None] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.turns[session_identity] = None

    def close(self, session_identity: SessionIdentity) -> None:
        self.turns.pop(session_identity, None)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        frame: ThinkerFramePayload | ToolRejectionPayload = payload.data
        if "tool_output_rejected" in frame:
            context.emit(replace(chunk, format=TOOL_REJECTION_FORMAT, payload=frame))
            return payload
        elif (
            not chunk.eos
            and frame["frame_index"] < 0
            and not frame["reply_started"]
            and not frame["reply_finished"]
            and not frame["previous_reply_finished"]
            and not frame["yield_fired"]
            and not frame["tool_calls"]
        ):
            return payload
        else:
            pass
        identity = context.session_identity
        previous = self.turns[identity]
        if previous is not None and (
            frame["yield_fired"]
            or frame["reply_started"]
            or frame["previous_reply_finished"]
        ):
            context.emit(
                TimedChunk(
                    CONTROL,
                    chunk.t_start_ms,
                    0.0,
                    chunk.seq,
                    {"type": INTERRUPT},
                    format=SESSION_CONTROL,
                    turn=previous,
                )
            )
            self.turns[identity] = None
        else:
            pass
        # note (bianyutong): The interrupt fences the old turn, including any later data tagged with it. The yield marker must still reach the client.
        if frame["reply_started"] and not frame["yield_fired"]:
            self.turns[identity] = frame["reply_id"]
        else:
            pass
        context.emit(
            replace(
                chunk,
                format=SPEECH_FRAME_FORMAT,
                turn=self.turns[identity],
                payload=dict(frame, source_seq=chunk.seq),
            )
        )
        return payload


def create_frame_output(model_path: str, *, max_open_sessions: int) -> SessionScheduler:
    return SessionScheduler(FrameOutput(), max_open_sessions=max_open_sessions)
