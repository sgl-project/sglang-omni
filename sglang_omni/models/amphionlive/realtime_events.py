# SPDX-License-Identifier: Apache-2.0
"""Convert vocoder frames to realtime response and tool events."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Literal

from sglang_omni.models.amphionlive.frame_payloads import (
    ReplyDoneReason,
    TalkerStepPayload,
    ToolCallPayload,
)
from sglang_omni.proto.session import OutputChunk, SessionIdentity
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
)

NativeTerminal = tuple[ResponseStatus, Literal["stop", "max_output_tokens"]]
NATIVE_TERMINAL_COMPLETED: NativeTerminal = ("completed", "stop")
NATIVE_TERMINAL_CUT: NativeTerminal = ("incomplete", "max_output_tokens")


def native_terminal_for_reason(
    raw_reason: ReplyDoneReason | None,
) -> NativeTerminal:
    """Map a reply end reason to a realtime status and stop reason."""
    if raw_reason in ("cut", "next_reply", "yield", "max_patches", "eos_drain_timeout"):
        return NATIVE_TERMINAL_CUT
    else:
        return NATIVE_TERMINAL_COMPLETED


class AmphionLiveOutputConverter:
    """Convert AmphionLive per-frame OutputChunks into typed realtime OutputEvents."""

    def __init__(self) -> None:
        self.session_identity: SessionIdentity | None = None
        self.response_id: str | None = None
        self.item_id: str | None = None
        self.transcript: str = ""
        self.has_audio: bool = False
        self.response_serial: int = 0
        self.response_call_count: int = 0
        self.unanswered_call_ids: set[str] = set()
        self.tool_output_rejected: bool = False

    def open_response(
        self,
        session_identity: SessionIdentity,
        reply_id: int | None,
    ) -> list[OutputEvent]:
        self.response_call_count = 0
        if reply_id is not None:
            response_suffix = f"r{reply_id}"
        else:
            response_suffix = f"s{self.response_serial}"
        self.response_serial += 1
        self.response_id = (
            f"{session_identity.id}-o{session_identity.open_index}-{response_suffix}"
        )
        self.item_id = f"{self.response_id}-item"
        self.transcript = ""
        self.has_audio = False
        return [ResponseStarted(self.response_id)]

    def close_response(
        self,
        *,
        status: ResponseStatus,
        reason: Literal["stop", "max_output_tokens", "tool_call"],
        final_text: str = "",
    ) -> list[OutputEvent]:
        if self.response_id is None or self.item_id is None:
            return []
        else:
            pass
        resolved_text = final_text if final_text else self.transcript
        events: list[OutputEvent] = [
            TextFinished(self.response_id, self.item_id, resolved_text)
        ]
        if self.has_audio:
            events.append(AudioFinished(self.response_id, self.item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                response_id=self.response_id,
                item_id=self.item_id,
                text=resolved_text,
                has_audio=self.has_audio,
                status=status,
                reason=reason,
            )
        )
        self.response_id = None
        self.item_id = None
        self.transcript = ""
        self.has_audio = False
        return events

    def emit_tool_call_events(
        self,
        session_identity: SessionIdentity,
        tool_call: ToolCallPayload,
    ) -> list[OutputEvent]:
        standalone = self.response_id is None
        events = self.open_response(session_identity, None) if standalone else []
        assert self.response_id is not None
        self.response_call_count += 1
        call_id = f"{self.response_id}-call-{self.response_call_count}"
        self.unanswered_call_ids.add(call_id)
        events.append(
            FunctionCallFinished(
                response_id=self.response_id,
                item_id=f"{call_id}-item",
                output_index=self.response_call_count,
                call_id=call_id,
                name=tool_call["name"],
                arguments=json.dumps(tool_call["arguments"], ensure_ascii=False),
            )
        )
        if standalone:
            events.extend(self.close_response(status="completed", reason="tool_call"))
        else:
            pass
        return events

    def __call__(self, output_chunk: OutputChunk) -> Iterable[OutputEvent]:
        if not isinstance(output_chunk.payload, Mapping):
            raise ValueError("AmphionLive terminal payload must be a mapping")
        elif output_chunk.payload.get("tool_output_rejected"):
            self.tool_output_rejected = True
            return []
        else:
            frame: TalkerStepPayload = output_chunk.payload
        session_identity = output_chunk.session_identity
        if (
            self.session_identity is not None
            and self.session_identity != session_identity
        ):
            self.unanswered_call_ids.clear()
            self.response_id = None
            self.item_id = None
            self.transcript = ""
            self.has_audio = False
        else:
            pass
        self.session_identity = session_identity
        events: list[OutputEvent] = []

        if frame["previous_reply_finished"] and self.response_id is not None:
            previous_status, previous_reason = native_terminal_for_reason(
                frame["previous_reply_done_reason"]
            )
            events.extend(
                self.close_response(
                    status=previous_status,
                    reason=previous_reason,
                    final_text=frame["previous_reply_text"],
                )
            )
        else:
            pass

        if frame["reply_started"]:
            if self.response_id is not None:
                close_status, close_reason = NATIVE_TERMINAL_COMPLETED
                events.extend(
                    self.close_response(
                        status=close_status,
                        reason=close_reason,
                    )
                )
            else:
                pass
            events.extend(self.open_response(session_identity, frame["reply_id"]))
        else:
            pass

        if frame["reply_text_delta"] or frame["pcm_patches"]:
            if self.response_id is None:
                events.extend(self.open_response(session_identity, frame["reply_id"]))
            else:
                pass
            assert self.response_id is not None and self.item_id is not None
            if frame["reply_text_delta"]:
                self.transcript += frame["reply_text_delta"]
                events.append(
                    TextDelta(self.response_id, self.item_id, frame["reply_text_delta"])
                )
            else:
                pass
            for patch_bytes in frame["pcm_patches"]:
                self.has_audio = True
                events.append(AudioDelta(self.response_id, self.item_id, patch_bytes))
        else:
            pass

        for tool_call in frame["tool_calls"]:
            events.extend(self.emit_tool_call_events(session_identity, tool_call))

        if frame["yield_fired"] and self.response_id is not None:
            cut_status, cut_reason = NATIVE_TERMINAL_CUT
            events.extend(
                self.close_response(
                    status=cut_status,
                    reason=cut_reason,
                    final_text=frame["reply_text"],
                )
            )
        elif frame["reply_finished"] and self.response_id is not None:
            done_status, done_reason = native_terminal_for_reason(
                frame["reply_done_reason"]
            )
            events.extend(
                self.close_response(
                    status=done_status,
                    reason=done_reason,
                    final_text=frame["reply_text"],
                )
            )
        else:
            pass

        if output_chunk.eos and self.response_id is not None:
            eos_status, eos_reason = native_terminal_for_reason(
                frame["reply_done_reason"]
            )
            events.extend(
                self.close_response(
                    status=eos_status,
                    reason=eos_reason,
                    final_text=frame["reply_text"],
                )
            )
        else:
            pass
        return events


__all__ = [
    "AmphionLiveOutputConverter",
    "NATIVE_TERMINAL_COMPLETED",
    "NATIVE_TERMINAL_CUT",
    "native_terminal_for_reason",
]
