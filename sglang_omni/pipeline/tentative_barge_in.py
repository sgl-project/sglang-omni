# SPDX-License-Identifier: Apache-2.0
"""Session-local decisions that hold or fence replies during automatic speech."""

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from sglang_omni.proto.streams import INTERRUPT, RESUME_OUTPUT, YIELD_OUTPUT

OutputControlKind = Literal["interrupt", "resume_output", "yield_output"]


@dataclass(frozen=True, kw_only=True)
class OutputControlDecision:
    command: OutputControlKind
    reply_turn: int


@dataclass(frozen=True, kw_only=True)
class BargeInObservation:
    group_id: int
    reply_turn: int | None
    group_complete: bool | None = None
    output_control: OutputControlDecision | None = None


@dataclass
class TentativeSpeechGroup:
    group_id: int
    pending_speech_ids: set[int] = field(default_factory=set)
    reply_turn: int | None = None
    has_nonempty_final: bool = False
    is_queued: bool = False
    interruption_handled: bool = False


@dataclass
class TentativeBargeInPolicy:
    """Associate exact automatic speech IDs with input groups and reply turns."""

    groups: deque[TentativeSpeechGroup] = field(default_factory=deque)
    latest_started_speech_id: int = 0
    latest_final_speech_id: int = 0
    active_reply_turn: int | None = None
    active_reply_origin_group_id: int | None = None

    def speech_started(
        self,
        speech_id: int,
        active_reply_turn: int | None,
    ) -> BargeInObservation | None:
        if speech_id <= self.latest_started_speech_id:
            return None
        else:
            self.latest_started_speech_id = speech_id
        group = next(
            (group for group in reversed(self.groups) if group.pending_speech_ids),
            None,
        )
        if group is None:
            group = TentativeSpeechGroup(group_id=speech_id)
            self.groups.append(group)
        else:
            pass
        group.pending_speech_ids.add(speech_id)
        decision = None
        if (
            active_reply_turn is not None
            and group.reply_turn is None
            and not group.interruption_handled
            and self.reply_is_older(
                group.group_id,
                (
                    self.active_reply_origin_group_id
                    if self.active_reply_turn == active_reply_turn
                    else None
                ),
            )
        ):
            group.reply_turn = active_reply_turn
            command = INTERRUPT if group.has_nonempty_final else YIELD_OUTPUT
            decision = OutputControlDecision(
                command=command, reply_turn=active_reply_turn
            )
        else:
            pass
        return BargeInObservation(
            group_id=group.group_id,
            reply_turn=group.reply_turn,
            output_control=decision,
        )

    def transcript_final(
        self,
        speech_id: int,
        text: str,
        active_reply_turn: int | None,
    ) -> BargeInObservation | None:
        if speech_id <= self.latest_final_speech_id:
            return None
        else:
            group = next(
                (
                    group
                    for group in self.groups
                    if speech_id in group.pending_speech_ids
                ),
                None,
            )
        if group is None:
            raise RuntimeError(
                f"transcript final has no speech start for ID {speech_id}"
            )
        else:
            group.pending_speech_ids.remove(speech_id)
            self.latest_final_speech_id = speech_id
        decision = None
        if text.strip():
            group.has_nonempty_final = True
            if (
                group.reply_turn is None
                and active_reply_turn is not None
                and not group.interruption_handled
                and self.reply_is_older(
                    group.group_id,
                    (
                        self.active_reply_origin_group_id
                        if self.active_reply_turn == active_reply_turn
                        else None
                    ),
                )
            ):
                group.reply_turn = active_reply_turn
            else:
                pass
            if group.reply_turn == active_reply_turn and active_reply_turn is not None:
                decision = OutputControlDecision(
                    command=INTERRUPT, reply_turn=active_reply_turn
                )
            else:
                pass
        else:
            pass
        is_complete = not group.pending_speech_ids
        if (
            is_complete
            and not group.has_nonempty_final
            and group.reply_turn == active_reply_turn
            and active_reply_turn is not None
            and not any(
                other.reply_turn == active_reply_turn and other.pending_speech_ids
                for other in self.groups
            )
        ):
            decision = OutputControlDecision(
                command=RESUME_OUTPUT, reply_turn=active_reply_turn
            )
        else:
            pass
        observation = BargeInObservation(
            group_id=group.group_id,
            reply_turn=group.reply_turn,
            group_complete=is_complete,
            output_control=decision,
        )
        if is_complete and not group.has_nonempty_final:
            self.groups.remove(group)
        elif is_complete and group.is_queued and group.interruption_handled:
            self.groups.remove(group)
        else:
            pass
        return observation

    def reply_opened(
        self, reply_turn: int, origin_group_id: int | None
    ) -> OutputControlDecision | None:
        self.active_reply_turn = reply_turn
        self.active_reply_origin_group_id = origin_group_id
        command: OutputControlKind | None = None
        retired_groups: list[TentativeSpeechGroup] = []
        for group in self.groups:
            if (
                self.reply_is_older(group.group_id, origin_group_id)
                and group.reply_turn != reply_turn
                and not group.interruption_handled
                and (group.pending_speech_ids or group.has_nonempty_final)
            ):
                group.reply_turn = reply_turn
                if group.has_nonempty_final:
                    command = INTERRUPT
                elif command is None:
                    command = YIELD_OUTPUT
                else:
                    pass
            elif group.is_queued and not self.reply_is_older(
                group.group_id, origin_group_id
            ):
                retired_groups.append(group)
            else:
                pass
        for group in retired_groups:
            self.groups.remove(group)
        else:
            pass
        if command is None:
            return None
        else:
            return OutputControlDecision(command=command, reply_turn=reply_turn)

    def turn_queued(self, group_id: int) -> None:
        group = next(
            (group for group in self.groups if group.group_id == group_id), None
        )
        if group is None:
            pass
        else:
            group.is_queued = True
            if not group.pending_speech_ids and group.interruption_handled:
                self.groups.remove(group)
            else:
                pass

    def reply_finished(self, reply_turn: int, *, interrupted: bool = False) -> None:
        if self.active_reply_turn == reply_turn:
            self.active_reply_turn = None
            self.active_reply_origin_group_id = None
        else:
            pass
        for group in self.groups:
            if group.reply_turn == reply_turn:
                group.reply_turn = None
                group.interruption_handled = interrupted
            else:
                pass
        else:
            pass

    @staticmethod
    def reply_is_older(group_id: int, reply_origin_group: int | None) -> bool:
        return reply_origin_group is None or group_id > reply_origin_group
