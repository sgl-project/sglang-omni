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


@dataclass
class TentativeBargeInPolicy:
    """Associate exact automatic speech IDs with input groups and reply turns."""

    current_group: TentativeSpeechGroup | None = None
    completed_confirmed_groups: deque[TentativeSpeechGroup] = field(
        default_factory=deque
    )
    latest_started_speech_id: int = 0
    latest_final_speech_id: int = 0

    def speech_started(
        self,
        speech_id: int,
        active_reply_turn: int | None,
        reply_origin_group_id: int | None,
    ) -> BargeInObservation | None:
        if speech_id <= self.latest_started_speech_id:
            return None
        else:
            self.latest_started_speech_id = speech_id
        group = self.current_group
        if group is None:
            group = TentativeSpeechGroup(group_id=speech_id)
            self.current_group = group
        else:
            pass
        group.pending_speech_ids.add(speech_id)
        decision = self.bind_reply(group, active_reply_turn, reply_origin_group_id)
        if decision is None:
            output_control = None
        else:
            assert active_reply_turn is not None
            output_control = OutputControlDecision(
                command=decision, reply_turn=active_reply_turn
            )
        return BargeInObservation(
            group_id=group.group_id,
            reply_turn=group.reply_turn,
            output_control=output_control,
        )

    def transcript_final(
        self,
        speech_id: int,
        text: str,
        active_reply_turn: int | None,
        reply_origin_group_id: int | None,
    ) -> BargeInObservation | None:
        if speech_id <= self.latest_final_speech_id:
            return None
        else:
            group = self.current_group
        if group is None or speech_id not in group.pending_speech_ids:
            raise RuntimeError(
                f"transcript final has no speech start for ID {speech_id}"
            )
        else:
            group.pending_speech_ids.remove(speech_id)
            self.latest_final_speech_id = speech_id
        has_text = bool(text.strip())
        if has_text:
            group.has_nonempty_final = True
        else:
            pass
        decision = self.bind_reply(group, active_reply_turn, reply_origin_group_id)
        if (
            decision is None
            and has_text
            and active_reply_turn is not None
            and group.reply_turn == active_reply_turn
        ):
            decision = INTERRUPT
        else:
            pass
        is_complete = not group.pending_speech_ids
        if is_complete:
            self.current_group = None
            if group.has_nonempty_final:
                self.completed_confirmed_groups.append(group)
            else:
                pass
        else:
            pass
        if (
            is_complete
            and not group.has_nonempty_final
            and group.reply_turn == active_reply_turn
            and active_reply_turn is not None
            and not any(
                confirmed.reply_turn == active_reply_turn
                for confirmed in self.completed_confirmed_groups
            )
        ):
            decision = RESUME_OUTPUT
        else:
            pass
        if decision is None:
            output_control = None
        else:
            assert active_reply_turn is not None
            output_control = OutputControlDecision(
                command=decision, reply_turn=active_reply_turn
            )
        return BargeInObservation(
            group_id=group.group_id,
            reply_turn=group.reply_turn,
            group_complete=is_complete,
            output_control=output_control,
        )

    def reply_opened(
        self, reply_turn: int, origin_group_id: int | None
    ) -> OutputControlDecision | None:
        if origin_group_id is not None:
            while (
                self.completed_confirmed_groups
                and self.completed_confirmed_groups[0].group_id <= origin_group_id
            ):
                self.completed_confirmed_groups.popleft()
            else:
                pass
        else:
            pass
        command: OutputControlKind | None = None
        for group in self.completed_confirmed_groups:
            group_command = self.bind_reply(group, reply_turn, origin_group_id)
            if group_command == INTERRUPT or (
                group_command == YIELD_OUTPUT and command is None
            ):
                command = group_command
            else:
                pass
        if self.current_group is not None:
            group_command = self.bind_reply(
                self.current_group, reply_turn, origin_group_id
            )
            if group_command == INTERRUPT or (
                group_command == YIELD_OUTPUT and command is None
            ):
                command = group_command
            else:
                pass
        else:
            pass
        if command is None:
            return None
        else:
            return OutputControlDecision(command=command, reply_turn=reply_turn)

    def reply_finished(self, reply_turn: int) -> None:
        for group in self.completed_confirmed_groups:
            if group.reply_turn == reply_turn:
                group.reply_turn = None
            else:
                pass
        if self.current_group is not None:
            if self.current_group.reply_turn == reply_turn:
                self.current_group.reply_turn = None
            else:
                pass
        else:
            pass

    def bind_reply(
        self,
        group: TentativeSpeechGroup,
        reply_turn: int | None,
        origin_group_id: int | None,
    ) -> OutputControlKind | None:
        if (
            reply_turn is None
            or not self.reply_is_older(group.group_id, origin_group_id)
            or group.reply_turn == reply_turn
        ):
            return None
        else:
            group.reply_turn = reply_turn
            return INTERRUPT if group.has_nonempty_final else YIELD_OUTPUT

    @staticmethod
    def reply_is_older(group_id: int, reply_origin_group: int | None) -> bool:
        return reply_origin_group is None or group_id > reply_origin_group
