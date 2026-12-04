# SPDX-License-Identifier: Apache-2.0
"""Session-local decisions that hold or fence replies during automatic speech."""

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
    group_id: int | None = None
    group_complete: bool | None = None
    reply_turn: int | None = None
    is_duplicate: bool = False
    output_control: OutputControlDecision | None = None


@dataclass
class TentativeSpeechGroup:
    group_id: int
    speech_ids: set[int] = field(default_factory=set)
    pending_speech_ids: set[int] = field(default_factory=set)
    reply_turn: int | None = None
    has_nonempty_final: bool = False
    is_complete: bool = False
    is_queued: bool = False
    latest_speech_id: int = 0


@dataclass
class TentativeBargeInPolicy:
    """Associate exact automatic speech IDs with input groups and reply turns."""

    groups: dict[int, TentativeSpeechGroup] = field(default_factory=dict)
    speech_groups: dict[int, int] = field(default_factory=dict)
    reply_origin_groups: dict[int, int | None] = field(default_factory=dict)
    current_group_id: int | None = None
    latest_speech_id: int = 0
    retired_speech_id: int = 0

    def origin_group(self, reply_turn: int | None) -> int | None:
        if reply_turn is None:
            return None
        else:
            return self.reply_origin_groups.get(reply_turn)

    def speech_started(
        self,
        speech_id: int,
        active_reply_turn: int | None,
        active_reply_origin_group: int | None,
    ) -> BargeInObservation:
        if speech_id <= self.latest_speech_id:
            group_id = self.speech_groups.get(speech_id)
            return BargeInObservation(group_id=group_id, is_duplicate=True)
        else:
            self.latest_speech_id = speech_id
        if self.current_group_id is None:
            group_id = speech_id
            group = TentativeSpeechGroup(group_id=group_id)
            self.groups[group_id] = group
            self.current_group_id = group_id
        else:
            group_id = self.current_group_id
            group = self.groups[group_id]
        group.speech_ids.add(speech_id)
        group.pending_speech_ids.add(speech_id)
        group.latest_speech_id = speech_id
        self.speech_groups[speech_id] = group_id
        decision = None
        if (
            active_reply_turn is not None
            and self.reply_is_older(group_id, active_reply_origin_group)
            and group.reply_turn is None
        ):
            group.reply_turn = active_reply_turn
            command = INTERRUPT if group.has_nonempty_final else YIELD_OUTPUT
            decision = self.control_decision(command, active_reply_turn)
        else:
            pass
        return BargeInObservation(
            group_id=group_id,
            reply_turn=group.reply_turn,
            output_control=decision,
        )

    def transcript_final(
        self,
        speech_id: int,
        text: str,
        active_reply_turn: int | None,
        active_reply_origin_group: int | None,
    ) -> BargeInObservation:
        if speech_id <= self.retired_speech_id:
            return BargeInObservation(is_duplicate=True)
        else:
            pass
        group_id = self.speech_groups.get(speech_id)
        if group_id is None:
            raise RuntimeError(
                f"transcript final has no speech start for ID {speech_id}"
            )
        else:
            group = self.groups[group_id]
        if speech_id not in group.pending_speech_ids:
            return BargeInObservation(
                group_id=group_id,
                group_complete=group.is_complete,
                reply_turn=group.reply_turn,
                is_duplicate=True,
            )
        else:
            group.pending_speech_ids.remove(speech_id)
        decision = None
        if text.strip():
            group.has_nonempty_final = True
            if (
                group.reply_turn is None
                and active_reply_turn is not None
                and self.reply_is_older(group_id, active_reply_origin_group)
            ):
                group.reply_turn = active_reply_turn
            else:
                pass
            if group.reply_turn is not None and active_reply_turn == group.reply_turn:
                decision = self.control_decision(INTERRUPT, group.reply_turn)
            else:
                pass
        else:
            pass
        group.is_complete = not group.pending_speech_ids
        if group.is_complete:
            self.current_group_id = None
        else:
            pass
        if (
            group.is_complete
            and not group.has_nonempty_final
            and group.reply_turn is not None
            and active_reply_turn == group.reply_turn
            and not self.has_pending_speech_for_reply(group.reply_turn)
        ):
            decision = OutputControlDecision(
                command=RESUME_OUTPUT, reply_turn=group.reply_turn
            )
        else:
            pass
        observation = BargeInObservation(
            group_id=group_id,
            group_complete=group.is_complete,
            reply_turn=group.reply_turn,
            output_control=decision,
        )
        if group.is_complete and not group.has_nonempty_final:
            self.retire_group(group_id)
        else:
            pass
        return observation

    def reply_opened(
        self, reply_turn: int, origin_group_id: int | None
    ) -> list[OutputControlDecision]:
        self.reply_origin_groups[reply_turn] = origin_group_id
        newly_bound_groups: list[TentativeSpeechGroup] = []
        retired_groups: list[int] = []
        for group_id, group in tuple(self.groups.items()):
            if group.reply_turn is not None:
                pass
            elif self.reply_is_older(group_id, origin_group_id):
                group.reply_turn = reply_turn
                newly_bound_groups.append(group)
            elif group.is_complete and group.is_queued:
                retired_groups.append(group_id)
            else:
                pass
        decisions: list[OutputControlDecision] = []
        if any(group.has_nonempty_final for group in newly_bound_groups):
            decisions.append(self.control_decision(INTERRUPT, reply_turn))
        elif any(group.pending_speech_ids for group in newly_bound_groups):
            decisions.append(self.control_decision(YIELD_OUTPUT, reply_turn))
        else:
            pass
        for group in newly_bound_groups:
            if group.is_complete and group.is_queued:
                self.retire_group(group.group_id)
            else:
                pass
        for group_id in retired_groups:
            self.retire_group(group_id)
        else:
            pass
        return decisions

    def turn_queued(self, group_id: int) -> None:
        group = self.groups.get(group_id)
        if group is None:
            pass
        else:
            group.is_queued = True
            if group.is_complete and group.reply_turn is not None:
                self.retire_group(group_id)
            else:
                pass

    def reply_finished(self, reply_turn: int) -> None:
        self.reply_origin_groups.pop(reply_turn, None)

    def has_pending_speech_for_reply(self, reply_turn: int) -> bool:
        return any(
            group.reply_turn == reply_turn and group.pending_speech_ids
            for group in self.groups.values()
        )

    def reply_is_older(self, group_id: int, reply_origin_group: int | None) -> bool:
        return reply_origin_group is None or group_id > reply_origin_group

    def control_decision(
        self, command: OutputControlKind, reply_turn: int
    ) -> OutputControlDecision:
        return OutputControlDecision(command=command, reply_turn=reply_turn)

    def retire_group(self, group_id: int) -> None:
        group = self.groups.pop(group_id, None)
        if group is None:
            pass
        else:
            for speech_id in group.speech_ids:
                self.speech_groups.pop(speech_id)
            self.retired_speech_id = max(self.retired_speech_id, group.latest_speech_id)

    def close(self) -> None:
        self.groups.clear()
        self.speech_groups.clear()
        self.reply_origin_groups.clear()
        self.current_group_id = None
