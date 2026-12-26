# SPDX-License-Identifier: Apache-2.0
"""The text, memory and positions of a LLaVA-OneVision-2.5 streaming session."""

from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import torch

from sglang_omni.models.llava_onevision2_5.constants import engine_input_limit
from sglang_omni.models.llava_onevision2_5.prompt import frame_placeholder
from sglang_omni.models.llava_onevision2_5.rope_positions import (
    RopePositionBuffer,
    RopePositions,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    INVALID_REQUEST_PREFIX,
    FrameGrid,
)

Control = Literal["silence", "response"]
MemoryKind = Literal["question", "answer"]
ARCHIVED_MEMORIES_PER_KIND = 32
# note (Yanchuan): of the context, for the archive and the steps a rebuild replays.
REPLAY_CONTEXT_PERCENT = 50


class TextEncoder(Protocol):
    def __call__(self, text: str) -> list[int]: ...


@dataclass(kw_only=True)
class SessionTurn:
    milliseconds: int
    question: str | None
    frame_grids: list[FrameGrid]
    # note (Yanchuan): kept on CPU so that a rebuild does not encode the frames again.
    embeddings: list[torch.Tensor]


@dataclass(kw_only=True)
class PlannedTurn:
    """One step as it would join the history; the history changes only when it is committed."""

    text: str
    # note (Yanchuan): only what the engine lacks; it appends the sampled control itself, so text has one token more unless the history is rebuilt.
    input_ids: list[int]
    is_rebuilt: bool
    positions: RopePositions
    embeddings: list[torch.Tensor]


def format_memory(kind: MemoryKind, milliseconds: int, content: str) -> str:
    """One question or answer with its time, as it is written into the history."""
    total_seconds, remaining_milliseconds = divmod(milliseconds, 1000)
    total_minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    timestep = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    if remaining_milliseconds:
        timestep += f".{remaining_milliseconds:03d}".rstrip("0")
    else:
        pass
    record = json.dumps({"timestep": timestep, "content": content}, ensure_ascii=False)
    return f"<{kind}_memory>{record}</{kind}_memory>"


def trim_archive(memories: list[str]) -> list[str]:
    """Keep the latest questions and the latest answers, in their original order."""
    remaining_counts = {
        "<question_memory>": ARCHIVED_MEMORIES_PER_KIND,
        "<answer_memory>": ARCHIVED_MEMORIES_PER_KIND,
    }
    kept: list[str] = []
    for memory in reversed(memories):
        tag = memory[: memory.index(">") + 1]
        if remaining_counts[tag] > 0:
            remaining_counts[tag] -= 1
            kept.append(memory)
        else:
            pass
    return kept[::-1]


@dataclass(kw_only=True)
class HistoryTurn:
    """One step of the current history."""

    milliseconds: int
    question_memory: str | None
    frame_grids: list[FrameGrid]
    embeddings: list[torch.Tensor]
    answer_memories: list[str]
    # note (Yanchuan): a rebuild budgets with the count the step first had, leading control included.
    token_count: int = 0
    control: Control | None = None

    @property
    def memories(self) -> list[str]:
        questions = [] if self.question_memory is None else [self.question_memory]
        return questions + self.answer_memories

    @property
    def body(self) -> str:
        """The user message of the step."""
        lines = [] if self.question_memory is None else [self.question_memory]
        seconds = self.milliseconds / 1000
        if self.frame_grids:
            lines += [frame_placeholder(seconds, grid) for grid in self.frame_grids]
        else:
            lines.append(f"<{seconds:.3f} seconds>")
        lines += self.answer_memories
        return "".join(f"{line}\n" for line in lines)

    def appended_text(self, previous_control: Control | None) -> str:
        """The text that follows a history whose last step sampled previous_control."""
        assert previous_control is not None, "a step follows only a committed step"
        return f"<{previous_control}><|im_end|>\n<|im_start|>user\n{self.body}<|im_end|>\n<|im_start|>assistant\n"


@dataclass(frozen=True, kw_only=True)
class WholeHistory:
    """A history that starts with the system prompt, as one tokenized prompt."""

    turns: list[HistoryTurn]
    archive: list[str]
    text: str
    token_ids: list[int]


@dataclass(kw_only=True)
class Draft:
    """What committing the latest planned turn will make of the history."""

    planned: PlannedTurn
    turn: HistoryTurn
    # note (Yanchuan): the earlier steps that a rebuild keeps; the history's own list, not a copy, for a step that only joins it.
    earlier_turns: list[HistoryTurn]
    position_buffer: RopePositionBuffer
    archive: list[str]
    token_count: int
    # note (Yanchuan): of the waiting answers, the ones this step used up, also when it had no room for them.
    answer_count: int


class SessionHistory:
    """The history of one session: append a step, or rebuild from memory when it no longer fits."""

    def __init__(
        self,
        *,
        system_prompt: str,
        context_length: int,
        answer_max_tokens: int,
        encode_text: TextEncoder,
    ) -> None:
        self.system_prompt = system_prompt
        self.context_length = context_length
        # note (Yanchuan): the step samples one control token before any answer, and the answer's prompt ends with that token.
        self.max_token_count = min(
            context_length - 1 - answer_max_tokens,
            engine_input_limit(context_length) - 1,
        )
        self.replay_token_count = context_length * REPLAY_CONTEXT_PERCENT // 100
        self.encode_text = encode_text
        self.turns: list[HistoryTurn] = []
        self.archive: list[str] = []
        self.pending_answer_memories: list[str] = []
        self.token_count = 0
        self.position_buffer = RopePositionBuffer(context_length)
        self.positions = self.position_buffer.empty_history
        self.draft: Draft | None = None

    def opening_text(self, turns: list[HistoryTurn], archive: list[str]) -> str:
        """A whole history: the system prompt, the archive and the given steps."""
        archive_text = "\n".join(archive)
        text = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n<|im_start|>user\n{archive_text}{turns[0].body}<|im_end|>\n<|im_start|>assistant\n"
        for previous_turn, turn in zip(turns, turns[1:]):
            text += turn.appended_text(previous_turn.control)
        return text

    def archive_of(self, turns: list[HistoryTurn]) -> list[str]:
        """The archive once the given turns of the current history have left it."""
        return trim_archive(
            self.archive + [memory for turn in turns for memory in turn.memories]
        )

    def whole_history(
        self, turns: list[HistoryTurn], archive: list[str]
    ) -> WholeHistory:
        text = self.opening_text(turns, archive)
        return WholeHistory(
            turns=turns, archive=archive, text=text, token_ids=self.encode_text(text)
        )

    def rebuild_with(self, turn: HistoryTurn) -> WholeHistory:
        """The history that starts over with a new step; larger than the context allows only when the step is too large without any memory."""
        # note (Yanchuan): the room is measured with every earlier step archived; replaying steps lets the archive reach back to older memories, which may be longer.
        without_replay = self.whole_history([turn], self.archive_of(self.turns))
        replay_room = self.replay_token_count - len(without_replay.token_ids)
        first_replayed = len(self.turns)
        while (
            first_replayed > 0
            and self.turns[first_replayed - 1].token_count <= replay_room
        ):
            first_replayed -= 1
            replay_room -= self.turns[first_replayed].token_count
        if first_replayed < len(self.turns):
            with_replay = self.whole_history(
                self.turns[first_replayed:] + [turn],
                self.archive_of(self.turns[:first_replayed]),
            )
        else:
            with_replay = without_replay
        if len(with_replay.token_ids) <= self.max_token_count:
            return with_replay
        elif len(without_replay.token_ids) <= self.max_token_count:
            # note (Yanchuan): replaying nothing may still fit when the longer memories made the replay too large.
            return without_replay
        else:
            return self.drop_oldest_memories(without_replay)

    def drop_oldest_memories(self, history: WholeHistory) -> WholeHistory:
        """Shorten a history of one step: its archive first, and then the answers that wait to enter the step."""
        [turn] = history.turns
        archive_count = len(history.archive)
        histories = {0: history}

        def history_without(dropped_count: int) -> WholeHistory:
            if dropped_count not in histories:
                dropped_answer_count = max(0, dropped_count - archive_count)
                histories[dropped_count] = self.whole_history(
                    [
                        replace(
                            turn,
                            answer_memories=turn.answer_memories[dropped_answer_count:],
                        )
                    ],
                    history.archive[dropped_count:],
                )
            else:
                pass
            return histories[dropped_count]

        most_dropped = archive_count
        if len(history_without(most_dropped).token_ids) > self.max_token_count:
            most_dropped += len(turn.answer_memories)
        else:
            pass
        # note (Yanchuan): a history that only just fits would be rebuilt again at every step, so it shrinks to what a rebuild may fill, unless the step alone takes more.
        token_limit = min(self.replay_token_count, self.max_token_count)
        if len(history_without(most_dropped).token_ids) > token_limit:
            token_limit = self.max_token_count
        else:
            pass
        shortened = history_without(
            bisect_left(
                range(most_dropped),
                True,
                key=lambda dropped_count: len(history_without(dropped_count).token_ids)
                <= token_limit,
            )
        )
        [kept_turn] = shortened.turns
        if len(kept_turn.answer_memories) < len(turn.answer_memories):
            kept_turn.token_count = len(
                self.encode_text(kept_turn.appended_text(self.turns[-1].control))
            )
        else:
            pass
        return shortened

    def plan_turn(self, turn: SessionTurn) -> PlannedTurn:
        if turn.question is None:
            question_memory = None
        else:
            question_memory = format_memory(
                "question", turn.milliseconds, turn.question
            )
        new_turn = HistoryTurn(
            milliseconds=turn.milliseconds,
            question_memory=question_memory,
            frame_grids=turn.frame_grids,
            embeddings=turn.embeddings,
            answer_memories=list(self.pending_answer_memories),
        )
        if self.turns:
            text = new_turn.appended_text(self.turns[-1].control)
        else:
            text = self.opening_text([new_turn], self.archive)
        text_ids = self.encode_text(text)
        new_turn.token_count = len(text_ids)

        token_count = self.token_count + len(text_ids)
        # note (Yanchuan): a first step that is too large has no memory to give up.
        is_rebuilt = bool(self.turns) and token_count > self.max_token_count
        if is_rebuilt:
            rebuilt = self.rebuild_with(new_turn)
            text = rebuilt.text
            text_ids = rebuilt.token_ids
            token_count = len(text_ids)
            archive = rebuilt.archive
            unsent_turns = rebuilt.turns
            earlier_turns = rebuilt.turns[:-1]
            # note (Yanchuan): answers go on reading the positions of the history they started on.
            position_buffer = RopePositionBuffer(self.context_length)
            earlier_positions = position_buffer.empty_history
        else:
            archive = self.archive
            unsent_turns = [new_turn]
            earlier_turns = self.turns
            position_buffer = self.position_buffer
            earlier_positions = self.positions
        if token_count > self.max_token_count:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the step does not fit the context: without any memory the history has {token_count} tokens, and a context of {self.context_length} tokens has room for {self.max_token_count} besides an answer"
            )
        else:
            pass

        frame_grids = [
            grid for unsent_turn in unsent_turns for grid in unsent_turn.frame_grids
        ]
        if is_rebuilt or not self.turns:
            input_ids = text_ids
        else:
            input_ids = text_ids[1:]
        planned = PlannedTurn(
            text=text,
            input_ids=input_ids,
            is_rebuilt=is_rebuilt,
            positions=position_buffer.append(earlier_positions, text_ids, frame_grids),
            embeddings=[
                tensor
                for unsent_turn in unsent_turns
                for tensor in unsent_turn.embeddings
            ],
        )
        self.draft = Draft(
            planned=planned,
            turn=unsent_turns[-1],
            earlier_turns=earlier_turns,
            position_buffer=position_buffer,
            archive=archive,
            token_count=token_count,
            answer_count=len(new_turn.answer_memories),
        )
        return planned

    def commit_turn(self, planned: PlannedTurn, control: Control) -> None:
        assert (
            self.draft is not None and self.draft.planned is planned
        ), "only the latest planned turn can be committed, and only once"
        self.draft.turn.control = control
        self.turns = self.draft.earlier_turns
        self.turns.append(self.draft.turn)
        self.archive = self.draft.archive
        self.token_count = self.draft.token_count
        self.position_buffer = self.draft.position_buffer
        self.positions = planned.positions
        # note (Yanchuan): answers that finished after the plan wait for the next step.
        self.pending_answer_memories = self.pending_answer_memories[
            self.draft.answer_count :
        ]
        self.draft = None

    def answer_positions(self, control_token_id: int) -> RopePositions:
        """Positions of the committed history and the control it sampled, which is the prompt of an answer."""
        # note (Yanchuan): the text of the next step begins with the same control, so that step writes the same position here again.
        return self.position_buffer.append(self.positions, [control_token_id], [])

    def record_answer(self, milliseconds: int, text: str) -> None:
        """Remember a finished answer for the next step; milliseconds is the time of the step that caused it."""
        answer = text.removeprefix("<response>").removesuffix("<|im_end|>").strip()
        if answer:
            self.pending_answer_memories.append(
                format_memory("answer", milliseconds, answer)
            )
        else:
            pass
