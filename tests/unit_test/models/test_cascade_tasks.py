# SPDX-License-Identifier: Apache-2.0
"""A task beside the conversation: the dialog's side of it, and the link to the computer that runs it."""

import asyncio
import base64
import json
import os
import socket
import ssl
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.streaming_cascade import dialog, generators, task_link
from sglang_omni.models.streaming_cascade.base import (
    control_chunk,
    early_transcript_chunk,
    messages_of,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.generators import (
    ChatChoice,
    ChatDelta,
    FunctionDelta,
    ToolCallDelta,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    MESSAGES,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    REPLY_SCREEN,
    SPEECH_ID,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TASK_CALL,
    TASK_NEWS,
    TENTATIVE_BARGE_IN_GROUP_COMPLETE,
    TENTATIVE_BARGE_IN_GROUP_ID,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT,
    TOOL_CALL,
    TRUNCATE,
    TURN_DONE,
    control_type,
)
from sglang_omni.proto.tools import (
    ToolCall,
    is_partial_call,
    tool_call_chunk,
    tool_calls_of,
)
from tests.unit_test.fixtures.cascade_backends import task_tls
from tests.unit_test.fixtures.cascade_fakes import build, drain

START = ToolCall(id="t1", name="start_task", arguments={"task": "make notes"})
ANSWER = ToolCall(id="a1", name="answer_task", arguments={})
STOP = ToolCall(id="s1", name="stop_task", arguments={})
DONE = {"type": "end", "id": "t1", "state": "waiting", "text": "Five notes are made"}
STOPPED = {"type": "end", "id": "t1", "state": "stopped", "text": "two of five done"}


def say(text: str, call_id: str = "say") -> ToolCall:
    return ToolCall(id=call_id, name="tts_start", arguments={"text": text})


def news(message: dict) -> TimedChunk:
    return TimedChunk(TEXT, 0, 0, 0, message, format=TASK_NEWS)


class Talk:
    """A conversation told step by step; each step gives what the dialog sent since."""

    def __init__(self, **options: object) -> None:
        self.dialog = build(
            {
                "kind": "dialog",
                "speech_tool": "tts_start",
                "start_task_tool": "start_task",
                "stop_task_tool": "stop_task",
                "answer_task_tool": "answer_task",
                **options,
            }
        )
        self.outputs: list[TimedChunk] = []
        self.dialog.emit = self.outputs.append

    def take(self, chunk: TimedChunk) -> "Talk":
        self.outputs.clear()
        self.dialog.handle(chunk)
        self.dialog.respond_to_waiting()
        return self

    def user(self, text: str) -> "Talk":
        return self.take(transcript_chunk(text, True))

    def model(self, *calls: ToolCall) -> "Talk":
        """The model answers the last prompt; what it says is spoken to its end."""
        # The scripted bridge replies refer to task IDs by name.
        with patch.object(dialog, "uuid4", return_value=calls[0].id):
            self.take(tool_call_chunk(list(calls), self.dialog.reply_turn))
        if self.dialog.speech is not None:
            sent = list(self.outputs)
            self.take(control_chunk(TURN_DONE, turn=self.dialog.reply_turn))
            self.outputs[:0] = sent
        else:
            pass
        return self

    @property
    def sent(self) -> list[dict]:
        return [chunk.payload for chunk in self.outputs if chunk.format == TASK_CALL]

    @property
    def spoken(self) -> list[str]:
        return [
            tool_calls_of(chunk)[0].arguments["text"]
            for chunk in self.outputs
            if chunk.format == TOOL_CALL
        ]

    @property
    def prompt(self) -> str | None:
        """The last message of the prompt the model got, if it got one."""
        prompts = [chunk for chunk in self.outputs if chunk.format == MESSAGES]
        return messages_of(prompts[-1])[-1].content if prompts else None

    @property
    def withheld(self) -> list[str]:
        prompts = [chunk for chunk in self.outputs if chunk.format == MESSAGES]
        return prompts[-1].payload.get("without_tools", [])


def working(**options: object) -> Talk:
    """A conversation whose task runs, and the model has said so."""
    talk = Talk(**options)
    talk.user("hi there").model(say("hello"))
    talk.user("make notes as we said").model(START)
    return talk.model(say("on it"))


def test_a_task_starts_with_what_was_said_and_only_one_runs():
    talk = Talk()
    assert talk.user("hi there").withheld == ["stop_task", "answer_task"]
    talk.model(say("hello")).user("make notes as we said")
    talk.model(START, ToolCall(id="t2", name="start_task", arguments={"task": "more"}))
    assert [(m["type"], m["id"], m["task"]) for m in talk.sent] == [
        ("start", "t1", "make notes")
    ]
    assert [(line["role"], line["text"]) for line in talk.sent[0]["chat"]] == [
        ("user", "hi there"),
        ("assistant", "hello"),
        ("user", "make notes as we said"),
    ]
    assert talk.withheld == ["start_task", "stop_task", "answer_task"]


def test_the_working_before_a_speech_is_neither_spoken_nor_told_to_the_task():
    talk = Talk().user("what do 3 at 12 cost")
    arguments = '{"working": "3 * 12 = 36, \\"text\\": no", "text": "It is 36."}'
    for piece in (arguments[:30], arguments[30:]):
        call = ToolCall(id="say", name="tts_start", arguments=piece)
        talk.take(tool_call_chunk([call], talk.dialog.reply_turn, is_partial=True))
    assert [
        (is_partial_call(chunk), tool_calls_of(chunk)[0].arguments)
        for chunk in talk.outputs
        if chunk.format == TOOL_CALL
    ] == [(True, {"text": "It is 36."}), (False, {"text": "It is 36."})]
    whole = say("It is 36.").model_copy(update={"arguments": json.loads(arguments)})
    assert not talk.model(whole).spoken
    talk.user("make a note of it").model(START)
    assert [line["text"] for line in talk.sent[0]["chat"]] == [
        "what do 3 at 12 cost",
        "It is 36.",
        "make a note of it",
    ]


def test_a_task_question_waits_for_the_rest_of_the_spoken_call() -> None:
    """A task question displaced a pending screen and its own speech was lost."""
    talk = working().user("Please wait")
    turn = talk.dialog.reply_turn
    piece = ToolCall(id="reply", name="tts_start", arguments='{"text":"Sure."')
    talk.take(tool_call_chunk([piece], turn, is_partial=True))
    talk.take(control_chunk(TURN_DONE, turn=turn))
    talk.take(news({"type": "ask", "id": "t1", "text": "Which city?"}))
    assert talk.prompt is None
    whole = ToolCall(
        id="reply", name="tts_start", arguments={"text": "Sure.", "screen": "Notes"}
    )
    talk.take(tool_call_chunk([whole], turn))
    assert [
        chunk.payload["text"]
        for chunk in talk.outputs
        if control_type(chunk) == REPLY_SCREEN
    ] == ["Notes"]
    assert "Which city?" in talk.prompt
    assert talk.model(say("Which city?")).spoken == ["Which city?"]


def test_the_users_words_go_to_the_task_and_answer_its_question_once_asked():
    talk = working()
    assert talk.user("in English please").sent == [
        {"type": "say", "id": "t1", "text": "in English please"}
    ]
    assert talk.withheld == ["start_task", "answer_task"]
    assert "call stop_task instead of speaking" in talk.prompt
    question = {"type": "ask", "id": "t1", "text": "Which city?", "options": ["A", "B"]}
    assert talk.take(news(question)).prompt is None
    talk.model(say("sure"))
    assert "Which city? A / B" in talk.prompt and "stop_task" in talk.withheld
    talk.model(say("which city, A or B?"))
    assert talk.user("B").sent == []
    assert talk.withheld == ["start_task"]
    assert talk.model(ANSWER).sent == [{"type": "answer", "id": "t1", "text": "B"}]
    assert talk.prompt is None


def asking() -> Talk:
    question = news({"type": "ask", "id": "t1", "text": "Which city?"})
    return working().take(question).model(say("Which city?"))


def test_decide_what_the_user_meant_before_speaking():
    question = news(
        {"type": "ask", "id": "t1", "question": "q7", "text": "去哪个城市？"}
    )
    talk = working(classify_task_replies=True).take(question).model(say("去哪个城市？"))
    talk.user("用英文写")
    assert "tts_start" in talk.withheld
    talk.model(say("好的"))
    assert not talk.spoken and talk.prompt is not None
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": ["用英文写"]}}
        )
    )
    assert talk.sent == [
        {"type": "supplement", "id": "t1", "question": "q7", "text": "用英文写"}
    ]
    talk.model(say("好"))
    talk.user("等一下，我接个电话").model(
        ANSWER.model_copy(update={"arguments": {"kind": "wait"}})
    )
    assert not talk.sent and "answer_task" in talk.withheld
    talk.model(say("好"))
    talk.user("苏州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["苏州"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q7", "text": "苏州"}
    ]


def test_small_talk_keeps_the_question_open_and_only_user_words_can_answer():
    talk = asking()
    for text in ("wait, I'm on the phone", "how far along are you?"):
        assert talk.user(text).sent == []
        assert "Which city?" in talk.prompt
        assert talk.model(say("sure")).sent == []
        assert talk.prompt is None
    assert talk.user("杭州").sent == []
    invented = ANSWER.model_copy(update={"arguments": {"text": "Shanghai"}})
    assert talk.model(invented, ANSWER).sent == [
        {"type": "answer", "id": "t1", "text": "杭州"}
    ]


@pytest.mark.parametrize("calls", [(STOP,), (ANSWER, STOP), (STOP, ANSWER)])
def test_stop_never_submits_an_answer(calls):
    talk = asking().user("停")
    assert talk.sent == []
    assert talk.model(*calls).sent == [{"type": "stop", "id": "t1"}]


@pytest.mark.parametrize("end", [DONE, STOPPED])
def test_ending_a_task_cannot_enable_a_new_start_in_its_pending_reply(end):
    """The task could end while the model was deciding what an answer meant."""
    question = news({"type": "ask", "id": "t1", "text": "Delete it?"})
    talk = working(classify_task_replies=True).take(question).model(say("Delete it?"))
    assert "start_task" in talk.user("Delete it").withheld
    talk.take(news(end))
    assert not talk.model(START, say("I heard you.")).sent
    assert "start_task" in talk.withheld
    talk.model(say("The task ended."))
    assert "start_task" not in talk.user("Make a new list").withheld


@pytest.mark.parametrize("order", ["stop", "answer_first", "stop_first", "direct"])
def test_stop_during_a_question_never_sends_an_answer(order):
    """The model could submit a city and cancel the task in the same reply."""
    question = news({"type": "ask", "id": "t1", "text": "Which city?"})
    talk = working(classify_task_replies=True).take(question).model(say("Which city?"))
    talk.user("停")
    assert set(talk.withheld) == {"start_task", "stop_task", "tts_start"}
    stop = ANSWER.model_copy(update={"id": "a2", "arguments": {"kind": "stop"}})
    answer = ANSWER.model_copy(update={"arguments": {"kind": "answer"}})
    calls = {
        "stop": (stop,),
        "answer_first": (answer, stop),
        "stop_first": (stop, answer),
        "direct": (STOP,),
    }
    talk.model(*calls[order])
    assert talk.sent == [{"type": "stop", "id": "t1"}]
    assert talk.spoken == [] and talk.prompt is None
    assert talk.take(news(STOPPED)).prompt is not None


def test_stop_outside_a_question_still_uses_the_stop_tool():
    talk = working(classify_task_replies=True).user("停")
    assert "stop_task" not in talk.withheld and not talk.sent
    assert talk.model(STOP).sent == [{"type": "stop", "id": "t1"}]


def test_no_first_task_bypass_for_recall_stop_or_changes():
    talk = working(classify_task_replies=True).user("第一项进展怎么样？")
    assert not talk.sent
    talk.model(ANSWER.model_copy(update={"arguments": {"kind": "wait"}}))
    talk.model(say("我还没收到结果。"))
    talk.user("只保留两列。")
    assert not talk.sent
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": ["只保留两列。"]}}
        )
    )
    assert talk.sent == [{"type": "say", "id": "t1", "text": "只保留两列。"}]


@pytest.mark.parametrize(
    "text,parts,expected",
    [
        ("第一项有几行", ["第一项有几行"], ("", "")),
        (
            "甲表结果怎么样，乙表只保留两列",
            ["甲表结果怎么样，乙表只保留两列"],
            ("", ""),
        ),
        (
            "第一项有几行，乙表只保留两列。",
            ["乙表只保留两列。"],
            ("乙表只保留两列。", "第一项有几行"),
        ),
        ("第一项有几行乙表只保留两列。", ["乙表只保留两列。"], ("", "")),
        ("第一项有几行，不要覆盖原表，只留两列", ["只留两列"], ("", "")),
        (
            "第二项不要覆盖原表，只留两列",
            ["第二项不要覆盖原表，只留两列"],
            ("第二项不要覆盖原表，只留两列", ""),
        ),
    ],
)
def test_recall_without_question_mark(text, parts, expected):
    assert dialog.selected_task_words(text, parts) == expected


@pytest.mark.parametrize(
    "words",
    [
        "甲表有几行就保留几行。",
        "销售表有几行就保留几行。",
        "上一份报告的结论是什么就写什么。",
        "甲表有多少行 就保留多少行，不要改原件。",
    ],
)
def test_a_complete_conditional_instruction_reaches_the_running_task(words):
    talk = with_earlier_result().user(words)
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [words]}}
        )
    )
    assert talk.sent == [{"type": "say", "id": "t1", "text": words}]


@pytest.mark.parametrize(
    "words",
    [
        "甲表有几行",
        "甲表有几行就",
        "甲表有几行就保留几行？",
        "甲表有几行？就保留几行。",
        "甲表有几行就说一下",
        "第一项有几行乙表只保留两列。",
        "上一份报告的结论是什么",
        "第一项有几行就保留几行第一项呢",
    ],
)
def test_a_question_is_not_a_conditional_instruction(words):
    assert dialog.selected_task_words(words, [words]) == ("", "")


def test_a_conditional_update_keeps_the_whole_instruction():
    words = "甲表有几行就保留几行。"
    text = "第一项结果呢？" + words
    assert dialog.selected_task_words(text, [words]) == (words, "第一项结果呢？")
    assert dialog.selected_task_words(text, ["就保留几行。"]) == ("", "")
    assert dialog.selected_task_words(words + "不要改原件。", [words]) == ("", "")


def test_recall_after_a_spoken_aside_keeps_the_update_and_all_conditions():
    change = "第二项只保留前两列"
    aside = "对了，第一项有多少行？"
    assert dialog.selected_task_words(change + "。" + aside, [change]) == (
        change,
        aside,
    )
    assert dialog.selected_task_words(
        change + "，不要覆盖原表，" + aside, [change]
    ) == (
        "",
        "",
    )
    assert dialog.selected_task_words(
        change + "。对了，不要覆盖原表，第一项有多少行？", [change]
    ) == ("", "")


@pytest.mark.parametrize("words", ["再加一条，买牛奶。", "第二项只保留前两列。"])
def test_a_spoken_acknowledgment_cannot_replace_the_first_task_update(words):
    talk = working(classify_task_replies=True).user(words)
    assert "tts_start" in talk.withheld and "answer_task" not in talk.withheld
    talk.model(say("好，已经加上了。"))
    assert not talk.sent and not talk.spoken and talk.prompt
    assert "answer_task" not in talk.withheld and "tts_start" in talk.withheld
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [words]}}
        )
    )
    assert talk.sent == [{"type": "say", "id": "t1", "text": words}]


def test_a_rejected_update_cannot_be_confirmed_in_the_same_completion():
    talk = with_earlier_result().user("只保留两列，不要覆盖原表，第一项呢？")
    call = ANSWER.model_copy(
        update={"arguments": {"kind": "supplement", "task_words": ["只保留两列"]}}
    )
    talk.model(call, say("已经转达。"))
    assert not talk.sent and not talk.spoken and "not sent" in talk.prompt
    talk.model(say("没有发出，请再说一次完整要求。"))
    assert not talk.sent and talk.spoken == ["没有发出，请再说一次完整要求。"]


def test_an_omitted_condition_is_not_a_question():
    assert dialog.selected_task_words(
        "只保留前两列，不要覆盖原表，第一项呢？", ["只保留前两列"]
    ) == ("", "")


@pytest.mark.parametrize("cut", ["before", "after", "none"])
def test_new_request_survives_a_late_readback_cut(cut):
    talk = Talk().take(news({"type": "review_mode", "enabled": True}))
    talk.user("甲表").model(START)
    talk.take(news({"type": "review", "id": "t1", "text": "甲表"}))
    turn = talk.dialog.reply_turn
    talk.take(control_chunk(TURN_DONE, turn=turn))
    talk.take(news({"type": "accepted", "id": "t1"}))
    if cut == "before":
        talk.take(control_chunk(TRUNCATE, turn=turn, t_ms=0))
    talk.take(news({"type": "detached", "id": "t1"}))
    if cut == "after":
        talk.take(control_chunk(TRUNCATE, turn=turn, t_ms=0))
    talk.user("整理乙表").take(control_chunk(SPEECH_STARTED))
    talk.take(control_chunk(SPEECH_STOPPED)).user("不要覆盖原件").model(START)
    packet = talk.sent[0]
    assert [line["text"] for line in packet["chat"]] == ["整理乙表", "不要覆盖原件"]
    assert packet["prior_chat"][0]["text"] == "甲表"


@pytest.mark.parametrize("state", ["stopped", "failed", "waiting"])
def test_an_unheard_outcome_cannot_join_two_requests(state: str) -> None:
    talk = Talk(classify_task_replies=True).take(
        news({"type": "review_mode", "enabled": True})
    )
    talk.user("整理甲表").model(START)
    talk.take(control_chunk(SPEECH_STARTED))
    talk.take(news({**DONE, "state": state}))
    talk.take(control_chunk(SPEECH_STOPPED))
    talk.user("给乙表加标题").take(control_chunk(SPEECH_STARTED))
    talk.take(control_chunk(SPEECH_STOPPED)).user("不要改原件")
    talk.model(START.model_copy(update={"id": "t2"}))
    (packet,) = talk.sent
    assert [line["text"] for line in packet["chat"]] == ["给乙表加标题", "不要改原件"]
    assert [line["text"] for line in packet["prior_chat"]] == ["整理甲表"]


def test_silent_answer_stays_background_after_natural_completion():
    talk = working(classify_task_replies=True)
    talk.take(news({"type": "ask", "id": "t1", "text": "City?"})).model(say("City?"))
    talk.user("杭州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    talk.take(news(DONE)).model(say("Done."))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.user("整理乙表").model(START)
    packet = talk.sent[0]
    assert [line["text"] for line in packet["chat"]] == ["整理乙表"]
    assert packet["prior_chat"][-1]["text"] == "杭州"


@pytest.mark.parametrize(
    "text",
    [
        "不要覆盖原表第一项呢？乙表留两列",
        "乙表留两列，不要覆盖原表第一项呢？",
        "乙表留两列，等我确认后再发第一项呢？",
        "乙表留两列，Do not overwrite the original what about the first task?",
    ],
)
def test_a_missing_pause_cannot_hide_a_restriction(text):
    assert dialog.selected_task_words(text, ["乙表留两列"]) == ("", "")


@pytest.mark.parametrize("receipt", ["accepted", "before_end", "after_end"])
def test_mixed_turn_cannot_become_a_new_request_after_cut_playback(receipt):
    talk = with_earlier_result()
    change = "乙表只留两列。"
    words = "第一项怎么样？" + change
    talk.user(words).model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [change]}}
        )
    )
    assert talk.sent == [{"type": "say", "id": "t1", "text": change}]
    talk.model(say("第一项完成了。"))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    replies = []
    for event in ("before_end", "end", "after_end"):
        if event == "end":
            talk.take(news(DONE))
        elif event == receipt:
            talk.take(untaken(change))
        else:
            continue
        while talk.prompt:
            assert "start_task" in talk.withheld and len(replies) < 2
            replies.append(talk.prompt)
            talk.model(say("收到。"))
            assert not talk.sent
            talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    assert sum("did not receive" in msg for msg in replies) == (receipt != "accepted")
    talk.user("整理丙表").model(START)
    packet = talk.sent[0]
    assert [line["text"] for line in packet["chat"]] == ["整理丙表"]
    assert sum(line["text"] == words for line in packet["prior_chat"]) == 1


def test_new_task_marks_the_end_of_previous_user_words():
    talk = working(classify_task_replies=True)
    talk.take(news({"type": "ask", "id": "t1", "text": "城市？"})).model(say("城市？"))
    talk.user("杭州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    talk.take(news({"type": "detached", "id": "t1"}))
    talk.user("整理乙表").model(START)
    packet = talk.sent[0]
    assert packet["prior_chat"][-1]["text"] == "杭州"
    assert [line["text"] for line in packet["chat"]] == ["整理乙表"]


def test_an_answer_cannot_be_reused_for_a_new_question():
    talk = asking().user("杭州")
    talk.take(news({"type": "ask", "id": "t1", "text": "What date?"}))
    assert talk.model(ANSWER).sent == []
    assert "What date?" in talk.prompt
    assert "answer_task" in talk.withheld


def test_an_early_answer_can_be_submitted_before_the_question_is_spoken():
    question = news({"type": "ask", "id": "t1", "text": "Which city?"})
    talk = working().take(control_chunk(SPEECH_STARTED)).take(question)
    talk.take(control_chunk(SPEECH_STOPPED))
    assert talk.user("杭州").sent == []
    assert "Which city?" in talk.prompt
    assert talk.model(ANSWER).sent == [{"type": "answer", "id": "t1", "text": "杭州"}]
    assert talk.prompt is None


def test_a_question_cut_by_a_noise_is_put_again():
    talk = working()
    talk.take(news({"type": "ask", "id": "t1", "text": "Which city?"}))
    talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
    assert "Which city?" in talk.user("").prompt


def test_only_an_unheard_question_is_repeated_after_an_interruption():
    question = {"type": "ask", "id": "t1", "text": "Which city?"}
    for heard_ms in (0, 900):
        talk = working().take(news(question))
        turn = talk.dialog.reply_turn
        talk.take(tool_call_chunk([say("Which city? Or a lake?")], turn))
        point = control_chunk(REPLY_PROGRESS, turn=turn, text_end=11, audio_ms=900)
        asyncio.run(talk.dialog.control(point))
        talk.take(control_chunk(SPEECH_STARTED))
        talk.take(control_chunk(REPLY_DELIVERED, turn=turn, audio_ms=heard_ms))
        talk.take(control_chunk(SPEECH_STOPPED))
        assert talk.user("one second").sent == []
        talk.model(say("sure"))
        assert (talk.prompt is not None) == (heard_ms == 0)


def test_a_result_cut_before_a_word_was_heard_is_told_with_the_next_reply():
    talk = working().take(news(DONE))
    talk.take(tool_call_chunk([say("five are made")], talk.dialog.reply_turn))
    talk.take(control_chunk(SPEECH_STARTED))
    cut = control_chunk(REPLY_DELIVERED, turn=talk.dialog.reply_turn, audio_ms=0)
    assert "has not heard how" in talk.take(cut).user("what day is it").prompt


@pytest.mark.parametrize("kind", [TRUNCATE, REPLY_DELIVERED])
def test_a_late_zero_length_cut_restores_only_the_unheard_announcement(kind):
    def cut(t):
        turn = t.dialog.reply_turn
        t.take(control_chunk(SPEECH_STARTED))
        t.take(control_chunk(kind, turn=turn, t_ms=0, audio_ms=0))
        return t.take(control_chunk(SPEECH_STOPPED))

    t = asking()
    missed = control_chunk(kind, turn=t.dialog.reply_turn, t_ms=0, audio_ms=0)
    assert "Which city?" in t.take(missed).prompt
    # A second report for the first attempt must not undo the retry.
    t.take(missed)
    t.model(say("Which city?", "again"))
    assert t.prompt is None
    t.user("hold on").model(say("ok"))
    assert cut(t).user("wait").model(say("ok")).prompt is None

    t = cut(working().take(news(DONE)).model(say("five notes")))
    assert "has not heard how" in t.user("what day is it").prompt


def test_reused_speech_ids_keep_only_each_turns_heard_words() -> None:
    talk = Talk().user("first").model(say("audible", "shared"))
    talk.user("second").model(say("unheard", "shared"))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.user("third").model(say("also audible", "shared"))
    talk.user("write notes").model(START)
    assert [line["text"] for line in talk.sent[0]["chat"]] == [
        "first",
        "audible",
        "second",
        "third",
        "also audible",
        "write notes",
    ]


def with_earlier_result() -> Talk:
    talk = working(classify_task_replies=True)
    talk.take(
        news({**DONE, "type": "background_end", "id": "old", "task": "check totals"})
    )
    return talk.model(say(DONE["text"]))


@pytest.mark.parametrize(
    "question", ["What was the result of the first task?", "What is in report.csv?"]
)
def test_recalling_an_earlier_result_does_not_steer_the_running_task(
    question: str,
) -> None:
    talk = with_earlier_result()
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.user(question)
    assert not talk.sent and dialog.UNSAID_RESULT_NOTE in talk.prompt
    assert "tts_start" not in talk.withheld
    late = ANSWER.model_copy(update={"arguments": {"kind": "supplement"}})
    talk.model(say(DONE["text"]), late)
    assert not talk.sent and talk.spoken == [DONE["text"]] and talk.prompt is None
    assert dialog.UNSAID_RESULT_NOTE not in talk.user("thanks").prompt
    assert not talk.sent
    talk.model(say("OK"))


@pytest.mark.parametrize(
    "text",
    [
        "第一项任务的结果是什么？第二项只保留前两列。",
        "第二项只保留前两列。第一项任务的结果是什么？",
        "第二项只保留前两列，第一项任务的结果是什么？",
        "第二项只保留前两列",
        "What was the first result? Keep two columns.",
        "Keep two columns. What was the first result?",
        "第二项只保留前两列. 第一项任务的结果是什么？",
    ],
)
def test_a_prior_result_does_not_allow_an_early_spoken_acknowledgment(text):
    talk = with_earlier_result().user(text)
    assert "tts_start" in talk.withheld
    talk.model(say("OK"))
    assert not talk.spoken and not talk.sent and "answer_task" not in talk.withheld
    words = "Keep two columns." if "Keep two columns." in text else "第二项只保留前两列"
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [words]}}
        )
    )
    assert len(talk.sent) == 1 and talk.sent[0]["type"] == "say"
    assert talk.sent[0]["text"].rstrip("。") == words
    talk.model(say(DONE["text"]))
    assert talk.spoken == [DONE["text"]] and not talk.sent and not talk.prompt


def test_a_new_reviewed_file_request_can_delegate_the_question():
    talk = working(classify_task_replies=True)
    talk.take(news({"type": "review_mode", "enabled": True}))
    talk.take(news(DONE)).model(say(DONE["text"]))
    words = "帮我新建一份旅行计划文件。先问我去哪座城市，等我回答后再写。"
    talk.user(words)
    assert "start_task" in talk.prompt and "确认后提问" in talk.prompt
    assert not talk.sent
    talk.model(START.model_copy(update={"id": "new"}))
    assert len(talk.sent) == 1
    packet = talk.sent[0]
    assert [line["text"] for line in packet["chat"]] == [words]
    last = packet["prior_chat"][-1]
    assert last["role"] == "assistant" and last["text"] == DONE["text"]


@pytest.mark.parametrize(
    "words",
    [
        "第二项任务的结果呢",
        "第3项统计了几行。",
        "第二份报告的结论是什么？",
        "What was the result of the second task?",
        "Did the previous task finish?",
        "Did the previous task finish.",
        "Did the previous task finish",
        "Is the report ready?",
        "Is the report ready.",
        "Can I see the first result?",
        "Can I see the first result",
        "Can you tell me the result of the first task",
        "What about the first one?",
        "How about the previous one.",
        "How did the first task go.",
        "What was the first one?",
        "How did it go.",
        "第二项做完了吗。",
        "你刚才说的结果是多少？",
    ],
)
@pytest.mark.parametrize("kind", ["answer", "supplement"])
def test_recall_cannot_answer_or_change_an_open_task(words, kind):
    talk = with_earlier_result()
    talk.take(
        news({"type": "ask", "id": "t1", "question": "q2", "text": "城市？"})
    ).model(say("城市？"))
    talk.user(words).model(
        ANSWER.model_copy(update={"arguments": {"kind": kind, "task_words": [words]}})
    )
    assert not talk.sent and "not sent" in talk.prompt
    talk.model(say("请单独回答城市。"))
    talk.user("杭州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q2", "text": "杭州"}
    ]


@pytest.mark.parametrize(
    "words",
    [
        "How about Friday?",
        "What about New York?",
        "New York?",
        "May?",
        "May 5?",
        "May 21？",
        "Will Smith",
        "苏州？",
        "杭州怎么样？",
        "苏州可以吗？",
    ],
)
def test_a_proposed_choice_can_still_answer_a_question(words):
    assert dialog.selected_task_words(words, [words]) == (words, "")


@pytest.mark.parametrize("mark", ["。", "？", "，"])
def test_a_spoken_row_count_question_is_not_a_destination(mark):
    talk = with_earlier_result()
    talk.take(
        news({"type": "ask", "id": "t1", "question": "q2", "text": "城市？"})
    ).model(say("城市？"))
    change = "第二项旅行计划用英文写。"
    question = "第一项统计了几行" + mark
    talk.user(question + change).model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [change]}}
        )
    )
    assert talk.sent == [
        {"type": "supplement", "id": "t1", "question": "q2", "text": change}
    ]
    assert question.rstrip("。，") in talk.prompt
    talk.model(say("第一项三行。"))
    assert not talk.prompt and not talk.sent
    talk.user("杭州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q2", "text": "杭州"}
    ]


def test_missing_question_mark_cannot_hide_a_restriction_or_guess_a_boundary():
    change = "第二项旅行计划用英文写。"
    for words in (
        "第一项统计了几行",
        "先别写，第一项统计了几行。",
        "第一项统计了几行。等我确认。",
    ):
        assert dialog.selected_task_words(words + change, [change]) == ("", "")
    text = "第一项统计了几行。" + change
    assert dialog.selected_task_words(text, [text]) == ("", "")


def test_a_spoken_recall_does_not_reask_an_already_heard_question():
    talk = with_earlier_result()
    talk.take(
        news({"type": "ask", "id": "t1", "question": "q2", "text": "城市？"})
    ).model(say("城市？"))
    change = "第二项旅行计划用英文写。"
    talk.user("第一项统计了几行。" + change).model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": [change]}}
        )
    )
    assert len(talk.sent) == 1
    bad = "第一项三行。你要去哪个城市？"
    talk.take(
        tool_call_chunk(
            [say(bad).model_copy(update={"arguments": json.dumps({"text": bad})})],
            talk.dialog.reply_turn,
            is_partial=True,
        )
    )
    assert not talk.spoken
    talk.model(say(bad))
    assert not talk.spoken and not talk.sent and "Do not ask" in talk.prompt
    talk.model(say("第一项三行。"))
    assert talk.spoken == ["第一项三行。"] and not talk.prompt and not talk.sent
    talk.user("杭州").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q2", "text": "杭州"}
    ]


def test_spoken_row_counts_do_not_change_the_written_result():
    from sglang_omni.models.streaming_cascade.synthesizers import spoken_rows

    assert spoken_rows("第一项统计的是 3 行。") == "第一项统计的是 三行。"
    assert spoken_rows("共12 行，另有3 行。") == "共十二行，另有三行。"
    for text in [
        "A3 行。",
        "1.3 行。",
        "03 行。",
        "3 行不行？",
        "银行",
        "第3行",
        "第三行。",
    ]:
        assert spoken_rows(text) == text


def test_a_summary_cannot_turn_one_per_line_into_three_on_one_line():
    talk = working().take(
        news({**DONE, "text": "一共三条，每条一行，第一行含城市名。"})
    )
    bad = "旅行计划已经写好，三条一行，第一行含城市名。"
    talk.take(
        tool_call_chunk(
            [say(bad).model_copy(update={"arguments": json.dumps({"text": bad})})],
            talk.dialog.reply_turn,
            is_partial=True,
        )
    )
    assert not talk.spoken
    talk.model(say(bad))
    assert talk.spoken == ["旅行计划已经写好，三条，每条一行，第一行含城市名。"]
    assert (
        dialog.chat_record(talk.dialog.messages, "tts_start")[-1]["text"]
        == talk.spoken[0]
    )
    talk.user("每三条怎么排？").model(say("三条一行。"))
    assert talk.spoken == ["三条一行。"]
    talk = working().take(news({**DONE, "text": "三条一行。"})).model(say("三条一行。"))
    assert talk.spoken == ["三条一行。"]


def test_keep_layout_only_for_an_explicit_result_clause():
    for source, summary in [
        ("不要每条一行。", "三条一行。"),
        ("原来每条一行。", "三条一行。"),
        ("共三条，每条一行。", "原来每三条一行。"),
        ("共三条，每条一行。", "每十三条一行。"),
    ]:
        talk = working().take(news({**DONE, "text": source})).model(say(summary))
        assert talk.spoken == [summary]


def test_local_file_summary_does_not_claim_a_delivery():
    bad = "杭州的英文旅行计划发给你了，三行，第一行是城市名。"
    for shown in (True, False):
        talk = working().take(
            news(
                {
                    **DONE,
                    "text": "杭州的旅行计划已经写进新建的旅行计划文件。",
                    "shown": shown,
                }
            )
        )
        talk.model(say(bad))
        assert talk.spoken == ["杭州的英文旅行计划已保存，三行，第一行是城市名。"]
        assert (
            dialog.chat_record(talk.dialog.messages, "tts_start")[-1]["text"]
            == talk.spoken[0]
        )
        talk.user("然后呢？").model(say(bad))
        assert talk.spoken == [bad]
    for result, speech in [
        ("表格已发给你了。", "表格发给你了。"),
        ("未写入文件。", "文件还没写入。"),
        ("已经写入文件。", "没发给你了。"),
    ]:
        talk = (
            working()
            .take(news({**DONE, "text": result, "shown": True}))
            .model(say(speech))
        )
        assert talk.spoken == [speech]


def test_only_a_leading_supplement_forwards_the_current_words_once() -> None:
    talk = with_earlier_result().user("Write these notes in English")
    assert not talk.sent and "answer_task" not in talk.withheld
    update = ANSWER.model_copy(
        update={
            "arguments": {
                "kind": "supplement",
                "text": "wrong",
                "task_words": ["Write these notes in English"],
            }
        }
    )
    talk.model(update, update.model_copy(update={"id": "repeat"}))
    assert talk.sent == [
        {"type": "say", "id": "t1", "text": "Write these notes in English"}
    ]
    talk.model(say("OK"))
    assert not talk.user("stop").sent
    assert talk.model(STOP).sent == [{"type": "stop", "id": "t1"}]


def test_recall_does_not_answer_a_question_arriving_mid_reply() -> None:
    talk = with_earlier_result().user("第一项任务的结果是什么？")
    assert not talk.sent
    talk.take(
        news({"type": "ask", "id": "t1", "question": "q2", "text": "Which language?"})
    )
    talk.model(say(DONE["text"]))
    assert not talk.sent and "Which language?" in talk.prompt
    talk.model(say("Which language?"))
    talk.user("English").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["English"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q2", "text": "English"}
    ]


@pytest.mark.parametrize("kind", ["supplement", "answer", "wait"])
def test_only_an_explicit_update_can_cross_a_new_question(kind: str) -> None:
    words = (
        "Keep two columns" if kind == "supplement" else "How did the first task end?"
    )
    talk = with_earlier_result().user(words)
    assert not talk.sent
    talk.take(
        news({"type": "ask", "id": "t1", "question": "q2", "text": "Which language?"})
    )
    talk.model(
        ANSWER.model_copy(update={"arguments": {"kind": kind, "task_words": [words]}})
    )
    expected = [{"type": "supplement", "id": "t1", "question": "q2", "text": words}]
    assert talk.sent == (expected if kind == "supplement" else [])
    talk.model(say("OK"))
    assert "Which language?" in talk.prompt


@pytest.mark.parametrize("replacement", [True, False])
def test_displaced_change_is_reported_before_the_question_or_result(replacement):
    talk = with_earlier_result()
    if replacement:
        talk.take(news({"type": "ask", "id": "t1", "question": "q1", "text": "City?"}))
        talk.model(say("City?"))
    else:
        pass
    words = "Keep two columns."
    talk.user(words)
    arrived = (
        {"type": "ask", "id": "t1", "question": "q2", "text": "Date?"}
        if replacement
        else DONE
    )
    talk.take(news(arrived))
    update = ANSWER.model_copy(
        update={"arguments": {"kind": "supplement", "task_words": [words]}}
    )
    talk.model(update, say("Done"))
    assert not talk.sent and not talk.spoken
    assert "did not receive" in talk.prompt
    assert {"start_task", "answer_task", "stop_task"} <= set(talk.withheld)
    talk.model(say("That change wasn't sent."))
    assert not talk.sent and arrived["text"] in talk.prompt
    talk.model(say(arrived["text"]))
    assert not talk.sent and talk.prompt is None
    if replacement:
        talk.user("Friday").model(
            ANSWER.model_copy(
                update={"arguments": {"kind": "answer", "task_words": ["Friday"]}}
            )
        )
        assert talk.sent == [
            {"type": "answer", "id": "t1", "question": "q2", "text": "Friday"}
        ]
    else:
        pass


def test_interrupted_classification_has_no_authority_over_the_next_turn():
    talk = with_earlier_result().user("Keep two columns.")
    turn = talk.dialog.reply_turn
    talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
    talk.user("How did the first task end?")
    update = ANSWER.model_copy(
        update={
            "arguments": {"kind": "supplement", "task_words": ["Keep two columns."]}
        }
    )
    talk.take(tool_call_chunk([update], turn))
    assert not talk.sent
    talk.model(say(DONE["text"]))
    assert not talk.sent and "not sent" in talk.prompt
    assert {"start_task", "answer_task", "stop_task"} <= set(talk.withheld)
    talk.model(say("Please repeat any change."))
    assert not talk.sent and talk.prompt is None
    talk.user("Keep two columns.").model(update)
    assert talk.sent == [{"type": "say", "id": "t1", "text": "Keep two columns."}]


@pytest.mark.parametrize("switch", [False, True])
def test_stop_follows_a_replaced_question_but_never_a_different_task(switch):
    talk = with_earlier_result()
    talk.take(news({"type": "ask", "id": "t1", "question": "q1", "text": "City?"}))
    talk.model(say("City?")).user("Stop.")
    if switch:
        talk.take(
            news({"type": "running", "id": "other", "task": "new", "text": "working"})
        )
    else:
        talk.take(news({"type": "ask", "id": "t1", "question": "q2", "text": "Date?"}))
    cancel = ANSWER.model_copy(update={"id": "cancel", "arguments": {"kind": "stop"}})
    talk.model(ANSWER.model_copy(update={"arguments": {"kind": "answer"}}), cancel)
    assert talk.sent == ([] if switch else [{"type": "stop", "id": "t1"}])


def test_stop_supersedes_an_interrupted_change():
    talk = with_earlier_result().user("Keep two columns.")
    talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
    talk.user("Stop.").model(STOP)
    assert talk.sent == [{"type": "stop", "id": "t1"}]
    talk.take(news(STOPPED)).model(say("Stopped."))
    assert not talk.sent and talk.prompt is None


@pytest.mark.parametrize("arrival", ["end", "interrupt", "replace", "stop", "normal"])
def test_retry_classification_is_still_bound_to_its_user_turn(arrival):
    talk = working(classify_task_replies=True)
    if arrival in ("replace", "stop"):
        talk.take(news({"type": "ask", "id": "t1", "question": "q1", "text": "City?"}))
        talk.model(say("City?"))
    else:
        pass
    words = "Stop." if arrival == "stop" else "Keep two columns."
    talk.user(words)
    talk.model(say("OK"))
    assert not talk.sent and not talk.spoken and "answer_task" not in talk.withheld
    call = ANSWER.model_copy(
        update={
            "arguments": {
                "kind": "stop" if arrival == "stop" else "supplement",
                "task_words": [words],
            }
        }
    )
    if arrival == "interrupt":
        talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
        talk.user("Wait a second.").model(
            ANSWER.model_copy(update={"arguments": {"kind": "wait"}})
        )
        talk.model(say("I'll wait."))
        assert not talk.sent and talk.prompt and "not sent" in talk.prompt
        return
    elif arrival in ("replace", "stop"):
        talk.take(news({"type": "ask", "id": "t1", "question": "q2", "text": "Date?"}))
    elif arrival == "end":
        talk.take(news(DONE))
    else:
        pass
    talk.model(call)
    if arrival == "stop":
        assert talk.sent == [{"type": "stop", "id": "t1"}]
    elif arrival == "normal":
        assert talk.sent == [{"type": "say", "id": "t1", "text": words}]
    else:
        assert not talk.sent and talk.prompt and "did not receive" in talk.prompt


def test_an_update_cannot_switch_to_another_task() -> None:
    talk = with_earlier_result().user("Use English")
    assert not talk.sent
    talk.take(
        news({"type": "running", "id": "other", "task": "different", "text": "working"})
    )
    talk.model(ANSWER.model_copy(update={"arguments": {"kind": "supplement"}}))
    assert not talk.sent


@pytest.mark.parametrize(
    "message,parts,expected",
    [
        (
            "只留两列，第一项呢？另外，用英文写。",
            ["只留两列", "用英文写"],
            "只留两列\n用英文写。",
        ),
        (
            "第一项呢？不要删原表，只隐藏。",
            ["不要删原表，只隐藏。"],
            "不要删原表，只隐藏。",
        ),
        (
            "上一项有几行？第二项只保留两列。",
            ["第二项只保留两列"],
            "第二项只保留两列。",
        ),
        (
            "Did the previous task finish? Do not overwrite the original.",
            ["Do not overwrite the original."],
            "Do not overwrite the original.",
        ),
        (
            "Have it ready by Friday. Is the report ready?",
            ["Have it ready by Friday."],
            "Have it ready by Friday.",
        ),
        (
            "Can you keep two columns. What was the earlier result?",
            ["Can you keep two columns."],
            "Can you keep two columns.",
        ),
        (
            "Keep two columns. What was the earlier result?",
            ["Keep two columns."],
            "Keep two columns.",
        ),
        (
            "只留两列，第一张表呢？再按日期排序。",
            ["只留两列", "再按日期排序。"],
            "只留两列\n再按日期排序。",
        ),
    ],
)
def test_recall_and_changes_in_one_turn(message, parts, expected):
    """A recall used to ride along with a change to the active task."""
    talk = with_earlier_result().user(message)
    change = ANSWER.model_copy(
        update={"arguments": {"kind": "supplement", "task_words": parts}}
    )
    talk.model(change, change.model_copy(update={"id": "duplicate"}))
    assert talk.sent == [{"type": "say", "id": "t1", "text": expected}]
    prompt = next(chunk for chunk in talk.outputs if chunk.format == MESSAGES)
    assert any("earlier" in m.content for m in messages_of(prompt) if m.role == "tool")
    talk.model(say(DONE["text"]))
    assert not talk.sent and talk.prompt is None


@pytest.mark.parametrize(
    "parts",
    [
        None,
        [],
        [""],
        "English",
        ["French"],
        ["English", "English"],
        ["English", "Use"],
        [3],
    ],
)
def test_an_unverified_selection_cannot_forward_the_whole_turn(parts):
    """Missing, invented and reordered words must not turn a recall into an instruction."""
    talk = with_earlier_result().user("How did the first task end? Use English")
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": parts}}
        )
    )
    assert not talk.sent and "answer_task" in talk.withheld
    assert "not sent" in talk.prompt


@pytest.mark.parametrize(
    "parts",
    [
        ["删原表，只隐藏。"],
        ["只隐藏。"],
        ["不要删原表"],
        ["不要删原表，只隐藏。", "只隐藏。"],
        ["第一项呢？不要删原表，只隐藏。"],
        ["第一项呢"],
    ],
)
def test_a_mixed_reply_cannot_drop_a_condition_or_send_the_old_question(parts):
    talk = with_earlier_result().user("第一项呢？不要删原表，只隐藏。")
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": parts}}
        )
    )
    assert not talk.sent and "not sent" in talk.prompt


@pytest.mark.parametrize("arrival", ["before", "during"])
def test_mixed_update_stays_with_its_question(arrival):
    talk = with_earlier_result()
    question = news(
        {"type": "ask", "id": "t1", "question": "q2", "text": "Which city?"}
    )
    if arrival == "before":
        talk.take(question).model(say("Which city?"))
    else:
        pass
    talk.user("第一项结果呢？用英文写。")
    if arrival == "during":
        talk.take(question)
    else:
        pass
    talk.model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "supplement", "task_words": ["用英文写。"]}}
        )
    )
    assert talk.sent == [
        {"type": "supplement", "id": "t1", "question": "q2", "text": "用英文写。"}
    ]
    talk.model(say(DONE["text"]))
    if arrival == "during":
        talk.model(say("Which city?"))
    else:
        pass
    talk.user("杭州，第一项还有什么？").model(
        ANSWER.model_copy(
            update={"arguments": {"kind": "answer", "task_words": ["杭州"]}}
        )
    )
    assert talk.sent == [
        {"type": "answer", "id": "t1", "question": "q2", "text": "杭州"}
    ]
    assert talk.prompt and "earlier" in talk.prompt
    talk.model(say("That's all."))
    assert not talk.sent and talk.prompt is None


def test_a_queued_change_leaves_the_actual_question_for_speech() -> None:
    talk = with_earlier_result()
    question = {"type": "ask", "id": "t1", "question": "q2", "text": "Language?"}
    talk.take(news(question)).model(say("Language?"))
    talk.user("第一张表有多少行？另外，第二张表只留前两列。")
    talk.model(
        ANSWER.model_copy(
            update={
                "arguments": {
                    "kind": "supplement",
                    "task_words": ["第二张表只留前两列"],
                }
            }
        )
    )
    assert talk.sent == [
        {
            "type": "supplement",
            "id": "t1",
            "text": "第二张表只留前两列。",
            "question": "q2",
        }
    ]
    prompt = next(chunk for chunk in talk.outputs if chunk.format == MESSAGES)
    result = json.loads(messages_of(prompt)[-1].content)
    assert result["earlier question"] == "第一张表有多少行？"
    assert "第二张表" not in result["say now"]
    assert "answer_task" in talk.withheld
    talk.model(say(DONE["text"]))
    assert not talk.sent and talk.prompt is None


def test_a_trailing_question_cannot_hide_a_second_change() -> None:
    assert dialog.selected_task_words(
        "保留标题，按日期排序。第一项呢？", ["保留标题"]
    ) == ("", "")


def test_mixed_turn_already_spoken_does_not_request_another_reading():
    talk = with_earlier_result().user("What was the first result? Keep two columns.")
    update = ANSWER.model_copy(
        update={
            "arguments": {"kind": "supplement", "task_words": ["Keep two columns."]}
        }
    )
    talk.model(update, say(DONE["text"]))
    assert talk.sent == [{"type": "say", "id": "t1", "text": "Keep two columns."}]
    assert talk.spoken == [DONE["text"]] and talk.prompt is None


def test_review_readback_cannot_acknowledge_an_earlier_result() -> None:
    talk = working().take(news({"type": "review_mode", "enabled": True}))
    talk.take(news(DONE)).model(say("five notes"))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.user("write a summary").model(START.model_copy(update={"id": "t2"}))
    assert talk.sent[0]["id"] == "t2"
    talk.take(news({"type": "review", "id": "t2", "text": "write a summary"}))
    talk.take(control_chunk(TURN_DONE, turn=talk.dialog.reply_turn))
    assert talk.sent == [{"type": "readback", "id": "t2"}]
    assert "has not heard how" in talk.user("what happened").prompt


def test_question_cannot_acknowledge_an_unheard_background_result() -> None:
    talk = working()
    talk.take(news({**DONE, "type": "background_end", "id": "old", "task": "A"}))
    talk.model(say("five notes"))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.take(news({"type": "ask", "id": "t1", "text": "Which city?"}))
    talk.model(say("Which city?"))
    assert "has not heard how" in talk.user("A").prompt
    assert talk.model(ANSWER).sent == [{"type": "answer", "id": "t1", "text": "A"}]


def test_cut_after_an_intro_keeps_the_result_pending() -> None:
    talk = working().take(news(DONE))
    turn = talk.dialog.reply_turn
    talk.take(tool_call_chunk([say("Update. Five notes are ready.")], turn))
    point = control_chunk(REPLY_PROGRESS, turn=turn, text_end=7, audio_ms=500)
    asyncio.run(talk.dialog.control(point))
    talk.take(control_chunk(TURN_DONE, turn=turn))
    talk.take(control_chunk(TRUNCATE, turn=turn, t_ms=500))
    assert "has not heard how" in talk.user("go on").prompt
    talk.model(say("Five notes are ready."))
    assert "has not heard how" not in talk.user("thanks").prompt


def test_a_later_result_does_not_clear_an_earlier_missed_result() -> None:
    talk = working()
    talk.take(news({**DONE, "type": "background_end", "id": "old", "task": "A"}))
    talk.model(say("five notes"))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    talk.take(news({**DONE, "text": "Table ready"})).model(say("Table ready"))
    assert "has not heard how" in talk.user("what else").prompt
    talk.model(say("five notes"))
    assert "has not heard how" not in talk.user("thanks").prompt


def test_a_truncated_result_is_still_pending() -> None:
    talk = working().take(news(DONE))
    turn = talk.dialog.reply_turn
    talk.take(tool_call_chunk([say("I have news")], turn))
    talk.take(control_chunk(TURN_DONE, turn=turn, **{dialog.REPLY_TRUNCATED: True}))
    assert "has not heard how" in talk.user("go on").prompt


def test_a_cut_that_arrives_during_the_next_answer_cannot_silence_the_result():
    t = working().take(news(DONE)).model(say("five notes"))
    turn = t.dialog.reply_turn
    t.user("hello")
    t.take(control_chunk(TRUNCATE, turn=turn, t_ms=0)).model(say("hi"))
    assert "has not heard how" in t.user("what did I miss").prompt
    t.model(say("five notes"))
    assert "has not heard how" not in t.user("and now").prompt


def test_an_old_result_waits_until_the_open_question_is_answered():
    talk = working()
    talk.user("stop it").model(STOP)
    talk.take(news({"type": "stop_pending", "id": "t1", "text": ""})).model(
        say("stopping")
    )
    talk.user("then make B")
    talk.model(ToolCall(id="t2", name="start_task", arguments={"task": "B"}))
    talk.take(news(STOPPED)).take(
        news({"type": "ask", "id": "t2", "text": "Which city?"})
    )
    assert "Which city?" in talk.model(say("on it")).prompt
    assert talk.model(say("which city?")).prompt is None
    assert "has not heard how" in talk.user("A").prompt
    assert talk.model(ANSWER).sent == [{"type": "answer", "id": "t2", "text": "A"}]


def test_task_history_overflow_keeps_the_unsent_request() -> None:
    talk = working(max_history_chars=2000, max_text_chars=1000)
    request = "x" * 999
    with pytest.raises(ContextExhaustedError) as error:
        talk.user(request)
    assert ContextExhaustedError.matches(RuntimeError(str(error.value)))
    assert talk.dialog.waiting[0][1] == request
    assert not talk.sent and talk.prompt is None


def test_a_follow_up_can_recall_the_first_result_after_the_second_task() -> None:
    talk = working().take(news({"type": "review_mode", "enabled": True}))
    talk.take(news(DONE)).model(say(DONE["text"]))
    talk.take(control_chunk(TRUNCATE, turn=talk.dialog.reply_turn, t_ms=0))
    second = START.model_copy(
        update={"id": "t2", "arguments": {"task": "write a summary"}}
    )
    talk.user("write a summary").model(second)
    assert all(DONE["text"] not in line["text"] for line in talk.sent[0]["chat"])
    talk.take(news({"type": "review", "id": "t2", "text": "write a summary"}))
    talk.take(control_chunk(TURN_DONE, turn=talk.dialog.reply_turn))
    talk.take(news({"type": "accepted", "id": "t2"}))
    talk.take(news({**DONE, "id": "t2", "text": "Summary ready"})).model(
        say("Summary ready")
    )
    talk.user("What was the first result?")
    assert not talk.sent and dialog.UNSAID_RESULT_NOTE in talk.prompt
    prompt = next(chunk for chunk in talk.outputs if chunk.format == MESSAGES)
    assert any(
        "make notes" in m.content and DONE["text"] in m.content
        for m in messages_of(prompt)
    )
    talk.model(say(DONE["text"]))
    assert not talk.sent and talk.prompt is None
    assert dialog.UNSAID_RESULT_NOTE not in talk.user("thanks").prompt
    record = dialog.chat_record(talk.dialog.messages, "tts_start")
    for text in (DONE["text"], "Summary ready"):
        assert [line["text"] for line in record].count(text) == 1


@pytest.mark.parametrize("end_timing", ["before_done", "before_cut", "after_cut"])
def test_matching_final_result_survives_a_cut(end_timing: str) -> None:
    talk = working()
    talk.take(news({**DONE, "type": "progress", "reply": True}))
    turn = talk.dialog.reply_turn
    talk.take(tool_call_chunk([say(DONE["text"])], turn))
    events = [
        control_chunk(TURN_DONE, turn=turn),
        control_chunk(TRUNCATE, turn=turn, t_ms=0),
    ]
    events.insert(
        ["before_done", "before_cut", "after_cut"].index(end_timing), news(DONE)
    )
    for event in events:
        talk.take(event)
    if talk.prompt is None:
        assert dialog.UNSAID_RESULT_NOTE in talk.user("what happened?").prompt
    else:
        assert DONE["text"] in talk.prompt
    talk.model(say(DONE["text"]))
    assert talk.prompt is None
    assert dialog.UNSAID_RESULT_NOTE not in talk.user("thanks").prompt
    record = dialog.chat_record(talk.dialog.messages, "tts_start")
    assert [line["text"] for line in record].count(DONE["text"]) == 1


def test_an_answer_the_task_rests_on_is_not_told_twice():
    talk = working()
    reply = {"type": "progress", "id": "t1", "text": "I wait", "tell": True}
    talk.take(news({**reply, "reply": True})).model(say("I wait"))
    assert talk.take(news({**DONE, "text": "I wait"})).prompt is None
    assert talk.user("go on").withheld == ["stop_task", "answer_task"]


def test_an_answer_not_told_yet_is_told_with_the_result():
    talk = working().user("how far is it")
    reply = {"type": "progress", "id": "t1", "tell": True, "reply": True}
    talk.take(news({**reply, "text": "It will rain"}))
    talk.take(news({**DONE, "text": "I said all there is"}))
    prompt = talk.model(say("a moment ago it was reading")).prompt
    assert "It will rain" in prompt and "I said all there is" in prompt


def untaken(text: str) -> TimedChunk:
    return news({"type": "untaken", "id": "t1", "text": text})


@pytest.mark.parametrize("is_end_first", [True, False])
def test_words_too_late_for_the_task_are_answered_once_it_has_ended(is_end_first):
    talk = working().user("in English")
    came = [news(DONE), untaken("in English"), untaken("and shorter")]
    for chunk in came if is_end_first else [*came[1:], came[0]]:
        assert talk.take(chunk).prompt is None
    prompt = talk.model(say("sure")).prompt
    assert "in English / and shorter" in prompt and talk.withheld == [
        "stop_task",
        "answer_task",
    ]
    assert "Five notes are made" in talk.dialog.messages[-2].content
    talk.model(ToolCall(id="t2", name="start_task", arguments={"task": "English"}))
    assert [m["type"] for m in talk.sent] == ["start"]
    assert "in English" in [line["text"] for line in talk.sent[0]["chat"]]
    assert talk.model(say("made, and now in English")).prompt is None


def test_words_too_late_for_the_task_wait_for_what_the_user_is_saying():
    talk = working().user("in English").model(say("sure"))
    talk.take(control_chunk(SPEECH_STARTED)).take(news(DONE))
    assert talk.take(untaken("in English")).prompt is None
    talk.take(control_chunk(SPEECH_STOPPED))
    prompt = talk.user("and shorter").prompt
    assert prompt.startswith("and shorter") and "said: in English." in prompt
    assert talk.model(say("sure")).prompt is None


def test_what_the_user_says_while_the_task_stops_is_not_for_it():
    talk = working().user("stop it").model(STOP)
    assert talk.user("make a list instead").sent == []
    assert talk.withheld == ["stop_task", "answer_task"]
    assert talk.model(say("sure")).take(untaken("stop it")).prompt is None


def test_news_waits_for_the_transcript_of_what_the_user_said():
    talk = working()
    talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
    assert talk.take(news(DONE)).prompt is None
    prompt = talk.user("what day is it").prompt
    assert prompt.startswith("what day is it") and "has not heard how" in prompt
    assert "Five notes are made" in talk.dialog.messages[-2].content
    assert talk.model(say("Friday, and the notes are made")).prompt is None


def sound(group: int) -> TimedChunk:
    """Something that may be speech begins, in a session that takes a false barge-in back."""
    ids = {SPEECH_ID: group, TENTATIVE_BARGE_IN_GROUP_ID: group}
    return control_chunk(SPEECH_STARTED, **ids)


def heard(text: str, group: int) -> TimedChunk:
    """What the sound was: the user's words, or nothing."""
    final = transcript_chunk(text, True)
    final.payload.update(
        {
            TENTATIVE_BARGE_IN_SPEECH_IDS: [group],
            TENTATIVE_BARGE_IN_GROUP_ID: group,
            TENTATIVE_BARGE_IN_GROUP_COMPLETE: True,
        }
    )
    return final


def recovering() -> Talk:
    """A conversation with a task, in a session that takes a false barge-in back."""
    talk = working()
    talk.dialog.tentative_barge_in = True
    return talk


# The end of a sound may reach the dialog before or after its transcript.
@pytest.mark.parametrize("is_stop_last", [False, True])
def test_news_that_comes_during_a_noise_is_told_once_after_it(is_stop_last):
    talk = recovering().take(sound(1))
    assert talk.take(news(DONE)).prompt is None
    ends = [control_chunk(SPEECH_STOPPED), heard("", 1)]
    if is_stop_last:
        ends.reverse()
    prompts = [talk.take(end).prompt for end in ends]
    told = [prompt for prompt in prompts if prompt is not None]
    assert len(told) == 1 and "Five notes are made" in told[0]
    assert talk.model(say("the notes are made")).prompt is None
    assert "has not heard how" not in talk.user("thanks").prompt


def test_news_being_told_goes_on_after_a_noise_and_is_not_told_again():
    talk = recovering().take(news(DONE))
    assert "Five notes are made" in talk.prompt
    talk.take(tool_call_chunk([say("the notes are made")], talk.dialog.reply_turn))
    for chunk in (sound(1), control_chunk(SPEECH_STOPPED), heard("", 1)):
        talk.take(chunk)
        assert not any(control_type(sent) == INTERRUPT for sent in talk.outputs)
        assert talk.prompt is None
    assert (
        talk.take(control_chunk(TURN_DONE, turn=talk.dialog.reply_turn)).prompt is None
    )
    assert "has not heard how" not in talk.user("thanks").prompt


def test_words_over_news_nobody_heard_yet_are_answered_with_it():
    talk = recovering().take(news(DONE))
    talk.take(tool_call_chunk([say("the notes are made")], talk.dialog.reply_turn))
    cut_turn = talk.dialog.reply_turn
    talk.take(sound(1)).take(control_chunk(SPEECH_STOPPED)).take(heard("one thing", 1))
    assert any(control_type(sent) == INTERRUPT for sent in talk.outputs)
    prompt = talk.take(
        control_chunk(REPLY_DELIVERED, turn=cut_turn, audio_ms=0.0)
    ).prompt
    assert prompt.startswith("one thing") and "has not heard how" in prompt
    assert talk.model(say("yes? and the notes are made")).prompt is None


@pytest.mark.parametrize("text", ["", "hello?"])
def test_the_answer_to_a_stop_survives_a_sound(text):
    talk = recovering().user("stop it").model(STOP)
    assert talk.sent == [{"type": "stop", "id": "t1"}]
    talk.take(sound(1))
    assert talk.take(news(STOPPED)).prompt is None
    talk.take(control_chunk(SPEECH_STOPPED)).take(heard(text, 1))
    prompts = [sent for sent in talk.outputs if sent.format == MESSAGES]
    assert len(prompts) == 1
    assert "two of five done" in "".join(m.content for m in messages_of(prompts[0]))
    assert talk.model(say("stopped after two of five")).prompt is None


@pytest.mark.parametrize("is_stop_last", [False, True])
def test_a_stop_reported_after_a_noise_is_answered_once(is_stop_last):
    talk = recovering().user("stop it").model(STOP)
    ends = [control_chunk(SPEECH_STOPPED), heard("", 1)]
    if is_stop_last:
        ends.reverse()
    for chunk in (sound(1), *ends):
        assert talk.take(chunk).prompt is None
    assert talk.take(news(STOPPED)).prompt is not None
    assert "two of five done" in talk.dialog.messages[-1].content
    assert talk.model(say("stopped after two of five")).prompt is None


def test_two_parts_of_one_sentence_keep_their_words_and_the_newer_picture():
    talk = working()
    pictures = [b"\x89PNG one", b"\x89PNG two"]
    for text, picture in zip(("make it", "like this one"), pictures, strict=True):
        final = transcript_chunk(text, True)
        final.payload["image"] = picture
        talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
        talk.take(final)
    message = talk.dialog.messages[-1]
    assert message.content == "make it like this one"
    assert message.said == ["make it", "like this one"]
    assert message.image_url.endswith(base64.b64encode(pictures[1]).decode())
    shown = [sent for sent in talk.outputs if sent.format == MESSAGES]
    assert messages_of(shown[-1])[-1].image_url == message.image_url


def test_progress_is_told_when_due_and_an_old_word_is_dropped():
    talk = working()
    progress = {"type": "progress", "id": "t1", "text": "writing day 3"}
    assert talk.take(news(progress)).prompt is None
    assert "writing day 3" in talk.take(news({**progress, "tell": True})).prompt
    assert talk.withheld == ["start_task", "stop_task", "answer_task"]
    talk.take(news({**progress, "text": "writing day 4", "tell": True}))
    talk.take(control_chunk(SPEECH_STARTED)).take(control_chunk(SPEECH_STOPPED))
    assert "writing day 4" in talk.user("how far is it").prompt
    assert talk.model(say("let me ask")).prompt is None


def test_a_result_is_told_once_and_says_whether_something_was_sent():
    for shown, word in ((None, "Nothing was sent"), ("print(1)", "already been sent")):
        talk = working()
        prompt = talk.take(news({**DONE, "shown": shown})).prompt
        assert "Five notes are made" in prompt and word in prompt
        assert "print(1)" not in prompt
        assert talk.model(say("done")).take(news(DONE)).prompt is None


def test_a_result_is_still_told_when_the_user_asks_for_another_task():
    talk = working().take(control_chunk(SPEECH_STOPPED)).take(news(DONE)).user("and B?")
    talk.model(ToolCall(id="t2", name="start_task", arguments={"task": "B"}))
    assert "how the earlier task ended" in talk.prompt
    assert talk.model(say("the notes are made, and I am on B")).prompt is None


def test_the_reply_to_a_stop_waits_for_where_the_task_got_to():
    talk = working()
    talk.user("stop it").model(STOP, say("stopped"))
    assert talk.sent == [{"type": "stop", "id": "t1"}]
    assert talk.spoken == [] and talk.prompt is None
    assert talk.take(news(STOPPED)).prompt is not None
    report = json.loads(talk.dialog.messages[-2].content)
    assert report["where it got to"] == STOPPED["text"]
    assert "Keep both counts" in report["say now"]
    assert talk.model(say("stopped after two")).spoken == ["stopped after two"]


@pytest.mark.parametrize(
    "language, done, expected",
    [
        ("Chinese", 1, "任务和这次启动的后台进程都停了。计划共 3 步，已完成 1 步。"),
        ("Chinese", 0, "任务和这次启动的后台进程都停了。"),
        (
            "English",
            1,
            "The task and its new background processes have stopped. Completed 1 of 3 steps.",
        ),
    ],
)
def test_stop_speaks_confirmed_progress_without_losing_the_process_status(
    language, done, expected
):
    """A model paraphrase omitted the stopped processes when given both facts."""
    talk = working(language=language).user("stop").model(STOP)
    report = {
        **STOPPED,
        "cleanup": {"done": done, "total": 3},
        "text": "untrusted text",
    }
    talk.take(news(report))
    assert talk.prompt is None and talk.spoken == [expected] and not talk.sent
    talk.take(control_chunk(TURN_DONE, turn=talk.dialog.reply_turn))
    assert talk.prompt is None and not talk.spoken
    assert talk.user("continue").prompt is not None


@pytest.mark.parametrize(
    "state, plan",
    [
        ("failed", {"done": 1, "total": 3}),
        ("stopped", {}),
        ("stopped", {"done": 4, "total": 3}),
    ],
)
def test_an_invalid_cleanup_report_cannot_trigger_direct_speech(state, plan):
    talk = working(language="Chinese").user("stop").model(STOP)
    talk.take(news({**STOPPED, "state": state, "cleanup": plan}))
    assert not talk.spoken and json.loads(talk.prompt)["status"] == state


def test_a_confirmed_stop_with_no_plan_does_not_claim_progress():
    """The assistant said no file was written after two had already been saved."""
    talk = working()
    progress = "Waiting before writing the first file."
    talk.take(news({"type": "progress", "id": "t1", "text": progress, "tell": True}))
    talk.model(say(progress)).user("stop it").model(STOP)
    talk.take(news({**STOPPED, "text": ""}))
    report = json.loads(talk.prompt)
    assert report["status"] == "stopped" and not report["where it got to"]
    assert "停了。" in report["say now"] and "Stopped." in report["say now"]
    assert talk.model(say("stopped")).take(news(STOPPED)).prompt is None


def test_a_button_stop_does_not_repeat_a_pending_reply():
    talk = working().take(control_chunk(SPEECH_STOPPED))
    talk.take(
        news({"type": "progress", "id": "t1", "text": "still writing", "reply": True})
    )
    talk.take(news({**STOPPED, "text": ""}))
    talk.user("what happened?")
    [prompt] = [chunk for chunk in talk.outputs if chunk.format == MESSAGES]
    result = next(m.content for m in messages_of(prompt) if "was stopped" in m.content)
    assert "still writing" not in result


@pytest.mark.parametrize("detail", ["", task_link.STOP_NOT_SENT])
def test_a_timeout_never_confirms_a_stop(detail):
    talk = working().user("stop it").model(STOP)
    talk.take(news({"type": "stop_pending", "id": "t1", "text": detail}))
    report = json.loads(talk.dialog.messages[-1].content)
    assert report["status"] == "stopping"
    assert detail in report["where it got to"]
    talk.model(say("still waiting for confirmation"))
    assert "two of five done" in talk.take(news(STOPPED)).prompt


def test_a_task_can_finish_before_the_stop_arrives():
    talk = working().user("stop it").model(STOP)
    talk.take(news(DONE))
    assert json.loads(talk.dialog.messages[-1].content)["status"] == "waiting"


@pytest.mark.parametrize("progress", ["", STOPPED["text"]])
def test_a_start_after_a_stop_is_asked_about_once(progress):
    talk = working()
    talk.user("stop, make a script instead").model(STOP)
    talk.take(news({**STOPPED, "text": progress}))
    again = ToolCall(id="t2", name="start_task", arguments={"task": "a script"})
    talk.model(again, say("making the script"))
    assert talk.sent == [] and talk.spoken == [] and "start_task" not in talk.withheld
    again = again.model_copy(update={"id": "t3"})
    assert [m["id"] for m in talk.model(again).sent] == ["t3"]


def test_a_task_called_after_speech_is_dropped_when_set_so():
    for is_set in (True, False):
        talk = Talk(drop_tasks_after_speech=is_set)
        talk.user("nice weather today").model(say("it is"), START)
        assert bool(talk.sent or talk.dialog.tasks.running) is not is_set
        called = [call.id for call in talk.dialog.messages[2].tool_calls]
        assert called == (["say"] if is_set else ["say", "t1"])


class Checked:
    """A conversation with the question before a task, whose model answers each request with the next thing in script."""

    def __init__(self, *script: object) -> None:
        self.talk = Talk(task_check_question="{talk}\nasked?")
        self.script = list(script)
        self.requests: list[str] = []
        self.is_hanging = asyncio.Event()
        self.node = build(
            {"kind": "openai_chat", "base_url": "http://127.0.0.1:1", "model": "m"}
        )
        self.node.complete = self.complete

    async def complete(self, messages, tool_choice=None, without_tools=()):
        self.requests.append(messages[-1].content)
        answer = self.script.pop(0)
        if answer is None:
            self.is_hanging.set()
            await asyncio.Event().wait()
        elif isinstance(answer, Exception):
            raise answer
        elif isinstance(answer, str):
            delta = ChatDelta(content=answer)
        else:
            calls = []
            for index, call in enumerate(answer):
                assert call.name not in without_tools
                arguments = json.dumps(call.arguments)
                function = FunctionDelta(name=call.name, arguments=arguments)
                calls.append(ToolCallDelta(index=index, id=call.id, function=function))
            delta = ChatDelta(tool_calls=calls)
        yield ChatChoice(delta=delta, finish_reason="stop")

    async def user(self, text: str, *during: object) -> Talk:
        """The user speaks, and the dialog takes what the model's node makes of it."""
        self.talk.user(text)
        prompt = next(c for c in self.talk.outputs if c.format == MESSAGES)
        outputs = await drain(self.node, [prompt, *during])
        sent = []
        for chunk in outputs:
            sent += self.talk.take(chunk).outputs
        self.talk.outputs[:] = sent
        return self.talk


def test_new_conversations_can_reuse_a_model_call_id():
    first = asyncio.run(Checked([START], "有").user("make notes"))
    second = asyncio.run(Checked([START], "有").user("make notes"))
    first_id, second_id = first.sent[0]["id"], second.sent[0]["id"]
    assert first_id != second_id
    assert second.dialog.messages[-1].tool_call_id == START.id
    second.model(say("on it")).user("in English")
    assert second.sent[0]["id"] == second_id


def test_a_task_nobody_asked_for_is_not_started_and_not_promised():
    said = say("走累了就歇会儿")
    model = Checked([START, say("好，我去做")], "没有", [said])
    talk = asyncio.run(model.user("我今天好累"))
    assert talk.sent == [] and set(talk.spoken) == {"走累了就歇会儿"}
    assert model.requests[1] == "用户：我今天好累\nasked?"
    assert "has not asked for work" in model.requests[2]


def test_only_a_leading_task_call_can_pass_the_start_check():
    model = Checked([say("找照片确实麻烦"), START])
    talk = asyncio.run(model.user("我的照片散在三个地方，想找一张都找不到。"))
    assert not talk.sent and talk.dialog.tasks.running is None
    assert set(talk.spoken) == {"找照片确实麻烦"}
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    "reply,expected",
    [("Yes.", True), (" NO ", False), ("yes, but", None), ("not yes", None)],
)
def test_english_task_check_accepts_only_a_complete_decision(reply, expected):
    assert (
        asyncio.run(Checked(reply).node.is_work_asked("Did the user ask?")) is expected
    )


@pytest.mark.parametrize("reason", ["length", "tool_calls"])
def test_an_incomplete_yes_cannot_authorize_a_task(reason):
    model = Checked()

    async def incomplete(*args):
        yield ChatChoice(delta=ChatDelta(content="有"), finish_reason=reason)

    model.node.complete = incomplete
    assert asyncio.run(model.node.is_work_asked("用户要求执行任务了吗？")) is None


@pytest.mark.parametrize("words", ["嗯", "yes, write me a script"])
def test_a_task_the_user_asked_for_starts_after_one_question(words):
    model = Checked([START], "有")
    model.talk.user("照片好乱").model(say("要我整理吗？"))
    assert [m["type"] for m in asyncio.run(model.user(words)).sent] == ["start"]
    heard = f"用户：照片好乱\n助手：要我整理吗？\n用户：{words}\nasked?"
    assert model.requests[1:] == [heard]


@pytest.mark.parametrize(
    "answer", [None, httpx.ConnectError("refused"), "", "有点拿不准"]
)
def test_a_check_that_fails_has_the_user_asked_aloud(monkeypatch, answer):
    monkeypatch.setattr(generators, "TASK_CHECK_WAIT_S", 0.05)
    model = Checked([START], answer, [say("要我现在做吗？")])
    talk = asyncio.run(model.user("整理一下照片"))
    assert talk.sent == [] and set(talk.spoken) == {"要我现在做吗？"}
    assert "whether you should do it now" in model.requests[2]


def test_a_user_who_speaks_while_a_task_is_checked_keeps_it_from_starting():
    model = Checked([START], None)

    async def speaks() -> None:
        async with asyncio.timeout(2):
            await model.is_hanging.wait()
        model.talk.take(control_chunk(SPEECH_STARTED))
        [cut] = [c for c in model.talk.outputs if control_type(c) == INTERRUPT]
        await model.node.control(cut)

    assert asyncio.run(model.user("整理一下照片", speaks)).sent == []
    model.talk.take(control_chunk(SPEECH_STOPPED))
    talk = model.talk.user("算了，不用了")
    assert talk.prompt is not None and talk.sent == []


def test_the_tasks_profile_starts_chat_last_on_the_gpu_it_shares():
    profile = "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tasks/launch.yaml"
    services = yaml.safe_load(Path(profile).read_text())["services"]
    assert [service["name"] for service in services] == ["asr", "tts", "chat"]


def test_readback_uses_the_request_and_waits_for_audio_delivery():
    talk = Talk()
    talk.take(news({"type": "review_mode", "enabled": True}))
    talk.user("write two pages").model(START)
    assert talk.prompt is None and talk.sent[0]["type"] == "start"
    talk.take(news({"type": "review", "id": "t1", "text": "write two pages"}))
    assert not talk.sent and "write two pages" in talk.spoken[0]
    talk.take(control_chunk(TURN_DONE, turn=talk.dialog.reply_turn))
    assert talk.sent == [{"type": "readback", "id": "t1"}]
    talk.user("yes")
    assert not talk.sent and "cannot approve" in talk.prompt
    talk.model(say("Click Start."))
    talk.take(news({"type": "accepted", "id": "t1"}))
    assert talk.user("in English").sent == [
        {"type": "say", "id": "t1", "text": "in English"}
    ]


@pytest.mark.parametrize("played", [0, 250, 500])
def test_late_readback_cut_only_resets_an_unfinished_review(played):
    talk = Talk().take(news({"type": "review_mode", "enabled": True}))
    talk.user("write notes").model(START)
    request = news({"type": "review", "id": "t1", "text": "write notes"})
    talk.take(request)
    turn = talk.dialog.reply_turn
    point = control_chunk(
        REPLY_PROGRESS, turn=turn, text_end=len(talk.spoken[0]), audio_ms=500
    )
    asyncio.run(talk.dialog.control(point))
    assert talk.take(control_chunk(TURN_DONE, turn=turn)).sent == [
        {"type": "readback", "id": "t1"}
    ]
    cut = control_chunk(TRUNCATE, turn=turn, t_ms=played)
    expected = [{"type": "readback_cut", "id": "t1"}] if played < 500 else []
    assert talk.take(cut).sent == expected
    assert not talk.take(cut).sent
    talk.take(request)
    second = talk.dialog.reply_turn
    assert talk.take(control_chunk(TURN_DONE, turn=second)).sent == [
        {"type": "readback", "id": "t1"}
    ]
    assert not talk.take(cut).sent
    talk.take(news({"type": "accepted", "id": "t1"}))
    assert not talk.take(control_chunk(TRUNCATE, turn=second, t_ms=0)).sent


def test_a_truncated_readback_cannot_enable_start():
    talk = working()
    talk.take(news({"type": "review", "id": "t1", "text": "写两个文件。"}))
    assert talk.spoken[0] == "你刚才说的是“写两个文件。”确认无误，请点开始。"
    talk.take(
        control_chunk(
            TURN_DONE, turn=talk.dialog.reply_turn, **{dialog.REPLY_TRUNCATED: True}
        )
    )
    assert not talk.sent
    assert talk.user("stop").model(STOP).sent == [{"type": "stop", "id": "t1"}]


def test_voice_focus_cannot_change_during_a_stop_decision():
    talk = working().user("stop")
    assert not talk.take(news({"type": "focus", "id": "t2"})).sent
    assert talk.model(STOP).sent == [{"type": "stop", "id": "t1"}]


class Computer:
    """The user's computer at the other end of the link."""

    def __init__(self, port: int) -> None:
        self.address = f"wss://127.0.0.1:{port}/tasks"

    async def __aenter__(self) -> "Computer":
        self.socket = await connect(self.address, ssl=task_tls())
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.socket.close()

    async def hears(self, confirms: bool = True) -> dict:
        async with asyncio.timeout(2):
            message = json.loads(await self.socket.recv())
        if "mid" in message and confirms:
            await self.says(type="got", mid=message.pop("mid"))
        else:
            pass
        return message

    async def says(self, **message: object) -> None:
        await self.socket.send(json.dumps(message))


@pytest.fixture
def port(monkeypatch, task_identity) -> int:
    monkeypatch.setenv("SGLANG_TASK_PEM", task_identity)
    monkeypatch.setattr(task_link, "LINK", task_link.Link())
    for name, seconds in (
        ("CONNECT_WAIT_S", 0.05),
        ("STOP_WAIT_S", 0.1),
        ("PROGRESS_EVERY_S", 0.5),
        ("MAX_SILENCE_S", 1.5),
    ):
        monkeypatch.setattr(task_link, name, seconds)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


class Node:
    """A task_link node whose input stays open."""

    def __init__(self, port: int) -> None:
        self.node = build({"kind": "task_link", "port": port})
        self.inputs: asyncio.Queue = asyncio.Queue()
        self.outputs: asyncio.Queue = asyncio.Queue()

        async def stream():
            while True:
                yield await self.inputs.get()

        self.task = asyncio.ensure_future(
            self.node.process(stream(), self.outputs.put_nowait)
        )

    def sends(self, **message: object) -> None:
        self.inputs.put_nowait(TimedChunk(TEXT, 0, 0, 0, message, format=TASK_CALL))

    async def news(self) -> dict:
        async with asyncio.timeout(3):
            return (await self.outputs.get()).payload

    async def close(self) -> None:
        self.task.cancel()
        await asyncio.wait({self.task})
        await self.node.close()


def linked(test):
    """Run the test with an open link on a loop of its own."""

    def run(port: int) -> None:
        async def body() -> None:
            await task_link.open_link(task_link.TaskLinkConfig(port=port))
            await test(port)

        asyncio.run(body())

    run.__name__ = test.__name__
    return run


START_MESSAGE = {"type": "start", "id": "t1", "task": "make notes", "chat": []}


def test_task_link_requires_pairing(monkeypatch):
    monkeypatch.delenv("SGLANG_TASK_PEM", raising=False)
    with pytest.raises(ValueError, match="SGLANG_TASK_PEM"):
        asyncio.run(task_link.Link().open(0))


@linked
async def test_unpaired_client_does_not_replace_the_connected_computer(port):
    async with Computer(port) as computer:
        context = ssl.create_default_context(cafile=os.environ["SGLANG_TASK_PEM"])
        with pytest.raises((OSError, InvalidHandshake, ConnectionClosed, EOFError)):
            async with connect(computer.address, ssl=context):
                pytest.fail("accepted a connection without a client certificate")
        await computer.says(**DONE)
        assert await computer.hears() == {"type": "ack", "id": "t1"}


@linked
async def test_a_web_page_cannot_replace_the_computer(port):
    async with Computer(port) as computer:
        with pytest.raises(InvalidStatus) as rejected:
            async with connect(
                computer.address, ssl=task_tls(), origin="https://example.org"
            ):
                pytest.fail("accepted a browser connection")
        assert rejected.value.response.status_code == 403
        await computer.says(**DONE)
        assert await computer.hears() == {"type": "ack", "id": "t1"}


@linked
async def test_the_link_carries_a_task_and_tells_a_repeated_end_once(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        started = await computer.hears()
        assert started == {**START_MESSAGE, "conversation": started["conversation"]}
        node.sends(type="say", id="t1", text="in English")
        assert (await computer.hears())["text"] == "in English"
        await computer.says(type="progress", id="t1", text="day 1")
        assert "tell" not in await node.news()
        await computer.says(type="progress", id="t1", text="day 2 next", reply=True)
        assert (await node.news())["tell"] is True
        await computer.says(type="ask", id="t1", question="q7", text="Which city?")
        assert (await node.news())["type"] == "ask"
        node.sends(type="answer", id="t1", text="B")
        answer = {"type": "answer", "id": "t1", "question": "q7", "text": "B"}
        assert await computer.hears() == answer
        for _ in range(2):
            await computer.says(**DONE)
            assert await computer.hears() == {"type": "ack", "id": "t1"}
        assert await node.news() == DONE
        assert node.outputs.empty()
    await node.close()


@linked
async def test_a_start_without_a_computer_fails_in_words(port):
    node = Node(port)
    node.sends(**START_MESSAGE)
    end = await node.news()
    assert (end["type"], end["state"]) == ("end", "failed")
    await node.close()


@linked
async def test_what_the_computer_did_not_confirm_comes_again_in_order(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="ask", id="t1", question="q7", text="Which city?")
        assert (await node.news())["type"] == "ask"
        node.sends(type="answer", id="t1", text="B")
        node.sends(type="say", id="t1", text="in English")
        lost = [await computer.hears(confirms=False) for _ in range(2)]
    async with Computer(port) as computer:
        assert [await computer.hears(confirms=False) for _ in range(2)] == lost
        assert (await computer.hears())["type"] == "running"
        for sent in lost:
            await computer.says(type="got", mid=sent["mid"])
        await computer.says(**DONE)
        assert (await computer.hears())["type"] == "ack"
        assert await node.news() == DONE
        assert not task_link.LINK.unconfirmed
    await node.close()


@linked
async def test_a_computer_that_connects_replaces_the_one_before(port):
    node = Node(port)
    async with Computer(port) as before, Computer(port) as computer:
        with pytest.raises(ConnectionClosed):
            await before.hears()
        node.sends(**START_MESSAGE)
        assert (await computer.hears())["type"] == "start"
    await node.close()


@linked
async def test_a_task_the_computer_no_longer_knows_ends(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        assert (await computer.hears(confirms=False))["type"] == "start"
    async with Computer(port) as computer:
        # The old process may already have acted before its receipt was lost.
        assert await computer.hears() == {"type": "running", "id": "t1"}
        assert not task_link.LINK.unconfirmed
    async with Computer(port) as computer:
        assert await computer.hears() == {"type": "running", "id": "t1"}
        lost = {**DONE, "state": "failed"}
        await computer.says(**lost)
        assert await node.news() == lost
    await node.close()


@linked
async def test_a_lost_start_receipt_does_not_drop_a_pending_stop(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        assert (await computer.hears(confirms=False))["type"] == "start"
        node.sends(type="stop", id="t1")
        stop = await computer.hears(confirms=False)
        assert stop["type"] == "stop"
    async with Computer(port) as computer:
        assert await computer.hears(confirms=False) == stop
        await computer.says(type="got", mid=stop["mid"])
        assert await computer.hears() == {"type": "running", "id": "t1"}
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        report = await node.news()
        if report["type"] == "stop_pending":
            report = await node.news()
        assert report == STOPPED
    await node.close()


@linked
async def test_the_next_session_takes_over_a_task(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        await first.close()
        await computer.says(**DONE)
        assert await computer.hears() == {"type": "ack", "id": "t1"}
        second = Node(port)
        assert (await second.news())["type"] == "running"
        assert await second.news() == DONE
        await second.close()


@linked
async def test_rejections_after_the_end_follow_the_session_that_took_over(port):
    first, busy = Node(port), Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        busy.sends(**{**START_MESSAGE, "id": "t2"})
        await computer.hears()
        await computer.says(type="ask", id="t1", question="q7", text="Which city?")
        await first.news()
        first.sends(type="supplement", id="t1", question="q7", text="in English")
        first.sends(type="answer", id="t1", question="q7", text="Paris")
        first.sends(type="say", id="t1", text="two pages")
        pending = [await computer.hears(confirms=False) for _ in range(2)]
        assert "in English" in pending[0]["text"]
    await first.close()
    second = Node(port)
    assert (await second.news())["id"] == "t1"
    async with Computer(port) as computer:
        assert [await computer.hears(confirms=False) for _ in range(2)] == pending
        for _ in range(2):
            assert (await computer.hears())["type"] == "running"
        await computer.says(**DONE)
        assert await second.news() == DONE
        for sent in pending * 2:
            await computer.says(type="got", mid=sent["mid"], taken=False)
        await computer.says(**DONE)
        for _ in range(2):
            assert (await computer.hears())["type"] == "ack"
        assert first.outputs.empty() and busy.outputs.empty()
        assert await second.news() == {"type": "missed_answer", "id": "t1"}
        assert await second.news() == {
            "type": "untaken",
            "id": "t1",
            "text": "two pages",
        }
        assert second.outputs.empty()
    await second.close()
    await busy.close()


@linked
async def test_rejection_between_sessions_waits_for_the_owner_of_the_task(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        first.sends(type="say", id="t1", text="two pages")
        sent = await computer.hears(confirms=False)
        await first.close()
        await computer.says(type="got", mid=sent["mid"], taken=False)
        await computer.says(**DONE)
        assert (await computer.hears())["type"] == "ack"
        assert first.outputs.empty()
        second = Node(port)
        assert (await second.news())["type"] == "running"
        assert await second.news() == {
            "type": "untaken",
            "id": "t1",
            "text": "two pages",
        }
        assert await second.news() == DONE
        await second.close()


@linked
async def test_observing_a_stop_does_not_make_a_session_the_owner_of_late_words(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        first.sends(type="say", id="t1", text="two pages")
        sent = await computer.hears(confirms=False)
        first.sends(type="stop", id="t1")
        assert (await computer.hears())["type"] == "stop"
        await first.close()
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        second = Node(port)
        assert await second.news() == {
            **STOPPED,
            "type": "background_end",
            "task": START_MESSAGE["task"],
        }
        await computer.says(type="got", mid=sent["mid"], taken=False)
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        assert first.outputs.empty() and second.outputs.empty()
        await second.close()


@linked
async def test_readback_cut_supersedes_an_unconfirmed_readback(port):
    node = Node(port)
    try:
        async with Computer(port) as computer:
            node.sends(**START_MESSAGE)
            await computer.hears()
            await computer.says(type="review", id="t1", text="write notes")
            assert (await node.news())["type"] == "review"
            node.sends(type="readback", id="t1")
            before = await computer.hears(confirms=False)
            node.sends(type="readback_cut", id="t1")
            cut = await computer.hears(confirms=False)
            assert cut["type"] == "readback_cut"
            assert before["mid"] not in task_link.LINK.unconfirmed
        async with Computer(port) as computer:
            assert await computer.hears(confirms=False) == cut
            assert (await computer.hears())["type"] == "running"
            node.sends(type="readback", id="t1")
            assert (await computer.hears())["type"] == "readback"
            assert cut["mid"] not in task_link.LINK.unconfirmed
    finally:
        await node.close()


@linked
async def test_separate_work_can_ask_while_another_task_has_voice_focus(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        first = await computer.hears()
        await computer.says(type="review", id="t1", text="write a note")
        assert (await node.news())["type"] == "review"
        node.sends(type="say", id="t1", text="yes")
        node.sends(type="readback", id="t1")
        assert await computer.hears() == {"type": "readback", "id": "t1"}
        await computer.says(type="accepted", id="t1")
        assert (await node.news())["type"] == "accepted"
        await computer.says(type="detach", id="t1")
        node.sends(**await node.news())
        assert (await computer.hears())["type"] == "detach"
        assert (await node.news())["type"] == "detached"
        node.sends(**{**START_MESSAGE, "id": "t2"})
        second = await computer.hears()
        assert first["conversation"] != second["conversation"]
        await computer.says(type="ask", id="t1", text="Where?", question="q1")
        await computer.says(type="focus", id="t1")
        focus = await node.news()
        assert focus["type"] == "focus"
        node.sends(**focus)
        assert await computer.hears() == focus
        assert (await node.news())["id"] == "t1"
        assert (await node.news())["question"] == "q1"
        node.sends(type="answer", id="t1", question="q1", text="Paris")
        assert (await computer.hears())["text"] == "Paris"
        await computer.says(**{**DONE, "id": "t2"})
        assert (await node.news())["type"] == "background_end"
        assert await computer.hears() == {"type": "ack", "id": "t2"}
        node.sends(type="stop", id="t1")
        assert await computer.hears() == {"type": "stop", "id": "t1"}
    await node.close()


@linked
async def test_approval_while_disconnected_releases_readback_once(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="review", id="t1", text="write a note")
        assert (await node.news())["type"] == "review"
        node.sends(type="readback", id="t1")
        assert (await computer.hears())["type"] == "readback"
    async with Computer(port) as computer:
        assert await computer.hears() == {"type": "running", "id": "t1"}
        for _ in range(2):
            await computer.says(type="accepted", id="t1")
        await computer.says(type="progress", id="t1", text="drafting")
        assert (await node.news())["type"] == "accepted"
        assert (await node.news())["type"] == "progress"
        node.sends(type="say", id="t1", text="use English")
        assert (await computer.hears())["text"] == "use English"
    await node.close()


async def review_without_receipts(node: Node, computer: Computer) -> None:
    await computer.says(type="review_mode")
    assert (await node.news())["enabled"]
    node.sends(**START_MESSAGE)
    assert (await computer.hears(confirms=False))["type"] == "start_review"
    await computer.says(type="review", id="t1", text="make notes")
    assert (await node.news())["type"] == "review"
    node.sends(type="readback", id="t1")
    assert (await computer.hears(confirms=False))["type"] == "readback"


@linked
async def test_an_accepted_review_is_not_replayed_when_receipts_are_lost(
    port: int,
) -> None:
    node = Node(port)
    async with Computer(port) as computer:
        await review_without_receipts(node, computer)
        await computer.says(type="accepted", id="t1")
        assert (await node.news())["type"] == "accepted"
    async with Computer(port) as replacement:
        assert await replacement.hears() == {"type": "running", "id": "t1"}
        await replacement.says(**DONE)
        assert await node.news() == DONE
    await node.close()


@linked
async def test_reconnect_does_not_reoffer_a_cancelled_review(port: int) -> None:
    node = Node(port)
    async with Computer(port) as computer:
        await review_without_receipts(node, computer)
        node.sends(type="stop", id="t1")
        stop = await computer.hears(confirms=False)
        assert stop["type"] == "stop"
    async with Computer(port) as replacement:
        assert await replacement.hears(confirms=False) == stop
        assert await replacement.hears() == {"type": "running", "id": "t1"}
        await replacement.says(type="review", id="t1", text="make notes")
        await replacement.says(**STOPPED)
        assert await replacement.hears() == {"type": "ack", "id": "t1"}
        report = await node.news()
        if report["type"] == "stop_pending":
            report = await node.news()
        assert report == STOPPED
    await node.close()


@linked
async def test_reconnect_cannot_downgrade_a_reviewed_start(port):
    node = Node(port)
    async with Computer(port) as computer:
        await computer.says(type="review_mode")
        assert (await node.news())["enabled"]
        node.sends(**START_MESSAGE)
        start = await computer.hears(confirms=False)
    async with Computer(port) as replacement:
        replay = await replacement.hears(confirms=False)
        assert start == replay
        assert replay["type"] == "start_review"
        await replacement.says(type="got", mid=replay["mid"])
        assert (await replacement.hears())["type"] == "running"
        await replacement.says(
            type="end", id="t1", state="failed", text="review unavailable"
        )
        assert (await replacement.hears())["type"] == "ack"
        assert (await node.news())["type"] == "end"
        node.sends(**{**START_MESSAGE, "id": "t2"})
        assert (await replacement.hears())["type"] == "start_review"
    await node.close()


@linked
async def test_rejected_words_do_not_switch_tasks_after_reconnect(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        first.sends(type="say", id="t1", text="use English")
        sent = await computer.hears(confirms=False)
        first.sends(type="detach", id="t1")
        assert (await computer.hears())["type"] == "detach"
        assert (await first.news())["type"] == "detached"
        await first.close()
        second = Node(port)
        await computer.says(**DONE)
        assert (await second.news())["type"] == "background_end"
        for _ in range(2):
            await computer.says(type="got", mid=sent["mid"], taken=False)
        assert (await second.news())["type"] == "missed_update"
        await asyncio.sleep(0.05)
        assert second.outputs.empty() and first.outputs.empty()
        await second.close()


@linked
async def test_speech_crossing_a_new_question_waits_for_the_real_answer(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        question = dict(type="ask", id="t1", question="q1", text="Which city?")
        await computer.says(**question)
        assert await node.news() == question
        node.sends(type="say", id="t1", text="Use English")
        node.sends(type="answer", id="t1", question="q1", text="Paris")
        answer = await computer.hears()
        assert answer["type"] == "answer" and answer["question"] == "q1"
        assert answer["text"].startswith("Paris")
        assert answer["text"].count("Use English") == 1
    await node.close()


@linked
async def test_a_replaced_question_does_not_silently_drop_changes(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="ask", id="t1", question="q1", text="Where?")
        await node.news()
        await node.node.pass_on(
            dict(type="supplement", id="t1", question="q1", text="English")
        )
        await computer.says(type="ask", id="t1", question="q2", text="When?")
        assert (await node.news())["type"] == "missed_update"
        assert (await node.news())["question"] == "q2"
        node.sends(type="answer", id="t1", question="q2", text="Today")
        assert (await computer.hears())["text"] == "Today"
    await node.close()


@linked
async def test_supplements_survive_reconnect_and_only_answer_their_own_question(port):
    first = Node(port)
    question = {"type": "ask", "id": "t1", "question": "q7", "text": "去哪个城市？"}
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**question)
        await first.news()
        for text in ("用英文写", "只写两段"):
            await first.node.pass_on(
                dict(type="supplement", id="t1", question="q7", text=text)
            )
        await task_link.LINK.take(dict(type="progress", id="t1", text="old progress"))
        await first.close()
        second = Node(port)
        assert (await second.news())["type"] == "running"
        assert await second.news() == question
        second.sends(type="answer", id="t1", question="q7", text="苏州")
        answer = await computer.hears()
        assert answer["type"] == "answer" and answer["question"] == "q7"
        assert answer["text"].startswith("苏州")
        for text in ("用英文写", "只写两段"):
            assert answer["text"].count(text) == 1
        await computer.says(**{**question, "question": "q8"})
        await second.news()
        second.sends(type="answer", id="t1", question="q8", text="杭州")
        assert (await computer.hears())["text"] == "杭州"
        await second.close()


@linked
async def test_a_rejected_answer_cannot_start_a_new_task(port):
    """A late answer to a deletion question used to enable a fresh deletion task."""
    node = Node(port)
    talk = working()
    question = {"type": "ask", "id": "t1", "question": "q7", "text": "Delete it?"}
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**question)
        talk.take(news(await node.news())).model(say("Delete it?"))
        answer = talk.user("Delete it").model(ANSWER).sent[0]
        node.sends(**answer)
        sent = await computer.hears(confirms=False)
        await computer.says(**DONE)
        await computer.hears()
        talk.take(news(await node.news())).model(say("Done"))
        await computer.says(type="got", mid=sent["mid"], taken=False)
        talk.take(news(await node.news()))
        assert talk.prompt and "start_task" in talk.withheld
        assert not talk.model(START).sent
        node.sends(**answer)
        assert (await node.news())["type"] == "missed_answer"
    await node.close()


@linked
async def test_a_late_supplement_cannot_start_another_task(port):
    node = Node(port)
    talk = working()
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**DONE)
        assert await computer.hears() == {"type": "ack", "id": "t1"}
        result = await node.news()
        assert result == DONE
        talk.take(news(result)).model(say("Done"))
        node.sends(type="supplement", id="t1", question="q7", text="用英文写")
        notice = await node.news()
        assert notice == {"type": "missed_update", "id": "t1"}
        talk.take(news(notice))
        assert talk.prompt and "start_task" in talk.withheld
        assert not talk.model(START).sent
    await node.close()


@linked
async def test_the_next_session_hears_the_open_question(port):
    first = Node(port)
    question = {"type": "ask", "id": "t1", "question": "q7", "text": "Which city?"}
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**question)
        await first.news()
        await first.close()
        second = Node(port)
        assert (await second.news())["type"] == "running"
        assert await second.news() == question
        # Nothing else is told while it waits for the answer.
        with pytest.raises(TimeoutError):
            await second.news()
        await second.close()


@linked
async def test_a_session_with_a_task_of_its_own_takes_over_no_other(port):
    first, second = Node(port), Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        second.sends(**{**START_MESSAGE, "id": "t2"})
        await computer.hears()
        await first.close()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(1.3):
                await second.news()
        await computer.says(**{**DONE, "id": "t2"})
        assert (await second.news())["id"] == "t2"
        running = await second.news()
        assert (running["type"], running["id"]) == ("running", "t1")
    await second.close()


@linked
async def test_a_question_that_comes_again_is_not_asked_again(port):
    node = Node(port)
    question = {"type": "ask", "id": "t1", "question": "q7", "text": "Which city?"}
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**question)
        assert await node.news() == question
    async with Computer(port) as computer:
        assert (await computer.hears())["type"] == "running"
        await computer.says(**question)
        await asyncio.sleep(0.05)
        assert node.outputs.empty()
        node.sends(type="answer", id="t1", text="B")
        answer = await computer.hears(confirms=False)
        assert (answer["question"], answer["text"]) == ("q7", "B")
    # The computer repeats its question before the answer it lacks comes again.
    async with Computer(port) as computer:
        await computer.says(**question)
        await computer.says(**{**question, "question": "q8"})
        assert (await node.news())["question"] == "q8"
    await node.close()


@linked
async def test_a_stop_is_answered_even_when_no_report_comes(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        node.sends(type="stop", id="t1")
        assert [(await computer.hears())["type"] for _ in range(2)] == ["start", "stop"]
        assert (await node.news())["type"] == "stop_pending"
        await computer.says(**STOPPED)
        assert await node.news() == STOPPED
    await node.close()


@linked
async def test_progress_is_spoken_of_at_the_set_pace(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="progress", id="t1", text="day 1")
        assert "tell" not in await node.news()
        assert (await node.news())["tell"] is True
        # Even after the silence cap, do not repeat day 1 without a new fact.
        task_link.LINK.tasks["t1"].told_at -= 200
        await computer.says(type="progress", id="t1", text="day 1")
        assert "tell" not in await node.news()
        await asyncio.sleep(1.1)
        assert node.outputs.empty()
        await computer.says(type="progress", id="t1", text="day 2")
        assert "tell" not in await node.news()
        update = await node.news()
        assert update["tell"] and update["text"] == "day 2"
    await node.close()


@linked
async def test_progress_waits_for_the_computer_to_be_back(port):
    node = Node(port)
    progress = {"type": "progress", "id": "t1", "text": "day 1"}
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**progress)
        assert "tell" not in await node.news()
    await asyncio.sleep(1.7)
    assert node.outputs.empty()
    async with Computer(port) as computer:
        # The computer repeats its last word; it was not told yet, so it still is.
        await computer.says(**progress)
        assert "tell" not in await node.news()
        assert (await node.news())["tell"] is True
    await node.close()


@linked
async def test_progress_that_was_told_is_no_news_when_it_comes_again(port):
    task_link.MAX_SILENCE_S = 100
    node = Node(port)
    progress = {"type": "progress", "id": "t1", "text": "day 1"}
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(**progress)
        assert "tell" not in await node.news()
        assert (await node.news())["tell"] is True
    async with Computer(port) as computer:
        await computer.says(**progress)
        assert "tell" not in await node.news()
        with pytest.raises(TimeoutError):
            await node.news()
        await computer.says(**{**progress, "text": "day 2"})
        assert "tell" not in await node.news()
        assert (await node.news())["tell"] is True
    await node.close()


def test_early_transcript_does_not_change_a_running_task():
    talk = working()
    before = list(talk.dialog.messages)
    talk.take(early_transcript_chunk("use English"))
    assert talk.sent == []
    assert talk.dialog.messages == before
    talk.user("use English for the title")
    assert talk.sent == [
        {"type": "say", "id": "t1", "text": "use English for the title"}
    ]


@linked
async def test_reconnecting_voice_does_not_replay_review_after_end(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="review", id="t1", text="write a note")
        assert (await first.news())["type"] == "review"
        await first.close()
        ended = {**DONE, "state": "incomplete", "text": "check the files"}
        await computer.says(**ended)
        assert await computer.hears() == {"type": "ack", "id": "t1"}
        second = Node(port)
        assert (await second.news())["type"] == "running"
        assert await second.news() == ended
        await second.close()


@linked
async def test_offline_stop_supersedes_answer_and_words(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        await computer.says(type="ask", id="t1", question="q", text="Which city?")
        assert (await node.news())["type"] == "ask"
    await node.node.pass_on(dict(type="answer", id="t1", question="q", text="Paris"))
    await node.node.pass_on(dict(type="say", id="t1", text="Also make a copy"))
    await node.node.pass_on(dict(type="stop", id="t1"))
    async with Computer(port) as computer:
        assert await computer.hears() == {"type": "stop", "id": "t1"}
        assert await computer.hears() == {"type": "running", "id": "t1"}
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        report = await node.news()
        if report["type"] == "stop_pending":
            report = await node.news()
        assert report == STOPPED
        assert not task_link.LINK.unconfirmed
    await node.close()


@linked
async def test_offline_stop_drops_unconfirmed_review_and_readback(port):
    node = Node(port)
    async with Computer(port) as computer:
        await computer.says(type="review_mode")
        assert (await node.news())["enabled"]
        node.sends(**START_MESSAGE)
        assert (await computer.hears(confirms=False))["type"] == "start_review"
        await computer.says(type="review", id="t1", text="make notes")
        assert (await node.news())["type"] == "review"
        node.sends(type="readback", id="t1")
        assert (await computer.hears(confirms=False))["type"] == "readback"
    await node.node.pass_on(dict(type="stop", id="t1"))
    async with Computer(port) as computer:
        assert await computer.hears() == {"type": "stop", "id": "t1"}
        assert await computer.hears() == {"type": "running", "id": "t1"}
    await node.close()


@linked
async def test_page_stop_discards_late_rejection(port):
    node = Node(port)
    async with Computer(port) as computer:
        node.sends(**START_MESSAGE)
        await computer.hears()
        node.sends(type="say", id="t1", text="Append another row")
        sent = await computer.hears(confirms=False)
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        assert await node.news() == STOPPED
        await computer.says(type="got", mid=sent["mid"], taken=False)
        await computer.says(**STOPPED)
        assert (await computer.hears())["type"] == "ack"
        assert node.outputs.empty()
    await node.close()


@linked
async def test_next_session_hears_failed_stop(port):
    first = Node(port)
    async with Computer(port) as computer:
        first.sends(**START_MESSAGE)
        await computer.hears()
        first.sends(type="stop", id="t1")
        assert (await computer.hears())["type"] == "stop"
        await first.close()
        failed = dict(type="end", id="t1", state="failed", text="Cannot confirm stop")
        await computer.says(**failed)
        assert (await computer.hears())["type"] == "ack"
        second = Node(port)
        talk = Talk().take(news(await second.news()))
        assert talk.prompt and "Cannot confirm stop" in talk.prompt
        assert talk.dialog.tasks.running is None
        await second.close()


@linked
async def test_stop_while_waiting_for_a_computer_never_sends_start(port):
    task_link.CONNECT_WAIT_S = 2
    node = Node(port)
    node.sends(**START_MESSAGE)
    node.sends(type="say", id="t1", text="Save a copy")
    node.sends(type="stop", id="t1")
    await asyncio.sleep(0.01)
    async with Computer(port) as computer:
        node.sends(**{**START_MESSAGE, "id": "t2"})
        first = await computer.hears()
        assert (first["type"], first["id"]) == ("start", "t2")
        end = await node.news()
        assert (end["id"], end["state"]) == ("t1", "stopped")
        assert "t1" not in task_link.LINK.tasks
    await node.close()


@linked
async def test_pending_start_keeps_updates_until_connection(port):
    task_link.CONNECT_WAIT_S = 2
    node = Node(port)
    node.sends(**START_MESSAGE)
    node.sends(type="say", id="t1", text="Save a copy")
    await asyncio.sleep(0.01)
    async with Computer(port) as computer:
        assert (await computer.hears())["type"] == "start"
        assert (await computer.hears())["text"] == "Save a copy"
    await node.close()


def test_page_stop_discards_words_rejected_before_the_stop_report():
    talk = working().user("Save a copy")
    talk.take(untaken("Save a copy")).take(news(STOPPED))
    talk.model(say("OK"))
    talk.model(ToolCall(id="t2", name="start_task", arguments={"task": "Save a copy"}))
    assert not talk.sent
