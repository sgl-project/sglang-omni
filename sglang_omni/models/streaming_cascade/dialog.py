# SPDX-License-Identifier: Apache-2.0
"""The dialog kind: the conversation history and the turns."""

import base64
import json
import logging
import math
import re
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import Field

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.streaming_cascade.base import (
    AssistantToolCall,
    ChatMessage,
    ComponentConfig,
    FunctionCall,
    StreamComponent,
    control_chunk,
    early_transcript_withdrawn_chunk,
    messages_chunk,
    prefetch_chunk,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    EARLY_TRANSCRIPT,
    EARLY_TRANSCRIPT_WITHDRAWN,
    INTERRUPT,
    MAX_HISTORY_CHARS,
    REPLY_DELIVERED,
    REPLY_HEARD,
    REPLY_PROGRESS,
    REPLY_RETIRED,
    REPLY_SCREEN,
    REPLY_TRUNCATED,
    SPEECH_ERROR,
    SPEECH_ID,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    SPOKEN_TEXT_END,
    TASK_CALL,
    TASK_NEWS,
    TENTATIVE_BARGE_IN_GROUP_COMPLETE,
    TENTATIVE_BARGE_IN_GROUP_ID,
    TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID,
    TENTATIVE_BARGE_IN_REPLY_TURN,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT,
    TEXT_DELTA,
    TOOL_CALL,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    chunk_language,
    chunk_style,
    control_type,
)
from sglang_omni.proto.tools import (
    ToolCall,
    is_partial_call,
    tool_call_chunk,
    tool_calls_of,
)
from sglang_omni.scheduling.session import ChunkEmitter

if TYPE_CHECKING:
    from sglang_omni.models.streaming_cascade.config import ComponentGraphConfig
else:
    pass

logger = logging.getLogger(__name__)


def heard_prefix(
    progress: list[tuple[int, float]], heard_ms: float, text: str
) -> tuple[int, bool]:
    """The characters of text up to the last sentence boundary whose audio ends at or before heard_ms, and whether the listener heard past it into text the cut drops."""
    text_end, audio_ms = max(
        (
            (boundary, boundary_ms)
            for boundary, boundary_ms in progress
            if boundary_ms <= heard_ms
        ),
        default=(0, 0.0),
    )
    return text_end, heard_ms > audio_ms and bool(text[text_end:].strip())


# note (Haoling Pu): a short utterance or a noise ("嗯。", "Okay.") is often recognized in the wrong language, so it neither changes the session language nor leads the reply into its language.
MIN_LANGUAGE_WORDS = 3
MIN_LANGUAGE_CJK_CHARS = 3
CJK_CHAR = re.compile("[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
SHORT_UTTERANCE_NOTE = "Reply in {language}, the language of this conversation; the user's last message is too short to tell their language."
# note (Haoling Pu): a cut reply shown as is reads to the model as how it answers, and after a few interruptions it replies with fragments (#3063).
CUT_REPLY_NOTE = "A reply of yours that ends with … was cut off when the user interrupted it; answer the latest message in full."
# A second call of the speech tool while one is spoken is refused rather than queued or overlapped.
SPEECH_BUSY = "BUSY"
# note (Jingwen): only when a speech was cut, since a longer note of rules on every prompt took Qwen3.8-27B from 7 of 8 to 4 of 8 samples following a client's new instructions.
CUT_SPEECH_NOTE = 'A tool result of {"status": "interrupted", "heard_prefix": ...} means the user cut you off and heard only heard_prefix.'
# note (Jingwen): without this Qwen3.8-27B said the whole text again after a speech that failed part-way in 13 of 20 samples, and with it went on from heard_prefix in 20 of 20.
FAILED_SPEECH_NOTE = 'A tool result of {"status": "failed", "heard_prefix": ...} means your speech broke off after the user heard heard_prefix; say only what comes after it.'
# note (Jingwen): with thinking off Qwen3.8-27B called the speech tool in 12 of 24 first prompts without this and in 36 of 36 with it, and no prompt wording closed the gap. Every prompt uses it, so the model is never prompted once it has spoken for the utterance: with a silent tool or a silent action to choose instead, it repeated its answer after a completed speech in 10 of 49 and 22 of 50 samples.
SPEECH_TOOL_CHOICE = "required"
HISTORY_FULL = "conversation exceeds max_history_chars; open a new session"
# A task runs while the conversation goes on. What it says reaches the model as a user message in brackets, which says that the user did not say it.
MAX_TASK_TEXT_CHARS = 4000
PROGRESS_NOTE = "[The background task {task} is still running: {text}. The user did not say this and has not heard it. Tell the user how it is going in one short sentence, and nothing that this does not say. Do not read out commands, code or file paths: say what is being done.]"
REPLY_NOTE = "[The background task {task} has taken in what the user just said, and says: {text}. The user did not say this and has not heard it. Tell the user this in one short sentence; if you have just told the user the same thing, say only what is new in it.]"
QUESTION_NOTE = "[The background task {task} needs an answer from the user before it goes on. Question: {text}. The user did not say this and has not heard it. Ask the user this in one short sentence, and choose nothing for them.]"
# note (Ruilin Gao): the wording against names was measured with Inkling-2-Mini on results written to be hard to say: 2 of 36 spoken results held something a listener cannot follow, against 21 of 40 without it, and the model could still say a name when asked for it (25 of 31). Without a mark that something was sent, it said so in 0 of 18.
RESULT_NOTE = (
    "[The background task {task} {outcome}. The user did not say this and has not heard it. In its own words: {text}. {sent} "
    "Tell the user the outcome in one short sentence: what there is now, and what they must know or do, if anything. If you have just told them this, do not say it again: say in a few words what is new, or that this was all. How it was done is left out until they ask, and so is anything this does not say. Nothing can be started in this reply: do not say you will do more, and if something asked for is undone, say so and ask. "
    "Say in plain words what the thing is: no file names, no identifiers such as commit or order numbers, no web addresses, no code and no formulas. Never say that something is on the screen. When the user asks for a name or a number like these later, say it as it is.]"
)
OUTCOMES = {
    "waiting": "has come to rest",
    "incomplete": "ended before it was finished",
    "failed": "failed",
    "stopped": "was stopped",
    "refused": "was not accepted",
}
SENT = 'The code, table or text it made has already been sent to the user: say that you sent it ("代码发给你了", "I\'ve sent you the table").'
NOT_SENT = "Nothing was sent to the user: do not say that you sent or showed anything."
# note (Ruilin Gao): measured on single prompts: without it Qwen3.8-27B answered the utterance and left the result unsaid in 70 to 78% of 325 prompts; with it Inkling-2-Mini told it in 325 of 325.
UNSAID_RESULT_NOTE = "The user has not heard how the background task above ended. Answer what the user said, and also tell the user the task's outcome in a sentence."
LEFT_RESULT = "first how the earlier task ended, which the user has not heard, and then that you are on this one: both in one reply"
# note (Ruilin Gao): without a way to pass words on, Inkling-2-Mini answered "write them in English" by stopping the task and starting it again in 6 of 6 conversations; with the words passed on and this note in 0 of 4. The state it is shown was a step behind in 5 of 6 conversations, so it is told as the past and the task answers too.
PASSED_ON_NOTE = (
    "The background task {task} is still running; the last it said: {text}. What the user just said has also been passed to it, word for word: the task acts on it itself and reports back. "
    "So do not promise anything about the task and do not repeat the words to it; say a brief word, or answer yourself when it has nothing to do with the task. "
    'When the user asks how the task is going, tell them the last it said, as what it was doing a moment ago ("刚才在…"), and no more than that; when it has said nothing yet, say only that you are having a look ("我看一下"). Its own answer is told to the user as soon as it comes. '
    'The one exception: the task cannot end itself. When the user no longer wants it done at all, however they put it (for example "先不做这个了"), call {stop} instead of speaking: it goes on until you do, whatever you say.'
)
PENDING_QUESTION_NOTE = (
    'The task is waiting for an answer to "{question}". Nothing from this turn has been sent. '
    'The task cannot end itself. When the user no longer wants it done at all, however they put it (for example "先不做这个了"), call {stop} alone instead of speaking: it goes on until you do, whatever you say. '
    "If they answer, even with something other than the options, leave the choice to you, or change or add to what they want done, call {answer} first: nothing else takes their words to the task. "
    "For a pause, small talk, a question or an unclear reply, just speak to the user. Leave the question open."
)
UNTAKEN_NOTE = (
    "The background task had already ended when the user said: {text}. It did not get these words and nobody has acted on them, whatever you said about them. "
    "Answer them now: when they ask for work, call {start} first. Do not ask the user to say them again, and if you have answered them already, say no more than a word about them."
)
# note (Ruilin Gao): after its stop was answered, Inkling-2-Mini said "stopped" and started the same task again in 8 of 10 conversations, twice in other words; asked once more before a task starts, it no longer did.
START_AFTER_STOP = "not started yet: the user has just asked to stop a task. If what the user just said also asks for this as another task than the stopped one, call it again now and it starts. If not, do not call it: report only the status the computer has confirmed."
UNDECIDED = "not spoken: first decide about the task you were just asked about, then say what is true."
STOP_REPLY = "Report the confirmed outcome in one sentence."
STOP_WITH_PROGRESS = (
    'Say only that it stopped and repeat the progress in "where it got to" exactly. '
    "Keep both counts if given. Do not infer what remains or how many files were written."
)
STOP_WITHOUT_PROGRESS = (
    'For this stop, say only "停了。" or "Stopped." in the language of the conversation. '
    "Earlier updates are stale. Do not say what was or was not done."
)
STOP_PENDING = "Say that the stop was requested but has not been confirmed. Do not say the task stopped."
STOPPING = "Wait for the computer's reply to the stop request before speaking."


def tagged(content: str, style_starts: list[tuple[int, str]]) -> str:
    """The reply with the tag [style] back before the first text of each style it keeps."""
    for text_start, style in reversed(style_starts):
        if text_start < len(content):
            content = f"{content[:text_start]}[{style}] {content[text_start:]}"
        else:
            pass
    return content


def prompt_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """The history as the model reads it: a reply the listener cut ends with … under a system note, only such a reply ends with …, and a reply shows the style tags the model wrote in it; a speech the listener cut is explained by a system note too."""
    prompt: list[ChatMessage] = []
    notes: list[str] = []
    for message in messages:
        if message.role == "tool":
            prompt.append(message)
            is_failed = '"status": "failed"' in message.content
            note = FAILED_SPEECH_NOTE if is_failed else CUT_SPEECH_NOTE
            if message.is_cut and note not in notes:
                notes.append(note)
            else:
                pass
        elif message.is_cut:
            content = message.content.removesuffix("…")
            prompt.append(
                ChatMessage(
                    role="assistant",
                    content=f"{tagged(content, message.style_starts)}…",
                )
            )
            if CUT_REPLY_NOTE not in notes:
                notes.append(CUT_REPLY_NOTE)
            else:
                pass
        elif message.role == "assistant":
            # note (Haoling Pu): the model sometimes ends a finished reply with …, which would read as cut and was followed by an empty reply in a live run.
            content = message.content.rstrip().removesuffix("…")
            # note (Haoling Pu): decoding without a regex, under a prompt that asked for a tag only when a feeling fit, Qwen3.8-27B tagged 7 of 16 emotional turns of six-turn English conversations when its earlier replies were shown without their tags, against 16 of 16 with them.
            prompt.append(
                message.model_copy(
                    update={"content": tagged(content, message.style_starts)}
                )
            )
        else:
            prompt.append(message)
    if notes:
        prompt[0] = ChatMessage(
            role="system", content=" ".join([prompt[0].content, *notes])
        )
    else:
        pass
    return prompt


def joined_around(
    messages: list[ChatMessage], empty_reply_index: int
) -> list[ChatMessage]:
    before, after = messages[empty_reply_index - 1], messages[empty_reply_index + 1]
    if not before.said:
        # A task note is not part of the user's utterance.
        return [*messages[:empty_reply_index], *messages[empty_reply_index + 1 :]]
    else:
        pass
    joined = ChatMessage(
        role="user",
        content=f"{before.content} {after.content}",
        said=before.said + after.said,
        image_url=after.image_url or before.image_url,
    )
    return [
        *messages[: empty_reply_index - 1],
        joined,
        *messages[empty_reply_index + 2 :],
    ]


def image_url_of(chunk: TimedChunk) -> str | None:
    image = chunk.payload.get("image")
    if image is None:
        return None
    else:
        # note (wenyao): The realtime protocol admits a camera frame only as JPEG or PNG.
        media_type = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
        return f"data:{media_type};base64,{base64.b64encode(image).decode('ascii')}"


def without_images(messages: list[ChatMessage]) -> list[ChatMessage]:
    # note (wenyao): Only the newest user message keeps its frame: an older view of the camera answers nothing now, and every frame kept would go into each later prompt.
    return [
        (
            message.model_copy(update={"image_url": None})
            if message.image_url is not None
            else message
        )
        for message in messages
    ]


def message_chars(message: ChatMessage) -> int:
    """The characters an entry adds to the prompt: its text and the arguments of its calls, which hold the text of a speech."""
    return len(message.content) + sum(
        len(call.function.arguments) for call in message.tool_calls or ()
    )


def assistant_tool_call(call: ToolCall) -> AssistantToolCall:
    """A call as the history shows it; arguments the model did not write as a JSON object, which the chat template cannot render, show as none."""
    arguments = call.arguments if isinstance(call.arguments, dict) else {}
    return AssistantToolCall(
        id=call.id,
        function=FunctionCall(
            name=call.name, arguments=json.dumps(arguments, ensure_ascii=False)
        ),
    )


def tool_message(
    tool_call_id: str, result: dict[str, str | bool], is_cut: bool = False
) -> ChatMessage:
    return ChatMessage(
        role="tool",
        content=json.dumps(result, ensure_ascii=False),
        tool_call_id=tool_call_id,
        is_cut=is_cut,
    )


def chat_record(messages: list[ChatMessage], speech_tool: str) -> list[dict]:
    """Keep user speech and the audible part of each reply in conversation order."""
    record: list[dict] = []
    for index, message in enumerate(messages):
        texts = list(message.said)
        # Call IDs may repeat in later turns. Each call has one result in order.
        for offset, call in enumerate(message.tool_calls or (), start=1):
            if call.function.name != speech_tool or index + offset >= len(messages):
                continue
            else:
                result = messages[index + offset]
            if result.role != "tool" or result.tool_call_id != call.id:
                continue
            else:
                answer = json.loads(result.content)
            if answer.get("status") == "completed":
                texts.append(json.loads(call.function.arguments)["text"])
            elif answer.get("heard_prefix"):
                texts.append(f"{answer['heard_prefix']}…")
            else:
                pass
        record += [{"at": index, "role": message.role, "text": text} for text in texts]
    return record


def joined(earlier: str, text: str) -> str:
    """Combine pending replies without repeating identical text."""
    return text if earlier in ("", text) else f"{earlier}\n{text}"


TASK_WORDS_NOTE = (
    "同时要求停止当前任务时，优先停止，选 stop，绝不能把停止当成补充。"
    "只有追问旧结果时，绝不把它当成当前任务的回答或补充。"
    "如果同一句还补充当前任务或回答当前问题，先调用 answer_task，再口头回答旧结果。"
    "task_words 按原顺序逐字摘录当前任务的完整要求或答案，包含连接词、否定、条件和所有修改，不改写。"
    "只去掉追问旧结果的部分。语音识别可能把问号写成句号，仍须去掉旧问题。追问在中间时，前后两段分别摘录。"
    "例如“昨天的结果呢？另外，新稿不要删标题。”只摘录“另外，新稿不要删标题。”"
)


# Without a question mark, only recognize a short, standalone recall clause.
# Never guess where to split unpunctuated speech or remove an extra condition.
TASK_REFERENCE = r"(?:(?:第[零〇一二三四五六七八九十百两0-9]+|上一)(?:个任务|项任务|项|张表|份报告|份|个)|[甲乙丙丁]表)"
EARLIER_QUERY = re.compile(
    rf"(?:请问|那)?{TASK_REFERENCE}"
    r"(?:的)?(?:结果|进展|进度|结论)?(?:统计了几行|统计了多少行|有几行|有多少行|多少行|怎么样了?|如何|是什么|呢)"
)


# Repeated question words can specify a quantity or content in one instruction.
CORRELATIVE_REQUEST = re.compile(
    rf"{TASK_REFERENCE}(?:的)?(?:结果|结论)?(?:有(几行|多少行)\s*就保留\1|是什么\s*就写什么)"
)


# Some auxiliaries can also begin commands or names ("Do not edit", "Will Smith").
AMBIGUOUS_AUXILIARY = (
    r"(?:am|do|have|had|can|could|will|would|shall|should|may|might|must)(?:n['’]t)?\s+"
)

# A question can lose its punctuation in speech recognition. A proposal
# such as "How about Friday?" can still answer the current question.
OPEN_QUESTION = re.compile(
    r"^(?:who|what|when|where|why|which|how)\b(?!\s+about\b)"
    r"|^(?:is|are|was|were|does|did|has)(?:n['’]t)?\s+"
    rf"|^{AMBIGUOUS_AUXILIARY}(?:i|we)\b"
    rf"|^(?:(?:what|how)\s+about|{AMBIGUOUS_AUXILIARY}you\s+\w+\s+(?:me|us))\b"
    r".*\b(?:(?:task|result|progress|report|outcome)s?|the\s+\w+\s+ones?$)\b"
    rf"|^{TASK_REFERENCE}.*吗$|(?:了吗|了没|了没有|是多少|是什么)$",
    re.I,
)


def selected_task_words(text: str, parts: object) -> tuple[str, str]:
    """Split this turn into ordered, verbatim task clauses and the question left to answer."""
    if not isinstance(parts, list) or not parts:
        return "", ""
    else:
        cursor = 0
        selected = []
        gaps = []
    separators = " ，,。.!！;；\n"
    for part in parts:
        if not isinstance(part, str) or not any(c.isalnum() for c in part):
            return "", ""
        else:
            quote = part.strip()
            start = text.find(quote, cursor)
        if start < 0:
            return "", ""
        else:
            gaps.append(text[cursor:start])
            cursor = start + len(quote)
        if any(
            (
                EARLIER_QUERY.match(clause.strip())
                or OPEN_QUESTION.search(clause.strip())
            )
            and (
                re.search(r"[?？]", quote)
                or not CORRELATIVE_REQUEST.fullmatch(clause.strip())
            )
            for clause in re.split(r"[，,。.!！;；?？\n]", quote)
        ):
            return "", ""
        elif re.search(r"[?？]", quote):
            # A single choice may itself be a question, e.g. "How about Friday?"
            if (
                len(parts) == 1
                and quote == text
                and (
                    not re.match(AMBIGUOUS_AUXILIARY, quote, re.I)
                    or re.fullmatch(r"may\s+\d{1,2}\s*[?？]", quote, re.I)
                )
                and not re.search(r"[?？].*\w|[，,。!！;；].*[?？]", text, re.S)
            ):
                return text, ""
            else:
                return "", ""
        elif (
            cursor < len(text)
            and quote[-1] not in separators
            and text[cursor] not in separators
        ):
            return "", ""
        else:
            selected.append(text[start:cursor])
    tail = text[cursor:]
    if not tail.strip(separators):
        selected[-1] += tail
    else:
        gaps.append(tail)
    questions = []
    for gap in gaps:
        separated = bool(re.search(r"[，,。.!！;；\n]\s*$|^\s*[，,。.!！;；\n]", gap))
        # The model can omit a discourse marker, but not a separate condition.
        gap = re.sub(
            r"(?:^|(?<=[?？]))\s*(?:另外|对了|还有|also|and)\s*$",
            "",
            gap.strip(separators),
            flags=re.I,
        )
        if not gap:
            continue
        elif re.search(
            r"不要|不许|不得|不能|请勿|禁止|暂不|别再|先别|等我|确认后|除非|如果"
            r"|\b(?:do not|don't|never|unless|only if|until|without)\b",
            gap,
            re.I,
        ):
            # Missing punctuation can make a condition look like part of a question.
            return "", ""
        elif separated and EARLIER_QUERY.fullmatch(gap):
            questions.append(gap)
        elif gap.endswith(("?", "？")) and EARLIER_QUERY.fullmatch(
            re.sub(r"^(?:对了|另外|还有)[，,]\s*", "", gap[:-1])
        ):
            # A spoken aside may introduce a recall question, never a dropped condition.
            questions.append(gap)
        elif not gap.endswith(("?", "？")) or re.search(r"[，,。!！;；]|\.\s", gap):
            return "", ""
        else:
            questions.append(gap)
    return "\n".join(selected), "\n".join(questions)


@dataclass(kw_only=True)
class TaskQuestion:
    text: str
    delivery: Literal["pending", "asking", "heard"] = "pending"
    heard_turn: int | None = None
    # Only the user's own words can be submitted, and only for this question.
    user_reply: str = ""
    question_id: str = ""


@dataclass(kw_only=True)
class Task:
    """Track progress separately from direct replies, which take priority when speaking."""

    id: str
    text: str
    progress: str
    reply: str = ""
    is_due: bool = False
    told: str = ""
    told_turn: int | None = None
    told_complete: bool = False
    question: TaskQuestion | None = None
    awaiting_start: bool = False
    readback: str = ""
    readback_turn: int | None = None
    pending_update: str = ""


@dataclass(frozen=True)
class TaskResult:
    prompt: str
    result: str


@dataclass(kw_only=True)
class TaskTalk:
    """A conversation can start new work while a previous stop report is pending."""

    running: Task | None = None
    stopping: Task | None = None
    # A late stop report can update the tool response until the dialog moves on.
    stop_entry: int | None = None
    review_mode: bool = False
    stop_speech: str = ""
    # Results move into history before the listener necessarily hears them.
    results: list[str | TaskResult] = field(default_factory=list)
    # Only user fragments are stable across late cuts and history compaction.
    prior_user_lines: int = 0
    has_prior_result: bool = False
    clarify_turn: int | None = None
    recall_turn: int | None = None
    summary_turn: int | None = None
    one_per_line: bool = False
    saved_locally: bool = False
    has_unsaid_result: bool = False
    result_turn: int | None = None
    # A task can finish while a user message is still in transit.
    untaken: list[str] = field(default_factory=list)
    # Only a user turn can authorize task actions.
    may_act: bool = False
    # Prevent a stop from immediately restarting the same task.
    has_stopped: bool = False
    asked_turn: int | None = None
    # Classification can outlive the question, the task or the user's turn.
    classifying_turn: int | None = None
    unsent_notice: str = ""


@dataclass(kw_only=True)
class Speech:
    """The text being spoken and the tool entry that answers its call."""

    text: str
    entry_index: int
    is_text_complete: bool = False


# The arguments of a call up to the opening quote of its text value, with any scalar arguments written before it.
TEXT_VALUE_START = re.compile(
    r'\s*\{(?:\s*"(?:[^"\\]|\\.)*"\s*:\s*(?:"(?:[^"\\]|\\.)*"|[^,{}\[\]"]+)\s*,)*\s*"text"\s*:\s*"'
)
HIGH_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}")


class SpokenTextReader:
    """Reads the text value out of a speech call's arguments while the model is still writing them."""

    def __init__(self) -> None:
        self.raw = ""
        self.text = ""
        self.read_end: int | None = None
        self.is_closed = False

    def feed(self, fragment: str) -> bool:
        """Append decoded text and return true once, at the closing quote of its JSON value."""
        if self.is_closed:
            return False
        else:
            pass
        self.raw += fragment
        if self.read_end is None:
            match = TEXT_VALUE_START.match(self.raw)
            if match is None:
                return False
            else:
                self.read_end = match.end()
        else:
            pass
        end = self.read_end
        # Where the first half of a character written as two escapes begins, while its second half may still be on its way.
        held: int | None = None
        while not self.is_closed:
            if end >= len(self.raw):
                break
            elif self.raw[end] == '"':
                self.is_closed = True
            else:
                if self.raw[end] != "\\":
                    step = 1
                elif self.raw[end + 1 : end + 2] == "u":
                    step = 6
                else:
                    step = 2
                if end + step > len(self.raw):
                    break
                else:
                    is_high = step == 6 and HIGH_SURROGATE_ESCAPE.match(
                        self.raw, end, end + 6
                    )
                    held = end if is_high else None
                    end += step
        if held is not None and not self.is_closed:
            end = held
        else:
            pass
        try:
            self.text += json.loads(f'"{self.raw[self.read_end : end]}"')
        except json.JSONDecodeError:
            self.is_closed = True
            return False
        self.read_end = end
        return self.is_closed


class DialogConfig(ComponentConfig):
    """Conversation history; one messages chunk per answered utterance.

    speech_tool names the tool the generator speaks through; without it the synthesizer reads the generator's text. max_inferences_per_utterance bounds how many times the model is prompted for one utterance, so calls that keep being refused or failing cannot go on forever.
    """

    kind: Literal["dialog"] = "dialog"
    system_prompt: str = "You are a helpful voice assistant. Answer concisely."
    language: str = ""
    max_history_chars: int = Field(default=MAX_HISTORY_CHARS, gt=0)
    max_text_chars: int = Field(default=16000, gt=0)
    speech_tool: str | None = None
    max_inferences_per_utterance: int = Field(default=4, gt=0)
    start_task_tool: str | None = None
    stop_task_tool: str | None = None
    answer_task_tool: str | None = None
    classify_task_replies: bool = False
    # note (Ruilin Gao): once a conversation has had tasks, Inkling-2-Mini makes up more in small talk. 166 of 167 were called after the speech of the same reply, and none of the 110 the user asked for was.
    drop_tasks_after_speech: bool = False
    # Asked of the model before its call starts a task, with the last things said as {talk}: "有" starts it. A start after a speech cannot be taken back, so drop_tasks_after_speech goes with it.
    task_check_question: str = ""


@dataclass
class PendingAutomaticInput:
    group_id: int
    parts: list[str] = field(default_factory=list)
    language: str | None = None
    image_url: str | None = None


class Dialog(StreamComponent):
    """Turns final transcripts into prompts and records the replies.

    Each final transcript opens the next turn with turn.queued. An utterance
    that arrives while a reply is running waits for the turn.done of that
    reply's turn, so history always alternates user and assistant. Speech
    over a reply, or an interrupt control, ends the reply: the dialog
    emits interrupt for the reply's turn to the nodes that take it as a
    control and publishes turn.interrupted; reply.progress controls from
    the synthesizer tell it how much of the reply was spoken. The interrupted
    reply stays in the history only up to the last sentence whose audio the
    graph delivered (reply.delivered), and a client truncate of that
    reply's turn moves the cut back to what the listener heard; from then on
    each cut is published as reply.heard. In a graph that sends audio, the
    next reply after an interrupted one begins once the delivered audio or a
    truncate bounds the cut, so its prompt holds what could have been heard of
    it, and these reports keep cutting the ended reply until a later reply
    ends, other than one interrupted before its first text, so one that
    arrives after the next reply began still cuts the history later prompts
    read. A reply the history keeps nothing of leaves no entry once an
    utterance follows it, and that utterance joins the user message the reply
    answered. A clear utterance carries the language the recognizer heard.
    A shorter utterance leaves that remembered language unchanged and carries
    the configured language when set, otherwise the remembered language; when
    the recognizer heard another language in it, or named none while a
    language is configured, that turn's latest user message asks for a reply
    in the language it carries. A replacement adopts the history, the open
    reply and the waiting utterances, so new settings apply at once and reach
    the next prompt.

    A reply whose deltas carry a style shows the model, in later prompts,
    the tag [style] before the first text of each style; the history,
    its cuts and their offsets count only the reply text.

    Speech that started after an utterance ended and has not stopped when
    the utterance's reply begins is speech over that reply, so the reply
    ends as soon as it begins.

    With a speech_tool, the model speaks by calling it: the dialog hands the
    one call it accepts to the synthesizer, the Session speaks one at a time
    and every other call is answered at once with an error. Each speech is a
    turn, so the turn fence, the paced turn.done, the reply's audio timeline
    and the client's truncate all apply to it as to a reply. The call's answer
    enters the history as {"status": "interrupted", "heard_prefix": ...}
    until the speech ends, and every later report of what was heard rewrites
    it, so the next prompt holds the last known position. Every prompt
    requires a tool call, so the model speaks once for an utterance and is not
    prompted again when that speech completes: it reads the answer in the
    prompt for the next utterance. It is prompted again, with no turn
    announced, only when a call was refused or its speech failed, unless the
    user is speaking or an utterance waits; the turn is announced only if the
    model then speaks. The speech starts with the first words of the call's
    text while the model still writes the rest. Text outside a call is not
    spoken. A turn with no call ends silently. The closing quote of text
    ends the synthesizer's input, even if the model is still writing screen.
    Only a token budget that cuts the speech itself flags its turn.done with
    REPLY_TRUNCATED and its answer with "truncated". New instructions are
    repeated beside the next utterance in its prompt only, since a long past
    speech otherwise outweighs them.

    The conversation addresses one task at a time. Other tasks can continue in the background. The selected task receives the spoken history at startup. Once another task has ended, profiles with reply classification send only explicit changes to the running task. While a question is open, the model can submit the current transcript verbatim or leave the question open. Announcements wait for a gap in speech and cannot start or stop tasks.
    """

    def __init__(self, config: DialogConfig) -> None:
        self.config = config
        self.emit: ChunkEmitter | None = None
        self.messages = [ChatMessage(role="system", content=config.system_prompt)]
        # Waiting utterances as (turn, transcript, language, image URL, automatic group).
        self.waiting: deque[tuple[int, str, str | None, str | None, int | None]] = (
            deque()
        )
        self.tentative_barge_in = False
        self.reply_origin_group_id: int | None = None
        self.pending_automatic_input: PendingAutomaticInput | None = None
        self.unresolved_automatic_groups: set[int] = set()
        self.last_consumed_automatic_final_id = 0
        self.reply: list[str] | None = None
        # note (Haoling Pu): the open reply's style changes, each as (characters of the reply before it, style).
        self.reply_style_starts: list[tuple[int, str]] = []
        self.reply_turn = 0
        self.turns = 0
        self.prefetched_turn: int | None = None
        # note (Ying Zhou): The next prompt needs the full call even when its audio ends before its screen arrives.
        self.speech: Speech | None = None
        # The latest turn the client was told about; a prompt after a speech stays unannounced until the model speaks.
        self.announced_turn = 0
        self.should_follow_up = False
        self.inference_count = 0
        # Reads the text of the call the model is writing; None between calls.
        self.text_reader: SpokenTextReader | None = None
        # note (Jingwen): with a long past speech in the history and a call required, Qwen3.8-27B followed a client's new instructions in 3 of 12 samples, and in 10 of 12 with them repeated beside the next utterance.
        self.has_new_instructions = False
        # Reply audio produced so far as (characters of the reply text with audio, audio ms), one entry per spoken sentence, for truncating an interrupted reply to what was heard.
        self.progress: list[tuple[int, float]] = []
        # note (luojiaxuan): The ended reply a truncate, its delivered audio or its progress may still cut, as (turn, history index), until a later reply ends, other than one interrupted before its first text, or its entry leaves the history.
        self.truncatable: tuple[int, int] | None = None
        # Note (Junnan Li): The ended reply's full text, the reply audio the graph delivered (unknown, or all of it once the reply is done) and the last truncate's heard position, so progress that arrives later re-cuts it.
        self.truncatable_text = ""
        self.truncatable_style_starts: list[tuple[int, str]] = []
        # note (Haoling Pu): an interrupted reply was cut even when the listener heard all the text it had produced.
        self.is_truncatable_interrupted = False
        # note (luojiaxuan): The ended reply's progress, which keeps arriving while the next reply runs.
        self.truncatable_progress: list[tuple[int, float]] = []
        self.delivered_ms: float | None = math.inf
        self.heard_ms: float | None = None
        self.language: str | None = None
        # note (luojiaxuan): From a speech.started to the speech.stopped or commit that ends the utterance; the node that reports speech also stops it at the end of the input.
        self.is_user_speaking = False
        # note (luojiaxuan): Whether the graph reports the audio it delivered of a reply this dialog interrupts; a graph without audio does not.
        self.awaits_delivery = True
        # From the end of an utterance to its transcript.
        self.awaits_transcript = False
        self.tasks = TaskTalk()

    def place(self, settings: "ComponentGraphConfig", name: str) -> None:
        self.awaits_delivery = bool(settings.delivery_reporters(name))

    def adopt(self, previous: StreamComponent) -> None:
        if isinstance(previous, Dialog):
            self.emit = previous.emit
            self.messages = [self.messages[0], *previous.messages[1:]]
            self.waiting = previous.waiting
            self.reply = previous.reply
            self.reply_style_starts = previous.reply_style_starts
            self.reply_turn = previous.reply_turn
            self.reply_origin_group_id = previous.reply_origin_group_id
            self.tentative_barge_in = previous.tentative_barge_in
            self.pending_automatic_input = previous.pending_automatic_input
            self.unresolved_automatic_groups = previous.unresolved_automatic_groups
            self.last_consumed_automatic_final_id = (
                previous.last_consumed_automatic_final_id
            )
            self.turns = previous.turns
            self.prefetched_turn = previous.prefetched_turn
            self.speech = previous.speech
            self.announced_turn = previous.announced_turn
            self.should_follow_up = previous.should_follow_up
            self.inference_count = previous.inference_count
            self.text_reader = previous.text_reader
            self.has_new_instructions = (
                previous.has_new_instructions
                or self.config.system_prompt != previous.config.system_prompt
            )
            self.progress = previous.progress
            self.truncatable = previous.truncatable
            self.truncatable_text = previous.truncatable_text
            self.truncatable_style_starts = previous.truncatable_style_starts
            self.is_truncatable_interrupted = previous.is_truncatable_interrupted
            self.truncatable_progress = previous.truncatable_progress
            self.delivered_ms = previous.delivered_ms
            self.heard_ms = previous.heard_ms
            self.language = previous.language
            self.is_user_speaking = previous.is_user_speaking
            self.awaits_transcript = previous.awaits_transcript
            self.tasks = previous.tasks
        else:
            pass

    def state_bytes(self) -> int:
        chars = sum(
            message_chars(message) + len(message.image_url or "")
            for message in self.messages
        )
        chars += sum(
            len(text) + len(image_url or "")
            for _, text, _, image_url, _ in self.waiting
        )
        pending = self.pending_automatic_input
        if pending is not None:
            chars += sum(len(text) for text in pending.parts)
            chars += len(pending.image_url or "")
        else:
            pass
        chars += sum(len(part) for part in self.reply or ())
        return chars * 4

    def is_reply(self, chunk: TimedChunk) -> bool:
        return self.reply is not None and chunk.turn == self.reply_turn

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        async for chunk in inputs:
            self.handle(chunk)
            self.respond_to_waiting()

    async def control(self, event: TimedChunk) -> None:
        if (
            control_type(event) == INTERRUPT
            and self.reply is not None
            and (event.turn is None or event.turn == self.reply_turn)
        ):
            self.interrupt_reply()
            self.respond_to_waiting()
        elif control_type(event) == REPLY_PROGRESS:
            boundary = (
                int(event.payload["text_end"]),
                float(event.payload["audio_ms"]),
            )
            if self.truncatable is not None and event.turn == self.truncatable[0]:
                self.truncatable_progress.append(boundary)
                self.truncate()
            elif self.reply is not None and event.turn == self.reply_turn:
                self.progress.append(boundary)
            else:
                pass
        else:
            pass

    def handle(self, chunk: TimedChunk) -> None:
        assert self.emit is not None
        if chunk.format == TRANSCRIPT_FORMAT and chunk.payload["is_final"]:
            self.awaits_transcript = False
            if (
                self.tentative_barge_in
                and TENTATIVE_BARGE_IN_SPEECH_IDS in chunk.payload
            ):
                self.handle_automatic_final(chunk, image_url_of(chunk))
            else:
                self.queue_input(
                    str(chunk.payload["text"]).strip(),
                    chunk_language(chunk),
                    image_url_of(chunk),
                )
        elif control_type(chunk) == EARLY_TRANSCRIPT:
            text = str(chunk.payload["text"]).strip()
            if (
                self.can_start_reply
                and not self.waiting
                and self.config.start_task_tool is None
                and text
                and self.refusal(text) is None
            ):
                self.prefetched_turn = self.turns + 1
                utterance = self.utterance_prompt(
                    self.prefetched_turn,
                    text,
                    chunk_language(chunk),
                    image_url_of(chunk),
                    final=False,
                )
                self.emit(prefetch_chunk(utterance))
            else:
                pass
        elif control_type(chunk) == EARLY_TRANSCRIPT_WITHDRAWN:
            self.emit(early_transcript_withdrawn_chunk())
        elif chunk.format == TEXT_DELTA and self.is_reply(chunk):
            style = chunk_style(chunk)
            if style is not None and (
                not self.reply_style_starts or self.reply_style_starts[-1][1] != style
            ):
                self.reply_style_starts.append(
                    (sum(len(part) for part in self.reply), style)
                )
            else:
                pass
            self.reply.append(str(chunk.payload["text"]))
            if sum(len(part) for part in self.reply) > self.config.max_text_chars:
                raise ValueError("reply exceeds max_text_chars")
            else:
                pass
        elif (
            chunk.format == TOOL_CALL
            and chunk.turn == self.reply_turn
            and (self.reply is not None or self.speech is not None)
        ):
            if is_partial_call(chunk):
                self.stream_speech(tool_calls_of(chunk)[0])
            else:
                self.start_speech(
                    tool_calls_of(chunk), chunk.payload.get(REPLY_TRUNCATED) is True
                )
        elif control_type(chunk) == TURN_DONE and self.is_reply(chunk):
            if self.speech is not None:
                self.end_speech(chunk)
            elif self.config.speech_tool is not None:
                self.end_silent_inference()
            else:
                reply = "".join(self.reply)
                self.messages.append(
                    ChatMessage(
                        role="assistant",
                        content=reply,
                        style_starts=self.reply_style_starts,
                    )
                )
                self.end_reply(len(self.messages) - 1, reply, self.reply_style_starts)
        elif chunk.format == TASK_NEWS:
            self.take_news(chunk.payload)
        elif control_type(chunk) == SPEECH_STARTED:
            if self.tentative_barge_in and SPEECH_ID in chunk.payload:
                if chunk.payload[SPEECH_ID] > self.last_consumed_automatic_final_id:
                    self.unresolved_automatic_groups.add(
                        chunk.payload[TENTATIVE_BARGE_IN_GROUP_ID]
                    )
                else:
                    pass
            else:
                self.is_user_speaking = True
                if self.reply is not None:
                    self.interrupt_reply()
                else:
                    pass
        elif control_type(chunk) in (SPEECH_STOPPED, COMMIT):
            self.is_user_speaking = False
            # With tentative barge-in the unresolved groups say that a transcript is still to come, and this may arrive after it.
            self.awaits_transcript = not self.tentative_barge_in
        elif (
            control_type(chunk) == REPLY_DELIVERED
            and self.truncatable is not None
            and chunk.turn == self.truncatable[0]
        ):
            self.delivered_ms = float(chunk.payload["audio_ms"])
            self.truncate()
        elif control_type(chunk) == TRUNCATE:
            # note (luojiaxuan): A truncate without a turn names the latest reply, which may have begun after the one a truncate can still cut.
            turn = self.announced_turn if chunk.turn is None else chunk.turn
            if self.truncatable is not None and turn == self.truncatable[0]:
                self.heard_ms = float(chunk.payload["t_ms"])
                self.truncate()
            else:
                logger.info(
                    "truncate of turn %s ignored: the reply that can still be cut is %s",
                    chunk.turn,
                    None if self.truncatable is None else self.truncatable[0],
                )
        else:
            pass

    def handle_automatic_final(
        self,
        chunk: TimedChunk,
        image_url: str | None,
    ) -> None:
        assert self.emit is not None
        payload = chunk.payload
        speech_ids = payload[TENTATIVE_BARGE_IN_SPEECH_IDS]
        group_id = payload[TENTATIVE_BARGE_IN_GROUP_ID]
        self.last_consumed_automatic_final_id = speech_ids[-1]
        pending = self.pending_automatic_input
        if pending is None:
            pending = PendingAutomaticInput(group_id=group_id)
            self.pending_automatic_input = pending
        else:
            assert pending.group_id == group_id
        text = payload["text"].strip()
        language = chunk_language(chunk)
        if text:
            pending.parts.append(text)
            if language is not None:
                pending.language = language
            else:
                pass
            if image_url is not None:
                pending.image_url = image_url
            else:
                pass
        else:
            pass
        combined = " ".join(pending.parts)
        if len(combined) > self.config.max_text_chars:
            raise ValueError("transcript exceeds max_text_chars")
        else:
            pass
        target_reply_turn = payload.get(TENTATIVE_BARGE_IN_REPLY_TURN)
        is_later_input = (
            self.reply_origin_group_id is None or group_id > self.reply_origin_group_id
        )
        if combined and self.reply is not None and is_later_input:
            if target_reply_turn is None or self.reply_turn >= target_reply_turn:
                self.interrupt_reply()
            else:
                pass
        else:
            pass
        if not payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE]:
            self.unresolved_automatic_groups.add(group_id)
            return
        else:
            pass
        self.pending_automatic_input = None
        self.unresolved_automatic_groups.discard(group_id)
        if combined:
            self.queue_input(
                combined,
                pending.language,
                pending.image_url,
                origin_group_id=group_id,
            )
        else:
            pass

    def queue_input(
        self,
        text: str,
        language: str | None,
        image_url: str | None,
        *,
        origin_group_id: int | None = None,
    ) -> None:
        assert self.emit is not None
        self.turns += 1
        self.waiting.append((self.turns, text, language, image_url, origin_group_id))
        fields = (
            {}
            if origin_group_id is None
            else {TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID: origin_group_id}
        )
        self.emit(control_chunk(TURN_QUEUED, turn=self.turns, **fields))

    def end_reply(
        self, entry_index: int, text: str, style_starts: list[tuple[int, str]]
    ) -> None:
        """The reply with this text reached the client whole; until a later reply ends, a truncate can still cut its history entry."""
        self.truncatable = (self.reply_turn, entry_index)
        self.truncatable_text = text
        self.truncatable_style_starts = style_starts
        self.is_truncatable_interrupted = False
        self.truncatable_progress, self.progress = self.progress, []
        self.delivered_ms = math.inf
        self.heard_ms = None
        self.reply = None

    def speech_call_error(self, call: ToolCall, is_busy: bool) -> str | None:
        """Why the call cannot be spoken; None when it can."""
        text = call.arguments.get("text") if isinstance(call.arguments, dict) else None
        if call.name != self.config.speech_tool:
            return f"unknown tool {call.name}"
        elif is_busy:
            return SPEECH_BUSY
        elif self.deciding_reply():
            return "First classify the user's words with answer_task."
        elif (
            self.tasks.recall_turn == self.reply_turn
            and isinstance(text, str)
            and re.search(r"[?？]", text)
        ):
            return "Answer only the earlier question. Do not ask the pending question again."
        elif self.tasks.clarify_turn == self.reply_turn:
            return "The change was not sent. Ask for the complete change before confirming."
        elif self.tasks.stop_entry is not None:
            return STOPPING
        elif self.tasks.asked_turn == self.reply_turn:
            return UNDECIDED
        elif not isinstance(text, str) or not text.strip():
            return "text must be a non-empty string"
        elif len(text) > self.config.max_text_chars:
            return f"text exceeds {self.config.max_text_chars} characters"
        else:
            return None

    def keep_result_facts(self, call: ToolCall) -> ToolCall:
        if call.name != self.config.speech_tool or not isinstance(call.arguments, dict):
            return call
        else:
            pass
        text = call.arguments.get("text")
        if not isinstance(text, str):
            return call
        else:
            pass
        corrected = text
        if self.tasks.one_per_line:
            corrected = re.sub(
                r"(^|[，,。；;]\s*)([二两三四五六七八九十百0-9]+条)一行(?=[，,。；！、\s]|$)",
                r"\1\2，每条一行",
                corrected,
            )
        else:
            pass
        if self.tasks.saved_locally:
            corrected = re.sub(
                r"(?<![没未不别要])(?:已(?:经)?)?发给你了(?=[，,。；！\s]|$)",
                "已保存",
                corrected,
            )
        else:
            pass
        if corrected == text:
            return call
        else:
            pass
        return call.model_copy(
            update={"arguments": {**call.arguments, "text": corrected}}
        )

    def start_speech(self, calls: list[ToolCall], is_truncated: bool) -> None:
        """Record the model's calls and speak the first one that can be; any other is answered at once, so the next prompt holds one answer per call."""
        # note (Ying Zhou): A card we cannot display must not consume the next prompt's history budget.
        for call in calls:
            arguments = call.arguments
            if call.name != self.config.speech_tool or not isinstance(arguments, dict):
                continue
            else:
                screen = arguments.get("screen")
            if "screen" in arguments and (
                not isinstance(screen, str)
                or len(screen) > self.config.max_text_chars
                or not screen.strip()
            ):
                call.arguments = {
                    key: value for key, value in arguments.items() if key != "screen"
                }
            else:
                pass
        self.text_reader = None
        if self.tasks.summary_turn == self.reply_turn:
            # A local preview does not mean a file was sent elsewhere.
            # Correct the spoken call and its history before emitting audio.
            calls = [self.keep_result_facts(call) for call in calls]
        else:
            pass
        names = [call.name for call in calls]
        if self.config.drop_tasks_after_speech and self.config.speech_tool in names:
            spoke_at = names.index(self.config.speech_tool)
            calls = [
                call
                for index, call in enumerate(calls)
                if index < spoke_at or call.name != self.config.start_task_tool
            ]
        else:
            pass
        # A cancellation takes precedence even if the model also submits an answer.
        if self.config.answer_task_tool in names and any(
            self.is_stop(c) for c in calls
        ):
            calls = [
                call
                for call in calls
                if call.name != self.config.answer_task_tool or self.is_stop(call)
            ]
        else:
            pass
        # Only a leading, explicit submission can be displaced. Never replay
        # the old words against a replacement question or speak a stale "OK".
        if (
            self.tasks.classifying_turn == self.reply_turn
            and calls
            and calls[0].name == self.config.answer_task_tool
            and isinstance(calls[0].arguments, dict)
            and calls[0].arguments.get("kind") in ("answer", "supplement")
            and calls[0].name in self.withheld_tools(for_prompt=False)
            and self.speech is None
        ):
            self.tasks.unsent_notice = (
                "[The task did not receive the last change or answer. "
                "Tell the user briefly. Never apply it to another question or task.]"
            )
            self.end_silent_inference()
            return
        else:
            pass
        task = self.tasks.running
        if (
            task
            and task.pending_update
            and not self.deciding_reply()
            and calls
            and calls[0].name == self.config.speech_tool
        ):
            task.pending_update = ""
        else:
            pass
        if self.speech is not None:
            self.finish_streamed_speech(calls, is_truncated)
            return
        else:
            pass
        assert self.reply is not None
        self.messages.append(
            ChatMessage(
                role="assistant",
                content="".join(self.reply),
                tool_calls=[assistant_tool_call(call) for call in calls],
            )
        )
        self.reply = []
        spoken: ToolCall | None = None
        for call in calls:
            if self.take_task_call(call):
                continue
            else:
                error = self.speech_call_error(call, spoken is not None)
            if error is None:
                spoken = call
                self.messages.append(
                    tool_message(call.id, {"status": "interrupted", "heard_prefix": ""})
                )
                self.speech = Speech(
                    text=call.arguments["text"], entry_index=len(self.messages) - 1
                )
            else:
                logger.warning(f"turn {self.reply_turn}: {call.name} refused: {error}")
                self.messages.append(
                    tool_message(call.id, {"status": "failed", "error": error})
                )
        if (
            self.tasks.running
            and self.tasks.running.awaiting_start
            and self.config.start_task_tool in names
            and spoken is None
        ):
            self.should_follow_up = False
            self.end_silent_inference()
        elif spoken is None:
            # An answer needs no spoken confirmation. A stop waits for the computer.
            self.should_follow_up = self.tasks.stop_entry is None and (
                self.should_follow_up
                or self.config.answer_task_tool not in names
                or (
                    self.config.classify_task_replies
                    and self.tasks.running is not None
                    and (
                        self.tasks.running.question is not None
                        or bool(self.tasks.running.pending_update)
                    )
                )
            )
            self.end_silent_inference()
        else:
            self.should_follow_up = False
            self.speak(spoken, is_truncated)

    def announce_turn(self) -> None:
        """Tell the client of a turn it has not heard of, now that the model speaks in it."""
        assert self.emit is not None
        if self.announced_turn != self.reply_turn:
            self.announced_turn = self.reply_turn
            fields = (
                {}
                if self.reply_origin_group_id is None
                else {TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID: self.reply_origin_group_id}
            )
            self.emit(control_chunk(TURN_QUEUED, turn=self.reply_turn, **fields))
            self.emit(control_chunk(TURN_STARTED, turn=self.reply_turn, **fields))
        else:
            pass

    def speak(self, call: ToolCall, is_truncated: bool) -> None:
        """Publish the call's optional screen card independently of its spoken text."""
        assert self.emit is not None and self.speech is not None
        self.announce_turn()
        screen = call.arguments.get("screen")
        if screen is not None:
            self.emit(control_chunk(REPLY_SCREEN, turn=self.reply_turn, text=screen))
        else:
            pass
        if self.speech.is_text_complete:
            return
        else:
            self.speech.is_text_complete = True
        self.emit(
            tool_call_chunk(
                [call.model_copy(update={"arguments": {"text": self.speech.text}})],
                self.reply_turn,
                self.language,
                is_truncated=is_truncated,
            )
        )

    def stream_speech(self, call: ToolCall) -> None:
        """One more piece of the arguments of the call the model is writing. The speech starts with the first words of its text and each later piece follows them to the synthesizer, so the first sentence is spoken while the model writes the rest."""
        assert self.emit is not None
        if (
            self.deciding_reply()
            or self.tasks.recall_turn == self.reply_turn
            or self.tasks.summary_turn == self.reply_turn
            or call.name != self.config.speech_tool
            or not isinstance(call.arguments, str)
        ):
            return
        elif self.speech is not None and self.speech.is_text_complete:
            return
        else:
            assert self.reply is not None
        if self.text_reader is None:
            self.text_reader = SpokenTextReader()
        else:
            pass
        is_text_complete = self.text_reader.feed(call.arguments)
        text = self.text_reader.text[: self.config.max_text_chars]
        if self.speech is None and not text.strip():
            return
        elif self.speech is None:
            self.messages.append(
                ChatMessage(role="assistant", content="".join(self.reply))
            )
            self.messages.append(
                tool_message(call.id, {"status": "interrupted", "heard_prefix": ""})
            )
            self.reply = []
            self.speech = Speech(text="", entry_index=len(self.messages) - 1)
            self.announce_turn()
        else:
            pass
        speech = self.speech
        delta = text[len(speech.text) :]
        if delta:
            speech.text = text
            self.record_streamed_calls(
                [ToolCall(id=call.id, name=call.name, arguments={"text": text})]
            )
            self.emit(
                tool_call_chunk(
                    [ToolCall(id=call.id, name=call.name, arguments={"text": delta})],
                    self.reply_turn,
                    self.language,
                    is_partial=True,
                )
            )
        else:
            pass
        if is_text_complete:
            self.speak(
                ToolCall(id=call.id, name=call.name, arguments={"text": text}),
                is_truncated=False,
            )
        else:
            pass

    def record_streamed_calls(self, calls: list[ToolCall]) -> None:
        """Show the calls of the speech being streamed in its assistant entry, which sits before the call's answer."""
        assert self.speech is not None
        index = self.speech.entry_index - 1
        self.messages[index] = self.messages[index].model_copy(
            update={"tool_calls": [assistant_tool_call(call) for call in calls]}
        )

    def finish_streamed_speech(self, calls: list[ToolCall], is_truncated: bool) -> None:
        """Finish the model's call without repeating speech whose text already closed."""
        assert self.emit is not None and self.speech is not None
        speech = self.speech
        first = calls[0]
        arguments = first.arguments if isinstance(first.arguments, dict) else {}
        whole = arguments.get("text")
        if (
            not speech.is_text_complete
            and isinstance(whole, str)
            and whole.startswith(speech.text)
        ):
            text = whole[: self.config.max_text_chars]
        else:
            text = speech.text
        rest = text[len(speech.text) :]
        spoken = ToolCall(
            id=first.id, name=first.name, arguments={**arguments, "text": text}
        )
        self.record_streamed_calls([spoken, *calls[1:]])
        for call in calls[1:]:
            if self.take_task_call(call):
                continue
            else:
                error = self.speech_call_error(call, True)
            logger.warning(f"turn {self.reply_turn}: {call.name} refused: {error}")
            self.messages.append(
                tool_message(call.id, {"status": "failed", "error": error})
            )
        speech.text = text
        if rest:
            self.emit(
                tool_call_chunk(
                    [ToolCall(id=first.id, name=first.name, arguments={"text": rest})],
                    self.reply_turn,
                    self.language,
                    is_partial=True,
                )
            )
        else:
            pass
        self.speak(spoken, is_truncated)
        if self.reply is None:
            self.speech = None
        else:
            pass

    def end_speech(self, chunk: TimedChunk) -> None:
        """The speech's audio reached the client, or its synthesis failed; its call is answered."""
        assert self.speech is not None
        speech = self.speech
        entry = self.messages[speech.entry_index]
        error = chunk.payload.get(SPEECH_ERROR)
        if error is not None or self.text_reader is None:
            self.speech = None
        else:
            pass
        task = self.tasks.running
        if (
            task
            and task.readback_turn == self.reply_turn
            and error is None
            and not chunk.payload.get(REPLY_TRUNCATED)
        ):
            self.call_task("readback", task.id)
        else:
            pass
        if error is None:
            result: dict[str, str | bool] = {"status": "completed"}
            if chunk.payload.get(REPLY_TRUNCATED) is True:
                result["truncated"] = True
            else:
                pass
            self.messages[speech.entry_index] = tool_message(entry.tool_call_id, result)
            self.end_telling(complete=not result.get("truncated"))
            self.end_reply(speech.entry_index, speech.text, [])
        else:
            result = {"status": "failed", "error": str(error)}
            # note (Jinyan Su): the sentences whose audio was complete before the service failed reached the client, so the model is told where to go on from.
            heard = speech.text[: int(chunk.payload.get(SPOKEN_TEXT_END, 0))].rstrip()
            if heard:
                result["heard_prefix"] = heard
                self.end_telling(complete=False)
            else:
                pass
            self.messages[speech.entry_index] = tool_message(
                entry.tool_call_id, result, is_cut=bool(heard)
            )
            self.progress = []
            self.reply = None
            self.should_follow_up = True

    def end_silent_inference(self) -> None:
        """The prompt led to no speech: a turn the client was told about ends empty, and the history shows the unanswered utterance as interrupt_reply does."""
        assert self.emit is not None
        self.reply = None
        if self.messages[-1].role == "user":
            self.messages.append(ChatMessage(role="assistant"))
        else:
            pass
        if self.announced_turn == self.reply_turn:
            self.emit(control_chunk(TURN_EMPTY, turn=self.reply_turn))
        else:
            self.emit(control_chunk(REPLY_RETIRED, turn=self.reply_turn))

    def follow_up(self) -> None:
        """Prompt the model again after a call was refused or its speech failed, with no turn announced, since the utterance has no spoken answer yet."""
        assert self.emit is not None
        self.should_follow_up = False
        if self.tasks.stop_speech:
            self.prompt_again()
        elif self.inference_count >= self.config.max_inferences_per_utterance:
            logger.warning(
                f"the model was prompted {self.inference_count} times for one utterance; not prompting it again"
            )
        else:
            self.inference_count += 1
            # A refused spoken acknowledgement retries the same classification.
            if self.deciding_reply():
                self.tasks.classifying_turn = self.turns + 1
            else:
                pass
            if self.tasks.recall_turn == self.reply_turn:
                self.tasks.recall_turn = self.turns + 1
            else:
                pass
            self.prompt_again(tells_result=self.tasks.result_turn == self.reply_turn)

    def prompt_again(self, readback: str = "", *, tells_result: bool = False) -> None:
        """Open a turn for a readback, a confirmed stop or a generated reply."""
        assert self.emit is not None
        self.turns += 1
        if tells_result and self.tasks.has_unsaid_result:
            self.tasks.result_turn = self.turns
        else:
            pass
        self.text_reader = None
        self.reply = []
        self.reply_turn = self.turns
        self.progress = []
        if readback or self.tasks.stop_speech:
            text, self.tasks.stop_speech = readback or self.tasks.stop_speech, ""
            call = ToolCall(
                id=f"call_{self.reply_turn}_notice",
                name=str(self.config.speech_tool),
                arguments={"text": text},
            )
            self.start_speech([call], False)
            return
        else:
            pass
        self.emit(
            messages_chunk(
                prompt_messages(self.messages),
                self.reply_turn,
                self.language,
                SPEECH_TOOL_CHOICE,
                self.withheld_tools(),
                self.task_check(),
                self.reply_origin_group_id,
            )
        )

    def can_answer_directly(self, text: str) -> bool:
        # A standalone question can take the short path. In a mixed turn,
        # speech first would discard a change without submitting it.
        return (
            self.tasks.has_prior_result
            and not re.search(r"\.\s", text)
            and bool(re.fullmatch(r"[^?？。！!;；，,\n]+[?？]", text.strip()))
        )

    def deciding_reply(self) -> bool:
        task = self.tasks.running
        return bool(
            self.config.classify_task_replies
            and self.tasks.may_act
            and task
            and (
                (task.question and task.question.user_reply)
                or (
                    task.pending_update
                    and not self.can_answer_directly(task.pending_update)
                )
            )
        )

    def is_stop(self, call: ToolCall) -> bool:
        return call.name == self.config.stop_task_tool or (
            call.name == self.config.answer_task_tool
            and self.config.stop_task_tool is not None
            and (
                self.tasks.classifying_turn == self.reply_turn
                or self.deciding_reply()
                or (
                    self.tasks.running is not None
                    and bool(self.tasks.running.pending_update)
                )
            )
            and isinstance(call.arguments, dict)
            and call.arguments.get("kind") == "stop"
        )

    def withheld_tools(self, *, for_prompt: bool = True) -> list[str]:
        """Hide actions unavailable on this turn, including all task tools during progress updates."""
        task = self.tasks.running
        question = task.question if task is not None else None
        withheld = [
            tool
            for tool, is_usable in (
                (self.config.start_task_tool, task is None),
                (self.config.stop_task_tool, task is not None),
                (
                    self.config.answer_task_tool,
                    task is not None
                    and (
                        bool(task.pending_update)
                        or (question is not None and bool(question.user_reply))
                    )
                    and self.speech is None,
                ),
            )
            if tool is not None and not (self.tasks.may_act and is_usable)
        ]
        if for_prompt and self.deciding_reply():
            withheld.extend(
                tool
                for tool in (self.config.speech_tool, self.config.stop_task_tool)
                if tool and (tool != self.config.stop_task_tool or question is not None)
            )
        else:
            pass
        return withheld

    def task_check(self) -> dict[str, str] | None:
        tool, question = self.config.start_task_tool, self.config.task_check_question
        if tool is None or not question or tool in self.withheld_tools():
            return None
        else:
            # A sentence the user paused in is one entry of the history, and one line here.
            said: dict[int, str] = {}
            for line in chat_record(self.messages, str(self.config.speech_tool)):
                who = "用户：" if line["role"] == "user" else "助手："
                before = f"{said[line['at']]} " if line["at"] in said else who
                said[line["at"]] = before + line["text"]
            talk = "\n".join(list(said.values())[-7:])
            return {"tool": tool, "question": question.replace("{talk}", talk)}

    def call_task(self, kind: str, task_id: str, **fields: object) -> None:
        assert self.emit is not None
        payload = {"type": kind, "id": task_id, **fields}
        self.emit(TimedChunk(TEXT, 0, 0, 0, payload, format=TASK_CALL))

    def take_task_call(self, call: ToolCall) -> bool:
        """Return whether this call was handled as a task action."""
        tools = (
            self.config.start_task_tool,
            self.config.stop_task_tool,
            self.config.answer_task_tool,
        )
        if call.name not in tools:
            return False
        # Replacing a question revokes its answer, not a stop for the same task.
        elif (
            self.is_stop(call)
            and self.config.stop_task_tool not in self.withheld_tools(for_prompt=False)
            and (call.name == self.config.stop_task_tool or self.speech is None)
        ):
            answer = self.stop_task()
        elif call.name in self.withheld_tools(for_prompt=False):
            answer = {"status": "failed", "error": "not possible in this reply"}
        elif call.name == self.config.answer_task_tool:
            task = self.tasks.running
            assert task is not None
            args = call.arguments if isinstance(call.arguments, dict) else {}
            kind = args.get("kind") if self.config.classify_task_replies else "answer"
            answer = self.reply_to_task(task, kind, args.get("task_words"))
        else:
            answer = self.start_task(call)
        self.messages.append(tool_message(call.id, answer))
        return True

    def reply_to_task(self, task: Task, kind: object, parts: object) -> dict[str, str]:
        # A question arriving during classification can accept a supplement,
        # but these words were spoken before it and cannot answer it.
        question = task.question
        if task.pending_update:
            text = task.pending_update
            if kind != "supplement":
                kind = "wait"
            else:
                pass
        elif question is not None:
            text = question.user_reply
        else:
            raise AssertionError("No user words available for this task")
        if kind not in ("answer", "supplement", "wait"):
            return {
                "status": "failed",
                "error": "Choose answer, supplement, wait or stop.",
            }
        else:
            self.tasks.may_act = False
            if question is not None:
                question.user_reply = ""
            else:
                pass
        if kind == "wait":
            return {
                "status": "waiting",
                "say now": "Reply to the user. Leave any task question open.",
            }
        elif self.config.classify_task_replies:
            words, earlier = selected_task_words(text, parts)
            # Ask before acting on a question or an ambiguous target.
            if kind == "supplement" and (
                words.endswith(("?", "？"))
                or re.match(
                    r"^(?:把|将)?(?:第一|上一)项(?:任务)?(?:改|换|删|停|取消)", words
                )
            ):
                words = ""
            else:
                pass
        else:
            words, earlier = text, ""
        if not words:
            self.tasks.clarify_turn = self.reply_turn
            return {
                "status": "not sent",
                "say now": "Ask the user to repeat just the change or answer for the current task. Nothing was sent.",
            }
        elif question is None:
            self.call_task("say", task.id, text=words)
            task.is_due = False
        else:
            fields = {"question": question.question_id} if question.question_id else {}
            self.call_task(kind, task.id, text=words, **fields)
            if kind == "answer":
                task.question = None
            else:
                pass
        if earlier:
            if task.question is not None and task.question.delivery == "heard":
                self.tasks.recall_turn = self.reply_turn
            else:
                pass
            # A generic acknowledgement can leave the spoken half of a mixed turn unanswered.
            self.should_follow_up = True
            return {
                "status": "sent",
                "earlier question": earlier,
                "say now": "Answer the earlier question from the conversation once. Do not repeat or acknowledge the current request. 只回答旧问题。不要重新问当前问题或重列选项。",
            }
        elif kind == "answer":
            return {"status": "sent"}
        else:
            return {
                "status": "waiting" if question else "sent",
                "say now": "Acknowledge receipt only. The change has NOT been completed. Do not repeat the question. 中文只说收到要求，不能说已完成或已添加。",
            }

    def mark_task_boundary(self) -> None:
        self.tasks.prior_user_lines = sum(
            len(message.said) for message in self.messages if message.role == "user"
        )

    def start_task(self, call: ToolCall) -> dict[str, str | bool]:
        talk = self.tasks
        arguments = call.arguments if isinstance(call.arguments, dict) else {}
        text = arguments.get("task")
        if not isinstance(text, str) or not text.strip():
            return {"status": "failed", "error": "task must be a non-empty string"}
        elif talk.has_stopped and talk.asked_turn in (None, self.reply_turn):
            talk.asked_turn = self.reply_turn
            return {"status": "failed", "error": START_AFTER_STOP}
        else:
            # Model call IDs can repeat across conversations. The Mac deduplicates by task ID.
            talk.running = Task(
                id=str(uuid4()), text=text.strip(), progress="nothing yet"
            )
            # The chat already includes any words that arrived too late for the previous task.
            talk.untaken = []
            talk.may_act = False
            chat = chat_record(self.messages, str(self.config.speech_tool))
            # Older bridges join all trailing user lines. Keep earlier turns out
            # of their request even when an answer had no audible acknowledgement.
            fields = {}
            if talk.review_mode or talk.prior_user_lines:
                remaining = talk.prior_user_lines
                split = 0
                for line in chat:
                    if line["role"] == "user":
                        if remaining == 0:
                            break
                        else:
                            pass
                        remaining -= 1
                    else:
                        pass
                    split += 1
                fields["prior_chat"] = chat[:split]
                chat = chat[split:]
            else:
                pass
            self.call_task(
                "start", talk.running.id, task=talk.running.text, chat=chat, **fields
            )
            # A cancelled start may have no audible reply to separate it from the next request.
            self.mark_task_boundary()
            if talk.review_mode:
                talk.running.awaiting_start = True
                return {"status": "waiting for on-screen confirmation"}
            else:
                pass
            answer = {"status": "started"}
            if talk.has_unsaid_result and self.speech is None:
                answer["say now"] = LEFT_RESULT
            else:
                pass
            return answer

    def stop_task(self) -> dict[str, str | bool]:
        """Wait for the stop report unless the assistant has already started speaking."""
        talk = self.tasks
        assert talk.running is not None
        self.call_task("stop", talk.running.id)
        talk.stopping, talk.running, talk.untaken = talk.running, None, []
        talk.has_stopped = True
        talk.unsent_notice = ""
        talk.stop_entry = len(self.messages) if self.speech is None else None
        return {"status": "stopping"}

    def take_news(self, news: dict) -> None:
        """Route events by task ID so a late stop report cannot overwrite a new task."""
        talk, kind = self.tasks, news["type"]
        text = str(news.get("text") or "").strip()[:MAX_TASK_TEXT_CHARS]
        if kind == "review_mode":
            talk.review_mode = news["enabled"]
        elif kind in ("focus", "detach"):
            if (
                self.reply is None
                and not (
                    self.waiting
                    or self.is_user_speaking
                    or self.awaits_transcript
                    or self.unresolved_automatic_groups
                    or talk.stopping
                    or talk.untaken
                )
                and not (talk.running and talk.running.awaiting_start)
            ):
                talk.may_act = False
                self.call_task(kind, news["id"])
            else:
                pass
        elif kind == "detached" and talk.running and talk.running.id == news["id"]:
            talk.running = None
            self.mark_task_boundary()
        elif kind == "background_end":
            talk.has_prior_result = True
            self.keep_result(
                Task(id=news["id"], text=news["task"], progress=""),
                news["state"],
                text,
                bool(news.get("shown")),
            )
        elif kind == "running":
            talk.may_act = False
            talk.running = Task(id=news["id"], text=news["task"], progress=text)
        elif talk.stopping is not None and news["id"] == talk.stopping.id:
            if kind == "end":
                talk.has_prior_result = True
                self.take_stop_report(
                    text, news["state"], bool(news.get("shown")), news.get("cleanup")
                )
            elif kind == "stop_pending":
                self.take_stop_report(text, None, False)
            else:
                pass
        elif kind == "missed_update" or (
            kind == "untaken"
            and (
                self.config.classify_task_replies
                or (talk.running and news["id"] != talk.running.id)
            )
        ):
            talk.results.append(
                "[The earlier task did not receive the change. "
                "Tell the user briefly. Do not apply it to a new task.]"
            )
        elif kind == "missed_answer":
            talk.results.append(
                "[The task did not receive the answer to its earlier question. "
                "Tell the user briefly. Do not act on that answer.]"
            )
        elif kind == "untaken" and (
            talk.running is None or news["id"] == talk.running.id
        ):
            talk.untaken.append(text)
        elif talk.running is None or news["id"] != talk.running.id:
            logger.info(f"news of no running task: {kind} {news['id']}")
        elif kind == "review":
            talk.running.awaiting_start = True
            talk.running.readback = str(news["text"]).strip()
        elif kind == "accepted":
            talk.running.awaiting_start = False
            talk.running.readback = ""
        elif kind == "end":
            talk.has_prior_result = True
            state, shown = news["state"], news.get("shown")
            if state == "stopped":
                talk.unsent_notice = ""
                talk.classifying_turn = None
            else:
                pass
            task = talk.running
            if (
                state == "waiting"
                and text
                and text == task.told
                and not shown
                and (
                    task.told_complete
                    or (task.told_turn == self.reply_turn and self.reply is not None)
                )
            ):
                # A final result can match an announcement still playing or subject to a late cut.
                if not talk.has_unsaid_result:
                    talk.result_turn = task.told_turn
                    talk.has_unsaid_result = not task.told_complete
                else:
                    pass
            else:
                text = text if state == "stopped" else joined(talk.running.reply, text)
                self.keep_result(talk.running, state, text, bool(shown))
            # An in-flight reply to the old task cannot gain permission to start one.
            talk.running = None
            talk.may_act = False
            # A page stop also cancels words rejected just before its report.
            if state == "stopped":
                talk.untaken.clear()
            else:
                pass
        elif kind == "ask":
            options = " / ".join(news.get("options") or ())
            talk.running.question = TaskQuestion(
                text=f"{text} {options}".strip(),
                question_id=str(news.get("question") or ""),
            )
            talk.running.is_due = False
        else:
            talk.running.question = None
            if news.get("reply"):
                # Publishing this as progress too would cause a second announcement.
                talk.running.reply = joined(talk.running.reply, text)
            else:
                talk.running.progress = text or talk.running.progress
                talk.running.is_due |= bool(news.get("tell"))

    def keep_result(self, task: Task, state: str, text: str, is_shown: bool) -> None:
        self.tasks.results.append(
            TaskResult(
                prompt=RESULT_NOTE.format(
                    task=task.text,
                    outcome=OUTCOMES.get(state, state),
                    text=text,
                    sent=SENT if is_shown else NOT_SENT,
                ),
                result=text if state == "waiting" else "",
            )
        )

    def cleanup_speech(self, plan: dict, task: Task) -> str:
        """Speak both confirmed facts without trusting free-form text from the bridge."""
        language = self.config.language or self.language
        if not language:
            language = "Chinese" if CJK_CHAR.search(task.text) else "English"
        else:
            pass
        done, total = plan.get("done"), plan.get("total")
        if type(done) is not int or type(total) is not int or not 0 <= done <= total:
            return ""
        else:
            pass
        if language in ("Chinese", "zh"):
            progress = f"计划共 {total} 步，已完成 {done} 步。" if done else ""
            return "任务和这次启动的后台进程都停了。" + progress
        elif language in ("English", "en"):
            progress = f" Completed {done} of {total} steps." if done else ""
            return "The task and its new background processes have stopped." + progress
        else:
            return ""

    def take_stop_report(
        self, text: str, state: str | None, is_shown: bool, cleanup: dict | None = None
    ) -> None:
        """Fold the report into a pending stop response or announce a late result separately."""
        talk = self.tasks
        assert talk.stopping is not None
        if talk.stop_entry is not None:
            if state == "stopped":
                instruction = STOP_WITH_PROGRESS if text else STOP_WITHOUT_PROGRESS
                if (
                    isinstance(cleanup, dict)
                    and self.config.speech_tool
                    and not talk.has_unsaid_result
                ):
                    talk.stop_speech = self.cleanup_speech(cleanup, talk.stopping)
                else:
                    pass
            else:
                instruction = STOP_REPLY if state else STOP_PENDING
            answer = {
                "status": state or "stopping",
                "where it got to": text,
                "say now": instruction,
            }
            entry = self.messages[talk.stop_entry]
            self.messages[talk.stop_entry] = tool_message(entry.tool_call_id, answer)
            talk.stop_entry = None
            self.should_follow_up = True
        elif state is not None:
            self.keep_result(talk.stopping, state, text, is_shown)
        else:
            pass
        if state is not None:
            talk.stopping = None
        else:
            pass

    def end_telling(self, *, complete: bool) -> None:
        """A question may be answered early, but a result can be in the last sentence."""
        talk = self.tasks
        if complete and talk.result_turn == self.reply_turn:
            talk.has_unsaid_result = False
        else:
            pass
        if talk.running is not None and talk.running.told_turn == self.reply_turn:
            talk.running.told_complete = complete
        else:
            pass
        question = talk.running.question if talk.running is not None else None
        if question is not None and question.delivery == "asking":
            question.delivery = "heard"
            question.heard_turn = self.reply_turn
        else:
            pass

    def insert_task_results(self, index: int) -> None:
        """Put pending results before the next user message without marking them as heard."""
        talk = self.tasks
        if talk.results:
            self.messages[index:index] = [
                ChatMessage(
                    role="user",
                    content=result.prompt if isinstance(result, TaskResult) else result,
                )
                for result in talk.results
            ]
            talk.results.clear()
            talk.has_unsaid_result = True
        else:
            pass

    def tell_news(self) -> None:
        """Prioritize unanswered questions over results and routine progress updates."""
        talk = self.tasks
        task = talk.running
        talk.may_act = False
        tells_result = False
        if task and task.readback and self.config.speech_tool:
            request, task.readback = task.readback, ""
            quoted = f"“{request}”"
            punctuated = request.endswith(("。", "！", "？", ".", "!", "?", "…"))
            if CJK_CHAR.search(request):
                pause = "" if punctuated else "。"
                spoken = f"你刚才说的是{quoted}{pause}确认无误，请点开始。"
            else:
                pause = "" if punctuated else "."
                spoken = f"You said {quoted}{pause} Select Start to confirm."
            if len(spoken) > self.config.max_text_chars:
                spoken = (
                    "请在屏幕上核对完整要求，再点开始。"
                    if CJK_CHAR.search(request)
                    else "Review the full request on screen before selecting Start."
                )
            else:
                pass
            task.readback_turn = self.turns + 1
            self.prompt_again(spoken)
            return
        elif talk.unsent_notice:
            note = talk.unsent_notice
            talk.unsent_notice = ""
        elif talk.untaken and task is None:
            tells_result = bool(talk.results) and not talk.has_unsaid_result
            self.insert_task_results(len(self.messages))
            talk.has_stopped, talk.may_act = False, True
            note = f"[{self.take_untaken()}]"
        elif task is not None and task.question is not None:
            if task.question.delivery == "heard":
                return
            else:
                task.question.delivery = "asking"
                note = QUESTION_NOTE.format(task=task.text, text=task.question.text)
        elif talk.results:
            note = talk.results.pop(0)
            # Read the outcome alone. The original request can mention a
            # layout or file that the task did not actually deliver.
            result = note.result if isinstance(note, TaskResult) else ""
            if isinstance(note, TaskResult):
                note = note.prompt
            else:
                pass
            talk.one_per_line = bool(
                re.search(r"(?:^|[，,。；;])\s*每条一行(?:[，,。；;.]|$)", result)
            )
            talk.saved_locally = bool(
                re.search(
                    r"已(?:经)?(?:写进|写入|保存到|存入)[^，。！？\n]{0,20}文件", result
                )
            )
            talk.summary_turn = (
                self.turns + 1 if talk.one_per_line or talk.saved_locally else None
            )
            # This announcement covers only the new result, never an older missed one.
            tells_result = not talk.has_unsaid_result
            talk.has_unsaid_result = True
        elif task is not None and (task.reply or task.is_due):
            template = REPLY_NOTE if task.reply else PROGRESS_NOTE
            task.told_turn = self.turns + 1
            task.told_complete = False
            task.told = task.progress = task.reply or task.progress
            note = template.format(task=task.text, text=task.told)
            task.reply, task.is_due = "", False
        else:
            return
        self.messages.append(ChatMessage(role="user", content=note))
        self.inference_count = 1
        self.prompt_again(tells_result=tells_result)

    def take_untaken(self) -> str:
        """Return late user messages to the dialog exactly once."""
        texts = " / ".join(self.tasks.untaken)
        self.tasks.untaken = []
        return UNTAKEN_NOTE.format(text=texts, start=self.config.start_task_tool)

    def pass_on(self, text: str) -> str | None:
        """Keep the question open until the model explicitly submits the user's words."""
        task = self.tasks.running
        if task is None:
            if (
                self.tasks.review_mode
                and self.config.start_task_tool
                and re.search(
                    r"(?:帮我|请你|请|给我).{0,18}(?:建|写|做|生成|创建).{0,24}文件",
                    text,
                )
                and re.search(r"先.{0,12}问我|等我回答", text)
            ):
                return (
                    f"收到明确的新建文件请求时，先调用 {self.config.start_task_tool} 交给电脑确认。"
                    "要求先提问或等回答再写，是给新任务的约束。让它在确认后提问，勿自行问或先播报。"
                    "只讨论做法或明确不要执行时不得开始。"
                )
            else:
                return None
        elif task.awaiting_start:
            return "The request has not started. It needs confirmation on screen. Speech cannot approve or modify it. If the user cancels, use the stop tool."
        elif task.question is not None and self.config.answer_task_tool is not None:
            if task.question.delivery == "asking":
                task.question.delivery = "pending"
            else:
                pass
            task.pending_update = ""
            task.question.user_reply = text
            if self.config.classify_task_replies and text:
                return (
                    f"当前任务是“{task.text}”，待回答的问题是“{task.question.text}”。"
                    f"只调用一次 {self.config.answer_task_tool}，判断用户最后一句话。"
                    "用户取消整个任务或说暂时不做了，选 stop。"
                    "只是让你稍等、闲聊、追问其他任务的结果、反问、要求先看内容或比较选项，还没做决定，选 wait。"
                    "用户给出选择、偏好、范围或让你决定，选 answer。用问句表达选择或同时补充要求也算。"
                    "没回答问题，只要求增删或修改任务内容，选 supplement。拿不准就选 wait。"
                    + TASK_WORDS_NOTE
                )
            else:
                pass
            return PENDING_QUESTION_NOTE.format(
                question=task.question.text,
                answer=self.config.answer_task_tool,
                stop=self.config.stop_task_tool,
            )
        elif self.config.classify_task_replies and self.config.answer_task_tool:
            task.pending_update = text
            decision = (
                ""
                if self.can_answer_directly(text)
                else "先判断整句。如果同时追问旧结果和修改当前任务，必须先用 answer_task 的 supplement 提交修改。仅追问、闲聊或不确定才用 wait。 "
            )
            return (
                decision
                + f'The current task is "{task.text}". Its last update was "{task.progress}". Nothing from this turn has been sent. '
                "For questions about earlier work, answer from the conversation once. For questions about current progress, use the last update. "
                f"Only for an explicit change to the current task, call {self.config.answer_task_tool} first with kind supplement to send the user's exact words. "
                f"To cancel this task call {self.config.stop_task_tool}. If unsure which task the user means, ask without forwarding."
                + TASK_WORDS_NOTE
            )
        else:
            # Profiles without an answer tool forward replies directly.
            is_answer = task.question is not None and task.question.delivery == "heard"
            self.call_task("answer" if is_answer else "say", task.id, text=text)
            task.question, task.is_due = None, False
            return PASSED_ON_NOTE.format(
                task=task.text, text=task.progress, stop=self.config.stop_task_tool
            )

    def interrupt_reply(self) -> None:
        """End the open reply; the history keeps none of it until the graph reports the audio it delivered or a truncate says what was heard. A reply without text, such as one interrupted as it opens, keeps nothing whatever was delivered, so the reply before it stays the one a later report cuts. With a speech tool only spoken text counts: the model's other text and a prompt that has not led to speech leave nothing, and the client hears of no turn it was not told about."""
        assert self.emit is not None and self.reply is not None
        turn = self.reply_turn
        if self.tasks.classifying_turn == turn and self.speech is None:
            self.tasks.unsent_notice = (
                "[The interrupted words were not sent to the task. "
                "Briefly ask the user to repeat any intended change. Do not act on those words.]"
            )
        else:
            pass
        entry_index = len(self.messages)
        style_starts: list[tuple[int, str]] = []
        if self.speech is not None:
            text = self.speech.text
            entry_index = self.speech.entry_index
        elif self.config.speech_tool is None:
            text = "".join(self.reply)
            style_starts = self.reply_style_starts
            self.messages.append(ChatMessage(role="assistant"))
        elif self.messages[-1].role == "user":
            text = ""
            self.messages.append(ChatMessage(role="assistant"))
        else:
            text = ""
        if text:
            self.truncatable_text = text
            self.truncatable_style_starts = style_starts
            self.is_truncatable_interrupted = True
            self.truncatable = (turn, entry_index)
            self.truncatable_progress, self.progress = self.progress, []
            self.delivered_ms = None
            self.heard_ms = None
            self.truncate()
        else:
            pass
        self.reply = None
        self.speech = None
        self.text_reader = None
        self.should_follow_up = False
        self.emit(control_chunk(INTERRUPT, turn=turn))
        if self.announced_turn == turn:
            self.emit(control_chunk(TURN_INTERRUPTED, turn=turn))
        else:
            pass
        # note (wenyao): The interrupt goes out of band and can reach the llm before the turn's prefetch, which no fence drops since it carries no turn; the withdrawal follows the prefetch on the ordered path and closes it in either order.
        for output in self.prefetch_withdrawal(turn):
            self.emit(output)

    @property
    def can_start_reply(self) -> bool:
        # note (luojiaxuan): The next prompt shows the interrupted reply's cut, which has no bound until the graph reports the audio it delivered or a truncate arrives.
        return (
            self.reply is None
            and self.speech is None
            and (
                not self.awaits_delivery
                or self.delivered_ms is not None
                or self.heard_ms is not None
            )
        )

    def respond_to_waiting(self) -> None:
        assert self.emit is not None
        while self.can_start_reply and self.waiting:
            turn, text, language, image_url, origin_group_id = self.waiting[0]
            outputs = self.respond(
                turn,
                text,
                language,
                image_url,
                origin_group_id=origin_group_id,
            )
            self.waiting.popleft()
            for output in outputs:
                self.emit(output)
            if self.reply is not None and self.has_confirmed_automatic_input_after(
                origin_group_id
            ):
                self.interrupt_reply()
            elif self.reply is not None and self.is_user_speaking:
                self.interrupt_reply()
            else:
                pass
        if (
            self.reply is not None
            or self.speech is not None
            or self.waiting
            or self.is_user_speaking
            or self.awaits_transcript
            or self.unresolved_automatic_groups
        ):
            pass
        elif self.should_follow_up:
            self.follow_up()
        elif self.tasks.stop_entry is None:
            self.tell_news()
        else:
            pass

    def has_confirmed_automatic_input_after(self, origin_group_id: int | None) -> bool:
        has_queued_input = any(
            queued_group_id is not None
            and (origin_group_id is None or queued_group_id > origin_group_id)
            for _, _, _, _, queued_group_id in self.waiting
        )
        pending = self.pending_automatic_input
        has_confirmed_incomplete_group = (
            pending is not None
            and bool(pending.parts)
            and (origin_group_id is None or pending.group_id > origin_group_id)
        )
        return has_queued_input or has_confirmed_incomplete_group

    def truncate(self) -> None:
        """Cut the ended reply in the history after the last sentence whose audio ended by the heard position: the client's truncate, never past the audio the graph delivered, and nothing when neither is known. Once the client's truncate arrived, every cut is reported as reply.heard so the client's caption matches the history."""
        assert self.emit is not None and self.truncatable is not None
        turn, index = self.truncatable
        heard_ms = min(
            (ms for ms in (self.heard_ms, self.delivered_ms) if ms is not None),
            default=0.0,
        )
        if math.isinf(heard_ms):
            pass
        else:
            content = self.truncatable_text
            text_end, uncertain = heard_prefix(
                self.truncatable_progress, heard_ms, content
            )
            logger.info(
                "truncate turn %d at %.0f ms (client %s, delivered %s) keeps %d of %d chars (uncertain=%s, %d progress points)",
                turn,
                heard_ms,
                self.heard_ms,
                self.delivered_ms,
                text_end,
                len(content),
                uncertain,
                len(self.truncatable_progress),
            )
            kept = content[:text_end].rstrip()
            complete = kept == content.rstrip()
            talk = self.tasks
            if (
                not complete
                and talk.running is not None
                and talk.running.told_turn == turn
            ):
                talk.running.told_complete = False
            else:
                pass
            if not complete and talk.result_turn == turn:
                talk.has_unsaid_result = True
            else:
                pass
            if kept and turn == self.reply_turn:
                self.end_telling(complete=complete)
            elif not kept and self.config.start_task_tool:
                question = talk.running.question if talk.running is not None else None
                if question is not None and question.heard_turn == turn:
                    question.delivery = "pending"
                    question.heard_turn = None
                else:
                    pass
            else:
                pass
            is_cut = self.is_truncatable_interrupted or not complete
            entry = self.messages[index]
            if entry.role != "tool":
                self.messages[index] = ChatMessage(
                    role="assistant",
                    content=kept,
                    uncertain=uncertain,
                    is_cut=is_cut,
                    style_starts=self.truncatable_style_starts,
                )
            elif is_cut:
                self.messages[index] = tool_message(
                    entry.tool_call_id,
                    {"status": "interrupted", "heard_prefix": kept},
                    is_cut=True,
                )
            else:
                pass
            # A client can cut playback after the synthesizer has finished.
            task = self.tasks.running
            if (
                is_cut
                and self.heard_ms is not None
                and not self.is_truncatable_interrupted
                and task is not None
                and task.awaiting_start
                and task.readback_turn == turn
            ):
                task.readback_turn = None
                self.call_task("readback_cut", task.id)
            else:
                pass
            if self.heard_ms is not None:
                self.emit(control_chunk(REPLY_HEARD, turn=turn, text_end=text_end))
            else:
                pass
            if not self.messages[index].content and index < len(self.messages) - 1:
                self.join_around(index)
            else:
                pass

    def join_around(self, index: int) -> None:
        """Drop the reply at index, which the history keeps nothing of, and join the user messages around it: nothing of the reply was heard, so the user kept talking, and an empty assistant entry would only show the model an empty answer to copy."""
        self.messages = joined_around(self.messages, index)
        if self.truncatable is not None and self.truncatable[1] == index:
            self.truncatable = None
        else:
            pass

    def utterance_prompt(
        self,
        turn: int,
        text: str,
        language: str | None,
        image_url: str | None,
        *,
        final: bool,
        origin_group_id: int | None = None,
    ) -> TimedChunk:
        history = [
            *self.messages,
            ChatMessage(role="user", content=text, image_url=image_url, said=[text]),
        ]
        empty_reply_index = (
            len(history) - 2
            if history[-2].role == "assistant" and not history[-2].content
            else None
        )
        if empty_reply_index is not None:
            history = joined_around(history, empty_reply_index)
        else:
            pass
        history = [*without_images(history[:-1]), history[-1]]
        is_clear = (
            len(CJK_CHAR.findall(text)) >= MIN_LANGUAGE_CJK_CHARS
            or len(text.split()) >= MIN_LANGUAGE_WORDS
        )
        remembered_language = (
            language if language is not None and is_clear else self.language
        )
        short_utterance_language = self.config.language or remembered_language
        is_short_switch = (
            not is_clear
            and short_utterance_language is not None
            and language != short_utterance_language
            and (language is not None or bool(self.config.language))
        )
        notes = []
        # A partial transcript must never answer a question or change a task.
        if final:
            self.messages = history
            self.language = remembered_language
            if (
                self.truncatable is not None
                and self.truncatable[1] == empty_reply_index
            ):
                self.truncatable = None
            else:
                pass
            talk = self.tasks
            talk.stop_entry = talk.asked_turn = None
            talk.stop_speech = ""
            talk.has_stopped, talk.may_act = False, True
            # A turn addressed to a live task stays in its history, even when
            # the answer is silent, the change is refused or playback is cut.
            if talk.running and (
                self.config.classify_task_replies or talk.running.question
            ):
                self.mark_task_boundary()
            else:
                pass
            notes.append(self.pass_on(text))
            if (
                self.config.classify_task_replies
                and self.config.answer_task_tool
                and self.config.answer_task_tool not in self.withheld_tools()
            ):
                talk.classifying_turn = turn
            else:
                pass
            if talk.untaken and talk.running is None:
                notes.append(self.take_untaken())
            else:
                pass
            self.insert_task_results(-1)
            if talk.has_unsaid_result:
                talk.result_turn = turn
                notes.append(UNSAID_RESULT_NOTE)
            else:
                pass
        else:
            pass
        if is_short_switch:
            notes.append(SHORT_UTTERANCE_NOTE.format(language=short_utterance_language))
        else:
            pass
        if self.has_new_instructions and self.config.speech_tool is not None:
            notes.append(self.config.system_prompt)
        else:
            pass
        prompt = prompt_messages(history)
        suffix = "".join(f"\n\n[{note}]" for note in notes if note is not None)
        if suffix:
            prompt[-1] = prompt[-1].model_copy(
                update={"content": prompt[-1].content + suffix}
            )
        else:
            pass
        return messages_chunk(
            prompt,
            turn,
            remembered_language if is_clear else short_utterance_language,
            None if self.config.speech_tool is None else SPEECH_TOOL_CHOICE,
            self.withheld_tools(),
            self.task_check(),
            origin_group_id,
        )

    def refusal(self, text: str) -> str | None:
        """Why respond refuses a transcript of this text, or None."""
        history_chars = sum(message_chars(message) for message in self.messages)
        if len(text) > self.config.max_text_chars:
            return "transcript exceeds max_text_chars"
        elif (
            history_chars + len(text) + self.config.max_text_chars
            > self.config.max_history_chars
        ):
            return HISTORY_FULL
        else:
            return None

    def prefetch_withdrawal(self, turn: int) -> list[TimedChunk]:
        return (
            [early_transcript_withdrawn_chunk()] if self.prefetched_turn == turn else []
        )

    def respond(
        self,
        turn: int,
        text: str,
        language: str | None,
        image_url: str | None,
        *,
        origin_group_id: int | None = None,
    ) -> list[TimedChunk]:
        refusal = self.refusal(text)
        if not text:
            return [
                control_chunk(TURN_EMPTY, turn=turn),
                *self.prefetch_withdrawal(turn),
            ]
        elif refusal == HISTORY_FULL and self.config.start_task_tool:
            raise ContextExhaustedError(f"{ContextExhaustedError.CODE}: {refusal}")
        elif refusal is not None:
            raise ValueError(refusal)
        else:
            utterance = self.utterance_prompt(
                turn,
                text,
                language,
                image_url,
                final=True,
                origin_group_id=origin_group_id,
            )
            self.has_new_instructions = False
            self.reply = []
            self.reply_style_starts = []
            self.reply_turn = turn
            self.reply_origin_group_id = origin_group_id
            self.announced_turn = turn
            self.progress = []
            self.should_follow_up = False
            self.inference_count = 1
            self.text_reader = None
            fields = (
                {}
                if origin_group_id is None
                else {TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID: origin_group_id}
            )
            return [
                control_chunk(TURN_STARTED, turn=turn, **fields),
                utterance,
            ]
