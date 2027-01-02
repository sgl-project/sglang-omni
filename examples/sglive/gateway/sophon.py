"""Sophon-Realtime v2 on SGLive through the front hooks (--front-hooks gateway.sophon:SophonFront, gateway/front_hooks.py).

SOPHON_MODE=front  The gateway keeps its ASR, router and executor. Sophon is the voice: it hears the user, sees a screen
                   frame every few seconds, and is told what the executor did (in the session's instructions) so that
                   what it says matches what is done.
SOPHON_MODE=brain  No ASR and no router. Sophon hears the user and decides by calling tools (computer_task, stop_task,
                   answer_confirmation); the hooks run the executor and speak its outcome.

Protocol: SGLang-Omni /v1/realtime. Calls come as response.function_call_arguments.done and are answered with a
function_call_output item; sglang.say speaks a text verbatim, and a session.update of the instructions tells the model
what the executor did without it being spoken. Point --front-ws at an sglang-omni server running Sophon-Realtime v2, or at
the hosted wss://api.adventists.cn/sophon/v1/realtime?model=sophon-realtime-v2 with SOPHON_API_KEY.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import os
import re
import time
from collections.abc import Coroutine, Mapping

import websockets
from gateway.config import settings
from gateway.front_hooks import FrontHooks
from gateway.session.first_step import FirstStep
from gateway.session.memory import EventKind

MODE = os.environ.get("SOPHON_MODE", "").strip().lower()
if MODE not in ("", "front", "brain"):
    raise ValueError(f"SOPHON_MODE must be front or brain, not {MODE!r}")
API_KEY = os.environ.get("SOPHON_API_KEY", "").strip()
VOICE = os.environ.get("SOPHON_VOICE", "").strip()
# A progress note at most this often while the executor acts, so Sophon can say where the task is.
NOTE_PERIOD_S = float(os.environ.get("SOPHON_NOTE_PERIOD_S", "2"))
# brain: after the user speaks during a task, the executor stays paused until Sophon decides (a tool call) or this many seconds pass.
DECIDE_S = float(os.environ.get("SOPHON_DECIDE_S", "4"))
# brain: after stop_task, "stopped" is said only if this long has passed without another call of the same round ("wait, do X instead" is stop_task and then computer_task), without the user speaking again, and without Sophon having said so itself in the reply that made the call. That reply is never cancelled: the server may still send a call of its round.
STOP_FOLLOW_S = float(os.environ.get("SOPHON_STOP_FOLLOW_S", "0.5"))
# The voice's audio reaches the page at most this far ahead of playback, so an interrupted reply leaves little queued.
AUDIO_LEAD_S = float(os.environ.get("SOPHON_AUDIO_LEAD_S", "0.3"))
OUTPUT_RATE = 24000

# The voice of both modes is terse, like JARVIS: a few words to acknowledge, nothing that repeats the user or announces a plan.
STYLE = (
    "说话风格像钢铁侠的 JARVIS：沉着、简洁、礼貌。一次只说一句很短的话（一般不超过八个词），"
    "不复述用户刚说的话，不解释你打算怎么做，不说「如果……我会……」。"
    "Speak like JARVIS: calm, brief and polite; one short sentence, never repeat the user's words or describe your plan."
)
FRONT_INSTRUCTIONS = (
    "你是一个电脑操作助手的声音。另一个执行器在替用户点击和打字，你能看到屏幕。"
    "用户提出要求时，用两三个词回应（例如「好的。」「On it.」），然后安静等待。"
    "系统备注会告诉你执行器实际做了什么：只按备注如实说，不要编造屏幕上没有的内容，"
    "备注没说完成就不要说完成。执行结果由系统播报，你不要再说一遍。Reply in the user's language."
) + STYLE
BRAIN_INSTRUCTIONS = (
    "你是一个能操作电脑浏览器的语音助手，你能看到屏幕截图。"
    "用户要你在电脑上做事（点击、填写、搜索、打开页面、阅读网页内容、打字）时，调用 computer_task，"
    "把要做的事完整写进 instruction，保留用户给的名字、邮箱、选项等原话；开口只用两三个词回应（例如「好的。」「On it.」）。"
    "执行器的结果由系统播报，你不要再说一遍，也不要预告你会说什么。"
    "执行过程中用户说的话如果不是新的要求、停下或确认，就不回应，或者只回一两个词。"
    "用户中途改主意（例如「等等，改成……」），再调用一次 computer_task，instruction 里写完整的新任务："
    "原来要求里没改的部分（每个名字、邮箱、选项、要不要提交）也照样写上，再加上改动，它会替换正在做的任务。"
    "用户让你停下、别动、算了时，立刻调用 stop_task：先调用，不要只在嘴上说停下。"
    "When the user says stop, call stop_task right away; words such as Stopping now stop nothing without the call."
    "执行器需要确认时会告诉你：用户同意（确认、可以、好的）就调用 answer_confirmation 并设 approve=true，"
    "用户拒绝（取消、不可以、不要）就设 approve=false。"
    "用户同意之后又改口（「确认……不，等等」「好的……先别」），以最后说的为准，设 approve=false。"
    "只是闲聊，或者问屏幕上现在是什么，就直接回答，不要调用工具。"
    "工具结果没说完成，就不要说已经完成；读给用户听的内容只能来自工具结果。"
    "Always reply in the language the user speaks: if the user speaks English, every sentence is in English."
) + STYLE
# Rare names the user may say; the same list SGLive gives its ASR fix-up (VOCABULARY).
_VOCAB = settings.vocabulary.strip()
if _VOCAB:
    BRAIN_INSTRUCTIONS += (
        f"用户可能说到这些专有名词，听到相近的发音就按这个写：{_VOCAB}。"
    )
TOOLS = [
    {
        "type": "function",
        "name": "computer_task",
        "description": "Hand a task to the executor that sees the screen and uses the mouse and keyboard. "
        "Returns what was done, or the text that was asked for. A new call replaces the running task.",
        "parameters": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "The complete task in the user's words, with every name, value and choice they gave. "
                    "When the user changes a running task, the whole task again with the change, not the change alone",
                }
            },
            "required": ["instruction"],
        },
    },
    {
        "type": "function",
        "name": "stop_task",
        "description": "Stop the running task at once. Saying that you are stopping does nothing: only this call stops the task. Call it when the user says stop, wait, hold on, never mind, 停, 停下来, 别动, 算了.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "answer_confirmation",
        "description": "Give the user's answer to the executor's request for confirmation before a send, submit, delete or payment.",
        "parameters": {
            "type": "object",
            "properties": {"approve": {"type": "boolean"}},
            "required": ["approve"],
        },
    },
]


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


# Tools after whose call Sophon says nothing more: it has already answered while making the call, and the gateway
# speaks what remains (the result of stop or confirm, the task's outcome) with sglang.say.
SILENT_TOOLS = ["computer_task", "stop_task", "answer_confirmation"]
# The newest notes on what the executor did that the model reads with its instructions
MAX_NOTES = 3


def instructions() -> str:
    return BRAIN_INSTRUCTIONS if MODE == "brain" else FRONT_INSTRUCTIONS


def session_update(voice: str = VOICE) -> dict:
    extension: dict = {}
    session: dict = {
        "type": "realtime",
        "instructions": instructions(),
        # The gateway sends the microphone as 16 kHz PCM16 and plays 24 kHz PCM16.
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 16000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        },
        "sglang": extension,
    }
    if MODE == "brain":
        session["tools"] = TOOLS
        extension["engine"] = {"silent_tools": SILENT_TOOLS}
    if voice:
        extension["voice"] = voice
    return {"type": "session.update", "event_id": "gw-cfg", "session": session}


class Notes:
    """What the executor did, told to the model with the session's instructions (never spoken): the newest MAX_NOTES."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str) -> dict:
        """The session.update that gives the model the instructions with this note."""
        self.items = (self.items + [text[:600]])[-MAX_NOTES:]
        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": instructions() + "\n\n" + "\n".join(self.items),
            },
        }


def say(text: str) -> dict:
    return {"type": "sglang.say", "text": text[:2000]}


def call_of(event: dict) -> dict | None:
    """The call in a server event: response.function_call_arguments.done."""
    if event.get("type") == "response.function_call_arguments.done":
        return event
    return None


def tool_result(call_id: str, output: str) -> dict:
    """The answer to a call. For the SILENT_TOOLS Sophon says nothing more; what is to be said goes with sglang.say."""
    return {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": call_id,
            "output": output[:4000],
        },
    }


def lang_of(text: str) -> str:
    """zh when the text has any CJK character, else en: the language of spoken prompts the gateway writes itself."""
    return "zh" if re.search(r"[\u3400-\u9fff]", text or "") else "en"


def describe(action: dict, done: bool = True, lang: str = "zh") -> str:
    """One short line for a note: what the executor just did (done) or is about to do."""
    kind = action.get("action", "")
    what = action.get("element") or action.get("label") or action.get("target") or ""
    if lang == "en":
        if kind in ("type", "type_text"):
            return f'{"typed" if done else "type"} "{str(action.get("text", ""))[:60]}"'
        if kind in ("click", "left_click", "double_click"):
            return (
                f'{"clicked" if done else "click"} "{what}"'
                if what
                else ("clicked on the screen" if done else "click on the screen")
            )
        if kind == "select":
            return f'{"selected" if done else "select"} "{action.get("option", "")}"'
        if kind in ("goto", "open_url"):
            return f'{"opened" if done else "open"} {action.get("url", "")}'
        if kind in ("press_key", "key", "enter"):
            return f'{"pressed" if done else "press"} {action.get("key", kind)}'
        if kind == "scroll":
            return "scrolled the page" if done else "scroll the page"
        return kind or "one step"
    verb = "了" if done else ""
    if kind in ("type", "type_text"):
        return f"输入{verb}「{str(action.get('text', ''))[:60]}」"
    if kind in ("click", "left_click", "double_click"):
        return f"点击{verb}「{what}」" if what else f"点击{verb}屏幕上的一处"
    if kind == "select":
        return f"选择{verb}「{action.get('option', '')}」"
    if kind in ("goto", "open_url"):
        return f"打开了 {action.get('url', '')}"
    if kind in ("press_key", "key", "enter"):
        return f"按了 {action.get('key', kind)}"
    if kind == "scroll":
        return "滚动了页面"
    return kind or "做了一步操作"


def confirm_prompt(action: dict, lang: str) -> str:
    """Spoken (sglang.say) when the executor stops before a send, submit, delete or payment."""
    if lang == "en":
        what = describe(action, done=False, lang="en")
        return f"{what[:1].upper()}{what[1:]} now? Please confirm or cancel."
    return f"现在{describe(action, done=False)}吗？请说确认或者取消。"


# brain: after "confirm", the tool result waits this long for the task's outcome, so Sophon can say it in one reply.
CONFIRM_WAIT_S = float(os.environ.get("SOPHON_CONFIRM_WAIT_S", "6"))
APPROVED_DONE = {
    "zh": "用户已确认，这一步已经做完。用一两句话把执行器的结果告诉用户。执行器的结果：",
    "en": "The user confirmed and the step is done. Tell the user the executor's result in one or two sentences. The executor's result: ",
}
# Tool results for answer_confirmation, in the task's language. APPROVED is used when the confirmed step is still
# running after CONFIRM_WAIT_S: it says so, because Sophon otherwise announced "Done! The form has been submitted"
# before anything was clicked; the outcome is then spoken (sglang.say) when it comes.
APPROVED = {
    "zh": "用户已确认。执行器正在做这一步，还没有完成，结果马上由系统播报。现在不要说话。",
    "en": "The user confirmed. The executor is doing this step now and has not finished; the system will announce the result in a moment. Do not say anything now.",
}
REFUSED = {
    "zh": "已取消这一步，没有执行。用一句很短的话告诉用户已经取消。",
    "en": "This step was cancelled and not carried out. Tell the user in one short sentence that it was cancelled.",
}
# Spoken verbatim (sglang.say) after the call's result.
SAY_STOPPED = {"zh": "好的，停下了。", "en": "OK, I've stopped."}
SAY_APPROVED = {
    "zh": "好的。",
    "en": "OK.",
}  # the confirmed step is still running; its outcome is announced when it comes
HANDED_OFF = "已经交给执行器，正在屏幕上操作；进度和结果会由系统播报，不要自己说结果。"
ALREADY_STOPPED = "已经停下了。"
NO_CONFIRMATION = "现在没有需要确认的操作。"
NOT_BOOLEAN = "approve 只能是 true 或 false，这次没有执行。请按用户的话重新调用。"
# How often a held approval looks whether the utterance has ended
UTTERANCE_POLL_S = 0.05
# The outcome a stop gives the confirmation that waits for the stopped step
STOPPED = "stopped"
STOPPED_AFTER_APPROVAL = {
    "zh": "用户确认之后任务被停下了，这一步没有做完。不要说它完成了。",
    "en": "The task was stopped after the user confirmed, so the step did not complete. Do not say it was done.",
}
STOPPED_BEFORE_START = "用户已经叫停，这个任务没有开始。"
# The user said more after the call that approved: the approval is not carried out.
SPOKE_ON = {
    "zh": "用户在确认之后又说了话，这次确认没有执行，操作仍在等待确认。按用户后面说的话重新决定。",
    "en": "The user said more after confirming, so this confirmation was not carried out and the step still waits. Decide again from what the user said after it.",
}

# What is said when a task ends. all: the executor's answer, always. smart (default): the answer only when it says
# something new; an answer that mostly repeats the request or what Sophon already said becomes "Done." quiet: as smart,
# but a repeat is not announced at all. Unfinished, refused and failed tasks are always announced.
ANNOUNCE = os.environ.get("SOPHON_ANNOUNCE", "smart").strip().lower() or "smart"
if ANNOUNCE not in ("all", "smart", "quiet"):
    raise ValueError(f"SOPHON_ANNOUNCE must be all, smart or quiet, not {ANNOUNCE!r}")
# smart / quiet: the share of the answer's words that must be new (not in the request or Sophon's words) for it to be said.
REPEAT_THRESHOLD = float(os.environ.get("SOPHON_REPEAT_THRESHOLD", "0.5"))
_STOP = set(
    "a an the and or of to in on at for with by from is are was were be been has have had it its this that "
    "i i'm im you your we our my me now just all done ok okay please will would can could "
    "successfully successful".split()
)


_STOP_ZH = set(
    "的了是在把和与就也都已经吗呢吧啊呀哦嗯我你他她它们这那个一要会好请帮给过着"
)


def _terms(text: str) -> set[str]:
    """Content words (English, lightly stemmed) and character pairs (Chinese) of a text."""
    t = (text or "").lower()
    words = set()
    for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t):
        w = w.split("'")[0]
        for suffix in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suffix):
                w = w[: -len(suffix)]
                if suffix in ("ing", "ed") and len(w) > 3 and w[-1] == w[-2]:
                    w = w[:-1]  # submitted -> submit
                break
        if w not in _STOP:
            words.add(w)
    for run in re.findall(r"[\u3400-\u9fff]+", t):
        pairs = (run[i : i + 2] for i in range(len(run) - 1))
        words.update(p for p in pairs if not (set(p) & _STOP_ZH))
    return words


def novelty(answer: str, *context: str) -> float:
    """The share of the answer's content terms that the context (the request, Sophon's words) does not have."""
    terms = _terms(answer)
    if not terms:
        return 0.0
    known = set().union(*(_terms(c) for c in context))
    return len(terms - known) / len(terms)


def announcement(
    answer: str, finished: bool, lang: str, *context: str, mode: str | None = None
) -> str | None:
    """What to say for a task's outcome (None: nothing)."""
    mode = mode or ANNOUNCE
    if not finished or mode == "all" or novelty(answer, *context) >= REPEAT_THRESHOLD:
        return answer
    return None if mode == "quiet" else SAY_DONE[lang]


# The confirmed step ended without finishing (refused in the page, the step limit, an error): said as it is, never as done.
APPROVED_NOT_DONE = {
    "zh": "用户已确认，但这一步没有完成。用一两句话如实告诉用户。执行器的结果：",
    "en": "The user confirmed, but the step did not complete. Tell the user so in one or two sentences. The executor's result: ",
}
# Spoken by the gateway when a task ends without an answer of the executor's own, in the task's language.
SAY_DONE = {"zh": "做完了。", "en": "Done."}
SAY_DECLINED = {
    "zh": "好的，没有提交。",
    "en": "OK, I didn't submit it.",
}  # cancelled in the page
SAY_UNFINISHED = {
    "zh": "这个任务没有做完，我先停在这里。",
    "en": "I couldn't finish this task, so I stopped here.",
}  # the step limit
SAY_FAILED = {
    "zh": "执行出错了，任务没有做完。",
    "en": "Something went wrong, and the task did not finish.",
}
SAY_STOPPED_OFFLINE = {
    "zh": "刚才连接断了一下，没听清你说的话，我先把任务停下了。",
    "en": "The connection dropped for a moment and I may have missed what you said, so I stopped the task.",
}


class Throttle:
    """Lets a progress note through at most once per period."""

    def __init__(self, period: float) -> None:
        self.period, self.last = period, 0.0

    def ready(self) -> bool:
        now = time.monotonic()
        if now - self.last >= self.period:
            self.last = now
            return True
        return False


class AudioPacer:
    """Passes the voice's audio to the page no more than AUDIO_LEAD_S ahead of playback. The engine sends a reply faster
    than real time; when the user talks over it, only what was passed on is still heard.
    """

    def __init__(self, send) -> None:
        self.send = send
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.played_until = (
            0.0  # monotonic time at which the audio passed on so far ends
        )
        self.cleared = 0  # counts clear(): a chunk taken before a clear is dropped
        self.task: asyncio.Task | None = None

    def put(self, pcm_b64: str) -> None:
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.run())
        self.queue.put_nowait(pcm_b64)

    def clear(self) -> None:
        self.cleared += 1
        while not self.queue.empty():
            self.queue.get_nowait()

    async def run(self) -> None:
        while True:
            chunk = await self.queue.get()
            cleared = self.cleared
            ahead = self.played_until - time.monotonic()
            if ahead > AUDIO_LEAD_S:
                await asyncio.sleep(ahead - AUDIO_LEAD_S)
            if cleared != self.cleared:
                continue
            seconds = len(base64.b64decode(chunk)) / 2 / OUTPUT_RATE
            self.played_until = max(self.played_until, time.monotonic()) + seconds
            await self.send({"type": "front_audio", "pcm": chunk})


class SophonFront(FrontHooks):
    """--front-hooks gateway.sophon:SophonFront: Sophon as the voice (SOPHON_MODE=front) or the voice and the brain (brain)."""

    def __init__(self, gateway) -> None:
        super().__init__(gateway)
        self.notes = Notes()  # what the executor did, told to the voice session
        self.note_throttle = Throttle(NOTE_PERIOD_S)
        self.audio = AudioPacer(lambda event: self.gateway.broadcast(event))
        self.ready_for = None  # the front session on_front_ready ran for
        self.last_speech_end: float | None = (
            None  # end of the user's last words (brain)
        )
        self.utterance_ended = False  # last_speech_end is that of the current utterance
        self.last_answer: str | None = None  # the executor's answer to the running task
        # How the executor ended the task: "done" or "declined" (its last event), None for neither.
        self.task_end: str | None = None
        self.task_refused = False  # the user said no to the running task's confirmation
        self.outcome_waiter: asyncio.Future | None = (
            None  # set while a confirmation's tool result waits for the outcome
        )
        self.task_lang = "zh"  # language of the running task's instruction, for the prompts the gateway speaks itself
        self.task_instruction = ""
        self.task_call_generation: int = 0
        self.task_said_from = 0.0
        self.decide_timer: asyncio.TimerHandle | None = None
        # brain: Sophon called a tool since the user last started to speak.
        self.decided = False
        # brain: the user spoke during a task and the executor waits for Sophon's decision.
        self.deciding = False
        # brain: the user spoke while the voice was disconnected.
        self.heard_offline = False
        # brain: perf_counter time of Sophon's last call; words said after it are not decided by it.
        self.called_at = 0.0
        # brain: Sophon's calls so far, how often the user has begun to speak, and the responses in which Sophon said something.
        self.calls = 0
        self.speech_starts = 0
        self.spoken_responses: collections.deque[str] = collections.deque(maxlen=16)
        # The voice's last responses, oldest first: a call closes its response, and what Sophon says with the call comes in the next one.
        self.responses: collections.deque[str] = collections.deque(maxlen=16)
        # brain: whether the stop in progress is Sophon's own call (stop_task), and the response that made it.
        self.stop_by_call = False
        self.stop_call_response: str | None = None
        # Set when the silence after the user's words has ended the utterance.
        self.utterance_closed = asyncio.Event()
        self.utterance_closed.set()
        # The running task was started by Sophon's own call (run_task), not typed or routed by the gateway.
        self.own_task = False
        self.starting_own = False
        self.task_failed = (
            False  # the executor ended the running task as failed or stuck
        )
        self.response_id: str | None = None
        self.caption_sources: dict[tuple[str, int], str] = {}
        # What Sophon said, as (time, text) pieces: an outcome that only repeats it (or the request) is not said again.
        self.voice_log: collections.deque[tuple[float, str]] = collections.deque(
            maxlen=400
        )

    @property
    def brain(self) -> bool:
        return MODE == "brain"

    @property
    def hears_user(self) -> bool:
        return self.brain

    @property
    def cancel_on_stop(self) -> bool:
        # brain: Sophon itself decided to stop and is saying so; cancelling would cut that off.
        return not self.brain

    def running(self) -> bool:
        task = self.gateway.task
        return bool(task and not task.done())

    async def send(self, event: dict) -> None:
        if self.gateway.front:
            await self.gateway.front_send(event)

    # The front session.

    def connect_options(self) -> dict:
        return {"additional_headers": headers()}

    def session_update(self) -> dict:
        self.notes = Notes()
        return session_update(VOICE)

    async def on_front_event(self, event: dict) -> bool:
        kind = event.get("type", "")
        if call_of(event) is not None:
            asyncio.create_task(self.on_call(event))
            return True
        if kind == "response.created":
            self.response_id = (event.get("response") or {}).get("id")
            if isinstance(self.response_id, str):
                self.responses.append(self.response_id)
            else:
                pass
            self.caption_sources.clear()
        elif kind.startswith("response.output") and (
            (event.get("response_id") or self.response_id)
            in self.gateway.cancelled_response_ids
        ):
            return True
        elif kind == "response.output_audio.delta":
            self.audio.put(event["delta"])
            return True
        else:
            pass
        if kind == "response.cancelled" or (
            kind == "response.done"
            and (event.get("response") or {}).get("status") == "cancelled"
        ):
            response_id = (
                (event.get("response") or {}).get("id")
                or event.get("response_id")
                or self.response_id
            )
            if isinstance(response_id, str):
                self.gateway.remember_cancelled_response(response_id)
            else:
                pass
            if response_id == self.response_id:
                self.audio.clear()
            else:
                pass
        elif kind in (
            "response.output_audio_transcript.delta",
            "response.output_text.delta",
        ):
            # Note (Xin Zhao): Hosted Sophon can send the same caption as both a transcript and text.
            item_id = event.get("item_id")
            content_index = event.get("content_index", 0)
            part = (item_id, content_index)
            if not event["delta"]:
                return True
            elif (
                isinstance(item_id, str)
                and isinstance(content_index, int)
                and self.caption_sources.setdefault(part, kind) != kind
            ):
                return True
            else:
                pass
            self.voice_log.append((time.perf_counter(), event["delta"]))
            spoken_in = event.get("response_id") or self.response_id
            if isinstance(spoken_in, str) and spoken_in not in self.spoken_responses:
                self.spoken_responses.append(spoken_in)
            else:
                pass
            if kind == "response.output_text.delta":
                await self.gateway.broadcast(
                    {"type": "front_text", "text": event["delta"]}
                )
                return True
        return False

    async def on_front_ready(self) -> None:
        gateway = self.gateway
        if self.ready_for is gateway.front:
            return
        self.ready_for = gateway.front
        if self.brain and self.running():
            if self.heard_offline:
                # The user spoke while nobody listened, perhaps "stop": stopping is the safe side.
                await gateway.stop("front_lost")
                await self.send(say(SAY_STOPPED_OFFLINE[self.task_lang]))
            else:
                gateway.release()
        self.heard_offline = False

    def on_front_lost(self) -> None:
        gateway = self.gateway
        self.ready_for = None
        # What the lost session had queued is not played on: the new session would only queue behind it.
        self.audio.clear()
        self.response_id = None
        self.caption_sources.clear()
        if self.brain and gateway.executor and self.running():
            # Only the voice hears "stop" in this mode: the task waits until it is back. Words not yet decided on were
            # heard by the lost session only.
            gateway.executor.may_act.clear()
            if self.decide_timer or gateway.speech:
                self.heard_offline = True

    # The microphone (the gateway's VAD).

    def on_speech_start(self) -> None:
        self.speech_starts += 1
        self.decided = False
        self.utterance_ended = False
        self.utterance_closed.clear()
        if self.brain and self.gateway.front is None and self.running():
            self.heard_offline = True

    def on_utterance_end(self, since: float) -> None:
        if not self.utterance_ended:
            self.last_speech_end, self.utterance_ended = since, True

    def on_speech_end(self) -> None:
        gateway = self.gateway
        if self.decided and time.perf_counter() - gateway.silence_s > self.called_at:
            # The user went on after the call ("confirm", a short pause, "no, wait"): the call did not decide on
            # those words.
            self.decided = False
        else:
            pass
        self.utterance_closed.set()
        if self.brain and self.running() and not self.decided:
            # Words spoken during a task may be "停" or a change of plan: the executor waits for Sophon's decision.
            # Sophon often decides before this silence has passed; then the step goes on at once.
            self.deciding = True
            if self.decide_timer:
                self.decide_timer.cancel()
            self.decide_timer = asyncio.get_running_loop().call_later(
                DECIDE_S, self.decide_timeout
            )

    def decide_timeout(self) -> None:
        self.decide_timer = None
        self.deciding = False
        self.gateway.release()

    def may_release(self) -> bool:
        if not self.brain:
            return True
        # Only the voice hears "stop" in this mode: without it the task waits.
        return self.gateway.front is not None and not self.deciding

    # The executor.

    def on_task(self, text: str, since: float | None) -> None:
        # The confirmation question is spoken in the request's language.
        self.task_lang = lang_of(text)
        self.task_said_from = (since or time.perf_counter()) - 1.0
        self.own_task, self.starting_own = self.starting_own, False
        if not self.own_task:
            self.last_answer = self.task_end = None
            self.task_refused = self.task_failed = False
            self.task_instruction = text
        else:
            pass

    async def on_executor_event(self, event: dict) -> None:
        if event["type"] == "done":
            self.last_answer = event["answer"]
            self.task_end = "done"
            self.task_failed = event.get("status") in ("failed", "stuck")
        elif event["type"] == "declined":
            self.task_end = "declined"
        else:
            pass
        if not self.gateway.front:
            return
        if event.get("dictation") and self.outcome_waiter is None:
            # Dictated text is not a task to announce.
            return
        else:
            pass
        if event["type"] in ("done", "declined") and not self.own_task:
            # A task the gateway started itself (typed, or routed in front mode) has no run_task to speak for it.
            await self.end_task(*self.task_outcome(), self.gateway.task_text or "")
            return
        else:
            pass
        # What the executor really did reaches the voice, so it does not narrate a guess.
        if event["type"] == "action" and self.note_throttle.ready():
            # A failed call is reported as tried, not as done.
            await self.send(
                self.notes.add(
                    f"执行器想{describe(event['action'], done=False)}，但没有成功"
                    if event.get("failed")
                    else "执行器刚刚" + describe(event["action"])
                )
            )
        else:
            pass

    async def on_stop(self, reason: str) -> None:
        if reason != "superseded":
            # A confirmation that waits for the stopped step's outcome is told that it was stopped.
            waiter, self.outcome_waiter = self.outcome_waiter, None
            if waiter and not waiter.done():
                waiter.set_result((STOPPED, False))
            else:
                pass
            if self.stop_by_call and self.response_id in self.responses_since(
                self.stop_call_response
            ):
                # Sophon stopped the task itself, and the response open now is the one that made the call or one after it: the reply is neither cancelled nor muted. It says that it stops, and the server may still send a call of its round ("stop, do X instead"), which a cancelled reply would lose.
                pass
            else:
                # What the voice was saying when the task was stopped is not played on, and its reply ends here, so that
                # what is said about the stop is heard at once.
                if self.response_id is not None:
                    self.gateway.remember_cancelled_response(self.response_id)
                else:
                    pass
                self.audio.clear()
                if self.brain and not self.stop_by_call:
                    await self.send({"type": "response.cancel"})
                else:
                    # front has no reply to end; after its own stop_task Sophon's reply is left to the server.
                    pass
        else:
            pass

    def responses_since(self, response_id: str | None) -> list[str]:
        """The response and those the voice opened after it; none if it is not one of the voice's last responses."""
        responses = list(self.responses)
        if response_id in responses:
            return responses[responses.index(response_id) :]
        else:
            return []

    async def on_task_error(self, message: str) -> None:
        if not self.own_task:
            # A task the gateway started itself failed with an error: no done event comes for it.
            self.task_end, self.task_failed = "done", True
            await self.end_task(
                SAY_FAILED[self.task_lang], False, self.gateway.task_text or ""
            )
        else:
            pass

    async def end_task(self, outcome: str | None, finished: bool, request: str) -> None:
        """A task ended: its outcome goes to the confirmation that waits for it, or is told to the voice and said."""
        waiter, self.outcome_waiter = self.outcome_waiter, None
        if waiter and not waiter.done():
            # The confirmation's tool result carries it (or, if None, nothing is said).
            waiter.set_result((outcome, finished))
        elif outcome and outcome is not STOPPED:
            await self.send(
                self.notes.add(
                    f"执行器已完成：{outcome}"
                    if finished
                    else f"执行器停下了，任务没有完成：{outcome}"
                )
            )
            text = announcement(
                outcome,
                finished,
                self.task_lang,
                request,
                self.said_since(self.task_said_from),
            )
            if text:
                await self.send(say(text))
            else:
                pass
        else:
            pass

    async def on_confirm_request(self, action: dict) -> None:
        await self.send(say(confirm_prompt(action, self.task_lang)))

    # brain: Sophon's tool calls.

    def on_call(self, event: Mapping[str, object]) -> Coroutine[None, None, None]:
        """Bind the call to the voice connection and confirmation present at receipt."""
        return self.handle_call(event, self.gateway.front, self.gateway.pending_confirm)

    async def handle_call(
        self,
        event: Mapping[str, object],
        voice_connection: websockets.ClientConnection | None,
        pending: asyncio.Future[bool] | None,
    ) -> None:
        gateway = self.gateway
        call_id, name = event.get("call_id", ""), event.get("name", "")
        response_id = event.get("response_id")
        if (
            voice_connection is None
            or voice_connection is not gateway.front
            or (response_id is not None and not isinstance(response_id, str))
            or response_id in gateway.cancelled_response_ids
            or not isinstance(call_id, str)
            or not isinstance(name, str)
        ):
            return
        else:
            pass
        args = event.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"instruction": args}
        if not isinstance(args, dict):
            args = {}
        else:
            pass
        call_generation = self.task_call_generation
        await gateway.broadcast(
            {"type": "sophon_call", "name": name, "arguments": args}
        )
        if (
            voice_connection is not gateway.front
            or response_id in gateway.cancelled_response_ids
            or (
                name == "computer_task" and call_generation != self.task_call_generation
            )
        ):
            return
        else:
            pass
        # A call made while the user is still talking answers what was said before; one made in the silence after the
        # words (Sophon often answers before the end of the utterance) is the decision on them.
        self.called_at = time.perf_counter()
        self.calls += 1
        self.decided = gateway.silence_s > 0 or not gateway.speech
        if self.decided:
            self.deciding = False
        if self.decide_timer:
            self.decide_timer.cancel()
            self.decide_timer = None
        if name == "computer_task":
            instruction = args.get("instruction")
            try:
                await self.run_task(
                    call_id,
                    instruction.strip() if isinstance(instruction, str) else "",
                    voice_connection,
                    response_id,
                )
            except asyncio.CancelledError:
                pass
            return
        if name == "stop_task":
            self.stop_by_call = True
            self.stop_call_response = (
                response_id if isinstance(response_id, str) else None
            )
            try:
                await gateway.stop("voice", self.last_speech_end)
            finally:
                self.stop_by_call = False
                self.stop_call_response = None
            await self.send(tool_result(call_id, ALREADY_STOPPED))
            # The server sends a round's next call only after this result, at once or, when the user may not have finished, after the silence that ends the turn. The reply is left to the server: a response.cancel here could lose that call, or stop the reply to what the user says next.
            calls, speech_starts = self.calls, self.speech_starts
            waited = time.perf_counter()
            while (
                self.calls == calls
                and self.speech_starts == speech_starts
                and time.perf_counter() - waited < STOP_FOLLOW_S
            ):
                await asyncio.sleep(UTTERANCE_POLL_S)
            if (
                self.calls == calls
                and self.speech_starts == speech_starts
                and not any(
                    spoken in self.spoken_responses
                    for spoken in self.responses_since(
                        response_id if isinstance(response_id, str) else None
                    )
                )
                and voice_connection is gateway.front
            ):
                # No other call, the user is quiet, and Sophon said nothing with the call (in its response or one after it): the stop is confirmed in its place.
                await self.send(say(SAY_STOPPED[self.task_lang]))
            else:
                # The round went on to another call, the user speaks again, or Sophon has said that it stops.
                pass
            return
        elif name == "answer_confirmation":
            approve = args.get("approve")
            if isinstance(approve, bool):
                metadata = event.get("sglang")
                output, spoken = await self.answer_confirmation(
                    approve,
                    pending,
                    voice_connection,
                    response_id,
                    metadata if isinstance(metadata, dict) else None,
                )
            else:
                # Only a real true confirms: "false" or "no" as a string must not run the submit.
                output, spoken = NOT_BOOLEAN, None
            if (
                voice_connection is not gateway.front
                or response_id in gateway.cancelled_response_ids
            ):
                return
            else:
                pass
            gateway.release()
        else:
            output, spoken = f"没有 {name} 这个工具。", None
            # The executor must not stay paused on a call that decides nothing.
            gateway.release()
        if voice_connection is not gateway.front:
            return
        else:
            await self.send(tool_result(call_id, output))
        if spoken and voice_connection is gateway.front:
            await self.send(say(spoken))
        else:
            pass

    async def refuse_yes(
        self, metadata: Mapping[str, object] | None = None
    ) -> str | None:
        """Why the user's yes does not count, told to the model; None when it does."""
        return None

    async def answer_confirmation(
        self,
        approve: bool,
        pending: asyncio.Future[bool] | None,
        voice_connection: websockets.ClientConnection,
        response_id: str | None,
        metadata: Mapping[str, object] | None = None,
    ) -> tuple[str, str | None]:
        gateway = self.gateway
        if pending is None or pending.done() or gateway.pending_confirm is not pending:
            return NO_CONFIRMATION, NO_CONFIRMATION
        else:
            pass
        if approve and not self.utterance_closed.is_set():
            # The user has only paused: "confirm" may be followed by "no, wait". The approval waits for the end of the
            # utterance and does not count if words came after the call.
            called_at = self.called_at
            spoke_on = False
            while not self.utterance_closed.is_set() and gateway.speech:
                # Voice after a call made in a pause: the user went on. Seen here too, because a microphone turned off drops the utterance without the silence that ends it.
                spoke_on = spoke_on or (self.decided and gateway.silence_s == 0)
                await asyncio.sleep(UTTERANCE_POLL_S)
                if (
                    voice_connection is not gateway.front
                    or response_id in gateway.cancelled_response_ids
                ):
                    return NO_CONFIRMATION, None
                else:
                    pass
            # The utterance also ends without its silence when the microphone is turned off: its words were said.
            self.utterance_closed.set()
            if spoke_on or not self.decided or self.called_at != called_at:
                return SPOKE_ON[self.task_lang], None
            elif pending.done() or gateway.pending_confirm is not pending:
                return NO_CONFIRMATION, NO_CONFIRMATION
            else:
                pass
        else:
            pass
        refusal = await self.refuse_yes(metadata) if approve else None
        if refusal is not None:
            return refusal, None
        elif (
            voice_connection is not gateway.front
            or response_id in gateway.cancelled_response_ids
        ):
            return NO_CONFIRMATION, None
        elif pending.done() or gateway.pending_confirm is not pending:
            return NO_CONFIRMATION, NO_CONFIRMATION
        else:
            pass
        pending.set_result(approve)
        self.task_refused = not approve
        output = (APPROVED if approve else REFUSED)[self.task_lang]
        # "cancel": Sophon already answers it while it makes the call ("Understood, I won't submit it"), so the result
        # adds nothing spoken (otherwise the user hears "Understood…" and then "OK, I won't do that").
        if not approve or not self.running():
            return output, SAY_APPROVED[self.task_lang] if approve else None
        # The confirmed step is usually the last one and takes about a second: wait for it, so Sophon says the outcome
        # once, in its own words, instead of "submitting now" racing the announced result.
        waiter = self.outcome_waiter = asyncio.get_running_loop().create_future()
        gateway.release()
        try:
            outcome, finished = await asyncio.wait_for(
                asyncio.shield(waiter), CONFIRM_WAIT_S
            )
        except asyncio.TimeoutError:
            outcome, finished = (
                None,
                False,
            )  # still running: the outcome is announced when it comes
        if self.outcome_waiter is waiter:
            self.outcome_waiter = None
        else:
            pass
        if outcome is STOPPED:
            # The stop speaks for itself.
            return STOPPED_AFTER_APPROVAL[self.task_lang], None
        elif not outcome:
            return output, SAY_APPROVED[self.task_lang]
        else:
            pass
        prefix = APPROVED_DONE if finished else APPROVED_NOT_DONE
        spoken = announcement(
            outcome,
            finished,
            self.task_lang,
            self.task_instruction,
            self.said_since(self.task_said_from),
        )
        if voice_connection is not gateway.front:
            return prefix[self.task_lang] + outcome, None
        elif response_id in gateway.cancelled_response_ids:
            # end_task handed the outcome solely to outcome_waiter, so cancelling the approval reply must not drop it.
            await self.send(
                self.notes.add(
                    f"执行器已完成：{outcome}"
                    if finished
                    else f"执行器停下了，任务没有完成：{outcome}"
                )
            )
            if voice_connection is gateway.front:
                await self.send(say(spoken or SAY_DONE[self.task_lang]))
            else:
                pass
            return prefix[self.task_lang] + outcome, None
        else:
            return prefix[self.task_lang] + outcome, spoken or SAY_DONE[self.task_lang]

    def task_prompt(self, instruction: str) -> str:
        session = "\n".join(self.gateway.memory.lines()) or "(nothing yet)"
        return f'Session so far:\n{session}\nThe user now asks: "{instruction}"\n(If this revises or continues an earlier request, carry on from the current state of the screen.)'

    def take_first_step(self, task: str) -> FirstStep | None:
        """The first step of this task, if it was planned before the call came."""
        return None

    async def run_task(
        self,
        call_id: str,
        instruction: str,
        voice_connection: websockets.ClientConnection,
        response_id: str | None,
    ) -> None:
        """The call is answered at once (handed off), so Sophon stays free to hear "确认", "停" or a change of plan; the
        outcome is spoken with sglang.say when the executor finishes."""
        gateway = self.gateway
        call_generation = self.task_call_generation

        def call_is_current() -> bool:
            return (
                voice_connection is gateway.front
                and call_generation == self.task_call_generation
            )

        def reply_is_current() -> bool:
            return (
                call_is_current() and response_id not in gateway.cancelled_response_ids
            )

        if not instruction:
            message = "没有收到要做的事。"
            for event in (tool_result(call_id, message), say(message)):
                if reply_is_current():
                    await self.send(event)
                else:
                    break
            # The executor must not stay paused on a call that starts nothing.
            if call_is_current():
                gateway.release()
            else:
                pass
            return
        elif not reply_is_current():
            return
        else:
            self.task_call_generation += 1
            call_generation = self.task_call_generation
        stops = gateway.stop_generation
        if self.running():
            await gateway.stop("superseded", self.last_speech_end)
        else:
            pass
        if not reply_is_current():
            return
        elif gateway.stop_generation != stops:
            # The user stopped everything while the old task was unwinding: the new one does not start.
            await self.send(tool_result(call_id, STOPPED_BEFORE_START))
            return
        else:
            gateway.pending = current_task = asyncio.current_task()

        def can_execute() -> bool:
            return reply_is_current() and gateway.task is current_task

        self.last_answer = self.task_end = None
        self.task_instruction = instruction
        self.task_refused = self.task_failed = False
        self.starting_own = True
        execution_started = False
        outcome, finished = None, False
        first_step = self.take_first_step(self.task_prompt(instruction))
        try:
            # on_task: Sophon's acknowledgement starts after the request's end, before or while the call is made.
            await gateway.begin_task(
                instruction,
                self.last_speech_end,
                vision=True,
                executor=first_step.executor if first_step else None,
            )
            if not can_execute():
                return
            elif gateway.speech:
                # The user is talking (it may be "停"): the new task waits for the decision on those words too.
                gateway.executor.may_act.clear()
            else:
                pass
            await self.send(
                tool_result(
                    call_id,
                    # Sophon has already said its opening line while it made the call, so the call is silent
                    # (SILENT_TOOLS): a reply after the hand-off only repeated it and held the voice for seconds.
                    HANDED_OFF,
                )
            )
            if not can_execute():
                return
            else:
                pass
            gateway.record("context_characters", len("\n".join(gateway.memory.lines())))
            task = self.task_prompt(instruction)
            await gateway.broadcast(
                {"type": "task", "text": instruction, "route": "look"}
            )
            if not can_execute():
                return
            else:
                gateway.memory.record(EventKind.INSTRUCTION, instruction)
                execution_started = True
                await (first_step.adopt() if first_step else gateway.executor.run(task))
                outcome, finished = self.task_outcome()
        except asyncio.CancelledError:
            # Stopped or replaced: the stop or the new task speaks for itself, and a confirmation that waits for the
            # outcome is told so.
            outcome = STOPPED
            raise
        except Exception as exc:
            outcome = SAY_FAILED[self.task_lang]
            await gateway.broadcast(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
        finally:
            if first_step is not None:
                first_step.drop()
            else:
                pass
            if call_generation == self.task_call_generation:
                self.starting_own = False
                if gateway.pending is current_task:
                    gateway.pending = None
                    gateway.release()
                elif not execution_started and gateway.task is current_task:
                    self.own_task = False
                    self.task_instruction = ""
                    gateway.task_event = None
                    await gateway.stop("superseded", self.last_speech_end)
                else:
                    pass
            else:
                pass
            if execution_started or (
                outcome not in (None, STOPPED) and reply_is_current()
            ):
                await self.end_task(outcome, finished, instruction)
            else:
                pass

    def said_since(self, t: float) -> str:
        """What Sophon said since perf_counter time t."""
        return "".join(text for at, text in self.voice_log if at >= t)

    def task_outcome(self) -> tuple[str | None, bool]:
        """What to say when the executor returns, and whether the task finished. run() also returns without a done event,
        at the step limit and after a confirmation refused in the page; neither is announced as done.
        """
        if self.task_refused:
            return None, False  # refused by voice: Sophon already told the user
        if self.task_end == "done" and self.task_failed:
            return self.last_answer or SAY_FAILED[self.task_lang], False
        if self.task_end == "done":
            return self.last_answer or SAY_DONE[self.task_lang], True
        if self.task_end == "declined":
            return SAY_DECLINED[self.task_lang], False
        return SAY_UNFINISHED[self.task_lang], False
