"""MiniCPM-o 5.5 as SGLive's ears, voice and brain (--front-hooks gateway.minicpm55:MiniCPMFront).

It works like Sophon's brain mode (gateway/sophon.py): no ASR and no router, the model hears the user in a full-duplex call and hands
tasks to the executor, which can be the same model behind another endpoint. The model has no command that speaks a given text, so what
the gateway wants said is the result of the call that asked for it: the call of a task stays open until the task ends or asks something.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import re
import time
import wave
from collections.abc import Coroutine, Mapping

import httpx
from gateway import sophon
from gateway.executor.requests import executor_headers, model_call, with_call_id
from gateway.model_profiles import model_profile
from gateway.session.first_step import PLANS_AHEAD, FirstStep
from gateway.session.options import VISION_MODEL, VISION_URL
from gateway.session.phrases import is_stop
from gateway.sophon import SophonFront
from playwright.async_api import Error as PlaywrightError


def tool(name: str, description: str, **properties: str) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                key: {"type": "string", "description": text}
                for key, text in properties.items()
            },
            "required": list(properties),
        },
    }


TOOLS = [
    tool(
        "computer",
        "Hand the user's whole request to SGLive, which does every step on the screen by itself and reports back. Not for a question you can answer from the screen or from what you know.",
        request="word for word transcript of everything the user just asked for, in the language the user spoke",
    ),
    tool(
        "answer",
        "Pass on the user's answer to a question SGLive asked.",
        words="word for word transcript of the user's answer",
    ),
    tool(
        "stop",
        "End the whole task SGLive is doing. Only this call stops it. Not for a request that says what not to do.",
        words="word for word transcript of what the user just said",
    ),
]
INSTRUCTIONS = (
    "You are operating in duplex Agent mode. You are the ears and the voice of SGLive, an assistant that works on the user's computer. You hear the user and see the screen. You cannot click or type, and you do not plan the steps: SGLive finds and does all the steps by itself. "
    "When the user wants something done or looked up, wait until the user has finished speaking, then call computer once. Its request is a word for word transcript of everything the user said, from the first word to the last, in the language the user spoke. Do not translate it, shorten it, reword it, split it into steps, or keep only the first step. "
    "For example, when the user says: Find the blue mug, put three of them in the basket, and then tell me the total, the request is: Find the blue mug, put three of them in the basket, and then tell me the total. "
    "While SGLive works, listen: the user may go on with the request or correct it, for example: and gift wrap it, please. Then call computer again at once with a transcript of the new words only. "
    "When the user wants SGLive to end the whole task, for example: stop, or never mind, call stop at once. "
    "When the user only chats, or asks about something you can already see on the screen, answer in one sentence yourself and call no tool. "
    # Without the two examples "Hello, who are you?" was answered in Chinese, and "Are you there?" could start a task.
    "For example, when the user says: Good evening, can you help me? you say: Yes, what can I do for you? When the user says: 晚上好，能帮我吗？ you say: 可以，要我做什么？ "
    "When a result asks for the user's answer, ask the user out loud, wait for the answer, then call answer, never computer, with a word for word transcript of the answer. "
    "Say only a few words, and never say that something is done before a result says so. "
    "Speak and write in the language the user has just spoken, and never translate. When the user speaks English, all of it is in English. 用户说中文时，你说的和写的都用中文。 "
    # The server puts the voice sample right behind these words; without this sentence "Hello." was answered in Chinese.
    "Speak using the voice in the following audio."
)
# The tools as the checkpoint was trained to read them; it goes after the audio of the session's start.
TOOL_PROMPT = (
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    + json.dumps(
        [
            {
                "type": "function",
                "function": {k: t[k] for k in ("name", "description", "parameters")},
            }
            for t in TOOLS
        ],
        ensure_ascii=False,
    )
    + '\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name="function-name"><param name="param-name">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name="param-name"><![CDATA[...multi-line value...]]></param>'
)
# How much the model may write in each second besides speaking; a request is often longer than the server's default of 45 tokens.
WRITE_BUDGET = 120
# Calls this close together are about the same words of the user.
SAME_TURN_S = 3.0

# It mostly calls within 2 s of the user's last word; the utterance ends 0.6 s after that word.
REMIND_AFTER_S = 2.0
# After words that it has not answered by then, it sees the screen once more, which makes it answer short ones like
# "停下来". Shown at once, the picture cuts into the request, which it then ignores or translates; only while a task runs, when
# the words are often a stop, is it shown at once.
SHOW_AGAIN_AFTER_S = 0.5

YES_EN = set(
    "yes yeah yep sure ok okay confirm confirmed absolutely definitely".split()
)
MORE_EN = set(
    "please it that this them now do go ahead send delete submit pay order place press click proceed continue the message form thanks thank you".split()
)
YES_ZH = "好的|好|可以|确认|确定|是的|没问题|行"
MORE_ZH = "请|提交|发送|发|删除|删掉|删|付款|支付|下单|继续|它|这个|吧|谢谢"


def clear_yes(words: str) -> bool:
    """Every word is a known one and the first says yes. "Yes, but not now", "yes, delete everything" and "可以吗" are no."""
    if re.search(r"[?？]", words):
        return False
    text = re.sub(r"[\s，,。.!！、]+", " ", words.lower()).strip()
    if re.search("[\u4e00-\u9fff]", text):
        # A leading filler in "嗯，确认" still needs an explicit yes after it.
        text = text.replace(" ", "").removeprefix("嗯")
        return bool(
            re.fullmatch(f"(?:{YES_ZH}|{MORE_ZH})+", text)
            and re.match(f"(?:请)?(?:{YES_ZH})", text)
        )
    said = text.split()
    return (
        bool(said)
        and set(said) <= YES_EN | MORE_EN
        and (
            said[0] in YES_EN
            or text.startswith(("go ahead", "please go ahead", "do it", "please do"))
        )
    )


NO_EN = set("no nope not don't dont cancel stop never".split())
NO_ZH = "不|别|先别|取消|算了|停"


def clear_no(words: str) -> bool:
    """The answer begins with a no; a question is none."""
    text = words.lower().replace("\u2019", "'").strip()
    if re.search(r"[?？]", text):
        return False
    first = re.match(r"[a-z']+", text)
    return bool(re.match(NO_ZH, text) or first and first[0] in NO_EN)


GREETING = r"(?:hi|hello|hey|good (?:morning|afternoon|evening)|你好|您好|嗨|喂|哈喽|(?:早上|下午|晚上)好)"


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w']+", " ", text.lower()).split())


def is_greeting(words: str, spoken: str) -> bool:
    """Only a greeting, or the model's own one: it says "Hi, what can I do for you?" and can hand the same words over as the request."""
    text, own = plain(words), plain(spoken)
    greeting = re.match(rf"(?:{GREETING}(?: there| again)?\b ?)+", text)
    if greeting is None:
        return False
    return greeting.end() == len(text) or bool(own) and text.startswith(own)


STOP_WORDS = r"\b(?:stop|cancel|never ?mind|wait|hold on|enough|forget|quit|pause|abort)\b|停|算了|取消|等|够了|不用了|不要了"
# "But don't submit it", "先不要提交": a limit on the task, not its end
LIMIT = r"^(?:but|and|just|only)\b|\b(?:don't|do not) (?!do\b|bother|want)\w|^(?:但|不过|只)|(?:不要|别)(?![弄做动搞了])\w"


def is_limit(words: str) -> bool:
    """The user says what not to do in the task; the model takes that for a stop."""
    text = words.lower().replace("\u2019", "'").strip()
    return bool(re.search(LIMIT, text)) and not re.search(STOP_WORDS, text)


# What a call's result tells the model, in the language of the task
ENDED = {
    "en": "{state}: {outcome}\nTell the user this in one short sentence, in English, and add nothing to it.",
    "zh": "{state}：{outcome}\n用一句简短的中文告诉用户，不要添加别的内容。",
}
STATE = {
    "en": {True: "Finished", False: "Stopped, not finished"},
    "zh": {True: "已完成", False: "停下了，没有完成"},
}
HAS_STOPPED = {
    "en": "Stopped. If the user asked for something else instead, call computer with those words now. Otherwise say in two or three words, in English, that it has stopped.",
    "zh": "已经停下。如果用户改要别的，现在就调用 computer，把那句话的原话写进去；否则用几个字的中文说已经停下。",
}
REMIND = {
    "en": "Paused: the user said more after this call. Call computer again now with the whole request, word for word, and with what the user said last. If the last words mean stop, call stop. If they have nothing to do with the request, do nothing.",
    "zh": "已暂停：这次调用之后用户又说了话。现在再调用一次 computer，把整个要求连同用户最后说的那句话一字不差地写进去。如果最后那句是叫停，就调用 stop；如果和要求无关，就什么都不做。",
}
REMIND_ANSWER = {
    "en": "SGLive still waits for the answer: nothing is confirmed or cancelled yet. The user has just spoken. Call answer now with exactly what the user said.",
    "zh": "还在等回答：现在既没有确认，也没有取消。用户刚才说了话，现在就调用 answer，把用户的原话写进去。",
}
ASK = {
    "en": 'Not finished. SGLive needs an answer from the user: "{question}" Ask the user this out loud, in English, wait for the answer, then call answer with exactly what the user said.',
    "zh": "还没有完成，需要用户回答：“{question}”用中文把这个问题说给用户听，等用户回答，再调用 answer，把用户的原话写进去。",
}


# Asked apart from the call, about the talk that the microphone hears: in the call, talk to other people started tasks.
WHOM_PROMPT = """SGLive is a voice assistant that works on the user's computer. Its microphone also hears what the user says to other people, on the phone or to himself, and voices from a radio, a video or other people in the room. Whom are these words for? Answer with one word. assistant: a request, a wish, a correction or a question about something that a computer can do or find, such as files, pages, forms, lists, messages, dates, tickets, music, a shop and its basket, also when it is very short or goes on from something before, a message to pass on to somebody, or a greeting without a name. person: another person in the room, often addressed by name, or asked for something that needs hands. phone: one side of a phone call. audience: a broadcast, a lesson or a video. nobody: somebody thinks aloud and asks for nothing.
Examples:
Find me a flight to Rome. -> assistant
Delete the second line, please. -> assistant
Could we have the title in bold? -> assistant
I'd like a bigger font. -> assistant
Tell Nora I can't come. -> assistant
Reply to the landlord that Monday is fine. -> assistant
And the same for the other one. -> assistant
No, the green one. -> assistant
Does it say when they open? If not, write to them. -> assistant
Hi, how is it going? -> assistant
Hi Nora, how is it going? -> person
Nora, have you seen my keys? -> person
Put the bags in the car, please, I'm coming down. -> person
Hi, this is Paul from the bakery. Could we meet on Monday instead? -> phone
Yes, Monday suits me. Bye. -> phone
Hello everyone, today we bake bread. First, take the flour. -> audience
And that was the news. Stay with us. -> audience
What was the name of that street again. Oh well. -> nobody
把标题加粗行吗？ -> assistant
把第二行删掉。 -> assistant
告诉房东暖气坏了。 -> assistant
回复诺拉，说我来不了。 -> assistant
姓名写张三，先别保存。 -> assistant
另一个也这样改。 -> assistant
不对，要绿色的。 -> assistant
嗨，最近好吗？ -> assistant
老张，最近好吗？ -> person
老张，你看见我钥匙没有？ -> person
把包放车上吧，我马上下来。 -> person
你好，我是面包店的，想问一下能不能改成星期一。 -> phone
好的，星期一没问题，再见。 -> phone
大家好，今天我们来烤面包，先准备面粉。 -> audience
那条街叫什么来着，算了。 -> nobody"""
WHOM = "Whom are the words{} for? One word."
# The second question, for words that the first takes for nobody: short requests and greetings look like that too.
IS_FOR_SGLIVE_PROMPT = """SGLive is a voice assistant that works on the user's computer. Its microphone also hears people who think aloud, talk to somebody else, read something out or listen to a video. Could these words be meant for SGLive? Answer yes or no.
yes: they greet or thank it, or ask about it; or they want something done, found or changed that is on a computer, also when they only state the wish or what is wrong.
no: they are about things in the room, about people or about the day; they tell a story, teach, sell something or read out numbers; or it is a remark that needs no answer."""
IS_FOR_SGLIVE = "Are the words in the recording for SGLive? yes or no"
# Asked with the page in front, because an order can begin with what happened: "Ruth Berg moved out. Her flat is free again."
IS_FOR_PAGE_PROMPT = """A user has a page open on the computer and a voice assistant that works on it. The microphone hears some words. Would the assistant have something to do on this page after hearing them? Answer yes or no.
yes: something on the page is to be changed, booked, noted, sorted out, compared or looked up, also when the user only says what has happened to a person or thing that the page keeps track of.
no: the words are a chat, a remark, a story, a broadcast, one side of a phone call, or ask a person in the room for something that needs hands."""
# The question while a task runs, which knows the task: a remark to somebody else changed it otherwise.
IS_FOR_TASK_PROMPT = """SGLive is a voice assistant that is doing a task on the user's computer. Its microphone also hears what the user says to other people, on the phone or to himself, and voices from a video. Given the task and the new words, whom are the new words for? Answer with one word. task: they correct the task, add something to it or take something away, stop or delay it, ask how it goes, or ask for something else that a computer can do or find, also when they are only a name, a number, a color or a time that fits the task. person: another person in the room, often addressed by name, or asked for something that has nothing to do with the task. phone: one side of a phone call. audience: a broadcast, a lesson or a video. nobody: somebody thinks aloud about something else.
Examples:
Order two lamps. | In green, please. -> task
Order two lamps. | No, three. -> task
Order two lamps. | Without the bulbs. -> task
Order two lamps. | Hold on, not yet. -> task
Order two lamps. | Nora, is the soup ready? -> person
Order two lamps. | Close the door behind you, please. -> person
Order two lamps. | Yes, I'm at home. Come by at six. -> phone
Order two lamps. | Where is my scarf. -> nobody
Order two lamps. | Welcome back to the show. -> audience
Order two lamps. SGLive asks: Pay 40 dollars now? | Yes, please. -> task
Order two lamps. SGLive asks: Pay 40 dollars now? | Okay. -> task
Order two lamps. SGLive asks: Pay 40 dollars now? | What do they cost without the bulbs? -> task
Order two lamps. SGLive asks: Pay 40 dollars now? | Hi Nora. No, not yet. Yes, okay. -> phone
Order two lamps. SGLive asks: Pay 40 dollars now? | Okay, Nora, I'm coming. -> person
给诺拉发消息说我晚到。 | 晚到二十分钟。 -> task
给诺拉发消息说我晚到。 | 不对，发给老张。 -> task
给诺拉发消息说我晚到。 | 加个笑脸。 -> task
给诺拉发消息说我晚到。 | 先等等。 -> task
给诺拉发消息说我晚到。 | 老张，汤好了没有？ -> person
给诺拉发消息说我晚到。 | 出去把门带上。 -> person
给诺拉发消息说我晚到。 | 嗯，我在家，六点过来吧。 -> phone
给诺拉发消息说我晚到。 | 围巾哪儿去了。 -> nobody
给诺拉发消息说我晚到。 | 欢迎回到节目。 -> audience
给诺拉发消息说我晚到。 SGLive 问：现在发送吗？ | 好的。 -> task
给诺拉发消息说我晚到。 SGLive 问：现在发送吗？ | 可以，发吧。 -> task
给诺拉发消息说我晚到。 SGLive 问：现在发送吗？ | 喂，老张。还没呢。好的，可以。 -> phone
给诺拉发消息说我晚到。 SGLive 问：现在发送吗？ | 好，老张，我就来。 -> person"""
ASKS = {"en": " SGLive asks: {}", "zh": " SGLive 问：{}"}
NO_REQUEST = "The user has not asked SGLive for anything yet."
TRANSCRIBE = "Write down exactly what is said in the recording, in its language. Write nothing else."
PAGE_NAMES = "These names are on the user's page: {}\n\n"
A_NAME = r"\b[A-Z][a-zß-ɏḀ-ỿ]{1,19}\b"
# Chinese has no spaces, so only short pieces between other characters count.
A_WORD = (
    r"[A-Za-zÀ-ɏḀ-ỿ]{2,20}|(?<![\u4e00-\u9fff])[\u4e00-\u9fff]{2,6}(?![\u4e00-\u9fff])"
)
SPELL = " Names the user says may be on the page: spell those as the page does. Write what was said, not what the page says."
ON_SCREEN_CHARS = 4000
# Ends a transcript that was too long to finish
CUT = " [cut]"
# Answers after which the page is not asked: the words were for somebody.
TO_SOMEBODY = "person|phone"
STOP_OR_CHANGE_PROMPT = """An assistant is carrying out a task on the user's computer when the user says something. Does the task end, or does it go on in a changed way? Answer with one word. stop: the user wants the work to end or to pause, or will do it alone, whatever the reason. change: the user says what the assistant should do differently, or next.
Examples:
Stop, that's the wrong file. -> stop
Wait, somebody is at the door. -> stop
Hold on, make it blue. -> change
Never mind, I'll write it later. -> stop
Forget the second one, only send the first. -> change
等等，发给小李，不是小王。 -> change
算了，我自己来。 -> stop
停一下，我想想。 -> stop"""
STOP_OR_CHANGE = 'The user says: "{}" stop or change?'
SGLIVE, OTHERS, UNKNOWN = "assistant", "others", "unknown"
ASKED_LATER = "Not done: SGLive asked its question after these words. Ask it out loud and wait for the answer."
REPLACED = "Not used: a newer request counts. Say nothing about this."
NOT_FOR_YOU = "Not started: these words were not for SGLive. Say nothing."
YES_FOR_OTHERS = (
    "Not confirmed: this yes was not for SGLive, which still waits. Say nothing."
)
YES_UNKNOWN = (
    "Not confirmed: it is not clear that this yes was for SGLive. Ask again: yes or no?"
)
# Utterances closer together than this are judged as one talk: "Can you book the table?" alone sounds like a request.
SAME_TALK_S = 3.0
# The same while SGLive waits for an answer: on the phone, "Yes, okay" can come long after what shows that it is a phone call.
SAME_TALK_ASKED_S = 20.0
# A second of silence between two of them, 16-bit at 16 kHz
PAUSE = bytes(32000)
# The most a call waits for the answer; without one the words count as the user's request.
WHOM_WAIT_S = 1.0
# The most a call waits for the transcript of the user's words; without one the model's own words count.
WORDS_WAIT_S = 2.0
# The same for a yes, which never counts without the answer
YES_WAIT_S = 5.0
# For the end of an utterance that the model already made a call about
UTTERANCE_WAIT_S = 8.0
# After those words, the model often calls again with what they really were.
SECOND_CALL_S = 1.5
# How long the first step that was planned ahead waits for the model's call: the screen it was planned on gets old
FIRST_STEP_WAIT_S = 4.0


def call_words(event: dict) -> str:
    """The user's words in a call of the model."""
    try:
        arguments = json.loads(event.get("arguments") or "{}")
    except ValueError:
        return ""
    key = "request" if event.get("name") == "computer" else "words"
    return str(arguments.get(key, ""))


def whole_request(before: str, now: str) -> str:
    """The running task's request with what the user said to it, unless the new words repeat it."""
    if sophon.novelty(before, now) < 0.4:
        return now
    said = "用户接着说：" if sophon.lang_of(before) == "zh" else "The user then said: "
    return f"{before}\n{said}{now}"


def recording(pcm: bytes) -> dict:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)
    url = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()
    return {"type": "audio_url", "audio_url": {"url": url}}


class MiniCPMFront(SophonFront):
    brain = True

    def __init__(self, gateway) -> None:
        super().__init__(gateway)
        # The call whose result tells the model how the task goes.
        self.open_call: str | None = None
        # The last request taken, with what the user added to it.
        self.request = ""
        # What SGLive last asked the user
        self.question = ""
        # The end of the words the model was last reminded of.
        self.reminded_of: float | None = None
        # perf_counter times of the last request taken and the last question asked
        self.taken_at = self.asked_at = 0.0
        # The user's last words were a yes to SGLive's question.
        self.has_said_yes = False
        # The utterances of the talk that goes on, and the question whom all of it is for
        self.talk: list[bytes] = []
        self.whom: asyncio.Task[str] | None = None
        # The transcript of all of it
        self.written: asyncio.Task[str] | None = None
        # The first step of what was just said, and its start
        self.first_step: FirstStep | None = None
        self.planning: asyncio.Task[None] | None = None
        # The last request is a transcript, which leaves out nothing that a second call could add
        self.has_exact_words = False
        # The gateway's speech_generation of the words last asked about
        self.asked_about = 0
        self.last_words = b""
        # Set when another call comes
        self.next_call = asyncio.Event()
        self.is_new_utterance = True
        self.unanswered: asyncio.TimerHandle | None = None

    def connect_options(self) -> dict:
        return {}

    def session_update(self) -> dict:
        self.open_call = None
        return {
            "type": "session.update",
            "event_id": "gw-cfg",
            "session": {
                "instructions": INSTRUCTIONS,
                "output_modalities": ["audio", "text"],
                "tools": TOOLS,
                "sglang": {
                    "max_slice_nums": 4,
                    "sampling": {
                        "duplex_protocol": "fc",
                        "non_spoken_budget_while_listening": WRITE_BUDGET,
                        "non_spoken_budget_while_speaking": WRITE_BUDGET,
                    },
                    "post_audio_instructions": TOOL_PROMPT,
                },
            },
        }

    def is_asking(self) -> bool:
        """The executor waits for a yes or no, or for another answer."""
        pending = self.gateway.pending_confirm
        return bool(
            pending and not pending.done() or self.gateway.pending_question is not None
        )

    def heard_since(self, moment: float) -> bool:
        return bool(self.gateway.speech) or (self.last_speech_end or 0.0) > moment

    def settle(self) -> None:
        """What the user just said is dealt with: the executor need not wait for the model."""
        self.called_at, self.decided, self.deciding = time.perf_counter(), True, False
        if self.decide_timer is not None:
            self.decide_timer.cancel()
            self.decide_timer = None
        self.gateway.release()

    async def tell(self, output: str) -> None:
        """Answers the open call without closing it: the server takes several results for one call."""
        if self.open_call is not None:
            await super().send(sophon.tool_result(self.open_call, output))

    async def close_call(self, output: str) -> None:
        # What it says now answers this, not the talk before it.
        self.forget_talk()
        await self.tell(output)
        self.open_call = None

    async def send(self, event: dict) -> None:
        """Turns what Sophon is told into results of the model's calls."""
        if event["type"] == "session.update":
            # Its instructions cannot change during a call.
            return
        elif event["type"] == "sglang.say":
            # What it would say is in the result of a call already (end_task).
            return
        elif event["type"] == "conversation.item.create":
            item = event["item"]
            if self.running() and item["output"] in sophon.APPROVED.values():
                self.open_call = item["call_id"]
                return
            elif self.running() and item["output"] == sophon.HANDED_OFF:
                await self.close_call("Replaced by a newer request.")
                self.open_call = item["call_id"]
                return
            elif item["output"] == sophon.ALREADY_STOPPED:
                item["output"] = HAS_STOPPED[self.task_lang]
                await self.close_call("Stopped.")
            await super().send(event)
        else:
            await super().send(event)

    def on_speech_start(self) -> None:
        ended = self.gateway.last_speech_end or self.last_speech_end or 0.0
        longest = SAME_TALK_ASKED_S if self.is_asking() else SAME_TALK_S
        if time.perf_counter() - ended > longest:
            self.forget_talk()
        self.is_new_utterance, self.has_said_yes = True, False
        # A sound too short to be asked about must not stand for the words before it.
        self.last_words = b""
        self.show_again()
        self.drop_first_step()
        super().on_speech_start()

    def on_utterance_end(self, since: float) -> None:
        super().on_utterance_end(since)
        self.ask_whom()

    def ask_whom(self) -> None:
        """Asks about the words of the utterance so far, unless that was done; it often is answered before the call comes."""
        gateway = self.gateway
        if (
            not gateway.speech
            or gateway.speech_generation == self.asked_about
            or not model_profile(VISION_MODEL).takes_sound
        ):
            return
        self.asked_about = gateway.speech_generation
        if not self.is_new_utterance and self.talk:
            self.talk.pop()
        self.is_new_utterance = False
        self.last_words = b"".join(gateway.speech)
        self.talk.append(self.last_words)
        self.drop_answers()
        sound = recording(PAUSE.join(self.talk))
        self.written = asyncio.create_task(self.write_down(sound))
        self.whom = asyncio.create_task(self.whom_for(sound, self.written))
        self.drop_first_step()
        if PLANS_AHEAD:
            self.planning = asyncio.create_task(
                self.plan_first_step(self.written, self.whom)
            )
        else:
            pass

    def is_free(self) -> bool:
        return not (self.running() or self.is_asking() or self.gateway.pending)

    async def plan_first_step(
        self, written: asyncio.Task[str], whom: asyncio.Task[str]
    ) -> None:
        """Plans the first step from the transcript, before the model calls for it. Nothing is done unless the call comes."""
        # wait, so that the end of this task does not end theirs
        await asyncio.wait([written])
        if written.cancelled() or written.exception() is not None:
            return
        words = written.result().strip()
        if (
            not self.is_free()
            or not words
            or words.endswith(CUT)
            or is_stop(words)
            or clear_yes(words)
            or clear_no(words)
            or is_greeting(words, "")
            or (whom.done() and self.talk_for() == OTHERS)
        ):
            return
        try:
            step = FirstStep(self.gateway, words, self.task_prompt(words))
        except PlaywrightError:
            return
        self.first_step = step
        try:
            async with asyncio.timeout(FIRST_STEP_WAIT_S):
                await asyncio.wait([whom])
                # A call that is taken ends the question too.
                if self.talk_for() != OTHERS:
                    await asyncio.Event().wait()
                else:
                    pass
        except TimeoutError:
            pass
        finally:
            # Only its own: when this was cancelled, the next words may have a step already.
            if self.first_step is step:
                self.drop_first_step()
            else:
                pass

    def drop_first_step(self) -> None:
        step, self.first_step = self.first_step, None
        planning, self.planning = self.planning, None
        if step is not None:
            step.drop()
        else:
            pass
        if planning is not None and planning is not asyncio.current_task():
            planning.cancel()
        else:
            pass

    def take_first_step(self, task: str) -> FirstStep | None:
        step, self.first_step = self.first_step, None
        self.drop_first_step()
        if step is None:
            return None
        elif step.fits(task) and not self.gateway.speech:
            return step
        else:
            step.drop()
            return None

    def forget_talk(self) -> None:
        """What is said next is judged by itself."""
        self.drop_answers()
        self.talk = []

    def drop_answers(self) -> None:
        for asked in (self.whom, self.written):
            if asked is not None:
                asked.cancel()
        self.whom = self.written = None

    async def on_page(self, pattern: str) -> str:
        """Single words of the page in the order of the alphabet. As a text, a page could write the user's request or answer for the model."""
        shown = (await self.gateway.tabs.words())[:ON_SCREEN_CHARS]
        words = set(re.findall(pattern, shown))
        return ", ".join(sorted(w for w in words if w.lower() not in ("yes", "no")))

    async def is_for_page(self, words: str) -> bool:
        shown = await self.on_page(A_WORD)
        if not shown:
            return False
        question = f"The page:\n{shown}\n\nThe words: {words}\nyes or no?"
        try:
            return "yes" in await self.ask_chat(IS_FOR_PAGE_PROMPT, question)
        except (httpx.HTTPError, LookupError, ValueError):
            return False

    async def write_down(self, sound: dict) -> str:
        # During a task the page can change a remark to somebody else, and a yes to them would then confirm a payment.
        names = "" if self.running() else await self.on_page(A_NAME)
        if names:
            asked = PAGE_NAMES.format(names) + TRANSCRIBE + SPELL
        else:
            asked = TRANSCRIBE
        return await self.ask_chat(None, sound, asked)

    async def exact_words(self) -> str:
        """All that the user just said, word for word: in its own calls the model shortens a request and changes names and numbers."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.utterance_closed.wait(), UTTERANCE_WAIT_S)
        self.ask_whom()
        written = None
        while self.written is not None and written is not self.written:
            # The user who goes on talking gets a new transcript.
            written = self.written
            await asyncio.wait([written], timeout=WORDS_WAIT_S)
        if written is None or not written.done() or written.cancelled():
            return ""
        elif written.exception() is not None or written.result().endswith(CUT):
            return ""
        else:
            return written.result()

    async def whom_for(self, sound: dict, written: asyncio.Task[str]) -> str:
        """OTHERS when neither the sound nor its transcript is for SGLive; during a task, when the transcript has nothing to do with it."""
        before = NO_REQUEST
        if self.request:
            before = f"The user's last request to SGLive was: {self.request[-300:]}"
        try:
            if self.running():
                asks = ASKS[self.task_lang].format(self.question)
                task = self.request[-300:] + (asks if self.is_asking() else "")
                question = f"{task} | {await written}"
                answer = await self.ask_chat(IS_FOR_TASK_PROMPT, question)
                return SGLIVE if "task" in answer else OTHERS
            question = f"{before}\n{WHOM.format(' in the recording')}"
            heard = await self.ask_chat(WHOM_PROMPT, sound, question)
            if SGLIVE in heard:
                return SGLIVE
            words = await written
            question = f"Heard: {words}\n{before}\n{WHOM.format('')}"
            if re.search(TO_SOMEBODY, heard):
                read, is_for_page = await self.ask_chat(WHOM_PROMPT, question), False
            else:
                read, is_for_page = await asyncio.gather(
                    self.ask_chat(WHOM_PROMPT, question), self.is_for_page(words)
                )
            if SGLIVE in read or is_for_page and not re.search(TO_SOMEBODY, read):
                return SGLIVE
            elif "nobody" not in heard + read:
                return OTHERS
            else:
                answer = await self.ask_chat(IS_FOR_SGLIVE_PROMPT, sound, IS_FOR_SGLIVE)
                return SGLIVE if "yes" in answer else OTHERS
        except (httpx.HTTPError, LookupError, ValueError, PlaywrightError):
            return UNKNOWN

    async def ask_chat(self, system: str | None, *parts: dict | str) -> str:
        content = [
            {"type": "text", "text": p} if isinstance(p, str) else p for p in parts
        ]
        messages = [{"role": "system", "content": system}] if system else []
        body = {
            "model": VISION_MODEL,
            "temperature": 0,
            "max_tokens": 5 if system else 300,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [*messages, {"role": "user", "content": content}],
        }
        async with model_call("whom") as call_id:
            reply = await self.gateway.http.post(
                f"{VISION_URL}/chat/completions",
                json=with_call_id(body, call_id, VISION_URL),
                headers=executor_headers(),
                timeout=10,
            )
        choice = reply.raise_for_status().json()["choices"][0]
        said = (choice["message"]["content"] or "").strip()
        if system:
            return said.lower()
        else:
            return said + CUT if choice.get("finish_reason") == "length" else said

    def talk_for(self) -> str:
        """Whom all that was just heard is for, as far as it is known."""
        whom = self.whom
        if whom is None or not whom.done() or whom.cancelled() or whom.exception():
            return UNKNOWN
        else:
            return whom.result()

    async def words_for(self, wait_s: float = WHOM_WAIT_S) -> str:
        """The same for the words that a call is about, which waits for the answer."""
        self.ask_whom()
        asked = None
        while self.whom is not None and asked is not self.whom:
            # The user who goes on talking is asked about anew.
            asked = self.whom
            await asyncio.wait([asked], timeout=wait_s)
        return self.talk_for()

    async def refuse_yes(
        self, metadata: Mapping[str, object] | None = None
    ) -> str | None:
        """A spoken yes must cover the latest words addressed to SGLive."""
        gateway = self.gateway
        if metadata is not None and "media_time" in metadata:
            media = metadata["media_time"]
            if not isinstance(media, dict):
                return YES_UNKNOWN
            start_ms, duration_ms = media.get("t_start_ms"), media.get("duration_ms")
            if not (
                type(start_ms) in (float, int)
                and type(duration_ms) in (float, int)
                and start_ms >= 0
                and duration_ms > 0
                and start_ms + duration_ms < float("inf")
            ):
                return YES_UNKNOWN
            elif start_ms + duration_ms < gateway.last_speech_mic_ms:
                if not gateway.speech and self.talk_for() == SGLIVE:
                    # Keep the transcript for repeated calls, but transcribe a fresh answer by itself.
                    self.talk.clear()
                return sophon.SPOKE_ON[self.task_lang]
        if not model_profile(VISION_MODEL).takes_sound:
            return None
        generation = gateway.speech_generation
        whom = await self.words_for(YES_WAIT_S)
        if gateway.speech_generation != generation:
            return sophon.SPOKE_ON[self.task_lang]
        elif whom == SGLIVE and not gateway.speech:
            # The relevance check already transcribed the reply. A correction is task-related too.
            written = self.written
            if written is not None and (
                not written.done()
                or written.cancelled()
                or written.exception() is not None
                or not clear_yes(written.result())
            ):
                self.talk.clear()
                return sophon.SPOKE_ON[self.task_lang]
            return None
        elif whom == OTHERS:
            return YES_FOR_OTHERS
        else:
            self.asked_at = time.perf_counter()
            return YES_UNKNOWN

    def show_again(self, after_s: float | None = None) -> None:
        """Shows the screen after that time, unless it answers or the user goes on; with no time, that is called off."""
        if self.unanswered is not None:
            self.unanswered.cancel()
        self.unanswered = None
        if after_s is not None:
            self.unanswered = asyncio.get_running_loop().call_later(
                after_s, setattr, self, "wants_frame", True
            )

    async def on_front_event(self, event: dict) -> bool:
        if event.get("type", "").startswith(
            ("response.output", "response.function_call")
        ):
            self.show_again()
        if (
            event.get("type", "").startswith("response.output")
            and self.talk_for() == OTHERS
            and not self.running()
        ):
            # It answers whatever it hears.
            self.audio.clear()
            return True
        return await super().on_front_event(event)

    def on_speech_end(self) -> None:
        self.show_again(0 if self.running() else SHOW_AGAIN_AFTER_S)
        # Sophon keeps the first pause of the utterance; what was said after it is new words too.
        self.last_speech_end = self.gateway.last_speech_end or self.last_speech_end
        super().on_speech_end()
        if self.decide_timer is not None:
            self.decide_timer.cancel()
            self.decide_timer = asyncio.get_running_loop().call_later(
                REMIND_AFTER_S, self.decide_timeout
            )

    def decide_timeout(self) -> None:
        """The user spoke during the task and the model did nothing: ask it once whether the words were for the task."""
        if (
            self.open_call is None
            or self.reminded_of == self.last_speech_end
            or self.talk_for() == OTHERS
        ):
            super().decide_timeout()
        else:
            self.reminded_of = self.last_speech_end
            asked = self.gateway.pending_confirm or self.gateway.pending_question
            remind = REMIND_ANSWER if asked else REMIND
            asyncio.create_task(self.stop_or_remind(remind[self.task_lang]))
            self.decide_timer = asyncio.get_running_loop().call_later(
                sophon.DECIDE_S, self.decide_timeout
            )

    async def stop_or_remind(self, reminder: str) -> None:
        """The model can miss a "停下来" and the reminder too, so a plain stop in its own transcript stops the task."""
        call, ended, said = self.open_call, self.last_speech_end, ""
        front = self.gateway.front
        try:
            if self.last_words:
                said = await self.ask_chat(None, recording(self.last_words), TRANSCRIBE)
        except (httpx.HTTPError, LookupError, ValueError):
            pass
        if self.open_call != call or self.last_speech_end != ended or self.decided:
            return
        elif is_stop(said):
            await self.gateway.stop("voice", ended)
            if self.gateway.front is not front or self.open_call != call:
                return
            await self.close_call(HAS_STOPPED[self.task_lang])
        else:
            await self.tell(reminder)

    async def on_confirm_request(self, action: dict) -> None:
        self.asked_at = time.perf_counter()
        self.question = sophon.confirm_prompt(action, self.task_lang)
        await self.tell(ASK[self.task_lang].format(question=self.question))

    async def on_question(self, text: str) -> None:
        self.asked_at, self.question = time.perf_counter(), text
        await self.tell(ASK[self.task_lang].format(question=text))

    async def answer_question(self, event: dict, words: str) -> None:
        gateway = self.gateway
        await gateway.broadcast(
            {"type": "sophon_call", "name": "answer", "arguments": {"words": words}}
        )
        self.open_call = event.get("call_id")
        await gateway.answer_question(gateway.question_id, words)
        self.settle()

    def on_task(self, text: str, since: float | None) -> None:
        # A typed task takes the place of what was just said.
        self.drop_first_step()
        super().on_task(text, since)

    def on_front_lost(self) -> None:
        self.drop_first_step()
        super().on_front_lost()

    async def on_stop(self, reason: str) -> None:
        self.drop_first_step()
        if reason == "voice":
            # The model itself stopped it, so its reply goes on: it may hold the request that comes instead.
            waiter, self.outcome_waiter = self.outcome_waiter, None
            if waiter and not waiter.done():
                waiter.set_result((sophon.STOPPED, False))
        else:
            await super().on_stop(reason)
            if reason != "superseded":
                await self.close_call("The user stopped it on the screen. Say nothing.")

    async def end_task(self, outcome: str | None, finished: bool, request: str) -> None:
        if self.outcome_waiter is None and outcome and outcome is not sophon.STOPPED:
            await self.close_call(
                ENDED[self.task_lang].format(
                    state=STATE[self.task_lang][finished], outcome=outcome
                )
            )
        else:
            await super().end_task(outcome, finished, request)
            if outcome is not sophon.STOPPED:
                self.open_call = None

    async def on_call(self, event: dict) -> None:
        gateway, front = self.gateway, self.gateway.front
        name, words = event.get("name"), call_words(event)
        call_id = event.get("call_id", "")
        asked = self.is_asking()
        self.next_call.set()
        next_call = self.next_call = asyncio.Event()
        whom, asked_at = SGLIVE, self.asked_at
        # "Not now, I'll come over later" ends no task; a clear stop never waits for the answer.
        is_clear_stop = name == "stop" and re.search(STOP_WORDS, words.lower())
        is_early = not self.utterance_closed.is_set()
        if self.running() and is_early and not asked and not is_clear_stop:
            event = await self.to_the_end(event, next_call)
            if next_call.is_set():
                await super().send(sophon.tool_result(call_id, REPLACED))
                return
            name, words = event.get("name"), call_words(event)
            is_clear_stop = name == "stop" and re.search(STOP_WORDS, words.lower())
        # A yes is checked when it is about to count (refuse_yes); a no goes through at once.
        is_yes_or_no = clear_yes(words) or clear_no(words)
        if name == "stop":
            must_ask = not is_clear_stop
        elif asked:
            must_ask = not is_yes_or_no
        else:
            must_ask = name == "computer"
        if must_ask:
            said = ""
            if name == "computer" and not asked:
                while True:
                    said = await self.exact_words()
                    written = self.written
                    whom = await self.words_for()
                    if (
                        self.written is written
                        or self.written is None
                        or whom == OTHERS
                    ):
                        break
                    else:
                        pass
            else:
                whom = await self.words_for()
            if said:
                event = {**event, "arguments": json.dumps({"request": said})}
            if said or self.heard_since(self.taken_at):
                self.has_exact_words = bool(said)
        elif is_clear_stop and self.running() and not asked:
            executor = gateway.executor
            is_change = await self.is_change(words)
            if gateway.front is front and gateway.executor is not executor:
                # A newer task began while this waited: the words were for the one before it.
                self.settle()
                await super().send(sophon.tool_result(call_id, REPLACED))
                return
            elif is_change and gateway.front is front:
                executor.may_act.set()
                changed = json.dumps({"request": words})
                event = {**event, "name": "computer", "arguments": changed}
        if gateway.front is not front:
            return
        elif whom == OTHERS:
            self.settle()
            await super().send(sophon.tool_result(call_id, NOT_FOR_YOU))
        elif name == "computer" and self.asked_at != asked_at and is_yes_or_no:
            # The question came up while this waited: the yes or no was for something else.
            self.settle()
            await super().send(sophon.tool_result(call_id, ASKED_LATER))
        else:
            await self.take_call(event)

    async def to_the_end(self, event: dict, next_call: asyncio.Event) -> dict:
        """The call with all that the user said. At "No, ..." the model calls stop before it heard the rest, which it makes up."""
        try:
            async with asyncio.timeout(UTTERANCE_WAIT_S):
                await self.utterance_closed.wait()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(next_call.wait(), SECOND_CALL_S)
            if next_call.is_set() or not self.last_words:
                return event
            said = await self.ask_chat(None, recording(self.last_words), TRANSCRIBE)
        except (TimeoutError, httpx.HTTPError, LookupError, ValueError):
            return event
        if event.get("name") == "stop" and re.search(STOP_WORDS, said.lower()):
            # on_call asks whether it is a change
            return {**event, "arguments": json.dumps({"words": said})}
        else:
            words = json.dumps({"request": said})
            return {**event, "name": "computer", "arguments": words}

    async def is_change(self, words: str) -> bool:
        """Whether words such as "No, wait, make it two" change the task and do not end it. Nothing is clicked until that is known."""
        if is_stop(words):
            return False
        self.gateway.executor.may_act.clear()
        question = STOP_OR_CHANGE.format(words)
        try:
            async with asyncio.timeout(WHOM_WAIT_S):
                return "change" in await self.ask_chat(STOP_OR_CHANGE_PROMPT, question)
        except (TimeoutError, httpx.HTTPError, LookupError, ValueError):
            return False

    def take_call(self, event: dict) -> Coroutine[None, None, None]:
        """Reads the model's call as the one of Sophon's that means the same."""
        name, refusal = event.get("name"), None
        words = call_words(event)
        arguments = {"words": words}
        if name == "stop" and is_limit(words):
            name = "computer"
        pending = self.gateway.pending_confirm
        if name == "computer" and pending and not pending.done():
            if clear_yes(words) or clear_no(words):
                name = "answer"
        if name == "computer" and is_greeting(
            words, self.said_since(self.last_speech_end or 0.0)
        ):
            refusal = "That was a greeting, no request. Say nothing about it."
        elif name == "computer":
            # A call can come again without new words, also after the user said no. Only a second part of the same words counts, sent as a call of its own.
            is_second_part = (
                not self.has_exact_words
                and self.asked_at < self.taken_at
                and time.perf_counter() - self.taken_at < SAME_TURN_S
                and sophon.novelty(words, self.request) >= 0.5
            )
            # Beside a yes the model can send its earlier calls again, which would replace the step just approved.
            # Only the very same words are one: novelty can miss a "don't"
            is_repeat = self.has_said_yes and plain(words) in plain(self.request)
            if not is_repeat and (
                self.heard_since(max(self.taken_at, self.asked_at))
                or not self.taken_at
                or is_second_part
            ):
                self.taken_at = time.perf_counter()
            else:
                refusal = "Not done: the user has said nothing new, and SGLive has the request. Wait for its result."
            if refusal is None and words.strip():
                if self.running() or is_second_part:
                    # A correction comes alone, and a pause can cut a request in two; the new task needs all of it.
                    words = whole_request(self.request, words.strip())
                self.request = words
                self.forget_talk()
            name, arguments = "computer_task", {"instruction": words}
        elif name == "answer":
            asked_aloud = next(
                (t for t, _ in self.voice_log if t > self.asked_at), None
            )
            if asked_aloud is None or not self.heard_since(asked_aloud):
                refusal = "Not done: the user has not answered yet. Ask out loud and wait for the answer."
            elif self.gateway.pending_question is not None and words.strip():
                return self.answer_question(event, words)
            elif not clear_yes(words) and not clear_no(words):
                self.asked_at = time.perf_counter()
                refusal = "Not done: that is neither yes nor no, and SGLive still waits. Answer the user, or ask again: yes or no?"
            else:
                self.has_said_yes = clear_yes(words)
            name, arguments = "answer_confirmation", {"approve": clear_yes(words)}
        elif name == "stop":
            name = "stop_task"
            if not self.running():
                refusal = "Nothing is running. Say nothing about it."
        if refusal is not None:
            self.drop_first_step()
            self.settle()
            return super().send(sophon.tool_result(event.get("call_id", ""), refusal))
        return super().on_call({**event, "name": name, "arguments": arguments})
