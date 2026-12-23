"""Connect the web client and model services to a browser or desktop executor."""

from __future__ import annotations

import asyncio
import base64
import collections
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import time
import wave
from array import array
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import anthropic
import httpx
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from gateway.bar import BarProcess
from gateway.config import settings
from gateway.executor import (
    DESKTOP,
    IGNORED,
    MACOS,
    VIEWPORT,
    Confirm,
    Emit,
    Executor,
    Tabs,
    normalize_shortcut,
    released_on_cancel,
)
from gateway.listen_ahead import LISTEN_AHEAD, AsrPartials, ListenAhead
from gateway.memory import EventKind, SessionMemory
from gateway.native_client import NativeDesktopClient
from gateway.router import (
    ENGLISH_NEWLINE,
    ENGLISH_SELECT_ALL,
    ENGLISH_UNDO,
    KEYS,
    instant,
    route_request,
    shortcut_key,
)
from gateway.warmup import warm_up
from playwright.async_api import async_playwright

if MACOS:
    from gateway.macos import DesktopPage
    from gateway.macos_input import InputMonitor
elif DESKTOP and sys.platform == "win32":
    from gateway.desktop import DesktopPage, on_physical_input
elif DESKTOP:
    raise RuntimeError("--desktop requires macOS or Windows")

ROOT = Path(__file__).parent.parent
EXECUTOR_URL = settings.executor_base_url
EXECUTOR_MODEL = settings.executor_model
EXECUTOR_REASONING = settings.executor_reasoning or None
# The screenshot executor can be a different model (for example claude-sonnet-5-5); the text router stays local.
VISION_MODEL = settings.vision_model
VISION_URL = settings.vision_base_url
VISION_REASONING = settings.vision_reasoning or None
ASR_URL = settings.asr_base_url
ASR_MODEL = settings.asr_model
FRONT_WS = settings.front_ws  # empty when the front is off
FRONT_DELEGATE = os.environ.get("FRONT_DELEGATE", "0") == "1"
DELEGATE_FUNCTION_NAME = "delegate"
DELEGATE_OUTPUT_MAX_CHARS = 3000
DELEGATE_TOOL = {
    "type": "function",
    "name": DELEGATE_FUNCTION_NAME,
    "parameters": {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
    },
}
# Comma-separated: one browser tab per URL.
START_URL = settings.start_url or (ROOT / "testpage" / "form.html").as_uri()

# Screen frames fill the front model's 8192-token context quickly, so it gets one unsliced frame every few seconds.
FRONT_FRAME_PERIOD_S = 4
MAX_CANCELLED_RESPONSES = 32
MIC_RATE = 16000
# A gateway inside a signed app must write outside the app: a new file in there breaks the signature.
SESSION_LOG = (
    Path(settings.session_log_dir or ROOT / "results" / "sessions")
    / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
)
if not DESKTOP:
    SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
VAD_RMS = settings.vad_rms
# note (Haoling Pu): people talking nearby stay above VAD_RMS, so an utterance among them never ended. The window is 12 s of the page's 128 ms chunks, and its 6th quietest chunk falls between the user's own words. Both ratios were measured on recordings with 8 to 20 background talkers.
NOISE_WINDOW_CHUNKS = 94
NOISE_QUIETEST_CHUNKS = 6
SPEECH_START_TO_NOISE_RATIO = 8
SPEECH_CONTINUE_TO_NOISE_RATIO = 3
VAD_SILENCE_S = 0.6
VAD_TRACE = settings.vad_trace
# After this much silence the utterance is transcribed and its first step is computed speculatively; nothing is
# committed until VAD_SILENCE_S, and the work is thrown away if the user keeps talking.
VAD_EARLY_S = 0.25
STOP_WORDS = re.compile(
    r"^\W*(?:(?:停|停下|停止|别动|等等|等一下|stop|halt)\W*)+$|急停|停下来|stop it|stop now",
    re.IGNORECASE,
)
# Note (Jiaxin Deng): "Okay, stop playing for me" reached the router, which let the game run on. These stop only as the whole
# last sentence, after an optional filler, so "Stop playing music" and "输入停一下" are still requests.
STOP_SENTENCE = re.compile(
    r"(?:(?:ok(?:ay)?|please|hey|so|now|好|嗯|啊|那|你)\W*)*"
    r"(?:stop(?: please)?|halt|停|停下|停止|stop (?:playing|doing (?:that|it)|that|everything|the game)(?: for me)?(?: please)?"
    r"|先?(?:别玩了|不要玩了|不玩了|别弄了|不要弄了|停一下))",
    re.IGNORECASE,
)
# Note (Jiaxin Deng): ASR can return "停" and "停一下" as "听" and "听一下". Only the whole utterance counts, because
# "打开第一首歌。听一下。" ends in a real request.
MISHEARD_STOP = re.compile(r"\W*(?:听(?:一下)?\W*)+")
# An utterance carried into the next is kept to this much audio, so steady noise cannot grow it without end.
MAX_CARRIED_BYTES = 12 * 16000 * 2
YES_WORDS = re.compile(
    r"\s*(?:确认(?:发送)?|确定|是的|好的|ok(?:ay)?|yes(?:,? send it)?|confirm|go ahead)[\s。.!！]*",
    re.IGNORECASE,
)
QUESTION_FILLER = re.compile(
    r"[\s，,。.!！？?；;:：]*(?:(?:嗯+|呃+|啊+|那个|uh+|um+|hmm+)[\s，,。.!！？?；;:：]*)+",
    re.IGNORECASE,
)
QUESTION_REPLACEMENT = re.compile(
    r"^\s*(?:算了(?:吧)?|换(?:个|一个)任务|never\s*mind\b)[\s，,。.!！:：;；]*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
DICTATION_NAMES = r"(?:记笔记|做笔记|听写|口述|记录)(?:模式)?"
DICTATION_PAUSE = r"[ \t,，]+"
DICTATION_TAIL_WORDS = r"(?:now|please|thanks|thank[ \t]+you)"
DICTATION_SEPARATOR: str = r"""[^\w"'“”‘’「」『』]"""
# An English phrase counts only as a sentence of its own, so "Start dictation is the first button" and "press the button
# to stop dictation" stay ordinary text. Comma-separated courtesies are only stripped at a sentence end so opening
# dictated words like "please, don't forget." stay intact.
DICTATION_ON = re.compile(
    rf"^{DICTATION_SEPARATOR}*(?:(?:请|帮我|我要|现在)*(?:开始|进入){DICTATION_NAMES}[\s，,。.!！:：;；]*"
    rf"|(?:(?:hey|ok(?:ay)?|please|now|can you|could you|let['’]s){DICTATION_SEPARATOR}+)*"
    r"(?:(?:start|begin|enter|turn on)\s+(?:the\s+)?dictation(?:\s+mode)?|(?:start|begin)\s+dictating)"
    rf"(?!(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{1,3}}[ \t.。!！]*[?？])"
    rf"(?:[ \t]+{DICTATION_TAIL_WORDS}(?!\.[A-Za-z0-9_])){{0,2}}"
    rf"(?:(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{1,3}}(?=[ \t]*(?:\.(?![A-Za-z0-9_])|[。!！:：;；\r\n]|$))"
    rf"|(?=[ \t]*(?:\.(?![A-Za-z0-9_])|[，,。!！:：;；\r\n]|$)))"
    rf"(?:[ \t，,。.!！:：;；]+{DICTATION_TAIL_WORDS}(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{0,2}}[ \t.。!！]*$"
    rf"|[\s，,。.!！:：;；]*))(.*)$",
    re.DOTALL | re.IGNORECASE,
)
DICTATION_OFF = re.compile(
    rf"(?:(?:结束|退出|停止|关闭){DICTATION_NAMES}|(?:听写|笔记)(?:结束|完毕)){DICTATION_SEPARATOR}*$"
    rf"|(?:^|(?<=[，,。.!！?？:：;；\n]))\s*(?:(?<!\.)(?:hey|ok(?:ay)?|please|now){DICTATION_PAUSE}){{0,3}}"
    r"(?:(?:stop|end|finish|exit|leave|turn off)\s+(?:the\s+)?dictation(?:\s+mode)?|(?:stop|end|finish)\s+dictating)"
    rf"(?:[ \t,，.。!！]+{DICTATION_TAIL_WORDS}){{0,3}}[^\w?？]*$",
    re.IGNORECASE,
)
FRONT_INSTRUCTIONS = (
    "You are the voice of a browser assistant. A separate executor clicks and types for the user; you see the screen. "
    "When the user asks for something, acknowledge in a few words and stay quiet while it works. Never claim an action is done."
)
# Rare names that speech recognition tends to mangle; the executor restores them.
VOCABULARY = settings.vocabulary
# The session memory keeps this many of the newest events word for word, and at most this many characters in all.
MEMORY_RECENT_EVENTS = 16
MEMORY_BUDGET_CHARACTERS = 2000
# Desktop mode shows what was heard and what the agent is doing in a bar above every window. So does browser mode with a window of its own, which covers the page with the captions as an application does.
STATUS_BAR = settings.status_bar
HEADED = settings.headed
NATIVE_CLIENT = MACOS and settings.native_client
BAR_MODULE = "gateway.bar_macos" if sys.platform == "darwin" else "gateway.bar_windows"
# What the bar's window is drawn with, on the platforms that have a bar. Desktop mode requires these; browser mode runs without them, and then without the bar.
BAR_PACKAGES = {"darwin": ("AppKit", "Quartz"), "win32": ("tkinter",)}
# Start the first screenshot step while the router decides; it acts only if the route is "look".
SPECULATE = os.environ.get("SPECULATE") == "1"


def only_vocabulary(text: str) -> bool:
    """True for a transcript that is only names from the vocabulary prompt, which the ASR model reads back for short noise."""
    terms = {term.strip().casefold() for term in VOCABULARY.split(",") if term.strip()}
    parts = [
        part.strip().casefold()
        for part in re.split(r"[,，、。.]+", text)
        if part.strip()
    ]
    return len(parts) >= 2 and all(part in terms for part in parts)


def is_stop(text: str) -> bool:
    """A stop command, as the whole text or its last sentence: "停。改搜 vLLM。" is a new request."""
    sentences = [
        part.strip() for part in re.split(r"(?<=[.!?。！？])\s*", text) if part.strip()
    ]
    return bool(MISHEARD_STOP.fullmatch(text)) or any(
        STOP_WORDS.search(sentence)
        or STOP_SENTENCE.fullmatch(sentence.rstrip(".!?。！？ "))
        for sentence in [text, *sentences[-1:]]
    )


def trace(line: str) -> None:
    """VAD_TRACE is a debugging aid: a write that fails must not stop speech handling."""
    try:
        with open(VAD_TRACE, "a", encoding="utf-8") as file:
            file.write(f"{time.time():.3f} {line}\n")
    except OSError:
        pass


class Gateway:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.without_frames: set[WebSocket] = set()
        self.desktop_connected = False
        self.desktop_ending = False
        self.mic_active = False
        self.mic_pending = False
        self.native_controls_active = False
        self.composing = False
        # Note (Yanchuan Tang): the bar is a process of its own because a window needs the main thread, which runs the server.
        self.bar: BarProcess | None = None
        self.bar_cleanup: asyncio.Task | None = None
        self.tabs = None
        self.task: asyncio.Task | None = None
        self.task_text: str | None = None
        self.pending: asyncio.Task | None = None
        self.pending_text: str | None = None
        # The audio of the utterance self.pending handles, and that of one cut off before it started a task.
        self.pending_audio = b""
        self.carried = b""
        self.carried_bytes = 0
        self.input_target = self.input_focus = None
        self.confirmation_id = 0
        self.client_process_id: int | None = None
        self.fast_action_id = 0
        self.executor: Executor | None = None
        self.pending_confirm: asyncio.Future | None = None
        self.pending_question: asyncio.Future[str] | None = None
        self.question_replying: asyncio.Future[str] | None = None
        self.question_id = 0
        self.question_owner: tuple[Executor, asyncio.Task] | None = None
        self.speech_question_id: int | None = None
        self.front = None
        self.front_task = None
        self.front_response_id: str | None = None
        self.cancelled_response_ids: dict[str, None] = {}
        self.cancel_pending = False
        self.front_seq = 0
        self.front_delegate_ready = False
        self.delegate_call_id: str | None = None
        self.delegate_received_at: float | None = None
        self.deferred_delegate: asyncio.Task | None = None
        self.confirm_declined = False
        self.stop_generation = 0
        self.speech_generation = 0
        self.speech_event = asyncio.Event()
        self.mic_ms = 0.0
        self.http = httpx.AsyncClient(timeout=60)
        self.speech: list[bytes] = []
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=2)
        self.silence_s = 0.0
        # note (Haoling Pu): cleared by a pause, and when an utterance that fills the window is cut off, so that the user's own words do not count as noise for the next ones. After a shorter one, such as a spoken stop, the levels are mostly the room's and must keep the talkers out.
        self.chunk_rms_levels: collections.deque[float] = collections.deque(
            maxlen=NOISE_WINDOW_CHUNKS
        )
        self.quiet_s = 0.0
        self.speech_end: float | None = None
        self.last_speech_end: float | None = None
        # What was said and done so far, in words: the memory every new request starts from.
        self.memory = SessionMemory(
            recent_events=MEMORY_RECENT_EVENTS,
            budget_characters=MEMORY_BUDGET_CHARACTERS,
        )
        # Dictation mode: every utterance is typed as it was said, with no model in the way.
        self.dictating = False
        self.utterance_final: asyncio.Event | None = None
        self.last_action_t: float | None = None
        self.samples: dict[str, list[float]] = {
            "speech_end_to_first_action_ms": [],
            "delegate_to_first_action_ms": [],
            "action_interval_ms": [],
            "interrupt_to_stop_ms": [],
            "asr_ms": [],
            "route_ms": [],
            "model_ms": [],
            "prompt_tokens": [],
            "cached_tokens": [],
            "context_characters": [],
        }
        self.listen_ahead = ListenAhead(self) if LISTEN_AHEAD else None
        self.partials = AsrPartials(self, self.listen_ahead) if LISTEN_AHEAD else None

    async def broadcast(self, event: dict) -> None:
        if MACOS and self.bar and not self.bar_is_available():
            if self.bar_cleanup is None:
                self.bar_cleanup = asyncio.create_task(self.close_bar())
            if self.native_controls_active:
                self.native_controls_active = False
                await self.broadcast(
                    {
                        "type": "session_state",
                        "connected": True,
                        "native_controls": False,
                    }
                )
        text = json.dumps(event, ensure_ascii=False, default=str)
        if event["type"] != "frame" and not DESKTOP:
            # Every session leaves a record, so a bad run can be diagnosed afterwards.
            with open(SESSION_LOG, "a", encoding="utf-8") as log:
                log.write(f"{time.time():.3f} {text}\n")
        if self.bar and event["type"] not in ("frame", "front_audio"):
            self.bar.send(event)
        for client in list(self.clients):
            if event["type"] == "frame" and client in self.without_frames:
                continue
            try:
                await client.send_text(text)
            except Exception:
                self.clients.discard(client)
                self.without_frames.discard(client)

    def start_bar(self) -> None:
        args = [sys.executable, "-m", BAR_MODULE]
        if DESKTOP and MACOS:
            process = subprocess.Popen(
                [*args, "--controls", "--cursor"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=ROOT,
            )
            self.bar = BarProcess(
                process,
                control_loop=asyncio.get_running_loop(),
                command=self.schedule_bar_command,
                text=self.submit_bar_text,
                reply=self.submit_bar_reply,
                closed=lambda: self.schedule_bar_exit(process),
            )
        else:
            self.bar = BarProcess(
                subprocess.Popen(args, stdin=subprocess.PIPE, cwd=ROOT)
            )

    def bar_is_available(self) -> bool:
        return bool(self.bar and self.bar.is_open and self.bar.process.poll() is None)

    def schedule_bar_exit(self, process: subprocess.Popen[bytes]) -> None:
        asyncio.create_task(self.handle_bar_exit(process))

    async def handle_bar_exit(self, process: subprocess.Popen[bytes]) -> None:
        if (
            not self.native_controls_active
            or self.bar is None
            or self.bar.process is not process
        ):
            return
        await self.close_bar()
        await self.broadcast(
            {"type": "session_state", "connected": True, "native_controls": False}
        )

    def set_composing(self, composing: bool) -> None:
        self.composing = composing
        if MACOS and self.tabs and hasattr(self.tabs.page, "monitor"):
            self.tabs.page.monitor.composing = composing
        if composing:
            if self.executor:
                self.executor.may_act.clear()
        else:
            self.release()

    def schedule_bar_command(self, command: str) -> None:
        if command in ("compose", "cancel_compose"):
            if self.desktop_connected and not self.desktop_ending and self.clients:
                self.set_composing(command == "compose")
            return
        asyncio.create_task(self.handle_bar_command(command))

    def submit_bar_text(self, text: str) -> None:
        if self.desktop_connected and not self.desktop_ending and self.clients:
            self.start_text(text, time.perf_counter())
            self.set_composing(False)

    def submit_bar_reply(self, question_id: int, text: str) -> None:
        if self.desktop_connected and not self.desktop_ending and self.clients:
            asyncio.create_task(self.answer_question(question_id, text))
            self.set_composing(False)

    def on_input(self, is_escape: bool, is_bar_input: bool = False) -> None:
        if is_bar_input and not is_escape:
            return
        # Note (Jinyan): the Windows bar is read-only, so the browser receives the clicks and keys used to answer.
        if (
            DESKTOP
            and not MACOS
            and not is_escape
            and self.pending_confirm is None
            and self.pending_question is not None
            and self.owns_question(self.question_id, self.pending_question)
        ):
            return
        if (
            is_escape
            or self.pending
            or self.speech
            or self.dictating
            or (self.task and not self.task.done())
        ):
            asyncio.create_task(
                self.stop("key" if is_escape else "user input", time.perf_counter())
            )

    async def handle_bar_command(self, command: str) -> None:
        if (
            not DESKTOP
            or not self.desktop_connected
            or self.desktop_ending
            or not self.clients
        ):
            return
        client = next(iter(self.clients))
        if command == "toggle_mic":
            if self.mic_pending:
                return
            requested = not self.mic_active
            self.mic_pending = True
            await self.broadcast(
                {"type": "mic_state", "active": self.mic_active, "pending": True}
            )
            if client in self.clients and not self.desktop_ending:
                await self.broadcast({"type": "mic_control", "active": requested})
        elif command == "stop":
            await self.stop("bar")
        elif command == "end":
            self.desktop_ending = True
            await self.stop("bar")
            try:
                await client.close(code=1000)
            except (RuntimeError, WebSocketDisconnect):
                # The client may disconnect while the native session is closing.
                pass

    async def receive_mic_state(self, event: dict[str, object]) -> None:
        active = event.get("active")
        pending = event.get("pending", False)
        message = event.get("message", "")
        if (
            not isinstance(active, bool)
            or not isinstance(pending, bool)
            or not isinstance(message, str)
        ):
            return
        self.mic_active, self.mic_pending = active, pending
        if not active and not pending:
            had_speech = bool(self.speech)
            self.speech.clear()
            self.notify_speech_change()
            self.preroll.clear()
            self.carried = self.pending_audio = b""
            self.carried_bytes = 0
            self.silence_s = 0.0
            if had_speech and self.listen_ahead:
                self.listen_ahead.reset()
            if (
                had_speech
                and self.pending
                and self.utterance_final
                and not self.utterance_final.is_set()
            ):
                # Muting discards a partial utterance, but leaves a submitted task running.
                task, self.pending = self.pending, None
                self.utterance_final = None
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.release()
            if had_speech:
                await self.broadcast({"type": "speech_stopped"})
            if self.dictating:
                self.dictating = False
                await self.broadcast({"type": "dictation", "on": False})
        await self.broadcast(
            {
                "type": "mic_state",
                "active": active,
                "pending": pending,
                "message": message[:200],
            }
        )

    async def close_bar(self) -> None:
        self.native_controls_active = False
        self.set_composing(False)
        if self.bar:
            bar, self.bar = self.bar, None
            await asyncio.to_thread(bar.close)
            if MACOS and self.tabs:
                self.tabs.page.pointer_bar = None
                self.tabs.page.hidden_process_id = None
                if hasattr(self.tabs.page, "monitor"):
                    self.tabs.page.monitor.ignored_process_id = None
        if (
            self.bar_cleanup is not None
            and self.bar_cleanup is not asyncio.current_task()
        ):
            await self.bar_cleanup
            self.bar_cleanup = None

    def record(self, name: str, value: float) -> None:
        self.samples[name].append(value)

    def summary(self) -> dict:
        def stats(values: list[float]) -> dict | None:
            if not values:
                return None
            ordered = sorted(values)
            middle = len(ordered) // 2
            median = (
                ordered[middle]
                if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2
            )
            return {
                "n": len(values),
                "p50": round(median, 1),
                "p90": round(
                    ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 1
                ),
            }

        return {name: stats(values) for name, values in self.samples.items()}

    async def on_executor_event(self, event: dict) -> None:
        if event["type"] == "action":
            now = time.perf_counter()
            if self.speech_end is not None:
                self.record(
                    "speech_end_to_first_action_ms", (now - self.speech_end) * 1000
                )
                self.speech_end = None
            if self.delegate_received_at is not None:
                self.record(
                    "delegate_to_first_action_ms",
                    (now - self.delegate_received_at) * 1000,
                )
                self.delegate_received_at = None
            if self.last_action_t is not None:
                self.record("action_interval_ms", (now - self.last_action_t) * 1000)
            self.last_action_t = now
            self.record("model_ms", event["model_ms"])
            if event["prompt_tokens"]:
                self.record("prompt_tokens", event["prompt_tokens"])
            if event.get("cached_tokens") is not None:
                self.record("cached_tokens", event["cached_tokens"])
            description = " ".join(
                str(value)
                for name, value in event["action"].items()
                if name not in ("x", "y", "to_x", "to_y")
            )
            if event.get("status") == "failed":
                description = f"FAILED: {event.get('message', '')}: {description}"
            self.memory.record(EventKind.ACTION, description[:200])
            event = {**event, "summary": self.summary()}
        elif event["type"] == "assistant_message":
            self.memory.record(EventKind.DIALOGUE, f"Assistant: {event['text']}")
        elif event["type"] == "done":
            kind = (
                EventKind.INTERRUPTION
                if event.get("status") in ("failed", "stuck")
                else EventKind.RESULT
            )
            self.memory.record(kind, event["answer"][:200])
            if self.delegate_call_id is not None:
                await self.report_delegate_output(
                    self.delegate_call_id, event.get("answer") or "Done."
                )
        if event["type"] != "frame":
            await self.broadcast(event)

    async def ask_confirm(self, action: dict) -> bool:
        if self.pending_question is not None:
            raise RuntimeError("A clarification reply is already pending")
        self.pending_confirm = asyncio.get_running_loop().create_future()
        self.confirmation_id += 1
        if MACOS:
            # The question is answered with a click on the client's own window, which is not a takeover.
            self.tabs.page.monitor.client_process_id = self.client_process_id
        try:
            await self.broadcast(
                {
                    "type": "confirm_request",
                    "action": action,
                    "id": self.confirmation_id,
                    "desktop": DESKTOP,
                }
            )
            approved = await self.pending_confirm
            if not approved:
                self.confirm_declined = True
            return approved
        finally:
            self.pending_confirm = None
            if MACOS:
                self.tabs.page.monitor.client_process_id = None

    def current_question_id(self) -> int | None:
        if self.pending_question is not None and not self.pending_question.done():
            return self.question_id
        return None

    def cancel_question(self) -> None:
        pending, self.pending_question = self.pending_question, None
        self.question_owner = None
        self.question_replying = None
        if pending is not None and not pending.done():
            pending.cancel()

    def owns_question(
        self, question_id: int | None, pending: asyncio.Future[str]
    ) -> bool:
        return bool(
            self.pending_question is pending
            and not pending.done()
            and question_id == self.question_id
            and self.question_owner is not None
            and self.question_owner[0] is self.executor
            and not self.question_owner[0].stopped.is_set()
            and self.question_owner[1] is self.task
            and not self.question_owner[1].done()
        )

    async def ask_user(self, question: str, owner: Executor) -> str:
        if owner.stopped.is_set() or not self.clients:
            raise asyncio.CancelledError
        await owner.may_act.wait()
        if (
            self.executor is not owner
            or owner.stopped.is_set()
            or not self.clients
            or self.task is None
            or self.task.done()
        ):
            raise asyncio.CancelledError
        if self.pending_confirm is not None or self.pending_question is not None:
            raise RuntimeError("Another user reply is already pending")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("The clarification question must contain text")
        pending = asyncio.get_running_loop().create_future()
        self.question_id += 1
        question_id = self.question_id
        self.pending_question = pending
        self.question_owner = owner, self.task
        try:
            text = question.strip()
            self.memory.record(EventKind.DIALOGUE, f"Question: {text}")
            await self.broadcast(
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "text": text,
                    "id": question_id,
                }
            )
            return await pending
        finally:
            if self.pending_question is pending:
                self.pending_question = None
                self.question_owner = None

    async def answer_question(
        self, question_id: int, text: str, *, publish_text: bool = True
    ) -> None:
        pending = self.pending_question
        if (
            type(question_id) is not int
            or not isinstance(text, str)
            or not 0 < len(text.strip()) <= 10000
            or pending is None
            or not self.owns_question(question_id, pending)
            or self.pending_confirm is not None
        ):
            return
        text = text.strip()
        if is_stop(text):
            await self.stop("voice")
            return
        if self.question_replying is pending:
            return
        self.question_replying = pending
        try:
            if publish_text:
                await self.broadcast(
                    {"type": "user_text", "text": text, "partial": False}
                )
                if not self.owns_question(question_id, pending):
                    return
            await self.broadcast(
                {"type": "question_answered", "id": question_id, "text": text}
            )
            if self.owns_question(question_id, pending):
                self.memory.record(EventKind.DIALOGUE, f"User reply: {text}")
                pending.set_result(text)
        finally:
            if self.question_replying is pending:
                self.question_replying = None

    def remember_cancelled_response(self, response_id: str) -> None:
        self.cancelled_response_ids[response_id] = None
        if len(self.cancelled_response_ids) > MAX_CANCELLED_RESPONSES:
            self.cancelled_response_ids.pop(next(iter(self.cancelled_response_ids)))
        else:
            pass

    async def stop(self, reason: str, since: float | None = None) -> None:
        """Emergency stop: the stop flag is set synchronously, so no action starts after this call returns."""
        started = time.perf_counter()
        self.cancel_question()
        stopped_dictation = self.dictating and reason != "superseded"
        if reason == "superseded":
            pending = None
        else:
            self.stop_generation += 1
            self.dictating = False
            pending, self.pending = self.pending, None
            self.pending_text = None
            self.utterance_final = None
            self.carried = self.pending_audio = b""
            self.drop_speech()
            self.preroll.clear()
            self.silence_s = 0.0
            if self.listen_ahead:
                self.listen_ahead.reset()
        if self.executor:
            self.executor.stopped.set()
        if self.pending_confirm and not self.pending_confirm.done():
            self.pending_confirm.set_result(False)
        active = self.task
        self.task = self.task_text = None
        cancelled_call_id, self.delegate_call_id = self.delegate_call_id, None
        self.delegate_received_at = None
        self.last_action_t = None
        # A spoken stop is itself the pending request.
        interrupted = [
            task
            for task in (pending, active)
            if task and not task.done() and task is not asyncio.current_task()
        ]
        for task in interrupted:
            task.cancel()
        await asyncio.gather(*interrupted, return_exceptions=True)
        # A follow-up request may be about the page that is still opening.
        if reason != "superseded" and self.executor and not DESKTOP:
            await self.executor.stop_loading()
        if active in interrupted:
            self.record(
                "interrupt_to_stop_ms",
                (time.perf_counter() - (since or started)) * 1000,
            )
            self.memory.record(EventKind.INTERRUPTION, reason)
        if stopped_dictation and not self.dictating:
            await self.broadcast({"type": "dictation", "on": False})
        if self.front:
            if self.front_response_id is None:
                self.cancel_pending = reason != "superseded"
            else:
                self.remember_cancelled_response(self.front_response_id)
                self.cancel_pending = False
            await self.front_send({"type": "response.cancel"})
        if cancelled_call_id is not None and self.front:
            outcome = (
                "Task superseded by a new request."
                if reason == "superseded"
                else f"Task stopped ({reason})."
            )
            await self.send_delegate_output(cancelled_call_id, outcome)
        await self.broadcast(
            {
                "type": "stopped",
                "reason": reason,
                "gateway_ms": round((time.perf_counter() - started) * 1000, 2),
                "summary": self.summary(),
            }
        )

    def notify_speech_change(self) -> None:
        self.speech_event.set()
        self.speech_event = asyncio.Event()

    def drop_speech(self) -> None:
        """Forget an utterance that is cut off."""
        if len(self.speech) > NOISE_WINDOW_CHUNKS - NOISE_QUIETEST_CHUNKS:
            self.chunk_rms_levels.clear()
        else:
            pass
        self.speech.clear()
        self.notify_speech_change()

    def hold(self) -> None:
        if self.pending:
            # Note (Jiaxin Deng): new sound used to drop an utterance still being transcribed or routed, so a sentence
            # followed by a cough or a game sound was never heard. Its audio now leads the next utterance.
            # Speech meant for one window must not be typed into another.
            moved = DESKTOP and self.tabs.page.foreground() != self.input_target
            keep = not moved and len(self.pending_audio) <= MAX_CARRIED_BYTES
            self.carried = self.pending_audio if keep else b""
            self.pending.cancel()
            self.pending = None
            self.pending_text = None
        if DESKTOP:
            self.input_target = self.tabs.page.foreground()
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )
        if self.executor:
            self.executor.may_act.clear()

    def release(self) -> None:
        if (
            self.executor
            and not self.composing
            and not self.speech
            and not self.pending
        ):
            self.executor.may_act.set()

    def start_text(self, text: str, received: float) -> None:
        self.cancel_pending = False
        self.hold()
        self.carried = self.pending_audio = b""
        self.drop_speech()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        final = asyncio.Event()
        final.set()
        self.pending_text = text
        self.pending = asyncio.create_task(
            self.handle_utterance(
                text, received, final, question_id=self.current_question_id()
            )
        )

    def start_delegated_task(
        self, call_id: str, task_text: str, received: float
    ) -> None:
        if self.dictating:
            asyncio.create_task(
                self.send_delegate_output(
                    call_id, "Dictation mode is active; ignored delegated task."
                )
            )
            return
        if self.speech and self.silence_s > 0.0:
            speech_end: float | None = received - self.silence_s
        else:
            speech_end = self.last_speech_end
        self.last_speech_end = None
        # Let an in-flight local speech transcription (or buffered speech before ASR starts)
        # finish checking for a spoken stop before starting a delegated task.
        pending_stop_check = (
            self.pending
            if (
                self.pending is not None
                and not self.pending.done()
                and bool(self.pending_audio)
                and self.pending_text is None
            )
            else None
        )
        has_active_local_target = (
            bool(self.task and not self.task.done())
            or bool(self.pending_confirm and not self.pending_confirm.done())
            or self.pending_question is not None
        )
        wait_for_speech = pending_stop_check is not None or (
            bool(self.speech) and has_active_local_target
        )
        stop_gen = self.stop_generation
        if wait_for_speech:
            if self.deferred_delegate is not None and not self.deferred_delegate.done():
                self.deferred_delegate.cancel()
            self.deferred_delegate = asyncio.create_task(
                self.run_delegated_task(
                    call_id,
                    task_text,
                    received,
                    speech_end,
                    pending_stop_check=pending_stop_check,
                    wait_for_speech=True,
                    stop_gen=stop_gen,
                )
            )
            return
        self.cancel_pending = False
        self.hold()
        self.carried = self.pending_audio = b""
        self.drop_speech()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        self.pending = asyncio.create_task(
            self.run_delegated_task(call_id, task_text, received, speech_end)
        )

    async def send_delegate_output(self, call_id: str, output: str) -> None:
        if self.front is None:
            return
        cleaned = output.strip() or "Done."
        clipped = cleaned[:DELEGATE_OUTPUT_MAX_CHARS]
        await self.front_send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": clipped,
                },
            }
        )

    async def report_delegate_output(self, call_id: str, output: str) -> None:
        if self.front is None or self.delegate_call_id != call_id:
            return
        self.delegate_call_id = None
        await self.send_delegate_output(call_id, output)

    async def wait_for_speech_stop_check(
        self,
        pending_stop_check: asyncio.Task | None,
        stop_gen: int,
        received: float,
    ) -> bool:
        """Preserve buffered speech and finish checking it for a spoken stop.

        Returns True when a stop or dictation transition aborted the delegated task.
        """
        while True:
            if self.stop_generation != stop_gen or self.dictating:
                return True
            task = pending_stop_check
            pending_stop_check = None
            if (
                task is None
                and self.pending is not None
                and not self.pending.done()
                and bool(self.pending_audio)
                and self.pending_text is None
            ):
                task = self.pending
            if task is not None:
                audio_gen = self.speech_generation
                await asyncio.gather(asyncio.shield(task), return_exceptions=True)
                if self.stop_generation != stop_gen or self.dictating:
                    return True
                if not task.cancelled() and self.speech_generation == audio_gen:
                    return False
                continue
            if not self.speech:
                return False
            event = self.speech_event
            try:
                await asyncio.wait_for(event.wait(), timeout=VAD_EARLY_S)
            except asyncio.TimeoutError:
                if self.stop_generation != stop_gen or self.dictating:
                    return True
                if self.pending is not None and not self.pending.done():
                    continue
                if not self.speech:
                    return False
                # No more mic frames arrived within VAD_EARLY_S; run the stop check on buffered speech now.
                self.utterance_final = asyncio.Event()
                self.utterance_final.set()
                self.pending_audio = b"".join(self.speech)
                self.pending = asyncio.create_task(
                    self.handle_utterance(
                        self.pending_audio,
                        received - self.silence_s,
                        self.utterance_final,
                        self.carried_bytes,
                        question_id=self.speech_question_id,
                    )
                )

    async def run_delegated_task(
        self,
        call_id: str,
        task_text: str,
        received: float,
        speech_end: float | None = None,
        *,
        pending_stop_check: asyncio.Task | None = None,
        wait_for_speech: bool = False,
        stop_gen: int | None = None,
    ) -> None:
        task_started = False
        try:
            if wait_for_speech or pending_stop_check is not None:
                check_stop_gen = self.stop_generation if stop_gen is None else stop_gen
                aborted = await self.wait_for_speech_stop_check(
                    pending_stop_check, check_stop_gen, received
                )
                if aborted:
                    outcome = (
                        "Dictation mode is active; ignored delegated task."
                        if self.dictating
                        else "Task stopped (voice)."
                    )
                    await self.send_delegate_output(call_id, outcome)
                    return
                self.cancel_pending = False
                self.hold()
                self.carried = self.pending_audio = b""
                self.drop_speech()
                self.preroll.clear()
                self.silence_s = 0.0
                if self.listen_ahead:
                    self.listen_ahead.reset()
                self.pending = asyncio.current_task()
                if self.deferred_delegate is asyncio.current_task():
                    self.deferred_delegate = None
            await self.begin_task(task_text, speech_end, vision=True)
            self.delegate_call_id = call_id
            self.delegate_received_at = received
            self.confirm_declined = False
            task_started = True
            session = "\n".join(self.memory.lines())
            self.record("context_characters", len(session))
            session = session or "(nothing yet)"
            self.memory.record(EventKind.INSTRUCTION, task_text)
            await self.broadcast(
                {
                    "type": "task",
                    "text": task_text,
                    "route": DELEGATE_FUNCTION_NAME,
                    "call_id": call_id,
                }
            )
            prompt = (
                f"Session so far:\n{session}\n"
                f'The user now asks: "{task_text}"\n'
                f"(Delegated task; fix misheard names, for example {VOCABULARY}. "
                "If the new words revise or continue an earlier request, carry on from the current state of the screen.)"
            )
            result = await self.executor.run(prompt)
            if result == IGNORED:
                await self.broadcast({"type": "ignored", "text": task_text})
                await self.report_delegate_output(
                    call_id, "No screen action was needed."
                )
            elif self.delegate_call_id == call_id:
                outcome = (
                    "Action was declined by the user."
                    if self.confirm_declined
                    else "Task ended without completing."
                )
                await self.report_delegate_output(call_id, outcome)
        except asyncio.CancelledError:
            if self.delegate_call_id == call_id:
                await self.report_delegate_output(call_id, "Task was cancelled.")
            elif not task_started:
                outcome = (
                    "Task stopped (voice)."
                    if stop_gen is not None and self.stop_generation != stop_gen
                    else "Task was cancelled before starting."
                )
                await self.send_delegate_output(call_id, outcome)
            raise
        except Exception as exc:
            await self.broadcast(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
            failure = f"Task failed: {type(exc).__name__}: {exc}"
            if self.delegate_call_id == call_id:
                await self.report_delegate_output(call_id, failure)
            elif not task_started:
                await self.send_delegate_output(call_id, failure)
        finally:
            if self.deferred_delegate is asyncio.current_task():
                self.deferred_delegate = None
            if self.delegate_call_id == call_id:
                self.delegate_call_id = None
            if self.pending is asyncio.current_task():
                self.pending = None
                self.release()

    def make_executor(
        self, vision: bool, emit: Emit, confirm: Confirm | None = None
    ) -> Executor:
        separate = vision and VISION_URL != EXECUTOR_URL

        async def owned_emit(event: dict) -> None:
            if event["type"] == "assistant_message":
                if executor.stopped.is_set() or not self.clients:
                    return
                await executor.may_act.wait()
                if (
                    self.executor is not executor
                    or executor.stopped.is_set()
                    or not self.clients
                    or self.task is None
                    or self.task.done()
                ):
                    return
            await emit(event)

        async def ask(question: str) -> str:
            return await self.ask_user(question, executor)

        executor = Executor(
            VISION_URL if vision else EXECUTOR_URL,
            VISION_MODEL if vision else EXECUTOR_MODEL,
            self.tabs,
            owned_emit,
            confirm or self.ask_confirm,
            ask=ask if confirm is None else None,
            http=self.http,
            key_variable="VISION_API_KEY" if separate else "EXECUTOR_API_KEY",
            reasoning=VISION_REASONING if vision else EXECUTOR_REASONING,
        )
        return executor

    async def begin_task(
        self,
        text: str,
        since: float | None,
        *,
        vision: bool,
        executor: Executor | None = None,
        draft=None,
        click_count: tuple[int, int] | None = None,
    ) -> None:
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        self.cancel_question()
        if self.task and not self.task.done():
            await self.stop("superseded", since)
            if self.pending is not asyncio.current_task():
                raise asyncio.CancelledError
        if self.listen_ahead:
            self.listen_ahead.reset(keep=draft)
        self.task, self.task_text = asyncio.current_task(), text
        self.task_target = self.input_target, self.input_focus
        self.pending = None
        self.pending_text = None
        self.speech_end, self.last_action_t = since, None
        self.delegate_received_at = None
        self.executor = executor or self.make_executor(vision, self.on_executor_event)
        self.executor.click_count = click_count
        if self.composing:
            self.executor.may_act.clear()
        else:
            self.executor.may_act.set()

    async def handle_utterance(
        self,
        utterance: str | bytes,
        since: float | None,
        final: asyncio.Event,
        carried_bytes: int = 0,
        *,
        question_id: int | None = None,
    ) -> None:
        try:
            from_text = isinstance(utterance, str)
            if isinstance(utterance, bytes):
                await self.broadcast({"type": "phase", "phase": "recognizing"})
            if carried_bytes:
                text = await self.transcribe_carried(utterance, carried_bytes)
            elif isinstance(utterance, bytes):
                text = await self.transcribe(utterance)
            else:
                text = utterance
            if text and self.pending is asyncio.current_task():
                await self.route_utterance(
                    text,
                    since,
                    final,
                    question_id=question_id,
                    from_text=from_text,
                )
            elif self.pending is asyncio.current_task():
                await final.wait()
                await self.broadcast(
                    {"type": "ignored", "text": "", "reason": "no_speech"}
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(utterance, str) and asyncio.current_task() not in (
                self.pending,
                self.task,
            ):
                return
            # Note (Sh-Gao): a discarded partial will never get a final signal, even if its transport raises during cancellation.
            if not final.is_set():
                if self.pending is not asyncio.current_task():
                    return
                await final.wait()
            await self.broadcast(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "terminal": (
                        self.task is asyncio.current_task()
                        or self.task is None
                        or self.task.done()
                    ),
                }
            )
        finally:
            if self.pending is asyncio.current_task() and final.is_set():
                self.pending = None
                self.pending_text = None
                self.release()

    async def commit_transcript(self, text: str, partial: bool) -> None:
        if partial:
            await self.broadcast({"type": "user_text", "text": text, "partial": False})

    async def route_utterance(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        question_id: int | None = None,
        from_text: bool = False,
    ) -> None:
        stopping = is_stop(text)
        partial = not final.is_set() and not stopping
        await self.broadcast({"type": "user_text", "text": text, "partial": partial})
        if stopping:
            # Stopping early is the safe direction, so it does not wait for the end of the utterance.
            await self.stop("voice", since)
            return
        if self.pending_confirm and not self.pending_confirm.done():
            if question_id is not None:
                return
            pending = self.pending_confirm
            await final.wait()
            if pending.done() or pending is not self.pending_confirm:
                return
            await self.commit_transcript(text, partial)
            if pending.done() or pending is not self.pending_confirm:
                return
            # Note (Jiaxin Deng): routing an unclear reply such as "不可以" as a new request could submit anyway, so
            # anything but a plain yes only declines.
            pending.set_result(bool(YES_WORDS.fullmatch(text)))
            return
        if question_id is not None or self.pending_question is not None:
            pending = self.pending_question
            if pending is None or not self.owns_question(question_id, pending):
                return
            await final.wait()
            if not self.owns_question(question_id, pending):
                return
            await self.commit_transcript(text, partial)
            if not self.owns_question(question_id, pending):
                return
            if QUESTION_FILLER.fullmatch(text):
                await self.broadcast(
                    {"type": "ignored", "text": text, "reason": "filler"}
                )
                return
            replacement = QUESTION_REPLACEMENT.fullmatch(text)
            if replacement is None:
                await self.answer_question(question_id, text, publish_text=False)
                return
            text = replacement.group(1).strip()
            # Note (Jinyan): only an explicit replacement leaves the suspended task; ordinary answers need no router.
            await self.stop("superseded" if text else "voice", since)
            if not text or self.pending is not asyncio.current_task():
                return
            partial = False
        if not await self.dictate(text, since, final, partial=partial):
            if not from_text and self.front_delegate_ready and self.front is not None:
                return
            await self.broadcast({"type": "phase", "phase": "routing"})
            started = time.perf_counter()
            executor = run = None
            # Note (Jiaxin Deng): a request spoken mid-task would be planned on the old task's screen; m_correction_en
            # failed 3/7 that way.
            if (
                SPECULATE
                and instant(text) is None
                and not (self.task and not self.task.done())
            ):
                # Note (Jiaxin Deng): the speculative run may act only after begin_task, and its events wait for
                # adoption too, so a discarded run leaves no trace in the memory or the client.
                adopted = asyncio.Event()

                async def emit(event: dict) -> None:
                    await adopted.wait()
                    await self.on_executor_event(event)

                executor = self.make_executor(True, emit)
                # Read first: if the front window cannot be read, no run has been started that nothing would end.
                planned_on = self.tabs.page.foreground() if DESKTOP else None
                if self.listen_ahead:
                    executor.drafted = asyncio.get_running_loop().create_future()
                run = asyncio.create_task(executor.run(self.look_task(text)))
            try:
                routing = route_request(
                    self.http,
                    EXECUTOR_URL,
                    EXECUTOR_MODEL,
                    text,
                    self.memory.recent_lines(),
                    await self.tabs.describe(),
                    VOCABULARY,
                    EXECUTOR_REASONING,
                )
                draft = None
                if self.listen_ahead:
                    draft, route = await self.listen_ahead.route(text, routing)
                else:
                    route = await routing
                # A late reply after cancellation must not wait for a discarded utterance.
                if self.pending is not asyncio.current_task():
                    return
                route_ms = (time.perf_counter() - started) * 1000
                self.record("route_ms", route_ms)
                # Nothing takes effect on a partial utterance: the user may still be talking.
                await final.wait()
                if self.pending is not asyncio.current_task():
                    return
                await self.commit_transcript(text, partial)
                if self.pending is not asyncio.current_task():
                    return
                if route["action"] == "ignore":
                    self.pending_text = None
                    await self.broadcast({"type": "ignored", "text": text})
                    return
                look = route["action"] == "look"
                # A step planned on a window that is no longer in front would be cancelled; plan again instead.
                if run and DESKTOP and self.tabs.page.foreground() != planned_on:
                    executor.stopped.set()
                    run.cancel()
                    await asyncio.gather(run, return_exceptions=True)
                    executor = run = None
                await self.begin_task(
                    text,
                    since,
                    vision=look,
                    executor=executor if look else None,
                    draft=draft,
                    click_count=route.get("click_count") if look else None,
                )
                if not run or draft is not None:
                    task = self.look_task(text)
                self.memory.record(EventKind.INSTRUCTION, text)
                await self.broadcast(
                    {"type": "task", "text": text, "route": route["action"]}
                )
                if look:
                    await self.broadcast({"type": "phase", "phase": "observing"})
                    if draft is not None:
                        note = await self.listen_ahead.perform(
                            self.executor, draft, settle=not run
                        )
                        task += note
                    if run:
                        adopted.set()
                        if executor.drafted:
                            executor.drafted.set_result(
                                draft.action if draft and draft.used else None
                            )
                    try:
                        outcome = await (run or self.executor.run(task))
                    except (httpx.HTTPError, anthropic.APIError, ValueError):
                        if not (run and draft and draft.used) or executor.metrics:
                            raise
                        # Note (Jiaxin Deng): the speculative request failed after the draft had acted, so the rest
                        # of the request is planned again instead of being lost.
                        executor.drafted = executor.prefill = None
                        executor.messages.clear()
                        await executor.settle("", [], None, None)
                        outcome = await executor.run(task)
                    if outcome == IGNORED:
                        await self.broadcast(
                            {"type": "ignored", "text": text, "terminal": True}
                        )
                else:
                    await self.fast(route, route_ms)
            finally:
                if run:
                    if not run.done():
                        executor.stopped.set()
                        run.cancel()
                    await asyncio.gather(run, return_exceptions=True)

    def look_task(self, text: str) -> str:
        session = "\n".join(self.memory.lines())
        self.record("context_characters", len(session))
        session = session or "(nothing yet)"
        names = [name.strip() for name in VOCABULARY.split(",") if name.strip()]
        # The session also holds what the executor typed, and a name it got wrong must not count as heard.
        said = [line for line in session.splitlines() if line.startswith("User")]
        heard = [name for name in names if name in "\n".join([*said, text])]
        examples = VOCABULARY
        if heard:
            # Note (Jiaxin Deng): with only the list, Qwen typed SGLang for every SGLive that was heard right (30/30).
            others = [name for name in names if name not in heard]
            examples = f"{', '.join(heard + others)}; already spelled right: {', '.join(heard)}"
        return f'Session so far:\n{session}\nThe user now says: "{text}"\n(Speech transcript; fix misheard names, for example {examples}. {self.revision_note(session)})'

    @staticmethod
    def revision_note(session: str) -> str:
        # Note (Jiaxin Deng): a first request keeps main's wording; with the new one Qwen clicked a dropdown's option
        # instead of selecting it (s_track 0/3, from 3/3).
        if session == "(nothing yet)":
            return "If the new words revise or continue an earlier request, carry on from the current state of the screen."
        # Note (Jiaxin Deng): stopped before its first search ran, the request was still dropped to "search vLLM" (0/6 with
        # LISTEN_AHEAD) until the note named the request it revises.
        earlier = [line for line in session.splitlines() if line.startswith('User: "')]
        request = (
            f"an earlier request ({earlier[-1][6:]})"
            if earlier
            else "an earlier request"
        )
        return (
            f"If the new words revise {request}, do the revised request: keep every part of it the new words "
            "do not change. If they continue one, carry on. Either way start from the current state of the screen."
        )

    async def dictate(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        partial: bool = False,
    ) -> bool:
        """Handles an utterance that starts, continues or ends dictation mode; False when it is none of these."""
        entering = None if self.dictating else DICTATION_ON.match(text)
        if not self.dictating and not entering:
            return False
        await final.wait()
        await self.commit_transcript(text, partial)
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        if entering:
            await self.begin_task(text, since, vision=False)
            self.dictating = True
            text = entering.group(1)
        leaving = DICTATION_OFF.search(text)
        text = (text[: leaving.start()] if leaving else text).strip()
        if entering:
            await self.broadcast(
                {"type": "dictation", "on": True, "typing": bool(text)}
            )
        try:
            if not text:
                return True
            elif not entering:
                await self.begin_task(text, since, vision=False)
            else:
                pass
            # The few editing words that stay commands inside the mode; everything else is text.
            phrase = text.strip().rstrip("。.!！ ")
            editing_key: str | None
            if ENGLISH_UNDO.match(phrase):
                editing_key = shortcut_key("z")
            elif ENGLISH_SELECT_ALL.match(phrase):
                editing_key = shortcut_key("a")
            elif ENGLISH_NEWLINE.match(phrase):
                editing_key = "Enter"
            else:
                editing_key = KEYS.get(phrase)
            self.memory.record(EventKind.DICTATION, text)
            await self.fast(
                (
                    {"action": "press_key", "key": editing_key}
                    if editing_key
                    else {"action": "type_text", "text": text}
                ),
                0.0,
            )
        finally:
            if leaving and self.dictating:
                self.dictating = False
                await self.broadcast({"type": "dictation", "on": False})
            else:
                pass
        return True

    async def fast(self, action: dict, route_ms: float) -> None:
        """A request the router resolved by itself: one deterministic action, no screenshot loop."""
        page, kind = self.tabs.page, action["action"]
        target, focus = self.task_target
        self.fast_action_id += 1
        action_details = {
            "action_id": self.fast_action_id,
            "step": 0,
            "px": None,
            "action": action.copy(),
        }
        await self.on_executor_event({"type": "action_started", **action_details})
        if MACOS and focus is None and await page.page_ready(target):
            # The browser had no focus to read when the user began to speak. Input since then changes the target.
            focus = page.focus(target)
        if not await self.executor.allowed(action, target, focus):
            return
        started = time.perf_counter()
        try:
            if MACOS:
                if self.executor.stopped.is_set() or not self.executor.may_act.is_set():
                    return
                await page.act(
                    target,
                    action,
                    may_act=self.executor.may_act,
                    stopped=self.executor.stopped,
                    expected_hits=self.executor.approved_desktop_hits,
                )
            elif kind == "type_text":
                await page.keyboard.type(action["text"])
            elif kind == "press_key":
                async with released_on_cancel(page):
                    await page.keyboard.press(
                        normalize_shortcut(action["key"], desktop=DESKTOP)
                    )
            elif kind == "open_app":
                await page.open_app(action["name"])
            elif kind == "switch_tab":
                if not 1 <= action["index"] <= len(self.tabs.pages):
                    raise ValueError(
                        f"no tab {action['index']}; {await self.tabs.describe()}"
                    )
                self.tabs.index = action["index"] - 1
                await self.tabs.page.bring_to_front()
            else:
                raise ValueError(f"unknown route {kind}")
        except Exception as exc:
            # Report the attempt without changing the latency sample count or error handling.
            await self.broadcast(
                {
                    "type": "action",
                    **action_details,
                    "action": action,
                    "t": time.time(),
                    "model_ms": route_ms,
                    "exec_ms": (time.perf_counter() - started) * 1000,
                    "prompt_tokens": None,
                    "status": "failed",
                    "message": str(exc)[:200],
                    "summary": self.summary(),
                }
            )
            raise
        await self.on_executor_event(
            {
                "type": "action",
                **action_details,
                "action": action,
                "t": time.time(),
                "model_ms": route_ms,
                "exec_ms": (time.perf_counter() - started) * 1000,
                "prompt_tokens": None,
                "status": "succeeded",
            }
        )
        # Fast actions already record their result in memory as an action.
        await self.broadcast(
            {
                "type": "done",
                "status": "completed",
                "answer": "",
                "dictation": self.dictating,
            }
        )

    async def transcribe_carried(self, pcm: bytes, carried_bytes: int) -> str:
        # Note (Jiaxin Deng): joined to the sentence before it, "停" comes back as "打开下一关，停", which is no stop phrase, so
        # the new speech is also heard on its own, and a stop does not wait for the longer transcript.
        joined = asyncio.create_task(self.transcribe(pcm))
        try:
            text = await self.transcribe(pcm[carried_bytes:])
            return text if is_stop(text) else await joined
        finally:
            joined.cancel()
            await asyncio.gather(joined, return_exceptions=True)

    async def transcribe(self, pcm: bytes, sample: str = "asr_ms") -> str:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(MIC_RATE)
            wav.writeframes(pcm)
        if VAD_TRACE:
            # Each utterance as sent, so a transcript that lost words can be replayed.
            try:
                folder = Path(VAD_TRACE).with_name("utterances")
                folder.mkdir(exist_ok=True)
                folder.joinpath(f"{time.time():.3f}.wav").write_bytes(buffer.getvalue())
            except OSError:
                pass
        started = time.perf_counter()
        reply = await self.http.post(
            f"{ASR_URL}/audio/transcriptions",
            files={"file": ("utterance.wav", buffer.getvalue(), "audio/wav")},
            # Note (Jiaxin Deng): Qwen3-ASR takes the names as a prompt; without it "Slay the Spire 2" came out as "state despire".
            # Other ASR models reject a prompt or take it as the instruction.
            data={"model": ASR_MODEL}
            | ({"prompt": VOCABULARY} if "qwen3-asr" in ASR_MODEL.lower() else {}),
        )
        text = reply.raise_for_status().json().get("text", "").strip()
        self.record(sample, (time.perf_counter() - started) * 1000)
        if VAD_TRACE:
            trace(f"asr {text!r}")
        return "" if only_vocabulary(text) else text

    async def on_mic(self, pcm: bytes) -> None:
        seconds = len(pcm) / 2 / MIC_RATE
        samples = array("h", pcm)
        rms = (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5
        self.quiet_s = 0.0 if rms >= VAD_RMS else self.quiet_s + seconds
        if self.quiet_s >= VAD_SILENCE_S:
            self.chunk_rms_levels.clear()
        else:
            self.chunk_rms_levels.append(rms)
        if len(self.chunk_rms_levels) == NOISE_WINDOW_CHUNKS:
            noise_rms = sorted(self.chunk_rms_levels)[NOISE_QUIETEST_CHUNKS - 1]
            speech_to_noise_ratio = (
                SPEECH_CONTINUE_TO_NOISE_RATIO
                if self.speech
                else SPEECH_START_TO_NOISE_RATIO
            )
            is_speech = rms >= max(VAD_RMS, speech_to_noise_ratio * noise_rms)
        else:
            is_speech = rms >= VAD_RMS
        self.cancel_pending = self.cancel_pending and not is_speech
        if self.front:
            await self.front_send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                    "sglang": {"seq": self.front_seq},
                }
            )
            self.front_seq += 1
        self.mic_ms += seconds * 1000
        if VAD_TRACE:
            trace(f"rms {rms:.0f}")
        if is_speech:
            starting = not self.speech
            if starting:
                interrupted_text = self.pending_text
                self.hold()
                question_id = self.current_question_id()
                if self.carried and self.speech_question_id != question_id:
                    self.carried = b""
                self.speech_question_id = question_id
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                self.speech = (
                    [self.carried, *self.preroll]
                    if self.carried
                    else list(self.preroll)
                )
                self.carried_bytes = len(self.carried)
                self.carried = b""
            elif self.pending:
                # The user kept talking: what was computed from the partial utterance is discarded.
                self.pending.cancel()
                self.pending = None
            self.speech.append(pcm)
            self.speech_generation += 1
            self.silence_s = 0.0
            self.last_speech_end = None
            self.notify_speech_change()
            if self.partials:
                if starting:
                    self.listen_ahead.reset()
                self.partials.feed(self.speech, len(self.speech) * seconds)
            if starting:
                # Note (Sh-Gao): close only the unstarted text request, before the client starts tracking the new speech.
                if interrupted_text is not None:
                    await self.broadcast(
                        {
                            "type": "ignored",
                            "text": interrupted_text,
                            "reason": "interrupted_by_speech",
                        }
                    )
                    if not self.speech:
                        return
                await self.broadcast({"type": "speech_started"})
        elif not self.speech:
            self.preroll.append(pcm)
        else:
            self.speech.append(pcm)
            self.silence_s += seconds
            spoken_s = len(self.speech) * seconds - self.silence_s
            needs_local_asr = (
                not (self.front_delegate_ready and self.front is not None)
                or self.dictating
                or bool(self.pending_confirm and not self.pending_confirm.done())
                or self.pending_question is not None
                or bool(self.task and not self.task.done())
            )
            # Note (Jiaxin Deng): a spoken "停" can be a single 128 ms chunk; a longer minimum dropped it unheard.
            if (
                needs_local_asr
                and self.silence_s >= VAD_EARLY_S
                and not self.pending
                and spoken_s >= 0.1
            ):
                self.utterance_final = asyncio.Event()
                self.pending_audio = b"".join(self.speech)
                # Latencies are measured from the true end of speech, not from the end of the silence.
                self.pending = asyncio.create_task(
                    self.handle_utterance(
                        self.pending_audio,
                        time.perf_counter() - self.silence_s,
                        self.utterance_final,
                        self.carried_bytes,
                        question_id=self.speech_question_id,
                    )
                )
            if self.silence_s >= VAD_SILENCE_S:
                self.last_speech_end = time.perf_counter() - self.silence_s
                self.speech = []
                self.preroll.clear()
                if self.pending:
                    self.utterance_final.set()
                    if self.pending.done():
                        self.pending = None
                self.release()
                await self.broadcast({"type": "speech_stopped"})
            self.notify_speech_change()

    async def front_send(self, event: dict) -> None:
        try:
            await self.front.send(
                json.dumps({"event_id": f"gw-{time.monotonic_ns()}", **event})
            )
        except Exception as exc:
            self.front = None
            self.front_delegate_ready = False
            self.delegate_call_id = None
            await self.broadcast({"type": "error", "message": f"front closed: {exc}"})

    async def close_front(self) -> None:
        if self.front_task:
            self.front_task.cancel()
            await asyncio.gather(self.front_task, return_exceptions=True)
            self.front_task = self.front = None
            self.front_delegate_ready = False
            self.delegate_call_id = None
            self.front_seq = 0
            self.mic_ms = 0.0

    async def front_loop(self) -> None:
        # Note (Jiaxin Deng): exactly one loop per gateway. Two of them fight over the server's single session slot and the
        # loser's cleanup used to drop the winner's connection.
        while True:
            if not self.clients:
                await asyncio.sleep(1)
                continue
            try:
                async with websockets.connect(FRONT_WS, max_size=None) as front:
                    self.front_response_id = None
                    self.cancelled_response_ids.clear()
                    self.cancel_pending = False
                    session_config: dict = {
                        "instructions": FRONT_INSTRUCTIONS,
                        "sglang": {"max_slice_nums": 1},
                    }
                    if FRONT_DELEGATE:
                        session_config["tools"] = [DELEGATE_TOOL]
                    await front.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "event_id": "gw-cfg",
                                "session": session_config,
                            }
                        )
                    )
                    async for raw in front:
                        event = json.loads(raw)
                        kind = event.get("type", "")
                        if kind == "session.updated":
                            self.front = front
                            self.front_delegate_ready = FRONT_DELEGATE
                            await self.broadcast(
                                {
                                    "type": "front_ready",
                                    "delegate": self.front_delegate_ready,
                                }
                            )
                        elif kind == "response.created":
                            self.front_response_id = (event.get("response") or {}).get(
                                "id"
                            )
                            if (
                                self.cancel_pending
                                and self.front_response_id is not None
                            ):
                                self.remember_cancelled_response(self.front_response_id)
                                self.cancel_pending = False
                            else:
                                pass
                        elif (
                            kind == "response.done"
                            and (event.get("response") or {}).get("id")
                            == self.front_response_id
                        ):
                            self.front_response_id = None
                        elif kind == "response.output_audio.delta" and (
                            event.get("response_id") not in self.cancelled_response_ids
                        ):
                            await self.broadcast(
                                {"type": "front_audio", "pcm": event["delta"]}
                            )
                        elif kind == "response.output_audio_transcript.delta" and (
                            event.get("response_id") not in self.cancelled_response_ids
                        ):
                            await self.broadcast(
                                {"type": "front_text", "text": event["delta"]}
                            )
                        elif kind == "response.function_call_arguments.done" and (
                            event.get("response_id") not in self.cancelled_response_ids
                        ):
                            if self.front_delegate_ready:
                                self.handle_front_function_call(event)
                        elif kind == "error" or kind.startswith("session.c"):
                            await self.broadcast(
                                {"type": "front_event", "event": event}
                            )
            except Exception as exc:
                await self.broadcast(
                    {"type": "error", "message": f"front: {type(exc).__name__}: {exc}"}
                )
            # A closed front session (for example context_exhausted) is replaced; the executor and its task are untouched.
            self.front = None
            self.front_delegate_ready = False
            self.delegate_call_id = None
            self.front_seq = 0
            self.mic_ms = 0.0
            await asyncio.sleep(1)

    def handle_front_function_call(self, event: dict) -> None:
        if (
            not self.front_delegate_ready
            or event.get("name") != DELEGATE_FUNCTION_NAME
            or event.get("response_id") in self.cancelled_response_ids
        ):
            return
        call_id = event.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            return
        raw_arguments = event.get("arguments", "")
        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError:
                return
        elif isinstance(raw_arguments, dict):
            parsed = raw_arguments
        else:
            return
        if not isinstance(parsed, dict):
            return
        task_text = parsed.get("task")
        if not isinstance(task_text, str) or not task_text.strip():
            return
        self.start_delegated_task(call_id, task_text.strip(), time.perf_counter())

    async def frame_loop(self) -> None:
        last_front = 0.0
        while True:
            await asyncio.sleep(0.2)
            if not self.clients:
                continue
            if all(not task or task.done() for task in (self.task, self.pending)):
                self.tabs.follow()
            else:
                pass
            preview = not self.clients.issubset(self.without_frames)
            if not preview and (
                not self.front or time.monotonic() - last_front < FRONT_FRAME_PERIOD_S
            ):
                continue
            try:
                shot = await self.tabs.page.screenshot(
                    type="jpeg", quality=55, timeout=2000
                )
                if preview:
                    titles = await self.tabs.titles()
            except Exception:
                continue
            encoded = base64.b64encode(shot).decode()
            if preview:
                await self.broadcast(
                    {
                        "type": "frame",
                        "jpeg": encoded,
                        "url": self.tabs.page.url,
                        "tabs": titles,
                        "active": self.tabs.index,
                    }
                )
            if self.front and time.monotonic() - last_front >= FRONT_FRAME_PERIOD_S:
                last_front = time.monotonic()
                await self.front_send(
                    {
                        "type": "sglang.input_image.append",
                        "image": encoded,
                        "sglang": {"t_ms": self.mic_ms},
                    }
                )


gateway = Gateway()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if NATIVE_CLIENT and FRONT_WS:
        raise RuntimeError(
            "Native audio playback is unsupported; use --front-ws off with --native-client."
        )
    if gateway.http.is_closed:
        gateway.http = httpx.AsyncClient(timeout=60)
    else:
        pass
    warming = asyncio.create_task(warm_up(gateway, ASR_URL, VOCABULARY))
    if DESKTOP:
        loop = asyncio.get_running_loop()

        def notify(is_escape: bool, is_bar_input: bool = False) -> None:
            loop.call_soon_threadsafe(gateway.on_input, is_escape, is_bar_input)

        if STATUS_BAR:
            try:
                gateway.start_bar()
            except OSError as exc:
                print(f"Optional status bar unavailable: {exc}", file=sys.stderr)
        if MACOS:
            try:
                monitor = InputMonitor(notify)
                monitor.ignored_process_id = (
                    gateway.bar.process.pid if gateway.bar else None
                )
            except RuntimeError:
                await gateway.close_bar()
                raise
            try:
                page = DesktopPage(
                    monitor, gateway.bar.process.pid if gateway.bar else None
                )
                page.pointer_bar = gateway.bar
                gateway.tabs = Tabs([page])
            except RuntimeError:
                monitor.stop()
                await gateway.close_bar()
                raise
            listeners = (monitor,)
        else:
            gateway.tabs = Tabs([DesktopPage()])
            listeners = on_physical_input(notify)
        frames = (
            asyncio.create_task(gateway.frame_loop())
            if not NATIVE_CLIENT or FRONT_WS
            else None
        )
        native_client = (
            asyncio.create_task(NativeDesktopClient(settings.native_client_url).run())
            if NATIVE_CLIENT
            else None
        )
        try:
            yield
        finally:
            for listener in listeners:
                listener.stop()
            warming.cancel()
            await asyncio.gather(warming, return_exceptions=True)
            if native_client is not None:
                native_client.cancel()
                await asyncio.gather(native_client, return_exceptions=True)
            await gateway.stop("shutdown")
            await gateway.close_bar()
            if frames is not None:
                frames.cancel()
                await asyncio.gather(frames, return_exceptions=True)
            await gateway.close_front()
            await gateway.http.aclose()
        return
    playwright = await async_playwright().start()
    # A fresh Chromium with an empty profile: nothing of the user's own browser or desktop is reachable.
    # Note (Jiaxin Deng): --cdp-port lets a demo recorder attach to this same page to capture it; off by default.
    debug = (
        [f"--remote-debugging-port={settings.cdp_port}"] if settings.cdp_port else []
    )
    browser = await playwright.chromium.launch(headless=not HEADED, args=debug)
    context = await browser.new_context(viewport=VIEWPORT)
    pages = []
    for url in START_URL.split(","):
        pages.append(await context.new_page())
        await pages[-1].goto(url)
    gateway.tabs = Tabs(pages)
    gateway.tabs.watch(context)
    await pages[0].bring_to_front()
    # Note (Yanchuan Tang): the page's own screenshots hold no other window, so the model does not see the bar here either.
    if (
        HEADED
        and STATUS_BAR
        and sys.platform in BAR_PACKAGES
        and all(
            importlib.util.find_spec(package) for package in BAR_PACKAGES[sys.platform]
        )
    ):
        try:
            gateway.start_bar()
        except OSError as exc:
            print(f"Optional status bar unavailable: {exc}", file=sys.stderr)
    frames = asyncio.create_task(gateway.frame_loop())
    try:
        yield
    finally:
        try:
            warming.cancel()
            await asyncio.gather(warming, return_exceptions=True)
            await gateway.stop("shutdown")
            await gateway.close_bar()
            frames.cancel()
            await asyncio.gather(frames, return_exceptions=True)
            await gateway.close_front()
            await playwright.stop()
        finally:
            await gateway.http.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index() -> Response:
    if NATIVE_CLIENT:
        return Response(status_code=404)
    return FileResponse(ROOT / "client" / "index.html")


@app.get("/metrics")
async def metrics() -> dict:
    return gateway.summary()


def loopback_peer(socket: WebSocket) -> bool:
    return bool(socket.client) and socket.client.host in ("127.0.0.1", "::1")


def loopback_name(socket: WebSocket) -> bool:
    return socket.url.hostname in ("127.0.0.1", "::1", "localhost")


def own_page(socket: WebSocket) -> bool:
    """Whether the client is the page this gateway serves, or a script, which sends no Origin."""
    origin = socket.headers.get("origin")
    if origin is None:
        return True
    # Note (Jiaxin Deng): any site the user visits can open a WebSocket to localhost, and with DNS rebinding its
    # Origin matches the Host header, so a loopback connection must also use a loopback name.
    if loopback_peer(socket) and not loopback_name(socket):
        return False
    page = urlsplit(origin)
    port = {"http": 80, "https": 443}.get(page.scheme)
    return (page.hostname, page.port or port) == (
        socket.url.hostname,
        socket.url.port or port,
    )


def local_client(socket: WebSocket) -> bool:
    return loopback_peer(socket) and loopback_name(socket) and own_page(socket)


DUPLICATE_PAGE = 4001


@app.websocket("/ws")
async def client_socket(socket: WebSocket) -> None:
    if not own_page(socket) or (DESKTOP and not local_client(socket)):
        await socket.close(code=1008)
        return
    if DESKTOP and gateway.desktop_connected:
        # The page tells this code apart from a failure, and says another page is in use.
        await socket.accept()
        await socket.close(code=DUPLICATE_PAGE)
        return
    gateway.desktop_connected = DESKTOP
    try:
        await socket.accept()
        gateway.clients.add(socket)
        if DESKTOP:
            gateway.desktop_ending = False
            gateway.composing = False
            gateway.mic_active = gateway.mic_pending = False
            gateway.native_controls_active = bool(MACOS and gateway.bar_is_available())
            if MACOS and gateway.bar is not None and not gateway.native_controls_active:
                await gateway.close_bar()
            await gateway.broadcast(
                {
                    "type": "session_state",
                    "connected": True,
                    "native_controls": gateway.native_controls_active,
                    **(gateway.tabs.page.initial_pointer() if MACOS else {}),
                }
            )
            await gateway.broadcast(
                {"type": "mic_state", "active": False, "pending": False}
            )
        if FRONT_WS and gateway.front_task is None:
            gateway.front_task = asyncio.create_task(gateway.front_loop())
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect" or (
                DESKTOP and gateway.desktop_ending
            ):
                break
            elif message.get("bytes") is not None:
                await gateway.on_mic(message["bytes"])
            else:
                event = json.loads(message["text"])
                received = time.perf_counter()
                if event["type"] == "mic_state":
                    await gateway.receive_mic_state(event)
                elif event["type"] == "stop":
                    await gateway.stop("button", received)
                elif (
                    event["type"] == "confirm"
                    and event.get("id") == gateway.confirmation_id
                    and gateway.pending_confirm
                    and not gateway.pending_confirm.done()
                ):
                    gateway.pending_confirm.set_result(event.get("ok") is True)
                elif event["type"] == "question_response":
                    await gateway.answer_question(event.get("id"), event.get("text"))
                elif event["type"] == "text":
                    gateway.start_text(event["text"], received)
                elif event["type"] == "hello":
                    if "pid" in event:
                        pid = event["pid"]
                        gateway.client_process_id = pid if type(pid) is int else None
                    if event.get("frames") is False:
                        gateway.without_frames.add(socket)
                    elif event.get("frames") is True:
                        gateway.without_frames.discard(socket)
                elif event["type"] == "goto" and not DESKTOP:
                    await gateway.tabs.page.goto(event["url"])
    except WebSocketDisconnect:
        pass
    finally:
        gateway.clients.discard(socket)
        gateway.without_frames.discard(socket)
        if not gateway.clients:
            gateway.client_process_id = None
        else:
            pass
        if DESKTOP:
            await gateway.stop("disconnect")
            gateway.memory.reset()
            await gateway.close_front()
            gateway.mic_active = gateway.mic_pending = False
            gateway.native_controls_active = False
            await gateway.broadcast(
                {"type": "mic_state", "active": False, "pending": False}
            )
            await gateway.broadcast({"type": "session_state", "connected": False})
            gateway.set_composing(False)
            gateway.desktop_connected = gateway.desktop_ending = False
        elif not gateway.clients:
            if gateway.dictating or gateway.pending_question is not None:
                await gateway.stop("disconnect")
            # Note (Yanchuan Tang): the browser session outlives its clients, and what the last one said must not reach the next one's prompts.
            gateway.memory.reset()
            # Nor may its speech still being transcribed be carried into the next client's first utterance.
            gateway.carried = gateway.pending_audio = b""
            if gateway.speech:
                # Cut off mid-sentence: a running task must not stay held for speech that will never end.
                gateway.drop_speech()
                if gateway.pending:
                    gateway.pending.cancel()
                    gateway.pending = None
                gateway.release()
