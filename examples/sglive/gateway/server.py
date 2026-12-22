"""Connect the web client and model services to a browser or desktop executor."""

from __future__ import annotations

import asyncio
import base64
import collections
import importlib.util
import io
import json
import math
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
from fastapi.responses import FileResponse
from gateway.bar import BarProcess
from gateway.executor import DESKTOP, IGNORED, MACOS, VIEWPORT, Executor, Tabs
from gateway.listen_ahead import LISTEN_AHEAD, AsrPartials, ListenAhead
from gateway.memory import EventKind, SessionMemory
from gateway.router import KEYS, instant, route_request
from playwright.async_api import async_playwright

if MACOS:
    from gateway.macos import DesktopPage
    from gateway.macos_input import InputMonitor
elif DESKTOP and sys.platform == "win32":
    from gateway.desktop import DesktopPage, on_physical_input
elif DESKTOP:
    raise RuntimeError("DESKTOP=1 requires macOS or Windows")

ROOT = Path(__file__).parent.parent
EXECUTOR_URL = os.environ.get("EXECUTOR_BASE_URL", "http://127.0.0.1:28903/v1")
EXECUTOR_MODEL = os.environ.get("EXECUTOR_MODEL", "Qwen/Qwen3.8-27B")
# The screenshot executor can be a different model (for example claude-sonnet-5-5); the text router stays local.
VISION_MODEL = os.environ.get("VISION_MODEL", EXECUTOR_MODEL)
# The server for VISION_MODEL when it is not the router's.
VISION_URL = os.environ.get("VISION_BASE_URL", EXECUTOR_URL)
ASR_URL = os.environ.get("ASR_BASE_URL", "http://127.0.0.1:28902/v1")
ASR_MODEL = os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
FRONT_WS = os.environ.get("FRONT_WS", "off").removeprefix(
    "off"
)  # "off" or empty disables the front
# Comma-separated: one browser tab per URL.
START_URL = os.environ.get("START_URL", (ROOT / "testpage" / "form.html").as_uri())

# Screen frames fill the front model's 8192-token context quickly, so it gets one unsliced frame every few seconds.
FRONT_FRAME_PERIOD_S = float(os.environ.get("FRONT_FRAME_PERIOD_S", "4"))
# The voices the front can speak in are recordings it is conditioned on (reference_audio), not built-in speakers:
# every PCM16 WAV in FRONT_VOICE_DIR, and FRONT_VOICE, which is also the starting voice. Unset keeps the model's own.
FRONT_VOICE_DIR = os.environ.get("FRONT_VOICE_DIR", "")
FRONT_VOICE = os.environ.get("FRONT_VOICE", "")
# The front server's limits for a reference recording.
MAX_VOICE_BYTES = 1024 * 1024
MAX_VOICE_S = 30
MIC_RATE = 16000
SESSION_LOG = ROOT / "results" / "sessions" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
if not DESKTOP:
    SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
VAD_RMS = float(os.environ.get("VAD_RMS", "500"))
VAD_SILENCE_S = 0.6
# After this much silence the utterance is transcribed and its first step is computed speculatively; nothing is
# committed until VAD_SILENCE_S, and the work is thrown away if the user keeps talking.
VAD_EARLY_S = 0.25
# While the user keeps talking, the speech so far is transcribed this often for display only; 0 turns it off.
LIVE_CAPTION_S = float(os.environ.get("LIVE_CAPTION_S", "0"))
# Playwright engines the gateway can launch, and attaching to a browser the user started with a remote debugging port.
ENGINES = ("chromium", "firefox", "webkit")
ATTACH = "cdp"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
STOP_WORDS = re.compile(
    r"^\W*(?:(?:停|停下|停止|别动|等等|等一下|stop|halt)\W*)+$|急停|停下来|stop it|stop now",
    re.IGNORECASE,
)
YES_WORDS = re.compile(
    r"\s*(?:确认|确定|是的|yes|confirm|go ahead)[\s。.!！]*", re.IGNORECASE
)
DICTATION_NAMES = r"(?:记笔记|做笔记|听写|口述|记录)(?:模式)?"
DICTATION_ON = re.compile(
    rf"^\W*(?:请|帮我|我要|现在)*(?:开始|进入){DICTATION_NAMES}[\s，,。.!！:：]*(.*)$",
    re.DOTALL,
)
DICTATION_OFF = re.compile(
    rf"(?:结束|退出|停止|关闭){DICTATION_NAMES}\W*$|(?:听写|笔记)(?:结束|完毕)\W*$"
)
NO_WORDS = re.compile(r"不确认|不确定|取消|不要|不行|别发|\bno\b|cancel", re.IGNORECASE)
FRONT_INSTRUCTIONS = (
    "You are the voice of a browser assistant. A separate executor clicks and types for the user; you see the screen. "
    "When the user asks for something, acknowledge in a few words and stay quiet while it works. Never claim an action is done."
)
# Rare names that speech recognition tends to mangle; the executor restores them.
VOCABULARY = os.environ.get("VOCABULARY", "SGLang, SGLive, vLLM")
# The session memory keeps this many of the newest events word for word, and at most this many characters in all.
MEMORY_RECENT_EVENTS = int(os.environ.get("MEMORY_RECENT_EVENTS", "16"))
MEMORY_BUDGET_CHARACTERS = int(os.environ.get("MEMORY_BUDGET_CHARACTERS", "2000"))
# Desktop mode shows what was heard and what the agent is doing in a bar above every window. So does browser mode with a window of its own, which covers the page with the captions as an application does.
STATUS_BAR = os.environ.get("STATUS_BAR") != "0"
HEADED = os.environ.get("HEADED") == "1"
BAR_MODULE = "gateway.bar_macos" if sys.platform == "darwin" else "gateway.bar_windows"
# What the bar's window is drawn with, on the platforms that have a bar. Desktop mode requires these; browser mode runs without them, and then without the bar.
BAR_PACKAGES = {"darwin": ("AppKit", "Quartz"), "win32": ("tkinter",)}
# Start the first screenshot step while the router decides; it acts only if the route is "look".
SPECULATE = os.environ.get("SPECULATE") == "1"


class Gateway:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.desktop_connected = False
        # Note (Yanchuan Tang): the bar is a process of its own because a window needs the main thread, which runs the server.
        self.bar: BarProcess | None = None
        self.tabs = None
        self.playwright = None
        self.browser = None
        self.launchable: list[str] = []
        self.browser_state = {"type": "browser", "state": "disconnected"}
        # A client that just connected gets the current frame even when the screen has not changed.
        self.fresh_client = False
        self.captioning: asyncio.Task | None = None
        self.captioned_s = 0.0
        # Counts spoken utterances, so a client can tell a later transcript of the same one from a new one.
        self.utterance_no = 0
        self.task: asyncio.Task | None = None
        self.task_text: str | None = None
        self.pending: asyncio.Task | None = None
        self.input_target = self.input_focus = None
        self.confirmation_id = 0
        self.executor: Executor | None = None
        self.pending_confirm: asyncio.Future | None = None
        self.front = None
        self.front_socket = None
        self.front_task = None
        # "" is the model's own voice; the voice a session opened with is the one to return to when the front refuses another.
        self.voices = load_voices()
        self.voice = Path(FRONT_VOICE).stem if FRONT_VOICE else ""
        self.voice_applied = ""
        self.front_seq = 0
        self.mic_ms = 0.0
        self.http = httpx.AsyncClient(timeout=60)
        self.speech: list[bytes] = []
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=2)
        self.silence_s = 0.0
        self.speech_end: float | None = None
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
        text = json.dumps(
            {**event, "ts": round(time.time() * 1000)}, ensure_ascii=False, default=str
        )
        if event["type"] != "frame" and not DESKTOP:
            # Every session leaves a record, so a bad run can be diagnosed afterwards.
            with open(SESSION_LOG, "a", encoding="utf-8") as log:
                log.write(f"{time.time():.3f} {text}\n")
        if self.bar and event["type"] not in ("frame", "front_audio"):
            self.bar.send(event)
        for client in list(self.clients):
            try:
                await client.send_text(text)
            except Exception:
                self.clients.discard(client)

    def session_event(self) -> dict:
        return {
            "type": "session",
            "desktop": DESKTOP,
            "front": bool(FRONT_WS),
            "front_ready": self.front is not None,
            "executor_model": EXECUTOR_MODEL,
            "vision_model": VISION_MODEL,
            "asr_model": ASR_MODEL,
            "voice": self.voice,
            "voices": self.voice_event()["voices"],
            "voice_state": self.voice_event()["state"],
            "browser": self.browser_state,
            "browsers": [*self.launchable, ATTACH],
        }

    def voice_event(self, state: str | None = None) -> dict:
        return {
            "type": "voice",
            "voice": self.voice,
            "voices": ["", *self.voices],
            "state": state
            or (
                "ready"
                if self.front and self.voice == self.voice_applied
                else "pending"
            ),
        }

    def reference(self) -> dict:
        wav = self.voices.get(self.voice)
        return (
            {
                "reference_audio": {
                    "media_type": "audio/wav",
                    "data": base64.b64encode(wav).decode(),
                }
            }
            if wav
            else {}
        )

    async def select_voice(self, voice: str) -> None:
        if voice and voice not in self.voices:
            await self.broadcast(
                {"type": "error", "message": f"voice: there is no voice {voice!r}"}
            )
            return
        if not FRONT_WS:
            await self.broadcast(
                {"type": "error", "message": "voice: spoken replies are off (FRONT_WS)"}
            )
            return
        self.voice = voice
        await self.broadcast(self.voice_event("applying"))
        # The front reads its voice only when a session opens, so the session is reopened with the new one.
        if self.front_socket:
            await self.front_socket.close()

    async def add_voice(self, name: str, wav: bytes) -> None:
        if problem := voice_problem(wav):
            await self.broadcast(
                {"type": "error", "message": f"voice: the recording {problem}"}
            )
            return
        # Kept in memory only, for this gateway's lifetime.
        voice = f"{Path(name).stem[:40] or 'recording'} (uploaded)"
        self.voices[voice] = wav
        await self.select_voice(voice)

    async def close_browser(self, reason: str = "") -> None:
        if self.task or self.pending:
            await self.stop("browser")
        closing, self.browser, self.tabs = self.browser, None, None
        self.memory.reset()
        self.browser_state = {
            "type": "browser",
            "state": "disconnected",
            "reason": reason,
        }
        await self.broadcast(self.browser_state)
        if closing:
            # An attached browser is only let go of; a launched one is closed.
            await closing.close()

    def watch_browser(self, browser) -> None:
        def lost(_: object) -> None:
            if browser is self.browser:
                asyncio.create_task(self.close_browser("the browser closed"))

        browser.on("disconnected", lost)

    async def open_browser(
        self, engine: str, address: str, *, startup: bool = False
    ) -> None:
        """Replaces the operated browser: launches an engine on its start pages, or attaches to a running browser."""
        previous = self.browser_state
        attempt = {"type": "browser", "engine": engine, "address": address}
        await self.broadcast({**attempt, "state": "connecting"})
        if self.task or self.pending:
            await self.stop("browser")
        browser = None
        try:
            if engine == ATTACH:
                if urlsplit(address).hostname not in LOOPBACK:
                    raise ValueError("the debugging address must be on 127.0.0.1")
                browser = await self.playwright.chromium.connect_over_cdp(address)
                context = browser.contexts[0]
                pages = context.pages or [await context.new_page()]
                # The executor's coordinates assume this size.
                for page in pages:
                    await page.set_viewport_size(VIEWPORT)
            elif engine in self.launchable:
                debug = (
                    [f"--remote-debugging-port={os.environ['CDP_PORT']}"]
                    if os.environ.get("CDP_PORT") and engine == "chromium"
                    else []
                )
                browser = await getattr(self.playwright, engine).launch(
                    headless=not HEADED, args=debug
                )
                context = await browser.new_context(viewport=VIEWPORT)
                pages = []
                for url in address.split(","):
                    pages.append(await context.new_page())
                    await pages[-1].goto(web_url(url))
            else:
                raise ValueError(f"unsupported browser {engine!r}")
        except Exception as exc:
            if browser:
                await browser.close()
            if startup:
                raise
            await self.broadcast(
                {"type": "error", "message": f"browser: {type(exc).__name__}: {exc}"}
            )
            await self.broadcast(previous)
            return
        closing, self.browser, self.tabs = self.browser, browser, Tabs(pages)
        self.watch_browser(browser)
        await pages[0].bring_to_front()
        self.memory.reset()
        self.fresh_client = True
        self.browser_state = {**attempt, "state": "connected"}
        await self.broadcast(self.browser_state)
        if closing:
            await closing.close()

    async def navigate(self, url: str) -> None:
        if self.tabs is None:
            await self.broadcast(
                {"type": "error", "message": "goto: no browser is connected"}
            )
            return
        try:
            await self.tabs.page.goto(web_url(url))
        except Exception as exc:
            await self.broadcast(
                {"type": "error", "message": f"goto: {type(exc).__name__}: {exc}"}
            )

    def start_bar(self) -> None:
        self.bar = BarProcess(
            subprocess.Popen(
                [sys.executable, "-m", BAR_MODULE], stdin=subprocess.PIPE, cwd=ROOT
            )
        )

    async def close_bar(self) -> None:
        if self.bar:
            bar, self.bar = self.bar, None
            await asyncio.to_thread(bar.close)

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
            if self.last_action_t is not None:
                self.record("action_interval_ms", (now - self.last_action_t) * 1000)
            self.last_action_t = now
            self.record("model_ms", event["model_ms"])
            if event["prompt_tokens"]:
                self.record("prompt_tokens", event["prompt_tokens"])
            if event.get("cached_tokens") is not None:
                self.record("cached_tokens", event["cached_tokens"])
            self.memory.record(
                EventKind.ACTION,
                " ".join(str(value) for value in event["action"].values())[:200],
            )
            event = {**event, "summary": self.summary()}
        elif event["type"] == "done":
            self.memory.record(EventKind.RESULT, event["answer"][:200])
        if event["type"] != "frame":
            await self.broadcast(event)

    async def ask_confirm(self, action: dict) -> bool:
        self.pending_confirm = asyncio.get_running_loop().create_future()
        self.confirmation_id += 1
        try:
            await self.broadcast(
                {
                    "type": "confirm_request",
                    "action": action,
                    "id": self.confirmation_id,
                    "desktop": DESKTOP,
                }
            )
            return await self.pending_confirm
        finally:
            self.pending_confirm = None

    async def stop(self, reason: str, since: float | None = None) -> None:
        """Emergency stop: the stop flag is set synchronously, so no action starts after this call returns."""
        started = time.perf_counter()
        if reason == "superseded":
            pending = None
        else:
            pending, self.pending = self.pending, None
            self.utterance_final = None
            self.speech.clear()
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
        if active in interrupted:
            self.record(
                "interrupt_to_stop_ms",
                (time.perf_counter() - (since or started)) * 1000,
            )
            self.memory.record(EventKind.INTERRUPTION, reason)
        if self.dictating and reason != "superseded":
            self.dictating = False
            await self.broadcast({"type": "dictation", "on": False})
        if self.front:
            await self.front_send({"type": "response.cancel"})
        await self.broadcast(
            {
                "type": "stopped",
                "reason": reason,
                "gateway_ms": round((time.perf_counter() - started) * 1000, 2),
                "summary": self.summary(),
            }
        )

    def hold(self) -> None:
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if DESKTOP:
            self.input_target = self.tabs.page.foreground()
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )
        if self.executor:
            self.executor.may_act.clear()

    def release(self) -> None:
        if self.executor and not self.speech and not self.pending:
            self.executor.may_act.set()

    def start_text(self, text: str, received: float) -> None:
        self.hold()
        self.speech.clear()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        final = asyncio.Event()
        final.set()
        self.pending = asyncio.create_task(self.handle_utterance(text, received, final))

    async def begin_task(
        self,
        text: str,
        since: float | None,
        *,
        vision: bool,
        executor: Executor | None = None,
        draft=None,
    ) -> None:
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        if self.task and not self.task.done():
            await self.stop("superseded", since)
            if self.pending is not asyncio.current_task():
                raise asyncio.CancelledError
        if self.listen_ahead:
            self.listen_ahead.reset(keep=draft)
        self.task, self.task_text = asyncio.current_task(), text
        self.task_target = self.input_target, self.input_focus
        self.pending = None
        self.speech_end, self.last_action_t = since, None
        self.executor = executor or Executor(
            VISION_URL if vision else EXECUTOR_URL,
            VISION_MODEL if vision else EXECUTOR_MODEL,
            self.tabs,
            self.on_executor_event,
            self.ask_confirm,
            http=self.http,
        )
        self.executor.may_act.set()

    async def handle_utterance(
        self, utterance: str | bytes, since: float | None, final: asyncio.Event
    ) -> None:
        try:
            text = (
                await self.transcribe(utterance)
                if isinstance(utterance, bytes)
                else utterance
            )
            if text and self.pending is asyncio.current_task():
                await self.route_utterance(
                    text,
                    since,
                    final,
                    self.utterance_no if isinstance(utterance, bytes) else None,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.broadcast(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
        finally:
            if self.pending is asyncio.current_task() and final.is_set():
                self.pending = None
                self.release()

    async def route_utterance(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        utterance_no: int | None = None,
    ) -> None:
        await self.broadcast(
            {
                "type": "user_text",
                "text": text,
                "partial": not final.is_set(),
                "utterance": utterance_no,
                "after_speech_ms": after_ms(since),
            }
        )
        if STOP_WORDS.search(text):
            # Stopping early is the safe direction, so it does not wait for the end of the utterance.
            await self.stop("voice", since)
            return
        if self.pending_confirm and not self.pending_confirm.done():
            pending = self.pending_confirm
            await final.wait()
            if pending.done() or pending is not self.pending_confirm:
                return
            approved = bool(YES_WORDS.fullmatch(text))
            pending.set_result(approved)
            if approved or NO_WORDS.search(text):
                return
        if self.tabs is None:
            # Without a browser there is nothing to act on; the front still answers by voice.
            await final.wait()
            await self.broadcast({"type": "no_browser", "text": text})
            return
        if not await self.dictate(text, since, final):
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

                executor = Executor(
                    VISION_URL,
                    VISION_MODEL,
                    self.tabs,
                    emit,
                    self.ask_confirm,
                    http=self.http,
                )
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
                if route["action"] == "ignore":
                    await self.broadcast({"type": "ignored", "text": text})
                    return
                look = route["action"] == "look"
                await self.begin_task(
                    text,
                    since,
                    vision=look,
                    executor=executor if look else None,
                    draft=draft,
                )
                if not run or draft is not None:
                    task = self.look_task(text)
                self.memory.record(EventKind.INSTRUCTION, text)
                await self.broadcast(
                    {
                        "type": "task",
                        "text": text,
                        "route": route["action"],
                        "after_speech_ms": after_ms(since),
                    }
                )
                if look:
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
                        await self.broadcast({"type": "ignored", "text": text})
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
        return f'Session so far:\n{session}\nThe user now says: "{text}"\n(Speech transcript; fix misheard names, for example {VOCABULARY}. {self.revision_note(session)})'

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
        self, text: str, since: float | None, final: asyncio.Event
    ) -> bool:
        """Handles an utterance that starts, continues or ends dictation mode; False when it is none of these."""
        entering = None if self.dictating else DICTATION_ON.match(text)
        if not self.dictating and not entering:
            return False
        await final.wait()
        if entering:
            await self.begin_task(text, since, vision=False)
            self.dictating = True
            text = entering.group(1)
            await self.broadcast({"type": "dictation", "on": True})
        leaving = DICTATION_OFF.search(text)
        text = (text[: leaving.start()] if leaving else text).strip()
        if text:
            # The few editing words that stay commands inside the mode; everything else is text.
            key = KEYS.get(text.rstrip("。.!！ "))
            if not entering:
                await self.begin_task(text, since, vision=False)
            self.memory.record(EventKind.DICTATION, text)
            await self.fast(
                (
                    {"action": "press_key", "key": key}
                    if key
                    else {"action": "type_text", "text": text}
                ),
                0.0,
            )
        if leaving:
            self.dictating = False
            await self.broadcast({"type": "dictation", "on": False})
        return True

    async def fast(self, action: dict, route_ms: float) -> None:
        """A request the router resolved by itself: one deterministic action, no screenshot loop."""
        page, kind = self.tabs.page, action["action"]
        target, focus = self.task_target
        if not await self.executor.allowed(action, target, focus):
            return
        started = time.perf_counter()
        if MACOS:
            await page.act(target, action)
        elif kind == "type_text":
            await page.keyboard.type(action["text"])
        elif kind == "press_key":
            await page.keyboard.press(action["key"])
        elif kind == "open_app":
            await page.open_app(action["name"])
        elif kind == "switch_tab":
            self.tabs.index = max(1, min(len(self.tabs.pages), action["index"])) - 1
            await self.tabs.page.bring_to_front()
        else:
            raise ValueError(f"unknown route {kind}")
        await self.on_executor_event(
            {
                "type": "action",
                "t": time.time(),
                "px": None,
                "step": 0,
                "model_ms": route_ms,
                "exec_ms": (time.perf_counter() - started) * 1000,
                "prompt_tokens": None,
                "action": action,
            }
        )

    async def transcribe(self, pcm: bytes, sample: str | None = "asr_ms") -> str:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(MIC_RATE)
            wav.writeframes(pcm)
        started = time.perf_counter()
        request = asyncio.ensure_future(
            self.http.post(
                f"{ASR_URL}/audio/transcriptions",
                files={"file": ("utterance.wav", buffer.getvalue(), "audio/wav")},
                data={"model": ASR_MODEL},
            )
        )
        request.add_done_callback(lambda done: done.cancelled() or done.exception())
        # A superseded request runs to its end unread: aborting one in flight stalled the recognizer's next request for 16 s.
        reply = await asyncio.shield(request)
        text = reply.raise_for_status().json().get("text", "").strip()
        if sample:
            self.record(sample, (time.perf_counter() - started) * 1000)
        return text

    async def live_caption(self, pcm: bytes) -> None:
        try:
            text = await self.transcribe(pcm, sample=None)
        except httpx.HTTPError:
            return
        finally:
            self.captioning = None
        # A caption that arrives after the utterance was cut would overwrite its transcript.
        if text and self.speech and not self.pending:
            await self.broadcast(
                {
                    "type": "user_text",
                    "text": text,
                    "partial": True,
                    "live": True,
                    "utterance": self.utterance_no,
                }
            )

    async def on_mic(self, pcm: bytes) -> None:
        seconds = len(pcm) / 2 / MIC_RATE
        if self.front:
            # The number is taken before the send yields: two clients with a microphone used to send one number twice.
            seq, self.front_seq = self.front_seq, self.front_seq + 1
            await self.front_send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                    "sglang": {"seq": seq},
                }
            )
        self.mic_ms += seconds * 1000
        samples = array("h", pcm)
        rms = (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5
        if rms >= VAD_RMS:
            starting = not self.speech
            if starting:
                self.hold()
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                self.speech = list(self.preroll)
            elif self.pending:
                # The user kept talking: what was computed from the partial utterance is discarded.
                self.pending.cancel()
                self.pending = None
            self.speech.append(pcm)
            self.silence_s = 0.0
            if self.partials:
                if starting:
                    self.listen_ahead.reset()
                self.partials.feed(self.speech, len(self.speech) * seconds)
            if starting:
                self.captioned_s = 0.0
                self.utterance_no += 1
                await self.broadcast({"type": "speech_started"})
            spoken_s = len(self.speech) * seconds
            if (
                LIVE_CAPTION_S
                and not self.captioning
                and spoken_s - self.captioned_s >= LIVE_CAPTION_S
            ):
                self.captioned_s = spoken_s
                self.captioning = asyncio.create_task(
                    self.live_caption(b"".join(self.speech))
                )
        elif not self.speech:
            self.preroll.append(pcm)
        else:
            self.speech.append(pcm)
            self.silence_s += seconds
            spoken_s = len(self.speech) * seconds - self.silence_s
            # Note (Jiaxin Deng): a spoken "停" can be a single 128 ms chunk; a longer minimum dropped it unheard.
            if self.silence_s >= VAD_EARLY_S and not self.pending and spoken_s >= 0.1:
                self.utterance_final = asyncio.Event()
                # Latencies are measured from the true end of speech, not from the end of the silence.
                self.pending = asyncio.create_task(
                    self.handle_utterance(
                        b"".join(self.speech),
                        time.perf_counter() - self.silence_s,
                        self.utterance_final,
                    )
                )
            if self.silence_s >= VAD_SILENCE_S:
                self.speech = []
                self.preroll.clear()
                if self.pending:
                    self.utterance_final.set()
                    if self.pending.done():
                        self.pending = None
                self.release()
                await self.broadcast({"type": "speech_stopped"})

    async def end_speech(self) -> None:
        # A microphone switched off mid-utterance sends no silence, so the utterance stayed open and every action was held.
        if self.speech:
            await self.on_mic(bytes(2 * math.ceil(VAD_SILENCE_S * MIC_RATE)))

    async def front_send(self, event: dict) -> None:
        try:
            await self.front.send(
                json.dumps({"event_id": f"gw-{time.monotonic_ns()}", **event})
            )
        except Exception as exc:
            self.front = None
            await self.broadcast({"type": "error", "message": f"front closed: {exc}"})

    async def close_front(self) -> None:
        if self.front_task:
            self.front_task.cancel()
            await asyncio.gather(self.front_task, return_exceptions=True)
            self.front_task = self.front = None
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
                    self.front_socket = front
                    await front.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "event_id": "gw-cfg",
                                "session": {
                                    "instructions": FRONT_INSTRUCTIONS,
                                    "sglang": {"max_slice_nums": 1, **self.reference()},
                                },
                            }
                        )
                    )
                    async for raw in front:
                        event = json.loads(raw)
                        kind = event.get("type", "")
                        if kind == "session.updated":
                            self.front, self.voice_applied = front, self.voice
                            await self.broadcast({"type": "front_ready"})
                            await self.broadcast(self.voice_event("ready"))
                        elif kind in ("response.created", "response.done"):
                            await self.broadcast(
                                {
                                    "type": "front_response",
                                    "state": kind.removeprefix("response."),
                                }
                            )
                        elif kind == "response.output_audio.delta":
                            await self.broadcast(
                                {"type": "front_audio", "pcm": event["delta"]}
                            )
                        elif kind == "response.output_audio_transcript.delta":
                            await self.broadcast(
                                {"type": "front_text", "text": event["delta"]}
                            )
                        elif (
                            kind == "error"
                            and self.front is None
                            and self.voice != self.voice_applied
                            and event.get("error", {})
                            .get("param", "")
                            .startswith("session.sglang.reference_audio")
                        ):
                            # The front refused the reference voice it was opened with: the previous one comes back.
                            refused, self.voice = self.voice, self.voice_applied
                            await self.broadcast(
                                {
                                    **self.voice_event("failed"),
                                    "refused": refused,
                                    "message": event.get("error", {}).get(
                                        "message", ""
                                    ),
                                }
                            )
                            await front.close()
                        elif kind == "error" or kind.startswith("session.c"):
                            await self.broadcast(
                                {"type": "front_event", "event": event}
                            )
            except Exception as exc:
                await self.broadcast(
                    {"type": "error", "message": f"front: {type(exc).__name__}: {exc}"}
                )
            # A closed front session (for example context_exhausted) is replaced; the executor and its task are untouched.
            self.front = self.front_socket = None
            self.front_seq = 0
            self.mic_ms = 0.0
            await asyncio.sleep(1)

    async def frame_loop(self) -> None:
        front_ms = front = None
        shown = None
        while True:
            await asyncio.sleep(0.2)
            if not self.clients or self.tabs is None:
                continue
            try:
                shot = await self.tabs.page.screenshot(
                    type="jpeg", quality=55, timeout=2000
                )
                titles = await self.tabs.titles()
            except Exception:
                continue
            encoded = base64.b64encode(shot).decode()
            # An unchanged screen is not sent again: the frames share the socket with the audio.
            showing = shot, self.tabs.page.url, titles, self.tabs.index
            if showing != shown or self.fresh_client:
                shown, self.fresh_client = showing, False
                await self.broadcast(
                    {
                        "type": "frame",
                        "jpeg": encoded,
                        "url": self.tabs.page.url,
                        "tabs": titles,
                        "active": self.tabs.index,
                    }
                )
            # Frames are spaced in audio time: with the microphone off they all fell in one audio unit, and the front
            # refused them ("unit frame count exceeds limit"). A new front session, seen by its socket or by audio time
            # going back, gets the current frame at once.
            if self.front is not front:
                front, front_ms = self.front, None
            if self.front and (
                front_ms is None
                or self.mic_ms < front_ms
                or self.mic_ms - front_ms >= FRONT_FRAME_PERIOD_S * 1000
            ):
                front_ms = self.mic_ms
                await self.front_send(
                    {
                        "type": "sglang.input_image.append",
                        "image": encoded,
                        "sglang": {"t_ms": self.mic_ms},
                    }
                )


def voice_problem(wav: bytes) -> str | None:
    """Why a recording cannot be a reference voice for the front, or None when it can."""
    if len(wav) > MAX_VOICE_BYTES:
        return "is larger than 1 MiB"
    try:
        with wave.open(io.BytesIO(wav)) as recording:
            if (
                recording.getsampwidth() != 2
                or not 8000 <= recording.getframerate() <= 48000
            ):
                return "is not 16-bit PCM WAV at 8 to 48 kHz"
            seconds = recording.getnframes() / recording.getframerate()
    except (wave.Error, EOFError) as exc:
        return f"is not a WAV file ({exc})"
    if not 0 < seconds <= MAX_VOICE_S:
        return f"lasts {seconds:.1f} s; a voice needs more than 0 and at most 30 s"
    return None


def load_voices() -> dict[str, bytes]:
    voices = {}
    for path in sorted(Path(FRONT_VOICE_DIR).glob("*.wav")) if FRONT_VOICE_DIR else []:
        if voice_problem(wav := path.read_bytes()) is None:
            voices[path.stem] = wav
    if FRONT_VOICE:
        if problem := voice_problem(wav := Path(FRONT_VOICE).read_bytes()):
            raise ValueError(f"FRONT_VOICE {FRONT_VOICE} {problem}")
        voices[Path(FRONT_VOICE).stem] = wav
    return voices


def after_ms(since: float | None) -> int | None:
    return None if since is None else round((time.perf_counter() - since) * 1000)


def web_url(address: str) -> str:
    return (
        address
        if "://" in address or address.startswith("about:")
        else f"https://{address}"
    )


gateway = Gateway()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if gateway.http.is_closed:
        gateway.http = httpx.AsyncClient(timeout=60)
    else:
        pass
    if DESKTOP:
        loop = asyncio.get_running_loop()

        def on_input(is_escape: bool) -> None:
            # Esc always stops. Physical input also interrupts buffered speech, pending input and dictation.
            if (
                is_escape
                or gateway.pending
                or gateway.speech
                or gateway.dictating
                or (gateway.task and not gateway.task.done())
            ):
                asyncio.create_task(
                    gateway.stop(
                        "key" if is_escape else "user input", time.perf_counter()
                    )
                )

        def notify(is_escape: bool) -> None:
            loop.call_soon_threadsafe(on_input, is_escape)

        if STATUS_BAR:
            gateway.start_bar()
        if MACOS:
            monitor = InputMonitor(notify)
            try:
                gateway.tabs = Tabs(
                    [
                        DesktopPage(
                            monitor, gateway.bar.process.pid if gateway.bar else None
                        )
                    ]
                )
            except RuntimeError:
                monitor.stop()
                raise
            listeners = (monitor,)
        else:
            gateway.tabs = Tabs([DesktopPage()])
            listeners = on_physical_input(notify)
        frames = asyncio.create_task(gateway.frame_loop())
        try:
            yield
        finally:
            for listener in listeners:
                listener.stop()
            await gateway.stop("shutdown")
            await gateway.close_bar()
            frames.cancel()
            await asyncio.gather(frames, return_exceptions=True)
            await gateway.close_front()
            await gateway.http.aclose()
        return
    playwright = gateway.playwright = await async_playwright().start()
    # Chromium is always offered, as before: a headless-shell install has no full Chromium at executable_path.
    gateway.launchable = ["chromium"] + [
        engine
        for engine in ENGINES[1:]
        if Path(getattr(playwright, engine).executable_path).exists()
    ]
    # A fresh Chromium with an empty profile: nothing of the user's own browser or desktop is reachable.
    # Note (Jiaxin Deng): CDP_PORT lets a demo recorder attach to this same page to capture it; off by default.
    # An empty START_URL starts without a browser; one can be connected from the page.
    if START_URL:
        await gateway.open_browser("chromium", START_URL, startup=True)
    # Note (Yanchuan Tang): the page's own screenshots hold no other window, so the model does not see the bar here either.
    if (
        HEADED
        and STATUS_BAR
        and sys.platform in BAR_PACKAGES
        and all(
            importlib.util.find_spec(package) for package in BAR_PACKAGES[sys.platform]
        )
    ):
        gateway.start_bar()
    frames = asyncio.create_task(gateway.frame_loop())
    try:
        yield
    finally:
        try:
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
async def index() -> FileResponse:
    return FileResponse(ROOT / "client" / "index.html")


@app.get("/xpu")
async def xpu_index() -> FileResponse:
    return FileResponse(ROOT / "client_xpu" / "index.html")


@app.get("/metrics")
async def metrics() -> dict:
    return gateway.summary()


def local_client(socket: WebSocket) -> bool:
    if not socket.client or socket.client.host not in ("127.0.0.1", "::1"):
        return False
    if socket.url.hostname not in ("127.0.0.1", "::1", "localhost"):
        return False
    origin = socket.headers.get("origin")
    return origin is None or origin == f"http://{socket.headers.get('host')}"


@app.websocket("/ws")
async def client_socket(socket: WebSocket) -> None:
    if not local_client(socket) or (DESKTOP and gateway.desktop_connected):
        await socket.close(code=1008)
        return
    gateway.desktop_connected = DESKTOP
    try:
        await socket.accept()
        gateway.clients.add(socket)
        gateway.fresh_client = True
        await socket.send_text(json.dumps(gateway.session_event()))
        if FRONT_WS and gateway.front_task is None:
            gateway.front_task = asyncio.create_task(gateway.front_loop())
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            elif message.get("bytes") is not None:
                await gateway.on_mic(message["bytes"])
            else:
                event = json.loads(message["text"])
                received = time.perf_counter()
                if event["type"] == "stop":
                    await gateway.stop("button", received)
                elif (
                    event["type"] == "confirm"
                    and (not DESKTOP or event.get("id") == gateway.confirmation_id)
                    and gateway.pending_confirm
                    and not gateway.pending_confirm.done()
                ):
                    gateway.pending_confirm.set_result(event.get("ok") is True)
                elif event["type"] == "mic_off":
                    await gateway.end_speech()
                elif event["type"] == "text":
                    gateway.start_text(event["text"], received)
                elif event["type"] == "reset":
                    await gateway.stop("reset", received)
                    gateway.memory.reset()
                elif event["type"] == "goto" and not DESKTOP:
                    await gateway.navigate(event["url"])
                elif event["type"] == "browser" and not DESKTOP:
                    await gateway.open_browser(event["engine"], event["address"])
                elif event["type"] == "browser_close" and not DESKTOP:
                    await gateway.close_browser()
                elif event["type"] == "voice":
                    await gateway.select_voice(event["voice"])
                elif event["type"] == "voice_upload":
                    await gateway.add_voice(
                        event["name"], base64.b64decode(event["wav"])
                    )
                elif (
                    event["type"] == "voice_sample" and event["voice"] in gateway.voices
                ):
                    # Only to the client that asked: the recording may be someone's own voice.
                    await socket.send_text(
                        json.dumps(
                            {
                                "type": "voice_sample",
                                "voice": event["voice"],
                                "wav": base64.b64encode(
                                    gateway.voices[event["voice"]]
                                ).decode(),
                            }
                        )
                    )
                elif (
                    event["type"] == "tab"
                    and not DESKTOP
                    and gateway.tabs
                    and 0 <= event["index"] < len(gateway.tabs.pages)
                ):
                    gateway.tabs.index = event["index"]
                    await gateway.tabs.page.bring_to_front()
    except WebSocketDisconnect:
        pass
    finally:
        gateway.clients.discard(socket)
        if DESKTOP:
            await gateway.stop("disconnect")
            gateway.memory.reset()
            await gateway.close_front()
            gateway.desktop_connected = False
        elif not gateway.clients:
            # Note (Yanchuan Tang): the browser session outlives its clients, and what the last one said must not reach the next one's prompts.
            gateway.memory.reset()
