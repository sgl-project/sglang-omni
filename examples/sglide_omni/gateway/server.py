"""Gateway: web client <-> duplex front (sglang-omni /v1/realtime) <-> GUI executor <-> isolated Playwright browser."""

from __future__ import annotations

import asyncio
import base64
import collections
import io
import json
import os
import re
import statistics
import time
import wave
from array import array
from pathlib import Path

import httpx
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from gateway.executor import DESKTOP, IGNORED, RISKY_KEY, VIEWPORT, Executor, Tabs
from gateway.router import KEYS, route_request
from playwright.async_api import async_playwright

ROOT = Path(__file__).parent.parent
EXECUTOR_URL = os.environ.get("EXECUTOR_BASE_URL", "http://127.0.0.1:28903/v1")
EXECUTOR_MODEL = os.environ.get("EXECUTOR_MODEL", "Qwen/Qwen3.8-27B")
# The screenshot executor can be a different model (for example claude-sonnet-5-5); the text router stays local.
VISION_MODEL = os.environ.get("VISION_MODEL", EXECUTOR_MODEL)
ASR_URL = os.environ.get("ASR_BASE_URL", "http://127.0.0.1:28902/v1")
ASR_MODEL = os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
FRONT_WS = os.environ.get("FRONT_WS", "off").removeprefix(
    "off"
)  # "off" or empty disables the front
# Comma-separated: one browser tab per URL.
START_URL = os.environ.get("START_URL", (ROOT / "testpage" / "form.html").as_uri())

# Screen frames fill the front model's 8192-token context quickly, so it gets one unsliced frame every few seconds.
FRONT_FRAME_PERIOD_S = float(os.environ.get("FRONT_FRAME_PERIOD_S", "4"))
MIC_RATE = 16000
SESSION_LOG = ROOT / "results" / "sessions" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
VAD_RMS = float(os.environ.get("VAD_RMS", "500"))
VAD_SILENCE_S = 0.6
# After this much silence the utterance is transcribed and its first step is computed speculatively; nothing is
# committed until VAD_SILENCE_S, and the work is thrown away if the user keeps talking.
VAD_EARLY_S = 0.25
STOP_WORDS = re.compile(
    r"^\W*(?:(?:停|停下|停止|别动|等等|等一下|stop|halt)\W*)+$|急停|停下来|stop it|stop now",
    re.IGNORECASE,
)
YES_WORDS = re.compile(
    r"确认|确定|可以|好的|是的|\byes\b|confirm|go ahead", re.IGNORECASE
)
DICTATION_NAMES = r"(?:记笔记|做笔记|听写|口述|记录)(?:模式)?"
DICTATION_ON = re.compile(
    rf"^\W*(?:请|帮我|我要|现在)*(?:开始|进入){DICTATION_NAMES}[\s，,。.!！:：]*(.*)$",
    re.DOTALL,
)
DICTATION_OFF = re.compile(
    rf"(?:结束|退出|停止|关闭){DICTATION_NAMES}\W*$|(?:听写|笔记)(?:结束|完毕)\W*$"
)
NO_WORDS = re.compile(r"取消|不要|不行|\bno\b|cancel", re.IGNORECASE)
FRONT_INSTRUCTIONS = (
    "You are the voice of a browser assistant. A separate executor clicks and types for the user; you see the screen. "
    "When the user asks for something, acknowledge in a few words and stay quiet while it works. Never claim an action is done."
)
# Rare names that speech recognition tends to mangle; the executor restores them.
VOCABULARY = os.environ.get("VOCABULARY", "SGLang, vLLM")

app = FastAPI()


class Gateway:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.tabs = None
        self.task: asyncio.Task | None = None
        self.task_text: str | None = None
        self.executor: Executor | None = None
        self.pending_confirm: asyncio.Future | None = None
        self.front = None
        self.front_task = None
        self.front_seq = 0
        self.mic_ms = 0.0
        self.http = httpx.AsyncClient(timeout=60)
        self.speech: list[bytes] = []
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=2)
        self.silence_s = 0.0
        self.speech_end: float | None = None
        # What was said and done so far, in words: the memory every new request starts from.
        self.log: list[str] = []
        # Dictation mode: every utterance is typed as it was said, with no model in the way.
        self.dictating = False
        self.speculation: asyncio.Task | None = None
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
        }

    async def broadcast(self, event: dict) -> None:
        text = json.dumps(event, ensure_ascii=False, default=str)
        if event["type"] != "frame":
            # Every session leaves a record, so a bad run can be diagnosed afterwards.
            with open(SESSION_LOG, "a", encoding="utf-8") as log:
                log.write(f"{time.time():.3f} {text}\n")
        for client in list(self.clients):
            try:
                await client.send_text(text)
            except Exception:
                self.clients.discard(client)

    def record(self, name: str, value: float) -> None:
        self.samples[name].append(value)

    def summary(self) -> dict:
        def stats(values: list[float]) -> dict | None:
            if not values:
                return None
            ordered = sorted(values)
            return {
                "n": len(values),
                "p50": round(statistics.median(ordered), 1),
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
            self.log.append(
                "  you: "
                + " ".join(str(value) for value in event["action"].values())[:200]
            )
            event = {**event, "summary": self.summary()}
        elif event["type"] == "done":
            self.log.append(f"  you: done {event['answer'][:200]}")
        if event["type"] != "frame":
            await self.broadcast(event)

    async def ask_confirm(self, action: dict) -> bool:
        self.pending_confirm = asyncio.get_running_loop().create_future()
        try:
            return await self.pending_confirm
        finally:
            self.pending_confirm = None

    async def stop(self, reason: str, since: float | None = None) -> None:
        """Emergency stop: the stop flag is set synchronously, so no action starts after this call returns."""
        started = time.perf_counter()
        if self.executor:
            self.executor.stopped.set()
        if self.pending_confirm and not self.pending_confirm.done():
            self.pending_confirm.set_result(False)
        if (
            self.task
            and not self.task.done()
            and self.task is not asyncio.current_task()
        ):
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.record(
                "interrupt_to_stop_ms",
                (time.perf_counter() - (since or started)) * 1000,
            )
            self.log.append(f"  (interrupted: {reason})")
        self.task = self.task_text = None
        self.last_action_t = None
        if self.dictating:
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
        if self.executor:
            self.executor.may_act.clear()

    def release(self) -> None:
        if self.executor:
            self.executor.may_act.set()

    async def handle_utterance(
        self, text: str, since: float | None, final: asyncio.Event
    ) -> None:
        try:
            await self.route_utterance(text, since, final)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.broadcast(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
        finally:
            # After a committed request this is the new executor; otherwise the old one, which carries on.
            # A result computed from a partial utterance releases nothing: the user may still be talking.
            if final.is_set():
                self.release()

    async def route_utterance(
        self, text: str, since: float | None, final: asyncio.Event
    ) -> None:
        await self.broadcast(
            {"type": "user_text", "text": text, "partial": not final.is_set()}
        )
        if STOP_WORDS.search(text):
            # Stopping early is the safe direction, so it does not wait for the end of the utterance.
            await self.stop("voice", since)
        elif await self.dictate(text, since, final):
            pass
        else:
            if self.pending_confirm and not self.pending_confirm.done():
                await final.wait()
                is_answer = YES_WORDS.search(text) or NO_WORDS.search(text)
                # Note (Jiaxin Deng): words that answer neither yes nor no are a new request, and the risky action is
                # declined: moving on must never send anything.
                self.pending_confirm.set_result(
                    bool(YES_WORDS.search(text)) and not NO_WORDS.search(text)
                )
                if is_answer:
                    return
            started = time.perf_counter()
            route = await route_request(
                self.http,
                EXECUTOR_URL,
                EXECUTOR_MODEL,
                text,
                self.log[-16:],
                await self.tabs.describe(),
                VOCABULARY,
            )
            route_ms = (time.perf_counter() - started) * 1000
            self.record("route_ms", route_ms)
            # Nothing takes effect on a partial utterance: the user may still be talking.
            await final.wait()
            if route["action"] == "ignore":
                await self.broadcast({"type": "ignored", "text": text})
                return
            if self.task and not self.task.done():
                await self.stop("superseded", since)
            self.task, self.task_text = asyncio.current_task(), text
            session = "\n".join(self.log[-16:]) or "(nothing yet)"
            self.log.append(f'User: "{text}"')
            self.speech_end, self.last_action_t = since, None
            await self.broadcast(
                {"type": "task", "text": text, "route": route["action"]}
            )
            if route["action"] == "look":
                task = f'Session so far:\n{session}\nThe user now says: "{text}"\n(Speech transcript; fix misheard names, for example {VOCABULARY}. If the new words revise or continue an earlier request, carry on from the current state of the screen.)'
                self.executor = Executor(
                    EXECUTOR_URL,
                    VISION_MODEL,
                    self.tabs,
                    self.on_executor_event,
                    self.ask_confirm,
                )
                self.executor.may_act.set()
                if await self.executor.run(task) == IGNORED:
                    await self.broadcast({"type": "ignored", "text": text})
            else:
                await self.fast(route, route_ms)

    async def dictate(
        self, text: str, since: float | None, final: asyncio.Event
    ) -> bool:
        """Handles an utterance that starts, continues or ends dictation mode; False when it is none of these."""
        entering = None if self.dictating else DICTATION_ON.match(text)
        if not self.dictating and not entering:
            return False
        await final.wait()
        if entering:
            self.dictating = True
            text = entering.group(1)
            await self.broadcast({"type": "dictation", "on": True})
        leaving = DICTATION_OFF.search(text)
        text = (text[: leaving.start()] if leaving else text).strip()
        if text:
            # The few editing words that stay commands inside the mode; everything else is text.
            key = KEYS.get(text.rstrip("。.!！ "))
            self.task = asyncio.current_task()
            self.speech_end, self.last_action_t = since, None
            self.log.append(f'User dictated: "{text}"')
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
        if kind == "press_key" and RISKY_KEY.search(action["key"]):
            await self.broadcast({"type": "confirm_request", "action": action})
            if not await self.ask_confirm(action):
                await self.broadcast({"type": "declined", "action": action})
                return
        started = time.perf_counter()
        if kind == "type_text":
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

    async def transcribe(
        self, pcm: bytes, speech_end: float, final: asyncio.Event
    ) -> None:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(MIC_RATE)
            wav.writeframes(pcm)
        started = time.perf_counter()
        try:
            reply = await self.http.post(
                f"{ASR_URL}/audio/transcriptions",
                files={"file": ("utterance.wav", buffer.getvalue(), "audio/wav")},
                data={"model": ASR_MODEL},
            )
            text = reply.raise_for_status().json().get("text", "").strip()
            self.record("asr_ms", (time.perf_counter() - started) * 1000)
            if text:
                await self.handle_utterance(text, speech_end, final)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.broadcast(
                {"type": "error", "message": f"utterance: {type(exc).__name__}: {exc}"}
            )

    async def on_mic(self, pcm: bytes) -> None:
        seconds = len(pcm) / 2 / MIC_RATE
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
        samples = array("h", pcm)
        rms = (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5
        if rms >= VAD_RMS:
            if not self.speech:
                self.hold()
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                self.speech = list(self.preroll)
                await self.broadcast({"type": "speech_started"})
            elif self.speculation:
                # The user kept talking: what was computed from the partial utterance is discarded.
                self.speculation.cancel()
                self.speculation = None
            self.speech.append(pcm)
            self.silence_s = 0.0
        elif not self.speech:
            self.preroll.append(pcm)
        else:
            self.speech.append(pcm)
            self.silence_s += seconds
            spoken_s = len(self.speech) * seconds - self.silence_s
            # Note (Jiaxin Deng): a spoken "停" can be a single 128 ms chunk; a longer minimum dropped it unheard.
            if (
                self.silence_s >= VAD_EARLY_S
                and not self.speculation
                and spoken_s >= 0.1
            ):
                self.utterance_final = asyncio.Event()
                # Latencies are measured from the true end of speech, not from the end of the silence.
                self.speculation = asyncio.create_task(
                    self.transcribe(
                        b"".join(self.speech),
                        time.perf_counter() - self.silence_s,
                        self.utterance_final,
                    )
                )
            if self.silence_s >= VAD_SILENCE_S:
                self.speech = []
                self.preroll.clear()
                if self.speculation:
                    self.utterance_final.set()
                    if self.speculation.done():
                        self.release()
                    self.speculation = None
                else:
                    self.release()

    async def front_send(self, event: dict) -> None:
        try:
            await self.front.send(
                json.dumps({"event_id": f"gw-{time.monotonic_ns()}", **event})
            )
        except Exception as exc:
            self.front = None
            await self.broadcast({"type": "error", "message": f"front closed: {exc}"})

    async def front_loop(self) -> None:
        # Note (Jiaxin Deng): exactly one loop per gateway. Two of them fight over the server's single session slot and the
        # loser's cleanup used to drop the winner's connection.
        while True:
            if not self.clients:
                await asyncio.sleep(1)
                continue
            try:
                async with websockets.connect(FRONT_WS, max_size=None) as front:
                    await front.send(
                        json.dumps(
                            {
                                "type": "session.update",
                                "event_id": "gw-cfg",
                                "session": {
                                    "instructions": FRONT_INSTRUCTIONS,
                                    "sglang": {"max_slice_nums": 1},
                                },
                            }
                        )
                    )
                    async for raw in front:
                        event = json.loads(raw)
                        kind = event.get("type", "")
                        if kind == "session.updated":
                            self.front = front
                            await self.broadcast({"type": "front_ready"})
                        elif kind == "response.output_audio.delta":
                            await self.broadcast(
                                {"type": "front_audio", "pcm": event["delta"]}
                            )
                        elif kind == "response.output_audio_transcript.delta":
                            await self.broadcast(
                                {"type": "front_text", "text": event["delta"]}
                            )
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
            self.front_seq = 0
            self.mic_ms = 0.0
            await asyncio.sleep(1)

    async def frame_loop(self) -> None:
        last_front = 0.0
        while True:
            await asyncio.sleep(0.2)
            if not self.clients:
                continue
            try:
                shot = await self.tabs.page.screenshot(
                    type="jpeg", quality=55, timeout=2000
                )
                titles = await self.tabs.titles()
            except Exception:
                continue
            encoded = base64.b64encode(shot).decode()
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


@app.on_event("startup")
async def startup() -> None:
    if DESKTOP:
        from gateway.desktop import DesktopPage, on_physical_input

        gateway.tabs = Tabs([DesktopPage()])
        loop = asyncio.get_running_loop()

        def on_input(is_escape: bool) -> None:
            # Esc always stops; any other key or click of the user's own takes the desktop back from a running task.
            if is_escape or (gateway.task and not gateway.task.done()):
                asyncio.create_task(
                    gateway.stop(
                        "key" if is_escape else "user input", time.perf_counter()
                    )
                )

        gateway.input_listeners = on_physical_input(
            lambda is_escape: loop.call_soon_threadsafe(on_input, is_escape)
        )
        asyncio.create_task(gateway.frame_loop())
        return
    playwright = await async_playwright().start()
    # A fresh Chromium with an empty profile: nothing of the user's own browser or desktop is reachable.
    # Note (Jiaxin Deng): CDP_PORT lets a demo recorder attach to this same page to capture it; off by default.
    debug = (
        [f"--remote-debugging-port={os.environ['CDP_PORT']}"]
        if os.environ.get("CDP_PORT")
        else []
    )
    browser = await playwright.chromium.launch(
        headless=os.environ.get("HEADED") != "1", args=debug
    )
    context = await browser.new_context(viewport=VIEWPORT)
    pages = []
    for url in START_URL.split(","):
        pages.append(await context.new_page())
        await pages[-1].goto(url)
    gateway.tabs = Tabs(pages)
    await pages[0].bring_to_front()
    asyncio.create_task(gateway.frame_loop())


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "client" / "index.html")


@app.get("/metrics")
async def metrics() -> dict:
    return gateway.summary()


@app.websocket("/ws")
async def client_socket(socket: WebSocket) -> None:
    await socket.accept()
    gateway.clients.add(socket)
    if FRONT_WS and gateway.front_task is None:
        gateway.front_task = asyncio.create_task(gateway.front_loop())
    try:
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
                    and gateway.pending_confirm
                    and not gateway.pending_confirm.done()
                ):
                    gateway.pending_confirm.set_result(bool(event["ok"]))
                elif event["type"] == "text":
                    gateway.hold()
                    final = asyncio.Event()
                    final.set()
                    asyncio.create_task(
                        gateway.handle_utterance(event["text"], received, final)
                    )
                elif event["type"] == "goto":
                    await gateway.tabs.page.goto(event["url"])
    except WebSocketDisconnect:
        pass
    finally:
        gateway.clients.discard(socket)
