"""The optional realtime voice, and the screen frames for it and the page."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from contextvars import ContextVar
from urllib.parse import urlsplit

import websockets
from gateway.config import settings
from gateway.executor.options import PREVIEW_SCALE
from gateway.executor.requests import LOOPBACK_HOSTS, screen_upload
from gateway.session.front_frames import ChangeGate
from gateway.session.options import FRONT_WS

# Screen frames fill the front model's 8192-token context quickly, so it gets one unsliced frame every few seconds.
FRONT_FRAME_PERIOD_S = 4
# The session limits the frames per second of audio, and that clock stands still while the microphone is paused.
FRONT_FRAME_AUDIO_GAP_MS = 1000
MAX_CANCELLED_RESPONSES = 32
FRONT_DELEGATE = os.environ.get("FRONT_DELEGATE") == "1"
DELEGATE_FUNCTION_NAME = "delegate"
DELEGATE_OUTPUT_MAX_CHARS = 3000
DELEGATE_TOOL = {
    "type": "function",
    "name": DELEGATE_FUNCTION_NAME,
    "description": "Hand a screen action or browsing task to the browser/desktop executor.",
    "parameters": {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
    },
}
FRONT_INSTRUCTIONS = (
    "You are the voice of a browser assistant. A separate executor clicks and types for the user; you see the screen. "
    "When the user asks for something, acknowledge in a few words and stay quiet while it works. Never claim an action is done."
)
REQUEST_ID: ContextVar[str | None] = ContextVar("REQUEST_ID", default=None)
CONVERSATION_GENERATION: ContextVar[int | None] = ContextVar(
    "CONVERSATION_GENERATION", default=None
)
MAX_REQUEST_ID_CHARACTERS = 64


def valid_request_id(value: object) -> str | None:
    """The request id that a client sent, or None for a value that counts as no id."""
    if isinstance(value, str) and 0 < len(value) <= MAX_REQUEST_ID_CHARACTERS:
        return value
    else:
        return None


class Front:
    """The part of the gateway that talks to the realtime voice."""

    def remember_cancelled_response(self, response_id: str) -> None:
        self.cancelled_response_ids[response_id] = None
        if len(self.cancelled_response_ids) > MAX_CANCELLED_RESPONSES:
            self.cancelled_response_ids.pop(next(iter(self.cancelled_response_ids)))
        else:
            pass

    async def front_send(self, event: dict) -> None:
        front = self.front
        if front is None:
            return
        else:
            pass
        try:
            await front.send(
                json.dumps({"event_id": f"gw-{time.monotonic_ns()}", **event})
            )
        except Exception as exc:
            if self.front is not front:
                return
            else:
                self.reset_front()
            # Note (Jiaxin Deng): a request that replaces a task can find the front closed; that is not the request's error.
            token = REQUEST_ID.set(None)
            try:
                await self.broadcast(
                    {
                        "type": "error",
                        "message": f"front closed: {exc}",
                        "terminal": False,
                    }
                )
            finally:
                REQUEST_ID.reset(token)

    async def front_inject(self, text: str, *, role: str = "system") -> bool:
        cleaned = text.strip()[:3000]
        if not self.front or not self.front_supports_inject or not cleaned:
            return False
        await self.front_send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": cleaned}],
                },
            }
        )
        return self.front is not None

    def reset_front(self) -> None:
        self.front = None
        self.hooks.on_front_lost()
        self.front_delegate_ready = False
        self.delegate_call_id = None
        self.front_seq = 0
        self.front_supports_inject = False
        self.mic_ms = 0.0
        self.last_speech_mic_ms = 0.0

    def start_front(self) -> None:
        if FRONT_WS and self.clients and self.front_task is None:
            self.front_task = asyncio.create_task(self.front_loop())
        else:
            pass

    def cancel_front(self) -> None:
        """Stop forwarding immediately but keep the single session slot until the socket closes."""
        if self.front_task is not None and not self.front_task.cancelling():
            self.front_task.cancel()
            self.reset_front()
        else:
            pass

    async def close_front(self) -> None:
        task = self.front_task
        if task is not None:
            self.cancel_front()
            await asyncio.gather(task, return_exceptions=True)
            if self.front_task is task:
                self.front_task = None
            else:
                pass
        else:
            pass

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

    async def front_loop(self) -> None:
        # Note (Jiaxin Deng): exactly one loop per gateway. Two of them fight over the server's single session slot and the
        # loser's cleanup used to drop the winner's connection.
        while True:
            if not self.clients:
                await asyncio.sleep(1)
                continue
            try:
                is_loopback = urlsplit(FRONT_WS).hostname in LOOPBACK_HOSTS
                async with websockets.connect(
                    FRONT_WS,
                    max_size=None,
                    proxy=None if is_loopback else True,
                    **self.hooks.connect_options(),
                ) as front:
                    self.front_response_id = None
                    self.cancelled_response_ids.clear()
                    self.cancel_pending = False
                    session_config: dict = {"sglang": {"max_slice_nums": 1}}
                    if FRONT_DELEGATE:
                        # Keep Realtime-Venus's own prompt when delegating; overriding instructions suppresses delegate calls.
                        session_config["tools"] = [DELEGATE_TOOL]
                    else:
                        session_config["instructions"] = FRONT_INSTRUCTIONS
                    await front.send(
                        json.dumps(
                            self.hooks.session_update()
                            or {
                                "type": "session.update",
                                "event_id": "gw-cfg",
                                "session": session_config,
                            }
                        )
                    )
                    async for raw in front:
                        event = json.loads(raw)
                        kind = event.get("type", "")
                        if await self.hooks.on_front_event(event):
                            continue
                        if kind == "session.updated" and self.front is not front:
                            self.front = front
                            self.front_delegate_ready = FRONT_DELEGATE
                            granted = (
                                event.get("session", {})
                                .get("sglang", {})
                                .get("granted")
                                or {}
                            )
                            self.front_supports_inject = bool(
                                granted.get("supports_text_injection")
                            )
                            await self.broadcast(
                                {
                                    "type": "front_ready",
                                    "delegate": self.front_delegate_ready,
                                }
                            )
                            await self.hooks.on_front_ready()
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
                    {
                        "type": "error",
                        "message": f"front: {type(exc).__name__}: {exc}",
                        "terminal": False,
                    }
                )
            # A closed front session (for example context_exhausted) is replaced; the executor and its task are untouched.
            self.reset_front()
            await asyncio.sleep(1)

    async def frame_loop(self) -> None:
        last_front = 0.0
        front_session = None
        heard_mic_ms = next_frame_after_ms = 0.0
        gate = ChangeGate()
        gated_mic_ms: float | None = None
        while True:
            await asyncio.sleep(0.2)
            if not self.clients:
                continue
            if all(not task or task.done() for task in (self.task, self.pending)):
                self.tabs.follow()
            else:
                pass
            preview = any(
                (sender := self.browser_senders.get(client)) is None
                or sender.can_preview
                for client in self.clients
                if client not in self.without_frames
            )
            if self.front is not front_session:
                # A new session has not seen any screen yet.
                front_session = self.front
                last_front = 0.0
                heard_mic_ms = next_frame_after_ms = 0.0
                gate, gated_mic_ms = ChangeGate(), None
            else:
                pass
            is_timer_due = (
                time.monotonic() - last_front >= FRONT_FRAME_PERIOD_S
                and self.mic_ms != heard_mic_ms
                and self.mic_ms > next_frame_after_ms
            )
            heard_mic_ms = self.mic_ms
            if not preview and (
                not self.front
                or (not settings.front_frames_on_change and not is_timer_due)
            ):
                continue
            try:
                page = self.tabs.page
                url = page.url
                shot = await page.screenshot(
                    type="jpeg", quality=55, timeout=2000, **PREVIEW_SCALE
                )
                if preview:
                    titles = await self.tabs.titles()
                if self.tabs.page is not page or page.url != url:
                    continue
            except Exception:
                continue
            if preview:
                await self.broadcast(
                    {
                        "type": "frame",
                        "jpeg": base64.b64encode(shot).decode(),
                        "url": url,
                        "tabs": titles,
                        "active": self.tabs.index,
                    }
                )
            if self.front is None or self.front is not front_session:
                images = []
            elif settings.front_frames_on_change:
                if self.hooks.wants_frame:
                    gate.sent = None
                else:
                    pass
                # The session takes a few frames per second of audio, so frames wait while the microphone is paused.
                if self.mic_ms != gated_mic_ms:
                    images = gate.frames_to_send(shot, self.mic_ms / 1000)
                else:
                    images = []
                gated_mic_ms = self.mic_ms
                if images:
                    self.hooks.wants_frame = False
                else:
                    pass
            elif is_timer_due:
                images = [shot]
            else:
                images = []
            if images:
                last_front = time.monotonic()
                next_frame_after_ms = self.mic_ms + FRONT_FRAME_AUDIO_GAP_MS
                async with screen_upload(self.broadcast):
                    for image in images:
                        if self.front is not front_session:
                            break
                        else:
                            pass
                        await self.front_send(
                            {
                                "type": "sglang.input_image.append",
                                "image": base64.b64encode(image).decode(),
                                "sglang": {"t_ms": self.mic_ms},
                            }
                        )
