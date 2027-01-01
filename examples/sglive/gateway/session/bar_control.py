"""Starts the status bar and handles its buttons and text field."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from collections.abc import Callable

from fastapi import WebSocket, WebSocketDisconnect
from gateway.bar.state import BarProcess
from gateway.child_process import child_options, interpreter_options
from gateway.config import settings
from gateway.executor.options import DESKTOP, MACOS
from gateway.session.options import REPLY_SECONDS, ROOT
from gateway.session.progress import CurrentProgress, TaskProgress

# Voxt copies these lines on standard error to its log (Voxt/internal/sglive/process.go).
MIC_LOG_PREFIX = "SGLive microphone: "
BAR_MODULE = "gateway.bar.macos" if sys.platform == "darwin" else "gateway.bar.windows"


class BarControl:
    """The part of the gateway that runs the status bar."""

    current_progress: CurrentProgress
    bar_progress: TaskProgress | None
    observer: Callable[[dict[str, object]], None] | None

    def start_bar(self) -> None:
        args = [sys.executable, *interpreter_options(), "-m", BAR_MODULE]
        args += ["--bar-theme", settings.bar_theme]
        if sys.platform == "darwin":
            args += ["--bar-font", settings.bar_font]
            if settings.large_bar:
                args.append("--large-bar")
        else:
            pass
        if settings.bar_color is not None:
            args += ["--bar-color", settings.bar_color]
        else:
            pass
        # Note (Jiaxin Deng): a page in browser mode is driven without the real pointer, so only the bar can show one.
        shows_pointer = MACOS or (not DESKTOP and sys.platform == "darwin")
        args += ["--controls", *(["--cursor"] if shows_pointer else [])]
        if REPLY_SECONDS is not None:
            args += ["--reply-seconds", str(REPLY_SECONDS)]
        else:
            pass
        process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=ROOT,
            **child_options(),
        )
        self.bar = BarProcess(
            process,
            control_loop=asyncio.get_running_loop(),
            command=self.schedule_bar_command,
            text=self.submit_bar_text,
            reply=self.submit_bar_reply,
            closed=lambda: self.schedule_bar_exit(process),
        )
        if settings.supervised:
            self.bar.send({"type": "stop_keys", "keys": ""})
        else:
            pass

    def connect_browser_bar(self) -> None:
        """Shows the bar with the first page. Only the bar is told: a page keeps its own buttons, as it can be on another computer."""
        if self.native_controls_active:
            return
        else:
            self.native_controls_active = self.desktop_connected = True
            self.bar.send({"type": "session_state", "connected": True})
        # Note (Jiaxin Deng): in browser mode a task outlives its pages, and the bar forgot it when the last one left.
        if self.task and not self.task.done() and self.task_event is not None:
            self.bar.send(self.task_event)
        else:
            pass

    def disconnect_browser_bar(self) -> None:
        self.set_composing(False)
        if self.native_controls_active and self.bar:
            self.bar.send({"type": "session_state", "connected": False})
        else:
            pass
        self.mic_active = self.mic_pending = self.native_controls_active = False
        self.desktop_connected = self.desktop_ending = False

    def show_pen(self, point: tuple[float, float]) -> None:
        if self.bar:
            self.bar.send({"type": "pointer", "desktop_point": point})
        else:
            pass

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
        if self.observer is not None and composing != self.composing:
            self.observer({"type": "composing", "on": composing})
        else:
            pass
        if composing and not self.composing:
            self.start_connecting()
        else:
            pass
        self.composing = composing
        if MACOS and self.tabs and hasattr(self.tabs.page, "monitor"):
            self.tabs.page.monitor.composing = composing
        if composing:
            if self.executor:
                self.executor.may_act.clear()
            else:
                pass
            if self.pending_executor:
                self.pending_executor.may_act.clear()
            else:
                pass
        else:
            if self.pending_executor:
                self.pending_executor.may_act.set()
            else:
                pass
            self.bar_progress = None
            self.release()

    def schedule_bar_command(self, command: str) -> None:
        if command in ("compose", "cancel_compose"):
            if self.desktop_connected and not self.desktop_ending and self.clients:
                if command == "compose" and not self.composing:
                    self.bar_progress = self.current_progress()
                else:
                    pass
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

    def set_stop_keys(self, keys: str) -> None:
        """What the user presses to stop, as the bar writes it; empty: nothing. The supervisor watches for all but Esc."""
        if self.tabs and hasattr(self.tabs.page, "monitor"):
            self.tabs.page.monitor.escape_stops = keys == "Esc"
        else:
            pass
        if self.bar:
            self.bar.send({"type": "stop_keys", "keys": keys})
        else:
            pass

    def is_working(self) -> bool:
        """Whether there is something to stop. Speech alone is not: the microphone may be open all the time."""
        return bool(
            self.pending
            or self.dictating
            or self.pending_question
            or (self.pending_confirm and not self.pending_confirm.done())
            or (self.task and not self.task.done())
        )

    def on_input(self, is_escape: bool, is_bar_input: bool = False) -> None:
        if is_escape and self.bar is not None:
            self.bar.send({"type": "clear_annotations"})
        else:
            pass
        if is_bar_input and not is_escape:
            return
        # Note (Jiaxin Deng): on a Mac the user can click, type and scroll beside a task. Only a stop that they mean ends it;
        # an action that meets their input is refused and the model looks again.
        if MACOS and not is_escape:
            self.typed_target = None
            return
        else:
            pass
        # Note (Jinyan): without native controls, a browser client without hello.pid receives the clicks and keys used to answer.
        if (
            DESKTOP
            and not MACOS
            and not self.native_controls_active
            and not is_escape
            and self.client_process_id is None
            and self.pending_confirm is None
            and self.pending_question is not None
            and self.owns_question(self.question_id, self.pending_question)
        ):
            return
        # The user may have sent the dictated words, or put the cursor elsewhere.
        self.typed_target = None
        if self.input_stop and not self.input_stop.done():
            # A busy loop can run several hook callbacks (a touchpad scroll sends many) before the queued stop begins; it covers them all.
            self.input_stop_reason = "key" if is_escape else self.input_stop_reason
        elif (
            is_escape
            or self.pending
            or self.speech
            or self.dictating
            or (self.task and not self.task.done())
        ):
            self.input_stop_reason = "key" if is_escape else "user input"
            self.input_stop = asyncio.create_task(
                self.stop_for_input(time.perf_counter())
            )
        else:
            pass

    async def stop_for_input(self, since: float) -> None:
        self.input_stop = None
        await self.stop(self.input_stop_reason, since)

    async def handle_bar_command(self, command: str, origin: str = "the bar") -> None:
        if not self.desktop_connected or self.desktop_ending or not self.clients:
            return
        client = next(iter(self.clients))
        if command == "toggle_mic":
            if self.mic_pending or (self.microphone_held and not self.mic_active):
                return
            requested = not self.mic_active
            if not DESKTOP and requested:
                if not self.local_pages:
                    return
                else:
                    client = self.microphone_page = self.local_pages[0]
            else:
                pass
            self.mic_pending = True
            print(
                f"{MIC_LOG_PREFIX}{origin} turns it {'on' if requested else 'off'}",
                file=sys.stderr,
            )
            await self.broadcast(
                {"type": "mic_state", "active": self.mic_active, "pending": True}
            )
            control = {"type": "mic_control", "active": requested}
            if requested and self.raw_microphone:
                control["raw"] = True
            else:
                pass
            if not DESKTOP and requested:
                # Two open microphones would mix their sound; closing goes to every page.
                if self.microphone_page is client:
                    self.browser_senders[client].enqueue(
                        control["type"], json.dumps(control)
                    )
                else:
                    pass
            elif client in self.clients and not self.desktop_ending:
                await self.broadcast(control)
        elif command == "stop":
            await self.stop("bar")
        elif command == "end":
            self.closed_by_user = True
            self.desktop_ending = True
            await self.stop("bar")
            for client in list(self.clients):
                try:
                    await client.close(code=1000)
                except (RuntimeError, WebSocketDisconnect):
                    # The client may disconnect while the native session is closing.
                    pass

    async def receive_mic_state(
        self, event: dict[str, object], *, page: WebSocket | None = None
    ) -> None:
        active = event.get("active")
        pending = event.get("pending", False)
        message = event.get("message", "")
        if (
            not isinstance(active, bool)
            or not isinstance(pending, bool)
            or not isinstance(message, str)
        ):
            return
        elif page is not None:
            if page in self.refused_microphones:
                if not active and not pending:
                    self.refused_microphones.discard(page)
                else:
                    pass
                return
            elif active or pending:
                if (
                    self.microphone_page is not None
                    and self.microphone_page is not page
                ):
                    self.refused_microphones.add(page)
                    self.browser_senders[page].enqueue(
                        "mic_control",
                        json.dumps(
                            {
                                "type": "mic_control",
                                "active": False,
                                "reason": "microphone_in_use",
                            }
                        ),
                    )
                    return
                self.microphone_page = page
            elif self.microphone_page is page:
                self.microphone_page = None
            else:
                return
        else:
            # The message can hold an error's words: only the state goes to the log.
            print(
                f"{MIC_LOG_PREFIX}it is {'on' if active else 'off'}{', changing' if pending else ''}",
                file=sys.stderr,
            )
        if active and not self.mic_active:
            self.is_first_reply_awaited = MACOS and settings.native_client
            self.is_loud_chunk_held = False
        else:
            pass
        self.mic_active, self.mic_pending = active, pending
        if not active and not pending:
            if self.dictation_turn is not None:
                self.dictation_turn.cancelled = True
            if self.dictating:
                self.mark_speech_consumed(
                    "Dictation ended when the microphone was muted."
                )
            await self.discard_speech(is_recognizing_discarded=False)
            # A sentence that is still being routed does not start the dictation again.
            self.request_target = self.typed_target = None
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
            if DESKTOP and self.tabs:
                self.tabs.page.pointer_bar = None
                if MACOS:
                    self.tabs.page.hidden_process_id = None
                    if hasattr(self.tabs.page, "monitor"):
                        self.tabs.page.monitor.ignored_process_id = None
                    else:
                        pass
                else:
                    pass
        if (
            self.bar_cleanup is not None
            and self.bar_cleanup is not asyncio.current_task()
        ):
            await self.bar_cleanup
            self.bar_cleanup = None
