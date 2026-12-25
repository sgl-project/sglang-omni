"""Starts the status bar and handles its buttons and text field."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time

from fastapi import WebSocketDisconnect
from gateway.bar.state import BarProcess
from gateway.executor.options import DESKTOP, MACOS
from gateway.session.options import ROOT
from gateway.session.phrases import PROGRESS_QUESTION
from gateway.session.progress import CurrentProgress, TaskProgress

BAR_MODULE = "gateway.bar.macos" if sys.platform == "darwin" else "gateway.bar.windows"


class BarControl:
    """The part of the gateway that runs the status bar."""

    current_progress: CurrentProgress
    bar_progress: TaskProgress | None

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
            # Note (Zihao Wang): the executor can finish while the user is typing in the bar.
            if (
                self.bar_progress is None
                or self.bar_progress is self.current_progress()
                or not PROGRESS_QUESTION.fullmatch(text)
            ):
                self.start_text(text, time.perf_counter())
            else:
                pass
            self.set_composing(False)

    def submit_bar_reply(self, question_id: int, text: str) -> None:
        if self.desktop_connected and not self.desktop_ending and self.clients:
            asyncio.create_task(self.answer_question(question_id, text))
            self.set_composing(False)

    def on_input(self, is_escape: bool, is_bar_input: bool = False) -> None:
        if is_bar_input and not is_escape:
            return
        # Note (Jinyan): the Windows bar is read-only, so a browser client without hello.pid receives the clicks and keys used to answer.
        if (
            DESKTOP
            and not MACOS
            and not is_escape
            and self.client_process_id is None
            and self.pending_confirm is None
            and self.pending_question is not None
            and self.owns_question(self.question_id, self.pending_question)
        ):
            return
        # The user may have sent the dictated words, or put the cursor elsewhere.
        self.typed_target = None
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
            if self.dictating:
                self.mark_speech_consumed(
                    "Dictation ended when the microphone was muted."
                )
            self.drop_speech()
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
