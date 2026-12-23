"""What the desktop status bar shows: one line for what was heard and one for what the agent is doing."""

from __future__ import annotations

import asyncio
import json
import math
import queue
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import BinaryIO, Protocol

LINE_CHARACTERS = 120
# Events the gateway may have waiting for the bar, and how long the bar gets to leave by itself.
QUEUED_LINES = 256
EXIT_SECONDS = 2.0
POINTER_ACK_SECONDS = 1.5
READY = "Ready"
VOICE_TITLE = "LIVE VOICE"
# The look both windows draw, in points: a card for the voice above a capsule for the agent.
WIDTH, CARD_HEIGHT, GAP, BAR_HEIGHT = 560, 54, 8, 48
PILL_WIDTH, PILL_HEIGHT, CIRCLE = 112, 34, 28
WAVE_BAR_WIDTH, WAVE_BAR_GAP = 2.4, 2.2
WAVE_WEIGHTS = (0.55, 1.0, 0.82, 0.5)
GLASS, TEXT, MUTED, VOICE_COLOR = "#1c1c1e", "#f5f5f7", "#a1a1aa", "#22d3ee"


class Phase(Enum):
    """Task and voice states for the desktop panel."""

    IDLE = "READY"
    HEARING = "HEARING"
    WORKING = "WORKING"
    CONFIRMING = "CONFIRM"
    FAILED = "ERROR"
    DICTATING = "DICTATION"
    STOPPED = "STOPPED"


PHASE_COLORS = {
    Phase.IDLE: "#10b981",
    Phase.HEARING: VOICE_COLOR,
    Phase.WORKING: "#818cf8",
    Phase.CONFIRMING: "#f59e0b",
    Phase.FAILED: "#fb7185",
    Phase.DICTATING: "#c084fc",
    Phase.STOPPED: MUTED,
}


@dataclass(kw_only=True, frozen=True)
class BarView:
    voice: str
    status: str
    phase: Phase
    confirming: bool = False
    interactive: bool = True
    connected: bool = False
    mic_active: bool = False
    mic_pending: bool = False
    mic_message: str = ""
    pointer_lock_id: int | None = None
    pointer_ack_id: int | None = None


def wave_heights(phase: Phase, seconds: float) -> list[float]:
    """Heights of the four bars of the wave, from 4 to 16 points: at rest when idle, quick while hearing."""
    if phase in (Phase.IDLE, Phase.STOPPED):
        speed, swing = 0.0, 0.35
    elif phase is Phase.HEARING:
        speed, swing = 10.0, 1.0
    else:
        speed, swing = 3.2, 0.6
    return [
        4 + 12 * weight * swing * abs(math.cos(seconds * speed + index * 1.1))
        for index, weight in enumerate(WAVE_WEIGHTS)
    ]


def one_line(text: str) -> str:
    # Half of a character pair, which a recognizer can return, is nothing a window can draw.
    drawable = text.encode("utf-8", "ignore").decode()
    return " ".join(drawable.split())[:LINE_CHARACTERS]


def describe(action: dict[str, object], chinese: bool = False) -> str:
    kind = action["action"]
    target = action.get("target") or action.get("element") or ""
    if kind in ("click", "double_click", "drag"):
        verb = (
            {"click": "点击", "double_click": "双击", "drag": "拖动"}[kind]
            if chinese
            else kind.replace("_", " ")
        )
        description = f"{verb} {target or ('屏幕目标' if chinese else 'on screen')}"
    elif kind in ("type", "type_text"):
        description = f"{'输入' if chinese else 'type'} {action.get('text', '')}"
    elif kind in ("key", "press_key", "enter"):
        description = f"{'按下' if chinese else 'press'} {action.get('key', 'Enter')}"
    elif kind == "open_app":
        description = (
            f"{'打开' if chinese else 'open'} {action.get('name', 'application')}"
        )
    elif kind == "switch_tab":
        description = f"{'切换到标签页' if chinese else 'switch to tab'} {action.get('index', '')}"
    elif kind == "scroll":
        down = action.get("dy", 0) > 0
        description = (
            ("向下滚动" if down else "向上滚动")
            if chinese
            else ("scroll down" if down else "scroll up")
        )
    elif kind == "select":
        description = f"{'选择' if chinese else 'select'} {action.get('option', action.get('value', target))}"
    else:
        verb = "等待" if chinese and kind == "wait" else kind.replace("_", " ")
        description = f"{verb} {target}".strip()
    return (
        ("再次：" if chinese else "Again: ") if action.get("again") else ""
    ) + description.strip()


def panel_anchor(
    origin: tuple[float, float],
    panel_size: tuple[float, float],
    visible_frame: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Remember a manually dragged position as a fraction of the available screen space."""
    left, bottom, width, height = visible_frame
    available_width = width - panel_size[0]
    available_height = height - panel_size[1]
    x = (origin[0] - left) / available_width if available_width > 0 else 0.5
    y = (origin[1] - bottom) / available_height if available_height > 0 else 0.5
    return max(0, min(1, x)), max(0, min(1, y))


def panel_origin(
    anchor: tuple[float, float],
    panel_size: tuple[float, float],
    visible_frame: tuple[float, float, float, float],
) -> tuple[float, float]:
    left, bottom, width, height = visible_frame
    return (
        left + anchor[0] * max(0, width - panel_size[0]),
        bottom + anchor[1] * max(0, height - panel_size[1]),
    )


class Bar:
    def __init__(self, chinese: bool = False) -> None:
        self.chinese = chinese
        self.heard = ""
        self.is_hearing = False
        self.status = "等待指令" if chinese else READY
        self.phase = Phase.IDLE
        # A screen task ends with an event of its own; any other request is over once its one action is shown.
        self.is_looking = False
        self.is_dictating = False
        self.connected = False
        self.mic_active = False
        self.mic_pending = False
        self.mic_message = ""
        self.pointer_lock_id: int | None = None
        self.last_pointer_lock_id = -1

    def apply(self, event: dict[str, object]) -> BarView:
        kind = event["type"]
        chinese = self.chinese
        if kind == "pointer_lock":
            lock_id = int(event["id"])
            if lock_id == self.pointer_lock_id:
                return self.view(pointer_ack_id=lock_id)
            if lock_id > self.last_pointer_lock_id:
                self.last_pointer_lock_id = lock_id
                self.pointer_lock_id = lock_id
                return self.view(pointer_ack_id=lock_id)
        elif kind == "pointer_unlock":
            if event["id"] == self.pointer_lock_id:
                self.pointer_lock_id = None
        elif kind == "session_state":
            self.connected = event["connected"]
            if not self.connected:
                self.mic_active = self.mic_pending = False
                self.mic_message = ""
                self.heard = ""
                self.is_hearing = self.is_looking = self.is_dictating = False
                self.phase = Phase.IDLE
                self.status = "等待指令" if chinese else READY
        elif kind == "mic_state" and self.connected:
            self.mic_active = event["active"]
            self.mic_pending = event.get("pending", False)
            self.mic_message = event.get("message") or ""
            if not self.mic_active and not self.mic_pending:
                self.is_hearing = False
        elif kind == "speech_started":
            self.heard, self.is_hearing = "", True
        elif kind == "user_text":
            self.heard = event["text"]
        elif kind == "speech_stopped":
            self.is_hearing = False
        elif kind == "task":
            self.is_looking = event["route"] == "look"
            self.phase = Phase.WORKING
            self.status = (
                ("正在观察屏幕…" if chinese else "Looking at the screen…")
                if self.is_looking
                else ("正在准备任务…" if chinese else "Preparing your request…")
            )
        elif kind == "phase":
            phase = event.get("phase")
            label = {
                "recognizing": "正在识别语音…" if chinese else "Recognizing speech…",
                "routing": (
                    "正在理解指令…" if chinese else "Understanding your request…"
                ),
                "observing": "正在观察屏幕…" if chinese else "Looking at the screen…",
                "verifying": "正在检查结果…" if chinese else "Checking the result…",
            }.get(phase)
            if (
                label
                and self.phase is not Phase.CONFIRMING
                and (not self.is_looking or phase in ("observing", "verifying"))
            ):
                self.phase, self.status = Phase.WORKING, label
        elif kind == "action_started":
            self.phase = Phase.WORKING
            self.status = f"{'准备' if chinese else 'Preparing to'} {describe(event['action'], chinese)}"
        elif kind == "action":
            description = describe(event["action"], chinese)
            status = event.get("status", "succeeded")
            if status == "failed":
                self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
                self.status = (
                    f"{'执行失败：' if chinese else 'Failed to'} {description}"
                )
                if event.get("message"):
                    self.status += f" · {event['message']}"
            elif self.is_looking:
                self.phase = Phase.WORKING
                self.status = f"{'步骤' if chinese else 'Step'} {event['step'] + 1} · ✓ {description}"
            else:
                self.phase, self.status = Phase.IDLE, f"✓ {description}"
        elif kind == "action_feedback":
            feedback = event.get("status")
            self.phase = Phase.WORKING if self.is_looking else Phase.FAILED
            label = {
                "no_effect": "屏幕未发生变化" if chinese else "No visible change",
                "skipped": "已跳过操作" if chinese else "Action skipped",
                "failed": "操作失败" if chinese else "Action failed",
            }.get(feedback, "正在检查操作" if chinese else "Checking the action")
            self.status = (
                f"{label} · {event['message']}" if event.get("message") else label
            )
        elif kind == "confirm_request":
            self.phase = Phase.CONFIRMING
            prompt = "请说“确认”或“取消”" if chinese else 'Say "confirm" or "cancel"'
            self.status = f"{describe(event['action'], chinese)} · {prompt}"
        elif kind == "declined":
            self.is_looking, self.phase = False, Phase.IDLE
            self.status = f"{'已取消：' if chinese else 'Cancelled:'} {describe(event['action'], chinese)}"
        elif kind == "done":
            completed_by_action = not self.is_looking and self.status.startswith("✓ ")
            self.is_looking, self.phase = False, Phase.IDLE
            answer = event.get("answer", "")
            outcome = event.get("status", "completed")
            if outcome in ("failed", "stuck"):
                self.phase = Phase.FAILED
                label = (
                    ("任务失败" if chinese else "Task failed")
                    if outcome == "failed"
                    else ("任务遇到阻碍" if chinese else "Task stuck")
                )
                self.status = f"{label} · {answer}" if answer else label
            elif answer or not completed_by_action:
                self.status = f"✓ {answer or ('已完成' if chinese else 'Done')}"
        elif (
            kind == "ignored"
            and (not self.is_looking or event.get("terminal"))
            and self.phase is not Phase.CONFIRMING
        ):
            # Note (Yanchuan Tang): words the router ignores do not stop a screen task that is running, so they do not change what the bar says of it.
            self.is_looking = False
            self.phase, self.status = (
                Phase.IDLE,
                "未识别为指令" if chinese else "Ignored: not a request",
            )
        elif kind == "stopped":
            if self.phase not in (Phase.IDLE, Phase.STOPPED) or self.is_hearing:
                self.is_looking = self.is_hearing = False
                self.phase, self.status = (
                    Phase.STOPPED,
                    "■ 任务已停止" if chinese else f"■ Stopped ({event['reason']})",
                )
        elif kind == "dictation":
            self.is_dictating, self.is_looking = event["on"], False
            self.phase = Phase.IDLE
            # The gateway leaves dictation on a Chinese phrase only, so that is the one to show.
            if event["on"]:
                self.status = (
                    "说“结束听写”退出" if chinese else 'Say "结束听写" to leave'
                )
            else:
                self.status = "听写已结束" if chinese else "Dictation ended"
        elif kind == "error" and (
            self.phase is not Phase.CONFIRMING or event.get("terminal")
        ):
            # Note (Yanchuan Tang): an error does not always end the screen task, for example when words said meanwhile fail to transcribe, and no event tells the two apart. The next step or the next request settles it.
            self.phase, self.status = Phase.FAILED, event["message"]
        return self.view()

    def view(self, pointer_ack_id: int | None = None) -> BarView:
        # Note (Yanchuan Tang): speech holds the executor back, so hearing shows over the work it interrupts.
        if self.is_hearing:
            voice, phase = f"{one_line(self.heard)} …".lstrip(), Phase.HEARING
        elif self.is_dictating:
            voice, phase = one_line(self.heard), Phase.DICTATING
        else:
            voice, phase = one_line(self.heard), self.phase
        return BarView(
            voice=voice,
            status=one_line(self.status),
            phase=phase,
            confirming=self.phase is Phase.CONFIRMING,
            interactive=self.connected and self.pointer_lock_id is None,
            connected=self.connected,
            mic_active=self.mic_active,
            mic_pending=self.mic_pending,
            mic_message=self.mic_message,
            pointer_lock_id=self.pointer_lock_id,
            pointer_ack_id=pointer_ack_id,
        )


def read_views(
    events: BinaryIO, views: queue.Queue[BarView | None], chinese: bool = False
) -> None:
    """Turns the gateway's event lines into views. None at the end tells the window that the gateway is gone."""
    bar = Bar(chinese=chinese)
    shown = bar.view()
    views.put(shown)
    for line in events:
        try:
            view = bar.apply(json.loads(line))
        except (ValueError, KeyError, TypeError):
            # Note (Yanchuan Tang): a line this bar cannot read must not end the thread that keeps the gateway's pipe empty.
            continue
        if view.pointer_ack_id is not None or view != shown:
            views.put(view)
            shown = bar.view()
    views.put(None)


def start_reading(chinese: bool = False) -> queue.Queue[BarView | None]:
    """For a bar process: follows the gateway's events on standard input from a thread, so the main thread is the window's."""
    # Note (Yanchuan Tang): Ctrl+C in the gateway's terminal reaches this process too; it ends with the gateway instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    views: queue.Queue[BarView | None] = queue.Queue()
    threading.Thread(
        target=read_views, args=(sys.stdin.buffer, views, chinese), daemon=True
    ).start()
    return views


class BarCommandHandler(Protocol):
    def __call__(self, command: str) -> None:
        pass


class BarExitHandler(Protocol):
    def __call__(self) -> None:
        pass


class BarProcess:
    """The gateway's end of the bar. A thread does the writing, so a bar that stops reading cannot hold up the gateway."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        *,
        control_loop: asyncio.AbstractEventLoop | None = None,
        command: BarCommandHandler | None = None,
        text: BarCommandHandler | None = None,
        closed: BarExitHandler | None = None,
    ) -> None:
        self.process = process
        self.lines: queue.Queue[bytes | None] = queue.Queue(maxsize=QUEUED_LINES)
        self.is_open = True
        self.control_loop = control_loop
        self.command = command
        self.text = text
        self.closed = closed
        self.pointer_id = 0
        self.pending_acks: dict[int, asyncio.Future[None]] = {}
        self.writer = threading.Thread(target=self.write_lines, daemon=True)
        self.writer.start()
        if control_loop is not None and (command is not None or closed is not None):
            self.reader = threading.Thread(target=self.read_lines, daemon=True)
            self.reader.start()

    def read_lines(self) -> None:
        """Receive only the desktop bar control protocol, on a separate pipe."""
        try:
            with self.process.stdout as pipe:
                for line in pipe:
                    self.receive(line)
        except OSError:
            return
        finally:
            if self.closed is not None and self.control_loop is not None:
                self.is_open = False
                try:
                    self.control_loop.call_soon_threadsafe(self.closed)
                except RuntimeError:
                    # Note (Jinyan): the gateway may close its loop before the bar finishes leaving.
                    pass

    def receive(self, line: bytes) -> None:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            return
        if not isinstance(event, dict) or self.control_loop is None:
            return
        try:
            if event.get("type") == "bar_ack" and type(event.get("id")) is int:
                self.control_loop.call_soon_threadsafe(self.acknowledge, event["id"])
            elif (
                event.get("type") == "bar_command"
                and event.get("command")
                in ("toggle_mic", "stop", "end", "compose", "cancel_compose")
                and self.command is not None
            ):
                self.control_loop.call_soon_threadsafe(self.command, event["command"])
            elif (
                event.get("type") == "bar_text"
                and isinstance(event.get("text"), str)
                and 0 < len(event["text"].strip()) <= 10000
                and self.text is not None
            ):
                self.control_loop.call_soon_threadsafe(self.text, event["text"].strip())
        except RuntimeError:
            # The gateway may have closed its loop before the bar finished leaving.
            return

    def acknowledge(self, pointer_id: int) -> None:
        pending = self.pending_acks.get(pointer_id)
        if pending is not None and not pending.done():
            pending.set_result(None)

    async def lock_pointer(self) -> int:
        """Wait for the panel to become click-through before a model pointer action."""
        if not self.is_open or self.control_loop is None:
            raise TimeoutError("Desktop control panel unavailable")
        self.pointer_id += 1
        pointer_id = self.pointer_id
        pending = asyncio.get_running_loop().create_future()
        self.pending_acks[pointer_id] = pending
        locked = False
        try:
            self.send({"type": "pointer_lock", "id": pointer_id})
            await asyncio.wait_for(pending, timeout=POINTER_ACK_SECONDS)
            locked = True
        finally:
            self.pending_acks.pop(pointer_id, None)
            if not locked:
                self.unlock_pointer(pointer_id)
        return pointer_id

    def unlock_pointer(self, pointer_id: int) -> None:
        self.send({"type": "pointer_unlock", "id": pointer_id})

    def write_lines(self) -> None:
        try:
            # Leaving this block closes the pipe: the end of its input is what tells the bar to leave, and a pipe left open raises once more when the gateway ends.
            with self.process.stdin as pipe:
                while (line := self.lines.get()) is not None:
                    pipe.write(line)
                    pipe.flush()
        except OSError:
            # Note (Yanchuan Tang): a bar that failed to start or was closed must not take the session down with it.
            self.is_open = False

    def send(self, event: dict[str, object]) -> None:
        """Hands the bar an event and returns at once."""
        if self.is_open:
            try:
                # The line is ASCII, so no text a recognizer or a model produced can fail to encode.
                self.lines.put_nowait(json.dumps(event, default=str).encode() + b"\n")
            except queue.Full:
                # Note (Yanchuan Tang): a bar this far behind has stopped reading, and one that shows a state long gone is worse than none.
                self.is_open = False
                self.process.terminate()

    def close(self) -> None:
        """Blocks until the bar is gone: it gets the end of its input first, and is ended if it stays."""
        self.is_open = False
        try:
            self.lines.put_nowait(None)
            self.process.wait(timeout=EXIT_SECONDS)
        except (queue.Full, subprocess.TimeoutExpired):
            # It has had its chance to leave, and a process can ignore being asked.
            self.process.kill()
            self.process.wait()
