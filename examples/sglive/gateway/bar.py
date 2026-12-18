"""What the desktop status bar shows: one line for what was heard and one for what the agent is doing."""

from __future__ import annotations

import json
import queue
import signal
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import BinaryIO

LINE_CHARACTERS = 120
READY = "就绪"
VOICE_LABEL, STATUS_LABEL = "语音", "状态"
BACKGROUND, TEXT, LABEL = "#161616", "#f2f2f2", "#8c8c8c"


class Phase(Enum):
    IDLE = "idle"
    WORKING = "working"
    CONFIRMING = "confirming"
    FAILED = "failed"


@dataclass(kw_only=True, frozen=True)
class BarView:
    voice: str
    status: str
    phase: Phase


# The status label takes the color of the phase.
PHASE_COLORS = {
    Phase.IDLE: LABEL,
    Phase.WORKING: "#64b5f6",
    Phase.CONFIRMING: "#ffb74d",
    Phase.FAILED: "#ef5350",
}


def one_line(text: str) -> str:
    return " ".join(text.split())[:LINE_CHARACTERS]


def describe(action: dict) -> str:
    # Note (Yanchuan Tang): coordinates mean nothing to the person watching, and a confirmation names its control twice.
    words = [str(value) for name, value in action.items() if name not in ("x", "y")]
    return " ".join(dict.fromkeys(words))


class Bar:
    def __init__(self) -> None:
        self.heard = ""
        self.is_hearing = False
        self.status = READY
        self.phase = Phase.IDLE
        # A screen task ends with an event of its own; any other request is over once its one action is shown.
        self.is_looking = False
        self.is_dictating = False

    def apply(self, event: dict) -> BarView:
        kind = event["type"]
        if kind == "speech_started":
            self.heard, self.is_hearing = "", True
        elif kind == "user_text":
            self.heard = event["text"]
        elif kind == "speech_stopped":
            self.is_hearing = False
        elif kind == "task":
            self.is_looking = event["route"] == "look"
            self.phase, self.status = Phase.WORKING, "看屏幕中…"
        elif kind == "action" and self.is_looking:
            self.phase = Phase.WORKING
            self.status = f"第 {event['step'] + 1} 步 · {describe(event['action'])}"
        elif kind == "action":
            self.phase, self.status = Phase.IDLE, f"✓ {describe(event['action'])}"
        elif kind == "confirm_request":
            self.phase = Phase.CONFIRMING
            self.status = f"请说“确认”或“取消”：{describe(event['action'])}"
        elif kind == "declined":
            self.is_looking, self.phase = False, Phase.IDLE
            self.status = f"已取消：{describe(event['action'])}"
        elif kind == "done":
            self.is_looking, self.phase = False, Phase.IDLE
            self.status = f"✓ {event['answer'] or '完成'}"
        elif kind == "ignored":
            self.phase, self.status = Phase.IDLE, "未执行（不是指令）"
        elif kind == "stopped" and (self.phase is not Phase.IDLE or self.is_hearing):
            self.is_looking = self.is_hearing = False
            self.phase, self.status = Phase.IDLE, f"■ 已停止（{event['reason']}）"
        elif kind == "dictation":
            self.is_dictating, self.is_looking = event["on"], False
            self.phase = Phase.IDLE
            self.status = "说“结束听写”退出" if event["on"] else "听写结束"
        elif kind == "error":
            self.is_looking, self.phase = False, Phase.FAILED
            self.status = f"出错：{event['message']}"
        return self.view()

    def view(self) -> BarView:
        if self.is_hearing:
            voice = f"{one_line(self.heard)} …".lstrip()
        else:
            voice = one_line(self.heard)
        if self.is_dictating:
            return BarView(
                voice=voice,
                status=one_line(f"听写 · {self.status}"),
                phase=Phase.WORKING,
            )
        else:
            return BarView(voice=voice, status=one_line(self.status), phase=self.phase)


def read_views(events: BinaryIO, views: queue.Queue[BarView | None]) -> None:
    """Turns the gateway's event lines into views. None at the end tells the window that the gateway is gone."""
    bar = Bar()
    shown = bar.view()
    views.put(shown)
    for line in events:
        view = bar.apply(json.loads(line))
        if view != shown:
            views.put(view)
            shown = view
    views.put(None)


def start_reading() -> queue.Queue[BarView | None]:
    """For a bar process: follows the gateway's events on standard input from a thread, so the main thread is the window's."""
    # Note (Yanchuan Tang): Ctrl+C in the gateway's terminal reaches this process too; it ends with the gateway instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    views: queue.Queue[BarView | None] = queue.Queue()
    threading.Thread(
        target=read_views, args=(sys.stdin.buffer, views), daemon=True
    ).start()
    return views
