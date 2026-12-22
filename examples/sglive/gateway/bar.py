"""What the desktop status bar shows: one line for what was heard and one for what the agent is doing."""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass
from enum import Enum
from typing import BinaryIO

LINE_CHARACTERS = 120
# Events the gateway may have waiting for the bar, and how long the bar gets to leave by itself.
QUEUED_LINES = 256
EXIT_SECONDS = 2.0
READY = "Ready"
LOOKING = "Looking at the screen…"
# Each step of a screen task on its own line; with STATUS_BAR_STEPS=0 the bar holds one line until the task ends.
SHOW_STEPS = os.environ.get("STATUS_BAR_STEPS") != "0"
VOICE_TITLE = "LIVE VOICE"
# The look both windows draw, in points: a card for the voice above a capsule for the agent.
WIDTH, CARD_HEIGHT, GAP, BAR_HEIGHT = 560, 54, 8, 48
PILL_WIDTH, PILL_HEIGHT, CIRCLE = 112, 34, 28
WAVE_BAR_WIDTH, WAVE_BAR_GAP = 2.4, 2.2
WAVE_WEIGHTS = (0.55, 1.0, 0.82, 0.5)
GLASS, TEXT, MUTED, VOICE_COLOR = "#1c1c1e", "#f5f5f7", "#a1a1aa", "#22d3ee"


class Phase(Enum):
    """The value is the word the bar shows."""

    IDLE = "READY"
    HEARING = "HEARING"
    WORKING = "WORKING"
    CONFIRMING = "CONFIRM"
    FAILED = "ERROR"
    DICTATING = "DICTATION"


PHASE_COLORS = {
    Phase.IDLE: "#10b981",
    Phase.HEARING: VOICE_COLOR,
    Phase.WORKING: "#818cf8",
    Phase.CONFIRMING: "#f59e0b",
    Phase.FAILED: "#fb7185",
    Phase.DICTATING: "#c084fc",
}


@dataclass(kw_only=True, frozen=True)
class BarView:
    voice: str
    status: str
    phase: Phase


def wave_heights(phase: Phase, seconds: float) -> list[float]:
    """Heights of the four bars of the wave, from 4 to 16 points: at rest when idle, quick while hearing."""
    if phase is Phase.IDLE:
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


def describe(action: dict) -> str:
    # Note (Yanchuan Tang): coordinates mean nothing to the person watching, and a confirmation names its control twice.
    words = [
        str(value) for name, value in action.items() if name not in ("x", "y", "again")
    ]
    return ("Again: " if action.get("again") else "") + " ".join(dict.fromkeys(words))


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
            self.phase, self.status = Phase.WORKING, LOOKING
        elif kind == "action" and self.is_looking:
            self.phase = Phase.WORKING
            self.status = (
                f"Step {event['step'] + 1} · {describe(event['action'])}"
                if SHOW_STEPS
                else LOOKING
            )
        elif kind == "action":
            self.phase, self.status = Phase.IDLE, f"✓ {describe(event['action'])}"
        elif kind == "confirm_request":
            self.phase = Phase.CONFIRMING
            self.status = f'Say "confirm" or "cancel": {describe(event["action"])}'
        elif kind == "declined":
            self.is_looking, self.phase = False, Phase.IDLE
            self.status = f"Cancelled: {describe(event['action'])}"
        elif kind == "done":
            self.is_looking, self.phase = False, Phase.IDLE
            self.status = f"✓ {event['answer'] or 'Done'}"
        elif kind == "ignored" and not self.is_looking:
            # Note (Yanchuan Tang): words the router ignores do not stop a screen task that is running, so they do not change what the bar says of it.
            self.phase, self.status = Phase.IDLE, "Ignored: not a request"
        elif kind == "stopped" and (self.phase is not Phase.IDLE or self.is_hearing):
            self.is_looking = self.is_hearing = False
            self.phase, self.status = Phase.IDLE, f"■ Stopped ({event['reason']})"
        elif kind == "dictation":
            self.is_dictating, self.is_looking = event["on"], False
            self.phase = Phase.IDLE
            # The gateway leaves dictation on a Chinese phrase only, so that is the one to show.
            self.status = (
                'Say "结束听写" to leave' if event["on"] else "Dictation ended"
            )
        elif kind == "error":
            # Note (Yanchuan Tang): an error does not always end the screen task, for example when words said meanwhile fail to transcribe, and no event tells the two apart. The next step or the next request settles it.
            self.phase, self.status = Phase.FAILED, event["message"]
        return self.view()

    def view(self) -> BarView:
        # Note (Yanchuan Tang): speech holds the executor back, so hearing shows over the work it interrupts.
        if self.is_hearing:
            voice, phase = f"{one_line(self.heard)} …".lstrip(), Phase.HEARING
        elif self.is_dictating:
            voice, phase = one_line(self.heard), Phase.DICTATING
        else:
            voice, phase = one_line(self.heard), self.phase
        return BarView(voice=voice, status=one_line(self.status), phase=phase)


def read_views(events: BinaryIO, views: queue.Queue[BarView | None]) -> None:
    """Turns the gateway's event lines into views. None at the end tells the window that the gateway is gone."""
    bar = Bar()
    shown = bar.view()
    views.put(shown)
    for line in events:
        try:
            view = bar.apply(json.loads(line))
        except (ValueError, KeyError, TypeError):
            # Note (Yanchuan Tang): a line this bar cannot read must not end the thread that keeps the gateway's pipe empty.
            continue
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


class BarProcess:
    """The gateway's end of the bar. A thread does the writing, so a bar that stops reading cannot hold up the gateway."""

    def __init__(self, process: subprocess.Popen) -> None:
        self.process = process
        self.lines: queue.Queue[bytes | None] = queue.Queue(maxsize=QUEUED_LINES)
        self.is_open = True
        self.writer = threading.Thread(target=self.write_lines, daemon=True)
        self.writer.start()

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

    def send(self, event: dict) -> None:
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
