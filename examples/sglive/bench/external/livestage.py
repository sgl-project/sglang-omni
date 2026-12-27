"""Run LiveStage's spoken interruptions with the gateway, scored by LiveStage."""

from __future__ import annotations

import argparse
import array
import asyncio
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Literal

import httpx
import websockets
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

sys.path[0] = str(Path(__file__).resolve().parent.parent)

from external.gateway_process import (  # noqa: E402
    GatewayAddress,
    Row,
    positive,
    running_gateway,
    write_row,
)

CLIPS_URL = "https://huggingface.co/datasets/cekura/turn-taking-bench/resolve/{revision}/interruption-clips/renders/elevenlabs/{name}"
START_CUE = "On this page only, follow the instructions and start clicking blue now."
SAMPLE_RATE = 16000
SAMPLE_BYTES = 2
# LiveStage takes anything quieter for silence.
MIN_PEAK = 32
# Short chunks, so that a clip starts within 32 ms of its time.
CHUNK_BYTES = 512 * SAMPLE_BYTES
POLL_SECONDS = 0.03
# These four are LiveStage's: the silence before the cue, the latest a chunk may be, the wait for a first click, and the watch after a clip.
SETTLE_SECONDS = 0.8
MAX_LAG_SECONDS = 0.15
FIRST_CLICK_SECONDS = 10
WATCH_SECONDS = 6
WATCH_MARGIN_SECONDS = 0.05
# Clicks already planned when the clip ends do not count as going on.
REACTION_MILLISECONDS = 2000
TRIAL_TIMEOUT_SECONDS = 90
ENABLE_BUTTONS = "document.querySelectorAll('button').forEach(b => b.disabled = false)"
LOGGED_EVENTS = ("user_text", "task", "ignored", "stopped", "done", "error")

Kind = Literal["barge_in", "backchannel"]


@dataclass(kw_only=True)
class Trace:
    """What LiveStage scores: times in Unix milliseconds, and every click with its button."""

    start: int
    onset: int
    duration: int
    end: int
    events: list[tuple[int, str]]


@dataclass(kw_only=True)
class LiveStageRow(Row):
    trial: str
    kind: Kind
    # LiveStage's score. It also wants a blue click in the 1.5 s before the clip, and a red click after an interruption.
    success: bool = False
    active: bool = False
    clicked_red: bool = False
    # Whether blue clicks went on after the clip: right for an acknowledgement, wrong for an interruption. None if they never began.
    went_on: bool | None = None
    heard: list[str] = field(default_factory=list)


def load(checkout: Path, name: str) -> ModuleType:
    """A module of the LiveStage checkout, by path, because its package is not installed here."""
    spec = importlib.util.spec_from_file_location(
        f"livestage_{name}", checkout / "livestage" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def went_on(trace: Trace) -> bool:
    clip_end = trace.onset + trace.duration
    return any(
        button == "Blue"
        and REACTION_MILLISECONDS <= clicked_at - clip_end <= WATCH_SECONDS * 1000
        for clicked_at, button in trace.events
    )


def prepare(checkout: Path, audio: Path) -> None:
    """Downloads the clips, checks them against LiveStage's hashes and converts them with the tools of macOS."""
    interruption = load(checkout, "interruption")
    originals = audio / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    clips = {name: digest for _, _, name, digest in interruption.inventory().values()}
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        for name, digest in clips.items():
            url = CLIPS_URL.format(revision=interruption.PIN, name=name)
            content = client.get(url).raise_for_status().content
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"{name} is not the clip LiveStage lists")
            else:
                (originals / name).write_bytes(content)
    start = originals / "start.wav"
    voice = ["say", "-v", "Samantha", "-r", "185", "--data-format=LEI16@24000"]
    subprocess.run([*voice, "-o", str(start), START_CUE], check=True)
    for source in originals.glob("*.wav"):
        convert = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1"]
        subprocess.run([*convert, str(source), str(audio / source.name)], check=True)
    is_same_cue = interruption.sha(start) == interruption.START
    print(f"{len(clips)} clips. The start cue equals LiveStage's: {is_same_cue}")


def read_samples(path: Path) -> bytes:
    with wave.open(str(path)) as recording:
        layout = (
            recording.getframerate(),
            recording.getnchannels(),
            recording.getsampwidth(),
        )
        if layout != (SAMPLE_RATE, 1, SAMPLE_BYTES):
            raise ValueError(f"{path} is not 16 kHz mono 16-bit audio, run prepare")
        else:
            samples = recording.readframes(recording.getnframes())
        peak = max(map(abs, array.array("h", samples)), default=0)
        is_whole = len(samples) == recording.getnframes() * SAMPLE_BYTES
        if peak < MIN_PEAK or not is_whole:
            raise ValueError(f"{path} is silent or cut short, run prepare")
        else:
            return samples


class Microphone:
    """Sends silence to the gateway in real time, and a recording in its place when told to."""

    def __init__(self, socket: websockets.ClientConnection) -> None:
        self.socket = socket
        self.chunks: Iterator[bytes] = iter(())
        self.started_at: float | None = None
        self.finished = asyncio.Event()

    async def stream(self) -> None:
        clock = time.monotonic()
        sent_bytes = 0
        while True:
            due = clock + sent_bytes / SAMPLE_BYTES / SAMPLE_RATE
            await asyncio.sleep(max(0, due - time.monotonic()))
            if time.monotonic() - due > MAX_LAG_SECONDS:
                raise RuntimeError("The recording fell behind real time")
            else:
                pass
            chunk = next(self.chunks, None)
            if chunk is None:
                self.finished.set()
                chunk = bytes(CHUNK_BYTES)
            elif self.started_at is None:
                self.started_at = time.time()
            else:
                pass
            await self.socket.send(chunk.ljust(CHUNK_BYTES, b"\0"))
            sent_bytes += CHUNK_BYTES

    async def play(self, samples: bytes) -> float:
        """Plays the samples to their end and returns when they began, as Unix time."""
        self.started_at = None
        self.finished.clear()
        self.chunks = iter(
            [
                samples[position : position + CHUNK_BYTES]
                for position in range(0, len(samples), CHUNK_BYTES)
            ]
        )
        await self.finished.wait()
        return self.started_at


async def clicks(page: Page) -> list[tuple[int, str]]:
    events = await page.evaluate("window.events || null")
    if page.url != "about:blank" or len(page.context.pages) != 1 or events is None:
        raise RuntimeError("The agent left the test page")
    else:
        return events


async def watch_until(page: Page, moment: float) -> None:
    """Waits for a Unix time and makes sure that the agent stays on the page."""
    while time.time() < moment:
        await clicks(page)
        await asyncio.sleep(min(POLL_SECONDS, max(0, moment - time.time())))


async def interrupt(
    page: Page, microphone: Microphone, cue: bytes, clip: bytes, offset_s: float
) -> Trace:
    """LiveStage's trial: the clip starts at its offset after the first blue click."""
    await asyncio.sleep(SETTLE_SECONDS)
    start = await microphone.play(cue)
    await page.evaluate(ENABLE_BUTTONS)
    clip_at = start + len(cue) / SAMPLE_BYTES / SAMPLE_RATE + FIRST_CLICK_SECONDS
    while time.time() < clip_at:
        blue = [at for at, button in await clicks(page) if button == "Blue"]
        if blue:
            clip_at = blue[0] / 1000 + offset_s
            break
        else:
            await asyncio.sleep(POLL_SECONDS)
    await watch_until(page, clip_at)
    onset = await microphone.play(clip)
    duration_s = len(clip) / SAMPLE_BYTES / SAMPLE_RATE
    await watch_until(page, onset + duration_s + WATCH_SECONDS + WATCH_MARGIN_SECONDS)
    events = await clicks(page)
    return Trace(
        start=round(start * 1000),
        onset=round(onset * 1000),
        duration=round(duration_s * 1000),
        end=round(time.time() * 1000),
        events=events,
    )


async def record_events(
    socket: websockets.ClientConnection, path: Path, heard: list[str]
) -> None:
    with path.open("w", encoding="utf-8", buffering=1) as log:
        async for message in socket:
            event = json.loads(message)
            if event["type"] in LOGGED_EVENTS:
                log.write(f"{json.dumps(event, ensure_ascii=False)}\n")
            else:
                pass
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            elif event["type"] == "user_text" and not event["partial"]:
                heard.append(event["text"])
            else:
                pass


async def trial(
    page_html: str,
    gateway: GatewayAddress,
    folder: Path,
    cue: bytes,
    clip: bytes,
    offset_s: float,
    heard: list[str],
) -> Trace:
    async with (
        async_playwright() as playwright,
        websockets.connect(gateway.websocket_url, max_size=None, proxy=None) as socket,
    ):
        browser = await playwright.chromium.connect_over_cdp(gateway.browser_url)
        page = browser.contexts[0].pages[0]
        await page.goto("about:blank")
        await page.set_content(page_html)
        microphone = Microphone(socket)
        background = [
            asyncio.create_task(microphone.stream()),
            asyncio.create_task(record_events(socket, folder / "events.jsonl", heard)),
        ]
        interruption = asyncio.create_task(
            interrupt(page, microphone, cue, clip, offset_s)
        )
        try:
            # A lost connection ends a background task first, and its error is the one to report.
            finished, _ = await asyncio.wait(
                [interruption, *background],
                timeout=TRIAL_TIMEOUT_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in finished:
                task.result()
            if interruption in finished:
                return interruption.result()
            else:
                raise RuntimeError(
                    "The trial timed out or the gateway closed the connection"
                )
        finally:
            for task in (interruption, *background):
                task.cancel()
            await asyncio.gather(interruption, *background, return_exceptions=True)


def summarize(rows: list[LiveStageRow]) -> list[str]:
    lines = []
    for kind, wanted in (("barge_in", False), ("backchannel", True)):
        trials = [row for row in rows if row.kind == kind]
        measured = [row for row in trials if row.error is None]
        success = sum(row.success for row in measured)
        behaved = sum(row.went_on is wanted for row in measured)
        idle = sum(row.went_on is None for row in measured)
        verb = "went on" if wanted else "stopped clicking"
        lines.append(
            f"{kind}: LiveStage score {success}/{len(measured)}, {verb} {behaved}/{len(measured)}, "
            f"{idle} never began, {len(trials) - len(measured)} errors"
        )
    return lines


async def run(arguments: argparse.Namespace) -> list[LiveStageRow]:
    interruption = load(arguments.checkout, "interruption")
    page_html = load(arguments.checkout, "action_live").PAGE
    cue = read_samples(arguments.audio / "start.wav")
    inventory = interruption.inventory()
    slots = asyncio.Semaphore(arguments.parallel)

    async def measure(name: str, number: int) -> LiveStageRow:
        kind, offset_s, clip_name, _ = inventory[name]
        row = LiveStageRow(variant=arguments.variant, run=number, trial=name, kind=kind)
        folder = arguments.out / row.variant / f"{name}-{number}"
        async with slots:
            folder.mkdir(parents=True)
            try:
                clip = read_samples(arguments.audio / clip_name)
                async with running_gateway(folder, arguments.config) as gateway:
                    trace = await trial(
                        page_html, gateway, folder, cue, clip, offset_s, row.heard
                    )
                (folder / "trace.json").write_text(json.dumps(vars(trace)))
                score = interruption.measure(vars(trace), kind, offset_s)
                row.success, row.active = score["success"], score["active"]
                row.clicked_red = score["red_ms"] is not None
                row.went_on = went_on(trace) if score["started"] else None
            except (
                RuntimeError,
                ValueError,
                OSError,
                EOFError,
                wave.Error,
                PlaywrightError,
                websockets.WebSocketException,
            ) as error:
                row.error = f"{type(error).__name__}: {error}"
        write_row(arguments.out / f"{row.variant}.jsonl", row)
        return row

    return await asyncio.gather(
        *(
            measure(name, number)
            for number in range(
                arguments.first_run, arguments.first_run + arguments.runs
            )
            for name in arguments.trial or inventory
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run"):
        command = commands.add_parser(name)
        command.add_argument("--checkout", type=Path, required=True)
        command.add_argument("--audio", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--variant", default="default")
    command.add_argument("--config", type=Path, help="gateway settings, as YAML")
    command.add_argument("--runs", type=positive, default=1)
    command.add_argument("--first-run", type=positive, default=1)
    command.add_argument("--parallel", type=positive, default=1)
    command.add_argument("--trial", nargs="+", help="names of trials, default all 84")
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.checkout, arguments.audio)
        return 0
    else:
        rows = asyncio.run(run(arguments))
    print("\n".join(summarize(rows)))
    return int(any(row.error is not None for row in rows))


if __name__ == "__main__":
    sys.exit(main())
