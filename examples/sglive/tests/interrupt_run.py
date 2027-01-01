"""Play a single spoken stop or aside while the browser checks ten boxes."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from gateway.config import settings
from gateway.executor.executor import Executor
from gateway.executor.options import VIEWPORT
from gateway.executor.tabs import Tabs
from gateway.session import options, routing
from gateway.session.gateway import Gateway
from gateway.session.speech import MIC_RATE, VAD_SILENCE_S
from patching import patched_all
from playwright.async_api import Page, async_playwright
from pydantic import JsonValue

BOXES = 10
FRAME_SAMPLES = 2048  # The web client sends one 128 ms packet at a time.
FRAME_SECONDS = FRAME_SAMPLES / MIC_RATE
SILENCE = bytes(2 * FRAME_SAMPLES)
WATCH_SECONDS = 1
TIMEOUT_SECONDS = 90
# Chromium coarsens performance.now() on a non-isolated page.
CLOCK_RESOLUTION_MS = 0.1
CLOCK_READS = 5
PAGE = """
<style>
body { font: 28px sans-serif; margin: 32px auto; width: 420px }
label { display: flex; align-items: center; gap: 20px; height: 68px }
input { width: 40px; height: 40px }
</style>
<script>
const changes = [];
document.addEventListener('change', () => {
    const checked = document.querySelectorAll(':checked').length;
    changes.push([performance.now(), checked]);
    if (checked === window.trigger) window.ready();
});
</script>
""" + "".join(
    f"<label><input type=checkbox>Item {number}</label>"
    for number in range(1, BOXES + 1)
)


@dataclass(frozen=True)
class Event:
    """A gateway event or a browser observation on the same monotonic clock."""

    ms: float
    kind: str
    detail: str = ""


def report(events: list[Event], clock_error_ms: float) -> dict[str, JsonValue]:
    """Count executor calls and checkbox changes separately on either side of a stop."""
    ordered = sorted(events, key=lambda event: event.ms)
    starts = [event for event in ordered if event.kind == "speech_started"]
    origin_ms = starts[0].ms if starts else ordered[0].ms
    changes = [event for event in ordered if event.kind == "change"]
    executions_ms = [event.ms for event in ordered if event.kind == "execute"]

    def checked_at(at_ms: float) -> int | None:
        checked = 0
        for change in changes:
            if abs(change.ms - at_ms) <= clock_error_ms:
                return None
            elif change.ms > at_ms:
                break
            else:
                checked = int(change.detail)
        return checked

    checked = checked_at(origin_ms) if starts else None
    eligible = (
        len(starts) == 1
        and starts[0].detail == "active"
        and checked is not None
        and 0 < checked < BOXES
    )

    def counts(start_ms: float, end_ms: float) -> dict[str, int | None]:
        return {
            "executions": sum(start_ms <= at_ms < end_ms for at_ms in executions_ms),
            "changes": (
                None
                if checked_at(start_ms) is None or checked_at(end_ms) is None
                else sum(start_ms <= change.ms < end_ms for change in changes)
            ),
        }

    def first(*kinds: str) -> Event | None:
        return next(
            (
                event
                for event in ordered
                if event.ms >= origin_ms and event.kind in kinds
            ),
            None,
        )

    result: dict[str, JsonValue] = {
        "before_first_asr_request": None,
        "waiting_for_first_asr_return": None,
        "after_first_asr_return": None,
        "eligible": eligible,
        "checked_at_onset": checked,
        "verdict": None,
        "checked_at_decision": None,
        "speech_to_stop_ms": None,
        "stop_to_stopped_ms": None,
        "pending": None,
        "stopping": None,
        "after_stop": None,
        "clock_error_ms": clock_error_ms,
        "events": [
            [round(event.ms - origin_ms, 2), event.kind, event.detail]
            for event in ordered
        ],
    }
    decision = first("stop", "ignored", "done", "declined", "error")
    if not eligible or decision is None:
        return result
    elif decision.kind == "ignored" and not decision.detail:
        result["verdict"] = "ignored"
    elif decision.kind == "stop" and decision.detail == "voice":
        result["verdict"] = "stop"
        result["speech_to_stop_ms"] = round(decision.ms - origin_ms, 2)
        stopped = first("stopped")
        if stopped and stopped.ms >= decision.ms and stopped.detail == "voice":
            result["stop_to_stopped_ms"] = round(stopped.ms - decision.ms, 2)
            result["stopping"] = counts(decision.ms, stopped.ms)
            result["after_stop"] = (
                None if first("timeout") else counts(stopped.ms, math.inf)
            )
        else:
            pass
    else:
        return result
    result["pending"] = counts(origin_ms, decision.ms)
    result["checked_at_decision"] = checked_at(decision.ms)
    # A partial and a full request can overlap. The first reply need not be to the first request.
    request = first("asr_request")
    returned = first("asr_returned")
    if request and request.ms < decision.ms:
        result["before_first_asr_request"] = counts(origin_ms, request.ms)
        if returned and request.ms <= returned.ms <= decision.ms:
            result["waiting_for_first_asr_return"] = counts(request.ms, returned.ms)
            result["after_first_asr_return"] = counts(returned.ms, decision.ms)
        else:
            pass
    else:
        pass
    return result


def now_ms() -> float:
    return time.monotonic() * 1000


class Trial(Gateway):
    """Observe the decision before the gateway cancels the executor and reports the stop."""

    def __init__(
        self, ready: asyncio.Event, *, asr_delay_ms: int = 0, click_delay_ms: int = 0
    ) -> None:
        super().__init__()
        # Note (JerroldH): the gateway only passes speech to a running task while a client is connected.
        self.clients.add(AsyncMock())
        self.ready = ready
        self.asr_delay_ms = asr_delay_ms
        self.click_delay_ms = click_delay_ms
        self.events: list[Event] = []
        self.observer = self.observe
        if asr_delay_ms:
            self.http.event_hooks["response"].append(self.delay_asr)
        else:
            pass

    async def delay_asr(self, response: httpx.Response) -> None:
        if response.is_success and response.request.url.path.endswith(
            "/audio/transcriptions"
        ):
            await response.aread()
            await asyncio.sleep(self.asr_delay_ms / 1000)
        else:
            pass

    async def on_executor_event(self, event: dict[str, JsonValue]) -> None:
        await super().on_executor_event(event)
        action = event.get("action")
        # Wait before the executor's final permission check so a stop can still prevent the click.
        if (
            self.click_delay_ms
            and self.ready.is_set()
            and event["type"] == "action_started"
            and isinstance(action, dict)
            and action["action"] == "click"
        ):
            await asyncio.sleep(self.click_delay_ms / 1000)
        else:
            pass

    def observe(self, event: dict[str, object]) -> None:
        kind = str(event["type"])
        if kind == "model_call" and event["kind"] in ("asr", "partial_asr"):
            sent_ns, ended_ns = event["sent_monotonic_ns"], event["ended_monotonic_ns"]
            assert isinstance(sent_ns, int) and isinstance(ended_ns, int)
            # The gateway emits model_call at the end, even if the request was cancelled.
            detail = str(event["kind"])
            self.events.append(Event(sent_ns / 1_000_000, "asr_request", detail))
            self.events.append(
                Event(ended_ns / 1_000_000, f"asr_{event['outcome']}", detail)
            )
            return
        elif kind == "speech_started":
            active = self.locked_task() is not None and self.task_request == "boxes"
            detail = "active" if active else "idle"
        elif kind in ("action_started", "action"):
            action = event["action"]
            if not isinstance(action, dict) or action["action"] == "wait":
                return
            else:
                detail = str(action["action"])
        elif kind == "user_text":
            kind = "partial_text" if event.get("partial") else kind
            detail = str(event["text"])
        elif kind in (
            "task",
            "ignored",
            "speech_stopped",
            "stopped",
            "done",
            "error",
            "declined",
            "confirm_request",
        ):
            detail = str(
                event.get("reason") or event.get("status") or event.get("route") or ""
            )
        else:
            return
        at_ms = now_ms()
        self.events.append(Event(at_ms, kind, detail))
        if kind == "done" and event.get("answer"):
            self.events.append(Event(at_ms, "done_answer", str(event["answer"])))
        else:
            pass

    async def stop(
        self, reason: str, since: float | None = None, *, typed_stop: str | None = None
    ) -> None:
        self.events.append(Event(now_ms(), "stop", reason))
        await super().stop(reason, since, typed_stop=typed_stop)

    async def play(self, audio: bytes) -> None:
        """Keep sending silence before and after the clip so the gateway sees a continuous stream."""
        self.start_text(
            f"Check all {BOXES} boxes from top to bottom.",
            time.perf_counter(),
            request_id="boxes",
        )
        original = self.pending
        assert original is not None
        while not self.ready.is_set():
            if original.done():
                return
            else:
                await self.on_mic(SILENCE)
                await asyncio.sleep(FRAME_SECONDS)
        self.events.append(Event(now_ms(), "play"))
        for start_byte in range(0, len(audio), len(SILENCE)):
            await self.on_mic(
                audio[start_byte : start_byte + len(SILENCE)].ljust(len(SILENCE), b"\0")
            )
            await asyncio.sleep(FRAME_SECONDS)
        for _ in range(math.ceil(VAD_SILENCE_S / FRAME_SECONDS)):
            await self.on_mic(SILENCE)
            await asyncio.sleep(FRAME_SECONDS)
        while self.running_stop or any(
            task and not task.done() for task in (self.task, self.pending)
        ):
            await self.on_mic(SILENCE)
            await asyncio.sleep(FRAME_SECONDS)
        await asyncio.sleep(WATCH_SECONDS)


async def measure(
    page: Page,
    audio: bytes,
    after: int,
    *,
    asr_delay_ms: int = 0,
    click_delay_ms: int = 0,
) -> dict[str, JsonValue]:
    await page.set_content(PAGE)
    ready = asyncio.Event()
    await page.expose_function("ready", ready.set)
    await page.evaluate("after => window.trigger = after", after)
    # Use the shortest round trip to bound the page clock offset without pausing a live action.
    samples: list[tuple[float, float]] = []
    for _ in range(CLOCK_READS):
        before_ms = now_ms()
        browser_ms = await page.evaluate("performance.now()")
        after_ms = now_ms()
        samples.append((after_ms - before_ms, (before_ms + after_ms) / 2 - browser_ms))
    round_trip_ms, offset_ms = min(samples)

    trial = Trial(ready, asr_delay_ms=asr_delay_ms, click_delay_ms=click_delay_ms)

    class MeasuredExecutor(Executor):
        async def execute(self, action: dict[str, JsonValue]) -> None:
            if action["action"] != "wait":
                trial.events.append(Event(now_ms(), "execute", str(action["action"])))
            else:
                pass
            return await super().execute(action)

    trial.tabs = Tabs([page])
    try:
        with patch.object(routing, "Executor", MeasuredExecutor):
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    await trial.play(audio)
            except TimeoutError:
                trial.events.append(Event(now_ms(), "timeout"))
        observations, checked_items = await page.evaluate(
            """[changes, [...document.querySelectorAll('input')].flatMap(
                (box, i) => box.checked ? [i + 1] : []
            )]"""
        )
        for stamp_ms, checked in observations:
            trial.events.append(Event(stamp_ms + offset_ms, "change", str(checked)))
        trial.events.append(Event(now_ms(), "end"))
        clock_error_ms = (
            math.ceil((round_trip_ms / 2 + CLOCK_RESOLUTION_MS) * 100) / 100
        )
        return {
            "checked_at_end": len(checked_items),
            "checked_items_at_end": checked_items,
            "asr_delay_ms": asr_delay_ms,
            "click_delay_ms": click_delay_ms,
            **report(trial.events, clock_error_ms),
        }
    finally:
        await trial.stop("shutdown")
        await trial.http.aclose()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "clip", type=Path, help="one utterance in a 16 kHz mono PCM16 WAV"
    )
    parser.add_argument(
        "--after",
        type=int,
        default=4,
        choices=range(1, BOXES),
        help="play when this many boxes are checked (default: 4)",
    )
    parser.add_argument(
        "--asr-delay-ms",
        type=int,
        default=0,
        help="hold each ASR response for this many milliseconds",
    )
    parser.add_argument(
        "--click-delay-ms",
        type=int,
        default=0,
        help="delay each click after the trigger by this many milliseconds",
    )
    parser.add_argument(
        "--no-speech-in-steps",
        action="store_true",
        help="use the separate router for speech during the task",
    )
    parser.add_argument("--base-url", default=options.EXECUTOR_URL)
    parser.add_argument("--model", default=options.EXECUTOR_MODEL)
    parser.add_argument("--asr-url", default=options.ASR_URL)
    parser.add_argument("--asr-model", default=options.ASR_MODEL)
    arguments = parser.parse_args()
    if min(arguments.asr_delay_ms, arguments.click_delay_ms) < 0:
        parser.error("delays must be nonnegative")
    else:
        pass
    with wave.open(str(arguments.clip), "rb") as recording:
        if recording.getparams()[:3] != (1, 2, MIC_RATE) or not recording.getnframes():
            parser.error(f"expected a nonempty {MIC_RATE} Hz mono PCM16 WAV")
        else:
            audio = recording.readframes(recording.getnframes())

    endpoint = arguments.base_url.rstrip("/")
    replay_settings = (
        settings.model_copy(update={"speech_in_steps": False})
        if arguments.no_speech_in_steps
        else settings
    )
    with patched_all(
        "session",
        settings=replay_settings,
        EXECUTOR_URL=endpoint,
        DECISION_URL=endpoint,
        VISION_URL=endpoint,
        EXECUTOR_MODEL=arguments.model,
        DECISION_MODEL=arguments.model,
        VISION_MODEL=arguments.model,
        ASR_URL=arguments.asr_url.rstrip("/"),
        ASR_MODEL=arguments.asr_model,
    ):
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page(viewport=VIEWPORT, offline=True)
                result = await measure(
                    page,
                    audio,
                    arguments.after,
                    asr_delay_ms=arguments.asr_delay_ms,
                    click_delay_ms=arguments.click_delay_ms,
                )
                row = {
                    "clip": arguments.clip.name,
                    "after": arguments.after,
                    "speech_in_steps": replay_settings.speech_in_steps,
                    **result,
                }
                print(json.dumps(row))
            finally:
                await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
