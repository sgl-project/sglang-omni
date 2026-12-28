"""Measure stream ownership against a continuously changing local fixture."""

import argparse
import asyncio
import json
import resource
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from gateway.desktop.macos import DesktopPage, screenshot
from gateway.desktop.macos_input import InputMonitor
from playwright.async_api import Error as PlaywrightError


async def measure(seconds: float) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory) / "fixture.json"
        stopped = threading.Event()
        monitor = InputMonitor(lambda *_: stopped.set())
        fixture = None
        page = None
        try:
            fixture = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("qualification_fixture.py")),
                    "--scenario",
                    "stream",
                    "--state",
                    str(state),
                ]
            )
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and fixture.poll() is None:
                if state.exists():
                    if page is None:
                        page = DesktopPage(monitor, None)
                    target = page.foreground()
                    if target.pid == fixture.pid:
                        break
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError(
                    "The qualification fixture did not become foreground"
                )
            retained = deque(maxlen=8)
            changes = {"stream": 0, "one_shot": 0}
            attempts = failures = hits = misses = fallbacks = 0
            materializations = 0
            materialization_ms = 0.0
            snapshots = []
            started = time.monotonic()
            cpu_started = time.process_time()
            while time.monotonic() - started < seconds:
                if stopped.is_set():
                    raise RuntimeError("Physical input interrupted the diagnostic")
                page.leave_system_prompts()
                page.check(target)
                fence = time.monotonic()
                timings = {}
                attempts += 1
                try:
                    sample = await asyncio.to_thread(
                        screenshot,
                        target,
                        70,
                        hidden_process_id=None,
                        stream=page.screen_stream,
                        generation=page.screen_stream.generation,
                        not_before=fence,
                        deadline=fence + 2,
                        sample=True,
                        timings=timings,
                    )
                    page.check(target)
                    page.leave_system_prompts()
                    source = timings.get("capture_source")
                    if source in changes and next(
                        (
                            not sample.same_image(previous)
                            for previous_source, previous in reversed(retained)
                            if previous_source == source
                        ),
                        False,
                    ):
                        changes[source] += 1
                    retained.append((source, sample))
                except (TimeoutError, PlaywrightError):
                    failures += 1
                hits += timings.get("stream_frame_hit", 0)
                misses += timings.get("stream_miss", 0)
                fallbacks += timings.get("one_shot_count", 0)
                materializations += timings.get("materialization_count", 0)
                materialization_ms += timings.get("materialization_ms", 0)
                output = page.screen_stream.output
                with page.screen_stream.condition:
                    counts = dict(getattr(output, "status_counts", {}))
                    raw_callbacks = getattr(output, "raw_callbacks", None)
                    valid_complete = getattr(output, "valid_complete_callbacks", None)
                snapshots.append(
                    {
                        "seconds": time.monotonic() - started,
                        "statuses": counts,
                        "raw_callbacks": raw_callbacks,
                        "valid_complete_callbacks": valid_complete,
                    }
                )
                await asyncio.sleep(0.1)
            return {
                "seconds": time.monotonic() - started,
                "attempts": attempts,
                "failures": failures,
                "content_changes": sum(changes.values()),
                "stream_content_changes": changes["stream"],
                "one_shot_content_changes": changes["one_shot"],
                "stream_hits": hits,
                "stream_misses": misses,
                "one_shots": fallbacks,
                "stream_hit_rate": hits / attempts if attempts else None,
                "materializations": materializations if materializations else None,
                "materialization_ms": materialization_ms if materializations else None,
                "cpu_seconds": time.process_time() - cpu_started,
                "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "status_snapshots": snapshots,
            }
        finally:
            try:
                if page is not None:
                    await page.stop_capture()
            finally:
                monitor.stop()
                if fixture is not None:
                    fixture.terminate()
                    fixture.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-desktop", action="store_true", required=True)
    parser.add_argument("--seconds", type=float, default=30)
    options = parser.parse_args()
    if options.seconds <= 0:
        parser.error("--seconds must be positive")
    print(json.dumps(asyncio.run(measure(options.seconds)), indent=2))


if __name__ == "__main__":
    main()
