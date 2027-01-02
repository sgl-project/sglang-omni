"""Run SkyBench's form tasks with the gateway, scored by SkyBench. Nothing is submitted."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import websockets
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

sys.path[0] = str(Path(__file__).resolve().parent.parent)

from external.gateway_process import (  # noqa: E402
    GatewayAddress,
    Row,
    positive,
    running_gateway,
    write_row,
)

# The seeds of SkyBench's own published runs.
PUBLISHED_SEEDS = {
    "job-application": (101, 102, 103, 104, 105),
    "jump-desk": (201, 202, 203, 204, 205),
    "planted-line": (301,),
}
# The task page asks four times a second whether the clock runs, and shows only a cover until then.
UNCOVER_SECONDS = 0.6
PAGE_TIMEOUT_SECONDS = 30
# A draft saved by the last action may still be on its way when the gateway is done.
SAVE_SECONDS = 1.5
# SkyBench waits for the time limit after exit code 0, and ends the attempt after any other.
ENDED_WITHOUT_SAVING = 3
REQUEST_ID = "skybench"
NO_ANSWER = "I have nothing to add. Do what the task says."
STOP_TIMEOUT_SECONDS = 10


@dataclass(kw_only=True)
class SkyBenchRow(Row):
    challenge: str
    seed: int
    passed: bool = False
    outcome: str | None = None
    seconds: float | None = None
    right_field_count: int = 0
    wrong_fields: list[str] = field(default_factory=list)
    confirmation_count: int = 0


async def drive(websocket_url: str, events_path: Path, prompt: str) -> int:
    """The agent command SkyBench starts with its clock. Leaves an error in the log if the gateway hangs up."""
    await asyncio.sleep(UNCOVER_SECONDS)
    with events_path.open("w", encoding="utf-8", buffering=1) as log:
        try:
            await converse(websocket_url, log, prompt)
        except (OSError, websockets.WebSocketException) as error:
            message = f"connection lost: {type(error).__name__}: {error}"
            event = {"type": "error", "message": message, "request": REQUEST_ID}
            log.write(f"{json.dumps(event)}\n")
    return ENDED_WITHOUT_SAVING


async def converse(websocket_url: str, log: TextIO, prompt: str) -> None:
    """Types the task, approves what it asks to confirm and has no answer to its questions."""
    async with websockets.connect(websocket_url, max_size=None, proxy=None) as socket:
        request = {"type": "text", "text": prompt, "id": REQUEST_ID}
        await socket.send(json.dumps(request))
        while True:
            event = json.loads(await socket.recv())
            if event["type"] == "frame":
                continue
            else:
                log.write(f"{json.dumps(event, ensure_ascii=False)}\n")
            if event.get("request") != REQUEST_ID:
                continue
            elif event["type"] == "ended":
                await asyncio.sleep(SAVE_SECONDS)
                return
            elif event["type"] == "confirm_request":
                answer = {"type": "confirm", "id": event["id"], "ok": True}
                await socket.send(json.dumps(answer))
            elif event.get("kind") == "question":
                answer = {
                    "type": "question_response",
                    "id": event["id"],
                    "text": NO_ANSWER,
                }
                await socket.send(json.dumps(answer))
            else:
                pass


async def page_url(output: asyncio.StreamReader) -> str:
    async for line in output:
        label, _, url = line.decode().strip().partition(" ")
        if label == "Page:":
            return url
        else:
            pass
    raise RuntimeError("SkyBench ended before it served the task page")


async def attempt(
    checkout: Path, folder: Path, gateway: GatewayAddress, row: SkyBenchRow
) -> None:
    """One SkyBench attempt in the gateway's own tab. Fills in the row from SkyBench's result file."""
    events_path = folder / "events.jsonl"
    agent = [sys.executable, str(Path(__file__).resolve()), "drive"]
    agent += [gateway.websocket_url, str(events_path)]
    process = await asyncio.create_subprocess_exec(
        *(sys.executable, "-u", str(checkout / "skybench.py"), "run", "--no-open"),
        *("--challenge", row.challenge, "--seed", str(row.seed)),
        *("--agent", "sglive", "--agent-version", row.variant, "--model", "default"),
        *("--out", str(folder), "--cmd", f"{shlex.join(agent)} {{prompt}}"),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        url = await asyncio.wait_for(page_url(process.stdout), PAGE_TIMEOUT_SECONDS)
        async with async_playwright() as playwright:
            browser = await playwright.chromium.connect_over_cdp(gateway.browser_url)
            page = browser.contexts[0].pages[0]
            await page.goto(url)
            left = asyncio.Event()
            page.on(
                "framenavigated",
                # A reload stays on the form.
                lambda _: left.set() if page.url.partition("#")[0] != url else None,
            )
            page.context.on("page", lambda _: left.set())
            started = time.monotonic()
            ending = asyncio.create_task(process.communicate())
            leaving = asyncio.create_task(left.wait())
            await asyncio.wait([ending, leaving], return_when=asyncio.FIRST_COMPLETED)
            if ending.done():
                leaving.cancel()
            else:
                # Approvals are for the form alone, so the attempt is over and has failed.
                ending.cancel()
                row.outcome = "left_page"
                row.seconds = round(time.monotonic() - started, 2)
                row.confirmation_count = count(
                    own_events(events_path), "confirm_request"
                )
                return
    finally:
        if process.returncode is None:
            # The driver is a child of SkyBench and holds its output open, so both have to end.
            os.killpg(process.pid, signal.SIGKILL)
            await asyncio.wait_for(process.wait(), STOP_TIMEOUT_SECONDS)
        else:
            pass
    results = list(folder.glob("sglive-*.json"))
    if len(results) != 1:
        raise RuntimeError(f"Expected one SkyBench result in {folder}")
    else:
        fill(row, results[0], events_path)


def own_events(events_path: Path) -> list[dict[str, object]]:
    """What the gateway sent about the task, without the events of its voice front."""
    with events_path.open(encoding="utf-8") as log:
        events = [json.loads(line) for line in log]
    return [event for event in events if event.get("request") == REQUEST_ID]


def count(events: list[dict[str, object]], kind: str) -> int:
    return sum(event["type"] == kind for event in events)


def fill(row: SkyBenchRow, result_path: Path, events_path: Path) -> None:
    events = own_events(events_path)
    errors = [event["message"] for event in events if event["type"] == "error"]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if errors:
        raise RuntimeError(errors[0])
    elif result["outcome"] == "agent_ended" and not count(events, "ended"):
        raise RuntimeError("The driver ended before the gateway did")
    else:
        pass
    row.passed = result["passed"]
    row.outcome = result["outcome"]
    row.seconds = result["seconds"]
    row.wrong_fields = [name for name, right in result["checks"].items() if not right]
    row.right_field_count = len(result["checks"]) - len(row.wrong_fields)
    row.confirmation_count = count(events, "confirm_request")


def summarize(rows: list[SkyBenchRow]) -> list[str]:
    """One line per challenge, over the attempts that measured something. A failed form counts with its time."""
    lines = []
    for challenge in PUBLISHED_SEEDS:
        attempts = [row for row in rows if row.challenge == challenge]
        measured = [row for row in attempts if row.error is None]
        errors = len(attempts) - len(measured)
        if measured:
            median = statistics.median(row.seconds for row in measured)
            passed = sum(row.passed for row in measured)
            lines.append(
                f"{challenge}: {passed}/{len(measured)} passed, median {median:.1f} s, {errors} errors"
            )
        elif errors:
            lines.append(f"{challenge}: nothing measured, {errors} errors")
        else:
            pass
    return lines


async def run(arguments: argparse.Namespace) -> list[SkyBenchRow]:
    slots = asyncio.Semaphore(arguments.parallel)

    async def measure(row: SkyBenchRow) -> SkyBenchRow:
        folder = arguments.out / row.variant / f"{row.challenge}-{row.seed}-{row.run}"
        async with slots:
            folder.mkdir(parents=True)
            try:
                async with running_gateway(folder, arguments.config) as gateway:
                    await attempt(arguments.checkout, folder, gateway, row)
            except (RuntimeError, TimeoutError, OSError, PlaywrightError) as error:
                row.error = f"{type(error).__name__}: {error}"
        write_row(arguments.out / f"{row.variant}.jsonl", row)
        return row

    return await asyncio.gather(
        *(
            measure(
                SkyBenchRow(
                    variant=arguments.variant, run=number, challenge=name, seed=seed
                )
            )
            for number in range(
                arguments.first_run, arguments.first_run + arguments.runs
            )
            for name in arguments.challenge
            for seed in PUBLISHED_SEEDS[name]
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    driver = commands.add_parser("drive", help="started by SkyBench, not by hand")
    driver.add_argument("websocket_url")
    driver.add_argument("events_path", type=Path)
    driver.add_argument("prompt")
    runner = commands.add_parser("run")
    runner.add_argument("--checkout", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--variant", default="default")
    runner.add_argument("--config", type=Path, help="gateway settings, as YAML")
    runner.add_argument("--runs", type=positive, default=1)
    runner.add_argument("--first-run", type=positive, default=1)
    runner.add_argument("--parallel", type=positive, default=2)
    runner.add_argument(
        "--challenge",
        nargs="+",
        choices=PUBLISHED_SEEDS,
        default=list(PUBLISHED_SEEDS),
    )
    arguments = parser.parse_args()
    if arguments.command == "drive":
        return asyncio.run(
            drive(arguments.websocket_url, arguments.events_path, arguments.prompt)
        )
    else:
        started = time.monotonic()
        rows = asyncio.run(run(arguments))
    print("\n".join(summarize(rows)))
    print(f"{len(rows)} attempts in {time.monotonic() - started:.0f} s")
    return int(any(row.error is not None for row in rows))


if __name__ == "__main__":
    sys.exit(main())
