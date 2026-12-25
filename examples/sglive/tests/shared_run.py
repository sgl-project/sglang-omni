"""Run synchronized browser sessions against one shared router and vision endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from unittest.mock import patch

import httpx
from playwright.async_api import Browser, async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gateway import server
from gateway.executor import browser as executor_browser
from gateway.executor import executor
from gateway.executor import prefill as executor_prefill
from gateway.executor import requests as executor_requests
from gateway.executor.options import VIEWPORT
from gateway.executor.tabs import Tabs
from gateway.session import options, routing, speech
from gateway.session.gateway import Gateway
from patching import patched_all

PAGE = """
<style>
body { margin:0; display:grid; place-content:center; font:36px sans-serif; text-align:center }
button { width:380px; height:210px; margin:24px; font:48px sans-serif }
</style>
<h1>Choose one option</h1>
<div><button>Amber</button><button>Ocean</button></div>
<p id="status">No selection</p>
<script>
window.picks = [];
for (const button of document.querySelectorAll('button')) {
    button.onclick = () => {
        window.picks.push(button.textContent);
        const status = document.querySelector('#status');
        status.textContent = 'Selected: ' + button.textContent;
        if (window.lateChange) {
            setTimeout(() => { status.textContent += ' (saved)'; }, 260);
        }
    };
}
</script>
"""


@dataclass(frozen=True, kw_only=True)
class Result:
    session: int
    status: str
    route: str | None
    correct: bool
    clicks: int
    started: float
    total_ms: float
    first_ms: float | None
    route_ms: float | None
    requests: int
    prefills: int
    drafts_used: int


@dataclass
class ServerLoad:
    """One sampler per wave. Missing measurements are distinct from an idle server."""

    samples: int = 0
    errors: int = 0
    running_peak: int | None = None
    waiting_peak: int | None = None

    def observe(self, payload: object) -> None:
        loads = payload.get("loads") if isinstance(payload, dict) else None
        if not isinstance(loads, list) or not loads:
            raise ValueError("missing server loads")
        running = waiting = 0
        for worker in loads:
            if not isinstance(worker, dict):
                raise ValueError("missing worker load")
            active = worker.get("num_running_reqs")
            queued = worker.get("num_waiting_reqs")
            if (
                type(active) is not int
                or type(queued) is not int
                or min(active, queued) < 0
            ):
                raise ValueError("invalid request counts")
            running += active
            waiting += queued
        self.samples += 1
        self.running_peak = max(self.running_peak or 0, running)
        self.waiting_peak = max(self.waiting_peak or 0, waiting)

    async def collect(self, client: httpx.AsyncClient) -> None:
        while True:
            try:
                reply = await client.get(
                    f"{options.EXECUTOR_URL}/loads",
                    headers=executor_requests.executor_headers(),
                    timeout=executor_prefill.LOADS_TIMEOUT_S,
                )
                if reply.status_code in (401, 403, 404, 405):
                    self.errors += 1
                    return
                self.observe(reply.raise_for_status().json())
            except (httpx.HTTPError, ValueError):
                self.errors += 1
            await asyncio.sleep(0.2)


class Session(Gateway):
    """Record the gateway events for one isolated page without a WebSocket."""

    def __init__(self) -> None:
        super().__init__()
        self.terminal = "missing"
        self.route: str | None = None
        self.drafts_used = 0
        self.requests = 0
        self.http.event_hooks["request"].append(self.count_request)

    async def count_request(self, request: httpx.Request) -> None:
        if request.method == "POST":
            self.requests += 1

    async def broadcast(self, event: dict[str, object]) -> None:
        kind = event["type"]
        if kind == "task":
            self.route = str(event["route"])
        elif kind == "done":
            self.terminal = str(event.get("status", "completed"))
        elif kind in ("ignored", "error", "stopped"):
            self.terminal = str(kind)
        elif kind == "confirm_request":
            raise ValueError("the benchmark cannot approve actions")
        self.drafts_used += int(bool(event.get("drafted")))

    async def measure(self, index: int, timeout_seconds: float) -> Result:
        target = ("Amber", "Ocean")[index % 2]
        started = time.time()
        submitted = time.perf_counter()
        self.start_text(f"Click the {target} button once.", submitted)
        pending = self.pending
        assert pending is not None
        try:
            await asyncio.wait_for(pending, timeout_seconds)
        except TimeoutError:
            self.terminal = "timeout"
        except asyncio.CancelledError:
            if not pending.cancelled() or asyncio.current_task().cancelling():
                raise
            self.terminal = "cancelled"
        elapsed_ms = (time.perf_counter() - submitted) * 1000
        picks = await self.tabs.page.evaluate("window.picks || []")
        first = self.samples["speech_end_to_first_action_ms"]
        route = self.samples["route_ms"]
        prefill = self.executor.prefill if self.executor else None
        return Result(
            session=index,
            started=started,
            status=self.terminal,
            route=self.route,
            correct=self.terminal == "completed" and picks == [target],
            clicks=len(picks),
            total_ms=round(elapsed_ms, 2),
            first_ms=round(first[0], 2) if first else None,
            route_ms=round(route[0], 2) if route else None,
            requests=self.requests,
            prefills=prefill.sent if prefill else 0,
            drafts_used=self.drafts_used,
        )


async def batch(
    browser: Browser,
    sessions: int,
    timeout_seconds: float,
    late_change: bool,
    load: ServerLoad | None = None,
) -> list[Result]:
    async with AsyncExitStack() as stack:
        clients = []
        for index in range(sessions):
            context = await browser.new_context(viewport=VIEWPORT, offline=True)
            stack.push_async_callback(context.close)
            page = await context.new_page()
            await page.set_content(PAGE)
            await page.evaluate(
                """([index, change]) => {
                    document.querySelector('h1').textContent = 'Panel ' + index + ' — Choose one option';
                    window.lateChange = change;
                }""",
                [index, late_change],
            )
            client = Session()
            stack.push_async_callback(client.http.aclose)
            client.tabs = Tabs([page])
            clients.append(client)
        if load is not None:
            monitor = await stack.enter_async_context(httpx.AsyncClient())
            sampler = asyncio.create_task(load.collect(monitor))
        else:
            sampler = None
        try:
            async with asyncio.TaskGroup() as group:
                jobs = [
                    group.create_task(client.measure(index, timeout_seconds))
                    for index, client in enumerate(clients)
                ]
        finally:
            if sampler is not None:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
        return [job.result() for job in jobs]


def latency(values: list[float | None]) -> dict[str, float] | None:
    samples = sorted(value for value in values if value is not None)
    if not samples:
        return None
    return {
        "n": len(samples),
        "p50": median(samples),
        "p95": samples[math.ceil(0.95 * len(samples)) - 1],
    }


def summary(rows: list[Result]) -> dict[str, int | dict[str, float] | None]:
    return {
        "sessions": len(rows),
        "correct": sum(row.correct for row in rows),
        "route_ms": latency([row.route_ms for row in rows]),
        "first_ms": latency([row.first_ms for row in rows]),
        "total_ms": latency([row.total_ms for row in rows]),
        "requests": sum(row.requests for row in rows),
        "prefills": sum(row.prefills for row in rows),
        "drafts_used": sum(row.drafts_used for row in rows),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=options.EXECUTOR_URL)
    parser.add_argument("--model", default=options.EXECUTOR_MODEL)
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["off", "speculate", "adaptive", "draft", "both"],
        default=["off", "speculate", "draft"],
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--collect-loads",
        action="store_true",
        help="sample SGLang running and waiting requests once per wave every 200 ms",
    )
    parser.add_argument(
        "--timeout", type=float, default=180, help="seconds per session"
    )
    parser.add_argument(
        "--late-change",
        action="store_true",
        help="change the page again 260 ms after clicking",
    )
    args = parser.parse_args()
    if (
        min(*args.sessions, args.rounds) < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("sessions, rounds and timeout must be positive")
    if server.DESKTOP or speech.LISTEN_AHEAD:
        parser.error("use browser mode with LISTEN_AHEAD disabled")
    endpoint = args.base_url.rstrip("/")
    async with async_playwright() as playwright, AsyncExitStack() as stack:
        browser = await playwright.chromium.launch()
        stack.push_async_callback(browser.close)
        stack.enter_context(
            patched_all(
                "session",
                VISION_URL=endpoint,
                EXECUTOR_URL=endpoint,
                VISION_MODEL=args.model,
                EXECUTOR_MODEL=args.model,
            )
        )
        stack.enter_context(patch.object(executor, "MAX_STEPS", 3))
        for iteration in range(args.rounds):
            offset = iteration % len(args.modes)
            for count in args.sessions:
                for mode in args.modes[offset:] + args.modes[:offset]:
                    draft = mode in ("draft", "both")
                    load = ServerLoad() if args.collect_loads else None
                    with (
                        patch.object(
                            routing,
                            "SPECULATE",
                            mode in ("speculate", "adaptive", "both"),
                        ),
                        patch.object(
                            routing, "ADAPTIVE_SPECULATION", mode == "adaptive"
                        ),
                        patch.object(executor_browser, "DRAFT_STEPS", draft),
                    ):
                        rows = await batch(
                            browser, count, args.timeout, args.late_change, load
                        )
                    result = {
                        "mode": mode,
                        "iteration": iteration,
                        "late_change": args.late_change,
                        "load": asdict(load) if load is not None else None,
                        "started": min(row.started for row in rows),
                        "ended": max(row.started + row.total_ms / 1000 for row in rows),
                        "summary": summary(rows),
                        "rows": [asdict(row) for row in rows],
                    }
                    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
