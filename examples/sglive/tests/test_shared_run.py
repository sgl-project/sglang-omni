"""Offline checks for synchronized browser work and outcome accounting."""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import shared_run
from gateway.executor import executor, tabs
from gateway.session import gateway, routing


class SharedRunTest(unittest.IsolatedAsyncioTestCase):
    def test_peak_is_the_largest_simultaneous_worker_sum(self) -> None:
        load = shared_run.ServerLoad()
        for running, waiting in [((4, 1), (0, 0)), ((0, 3), (2, 1))]:
            load.observe(
                {
                    "loads": [
                        {"num_running_reqs": active, "num_waiting_reqs": queued}
                        for active, queued in zip(running, waiting, strict=True)
                    ]
                }
            )
        self.assertEqual(
            (load.samples, load.running_peak, load.waiting_peak), (2, 5, 3)
        )
        with self.assertRaises(ValueError):
            load.observe({"loads": [{"num_running_reqs": 12}]})
        self.assertEqual(load.samples, 2)

    async def test_unsupported_load_endpoint_is_not_reported_as_idle(self) -> None:
        load = shared_run.ServerLoad()
        transport = httpx.MockTransport(lambda request: httpx.Response(404))
        async with httpx.AsyncClient(transport=transport) as client:
            await asyncio.wait_for(load.collect(client), 2)
        self.assertEqual((load.samples, load.errors), (0, 1))
        self.assertIsNone(load.running_peak)
        self.assertIsNone(load.waiting_peak)

    async def test_simultaneous_requests_and_independent_verdicts(self) -> None:
        ready = asyncio.Barrier(3)
        contexts = []
        polling = asyncio.Event()
        stopped = asyncio.Event()
        polls = []

        async def new_context(*, viewport: dict[str, int], offline: bool) -> AsyncMock:
            self.assertTrue(offline)
            context = AsyncMock()
            page = context.new_page.return_value
            picks = [["Amber"], ["Ocean", "Ocean"], ["Ocean"]][len(contexts)]
            page.evaluate.side_effect = [None, picks]
            contexts.append(context)
            return context

        async def route(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                polls.append(request.url.path)
                polling.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            await polling.wait()
            await ready.wait()
            call = {
                "id": "1",
                "type": "function",
                "function": {"name": "look", "arguments": "{}"},
            }
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"tool_calls": [call]}}
                    ]
                },
            )

        async def finish(agent: executor.Executor, task: str) -> None:
            await agent.emit({"type": "done", "status": "completed", "answer": "ok"})

        browser = MagicMock()
        browser.new_context = new_context
        client = httpx.AsyncClient

        def fake_client(**kwargs: object) -> httpx.AsyncClient:
            return client(transport=httpx.MockTransport(route))

        with (
            patch.object(routing, "SPECULATE", False),
            patch.object(executor.Executor, "run", finish),
            patch.object(httpx, "AsyncClient", fake_client),
            patch.object(gateway, "ModelClient", fake_client),
        ):
            rows = await shared_run.batch(browser, 3, 3, False, shared_run.ServerLoad())
        self.assertEqual(polls, ["/v1/loads"])
        self.assertTrue(stopped.is_set())
        self.assertEqual([row.correct for row in rows], [True, False, False])
        self.assertEqual([row.clicks for row in rows], [1, 2, 1])
        self.assertEqual([row.route for row in rows], ["look"] * 3)
        result = shared_run.summary(rows)
        self.assertEqual(result["requests"], 3)
        self.assertEqual(result["correct"], 1)
        self.assertIsNone(result["first_ms"])
        for context in contexts:
            context.close.assert_awaited_once()

    async def test_timeout_does_not_count_a_click_as_success(self) -> None:
        session = shared_run.Session()
        self.addAsyncCleanup(session.http.aclose)
        page = AsyncMock()
        page.evaluate.return_value = ["Amber"]
        session.tabs = tabs.Tabs([page])
        row = await session.measure(0, 0)
        self.assertEqual(row.status, "timeout")
        self.assertFalse(row.correct)
        self.assertIsNone(row.first_ms)
        self.assertTrue(session.pending.done())

    def test_percentiles_exclude_missing_events(self) -> None:
        values = [None, *range(20, 0, -1)]
        self.assertEqual(shared_run.latency(values), {"n": 20, "p50": 10.5, "p95": 19})
