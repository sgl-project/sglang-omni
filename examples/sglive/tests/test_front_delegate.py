"""Tests for Realtime-Venus delegate function calls in the SGLive gateway."""

from __future__ import annotations

import asyncio
import json
import unittest
from array import array
from unittest.mock import AsyncMock, patch

import websockets
from gateway import server
from gateway.executor import Tabs


class FrontDelegateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = server.Gateway()
        await self.gateway.http.aclose()
        self.page = AsyncMock()
        self.gateway.tabs = Tabs([self.page])
        self.gateway.clients.add(AsyncMock())
        self.gateway.broadcast = AsyncMock()
        self.addAsyncCleanup(self.gateway.close_front)

    async def test_delegate_roundtrip_via_loopback_front(self) -> None:
        """A delegated task skips local ASR/router and returns function_call_output to the front."""
        received_events: list[dict] = []
        output_received = asyncio.Event()

        async def mock_front(websocket: websockets.ServerConnection) -> None:
            raw_update = await websocket.recv()
            update_event = json.loads(raw_update)
            received_events.append(update_event)
            await websocket.send(json.dumps({"type": "session.updated"}))
            await websocket.send(
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": "call-42",
                        "name": "delegate",
                        "arguments": json.dumps({"task": "Open SGLang docs"}),
                    }
                )
            )
            async for raw in websocket:
                payload = json.loads(raw)
                received_events.append(payload)
                if payload.get("type") == "conversation.item.create":
                    output_received.set()
                    break

        async with websockets.serve(mock_front, "127.0.0.1", 0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime"

            async def fake_run(executor_self: object, prompt: str) -> str:
                self.assertIn("Open SGLang docs", prompt)
                await executor_self.emit(
                    {"type": "done", "answer": "Opened SGLang docs."}
                )
                return "Opened SGLang docs."

            with (
                patch.object(server, "FRONT_WS", ws_url),
                patch.object(server, "FRONT_DELEGATE", True),
                patch.object(server.Executor, "run", fake_run),
                patch.object(
                    self.gateway,
                    "transcribe",
                    AsyncMock(side_effect=AssertionError("ASR should not run")),
                ),
            ):
                self.gateway.front_task = asyncio.create_task(self.gateway.front_loop())
                await asyncio.wait_for(output_received.wait(), timeout=5)
                await self.gateway.close_front()

        self.assertEqual(received_events[0]["type"], "session.update")
        self.assertEqual(received_events[0]["session"]["tools"], [server.DELEGATE_TOOL])
        item_events = [
            event
            for event in received_events
            if event.get("type") == "conversation.item.create"
        ]
        self.assertEqual(len(item_events), 1)
        self.assertEqual(
            item_events[0]["item"],
            {
                "type": "function_call_output",
                "call_id": "call-42",
                "output": "Opened SGLang docs.",
            },
        )

    async def test_delegate_output_is_clipped_to_limit(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.delegate_call_id = "call-long"
        long_answer = "x" * (server.DELEGATE_OUTPUT_MAX_CHARS + 250)
        await self.gateway.report_delegate_output("call-long", long_answer)

        self.gateway.front.send.assert_awaited_once()
        sent = json.loads(self.gateway.front.send.call_args.args[0])
        self.assertEqual(sent["type"], "conversation.item.create")
        self.assertEqual(sent["item"]["call_id"], "call-long")
        self.assertEqual(len(sent["item"]["output"]), server.DELEGATE_OUTPUT_MAX_CHARS)
        self.assertIsNone(self.gateway.delegate_call_id)

    async def test_malformed_or_unknown_function_call_is_ignored(self) -> None:
        for event in (
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c1",
                "name": "other",
                "arguments": '{"task":"hi"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "call_id": "",
                "name": "delegate",
                "arguments": '{"task":"hi"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c2",
                "name": "delegate",
                "arguments": "{not json",
            },
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c3",
                "name": "delegate",
                "arguments": '{"task":"   "}',
            },
        ):
            self.gateway.handle_front_function_call(event)
            self.assertIsNone(self.gateway.pending)

    async def test_stop_prevents_stale_delegate_output(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        self.gateway.front = AsyncMock()

        async def blocked_run(executor_self: object, prompt: str) -> str:
            started.set()
            await release.wait()
            await executor_self.emit({"type": "done", "answer": "Too late."})
            return "Too late."

        with patch.object(server.Executor, "run", blocked_run):
            self.gateway.start_delegated_task("call-cancel", "Click submit", 0.0)
            await asyncio.wait_for(started.wait(), timeout=5)
            await self.gateway.stop("button")
            release.set()
            await asyncio.sleep(0)

        self.assertIsNone(self.gateway.delegate_call_id)
        sent_types = [
            json.loads(call.args[0])["type"]
            for call in self.gateway.front.send.call_args_list
        ]
        self.assertIn("response.cancel", sent_types)
        self.assertNotIn("conversation.item.create", sent_types)

    async def test_on_mic_skips_local_vad_when_front_delegate_is_ready(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        loud_pcm = array("h", [2000] * 2048).tobytes()
        await self.gateway.on_mic(loud_pcm)
        self.assertEqual(self.gateway.speech, [])
        self.gateway.front.send.assert_awaited_once()
        sent = json.loads(self.gateway.front.send.call_args.args[0])
        self.assertEqual(sent["type"], "input_audio_buffer.append")

    async def test_on_mic_keeps_local_vad_for_pending_confirmation(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.pending_confirm = asyncio.get_running_loop().create_future()
        loud_pcm = array("h", [2000] * 2048).tobytes()
        await self.gateway.on_mic(loud_pcm)
        self.assertEqual(len(self.gateway.speech), 1)
        self.gateway.pending_confirm.cancel()
