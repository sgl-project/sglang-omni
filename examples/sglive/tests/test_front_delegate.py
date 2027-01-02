"""Tests for Realtime-Venus delegate function calls in the SGLive gateway."""

from __future__ import annotations

import asyncio
import json
import os
import time
import unittest
from array import array
from unittest.mock import AsyncMock, patch

import websockets
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session import front as session_front
from gateway.session import routing
from gateway.session.gateway import Gateway
from patching import patched


class FrontDelegateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.gateway = Gateway()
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
                patched("session", "FRONT_WS", ws_url),
                patched("session", "FRONT_DELEGATE", True),
                patch.object(Executor, "run", fake_run),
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
        self.assertEqual(
            received_events[0]["session"]["tools"], [session_front.DELEGATE_TOOL]
        )
        self.assertNotIn("instructions", received_events[0]["session"])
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
        long_answer = "x" * (session_front.DELEGATE_OUTPUT_MAX_CHARS + 250)
        await self.gateway.report_delegate_output("call-long", long_answer)

        self.gateway.front.send.assert_awaited_once()
        sent = json.loads(self.gateway.front.send.call_args.args[0])
        self.assertEqual(sent["type"], "conversation.item.create")
        self.assertEqual(sent["item"]["call_id"], "call-long")
        self.assertEqual(
            len(sent["item"]["output"]), session_front.DELEGATE_OUTPUT_MAX_CHARS
        )
        self.assertIsNone(self.gateway.delegate_call_id)

    async def test_malformed_or_unknown_function_call_is_ignored(self) -> None:
        self.gateway.front_delegate_ready = True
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

    async def test_delegate_ignored_when_front_delegate_not_ready(self) -> None:
        self.gateway.front_delegate_ready = False
        self.gateway.handle_front_function_call(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c-disabled",
                "name": "delegate",
                "arguments": '{"task":"Open settings"}',
            }
        )
        self.assertIsNone(self.gateway.pending)

    async def test_stop_reports_outcome_and_prevents_stale_delegate_output(
        self,
    ) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True

        async def blocked_run(executor_self: object, prompt: str) -> str:
            started.set()
            await release.wait()
            await executor_self.emit({"type": "done", "answer": "Too late."})
            return "Too late."

        with patch.object(Executor, "run", blocked_run):
            self.gateway.start_delegated_task("call-cancel", "Click submit", 0.0)
            await asyncio.wait_for(started.wait(), timeout=5)
            await self.gateway.stop("button")
            release.set()
            await asyncio.sleep(0)

        self.assertIsNone(self.gateway.delegate_call_id)
        sent_events = [
            json.loads(call.args[0]) for call in self.gateway.front.send.call_args_list
        ]
        sent_types = [ev["type"] for ev in sent_events]
        self.assertIn("response.cancel", sent_types)
        outputs = [
            ev["item"] for ev in sent_events if ev["type"] == "conversation.item.create"
        ]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["call_id"], "call-cancel")
        self.assertIn("stopped", outputs[0]["output"].lower())
        self.assertNotIn("Too late.", outputs[0]["output"])

    async def test_superseded_declined_and_step_cap_report_outcomes(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True

        # 1. Step cap / no-done exit reports an outcome.
        async def step_cap_run(executor_self: object, prompt: str) -> None:
            return None

        with patch.object(Executor, "run", step_cap_run):
            self.gateway.start_delegated_task("call-cap", "Scroll page", 0.0)
            await self.gateway.pending

        # 2. Declined confirmation reports an outcome.
        async def declined_run(executor_self: object, prompt: str) -> None:
            confirm_task = asyncio.create_task(
                self.gateway.ask_confirm({"action": "click", "target": "Delete"})
            )
            await asyncio.sleep(0)
            self.gateway.pending_confirm.set_result(False)
            await confirm_task
            return None

        with patch.object(Executor, "run", declined_run):
            self.gateway.start_delegated_task("call-decline", "Delete file", 0.0)
            await self.gateway.pending

        # 3. Superseded task reports an outcome for the first call and the second.
        first_started = asyncio.Event()
        first_gate = asyncio.Event()

        async def slow_then_fast(executor_self: object, prompt: str) -> None:
            if 'asks: "First task"' in prompt:
                first_started.set()
                await first_gate.wait()
            else:
                await executor_self.emit({"type": "done", "answer": "Second done."})
            return None

        with patch.object(Executor, "run", slow_then_fast):
            self.gateway.start_delegated_task("call-first", "First task", 0.0)
            await asyncio.wait_for(first_started.wait(), timeout=5)
            self.gateway.start_delegated_task("call-second", "Second task", 0.0)
            await self.gateway.pending

        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-cap", by_id)
        self.assertIn("declined", by_id["call-decline"].lower())
        self.assertIn("superseded", by_id["call-first"].lower())
        self.assertEqual(by_id["call-second"], "Second done.")

    async def test_on_mic_skips_idle_asr_but_holds_and_catches_stop_during_task(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        # Idle: local VAD runs without invoking ASR or router.
        with (
            patch.object(
                self.gateway,
                "transcribe",
                AsyncMock(side_effect=AssertionError("idle ASR should not run")),
            ),
            patch.object(
                routing,
                "route_request",
                AsyncMock(side_effect=AssertionError("router should not run")),
            ),
        ):
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0)
            self.assertEqual(self.gateway.speech, [])

        # Active task: speech immediately holds executor, and spoken stop cancels task.
        started = asyncio.Event()
        gate = asyncio.Event()

        async def blocked_run(executor_self: object, prompt: str) -> None:
            started.set()
            await gate.wait()
            return None

        with (
            patch.object(Executor, "run", blocked_run),
            patch.object(self.gateway, "transcribe", AsyncMock(return_value="停")),
            patch.object(
                routing,
                "route_request",
                AsyncMock(side_effect=AssertionError("router should not run")),
            ),
        ):
            self.gateway.start_delegated_task("call-run", "Run long task", 0.0)
            await asyncio.wait_for(started.wait(), timeout=5)
            self.assertTrue(self.gateway.executor.may_act.is_set())

            await self.gateway.on_mic(loud_pcm)
            self.assertFalse(self.gateway.executor.may_act.is_set())
            for _ in range(4):
                await self.gateway.on_mic(silent_pcm)
            if self.gateway.pending:
                await self.gateway.pending
            self.assertIsNone(self.gateway.task)

    async def test_on_mic_keeps_local_vad_for_pending_confirmation(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.pending_confirm = asyncio.get_running_loop().create_future()
        loud_pcm = array("h", [2000] * 2048).tobytes()
        await self.gateway.on_mic(loud_pcm)
        self.assertEqual(len(self.gateway.speech), 1)
        self.gateway.pending_confirm.cancel()

    async def test_front_disconnect_clears_delegate_call_id(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front.send = AsyncMock(side_effect=RuntimeError("dropped"))
        self.gateway.front_delegate_ready = True
        self.gateway.delegate_call_id = "call-stale"
        await self.gateway.front_send({"type": "ping"})
        self.assertIsNone(self.gateway.front)
        self.assertFalse(self.gateway.front_delegate_ready)
        self.assertIsNone(self.gateway.delegate_call_id)

    async def test_late_send_failure_keeps_the_reconnected_front(self) -> None:
        """A write on the old socket could disconnect a replacement and lose its task result."""
        replacement = AsyncMock()

        async def reconnect(message: str) -> None:
            self.gateway.front = replacement
            self.gateway.delegate_call_id = "new-call"
            raise OSError("old connection closed")

        self.gateway.front = AsyncMock()
        self.gateway.front.send.side_effect = reconnect
        await self.gateway.front_send({"type": "ping"})
        await self.gateway.report_delegate_output("new-call", "Done.")
        replacement.send.assert_awaited_once()
        self.assertEqual(
            json.loads(replacement.send.await_args.args[0])["item"]["call_id"],
            "new-call",
        )
        self.gateway.broadcast.assert_not_awaited()

    async def test_typed_text_still_routes_when_front_delegate_is_ready(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        ran_prompts: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            ran_prompts.append(prompt)
            return None

        with (
            patch.object(
                routing,
                "route_request",
                AsyncMock(return_value={"action": "look"}),
            ) as mock_route,
            patch.object(Executor, "run", fake_run),
        ):
            self.gateway.start_text("Open settings page", 0.0)
            await self.gateway.pending

        mock_route.assert_awaited_once()
        self.assertEqual(len(ran_prompts), 1)
        self.assertIn("Open settings page", ran_prompts[0])

    async def test_begin_task_exception_still_reports_delegate_output(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True

        with patch.object(
            self.gateway,
            "begin_task",
            AsyncMock(side_effect=RuntimeError("browser crashed")),
        ):
            self.gateway.start_delegated_task("call-boom", "Open docs", 0.0)
            await self.gateway.pending

        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["call_id"], "call-boom")
        self.assertIn("browser crashed", outputs[0]["output"])

    async def test_delegate_metrics_separate_delegate_arrival_from_speech_end(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True

        async def emit_one_action(executor_self: object, prompt: str) -> None:
            await executor_self.emit(
                {
                    "type": "action",
                    "t": 0.0,
                    "px": None,
                    "step": 1,
                    "model_ms": 10.0,
                    "exec_ms": 5.0,
                    "prompt_tokens": 100,
                    "action": {"action": "click", "x": 10, "y": 20},
                }
            )
            await executor_self.emit({"type": "done", "answer": "Clicked."})
            return None

        # Without prior mic speech, only delegate_to_first_action_ms is recorded.
        with patch.object(Executor, "run", emit_one_action):
            self.gateway.start_delegated_task(
                "call-no-mic", "Click button", time.perf_counter()
            )
            await self.gateway.pending

        self.assertEqual(len(self.gateway.samples["delegate_to_first_action_ms"]), 1)
        self.assertEqual(self.gateway.samples["speech_end_to_first_action_ms"], [])

        # With prior mic speech + silence, both metrics are recorded and speech_end precedes delegate arrival.
        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()
        await self.gateway.on_mic(loud_pcm)
        for _ in range(6):
            await self.gateway.on_mic(silent_pcm)
        with patch.object(Executor, "run", emit_one_action):
            self.gateway.start_delegated_task(
                "call-with-mic", "Click again", time.perf_counter()
            )
            await self.gateway.pending

        self.assertEqual(len(self.gateway.samples["delegate_to_first_action_ms"]), 2)
        self.assertEqual(len(self.gateway.samples["speech_end_to_first_action_ms"]), 1)
        self.assertGreater(
            self.gateway.samples["speech_end_to_first_action_ms"][0],
            self.gateway.samples["delegate_to_first_action_ms"][-1],
        )

    async def test_delegate_waits_for_in_flight_voice_stop_before_starting_task(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()
        call_b_output: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        started_tasks: list[str] = []

        def capture_output(raw: str) -> None:
            event = json.loads(raw)
            item = event.get("item", {})
            if (
                event["type"] == "conversation.item.create"
                and item.get("type") == "function_call_output"
                and item.get("call_id") == "call-b"
                and not call_b_output.done()
            ):
                call_b_output.set_result(item["output"])
            else:
                pass

        self.gateway.front.send.side_effect = capture_output

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        async def slow_stop_asr(pcm: bytes) -> str:
            asr_started.set()
            await release_asr.wait()
            return "停"

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", slow_stop_asr),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            # User says "停" and local ASR starts transcribing it.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(3):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(asr_started.wait(), timeout=5)

            # Late delegate for Task B arrives while "停" is still being transcribed.
            self.gateway.start_delegated_task("call-b", "Task B", 0.0)
            release_asr.set()
            output = await asyncio.wait_for(call_b_output, timeout=5)

        self.assertEqual(len(started_tasks), 1)
        self.assertIn("Task A", started_tasks[0])
        self.assertIsNone(self.gateway.task)
        self.assertIn("stopped", output.lower())

    async def test_start_delegated_task_clears_pending_audio(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.pending_audio = b"\x03\x04" * 100

        async def noop_run(executor_self: object, prompt: str) -> None:
            return None

        with patch.object(Executor, "run", noop_run):
            self.gateway.start_delegated_task("call-clear", "Submit form", 0.0)
            self.assertEqual(self.gateway.pending_audio, b"")
            await self.gateway.pending

    async def test_delegate_during_dictation_is_ignored_without_losing_dictation(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.dictating = True

        self.gateway.start_delegated_task("call-dict", "Open settings", 0.0)
        await asyncio.sleep(0.02)

        self.assertTrue(self.gateway.dictating)
        self.assertIsNone(self.gateway.pending)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]["call_id"], "call-dict")
        self.assertIn("dictation", outputs[0]["output"].lower())

    async def test_cancelled_response_function_call_is_ignored(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.front_response_id = "resp-cancelled"
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            return None

        with patch.object(Executor, "run", fake_run):
            await self.gateway.stop("button")
            self.gateway.handle_front_function_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp-cancelled",
                    "call_id": "call-stale",
                    "name": session_front.DELEGATE_FUNCTION_NAME,
                    "arguments": json.dumps({"task": "Click Submit"}),
                }
            )
            await asyncio.sleep(0.02)

        self.assertEqual(started_tasks, [])
        self.assertIsNone(self.gateway.pending)
        self.assertIsNone(self.gateway.task)

    async def test_delegate_preserves_buffered_speech_stop_before_asr_starts(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        async def slow_stop_asr(pcm: bytes) -> str:
            asr_started.set()
            await release_asr.wait()
            return "停"

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", slow_stop_asr),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            # User speaks "停" into buffered speech, and delegate arrives BEFORE ASR starts.
            await self.gateway.on_mic(loud_pcm)
            self.assertIsNone(self.gateway.pending)
            self.gateway.start_delegated_task("call-b", "Task B", 0.0)

            for _ in range(3):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(asr_started.wait(), timeout=5)
            release_asr.set()
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 1)
        self.assertIn("Task A", started_tasks[0])
        self.assertIsNone(self.gateway.task)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-b", by_id)
        self.assertIn("stopped", by_id["call-b"].lower())

    async def test_delegate_runs_stop_check_on_buffered_speech_without_trailing_silence(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        async def fast_stop_asr(pcm: bytes) -> str:
            return "停"

        loud_pcm = array("h", [2000] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", fast_stop_asr),
            patched("session", "VAD_EARLY_S", 0.02),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            await self.gateway.on_mic(loud_pcm)
            self.gateway.start_delegated_task("call-b", "Task B", 0.0)
            await asyncio.sleep(0.08)

        self.assertEqual(len(started_tasks), 1)
        self.assertIn("Task A", started_tasks[0])
        self.assertIsNone(self.gateway.task)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-b", by_id)
        self.assertIn("stopped", by_id["call-b"].lower())

    async def test_second_delegate_does_not_cancel_shared_voice_stop_asr(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        async def slow_stop_asr(pcm: bytes) -> str:
            asr_started.set()
            await release_asr.wait()
            return "停"

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", slow_stop_asr),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            await self.gateway.on_mic(loud_pcm)
            for _ in range(3):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(asr_started.wait(), timeout=5)

            # First delegate waits on the voice-stop ASR; second delegate supersedes the first.
            self.gateway.start_delegated_task("call-b", "Task B", 0.0)
            await asyncio.sleep(0)
            self.gateway.start_delegated_task("call-c", "Task C", 0.0)
            await asyncio.sleep(0)

            self.assertIsNotNone(self.gateway.pending)
            self.assertFalse(self.gateway.pending.cancelled())

            release_asr.set()
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 1)
        self.assertIn("Task A", started_tasks[0])
        self.assertIsNone(self.gateway.task)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-b", by_id)
        self.assertIn("cancelled", by_id["call-b"].lower())
        self.assertIn("call-c", by_id)
        self.assertIn("stopped", by_id["call-c"].lower())

    async def test_session_update_keeps_instructions_when_front_delegate_is_off(
        self,
    ) -> None:
        received_events: list[dict] = []
        ready = asyncio.Event()

        async def mock_front(websocket: websockets.ServerConnection) -> None:
            received_events.append(json.loads(await websocket.recv()))
            await websocket.send(json.dumps({"type": "session.updated"}))
            ready.set()
            await asyncio.sleep(5)

        async with websockets.serve(mock_front, "127.0.0.1", 0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            ws_url = f"ws://127.0.0.1:{port}/v1/realtime"
            with (
                patched("session", "FRONT_WS", ws_url),
                patched("session", "FRONT_DELEGATE", False),
            ):
                self.gateway.front_task = asyncio.create_task(self.gateway.front_loop())
                await asyncio.wait_for(ready.wait(), timeout=5)
                await self.gateway.close_front()

        self.assertEqual(received_events[0]["type"], "session.update")
        self.assertEqual(
            received_events[0]["session"]["instructions"],
            session_front.FRONT_INSTRUCTIONS,
        )
        self.assertNotIn("tools", received_events[0]["session"])

    async def test_a_proxy_never_gets_the_voice_for_this_machine(self) -> None:
        connected = asyncio.Event()

        async def mock_front(websocket: websockets.ServerConnection) -> None:
            connected.set()
            await websocket.wait_closed()

        # Nothing listens on the port of the proxy.
        proxy = {"http_proxy": "http://127.0.0.1:9", "no_proxy": ""}
        async with websockets.serve(mock_front, "127.0.0.1", 0) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            with (
                patched("session", "FRONT_WS", f"ws://127.0.0.1:{port}/v1/realtime"),
                patch.dict(os.environ, proxy),
            ):
                self.gateway.front_task = asyncio.create_task(self.gateway.front_loop())
                await asyncio.wait_for(connected.wait(), timeout=5)
                await self.gateway.close_front()

    async def test_delegate_after_voice_confirmation_is_dropped_without_cancelling_task(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        confirm_waiting = asyncio.Event()
        confirm_approved = asyncio.Event()
        release_submit = asyncio.Event()
        submitted = False
        started_tasks: list[str] = []

        async def confirm_then_submit(executor_self: object, prompt: str) -> None:
            nonlocal submitted
            started_tasks.append(prompt)
            if 'asks: "Submit form"' in prompt:
                confirm_waiting.set()
                ok = await self.gateway.ask_confirm(
                    {"action": "click", "target": "Submit"}
                )
                self.assertTrue(ok)
                confirm_approved.set()
                await release_submit.wait()
                submitted = True
                await executor_self.emit({"type": "done", "answer": "Form submitted."})
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", confirm_then_submit),
            patch.object(
                self.gateway,
                "transcribe",
                AsyncMock(side_effect=["确认", "", "Open next page"]),
            ),
        ):
            self.gateway.start_delegated_task("call-submit", "Submit form", 0.0)
            await asyncio.wait_for(confirm_waiting.wait(), timeout=5)

            # User says "确认"; local ASR approves the confirmation.
            await self.gateway.on_mic(loud_pcm)
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(confirm_approved.wait(), timeout=5)

            # A cough (transcribes to empty "") between "确认" and a paraphrased delegate must not defeat the guard.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.02)

            # Front emits a paraphrased delegate ("提交表单") for that confirmed action; it must not cancel the submit.
            self.gateway.start_delegated_task("call-dup-confirm", "提交表单", 0.0)
            await asyncio.sleep(0.02)
            self.assertIsNotNone(self.gateway.task)
            self.assertFalse(self.gateway.task.cancelled())

            release_submit.set()
            await asyncio.sleep(0.05)

            self.assertTrue(submitted)
            self.assertEqual(len(started_tasks), 1)

            # New speech with real words clears the consumed mark and re-enables delegates normally.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.02)
            self.gateway.start_delegated_task("call-next", "Open next page", 0.0)
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 2)
        self.assertIn("Open next page", started_tasks[1])
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertEqual(by_id["call-submit"], "Form submitted.")
        self.assertIn("confirmation", by_id["call-dup-confirm"].lower())

    async def test_delegate_during_voice_confirmation_waits_and_is_dropped(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        confirm_waiting = asyncio.Event()
        asr_started = asyncio.Event()
        release_asr = asyncio.Event()
        submitted = False
        started_tasks: list[str] = []

        async def confirm_then_submit(executor_self: object, prompt: str) -> None:
            nonlocal submitted
            started_tasks.append(prompt)
            if 'asks: "Submit form"' in prompt:
                confirm_waiting.set()
                ok = await self.gateway.ask_confirm(
                    {"action": "click", "target": "Submit"}
                )
                self.assertTrue(ok)
                submitted = True
                await executor_self.emit({"type": "done", "answer": "Submitted."})
            return None

        async def slow_confirm_asr(pcm: bytes) -> str:
            asr_started.set()
            await release_asr.wait()
            return "确认"

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", confirm_then_submit),
            patch.object(self.gateway, "transcribe", slow_confirm_asr),
        ):
            self.gateway.start_delegated_task("call-submit", "Submit form", 0.0)
            await asyncio.wait_for(confirm_waiting.wait(), timeout=5)

            await self.gateway.on_mic(loud_pcm)
            for _ in range(3):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(asr_started.wait(), timeout=5)

            # Delegate for "确认" arrives while local ASR is still transcribing the confirmation.
            self.gateway.start_delegated_task("call-dup-confirm", "确认", 0.0)
            for _ in range(3):
                await self.gateway.on_mic(silent_pcm)
            release_asr.set()
            await asyncio.sleep(0.05)

        self.assertTrue(submitted)
        self.assertEqual(len(started_tasks), 1)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertEqual(by_id["call-submit"], "Submitted.")
        self.assertIn("confirmation", by_id["call-dup-confirm"].lower())

    async def test_delegate_after_voice_stop_is_dropped_even_in_new_response(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", AsyncMock(return_value="停")),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            # Front is mid-response when user says "停"; Task A stops.
            self.gateway.front_response_id = "resp-1"
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)
            self.assertIsNone(self.gateway.task)

            # Front emits two delegates for that same "停" in a *new* response id; both must be dropped.
            self.gateway.handle_front_function_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp-2",
                    "call_id": "call-stop-dup",
                    "name": session_front.DELEGATE_FUNCTION_NAME,
                    "arguments": json.dumps({"task": "停"}),
                }
            )
            self.gateway.handle_front_function_call(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp-2",
                    "call_id": "call-stop-dup-2",
                    "name": session_front.DELEGATE_FUNCTION_NAME,
                    "arguments": json.dumps({"task": "点击提交"}),
                }
            )
            await asyncio.sleep(0.02)

        self.assertEqual(len(started_tasks), 1)
        self.assertIsNone(self.gateway.task)
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-stop-dup", by_id)
        self.assertIn("stopped", by_id["call-stop-dup"].lower())
        self.assertIn("call-stop-dup-2", by_id)
        self.assertIn("stopped", by_id["call-stop-dup-2"].lower())

    async def test_delegate_after_ending_dictation_is_dropped(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.dictating = True
        started_tasks: list[str] = []
        typed_texts: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            return None

        async def fake_type(text: str) -> None:
            typed_texts.append(text)

        self.page.keyboard.type = fake_type
        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(Executor, "read_pressed", AsyncMock(return_value=[True])),
            patch.object(
                self.gateway,
                "transcribe",
                AsyncMock(side_effect=["你好世界，结束听写", ""]),
            ),
        ):
            await self.gateway.on_mic(loud_pcm)
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)

            self.assertFalse(self.gateway.dictating)
            self.assertEqual(typed_texts, ["你好世界，"])

            # A cough (empty transcript) before the paraphrased delegate must not re-enable it.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.02)

            # Front emits a paraphrased delegate for that same speech after dictation ended; it must not run or retype.
            self.gateway.start_delegated_task("call-dict-dup", "输入你好世界", 0.0)
            await asyncio.sleep(0.02)

        self.assertEqual(started_tasks, [])
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-dict-dup", by_id)
        self.assertIn("dictation", by_id["call-dict-dup"].lower())

    async def test_delegated_task_broadcasts_look_route_and_terminal_ignored_and_error(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True

        async def ignored_run(executor_self: object, prompt: str) -> str:
            return routing.IGNORED

        with patch.object(Executor, "run", ignored_run):
            self.gateway.start_delegated_task("call-ign", "Nothing to click", 0.0)
            await self.gateway.pending

        broadcasted = [call.args[0] for call in self.gateway.broadcast.call_args_list]
        task_events = [e for e in broadcasted if e.get("type") == "task"]
        ignored_events = [e for e in broadcasted if e.get("type") == "ignored"]
        self.assertEqual(task_events[-1]["route"], "look")
        self.assertTrue(ignored_events[-1]["terminal"])

        async def failing_run(executor_self: object, prompt: str) -> None:
            raise RuntimeError("boom")

        with patch.object(Executor, "run", failing_run):
            self.gateway.start_delegated_task("call-err", "Crash task", 0.0)
            await self.gateway.pending

        broadcasted = [call.args[0] for call in self.gateway.broadcast.call_args_list]
        error_events = [e for e in broadcasted if e.get("type") == "error"]
        self.assertTrue(error_events[-1]["terminal"])

    async def test_short_one_chunk_command_after_voice_stop_still_runs(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(
                self.gateway, "transcribe", AsyncMock(side_effect=["停", "返回"])
            ),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            # User says "停" and Task A stops.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)
            self.assertIsNone(self.gateway.task)

            # Next, user says a short 1-chunk command "返回"; local ASR hears words and allows the delegate to run.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.02)
            self.gateway.start_delegated_task("call-back", "返回", 0.0)
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 2)
        self.assertIn("返回", started_tasks[1])

    async def test_delegate_after_muting_mid_dictation_is_dropped(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.dictating = True
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()

        with patch.object(Executor, "run", fake_run):
            await self.gateway.on_mic(loud_pcm)
            await self.gateway.receive_mic_state({"active": False, "pending": False})
            self.assertFalse(self.gateway.dictating)

            # Front emits a delegate for the sentence cut off by muting; it must be dropped.
            self.gateway.start_delegated_task("call-muted-dict", "半句话", 0.0)
            await asyncio.sleep(0.02)

        self.assertEqual(started_tasks, [])
        outputs = [
            json.loads(call.args[0])["item"]
            for call in self.gateway.front.send.call_args_list
            if json.loads(call.args[0])["type"] == "conversation.item.create"
        ]
        by_id = {item["call_id"]: item["output"] for item in outputs}
        self.assertIn("call-muted-dict", by_id)
        self.assertIn("dictation", by_id["call-muted-dict"].lower())

    async def test_ignored_delegate_restores_session_memory(self) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        self.gateway.memory.record(routing.EventKind.INSTRUCTION, "Earlier task")
        before_lines = list(self.gateway.memory.lines())

        async def ignored_run(executor_self: object, prompt: str) -> object:
            return routing.IGNORED

        with patch.object(Executor, "run", ignored_run):
            self.gateway.start_delegated_task("call-ign-mem", "Spurious request", 0.0)
            await self.gateway.pending

        self.assertEqual(self.gateway.memory.lines(), before_lines)

    async def test_non_stop_chatter_during_task_broadcasts_non_terminal_ignored(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()

        async def blocked_run(executor_self: object, prompt: str) -> None:
            started_a.set()
            await gate_a.wait()
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", blocked_run),
            patch.object(
                self.gateway, "transcribe", AsyncMock(return_value="今天天气不错")
            ),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)

            # Task A keeps running while the chatter emits a non-terminal ignored event to clear recognizing UI.
            self.assertIsNotNone(self.gateway.task)
            self.assertFalse(self.gateway.task.done())
            gate_a.set()
            await asyncio.sleep(0.02)

        broadcasted = [call.args[0] for call in self.gateway.broadcast.call_args_list]
        ignored = [e for e in broadcasted if e.get("type") == "ignored"]
        self.assertTrue(ignored)
        self.assertEqual(ignored[-1]["text"], "今天天气不错")
        self.assertNotIn("terminal", ignored[-1])

    async def test_delegate_after_voice_stop_proceeds_when_post_stop_asr_fails_in_flight(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        asr_failed_started = asyncio.Event()
        release_failed_asr = asyncio.Event()
        started_tasks: list[str] = []
        calls = 0

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        async def stop_then_failing_asr(pcm: bytes) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return "停"
            asr_failed_started.set()
            await release_failed_asr.wait()
            raise RuntimeError("ASR unreachable")

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(self.gateway, "transcribe", stop_then_failing_asr),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            # User stops Task A by voice.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)
            self.assertIsNone(self.gateway.task)
            self.assertIsNotNone(self.gateway.consumed_speech_reason)

            # User speaks a new command; delegate arrives while post-stop ASR is in flight and then ASR fails.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.wait_for(asr_failed_started.wait(), timeout=5)
            self.gateway.start_delegated_task("call-b", "Task B", 0.0)
            await asyncio.sleep(0)

            release_failed_asr.set()
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 2)
        self.assertIn("Task B", started_tasks[1])
        self.assertIsNone(self.gateway.consumed_speech_reason)

    async def test_delegate_after_voice_stop_proceeds_when_post_stop_asr_failed_first(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        started_tasks: list[str] = []

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_tasks.append(prompt)
            if 'asks: "Task A"' in prompt:
                started_a.set()
                await gate_a.wait()
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(
                self.gateway,
                "transcribe",
                AsyncMock(side_effect=["停", RuntimeError("ASR timeout")]),
            ),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)

            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)
            self.assertIsNotNone(self.gateway.consumed_speech_reason)

            # New utterance triggers local ASR which fails before the delegate arrives.
            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)
            self.assertIsNone(self.gateway.consumed_speech_reason)

            self.gateway.start_delegated_task("call-b", "Task B", 0.0)
            await asyncio.sleep(0.05)

        self.assertEqual(len(started_tasks), 2)
        self.assertIn("Task B", started_tasks[1])

    async def test_asr_failure_during_active_task_keeps_consumed_speech_guard(
        self,
    ) -> None:
        self.gateway.front = AsyncMock()
        self.gateway.front_delegate_ready = True
        started_a = asyncio.Event()
        gate_a = asyncio.Event()

        async def fake_run(executor_self: object, prompt: str) -> None:
            started_a.set()
            await gate_a.wait()
            return None

        loud_pcm = array("h", [2000] * 2048).tobytes()
        silent_pcm = array("h", [0] * 2048).tobytes()

        with (
            patch.object(Executor, "run", fake_run),
            patch.object(
                self.gateway,
                "transcribe",
                AsyncMock(side_effect=RuntimeError("ASR down")),
            ),
        ):
            self.gateway.start_delegated_task("call-a", "Task A", 0.0)
            await asyncio.wait_for(started_a.wait(), timeout=5)
            self.gateway.mark_speech_consumed(
                "Confirmation was already handled by voice."
            )

            await self.gateway.on_mic(loud_pcm)
            for _ in range(6):
                await self.gateway.on_mic(silent_pcm)
            await asyncio.sleep(0.05)

            self.assertEqual(
                self.gateway.consumed_speech_reason,
                "Confirmation was already handled by voice.",
            )
            gate_a.set()
            await asyncio.sleep(0.02)
