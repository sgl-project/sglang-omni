import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from gateway.bar.state import Bar
from gateway.session.gateway import Gateway
from gateway.supervised import Command, SupervisedServer
from gateway.vocode import Vocode


class TestVocode(unittest.IsolatedAsyncioTestCase):
    def test_explicit_only(self):
        events = []
        bridge = Vocode(events.append)
        for words in (
            "tell me about Vocode",
            "帮我写下交给 Vocode 后台执行删除",
            "cancel vocode task 0",
        ):
            self.assertIsNone(bridge.command(words))
        for words in (
            "delegate to vocode",
            "交给 Vocode 后台执行。",
            "delegate to vocode " + "a" * 2000,
        ):
            self.assertIsInstance(bridge.command(words), str)
        self.assertEqual(events, [])

    def test_spoken_variants(self):
        events = []
        bridge = Vocode(events.append)
        self.assertIsInstance(
            bridge.command("嗯。交给 VCode 后台执行，生成。", spoken=True), str
        )
        for words in (
            "嗯。交给 VCode 后台执行，生成一份测试报告。",
            "Voice Code进度一。",
            "取消 vocal 的任务二。",
            "Delegate to Vocusode, write a test report.",
            "VoCode Status One。",
            "Cancel Voco Task Two.",
        ):
            self.assertIsNone(bridge.command(words))
            bridge.command(words, spoken=True)()
        self.assertEqual(events[0]["text"], "生成一份测试报告。")
        self.assertEqual([e["number"] for e in events], [1, 1, 2, 2, 1, 2])
        self.assertEqual(
            [e["tool"] for e in events],
            ["delegate_to_vocode", "get_task_status", "cancel_task"] * 2,
        )
        self.assertIsNone(bridge.command("cancel voco task", spoken=True))
        self.assertIsNone(
            bridge.command("请记录交给 VCode 后台执行 写报告", spoken=True)
        )
        bridge.command("delegate to Vocode write one", spoken=True)()
        self.assertEqual(events[-1]["text"], "write one")

    async def test_commands(self):
        gateway = Gateway()
        self.addAsyncCleanup(gateway.http.aclose)
        gateway.broadcast = AsyncMock()
        events = []
        gateway.vocode = Vocode(events.append)
        gateway.pending = asyncio.current_task()
        final = asyncio.Event()
        final.set()
        for words in (
            "交给 Vocode 后台执行，生成报告",
            "Vocode 进度",
            "取消 Vocode 任务 1。",
            "delegate to Vocode: write a report",
            "vocode status 2",
            "cancel vocode task 2",
        ):
            await gateway.route_utterance(words, None, final)
        self.assertEqual(
            [e["tool"] for e in events],
            ["delegate_to_vocode", "get_task_status", "cancel_task"] * 2,
        )
        self.assertEqual([e["number"] for e in events], [1, 0, 1, 2, 2, 2])
        self.assertEqual(events[0]["text"], "生成报告")
        self.assertEqual(events[3]["text"], "write a report")

    async def test_superseded(self):
        gateway = Gateway()
        self.addAsyncCleanup(gateway.http.aclose)
        gateway.broadcast = AsyncMock()
        events = []
        gateway.vocode = Vocode(events.append)
        final = asyncio.Event()
        job = asyncio.create_task(
            gateway.route_utterance("让 Vocode 在后台执行 写报告", None, final)
        )
        gateway.pending = job
        await asyncio.sleep(0)
        self.assertEqual(events, [])
        gateway.pending = None
        final.set()
        await job
        self.assertEqual(events, [])

    async def test_native_text(self):
        gateway = Gateway()
        self.addAsyncCleanup(gateway.http.aclose)
        gateway.broadcast = AsyncMock()
        events = []
        gateway.vocode = Vocode(events.append)
        gateway.start_text("交给 Vocode 后台执行 写报告", 0)
        await gateway.pending
        self.assertEqual([e["text"] for e in events], ["写报告"])

    async def test_notice(self):
        bar = Bar()
        send = Mock()
        server = SimpleNamespace(
            gateway=SimpleNamespace(bar=SimpleNamespace(send=send))
        )
        await SupervisedServer.perform(
            server,
            Command.model_validate_json('{"vocode_notice":"Vocode #1 · Working"}'),
        )
        view = bar.apply(send.call_args.args[0])
        self.assertEqual(view.notice, "Vocode #1 · Working")
        bar.apply({"type": "task", "route": "look", "text": "read screen"})
        bar.apply({"type": "user_text", "text": "Vocode 进度"})
        bar.apply({"type": "vocode_command"})
        bar.apply(send.call_args.args[0])
        self.assertEqual(bar.pending_command, "")
        self.assertEqual(bar.task, "read screen")
        self.assertTrue(bar.is_running())
        bar.question_id = 1
        bar.apply({"type": "vocode_notice", "text": "new status"})
        self.assertNotIn("new status", bar.view().notice)

    def test_background_notice_preserves_foreground_result(self):
        for event in (
            {"type": "done", "answer": "Foreground answer"},
            {"type": "error", "message": "Foreground failure", "terminal": True},
            {"type": "stopped", "reason": "key"},
        ):
            with self.subTest(event=event):
                bar = Bar()
                bar.apply({"type": "task", "route": "look", "text": "read screen"})
                before = bar.apply(event)
                outcome, notice = bar.outcome, bar.notice
                after = bar.apply({"type": "vocode_notice", "text": "Vocode #1"})
                self.assertEqual(after.phase, before.phase)
                self.assertEqual(after.status, before.status)
                self.assertEqual(after.brief, before.brief)
                self.assertEqual(after.assistant_text, before.assistant_text)
                self.assertEqual(after.is_box_over, before.is_box_over)
                self.assertEqual((bar.outcome, bar.notice), (outcome, notice))
                self.assertIn(before.notice, after.notice)
                self.assertIn("Vocode #1", after.notice)
                next_view = bar.apply({"type": "task", "route": "look", "text": "next"})
                self.assertNotIn("Vocode #1", next_view.notice)
