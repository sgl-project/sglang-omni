"""Exercise the tick policy's request layout, decision parsing, streamed actions and place in the gateway without a model server."""

import asyncio
import json
import time
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from gateway.executor.executor import ActionPermission
from gateway.executor.tabs import Tabs
from gateway.executor.tick_executor import TickExecutor, gated
from gateway.session import gateway as session_gateway
from gateway.session.gateway import Gateway
from gateway.session.routing import WaitingRequest
from gateway.tick import (
    Phone,
    TickConfig,
    TickEpisode,
    TickPolicy,
    decision,
    messages,
    phone_context,
    summary,
    system_prompt,
)
from patching import patch_all
from playwright.async_api import ElementHandle
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright


def stream(text: str, step: int = 3) -> str:
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": text[i : i + step]}}]}
        for i in range(0, len(text), step)
    ]
    chunks.append(
        {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 20}}
    )
    return (
        "".join(
            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks
        )
        + "data: [DONE]\n\n"
    )


class DecisionTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(decision("WAIT"), ("wait", None))
        self.assertEqual(decision('{"action": "wait"}'), ("wait", None))
        self.assertEqual(
            decision('{"action": "COMPLETE"}'), ("done", {"action": "COMPLETE"})
        )
        self.assertEqual(
            decision('{"action": "ABORT"}'), ("done", {"action": "COMPLETE"})
        )
        self.assertEqual(decision("click the box"), ("invalid", None))
        self.assertEqual(decision('{"action": "FLY"}'), ("invalid", None))

    def test_actions(self):
        self.assertEqual(
            decision('{"action": "TAP", "point": [120, 640]}'),
            ("act", {"action": "CLICK", "point": [120, 640]}),
        )
        # note (luojiaxuan): fields keep the event log's order whatever order the policy wrote them in.
        self.assertEqual(
            decision(
                '{"clear": true, "value": "482913", "point": [500, 230], "action": "TYPE"}'
            ),
            (
                "act",
                {
                    "action": "TYPE",
                    "point": [500, 230],
                    "value": "482913",
                    "clear": True,
                },
            ),
        )
        self.assertEqual(
            decision('{"action": "TYPE", "clear": false}'),
            ("act", {"action": "TYPE", "value": ""}),
        )
        self.assertEqual(
            decision('{"action": "SLIDE", "start": [500, 800], "end": [500, 200]}'),
            ("act", {"action": "SWIPE", "point1": [500, 800], "point2": [500, 200]}),
        )
        self.assertEqual(
            decision('then {"action": "ENTER"} trailing'), ("act", {"action": "ENTER"})
        )
        self.assertEqual(
            decision('{"action": "CLICK", "point": ["a", 3]}'), ("invalid", None)
        )

    def test_gate_actions(self):
        self.assertEqual(
            gated({"action": "CLICK", "point": [10, 20]}),
            {"action": "click", "x": 10, "y": 20},
        )
        self.assertEqual(
            gated({"action": "TYPE", "value": "hi"}), {"action": "type", "text": "hi"}
        )
        self.assertEqual(gated({"action": "ENTER"}), {"action": "enter"})

    def test_tick_input_guard_unknown_action(self):
        with self.assertRaises(ValueError):
            gated({"action": "UNKNOWN"})


class MessagesTest(unittest.TestCase):
    def test_layout(self):
        system = system_prompt(TickConfig())
        self.assertIn("每 0.2 秒采样一帧", system)
        self.assertIn("最近 4 帧", system)
        chat = messages(
            system, "Verify", ["t=1.0s 备忘：等验证码"], [(0.8, "a"), (1.0, "b")], 1.0
        )
        content = chat[1]["content"]
        self.assertEqual(
            content[0]["text"], "[任务]\nVerify\n\n[事件记录]\nt=1.0s 备忘：等验证码"
        )
        self.assertEqual(
            [part.get("text") or part["image_url"]["url"] for part in content[1:]],
            ["t=0.8s", "a", "t=1.0s", "b", "现在 t=1.0s。"],
        )
        self.assertEqual(
            messages(system, "Verify", [], [], 0.0)[1]["content"][0]["text"],
            "[任务]\nVerify\n\n[事件记录]\n（无）",
        )


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def play(self, reply: str, gate=None, may_act=None):
        policy = TickPolicy("https://example.org/v1", "test")
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=reply)
            )
        )
        phone = AsyncMock()
        times = iter([1.0, 1.3, 1.6, 1.9])
        episode = policy.episode(
            AsyncMock(),
            "Verify",
            phone=phone,
            clock=AsyncMock(side_effect=lambda: next(times)),
            gate=gate,
            may_act=may_act,
            client=client,
        )
        done = await episode.decide(5, [(1.0, "data:image/jpeg;base64,")], [None], 1.0)
        await client.aclose()
        return done, episode, phone

    async def test_only_choice_zero_can_act(self) -> None:
        other = {"index": 1, "delta": {"content": CLICK}}
        first = {"index": 0, "delta": {"content": COMPLETE}}
        for chunks in ([[other, first]], [[other], [first]], [[other]]):
            reply = "".join(
                f"data: {json.dumps({'choices': choices})}\n\n" for choices in chunks
            )
            done, episode, phone = await self.play(reply)
            phone.run.assert_not_awaited()
            self.assertEqual(done, first in chunks[-1])
            self.assertEqual(episode.requests[0]["output"], COMPLETE if done else "")

        choices = [{"delta": {"content": CLICK}}]
        _, _, phone = await self.play(f"data: {json.dumps({'choices': choices})}\n\n")
        phone.run.assert_awaited_once()

    async def test_initial_byte_order_mark_keeps_the_first_action(self) -> None:
        """Tick skipped the first click when the stream started with a UTF-8 byte order mark."""
        _, _, phone = await self.play("\ufeff" + stream(CLICK, step=len(CLICK)))
        phone.run.assert_awaited_once_with({"action": "CLICK", "point": [500, 300]})

    async def test_unicode_line_separator_in_a_memo(self) -> None:
        """A literal line separator inside a memo cut the JSON event in two."""
        memo = "first\u2028second"
        reply = stream(f"{CLICK}<MEMO>{memo}</MEMO>")
        _, episode, phone = await self.play(reply)
        phone.run.assert_awaited_once()
        self.assertEqual(episode.log[-1], f"t=1.0s 备忘：{memo}")

    async def test_action_before_memo(self):
        done, episode, phone = await self.play(
            stream(
                '<ANSWER>{"action": "CLICK", "point": [500, 300]}</ANSWER>\n<MEMO>点了输入框</MEMO>'
            )
        )
        self.assertFalse(done)
        phone.run.assert_awaited_once_with({"action": "CLICK", "point": [500, 300]})
        self.assertEqual(
            episode.log,
            [
                't=1.0s 动作：{"action": "CLICK", "point": [500, 300]}',
                "t=1.0s 备忘：点了输入框",
            ],
        )
        rec = episode.requests[0]
        self.assertEqual((rec["kind"], rec["prompt_tokens"]), ("act", 900))
        self.assertLessEqual(rec["answer_s"], rec["latency"])

    async def test_open_answer_and_done(self):
        _, episode, phone = await self.play(
            stream('<ANSWER>{"action": "ENTER"}\n<MEMO>提交')
        )
        phone.run.assert_awaited_once_with({"action": "ENTER"})
        self.assertEqual(episode.log[-1], "t=1.0s 备忘：提交")
        done, _, phone = await self.play(
            stream('<ANSWER>{"action": "COMPLETE"}</ANSWER>')
        )
        self.assertTrue(done)
        phone.run.assert_not_awaited()

    async def test_an_action_after_its_name_on_a_line_of_its_own(self):
        _, _, phone = await self.play(
            stream(
                '<ANSWER>SWIPE\n{"action": "SWIPE", "point1": [500, 700], "point2": [500, 200]}\n</ANSWER>'
            )
        )
        phone.run.assert_awaited_once_with(
            {"action": "SWIPE", "point1": [500, 700], "point2": [500, 200]}
        )

    async def test_gate_holds_the_action(self):
        _, episode, phone = await self.play(
            stream('<ANSWER>{"action": "CLICK", "point": [1, 2]}</ANSWER>'),
            gate=AsyncMock(return_value=False),
        )
        phone.run.assert_not_awaited()
        self.assertEqual(episode.log, [])
        self.assertTrue(episode.requests[0]["held"])

    async def test_a_decision_made_while_the_user_speaks_is_dropped(self):
        _, episode, phone = await self.play(
            stream(f"{CLICK}<MEMO>接了电话</MEMO>"), may_act=ActionPermission()
        )
        phone.run.assert_not_awaited()
        self.assertEqual(episode.log, [])


class LoopTest(unittest.IsolatedAsyncioTestCase):
    async def play(
        self, late_start_s: float, returns_after: str
    ) -> tuple[TickEpisode, list[str]]:
        """Five requests, each of which returns with a new screen as soon as the episode's count returns_after has grown."""
        screens: list[str] = []

        async def answer(request: httpx.Request) -> httpx.Response:
            content = json.loads(request.content)["messages"][1]["content"]
            screens.append(content[-2]["image_url"]["url"])
            count = getattr(episode, returns_after)
            while getattr(episode, returns_after) == count:
                await asyncio.sleep(0.001)
            episode.cast.latest = f"screen {len(screens)}"
            reply = COMPLETE if len(screens) == 5 else "<ANSWER>WAIT</ANSWER>"
            return httpx.Response(200, text=stream(reply))

        policy = TickPolicy(
            "https://example.org/v1",
            "test",
            TickConfig(tick_s=0.02, late_start_s=late_start_s),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            episode = policy.episode(
                AsyncMock(), "Verify", phone=AsyncMock(), client=client
            )
            episode.cast = AsyncMock(
                latest="screen 0",
                latest_wall=None,
                view=(1.0, 0.0, 0.0),
                frame_revision=0,
            )
            async with asyncio.timeout(10):
                await episode.play()
        return episode, screens

    async def test_a_reply_just_after_a_tick_starts_it_late(self):
        episode, screens = await self.play(late_start_s=5.0, returns_after="ticks")
        self.assertEqual((episode.late, episode.skipped), (5, 0))
        # A late request carries the screen and the time of its sending, not those of its tick.
        self.assertEqual(screens, [f"screen {number}" for number in range(5)])
        sent = [request["t_send"] for request in episode.requests]
        self.assertEqual([r["frame_t"][-1] for r in episode.requests], sent)

    async def test_a_reply_after_the_late_start_skips_the_tick(self):
        episode, _ = await self.play(late_start_s=0.01, returns_after="skipped")
        self.assertGreaterEqual(episode.skipped, 5)


CLICK = '<ANSWER>{"action": "CLICK", "point": [500, 300]}</ANSWER>'
COMPLETE = '<ANSWER>{"action": "COMPLETE"}</ANSWER>'


@pytest.mark.parametrize("failure", ["body", "step_request"])
def test_a_request_that_cannot_be_prepared_is_not_counted(failure: str) -> None:
    async def run() -> None:
        policy = TickPolicy("https://example.org/v1", "test")
        client = MagicMock()
        episode = policy.episode(AsyncMock(), "Next", client=client)
        if failure == "body":
            policy.body = MagicMock(side_effect=ValueError("body"))
        else:
            episode.step_request = MagicMock()
            episode.step_request.return_value.__aenter__.side_effect = ValueError(
                failure
            )
        with pytest.raises(ValueError, match=failure):
            await episode.decide(0, [(0, "screen")], [None], 0)
        client.stream.assert_not_called()
        assert episode.record()["n_requests"] == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    "boundary", ["reply", "approval", "pending", "in_time", "release"]
)
def test_the_task_limit_applies_before_dispatch(boundary: str) -> None:
    async def run() -> None:
        clock = AsyncMock(return_value=119.0)
        page = AsyncMock(viewport_size={"width": 360, "height": 800})

        async def answer(request: httpx.Request) -> httpx.Response:
            if boundary == "pending":
                clock.return_value = 120.1
                await asyncio.Future()
            elif boundary == "reply":
                clock.return_value = 120.0
            reply = (
                '<ANSWER>{"action":"LONGPRESS"}</ANSWER>'
                if boundary == "release"
                else CLICK
            )
            return httpx.Response(200, text=stream(reply))

        async def approve(action: dict) -> bool:
            if boundary == "approval":
                clock.return_value = 120.01
            return True

        async def press(*args: object) -> None:
            clock.return_value = 120.1

        page.touchscreen.tap.side_effect = press
        page.mouse.down.side_effect = press
        policy = TickPolicy("https://example.org/v1", "test", TickConfig(tick_s=0.01))
        gate = AsyncMock(side_effect=approve)
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            episode = policy.episode(
                page, "Next", clock=clock, limit_s=120, gate=gate, client=client
            )
            episode.cast = AsyncMock(
                latest="Next", latest_wall=None, view=(1, 0, 0), frame_revision=0
            )
            async with asyncio.timeout(1):
                await episode.play()
        assert episode.record()["n_requests"] == 1
        if boundary == "pending":
            stats = summary(
                episode.requests, episode.ticks, episode.skipped, episode.n_requests
            )
            assert stats["requests"] == 1
            assert stats["recorded_requests"] == 0
            assert stats["request_s"] is None
        if boundary == "in_time":
            page.touchscreen.tap.assert_awaited_once()
        elif boundary == "release":
            page.mouse.up.assert_awaited_once()
        else:
            page.touchscreen.tap.assert_not_awaited()
            assert not episode.log
        if boundary in ("reply", "pending"):
            gate.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("action", ["DOUBLE_TAP", "TYPE"])
def test_the_task_limit_applies_between_inputs(action: str) -> None:
    async def run() -> None:
        clock = AsyncMock(return_value=119.99)
        page = AsyncMock(viewport_size={"width": 360, "height": 800})

        async def expire(*args: object) -> None:
            clock.return_value = 120.0

        page.touchscreen.tap.side_effect = expire
        page.keyboard.type.side_effect = expire
        policy = TickPolicy("https://example.org/v1", "test")
        episode = policy.episode(page, "Verify", clock=clock, limit_s=120)
        await episode.execute({"action": action, "value": "ab"}, {"action": action})
        if action == "DOUBLE_TAP":
            page.touchscreen.tap.assert_awaited_once()
        else:
            page.keyboard.type.assert_awaited_once_with("a")

    asyncio.run(run())


@pytest.mark.parametrize("repaint", [True, False])
def test_an_old_frame_after_a_tap_costs_at_most_one_tick(repaint: bool) -> None:
    async def run() -> None:
        page = AsyncMock(viewport_size={"width": 360, "height": 800})
        policy = TickPolicy(
            "https://example.org/v1", "test", TickConfig(tick_s=0.02, late_start_s=1.0)
        )
        replies = iter([CLICK, COMPLETE])
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, text=stream(next(replies)))
        )
        async with httpx.AsyncClient(transport=transport) as client:
            episode = policy.episode(page, "Send", client=client)
            episode.cast = AsyncMock(
                latest="Send",
                latest_wall=time.time(),
                view=(1.0, 0.0, 0.0),
                frame_revision=0,
            )

            async def tap(x: float, y: float) -> None:
                if repaint:
                    # The new frame may already have arrived before the tap returns.
                    episode.cast.latest = "Sent"
                    episode.cast.latest_wall = time.time()
                else:
                    pass

            page.touchscreen.tap.side_effect = tap
            async with asyncio.timeout(5):
                await episode.play()
        assert [r["tick"] for r in episode.requests] == [0, 1 if repaint else 2]
        page.touchscreen.tap.assert_awaited_once()

    asyncio.run(run())


class Screencast:
    """The DevTools session of a page that shows one frame."""

    def on(self, name: str, listener) -> None:
        self.listener = listener

    async def send(self, method: str, parameters: dict | None = None) -> None:
        if method == "Page.startScreencast":
            metadata = {"pageScaleFactor": 1, "scrollOffsetX": 0, "scrollOffsetY": 0}
            self.listener({"data": "", "sessionId": 1, "metadata": metadata})
        else:
            pass

    async def detach(self) -> None:
        pass


class Client:
    """A connected client that keeps the events and declines every confirmation."""

    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway
        self.events: list[dict] = []
        self.step_ids: list[str | None] = []

    async def send_text(self, text: str) -> None:
        event = json.loads(text)
        self.events.append(event)
        if event["type"] == "confirm_request":
            asyncio.get_running_loop().call_soon(
                self.gateway.pending_confirm.set_result, False
            )
        else:
            pass

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]


@pytest.fixture(autouse=True)
def tick_style(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    patch_all(monkeypatch, "session", "STYLE", "tick")
    patch_all(monkeypatch, "executor", "STYLE", "tick")
    patch_all(monkeypatch, "session", "SPECULATE", False)
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")


@asynccontextmanager
async def session(
    replies: list[str], label: str = "", route: str | None = None
) -> AsyncIterator[tuple[Gateway, Client, AsyncMock]]:
    """A gateway whose policy gives these replies, then WAIT, on a page where every control has this label. A reply that ends with <MEMO> never finishes. The router answers with route, or is down without one."""
    page = AsyncMock(
        frames=[], url="http://phone.test/", viewport_size={"width": 360, "height": 800}
    )
    page.context.new_cdp_session.return_value = Screencast()
    page.on = MagicMock()
    page.remove_listener = MagicMock()
    page.evaluate.side_effect = lambda script, *args: (
        [1, 0, 0, 0, 0] if "visualViewport" in script else [label, False, False]
    )
    page.is_closed = lambda: False
    gateway = Gateway()
    await gateway.http.aclose()

    async def written(reply: str) -> AsyncIterator[bytes]:
        yield stream(reply).removesuffix("data: [DONE]\n\n").encode()
        if reply.endswith("<MEMO>"):
            await asyncio.Event().wait()
        else:
            yield b"data: [DONE]\n\n"

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            client.step_ids.append(body.get("rid"))
            reply = replies.pop(0) if replies else "<ANSWER>WAIT</ANSWER>"
            return httpx.Response(200, content=written(reply))
        elif route is None:
            raise httpx.ConnectError("no router")
        else:
            message = {"content": f"<function={route}></function>"}
            return httpx.Response(200, json={"choices": [{"message": message}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
        gateway.http, gateway.tabs = http, Tabs([page])
        client = Client(gateway)
        gateway.clients.add(client)
        yield gateway, client, page


async def finished(gateway: Gateway) -> None:
    async with asyncio.timeout(5):
        await gateway.pending


def test_the_gateway_plays_a_request_and_reports_its_action() -> None:
    """The first action used to end the task with a TypeError."""

    async def run() -> None:
        async with session([CLICK, COMPLETE], label="Keypad") as (
            gateway,
            client,
            page,
        ):
            gateway.start_text("Answer the call", 0.0, request_id="phone-7")
            await finished(gateway)
        calls = client.of("model_call")
        assert len(calls) == len(set(client.step_ids)) == 2
        assert [call["id"] for call in calls] == client.step_ids
        assert all(
            call["turn"] == "phone-7" and call["kind"] == "step" for call in calls
        )
        page.touchscreen.tap.assert_awaited_once_with(180, 240)
        [action] = client.of("action")
        assert (action["action"], action["status"]) == (
            {"action": "click", "x": 500, "y": 300, "target": "Keypad"},
            "succeeded",
        )
        [done] = client.of("done")
        assert done["status"] == "completed"
        assert client.of("error") == []

    asyncio.run(run())


def test_a_hosted_tick_step_is_recorded_without_sending_its_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_all(monkeypatch, "session", "VISION_URL", "https://example.org/v1")

    async def run() -> None:
        async with session([COMPLETE]) as (gateway, client, page):
            gateway.start_text("Answer the call", 0.0, request_id="phone-8")
            await finished(gateway)
        assert client.step_ids == [None]
        [call] = client.of("model_call")
        assert call["turn"] == "phone-8" and call["kind"] == "step"
        assert call["id"]
        assert client.of("error") == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "action",
    [
        '{"action": "CLICK", "point": [500, 300]}',
        '{"action": "DOUBLE_TAP", "point": [500, 300]}',
        '{"action": "LONGPRESS"}',
        '{"action": "DRAG"}',
        '{"action": "ENTER"}',
        '{"action": "SWIPE", "point1": [500, 300], "point2": [500, 310]}',
        '{"action": "TYPE", "point": [500, 300], "value": "hi"}',
        '{"action": "TYPE", "value": "hi\\n"}',
    ],
)
def test_a_declined_action_ends_the_task(action: str) -> None:
    """The policy used to decide on the same action again and again, each time with a new question. A TYPE that taps Send or ends with a newline sent without a question, and one without a point ended the task with a KeyError."""

    async def run() -> None:
        replies = [f"<ANSWER>{action}</ANSWER>"] * 5
        async with session(replies, label="Send") as (gateway, client, page):
            page.frames = [page]
            page.evaluate_handle.return_value = focused = AsyncMock(spec=ElementHandle)
            focused.evaluate_handle.return_value.evaluate.return_value = ["Send", False]
            gateway.start_text("Say hello", 0.0)
            await finished(gateway)
        assert client.of("error") == []
        assert len(client.of("confirm_request")) == len(client.of("declined")) == 1
        page.touchscreen.tap.assert_not_awaited()
        page.mouse.down.assert_not_awaited()
        page.keyboard.press.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    "words, route, tasks",
    [
        ("嗯", None, ["Answer the call"]),
        ("I will be with you in a minute", "ignore", ["Answer the call"]),
        ("What is the weather tomorrow", "other", ["Answer the call"]),
        ("Hang up", "change", ["Answer the call", "Hang up"]),
        ("Hang up", None, ["Answer the call", "Hang up"]),
    ],
)
def test_only_a_change_replaces_the_running_task(
    words: str, route: str | None, tasks: list[str]
) -> None:
    """Any words during a task, a hum included, used to end it and become the next one."""

    async def run() -> None:
        async with session([], route=route) as (gateway, client, page):
            gateway.start_text("Answer the call", 0.0)
            while gateway.task is None:
                await asyncio.sleep(0)
            gateway.start_text(words, 0.0)
            heard = gateway.pending
            async with asyncio.timeout(5):
                while not heard.done() and gateway.task is not heard:
                    await asyncio.sleep(0)
            assert not gateway.task.done() and gateway.executor.may_act.is_set()
            assert [event["text"] for event in client.of("task")] == tasks
            assert list(gateway.waiting) == (
                [WaitingRequest(words, from_text=True)] if route == "other" else []
            )
            await gateway.stop("button")

    asyncio.run(run())


def test_a_double_tap_does_not_continue_after_an_interruption() -> None:
    async def run() -> None:
        reply = '<ANSWER>{"action":"DOUBLE_TAP"}</ANSWER>'
        async with session([reply, COMPLETE], label="Review") as (
            gateway,
            client,
            page,
        ):

            def interrupt(x: float, y: float) -> None:
                gateway.executor.may_act.clear()
                gateway.executor.may_act.set()

            page.touchscreen.tap.side_effect = interrupt
            gateway.start_text("Double tap Review", 0.0)
            await finished(gateway)
        page.touchscreen.tap.assert_awaited_once()
        [action] = client.of("action")
        assert action["failed"] and "Skipped the second click" in action["message"]

    asyncio.run(run())


def test_a_stop_ends_the_typing_of_an_unfinished_reply() -> None:
    """The action used to go on after a stop, and typed the rest of its text."""

    async def run() -> None:
        typed: list[str] = []
        typing = asyncio.Event()

        async def press(text: str) -> None:
            typed.append(text)
            typing.set()
            await asyncio.sleep(0)

        reply = f'<ANSWER>{{"action": "TYPE", "value": "{"a" * 500}"}}</ANSWER><MEMO>'
        async with session([reply]) as (gateway, client, page):
            page.keyboard.type = press
            gateway.start_text("Write a letter", 0.0)
            async with asyncio.timeout(5):
                await typing.wait()
                await gateway.stop("button")
            count = len("".join(typed))
            await asyncio.sleep(0.05)
        assert len("".join(typed)) == count < 500
        [call] = client.of("model_call")
        assert [call["id"]] == client.step_ids
        assert 0 < call["sent_ns"] <= call["ended_ns"]

    asyncio.run(run())


class PhoneCheck(Protocol):
    async def __call__(self, phone: Phone, page: Page) -> None: ...


def on_a_phone(content: str, check: PhoneCheck) -> None:
    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except PlaywrightError as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            context = await browser.new_context(**phone_context())
            page = await context.new_page()
            await page.route(
                "http://phone.test/**",
                lambda route: route.fulfill(
                    body=f"<meta name=viewport content=width=device-width>{content}",
                    content_type="text/html",
                ),
            )
            await page.goto("http://phone.test/")
            await check(Phone(page), page)
            await browser.close()

    asyncio.run(run())


async def run_on_phone(
    page: Page, task: str, actions: list[str], confirm: AsyncMock
) -> TickExecutor:
    replies = iter([*actions, COMPLETE])
    executor = TickExecutor(
        "https://example.org/v1", "test", Tabs([page]), AsyncMock(), confirm
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=stream(next(replies)))
    )
    async with httpx.AsyncClient(transport=transport) as client:
        executor.http = client
        executor.may_act.set()
        async with asyncio.timeout(5):
            await executor.run(task)
    return executor


@pytest.mark.parametrize("case", ["close", "lost", "decline", "stop", "late"])
def test_tick_follows_a_popup_between_requests(case: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        tabs = Tabs([page])
        tabs.watch(page.context)
        confirm = AsyncMock(return_value=False)
        executor = TickExecutor(
            "https://example.org/v1", "test", tabs, AsyncMock(), confirm
        )
        child = '<button style="position:fixed;inset:0" onclick="window.close()">Close</button>'
        if case == "decline":
            child = child.replace(">Close<", ">Send<")
        await page.context.route(
            "http://phone.test/child",
            lambda route: route.fulfill(
                body=f"<meta name=viewport content=width=device-width>{child}",
                content_type="text/html",
            ),
        )
        history = []
        parent_keys = AsyncMock(wraps=page.keyboard.up)
        page.keyboard.up = parent_keys

        async def replies() -> AsyncIterator[bytes]:
            if case == "late":
                await page.evaluate("window.open('/child'); void 0")
            else:
                yield stream(CLICK).removesuffix("data: [DONE]\n\n").encode()
            while not tabs.opened:
                await asyncio.sleep(0.01)
            assert tabs.page is executor.phone.page is page
            yield stream(CLICK).encode() if case == "late" else b"data: [DONE]\n\n"

        async def answer(request: httpx.Request) -> httpx.Response:
            parts = json.loads(request.content)["messages"][1]["content"]
            frames = [v["image_url"]["url"] for v in parts if v["type"] == "image_url"]
            history.append((tabs.page, frames))
            if len(history) == 1:
                return httpx.Response(200, content=replies())
            elif len(history) == 2:
                assert tabs.page is executor.phone.page
                assert tabs.page is not page
                assert len(frames) == 1 and frames[0] not in history[0][1]
                if case == "lost":
                    await tabs.page.close()
                if case == "stop":
                    tabs.page.keyboard.up = AsyncMock(wraps=tabs.page.keyboard.up)
                    task.cancel()
                    await asyncio.Future()
                return httpx.Response(200, text=stream(CLICK))
            else:
                assert tabs.page is executor.phone.page is page
                assert len(frames) == 1 and frames[0] not in history[1][1]
                return httpx.Response(200, text=stream(COMPLETE))

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            executor.http = client
            executor.may_act.set()
            async with asyncio.timeout(6):
                task = asyncio.create_task(executor.run("Open the link"))
                if case == "stop":
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert tabs.page.keyboard.up.await_count == 4
                    parent_keys.assert_not_awaited()
                else:
                    await task
        closed = case not in ("decline", "stop")
        assert len(history) == (3 if closed else 2)
        assert history[1][0].is_closed() == closed
        if case == "decline":
            confirm.assert_awaited_once()
            assert confirm.await_args.args[0]["target"] == "Send"
        else:
            confirm.assert_not_awaited()
        if case == "late":
            assert not tabs.opened and len(tabs.pages) == 1

    on_a_phone(
        '<a href="/child" target="_blank" style="position:fixed;inset:0">Open</a>',
        check,
    )


@pytest.mark.parametrize("case", ["approve", "decline", "blank"])
def test_a_popup_invalidates_an_open_send_confirmation(case: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        tabs = Tabs([page])
        tabs.watch(page.context)
        asked = []

        async def confirm(action: dict) -> bool:
            asked.append(action.get("again", False))
            if len(asked) > 1:
                return False
            async with page.expect_popup() as opened:
                await page.evaluate("() => {window.open('about:blank')}")
            popup = await opened.value
            while popup not in tabs.opened:
                await asyncio.sleep(0.01)
            if case == "blank":
                await popup.evaluate("setTimeout(() => window.close(), 700)")
            else:
                await popup.set_content(
                    '<button style="position:fixed;inset:0" onclick="window.close()">Close</button>'
                )
            return case != "decline"

        executor = TickExecutor(
            "https://example.org/v1", "test", tabs, AsyncMock(), confirm
        )
        requests = []

        async def answer(request: httpx.Request) -> httpx.Response:
            parts = json.loads(request.content)["messages"][1]["content"]
            requests.append(tabs.page)
            if len(requests) == 2:
                assert parts[0]["text"].endswith("（无）")
                assert len([p for p in parts if p["type"] == "image_url"]) == 1
                assert not executor.irreversible and not executor.send_buttons
            if tabs.page is not page:
                assert case == "approve"
            return httpx.Response(200, text=stream(CLICK))

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            executor.http = client
            executor.may_act.set()
            async with asyncio.timeout(5):
                await executor.run("Send")
        assert await page.evaluate("hits") == 0
        assert asked == ([False] if case == "decline" else [False, False])
        assert len(requests) == {"approve": 3, "decline": 1, "blank": 2}[case]

    on_a_phone(
        "<script>window.hits=0</script>"
        '<button style="position:fixed;inset:0" onclick="hits++">Send</button>',
        check,
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_tick_input_guard_swipe(side: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        swipe = (
            '<ANSWER>{"action":"SWIPE","point1":[150,500],"point2":[850,500]}</ANSWER>'
        )
        confirm = AsyncMock(return_value=False)
        await run_on_phone(page, "Swipe across", [swipe], confirm)
        assert await page.evaluate("touches") == 0
        [question] = confirm.await_args_list
        action = question.args[0]
        assert action["target"] == "Slide to pay"
        assert (action["x"], action["y"], action["to_x"], action["to_y"]) == (
            150,
            500,
            850,
            500,
        )

    on_a_phone(
        "<script>window.touches=0;addEventListener('touchstart',()=>touches++)</script>"
        f'<button style="position:fixed;top:0;bottom:0;{side}:0;width:40%">Slide to pay</button>',
        check,
    )


@pytest.mark.parametrize("focus", ["button", "clear", "input", "move"])
def test_tick_input_guard_type(focus: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        button = focus in ("button", "clear")
        await page.focus("button" if button else "input")
        if focus == "move":
            await page.evaluate(
                """() => {
                    const field = document.querySelector('input');
                    field.oninput = () => {
                        if (field.value === '12') document.querySelector('button').focus();
                    };
                }"""
            )
        action = {"action": "TYPE", "value": "12 34"}
        if focus != "button":
            action["clear"] = True
        reply = f"<ANSWER>{json.dumps(action)}</ANSWER>"
        executor = await run_on_phone(page, "Type the code", [reply], AsyncMock())
        assert await page.evaluate("keys") == []
        expected = "old" if button else "12" if focus == "move" else "12 34"
        assert await page.input_value("input") == expected
        events = [call.args[0] for call in executor.emit.await_args_list]
        [action] = [e for e in events if e["type"] == "action"]
        assert action["failed"] == (focus != "input")
        if button:
            [done] = [e for e in events if e["type"] == "done"]
            assert done["status"] == "stuck"

    on_a_phone(
        '<script>window.keys=[]</script><input value="old">'
        '<button onkeydown="keys.push(event.key)" onclick="keys.push(1)">Pay</button>',
        check,
    )


@pytest.mark.parametrize("same", [True, False])
def test_two_sends_compare_the_buttons_until_the_task_ends(same: bool) -> None:
    async def check(phone: Phone, page: Page) -> None:
        other = '<ANSWER>{"action":"CLICK","point":[500,750]}</ANSWER>'
        confirm = AsyncMock(return_value=True)
        executor = await run_on_phone(
            page, "Send both", [CLICK, CLICK if same else other], confirm
        )
        assert [c.args[0].get("again", False) for c in confirm.await_args_list] == [
            False,
            same,
        ]
        assert not executor.send_buttons

    on_a_phone(
        '<button style="position:fixed;inset:0 0 50%">Send</button>'
        '<button style="position:fixed;inset:50% 0 0">Send</button>',
        check,
    )


@pytest.mark.parametrize("change", ["owner", "order", "replace"])
def test_tick_rechecks_the_submitter_and_its_form(change: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        async def approve(action: dict) -> bool:
            assert action["target"] == "Send"
            if change == "owner":
                await page.evaluate("send.setAttribute('form','other')")
            elif change == "order":
                await page.evaluate("send.before(nextButton)")
            else:
                await page.evaluate("send.replaceWith(send.cloneNode(true))")
            return True

        await page.focus("input")
        confirm = AsyncMock(side_effect=approve)
        reply = CLICK if change == "owner" else '<ANSWER>{"action":"ENTER"}</ANSWER>'
        await run_on_phone(page, "Send once", [reply], confirm)
        confirm.assert_awaited_once()
        assert await page.evaluate("hits") == []

    on_a_phone(
        "<script>window.hits=[];document.onsubmit=e=>{e.preventDefault();hits.push(e.submitter.id)}</script>"
        '<button form=draft id=send style="position:fixed;inset:20% 0 60%">Send</button>'
        "<button id=nextButton form=draft>Send</button>"
        "<form id=draft><input></form><form id=other></form>",
        check,
    )


def test_a_send_dropped_before_the_tap_is_not_a_repeat() -> None:
    async def check(phone: Phone, page: Page) -> None:
        asked = []

        async def approve(action: dict) -> bool:
            if not asked:
                await page.evaluate("target.replaceWith(target.cloneNode(true))")
            else:
                pass
            asked.append(action.get("again", False))
            return True

        await run_on_phone(
            page, "Send once", [CLICK, CLICK], AsyncMock(side_effect=approve)
        )
        assert await page.evaluate("hits") == 1
        assert asked == [False, False]

    on_a_phone(
        "<script>window.hits=0</script>"
        '<button id=target style="position:fixed;inset:0" onclick="hits++">Send</button>',
        check,
    )


@pytest.mark.parametrize(
    "submitter",
    [
        "<button>Next</button>",
        "<input type=image alt=Next>",
        "<button role=switch aria-checked=false>Email updates</button>",
        "<button><span role=button style='position:absolute;inset:0'>Next</span></button>",
    ],
)
def test_a_stop_after_the_check_keeps_a_post_tap_back(
    monkeypatch: pytest.MonkeyPatch,
    submitter: str,
) -> None:
    """A tap submitted a POST form after speech began during the last page read."""
    allowed = TickExecutor.allowed

    async def speak_after_check(
        executor: TickExecutor,
        action: dict[str, str | float],
        target: None,
        *,
        decision_permission: int | None,
    ) -> bool:
        result = await allowed(
            executor, action, target, decision_permission=decision_permission
        )
        executor.hears_words = lambda check: True
        return result

    async def check(phone: Phone, page: Page) -> None:
        await run_on_phone(page, "Next", [CLICK], AsyncMock())
        assert await page.evaluate("hits") == 0

    monkeypatch.setattr(TickExecutor, "allowed", speak_after_check)
    on_a_phone(
        "<script>window.hits=0</script><form method=post onsubmit='hits++;return false'>"
        "<style>button,input{position:fixed;inset:0;width:100%;height:100%}</style>"
        f"{submitter}</form>",
        check,
    )


@pytest.mark.parametrize("after", ["Review", "Next", "Pay", "Send"])
def test_a_double_tap_checks_the_second_button(after: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        confirm = AsyncMock(return_value=False)
        await run_on_phone(
            page,
            "Double tap Review",
            ['<ANSWER>{"action":"DOUBLE_TAP","point":[500,500]}</ANSWER>'],
            confirm,
        )
        assert await page.evaluate("hits") == (
            ["Review", "Review"] if after == "Review" else ["Review"]
        )
        confirm.assert_not_awaited()

    on_a_phone(
        f"""<script>window.hits=[]</script>
        <button style="position:fixed;inset:0"
            onclick="hits.push(this.textContent);this.textContent='{after}'">Review</button>""",
        check,
    )


@pytest.mark.parametrize("pinch", [False, True])
def test_scaled_press_and_drag(pinch: bool) -> None:
    """A scaled page used to miss both the press on Send and the question about it."""

    async def check(phone: Phone, page: Page) -> None:
        if pinch:
            cdp = await page.context.new_cdp_session(page)
            await cdp.send(
                "Input.synthesizePinchGesture",
                {"x": 180, "y": 280, "scaleFactor": 2, "gestureSourceType": "touch"},
            )
        else:
            await page.goto("data:text/html,<body style='margin:0;height:5000px'>")
        await page.evaluate(
            """() => {
                const v = visualViewport;
                window.hits = [];
                for (const [name,x,y] of [['Send',0.6,0.4],['Save',0.3,0.7]]) {
                    const button = document.createElement('button');
                    button.textContent = name;
                    button.style.cssText = 'position:absolute;width:48px;height:48px';
                    button.style.left = (v.pageLeft + x * v.width - 24) + 'px';
                    button.style.top = (v.pageTop + y * v.height - 24) + 'px';
                    document.body.appendChild(button);
                }
                for (const event of ['mousedown','mouseup'])
                    document.addEventListener(event, e => hits.push(e.target.textContent));
            }"""
        )
        confirm = AsyncMock(return_value=True)
        await run_on_phone(
            page,
            "Press and drag",
            [
                '<ANSWER>{"action":"CLICK","point":[600,400]}</ANSWER>',
                '<ANSWER>{"action":"DRAG","point1":[300,700],"point2":[600,400]}</ANSWER>',
            ],
            confirm,
        )
        assert await page.evaluate("hits") == ["Send", "Send", "Save", "Send"]
        tap, drag = [call.args[0] for call in confirm.await_args_list]
        assert tap["target"] == drag["target"] == "Send"
        assert (tap["x"], tap["y"]) == (drag["to_x"], drag["to_y"]) == (600, 400)

    on_a_phone("<body style='margin:0;height:5000px'>", check)


@pytest.mark.parametrize(
    "change", ["scroll", "reload", "hash", "replace", "swap", "notice", "pause"]
)
def test_a_press_waiting_for_the_model_or_for_confirmation(change: str) -> None:
    """A page change during inference or confirmation must not send a click to a different button."""

    async def check(phone: Phone, page: Page) -> None:
        hits = []
        page.on("console", lambda message: hits.append(message.text))

        def pause() -> None:
            executor.may_act.clear()
            executor.may_act.set()

        async def confirm(action: dict) -> bool:
            assert action["target"] == "Send"
            if change == "replace":
                await page.evaluate("target.replaceWith(target.cloneNode(true))")
            elif change == "swap":
                await page.evaluate("scrollTo(0,400)")
            elif change == "pause":
                asyncio.get_running_loop().call_soon(pause)
            else:
                pause()
                await page.evaluate("note.textContent='Ready'")
            return True

        questions = AsyncMock(side_effect=confirm)
        executor = TickExecutor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), questions
        )
        histories = []
        frames = []

        async def answer(request: httpx.Request) -> httpx.Response:
            content = json.loads(request.content)["messages"][1]["content"]
            histories.append(content[0]["text"])
            frames.append(
                [item["image_url"]["url"] for item in content if "image_url" in item]
            )
            if len(histories) > 1:
                return httpx.Response(200, text=stream(COMPLETE))
            elif change == "scroll":
                await page.evaluate("scrollTo(0,400)")
            elif change == "reload":
                await page.reload()
            elif change == "hash":
                await page.evaluate("location.hash='details'")
            else:
                pass
            return httpx.Response(200, text=stream(CLICK + "<MEMO>pressed</MEMO>"))

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            executor.http = client
            executor.may_act.set()
            async with asyncio.timeout(5):
                await executor.run("Send")
        if change == "notice":
            assert hits == ["Send"]
            assert questions.await_count == len(executor.metrics) == 1
            assert "pressed" in histories[1]
            assert len(frames[1]) > 1
        else:
            assert histories == [histories[0], histories[0]]
            assert len(frames[1]) == 1
            if change in ("scroll", "reload", "swap"):
                assert frames[0] != frames[1]
            else:
                pass
            assert not hits and not executor.irreversible
            if change in ("replace", "swap", "pause"):
                questions.assert_awaited_once()
                assert len(executor.metrics) == 1
            else:
                questions.assert_not_awaited()
                assert not executor.metrics

    on_a_phone(
        """<body style="height:2400px"><div id=note>Inbox</div>
        <button id=target style="position:absolute;top:210px;left:130px;width:100px;height:60px">Send</button>
        <button style="position:absolute;top:610px;left:130px;width:100px;height:60px">Cancel</button>
        <script>
        if (performance.getEntriesByType('navigation')[0].type==='reload') target.textContent='Delete'
        document.addEventListener('click',e=>console.log(e.target.textContent))
        </script>""",
        check,
    )


@pytest.mark.parametrize("old_reply", [CLICK, COMPLETE, "<ANSWER>WAIT</ANSWER>"])
def test_a_resume_ignores_the_old_reply_and_runs_the_next_one(old_reply: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        executor = TickExecutor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        histories = []

        async def interrupted() -> AsyncIterator[bytes]:
            if old_reply != CLICK:
                yield stream(old_reply).removesuffix("data: [DONE]\n\n").encode()
            else:
                pass
            executor.may_act.clear()
            await page.evaluate("target.textContent='Details'")
            executor.may_act.set()
            yield stream(
                (CLICK if old_reply == CLICK else "") + "<MEMO>stale</MEMO>"
            ).encode()

        def answer(request: httpx.Request) -> httpx.Response:
            content = json.loads(request.content)["messages"][1]["content"]
            histories.append(content[0]["text"])
            if len(histories) == 1:
                return httpx.Response(200, content=interrupted())
            elif len(histories) == 2:
                return httpx.Response(200, text=stream(CLICK + "<MEMO>fresh</MEMO>"))
            else:
                return httpx.Response(200, text=stream(COMPLETE))

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            executor.http = client
            executor.may_act.set()
            async with asyncio.timeout(5):
                await executor.run("Open Details")
        assert await page.evaluate("hits") == ["Details"]
        before, resumed, after = histories
        assert resumed == before
        assert "fresh" in after and "stale" not in after

    on_a_phone(
        "<script>window.hits=[]</script>"
        '<button id=target style="position:fixed;inset:0" onclick="hits.push(this.textContent)">Next</button>',
        check,
    )


def test_a_swipe_scrolls_the_page() -> None:
    """A swipe used to move the mouse, which left the page where it was."""

    async def check(phone: Phone, page: Page) -> None:
        await phone.run({"action": "SWIPE", "point1": [500, 750], "point2": [500, 250]})
        assert 350 < await page.evaluate("scrollY") < 450

    on_a_phone("<body style='height:9000px'>", check)


@pytest.mark.parametrize("case", ["stay", "leave", "saved", "anchor", "first"])
def test_back_checks_an_unsaved_draft(case: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        first = page.url
        if case != "first":
            await page.goto(first + "edit")
        if case == "anchor":
            await page.evaluate("location.hash='notes'")
        if case != "saved":
            await page.fill("textarea", "draft")
        confirm = AsyncMock(return_value=case == "leave")
        await run_on_phone(
            page, "Go back", ['<ANSWER>{"action":"BACK"}</ANSWER>'], confirm
        )
        assert confirm.await_count == int(case in ("stay", "leave"))
        if case in ("stay", "anchor", "first"):
            assert await page.input_value("textarea") == "draft"
        assert page.url == (first + "edit" if case in ("stay", "anchor") else first)

    on_a_phone(
        "<textarea id=note></textarea><script>onbeforeunload=e=>{if(note.value)e.preventDefault()}</script>",
        check,
    )


@pytest.mark.parametrize("change", ["reload", "replace", "push"])
def test_back_cannot_leave_another_history_entry(change: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        await page.goto(page.url + "edit")
        await page.fill("textarea", "draft")

        async def approve(action: dict) -> bool:
            if change == "reload":
                await page.fill("textarea", "")
                await page.reload()
                await page.fill("textarea", "new draft")
            else:
                await page.evaluate(f"history.{change}State({{}}, '', location.href)")
            return True

        confirm = AsyncMock(side_effect=approve)
        await run_on_phone(
            page, "Go back", ['<ANSWER>{"action":"BACK"}</ANSWER>'], confirm
        )
        confirm.assert_awaited_once()
        assert page.url.endswith("/edit")
        assert await page.evaluate("navigation.currentEntry.index") == (
            2 if change == "push" else 1
        )
        assert await page.input_value("textarea") == (
            "new draft" if change == "reload" else "draft"
        )

    on_a_phone(
        "<textarea id=note></textarea><script>onbeforeunload=e=>{if(note.value)e.preventDefault()}</script>",
        check,
    )


@pytest.mark.parametrize("case", ["empty", "recover", "anchor", "answer"])
def test_tick_back_without_history_is_not_a_success(case: str) -> None:
    async def check(phone: Phone, page: Page) -> None:
        if case == "anchor":
            await page.evaluate("location.hash='notes'")
        back = '<ANSWER>{"action":"BACK"}</ANSWER><MEMO>left</MEMO>'
        replies = [back, back]
        if case == "recover":
            replies.append(CLICK)
        elif case == "answer":
            replies.append('<ANSWER>{"action":"ANSWER","value":"Here"}</ANSWER>')
        else:
            pass
        executor = await run_on_phone(page, "Go back", replies, AsyncMock())
        events = [call.args[0] for call in executor.emit.await_args_list]
        actions = [e for e in events if e["type"] == "action"]
        assert actions[0]["status"] == ("succeeded" if case == "anchor" else "failed")
        assert actions[1]["status"] == "failed"
        assert await page.evaluate("hits") == int(case == "recover")
        [done] = [e for e in events if e["type"] == "done"]
        assert done["status"] == ("stuck" if case == "empty" else "completed")
        if case == "answer":
            assert done["answer"] == "Here"

    on_a_phone(
        "<script>window.hits=0</script>"
        '<button style="position:fixed;inset:0" onclick="hits++">Next</button>',
        check,
    )


def test_back_stays_on_the_first_page() -> None:
    """BACK on the first page of a task used to leave the phone on a blank page for good."""

    async def check(phone: Phone, page: Page) -> None:
        first = page.url
        with pytest.raises(PlaywrightError, match="no page"):
            await phone.run({"action": "BACK"})
        assert page.url == first
        await page.goto(f"{first}next")
        await phone.run({"action": "BACK"})
        assert page.url == first

    on_a_phone("", check)


@pytest.mark.parametrize(
    "change", ["resume", "stop", "tab", "popup", "decline", "pressed"]
)
def test_tick_checks_a_press_after_moving(
    change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check(phone: Phone, page: Page) -> None:
        confirm = AsyncMock(return_value=change != "decline")
        tabs = Tabs([page])
        executor = TickExecutor(
            "https://example.org/v1", "test", tabs, AsyncMock(), confirm
        )
        move = page.mouse.move

        async def interrupt(x: float, y: float) -> None:
            await move(x, y)
            if change == "stop":
                executor.stopped.set()
            elif change == "popup":
                popup = await page.context.new_page()
                await popup.set_content("<button>Other</button>")
                tabs.opened.append(popup)
            elif change == "tab":
                tabs.pages.append(await page.context.new_page())
                tabs.select(1)
                tabs.select(0)
            elif change == "resume":
                executor.may_act.clear()
                executor.may_act.set()
            else:
                pass

        monkeypatch.setattr(page.mouse, "move", interrupt)
        replies = iter(
            [
                '<ANSWER>{"action":"LONGPRESS","point":[500,300]}</ANSWER><MEMO>sent</MEMO>',
                COMPLETE,
            ]
        )
        histories = []

        def answer(request: httpx.Request) -> httpx.Response:
            histories.append(
                json.loads(request.content)["messages"][1]["content"][0]["text"]
            )
            return httpx.Response(200, text=stream(next(replies)))

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            executor.http = client
            executor.may_act.set()
            async with asyncio.timeout(5):
                task = asyncio.create_task(executor.run("Hold Send"))
                if change == "pressed":
                    await page.wait_for_function("hits.length === 1")
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    await task
        confirm.assert_awaited_once()
        assert await page.evaluate("hits") == (
            ["down", "up"] if change == "pressed" else []
        )
        assert all("LONGPRESS" not in text and "sent" not in text for text in histories)
        assert all(
            event.args[0].get("status") != "succeeded"
            for event in executor.emit.await_args_list
        )

    on_a_phone(
        "<script>window.hits=[];onmousedown=()=>hits.push('down');onmouseup=()=>hits.push('up')</script>"
        '<button style="position:fixed;inset:0;width:100%;height:100%">Send</button>',
        check,
    )


@pytest.mark.parametrize("failure", ["expired", "move"])
def test_tick_keeps_a_drag_that_failed_after_button_down(failure: str) -> None:
    async def run() -> None:
        page = AsyncMock(viewport_size={"width": 360, "height": 800})
        clock = AsyncMock(return_value=119.0)
        episode = TickPolicy("https://example.org/v1", "test").episode(
            page, "Drag", clock=clock, limit_s=120
        )
        record = {"action": "DRAG", "kind": "act"}

        async def down() -> None:
            if failure == "expired":
                clock.return_value = 120.0
            else:
                page.mouse.move.side_effect = PlaywrightError("Movement failed")

        page.mouse.down.side_effect = down
        await episode.execute({"action": "DRAG"}, record)
        page.mouse.down.assert_awaited_once()
        page.mouse.up.assert_awaited_once()
        assert "error" in record and record["t_sent_action"] == 119.0
        assert episode.log == ["t=119.0s 动作：DRAG"]

    asyncio.run(run())


@pytest.mark.parametrize("action", ["SWIPE", "LONGPRESS", "DRAG"])
def test_a_cancelled_action_lets_go_of_the_page(action: str) -> None:
    """The mouse button or the finger used to stay down after a stop."""

    async def check(phone: Phone, page: Page) -> None:
        acting = asyncio.create_task(
            phone.run({"action": action, "point1": [500, 700], "point2": [500, 300]})
        )
        await page.wait_for_function("window.held === true")
        acting.cancel()
        await asyncio.gather(acting, return_exceptions=True)
        await page.wait_for_function("window.held === false", timeout=1000)

    on_a_phone(
        "<body style='touch-action:none;height:800px'>"
        "<script>ontouchstart=onmousedown=()=>held=true;ontouchcancel=ontouchend=onmouseup=()=>held=false</script>",
        check,
    )


if __name__ == "__main__":
    unittest.main()
