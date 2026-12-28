"""Behavior of native capture leases and shared speculative observation scheduling."""

import asyncio
import io
import sys
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.desktop.observation import NativeCapture
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.screen import ScreenSample, comparable_previous
from gateway.executor.tabs import Tabs
from PIL import Image

native_only = pytest.mark.skipif(
    sys.platform != "darwin", reason="PyObjC capture adapter"
)


@native_only
def test_stream_reuses_configuration_and_rejects_an_ended_lease(monkeypatch):
    from gateway.desktop import screen_stream as native

    stream = Mock()
    output = SimpleNamespace()

    class Output:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return output

    class Stream:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithFilter_configuration_delegate_(self, *args):
            return stream

    class Buffer:
        pass

    buffers = []
    materializations = []

    def start(done):
        output.latest = native.StreamFrame(time.monotonic(), Buffer())
        buffers.append(weakref.ref(output.latest.pixel_buffer))
        done(None)

    stream.addStreamOutput_type_sampleHandlerQueue_error_.return_value = True, None
    stream.startCaptureWithCompletionHandler_.side_effect = start
    stream.stopCaptureWithCompletionHandler_.side_effect = lambda done: done(None)
    monkeypatch.setattr(native, "ScreenOutput", Output)
    monkeypatch.setattr(native.SC, "SCStream", Stream)
    capture = native.ScreenStream()
    owned = object()

    def materialize(buffer):
        materializations.append(True)
        return owned

    capture.cgimage = materialize
    discoveries = []

    def discover(deadline):
        discoveries.append(deadline)
        return object(), object()

    generation = capture.generation
    deadline = time.monotonic() + 1
    timings = {}
    frame = capture.frame((1,), discover, 0, deadline, generation, timings)[0]
    assert frame is owned and buffers[0]() is None
    assert timings["materialization_count"] == 1
    assert timings["stream_frame_hit"] == 1
    assert timings["stream_initializations"] == 1
    assert capture.frame((1,), discover, 0, deadline, generation)[0] is owned
    assert len(materializations) == 1
    waits = []
    real_wait = capture.condition.wait

    def wait(timeout):
        waits.append(timeout)
        return real_wait(timeout)

    monkeypatch.setattr(capture.condition, "wait", wait)
    fence = time.monotonic() + 1
    with pytest.raises(TimeoutError):
        capture.frame(
            (1,), discover, fence, time.monotonic() + 0.005, generation, timings
        )
    assert waits and timings["stream_outcome"] == "miss_waited"
    count = len(waits)
    with pytest.raises(TimeoutError):
        capture.frame((1,), discover, fence, deadline, generation, timings)
    assert len(waits) == count and timings["stream_outcome"] == "miss_skipped"
    output.latest = native.StreamFrame(fence, Buffer())
    assert (
        capture.frame((1,), discover, fence, deadline, generation, timings)[0] is owned
    )
    assert timings["stream_outcome"] == "hit_immediate"
    with pytest.raises(TimeoutError):
        capture.frame(
            (1,), discover, fence + 1, time.monotonic() + 0.005, generation, timings
        )
    assert len(waits) > count and timings["stream_outcome"] == "miss_waited"
    expired = capture.invalidate()
    assert capture.frame((1,), discover, 0, deadline, capture.generation)[0] is owned
    capture.close(expired)
    assert capture.frame((1,), discover, 0, deadline, capture.generation)[0] is owned
    capture.close()
    with pytest.raises(TimeoutError):
        capture.frame((1,), discover, 0, deadline, generation)
    assert len(discoveries) == 2


def test_cancelled_capture_cannot_publish():
    async def run():
        async def slow(*args, **kwargs):
            await asyncio.sleep(1)

        page = SimpleNamespace(
            screen_stream=SimpleNamespace(generation=0),
            action_generation=0,
            dispatching=False,
            check=lambda target: None,
            focus=lambda target: None,
            capture_sample=slow,
            capture_controls=slow,
        )
        capture = NativeCapture(page, object(), 1, lambda: True)
        assert await capture.capture(time.monotonic() + 0.01) is None
        assert capture.controls is None

    asyncio.run(run())


def test_focus_recapture_uses_a_new_frame_fence():
    async def run():
        def sample():
            image = ScreenSample(b"screen")
            image.acquired_at = time.monotonic()
            image.timestamp_kind = "screen_frame"
            return image

        page = SimpleNamespace(
            screen_stream=SimpleNamespace(generation=0),
            action_generation=0,
            dispatching=False,
            check=lambda target: None,
            focus=Mock(side_effect=[None, "second", "third"]),
            capture_sample=AsyncMock(side_effect=[sample(), sample()]),
            capture_controls=AsyncMock(side_effect=[["old"], ["new"]]),
        )
        capture = NativeCapture(page, object(), 1, lambda: True)
        deadline = time.monotonic() + 1
        assert await capture.capture(deadline) is not None
        assert capture.focus == "second"
        assert capture.controls == ["new"]
        calls = page.capture_sample.await_args_list
        assert len(calls) == 2
        assert calls[0].kwargs["not_before"] == 0
        assert calls[1].kwargs["not_before"] > 0
        assert calls[1].args[1] == deadline
        page.last_dispatch = 0
        assert capture.reuse_outcome(capture.target, 1) == "reused"
        assert capture.reuse_outcome(capture.target, 2) == "invalidated"
        page.action_generation += 1
        assert capture.reuse_outcome(capture.target, 1) == "invalidated"
        page.action_generation -= 1
        capture.published_at = time.monotonic() - 1
        assert capture.reuse_outcome(capture.target, 1) == "expired"
        page.screen_stream.generation += 1
        assert capture.reuse_outcome(capture.target, 1) == "invalidated"

    asyncio.run(run())


def test_short_native_settle_does_not_probe():
    async def run():
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        capture = SimpleNamespace(capture=AsyncMock())
        started = time.monotonic()
        assert (
            await agent.native_settle(
                capture,
                object(),
                None,
                started,
                started + 0.12,
                "task",
                [],
                None,
                None,
                [],
                0,
                [],
            )
            is None
        )
        capture.capture.assert_not_awaited()

    asyncio.run(run())


def test_one_shot_preview_keeps_only_the_release_probe(monkeypatch):
    from gateway.executor import browser

    async def run():
        monkeypatch.setattr(browser, "ANSWERED_AT_S", 0.03)
        monkeypatch.setattr(browser, "ordinary_settle_ready", lambda *args: True)
        agent = Executor(
            "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        agent.prefill = SimpleNamespace(
            frames_at_s=(0, 0.01, 0.02, 0.04), waits_for_still_page=True
        )
        sample = ScreenSample(b"one shot")
        sample.timestamp_kind = "capture_started"
        capture = SimpleNamespace(
            capture=AsyncMock(return_value=sample), started_at=0, published_at=0
        )
        started = time.monotonic()
        result = await agent.native_settle(
            capture,
            object(),
            None,
            started,
            started + 0.3,
            "task",
            [],
            None,
            None,
            [],
            0,
            [],
        )
        assert result is sample
        assert capture.capture.await_count == 2

        agent.prefill = SimpleNamespace(
            frames_at_s=(0, 0.01), waits_for_still_page=False, warm=Mock()
        )
        capture = SimpleNamespace(
            capture=AsyncMock(return_value=sample),
            reusable=lambda *args: True,
            target=object(),
            permission=1,
            controls=[],
        )
        monkeypatch.setattr(agent, "screen_note", AsyncMock(return_value=""))
        monkeypatch.setattr(agent, "step_request", AsyncMock(return_value={"step": 1}))
        started = time.monotonic()
        await agent.native_settle(
            capture,
            None,
            None,
            started,
            started + 0.12,
            "task",
            [],
            None,
            None,
            [],
            0,
            [],
        )
        capture.capture.assert_awaited_once()
        agent.prefill.warm.assert_called_once_with({"step": 1})

    asyncio.run(run())


@native_only
def test_failed_native_dispatch_invalidates_an_accepted_observation():
    from gateway.desktop.macos import DesktopPage

    async def run():
        page = DesktopPage.__new__(DesktopPage)
        page.screen_stream = SimpleNamespace(generation=0)
        page.action_generation = 0
        page.dispatching = False
        page.last_dispatch = 0
        page.check = lambda target: None
        page._act = AsyncMock(side_effect=RuntimeError("partial input"))
        capture = NativeCapture(page, object(), 1, lambda: True)
        capture.controls = []
        capture.action_generation = 0
        capture.published_at = time.monotonic()
        assert capture.reusable(capture.target, 1)
        with pytest.raises(RuntimeError, match="partial input"):
            await page.act(capture.target, {"action": "click"})
        assert not capture.reusable(capture.target, 1)

    asyncio.run(run())


def test_native_preview_sends_and_only_exact_request_can_adopt(monkeypatch):
    async def run():
        requests = []

        def respond(request):
            requests.append(request.method)
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "loads": [
                            {
                                "num_running_reqs": 0,
                                "num_waiting_reqs": 0,
                                "num_total_tokens": 0,
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"done ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            events = AsyncMock()
            owner = FramePrefill("http://localhost/v1", client, events)
            owner.frames_at_s = (0, 0.001)
            owner.waits_for_still_page = True
            owner.busy = AsyncMock(return_value=False)
            agent = Executor(
                "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
            )
            agent.prefill = owner
            buffer = io.BytesIO()
            Image.new("RGB", (128, 80), "black").save(buffer, "JPEG")
            shot = buffer.getvalue()
            previous = ScreenSample(shot + b" ")
            old_controls = [{"role": "button", "name": "Start"}]
            controls = [{"role": "button", "name": "Stop"}]
            agent.table = old_controls
            agent.tabs.describe_for_executor = AsyncMock(return_value="Browser")
            agent.offers = AsyncMock(return_value=("", ""))
            capture = SimpleNamespace(
                target=object(),
                permission=1,
                controls=controls,
                capture=AsyncMock(return_value=ScreenSample(shot)),
                reusable=lambda *args: True,
            )
            history = ["click 10 10"]
            now = time.monotonic()
            await agent.native_settle(
                capture,
                None,
                None,
                now,
                now + 1,
                "task",
                history,
                previous,
                None,
                [],
                0,
                [],
                old_controls,
                capture.target,
            )
            comparison, relisted = comparable_previous(
                previous, ScreenSample(shot), old_controls, controls, True
            )
            assert comparison is None and not relisted
            note = await agent.screen_note(
                ScreenSample(shot), comparison, history, None, [], 0
            )
            seen = history.copy()
            if seen and note:
                seen[-1] += f"   {note}"
            body = await agent.step_request("task", seen, shot, controls=controls)
            assert "NO EFFECT" not in str(body)
            assert agent.table is old_controls and history == ["click 10 10"]
            for _ in range(10):
                if "POST" in requests:
                    break
                await asyncio.sleep(0)
            assert "POST" in requests
            for _ in range(10):
                await asyncio.sleep(0)
            assert await owner.claim(body)
            assert owner.take(body) is not None
            await asyncio.sleep(0)
            states = [
                call.args[0]["state"]
                for call in events.await_args_list
                if call.args[0]["type"] == "draft_timing"
            ]
            assert states == ["scheduled", "sent", "first_text", "completed", "adopted"]
            owner.warm(body)
            for _ in range(10):
                await asyncio.sleep(0)
            different = {**body, "messages": [{"role": "user", "content": "different"}]}
            assert not await owner.claim(different)
            assert owner.take(different) is None
            owner.close()

    asyncio.run(run())


@native_only
def test_native_visual_comparison_does_not_encode(monkeypatch):
    from gateway.desktop.macos import NativeSample
    from gateway.executor.screen import VisualChange, classify_wait_change
    from PIL import Image

    first = NativeSample(None, 0, 70, "screen_frame")
    second = NativeSample(None, 0, 70, "screen_frame")
    first.image, second.image = object(), object()
    first.comparison_image = Image.new("RGB", (128, 80), "black")
    second.comparison_image = first.comparison_image.copy()
    assert classify_wait_change(first, second) is VisualChange.UNCHANGED
    assert "data" not in vars(first) and "data" not in vars(second)


def test_duplicate_partial_keeps_speculation():
    from gateway.session.listen_ahead import ListenAhead

    async def run():
        seam = ListenAhead(SimpleNamespace(samples={}))
        seam.partial_text = "open the page"
        owner = seam.native_prefill = Mock()
        await seam.partial(" Open the page ")
        owner.close.assert_not_called()

    asyncio.run(run())


def test_native_listen_policy_and_hosted_budget(monkeypatch):
    from gateway.executor.prefill import HostedDraft
    from gateway.session import listen_ahead
    from gateway.session.gateway import native_listen_policy

    assert native_listen_policy(True, True, "http://localhost:8000/v1") == (True, False)
    assert native_listen_policy(True, False, "https://api.example.com/v1") == (
        False,
        False,
    )
    assert native_listen_policy(True, True, "https://api.example.com/v1") == (
        False,
        True,
    )
    monkeypatch.setattr(listen_ahead, "MACOS", True)

    async def run():
        sent = asyncio.Queue()

        async def respond(request):
            await sent.put(request.method)
            await asyncio.Future()

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            gateway = SimpleNamespace(
                samples={}, task=None, executor=None, close_screen=Mock()
            )
            seam = listen_ahead.ListenAhead(gateway)
            monkeypatch.setattr(seam, "can_draft", lambda text: True)

            async def plan(text):
                owner = seam.native_prefill = HostedDraft(
                    "https://api.example.com/v1", client, AsyncMock()
                )
                owner.warm(
                    {"model": "test", "messages": [{"role": "user", "content": text}]},
                    origin="listen_ahead",
                )

            monkeypatch.setattr(seam, "plan_partials", plan)
            seam.start_utterance()
            seam.native_prefill = HostedDraft(
                "https://api.example.com/v1", client, AsyncMock()
            )
            seam.native_prefill.warm(
                {"model": "test", "messages": [{"role": "user", "content": "unsent"}]},
                origin="listen_ahead",
            )
            seam.reset()
            await seam.partial("first")
            assert await asyncio.wait_for(sent.get(), 1) == "POST"
            await seam.partial("stop")
            await seam.partial("corrected request")
            await asyncio.sleep(0)
            assert sent.empty()  # Stop/reset did not restore the budget.
            seam.start_utterance()
            await seam.partial("next utterance")
            assert await asyncio.wait_for(sent.get(), 1) == "POST"
            seam.reset(
                keep=listen_ahead.Draft(
                    "next utterance", native_prefill=seam.native_prefill
                )
            )
            await seam.partial("correction after handoff")
            await asyncio.sleep(0)
            assert sent.empty()
            seam.reset()

    asyncio.run(run())


def test_unsupported_native_mode_starts_no_listen_work(monkeypatch):
    from gateway.session import gateway

    async def run():
        monkeypatch.setattr(gateway, "MACOS", True)
        monkeypatch.setattr(gateway, "LISTEN_PREFILL", True)
        monkeypatch.setattr(gateway, "LISTEN_AHEAD", True)
        for style, anthropic in (("tools", False), ("line", True)):
            monkeypatch.setattr(gateway, "STYLE", style)
            monkeypatch.setattr(
                gateway,
                "model_profile",
                lambda model: SimpleNamespace(anthropic_api=anthropic),
            )
            session = gateway.Gateway()
            try:
                assert not session.listen_prefill
                assert session.listen_ahead is None and session.partials is None
            finally:
                await session.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("post_action", [False, True])
@pytest.mark.parametrize("matches", [False, True])
def test_first_reply_is_independent_of_post_action(monkeypatch, post_action, matches):
    from gateway.executor import browser
    from gateway.executor.requests import line_body

    monkeypatch.setattr(browser, "DRAFT_STEPS", post_action)
    monkeypatch.setattr(browser, "MACOS", False)
    monkeypatch.setattr(browser, "DESKTOP", False)

    async def run():
        requests = []

        def respond(request):
            requests.append(request.method)
            if request.method == "GET":
                return httpx.Response(200, json={"loads": []})
            n = requests.count("POST")
            return httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"reply '
                    + str(n)
                    + '"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                ),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent = Executor(
                "http://localhost/v1", "test", Tabs([Mock()]), AsyncMock(), AsyncMock()
            )
            agent.first_prefill = FramePrefill(agent.base_url, client, AsyncMock())
            agent.first_prefill.busy = AsyncMock(return_value=False)
            first = agent.first_prefill
            body = agent.request(line_body("test", "image", "first", "system"))
            first.warm(body, origin="listen_ahead")
            assert await first.claim(body)
            async with agent.prefilling(client):
                post = agent.prefill
                assert (post is not None) == post_action
                text = "first" if matches else "changed"
                reply = "".join(
                    [
                        part
                        async for part in agent.deltas(client, "image", text, "system")
                    ]
                )
                assert reply == ("reply 1" if matches else "reply 2")
                assert agent.prefill is post
                if post:
                    post.busy = AsyncMock(return_value=False)
                    second = agent.request(
                        line_body("test", "image", "second", "system")
                    )
                    post.warm(second)
                    assert await post.claim(second)
                before = requests.count("POST")
                reply = "".join(
                    [
                        part
                        async for part in agent.deltas(
                            client, "image", "second", "system"
                        )
                    ]
                )
                assert reply == "reply " + str(before if post else before + 1)

    asyncio.run(run())


def test_listen_qualification_exposure():
    from scripts.qualify_pipeline import exposure, token_usage, work_summary

    events = [
        {"type": "draft_timing", "origin": "listen_prefill", "state": "sent"},
        {
            "type": "observation_timing",
            "reused": True,
            "stream_reads": 2,
            "stream_starts": 1,
        },
    ]
    assert exposure(events, "workflow", "M4", {}, "B")["status"] == "PASS"
    assert exposure(events, "workflow", "M4", {}, "A")["status"] == "FAIL"
    ahead = [
        {"type": "draft_timing", "origin": "listen_ahead", "state": "sent"},
        events[1],
    ]
    assert (
        exposure(ahead, "workflow", "M4", {}, "C", "scripted")["status"]
        == "NOT_EXERCISED"
    )
    assert exposure(ahead, "workflow", "M4", {}, "C", "real")["status"] == "PASS"
    assert token_usage([{"usage": None}])["cached_tokens"]["total"] is None
    work = work_summary(
        [
            {
                "events": [
                    {"type": "capture_timing", "capture_ms": None},
                    {"type": "capture_timing", "capture_ms": 0},
                ]
            }
        ]
    )["native_work"]
    assert work["capture_ms"] == 0
    assert work["materialization_ms"] is None


def test_qualification_compares_only_the_latest_action_note():
    import hashlib
    import json

    from gateway.executor.browser import changed_line
    from gateway.executor.screen import history_parts

    from scripts.qualify_pipeline import GATEWAY_BOOTSTRAP

    source = GATEWAY_BOOTSTRAP.split("def request_parts(body):", 1)[1].split(
        "def measured_warm", 1
    )[0]
    namespace = {
        "hashlib": hashlib,
        "json": json,
        "changed_line": changed_line,
        "history_parts": history_parts,
    }
    exec("def request_parts(body):" + source, namespace)
    parts = namespace["request_parts"]

    def body(latest):
        text = (
            "Actions already done for what the user now says:\n"
            "click 1 2   NO EFFECT: earlier\n" + latest
        )
        return {
            "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]
        }

    assert parts(body("click 3 4"))[1] is None
    assert parts(body("click 3 4   NO EFFECT: now"))[1] is not None
    assert (
        parts(body("click 3 4   NO EFFECT: now"))[1]
        != parts(body("click 3 4   NO EFFECT: changed"))[1]
    )


@pytest.mark.parametrize("baseline", [True, False])
def test_qualification_first_text_instruments_only_the_baseline(baseline):
    import contextvars
    import json
    from contextlib import asynccontextmanager

    from scripts.qualify_pipeline import GATEWAY_BOOTSTRAP

    @asynccontextmanager
    async def model_call(kind):
        yield "call"

    async def lines(reply):
        for line in reply:
            yield line

    request_module = SimpleNamespace(model_call=model_call, sse_lines=lines)
    if not baseline:
        request_module.MODEL_TIMING = object()
    source = GATEWAY_BOOTSTRAP.split("model_call = request_module.model_call", 1)[
        1
    ].split("from gateway import server", 1)[0]
    namespace = {
        "request_module": request_module,
        "contextvars": contextvars,
        "asynccontextmanager": asynccontextmanager,
        "time": time,
        "json": json,
    }
    exec("model_call = request_module.model_call" + source, namespace)

    async def run():
        async with request_module.model_call("step"):
            result = [
                line
                async for line in request_module.sse_lines(
                    [
                        "data: invalid",
                        'data: {"choices":[{"delta":{"content":"hello"}}]}',
                    ]
                )
            ]
            assert len(result) == 2
            assert ("call" in namespace["first_text"]) is baseline
            assert (request_module.sse_lines is lines) is not baseline
        assert not namespace["first_text"]
        assert not namespace["call_starts"]

    asyncio.run(run())


@native_only
def test_stream_qualification_compares_images_from_the_same_source(monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path

    from scripts import qualify_stream

    class Sample:
        def __init__(self, content):
            self.content = content

        def same_image(self, previous):
            return self.content == previous.content

    clock = [0.0]
    frames = iter(
        [("one_shot", "x"), ("stream", "a"), ("stream", "a"), ("stream", "b")]
        + [("stream", "b")] * 5
        + [("one_shot", "y"), ("one_shot", "z")]
    )
    references = []
    page = Mock()
    page.foreground.return_value = SimpleNamespace(pid=123)
    page.screen_stream = SimpleNamespace(
        generation=0, output=None, condition=nullcontext()
    )
    page.stop_capture = AsyncMock()
    fixture = Mock(pid=123)
    fixture.poll.return_value = None

    def launch(arguments):
        Path(arguments[arguments.index("--state") + 1]).touch()
        return fixture

    def screenshot(*args, **kwargs):
        source, content = next(frames)
        kwargs["timings"]["capture_source"] = source
        if len(references) == 9:
            assert references[0]() is None
        sample = Sample(content)
        references.append(weakref.ref(sample))
        return sample

    async def to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    async def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(qualify_stream, "DesktopPage", Mock(return_value=page))
    monkeypatch.setattr(qualify_stream, "InputMonitor", Mock())
    monkeypatch.setattr(qualify_stream, "subprocess", SimpleNamespace(Popen=launch))
    monkeypatch.setattr(qualify_stream, "screenshot", screenshot)
    monkeypatch.setattr(
        qualify_stream, "asyncio", SimpleNamespace(to_thread=to_thread, sleep=sleep)
    )
    monkeypatch.setattr(
        qualify_stream,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], process_time=lambda: 0),
    )
    result = asyncio.run(qualify_stream.measure(1.05))
    assert result["stream_content_changes"] == 1
    assert result["one_shot_content_changes"] == 1
    assert result["content_changes"] == 2
    page.stop_capture.assert_awaited_once()


def test_late_diagnostics_remain_with_their_original_trial(tmp_path):
    import json

    from scripts.qualify_pipeline import collect_diagnostics

    path = tmp_path / "diagnostics.jsonl"
    collection = {"offset": 0, "turns": {}}
    first, second = {"events": []}, {"events": []}

    def append(turn, at, state):
        with path.open("a") as output:
            output.write(
                json.dumps(
                    {
                        "turn": turn,
                        "observed_ns": at,
                        "event": {"type": "draft_timing", "state": state},
                    }
                )
                + "\n"
            )

    append("first", 10, "sent")
    collect_diagnostics(path, collection, first, 0, 20)
    append("first", 30, "cancelled")
    append("second", 35, "sent")
    collect_diagnostics(path, collection, second, 25, 40)
    assert [event["state"] for event in first["events"]] == ["sent", "cancelled"]
    assert [event["state"] for event in second["events"]] == ["sent"]


def test_scripted_requests_follow_fixture_state_not_request_count():
    from scripts.qualify_pipeline import scripted_fixture_response

    initial = "Controls: Advance SGLiveStage0"
    first = scripted_fixture_response("mixed_wait", initial, [250, 300])
    assert first == scripted_fixture_response("mixed_wait", initial, [250, 300])
    assert first.endswith("wait\n")
    assert (
        scripted_fixture_response("mixed_wait", "SGLivePending", [250, 300]) == "wait\n"
    )
    assert scripted_fixture_response(
        "mixed_wait", "SGLiveStage1", [250, 300]
    ).startswith("done ")
    assert first == scripted_fixture_response("mixed_wait", initial, [250, 300])
