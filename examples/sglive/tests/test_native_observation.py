"""Behavior of native capture leases and shared speculative observation scheduling."""

import asyncio
import io
import sys
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.desktop.observation import NativeCapture
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.screen import ScreenSample, StreamEvidence, comparable_previous
from gateway.executor.tabs import Tabs
from PIL import Image

native_only = pytest.mark.skipif(
    sys.platform != "darwin", reason="PyObjC capture adapter"
)


@native_only
def test_listen_evidence_uses_only_confirmed_metadata():
    from gateway.desktop.screen_stream import ScreenStream
    from gateway.session.speech import Speech

    stream = ScreenStream.__new__(ScreenStream)
    stream.lock = threading.Lock()
    stream.condition = threading.Condition()
    stream.generation = stream.stream_generation = 1
    stream.starts = 1
    key = (1, (0, 0, 100, 100), (100, 100))
    stream.key = (*key, ())
    output = SimpleNamespace(
        latest=SimpleNamespace(acquired_at=10.0),
        latest_idle_at=10.5,
        discontinuities=0,
    )
    stream.output = output

    class Page:
        def listen_evidence(self, at):
            return stream.evidence_at(key, at)

    assert Speech.listen_status(None, Page(), 10.5) == (True, True)
    # A later idle callback cannot prove stability at an earlier onset.
    assert Speech.listen_status(None, Page(), 10.1) == (None, None)
    output.latest = SimpleNamespace(acquired_at=10.6)
    output.latest_idle_at = None
    assert Speech.listen_status(None, Page(), 10.5) == (None, None)
    assert Speech.listen_status(None, Page(), 10.6) == (True, False)
    stream.lock.acquire()
    try:
        assert Speech.listen_status(None, Page(), 10.6) == (None, None)
    finally:
        stream.lock.release()
    stream.generation = 2
    assert Speech.listen_status(None, Page(), 10.6) == (False, False)

    from gateway.desktop.macos import DesktopPage

    page = DesktopPage.__new__(DesktopPage)
    page.screen_stream = stream
    page.monitor = SimpleNamespace(generation=3)
    target = SimpleNamespace(
        generation=3, display_id=key[0], display=key[1], image_size=key[2]
    )
    page.last_look = target, []
    stream.generation = 1
    assert Speech.listen_status(None, page, 10.6) == (True, False)
    page.monitor.generation += 1
    assert Speech.listen_status(None, page, 10.6) == (None, None)
    page.monitor.generation = 3
    stream.key = (2, *key[1:], ())
    assert Speech.listen_status(None, page, 10.6) == (None, None)
    stream.output = None
    assert Speech.listen_status(None, page, 10.6) == (False, False)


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
    output.latest_idle_at = time.monotonic()
    evidence = capture.frame((1,), discover, 0, deadline, generation)[2]
    assert evidence.confirmed_at == output.latest_idle_at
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
    output.latest = native.StreamFrame(time.monotonic(), Buffer())

    def replace_during_materialization(buffer):
        output.latest = native.StreamFrame(time.monotonic(), Buffer())
        output.latest_idle_at = time.monotonic()
        return owned

    capture.cgimage = replace_during_materialization
    assert capture.frame((1,), discover, 0, deadline, generation)[2] is None
    expired = capture.invalidate()
    assert capture.frame((1,), discover, 0, deadline, capture.generation)[0] is owned
    capture.close(expired)
    assert capture.frame((1,), discover, 0, deadline, capture.generation)[0] is owned
    capture.cgimage = materialize
    before = capture.frame((1,), discover, 0, deadline, capture.generation)[2]
    capture.close(capture.generation)
    after = capture.frame((1,), discover, 0, deadline, capture.generation)[2]
    assert before.identity != after.identity
    capture.close()
    with pytest.raises(TimeoutError):
        capture.frame((1,), discover, 0, deadline, generation)
    assert len(discoveries) == 3


@native_only
def test_complete_frame_does_not_inherit_idle_confirmation(monkeypatch):
    from gateway.desktop import screen_stream as native

    output = native.ScreenOutput.alloc().init()
    output.condition = native.threading.Condition()
    output.latest = output.latest_idle_at = None
    output.status_counts = native.Counter()
    output.raw_callbacks = output.valid_complete_callbacks = output.discontinuities = 0
    monkeypatch.setattr(native.CM, "CMSampleBufferIsValid", lambda sample: True)
    monkeypatch.setattr(
        native.CM,
        "CMSampleBufferGetSampleAttachmentsArray",
        lambda sample, _: [{native.SC.SCStreamFrameInfoStatus: sample.status}],
    )
    monkeypatch.setattr(
        native.CM,
        "CMSampleBufferGetPresentationTimeStamp",
        lambda sample: SimpleNamespace(
            flags=native.CM.kCMTimeFlags_Valid, seconds=sample.at
        ),
    )
    monkeypatch.setattr(
        native.CM, "CMTimeGetSeconds", lambda timestamp: timestamp.seconds
    )
    monkeypatch.setattr(
        native.CM, "CMClockGetTime", lambda clock: SimpleNamespace(seconds=10)
    )
    monkeypatch.setattr(
        native.CM, "CMSampleBufferGetImageBuffer", lambda sample: sample
    )
    callback = output.stream_didOutputSampleBuffer_ofType_
    callback(
        None,
        SimpleNamespace(status=native.SC.SCFrameStatusComplete, at=8),
        native.SC.SCStreamOutputTypeScreen,
    )
    callback(
        None,
        SimpleNamespace(status=native.SC.SCFrameStatusIdle, at=9),
        native.SC.SCStreamOutputTypeScreen,
    )
    assert output.latest_idle_at is not None
    callback(
        None,
        SimpleNamespace(status=native.SC.SCFrameStatusComplete, at=10),
        native.SC.SCStreamOutputTypeScreen,
    )
    assert output.latest_idle_at is None


def test_cancelled_capture_cannot_publish():
    async def run():
        async def slow(*args, **kwargs):
            await asyncio.sleep(1)

        page = SimpleNamespace(
            screen_stream=SimpleNamespace(generation=0),
            action_generation=0,
            dispatching=False,
            rebuilt_page=None,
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
            rebuilt_page=None,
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
            agent.offers = AsyncMock(return_value=("", "", ""))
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
    from gateway.session import gateway, listen_ahead

    policy = gateway.Gateway.__new__(gateway.Gateway)
    monkeypatch.setattr(gateway, "LISTEN_PREFILL", True)
    for mode, url, expected in (
        ("off", "http://localhost:8000/v1", False),
        ("auto", "http://localhost:8000/v1", True),
        ("auto", "http://192.168.1.10:8000/v1", False),
        ("on", "http://192.168.1.10:8000/v1", True),
        ("auto", "https://api.example.com/v1", False),
        ("on", "https://api.example.com/v1", True),
    ):
        monkeypatch.setattr(
            gateway,
            "settings",
            gateway.settings.model_copy(update={"listen_prefill": mode}),
        )
        monkeypatch.setattr(gateway, "VISION_URL", url)
        assert policy.listen_prefill_requested() is expected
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


@pytest.mark.parametrize(
    ("supported", "ahead", "mode", "continuation"),
    [
        (True, True, "prefill", None),
        (False, True, "ahead", "segmented"),
        (False, True, "ahead", "carried"),
        (False, False, "none", None),
    ],
)
def test_listen_prefill_scheduling(monkeypatch, supported, ahead, mode, continuation):
    from gateway.session import gateway, speech

    monkeypatch.setattr(gateway, "MACOS", True)
    monkeypatch.setattr(speech, "MACOS", True)
    monkeypatch.setattr(speech, "STYLE", "line")
    monkeypatch.setattr(gateway, "STYLE", "line")
    monkeypatch.setattr(gateway, "LISTEN_AHEAD", ahead)
    monkeypatch.setattr(gateway, "VISION_URL", "http://localhost:8000/v1")
    monkeypatch.setattr(gateway, "LISTEN_PREFILL", True)
    monkeypatch.setattr(
        gateway, "model_profile", lambda model: SimpleNamespace(anthropic_api=False)
    )
    monkeypatch.setattr(
        gateway, "supports_listen_prefill", AsyncMock(return_value=supported)
    )

    async def run():
        session = gateway.Gateway()
        session.clients.add(Mock())
        session.hooks = Mock(hears_user=False)
        session.broadcast = AsyncMock()
        session.start_connecting = Mock()
        page = Mock(
            screen_stream=SimpleNamespace(generation=1), stop_capture=AsyncMock()
        )
        session.make_executor = Mock(
            return_value=SimpleNamespace(
                page=page,
                base_url="http://localhost/v1",
                key_variable="VISION_API_KEY",
                emit=AsyncMock(),
            )
        )
        session.prefill_native = AsyncMock()
        session.transcribe = AsyncMock(return_value="")
        if session.partials:
            session.partials.feed = Mock(wraps=session.partials.feed)
        configured = session.listen_ahead, session.partials
        try:
            await session.discover_listen_prefill()
            await session.on_mic(bytes([208, 7]) * 2048)
            assert session.hearing.listen_mode == mode
            session.listen_prefill = not supported
            await session.on_mic(bytes([208, 7]) * 2048)
            assert session.hearing.listen_mode == mode
            assert (session.listen_ahead, session.partials) == configured
            if mode == "prefill":
                assert not session.partials or not session.partials.feed.called
            elif mode == "ahead":
                session.partials.feed.assert_called()
                previous = session.hearing
                session.partials.heard_s = 4.0
                start_utterance = Mock(wraps=session.listen_ahead.start_utterance)
                session.listen_ahead.start_utterance = start_utterance
                if continuation == "segmented":
                    segment_from, segment_seconds = (
                        speech.SEGMENT_FROM_S,
                        speech.SEGMENT_S,
                    )
                    session.locked_task = Mock(return_value=Mock())
                    session.note_input = Mock()
                    session.hear_next = Mock()
                    monkeypatch.setattr(speech, "SEGMENT_FROM_S", 0.1)
                    monkeypatch.setattr(speech, "SEGMENT_S", 0.2)
                    await session.on_mic(bytes([208, 7]) * 2048)
                    session.locked_task = Mock(return_value=None)
                    monkeypatch.setattr(speech, "SEGMENT_FROM_S", segment_from)
                    monkeypatch.setattr(speech, "SEGMENT_S", segment_seconds)
                else:
                    session.speech.clear()
                    session.pending = asyncio.create_task(asyncio.Event().wait())
                    session.pending_audio = bytes([208, 7]) * 2048
                    session.pending_text = None
                    await session.on_mic(bytes([208, 7]) * 2048)
                assert session.hearing is not previous
                assert session.hearing.listen_started_at == previous.listen_started_at
                starts = [
                    call.args[0]
                    for call in session.broadcast.await_args_list
                    if call.args[0].get("state") == "listen_started"
                ]
                assert len(starts) == 1
                assert starts[0]["listen_id"] == int(previous.listen_started_at * 1e9)
                assert session.hearing.listen_mode == "ahead"
                start_utterance.assert_called_once()
                assert session.partials.heard_s == 0.0
                for _ in range(8):
                    await session.on_mic(bytes([208, 7]) * 2048)
                assert 1.0 <= session.partials.heard_s < 1.2
                await session.partials.job
                session.transcribe.assert_awaited()
            if mode == "prefill":
                from gateway.session import routing

                monkeypatch.setattr(routing, "SPECULATE", False)
                monkeypatch.setattr(routing, "MACOS", True)
                monkeypatch.setattr(
                    routing,
                    "route_request",
                    AsyncMock(return_value={"action": "ignore"}),
                )
                session.tabs = Tabs([Mock(url="http://site/")])
                session.transcribe = AsyncMock(return_value="open settings")
                session.model_answered = AsyncMock()
                session.screen_for_router = AsyncMock(return_value=None)
                part = session.hearing
                for _ in range(8):
                    await session.on_mic(bytes(4096))
                await part.job
                routing.route_request.assert_awaited_once()
                assert session.listen_ahead is configured[0]
        finally:
            session.drop_speech()
            await session.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("frames", "submission"),
    [
        ([(10, 9, 10, 1, "a")], 1),
        ([(10 + i / 8, 10, 10 + i / 8, 1, "a") for i in range(4)], 4),
        (
            [
                (10 + i / 8, 10 + i / 8, 10 + i / 8, 1, "a" if i < 2 else "b")
                for i in range(6)
            ],
            6,
        ),
        ([(10 + i / 8, 10, 10, 1, "a") for i in range(5)], None),
        (
            [
                (10 + i / 8, 10 + i / 8, 10 + i / 8, 1 if i < 2 else 2, "a")
                for i in range(6)
            ],
            6,
        ),
        ([(10 + i / 8, 10 + i / 8, 10 + i / 8, "one_shot", "a") for i in range(4)], 4),
        (
            [
                (10 + i / 8, 10 + i / 8, 10 + i / 8, 1 if i < 2 else "one_shot", "a")
                for i in range(6)
            ],
            6,
        ),
    ],
    ids=[
        "fresh_idle",
        "cold",
        "changing",
        "stale",
        "discontinuity",
        "one_shot",
        "source_change",
    ],
)
def test_native_listen_stability(monkeypatch, frames, submission):
    from gateway.session import speech

    clock, captured, submitted = [0.0], [], []
    monkeypatch.setattr(speech, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(speech, "LISTEN_PREFILL_PERIOD_S", 0)

    async def run():
        page = Mock(screen_stream=SimpleNamespace(generation=1))
        page.foreground.return_value = SimpleNamespace(image_size=(10, 10))
        target = page.foreground.return_value

        async def capture(target, deadline):
            if len(captured) == len(frames):
                session.speech = []
                raise TimeoutError
            now, acquired, confirmed, identity, image = frames[len(captured)]
            clock[0] = now
            captured.append(image)
            return SimpleNamespace(
                acquired_at=acquired,
                timestamp_kind=(
                    "capture_started" if identity == "one_shot" else "screen_frame"
                ),
                stream_evidence=StreamEvidence((identity,), confirmed),
                capture_identity=(identity,),
                data=b"image",
                image=image,
                same_image=lambda other: other.image == image,
            )

        page.capture_sample = capture
        page.check = Mock()
        session = SimpleNamespace(
            speech=[b"speech"],
            clients=True,
            silence_s=0,
            native_listen_eligible=lambda part: True,
            typed_target=None,
            input_target=None,
            may_stand_alone=lambda mode: True,
            look_head=lambda lines: "",
        )
        part = SimpleNamespace(
            listen_lease=(page, 1), listen_mode="prefill", listen_cutoff=False
        )
        screen = SimpleNamespace(
            camera=SimpleNamespace(),
            head="",
            sent=0,
            failed=False,
            load_attempts=0,
            native_body=AsyncMock(return_value={}),
        )

        async def warm(body, eligible):
            assert eligible()
            submitted.append(len(captured))
            screen.sent = 1

        screen.warm_native = warm
        await speech.Speech.prefill_native(session, part, screen)
        assert submitted == ([] if submission is None else [submission])
        assert screen.native_body.await_count == len(submitted)
        if submitted:
            assert screen.camera.image_size == target.image_size

    asyncio.run(run())


@pytest.mark.parametrize(
    "outcome",
    [
        "final",
        "resume",
        "front",
        "microphone",
        "handoff",
        "replan",
        "new_generation",
        "before_routing",
        "carried",
        "carried_sent",
        "carried_changed_question",
        "discard_sent",
        "segmented",
        "cutoff_unsent",
        "cutoff_sent",
    ],
)
def test_listen_capture_follows_utterance_ownership(monkeypatch, outcome):
    from gateway.session import speech
    from gateway.session.gateway import Gateway

    monkeypatch.setattr(speech, "MACOS", True)

    async def run():
        session = Gateway()
        session.listen_prefill = True
        session.clients.add(Mock())
        session.hooks = Mock(hears_user=False)
        session.broadcast = AsyncMock()
        session.start_connecting = Mock()
        stream = SimpleNamespace(generation=1)
        stopped = []

        async def finish_stop():
            pass

        def stop_capture(generation):
            if generation == stream.generation:
                stopped.append(generation)
                stream.generation += 1
            return finish_stop()

        page = Mock(screen_stream=stream, stop_capture=stop_capture)
        camera = SimpleNamespace(
            page=page,
            base_url="http://localhost/v1",
            key_variable="VISION_API_KEY",
            emit=AsyncMock(),
        )
        session.make_executor = Mock(return_value=camera)
        started, cancelled, transcript = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )

        async def prefill(part, screen):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def transcribe(audio):
            await transcript.wait()
            return ""

        session.prefill_native = prefill
        session.transcribe = transcribe
        loud = bytes([208, 7]) * 2048
        await session.on_mic(loud)
        part = session.hearing
        await started.wait()
        assert part.listen_lease == (page, 1)
        if outcome in ("cutoff_unsent", "cutoff_sent"):
            job, screen = part.listen_job, part.listen_screen
            if outcome == "cutoff_sent":
                screen.sent = 1
            await session.on_mic(bytes(4096))
            assert not part.listen_cutoff
            await session.on_mic(bytes(4096))
            assert part.listen_cutoff
            if outcome == "cutoff_sent":
                await asyncio.sleep(0)
                assert not cancelled.is_set() and part.listen_job is job
            else:
                await asyncio.gather(job, return_exceptions=True)
                assert cancelled.is_set()
            for _ in range(3):
                await session.on_mic(bytes(4096))
            if outcome == "cutoff_sent":
                assert not cancelled.is_set() and part.listen_job is job
                assert part.take_listen_capture(page) == 1
            part.release_listen()
            await asyncio.gather(job, return_exceptions=True)
            assert cancelled.is_set()
            assert stopped == ([] if outcome == "cutoff_sent" else [1])
            transcript.set()
            if session.pending:
                await asyncio.gather(session.pending, return_exceptions=True)
        elif outcome in ("handoff", "replan"):
            executor = Executor("", "test", Tabs([page]), AsyncMock(), AsyncMock())
            executor.listen_capture_owner = part
            monkeypatch.setattr("gateway.executor.browser.MACOS", True)
            monkeypatch.setattr("gateway.executor.browser.DRAFT_STEPS", False)
            async with executor.prefilling(session.http):
                assert executor.capture_generation == 1
                assert part.listen_lease is None
                if outcome == "replan":
                    part.reclaim_listen_capture(executor, page)
                    assert part.listen_lease == (page, 1)
                    assert executor.capture_generation is None
                else:
                    part.release_listen()
                assert not stopped
            if outcome == "replan":
                assert not stopped
                replacement = Executor(
                    "", "test", Tabs([page]), AsyncMock(), AsyncMock()
                )
                replacement.listen_capture_owner = part
                async with replacement.prefilling(session.http):
                    assert replacement.capture_generation == 1
                    assert part.listen_lease is None
            assert stopped == [1]
        elif outcome == "segmented":
            screen, job = part.listen_screen, part.listen_job
            screen.sent = 1
            monkeypatch.setattr(speech, "SEGMENT_FROM_S", 0.1)
            monkeypatch.setattr(speech, "SEGMENT_S", 0.2)
            session.locked_task = Mock(return_value=Mock())
            session.note_input = Mock()
            session.hear_next = Mock()
            await session.on_mic(loud)
            await session.on_mic(loud)
            assert session.hearing.before is part
            assert part in session.heard
            assert part.listen_screen is screen and part.listen_job is job
            assert part.listen_lease == (page, 1)
            assert session.hearing.listen_screen is None
            session.drop_heard()
            await asyncio.gather(job, return_exceptions=True)
            assert cancelled.is_set() and stopped == [1]
            session.drop_speech()
        elif outcome == "discard_sent":
            job = part.listen_job
            part.listen_screen.sent = 1
            for _ in range(2):
                await session.on_mic(bytes(4096))
            session.hold(source="text")
            await asyncio.gather(job, return_exceptions=True)
            assert cancelled.is_set() and stopped == [1]
            session.drop_speech()
            assert stopped == [1]
        elif outcome in ("carried", "carried_sent", "carried_changed_question"):
            screen, prefill_job = part.listen_screen, part.listen_job
            if outcome != "carried":
                screen.sent = 1
            for _ in range(5):
                await session.on_mic(bytes(4096))
            if outcome == "carried":
                await cancelled.wait()
            job = part.job
            if outcome == "carried_changed_question":
                session.current_question_id = Mock(return_value=999)
            elif outcome == "carried_sent":
                session.tabs = Tabs([page])
                session.executor = SimpleNamespace(may_act=Mock())
            await session.on_mic(loud)
            owner = session.hearing
            await asyncio.gather(job, return_exceptions=True)
            if outcome == "carried_sent":
                assert (
                    owner.lead
                    and owner.listen_mode == "prefill"
                    and owner.listen_cutoff
                )
                assert owner.listen_screen is screen and owner.listen_job is prefill_job
                assert owner.listen_lease == (page, 1)
                assert (
                    part.listen_screen is part.listen_job is part.listen_lease is None
                )
                assert not cancelled.is_set() and not stopped
                assert owner.take_listen_capture(page) == 1
            else:
                assert owner.listen_screen is owner.listen_job is None
                assert bool(owner.lead) is (outcome == "carried")
                assert stopped == ([] if outcome == "carried" else [1])
            session.drop_speech()
            await asyncio.gather(prefill_job, return_exceptions=True)
            assert cancelled.is_set()
            if outcome == "carried_sent":
                assert not stopped
            else:
                assert stopped == [1]
        elif outcome == "before_routing":
            final = asyncio.Event()
            final.set()
            part.audio = loud
            session.hear(part, final)
            job = session.pending
            session.speech.clear()
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            assert stopped == [1]
        elif outcome == "microphone":
            await session.hold_microphone(True)
            assert stopped == [1]
        else:
            if outcome == "front":
                session.hooks.hears_user = True
            if outcome == "new_generation":
                stream.generation = 2
                await speech.Speech.prefill_native(session, part, part.listen_screen)
                page.foreground.assert_not_called()
            for _ in range(8 if outcome == "front" else 5):
                await session.on_mic(bytes(4096))
            await asyncio.wait_for(cancelled.wait(), 2)
            if outcome == "resume":
                await session.on_mic(loud)
                assert part.listen_cutoff and part.listen_job is None
            for _ in range(8):
                await session.on_mic(bytes(4096))
            transcript.set()
            pending = session.pending
            if pending:
                await asyncio.gather(pending, return_exceptions=True)
            if outcome == "new_generation":
                assert not stopped and stream.generation == 2
            else:
                assert stopped == [1]
        await session.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "state",
    ["active", "pending", "queued", "confirmation", "dictation", "late_discovery"],
)
def test_native_listen_does_not_start_for_ineligible_speech(monkeypatch, state):
    from gateway.session import speech
    from gateway.session.gateway import Gateway

    monkeypatch.setattr(speech, "MACOS", True)

    async def run():
        session = Gateway()
        session.listen_prefill = state != "late_discovery"
        session.clients.add(Mock())
        session.hooks = Mock(hears_user=False)
        session.broadcast = AsyncMock()
        session.start_connecting = Mock()
        session.make_executor = Mock()
        blocker = asyncio.create_task(asyncio.Event().wait())
        try:
            if state == "active":
                session.task = blocker
            elif state == "pending":
                session.pending = blocker
            elif state == "queued":
                session.heard.append(Mock())
            elif state == "confirmation":
                session.pending_confirm = blocker
            elif state == "dictation":
                session.dictating = True
            loud = bytes([208, 7]) * 2048
            await session.on_mic(loud)
            session.listen_prefill = True
            await session.on_mic(loud)
            session.make_executor.assert_not_called()
            assert session.hearing.listen_lease is None
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            session.heard.clear()
            session.drop_speech()
            await session.http.aclose()

    asyncio.run(run())


def test_listen_capability_recovers_once_after_vision_answers(monkeypatch):
    from gateway.session import gateway

    async def run():
        session = gateway.Gateway()
        session.listen_prefill_eligible = Mock(return_value=True)
        session.broadcast = AsyncMock()
        probe = AsyncMock(side_effect=[False, True])
        monkeypatch.setattr(gateway, "supports_listen_prefill", probe)
        discovery = asyncio.create_task(
            session.discover_listen_prefill(wait_for_ready=True)
        )
        try:
            await asyncio.sleep(0)
            assert probe.await_count == 1 and not session.listen_prefill
            await session.model_answered("router", is_warm=True)
            await session.model_answered("executor")
            await asyncio.sleep(0)
            assert probe.await_count == 1
            await session.model_answered("executor", is_warm=True)
            await asyncio.wait_for(discovery, 1)
            assert session.listen_prefill and probe.await_count == 2
            await session.model_answered("executor", is_warm=True)
            assert probe.await_count == 2
        finally:
            discovery.cancel()
            await asyncio.gather(discovery, return_exceptions=True)
            await session.http.aclose()

    asyncio.run(run())


def test_listen_qualification_links_speech_end_and_action(monkeypatch, tmp_path):
    import json
    from dataclasses import replace

    from gateway.executor.requests import TURN, model_call
    from gateway.session import gateway, speech

    log = tmp_path / "session.jsonl"
    monkeypatch.setattr(gateway, "SESSION_LOG", log)
    monkeypatch.setattr(gateway, "DESKTOP", True)
    monkeypatch.setattr(gateway, "DUMP_DIR", None)
    settings = gateway.settings.model_copy(update={"session_log_dir": str(tmp_path)})
    monkeypatch.setattr(gateway, "settings", settings)
    monkeypatch.setattr(speech, "settings", settings)
    monkeypatch.setattr(speech, "MACOS", True)
    monkeypatch.setattr(speech, "DESKTOP", False)

    async def run():
        session = gateway.Gateway()
        session.hooks = Mock(hears_user=False)
        session.start_connecting = Mock()
        session.handle_utterance = AsyncMock()
        try:
            await session.on_mic(bytes([208, 7]) * 2048)
            part = session.hearing
            listen_id = int(part.listen_started_at * 1e9)
            turn = TURN.get()
            # A different ambient turn must not steal the endpoint's ownership.
            TURN.set(replace(turn, listen_id=listen_id + 1))
            for _ in range(8):
                await session.on_mic(bytes(4096))
            TURN.set(replace(turn, listen_id=listen_id))
            async with model_call("step"):
                pass
            action = {
                "type": "action",
                "status": "completed",
                "native_dispatch": {"os_dispatch_ns": time.monotonic_ns()},
                "dispatch_completed_ns": time.monotonic_ns(),
            }
            await session.broadcast(action)
            assert "listen_id" not in action
            await asyncio.sleep(0)
            records = [
                json.loads(line.split(" ", 1)[1])
                for line in log.read_text().splitlines()
            ]
            for kind in ("speech_stopped", "model_call", "action"):
                assert any(
                    e["type"] == kind and e["listen_id"] == listen_id for e in records
                )
        finally:
            await session.http.aclose()

    asyncio.run(run())
