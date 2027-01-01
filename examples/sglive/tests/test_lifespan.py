"""Startup-failure and shutdown cleanup tests for gateway lifespan."""

from __future__ import annotations

import asyncio
import subprocess
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
from gateway import server
from gateway.bar.state import BarProcess
from gateway.session.gateway import Gateway


def maybe_fail(
    cond: bool, message: str, value=None, *, async_mock: bool = False
) -> Mock:
    factory = AsyncMock if async_mock else Mock
    return factory(
        side_effect=RuntimeError(message) if cond else None, return_value=value
    )


def setup_gateway(
    monkeypatch: pytest.MonkeyPatch,
    order: list[str] | None = None,
    *,
    fail_frame_loop: bool = False,
) -> tuple[Gateway, MagicMock, list[asyncio.Task[None]]]:
    gw = Gateway()
    gw.broadcast = AsyncMock()
    bar = MagicMock(pid=4242)
    bar.poll.return_value = None
    monkeypatch.setattr(BarProcess, "read_lines", Mock())
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=bar))

    async def fake_warm_up(gateway, asr_url: str, vocabulary: str) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if order is not None:
                order.append("warming")
            raise

    tasks: list[asyncio.Task[None]] = []
    real_create_task = asyncio.create_task

    def create_task(coro):
        if (
            fail_frame_loop
            and getattr(coro, "cr_code", None) is Gateway.frame_loop.__code__
        ):
            coro.close()
            raise RuntimeError("frame loop boom")
        task = real_create_task(coro)
        tasks.append(task)
        return task

    monkeypatch.setattr(server, "gateway", gw)
    monkeypatch.setattr(server, "warm_up", fake_warm_up)
    monkeypatch.setattr(server.asyncio, "create_task", create_task)
    return gw, bar, tasks


def stub_desktop(
    monkeypatch: pytest.MonkeyPatch,
    *,
    macos: bool,
    native_client: bool = False,
    stage: str = "",
    order: list[str] | None = None,
) -> tuple[Mock, ...]:
    count = 1 if macos else 2
    listeners = tuple(
        Mock(
            stop=Mock(
                side_effect=(
                    (lambda idx=i: order.append(f"listener_{idx}"))
                    if order is not None
                    else None
                )
            )
        )
        for i in range(count)
    )
    attrs = {
        "CLIENT": False,
        "DESKTOP": True,
        "MACOS": macos,
        "STATUS_BAR": True,
        "FRONT_WS": "",
        "NATIVE_CLIENT": native_client,
        "Foundation": Mock(
            NSLocale=Mock(preferredLanguages=Mock(return_value=["en-US"]))
        ),
        "DesktopPage": maybe_fail(
            stage == "desktop_page", "page", Mock(stop_capture=AsyncMock())
        ),
        "InputMonitor": maybe_fail(stage == "input_monitor", "mon", listeners[0]),
        "on_physical_input": maybe_fail(stage == "physical_input", "hook", listeners),
    }
    for name, value in attrs.items():
        monkeypatch.setattr(server, name, value, raising=False)
    return listeners


def stub_playwright(
    monkeypatch: pytest.MonkeyPatch,
    order: list[str],
    *,
    fail: str = "",
    stop_fails: bool = False,
    close_fails: bool = False,
    headed: bool = False,
    profile: bool = False,
) -> None:
    pages = [AsyncMock(on=Mock()), AsyncMock(on=Mock())]
    if fail == "goto_second_tab":
        pages[1].goto = AsyncMock(side_effect=RuntimeError("goto"))

    async def close_context() -> None:
        order.append("context")
        if close_fails:
            raise RuntimeError("context close boom")

    context = AsyncMock(
        on=Mock(),
        pages=[],
        new_page=AsyncMock(side_effect=pages),
        close=AsyncMock(side_effect=close_context),
    )
    browser = AsyncMock(
        new_context=maybe_fail(fail == "new_context", "ctx", context, async_mock=True)
    )

    async def stop_playwright() -> None:
        order.append("playwright")
        if stop_fails:
            raise RuntimeError("playwright stop boom")

    driver = AsyncMock(stop=AsyncMock(side_effect=stop_playwright))
    driver.chromium.launch = maybe_fail(
        fail == "launch", "launch", browser, async_mock=True
    )
    driver.chromium.launch_persistent_context = AsyncMock(return_value=context)

    async def start_driver():
        await asyncio.sleep(0)
        if fail == "playwright_start":
            raise RuntimeError("start")
        return driver

    mgr = MagicMock(start=AsyncMock(side_effect=start_driver))
    attrs = {
        "CLIENT": False,
        "DESKTOP": False,
        "BROWSER_PROFILE": "/tmp/sglive-profile" if profile else None,
        "HEADED": headed,
        "STATUS_BAR": headed,
        "START_URL": "http://a.test,http://b.test" if fail else "http://a.test",
        "BAR_PACKAGES": {server.sys.platform: ()},
        "async_playwright": Mock(return_value=mgr),
    }
    for name, value in attrs.items():
        monkeypatch.setattr(server, name, value)


def track_gateway_teardown(
    monkeypatch: pytest.MonkeyPatch, gw: Gateway, order: list[str]
) -> None:
    for label, obj, attr in (
        ("stop", gw, "stop"),
        ("close_bar", gw, "close_bar"),
        ("close_front", gw, "close_front"),
        ("http", gw.http, "aclose"),
    ):
        orig = getattr(obj, attr)

        async def wrapped(*args, step=label, fn=orig) -> None:
            order.append(step)
            await fn(*args)

        monkeypatch.setattr(obj, attr, wrapped)


@pytest.mark.parametrize(
    ("macos", "stage", "error_type"),
    [
        (True, "input_monitor", RuntimeError),
        (True, "desktop_page", RuntimeError),
        (True, "native_client", ValueError),
        (False, "desktop_page", RuntimeError),
        (False, "physical_input", RuntimeError),
        (False, "frame_loop", RuntimeError),
    ],
)
def test_desktop_startup_failure_cleans_up_resources(
    monkeypatch: pytest.MonkeyPatch,
    macos: bool,
    stage: str,
    error_type: type[Exception],
) -> None:
    """macOS and Windows desktop startup failures release bar, listeners, tasks, and http."""

    async def run() -> None:
        gw, bar, tasks = setup_gateway(
            monkeypatch, fail_frame_loop=stage == "frame_loop"
        )
        listeners = stub_desktop(
            monkeypatch,
            macos=macos,
            native_client=stage == "native_client",
            stage=stage,
        )
        if stage == "native_client":
            monkeypatch.setattr(
                server, "NativeDesktopClient", Mock(side_effect=ValueError("loopback"))
            )
        with pytest.raises(error_type):
            async with server.lifespan(server.app):
                pytest.fail("startup failure should abort lifespan")
        assert tasks and all(t.done() for t in tasks)
        assert gw.bar is None and gw.tabs is None and gw.http.is_closed
        bar.wait.assert_called_once()
        stopped = (macos and stage != "input_monitor") or (
            not macos and stage == "frame_loop"
        )
        assert all(x.stop.call_count == int(stopped) for x in listeners)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("stage", "profile"),
    [
        ("playwright_start", False),
        ("launch", False),
        ("new_context", False),
        ("goto_second_tab", False),
        ("goto_second_tab", True),
        ("start_bar", False),
        ("frame_loop", False),
    ],
)
def test_browser_startup_failure_cleans_up_resources(
    monkeypatch: pytest.MonkeyPatch, stage: str, profile: bool
) -> None:
    """Browser startup failures cancel tasks, close bar, stop Playwright, and close http."""

    async def run() -> None:
        order: list[str] = []
        headed = stage in ("start_bar", "frame_loop")
        gw, bar, tasks = setup_gateway(
            monkeypatch, order, fail_frame_loop=stage == "frame_loop"
        )
        stub_playwright(monkeypatch, order, fail=stage, headed=headed, profile=profile)
        if stage == "start_bar":
            monkeypatch.setattr(gw, "start_bar", Mock(side_effect=RuntimeError("bar")))
        with pytest.raises(RuntimeError):
            async with server.lifespan(server.app):
                pytest.fail("startup failure should abort lifespan")
        assert tasks and all(t.done() for t in tasks)
        assert gw.bar is None and gw.tabs is None and gw.http.is_closed
        if stage == "frame_loop":
            bar.wait.assert_called_once()
        has_context = stage not in ("playwright_start", "launch", "new_context")
        expected = (
            ["warming"]
            + (["context"] if has_context else [])
            + (["playwright"] if stage != "playwright_start" else [])
        )
        assert order == expected
        assert gw.ready_models == ()

    asyncio.run(run())


@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize(
    "system_language, language",
    [("zh-Hans-US", "zh"), ("zh-Hant-TW", "zh"), ("en-GB", "en"), ("fr-FR", "en")],
)
def test_the_bar_follows_the_system_language_without_a_page(
    monkeypatch: pytest.MonkeyPatch,
    system_language: str,
    language: str,
    supervised: bool,
) -> None:
    async def run() -> None:
        if supervised:
            address = asyncio.get_running_loop().create_future()
            address.set_result(("ws://127.0.0.1:1/ws", {}))
            monkeypatch.setattr(server, "native_address", address)
        gw, _, _ = setup_gateway(monkeypatch)
        stub_desktop(monkeypatch, macos=True, native_client=True)
        server.Foundation.NSLocale.preferredLanguages.return_value = [
            system_language,
            "zh-Hans",
            "en",
        ]
        client = Mock(return_value=Mock(run=AsyncMock()))
        monkeypatch.setattr(server, "NativeDesktopClient", client)
        send = Mock()
        monkeypatch.setattr(BarProcess, "send", send)
        async with server.lifespan(server.app):
            await asyncio.sleep(0)
            send.assert_called_once_with({"type": "language", "language": language})
            assert client.call_args.kwargs == {"chinese": language == "zh"}
            assert gw.chinese == (language == "zh")

    asyncio.run(run())


@pytest.mark.parametrize("native_client", [False, True])
def test_desktop_normal_shutdown_preserves_order(
    monkeypatch: pytest.MonkeyPatch, native_client: bool
) -> None:
    """Desktop shutdown preserves listeners -> warming -> native_client -> stop -> bar -> frames -> front -> http."""

    async def run() -> None:
        order: list[str] = []
        gw, _, _ = setup_gateway(monkeypatch, order)
        stub_desktop(
            monkeypatch, macos=native_client, native_client=native_client, order=order
        )
        track_gateway_teardown(monkeypatch, gw, order)

        async def frame_loop() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append("frames")
                raise

        class StubNativeClient:
            def __init__(self, url: str, *, chinese: bool) -> None:
                self.url = url

            async def run(self) -> None:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    order.append("native_client")
                    raise

        monkeypatch.setattr(gw, "frame_loop", frame_loop)
        monkeypatch.setattr(server, "NativeDesktopClient", StubNativeClient)

        async with server.lifespan(server.app):
            await asyncio.sleep(0)
            gw.ready_models = ("asr",)

        assert gw.ready_models == ()
        if native_client:
            expected = [
                "listener_0",
                "warming",
                "native_client",
                "stop",
                "close_bar",
                "close_front",
                "http",
            ]
        else:
            expected = [
                "listener_0",
                "listener_1",
                "warming",
                "stop",
                "close_bar",
                "frames",
                "close_front",
                "http",
            ]
        assert order == expected
        assert gw.bar is None and gw.tabs is None and gw.http.is_closed

    asyncio.run(run())


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("headed", [False, True])
def test_only_a_visible_browser_is_drawn_at_the_scale_of_its_screenshots(
    monkeypatch: pytest.MonkeyPatch, headed: bool, profile: bool
) -> None:
    async def run() -> None:
        order: list[str] = []
        setup_gateway(monkeypatch, order)
        stub_playwright(monkeypatch, order, headed=headed, profile=profile)
        async with server.lifespan(server.app):
            driver = await server.async_playwright().start()
        launch = (
            driver.chromium.launch_persistent_context
            if profile
            else driver.chromium.launch
        )
        launch.assert_awaited_once()
        arguments = launch.await_args.kwargs["args"]
        assert ("--force-device-scale-factor=1" in arguments) is headed

    asyncio.run(run())


@pytest.mark.parametrize("failing", [None, "stop", "context", "playwright"])
def test_browser_normal_shutdown_order_and_cleanup_resilience(
    monkeypatch: pytest.MonkeyPatch, failing: str | None
) -> None:
    """Browser shutdown preserves warming -> stop -> bar -> frames -> front -> context -> playwright -> http."""

    async def run() -> None:
        order: list[str] = []
        gw, _, _ = setup_gateway(monkeypatch, order)
        stub_playwright(
            monkeypatch,
            order,
            stop_fails=failing == "playwright",
            close_fails=failing == "context",
            headed=True,
        )
        track_gateway_teardown(monkeypatch, gw, order)
        if failing == "stop":
            tracked_stop = gw.stop

            async def failing_stop(*args) -> None:
                await tracked_stop(*args)
                raise RuntimeError("stop boom")

            monkeypatch.setattr(gw, "stop", failing_stop)

        async def frame_loop() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append("frames")
                raise

        monkeypatch.setattr(gw, "frame_loop", frame_loop)
        if failing is not None:
            with pytest.raises(RuntimeError, match=f"{failing} .*boom"):
                async with server.lifespan(server.app):
                    await asyncio.sleep(0)
        else:
            async with server.lifespan(server.app):
                await asyncio.sleep(0)
        assert order == [
            "warming",
            "stop",
            "close_bar",
            "frames",
            "close_front",
            "context",
            "playwright",
            "http",
        ]
        assert gw.bar is None and gw.tabs is None and gw.http.is_closed

    asyncio.run(run())


def test_startup_failure_cancels_real_warm_up_before_closing_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real warm_up requests are cancelled before lifespan closes gateway.http."""

    async def run() -> None:
        gw = Gateway()
        gw.broadcast = AsyncMock()
        started, events = asyncio.Event(), []

        async def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": ""})
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("request_cancelled")
                raise

        gw.http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        real_aclose = gw.http.aclose

        async def tracked_aclose() -> None:
            events.append("http_aclose")
            await real_aclose()

        monkeypatch.setattr(gw.http, "aclose", tracked_aclose)

        async def fail_start():
            await asyncio.wait_for(started.wait(), timeout=2)
            raise RuntimeError("playwright boom")

        mgr = MagicMock(start=AsyncMock(side_effect=fail_start))
        for name, value in (
            ("gateway", gw),
            ("DESKTOP", False),
            ("ASR_URL", "http://127.0.0.1:8001/v1"),
            ("async_playwright", Mock(return_value=mgr)),
        ):
            monkeypatch.setattr(server, name, value)
        with pytest.raises(RuntimeError, match="playwright boom"):
            async with server.lifespan(server.app):
                pytest.fail("startup failure should abort lifespan")
        assert events == ["request_cancelled", "http_aclose"] and gw.http.is_closed

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["browser_frame_loop", "desktop_native_client"])
def test_shutdown_tolerates_previously_failed_background_task(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A background task that failed before shutdown must not crash lifespan teardown."""

    async def run() -> None:
        order: list[str] = []
        gw, bar, _ = setup_gateway(monkeypatch, order)
        failed = asyncio.Event()

        if mode == "browser_frame_loop":
            stub_playwright(monkeypatch, order, headed=True)

            async def failing_frame_loop() -> None:
                failed.set()
                raise RuntimeError("browser closed by user")

            monkeypatch.setattr(gw, "frame_loop", failing_frame_loop)
        else:
            (monitor,) = stub_desktop(monkeypatch, macos=True, native_client=True)

            class FailingNativeClient:
                def __init__(self, url: str, *, chinese: bool) -> None:
                    self.url = url

                async def run(self) -> None:
                    failed.set()
                    raise RuntimeError("native connect timeout")

            monkeypatch.setattr(server, "NativeDesktopClient", FailingNativeClient)

        async with server.lifespan(server.app):
            await asyncio.wait_for(failed.wait(), timeout=2)
            await asyncio.sleep(0)

        if mode == "browser_frame_loop":
            assert order[-2:] == ["context", "playwright"]
        else:
            monitor.stop.assert_called_once()
        bar.wait.assert_called_once()
        assert gw.bar is None and gw.tabs is None and gw.http.is_closed

    asyncio.run(run())


def stub_client(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> None:
    attrs = {
        "CLIENT": True,
        "DESKTOP": False,
        "MACOS": False,
        "NATIVE_CLIENT": False,
        "STATUS_BAR": True,
        "FRONT_WS": "",
        "ClientScreen": maybe_fail(fail, "client screen", Mock()),
    }
    for name, value in attrs.items():
        monkeypatch.setattr(server, name, value)


def test_client_startup_failure_cleans_up_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed client-screen start cancels warm-up, skips stop, and closes front and http."""

    async def run() -> None:
        order: list[str] = []
        gw, bar, tasks = setup_gateway(monkeypatch, order)
        stub_client(monkeypatch, fail=True)
        track_gateway_teardown(monkeypatch, gw, order)
        with pytest.raises(RuntimeError, match="client screen"):
            async with server.lifespan(server.app):
                pytest.fail("startup failure should abort lifespan")
        # The client screen fails before warm-up runs a step, so the task is cancelled without logging.
        assert tasks and all(t.cancelled() for t in tasks)
        assert order == ["close_front", "http"]
        assert gw.tabs is None and gw.http.is_closed and gw.ready_models == ()
        bar.wait.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("failing", [None, "stop"])
def test_client_normal_shutdown_order_and_cleanup_resilience(
    monkeypatch: pytest.MonkeyPatch, failing: str | None
) -> None:
    """Client-screen shutdown keeps warming -> stop -> front -> http, even when stop fails."""

    async def run() -> None:
        order: list[str] = []
        gw, _, _ = setup_gateway(monkeypatch, order)
        stub_client(monkeypatch)
        track_gateway_teardown(monkeypatch, gw, order)
        if failing == "stop":
            tracked_stop = gw.stop

            async def failing_stop(*args) -> None:
                await tracked_stop(*args)
                raise RuntimeError("stop boom")

            monkeypatch.setattr(gw, "stop", failing_stop)
        if failing is not None:
            with pytest.raises(RuntimeError, match="stop boom"):
                async with server.lifespan(server.app):
                    await asyncio.sleep(0)
                    gw.ready_models = ("asr",)
        else:
            async with server.lifespan(server.app):
                await asyncio.sleep(0)
                gw.ready_models = ("asr",)
        assert order == ["warming", "stop", "close_front", "http"]
        assert gw.tabs is None and gw.http.is_closed and gw.ready_models == ()

    asyncio.run(run())
