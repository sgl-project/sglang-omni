"""Connect the web client and model services to a browser or desktop executor."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Protocol
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from gateway.browser_sender import BrowserSender
from gateway.config import settings
from gateway.executor.browser import height_above_page
from gateway.executor.options import CLIENT, CONTEXT, DESKTOP, MACOS
from gateway.executor.tabs import Tabs
from gateway.native_client import NativeDesktopClient
from gateway.remote import MAX_APP_CHARACTERS, ClientScreen
from gateway.session.front import valid_request_id
from gateway.session.gateway import Gateway, ModelClient
from gateway.session.options import ASR_URL, FRONT_WS, ROOT, VOCABULARY
from gateway.session.phrases import is_stop
from gateway.warmup import warm_up
from playwright.async_api import async_playwright

if MACOS:
    import Foundation
    from gateway.desktop.macos import DesktopPage
    from gateway.desktop.macos_input import InputMonitor
elif CLIENT:
    pass
elif DESKTOP and sys.platform == "win32":
    from gateway.desktop.windows import (
        DesktopPage,
        on_physical_input,
        system_is_chinese,
    )
elif DESKTOP:
    raise RuntimeError("--desktop requires macOS or Windows")
# Comma-separated: one browser tab per URL.
START_URL = settings.start_url or (ROOT / "testpage" / "form.html").as_uri()
# Desktop mode shows what was heard and what the agent is doing in a bar above every window. So does browser mode with a window of its own, which covers the page with the captions as an application does.
STATUS_BAR = settings.status_bar
HEADED = settings.headed
BROWSER_PROFILE = settings.browser_profile
NATIVE_CLIENT = settings.native_client
# What the bar's window is drawn with, on the platforms that have a bar. Desktop mode requires these; browser mode runs without them, and then without the bar.
BAR_PACKAGES = {"darwin": ("AppKit", "Quartz"), "win32": ("tkinter",)}


gateway = Gateway()


class Listener(Protocol):
    def stop(self) -> None: ...


class ShutdownHandler(Protocol):
    def __call__(self, failed: bool = False, /) -> None: ...


shutdown_server: ShutdownHandler | None = None
# A supervised gateway knows its port, and the headers with its token, only once it listens.
native_address: asyncio.Future[tuple[str, dict[str, str]]] | None = None


async def run_when_listening(
    address: asyncio.Future[tuple[str, dict[str, str]]], chinese: bool
) -> None:
    await NativeDesktopClient(*await address, chinese=chinese).run()


def request_shutdown(failed: bool = False) -> None:
    """Ask the hosting ASGI server to stop after a native-only session ends."""
    if shutdown_server is not None:
        shutdown_server(failed)
    else:
        pass


def watch_native_client(task: asyncio.Task[None]) -> asyncio.Task[None]:
    """Stop the gateway server if the sole native client ends or fails."""

    def on_done(finished: asyncio.Task[None]) -> None:
        if finished.cancelled():
            return
        exc = finished.exception()
        if exc is not None:
            print(f"Native desktop session ended: {exc}", file=sys.stderr)
        request_shutdown(failed=exc is not None)

    task.add_done_callback(on_done)
    return task


async def cancel_task(task: asyncio.Task[None] | None) -> None:
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if gateway.http.is_closed:
        gateway.http = ModelClient()
        gateway.tts = gateway.build_tts()
    else:
        pass
    gateway.ready_models = gateway.loading_models = ()
    warming: asyncio.Task[None] | None = None
    listeners: tuple[Listener, ...] = ()
    frames: asyncio.Task[None] | None = None
    native_client: asyncio.Task[None] | None = None
    playwright = None
    context = None
    native_page = None
    started = False
    try:
        warming = asyncio.create_task(warm_up(gateway, ASR_URL, VOCABULARY))
        if CLIENT:
            gateway.tabs = Tabs([ClientScreen(gateway.broadcast)])
        elif DESKTOP:
            loop = asyncio.get_running_loop()

            def notify(is_escape: bool, is_bar_input: bool = False) -> None:
                loop.call_soon_threadsafe(gateway.on_input, is_escape, is_bar_input)

            if STATUS_BAR:
                try:
                    gateway.start_bar()
                except OSError as exc:
                    print(f"Optional status bar unavailable: {exc}", file=sys.stderr)
            if MACOS:
                monitor = InputMonitor(notify)
                listeners = (monitor,)
                monitor.ignored_process_id = (
                    gateway.bar.process.pid if gateway.bar else None
                )
                page = DesktopPage(
                    monitor, gateway.bar.process.pid if gateway.bar else None
                )
                native_page = page
                page.pointer_bar = gateway.bar
                gateway.tabs = Tabs([page])
            else:
                page = DesktopPage()
                gateway.tabs = Tabs([page])
                listeners = on_physical_input(notify)
                page.monitor = listeners
                page.pointer_bar = gateway.bar
            frames = (
                asyncio.create_task(gateway.frame_loop())
                if not NATIVE_CLIENT or FRONT_WS
                else None
            )
            if NATIVE_CLIENT:
                # note (Haoling Pu): a page chooses the language itself; without one, the texts follow the system.
                if MACOS:
                    system_language = Foundation.NSLocale.preferredLanguages()[0]
                    chinese = system_language.startswith("zh")
                else:
                    chinese = system_is_chinese()
                gateway.chinese = chinese
                if gateway.bar:
                    gateway.bar.send(
                        {"type": "language", "language": "zh" if chinese else "en"}
                    )
                session = (
                    NativeDesktopClient(
                        settings.native_client_url, chinese=chinese
                    ).run()
                    if native_address is None
                    else run_when_listening(native_address, chinese)
                )
                native_client = watch_native_client(asyncio.create_task(session))
            else:
                native_client = None
        else:
            playwright = await async_playwright().start()
            # The gateway's own Chromium: nothing of the user's own browser or desktop is reachable.
            # Note (Jiaxin Deng): --cdp-port lets a demo recorder attach to this same page to capture it; off by default.
            arguments = (
                [f"--remote-debugging-port={settings.cdp_port}"]
                if settings.cdp_port
                else []
            )
            if HEADED:
                # Note (Jiaxin Deng): Playwright captures at scale 1. On a screen with another scale the visible page
                # is redrawn at that size for each screenshot, which flashes several times a second.
                arguments.append("--force-device-scale-factor=1")
            else:
                pass
            if BROWSER_PROFILE:
                # Playwright's headless shell does not find the sign-ins that --headed saved on macOS, so both use the full browser.
                context = await playwright.chromium.launch_persistent_context(
                    BROWSER_PROFILE,
                    channel="chromium",
                    headless=not HEADED,
                    args=arguments,
                    **CONTEXT,
                )
            else:
                browser = await playwright.chromium.launch(
                    headless=not HEADED, args=arguments
                )
                context = await browser.new_context(**CONTEXT)
            # A browser with a profile opens with a blank tab.
            blank = list(context.pages)
            pages = []
            for url in START_URL.split(","):
                pages.append(blank.pop() if blank else await context.new_page())
                await pages[-1].goto(url)
            gateway.tabs = Tabs(pages)
            gateway.tabs.watch(context)
            await pages[0].bring_to_front()
            # Note (Yanchuan Tang): the page's own screenshots hold no other window, so the model does not see the bar here either.
            if (
                HEADED
                and STATUS_BAR
                and sys.platform in BAR_PACKAGES
                and all(
                    importlib.util.find_spec(package)
                    for package in BAR_PACKAGES[sys.platform]
                )
            ):
                try:
                    gateway.start_bar()
                except OSError as exc:
                    print(f"Optional status bar unavailable: {exc}", file=sys.stderr)
                if sys.platform == "darwin" and gateway.bar is not None:
                    gateway.page_top = await height_above_page(pages[0])
                else:
                    pass
            frames = asyncio.create_task(gateway.frame_loop())
        started = True
        yield
    finally:
        # Runs in reverse: whatever started, even partway through a failed start, is stopped in the usual order, and one failing step does not skip the rest.
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(gateway.http.aclose)
            cleanup.callback(setattr, gateway, "tabs", None)
            if playwright is not None:
                cleanup.push_async_callback(playwright.stop)
            if context is not None:
                # Closing the context writes the cookies of a profile to disk.
                cleanup.push_async_callback(context.close)
            cleanup.push_async_callback(gateway.close_front)
            cleanup.push_async_callback(cancel_task, frames)
            if not CLIENT:
                cleanup.push_async_callback(gateway.close_bar)
            if started:
                cleanup.push_async_callback(gateway.stop, "shutdown")
            cleanup.push_async_callback(cancel_task, native_client)
            cleanup.callback(setattr, gateway, "ready_models", ())
            cleanup.callback(setattr, gateway, "loading_models", ())
            cleanup.push_async_callback(cancel_task, warming)
            if native_page is not None:
                cleanup.push_async_callback(native_page.stop_capture)
            else:
                pass
            for listener in reversed(listeners):
                cleanup.callback(listener.stop)


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index() -> Response:
    if NATIVE_CLIENT:
        return Response(status_code=404)
    return FileResponse(ROOT / "client" / "index.html")


@app.get("/metrics/speculation")
async def speculation_metrics() -> dict:
    """Session counters. Cancelled streams need not have final usage."""
    return dict(gateway.speculation)


@app.get("/metrics")
async def metrics() -> dict:
    return gateway.summary()


def loopback_peer(socket: WebSocket) -> bool:
    return bool(socket.client) and socket.client.host in ("127.0.0.1", "::1")


def loopback_name(socket: WebSocket) -> bool:
    return socket.url.hostname in ("127.0.0.1", "::1", "localhost")


def own_page(socket: WebSocket) -> bool:
    """Whether the client is the page this gateway serves, or a script, which sends no Origin."""
    origin = socket.headers.get("origin")
    if origin is None:
        return True
    # Note (Jiaxin Deng): any site the user visits can open a WebSocket to localhost, and with DNS rebinding its
    # Origin matches the Host header, so a loopback connection must also use a loopback name.
    if loopback_peer(socket) and not loopback_name(socket):
        return False
    page = urlsplit(origin)
    port = {"http": 80, "https": 443}.get(page.scheme)
    return (page.hostname, page.port or port) == (
        socket.url.hostname,
        socket.url.port or port,
    )


def local_client(socket: WebSocket) -> bool:
    return loopback_peer(socket) and loopback_name(socket) and own_page(socket)


def current_confirmation(confirmation_id: int | None) -> bool:
    """Another client can answer while a click or a typed reply is in flight."""
    return (
        type(confirmation_id) is int
        and confirmation_id == gateway.confirmation_id
        and gateway.pending_confirm is not None
        and not gateway.pending_confirm.done()
    )


def awaiting_reply() -> bool:
    return gateway.current_question_id() is not None or (
        gateway.pending_confirm is not None and not gateway.pending_confirm.done()
    )


DUPLICATE_PAGE = 4001


@app.websocket("/ws")
async def client_socket(socket: WebSocket) -> None:
    if not own_page(socket) or (DESKTOP and not local_client(socket)):
        await socket.close(code=1008)
        return
    if DESKTOP and gateway.desktop_connected:
        # The page tells this code apart from a failure, and says another page is in use.
        await socket.accept()
        await socket.close(code=DUPLICATE_PAGE)
        return
    gateway.desktop_connected = DESKTOP or gateway.desktop_connected
    sender = None
    try:
        await socket.accept()
        screen = "client" if CLIENT else "desktop" if DESKTOP else "browser"
        ready = {"type": "ready", "screen": screen}
        await socket.send_text(json.dumps(ready))
        sent_models: tuple[tuple[str, ...], ...] = ((), ())
        while (models := (gateway.ready_models, gateway.loading_models)) != sent_models:
            sent_models = models
            await socket.send_text(json.dumps(gateway.models_event()))
        gateway.clients.add(socket)
        if not DESKTOP:
            sender = BrowserSender(socket)
            gateway.browser_senders[socket] = sender
            if gateway.dictating:
                state = {"type": "dictation", "on": True}
                if gateway.dictation_turn is not None:
                    state["dictation_turn"] = gateway.dictation_turn.generation
                sender.enqueue("dictation", json.dumps(state))
            if (
                gateway.task
                and not gateway.task.done()
                and gateway.task_event is not None
            ):
                sender.enqueue("task", json.dumps(gateway.task_event))
            else:
                pass
        if DESKTOP:
            gateway.desktop_ending = False
            gateway.composing = False
            gateway.mic_active = gateway.mic_pending = False
            gateway.native_controls_active = gateway.bar_is_available()
            if gateway.bar is not None and not gateway.native_controls_active:
                await gateway.close_bar()
            await gateway.broadcast(
                {
                    "type": "session_state",
                    "connected": True,
                    "native_controls": gateway.native_controls_active,
                    **(gateway.tabs.page.initial_pointer() if MACOS else {}),
                }
            )
            await gateway.broadcast(
                {"type": "mic_state", "active": False, "pending": False}
            )
        else:
            # A script sends no Origin, and has no microphone to open.
            if socket.headers.get("origin") is not None and local_client(socket):
                gateway.local_pages.append(socket)
            else:
                pass
            if gateway.bar_is_available():
                gateway.connect_browser_bar()
            else:
                pass
        gateway.start_front()
        while True:
            message = await socket.receive()
            if (
                message["type"] == "websocket.disconnect"
                or gateway.desktop_ending
                or (sender is not None and sender.closed)
            ):
                break
            elif message.get("bytes") is not None:
                if socket in gateway.refused_microphones or (
                    gateway.microphone_page is not None
                    and gateway.microphone_page is not socket
                ):
                    continue
                else:
                    await gateway.on_mic(message["bytes"])
            else:
                event = json.loads(message["text"])
                received = time.perf_counter()
                if event["type"] == "mic_state":
                    await gateway.receive_mic_state(
                        event, page=None if DESKTOP else socket
                    )
                elif event["type"] == "stop":
                    await gateway.stop("button", received)
                elif event["type"] == "confirm" and current_confirmation(
                    event.get("id")
                ):
                    gateway.pending_confirm.set_result(event.get("ok") is True)
                elif event["type"] == "question_response":
                    await gateway.answer_question(
                        event.get("id"),
                        event.get("text"),
                        request_id=event.get("request"),
                    )
                elif event["type"] == "text":
                    if CLIENT:
                        gateway.tabs.page.app = str(event.get("app") or "")[
                            :MAX_APP_CHARACTERS
                        ]
                    text = event["text"]
                    if "confirmation_id" in event:
                        if is_stop(text) or (
                            current_confirmation(event["confirmation_id"])
                            and valid_request_id(event.get("id")) is None
                        ):
                            gateway.start_text(text, received, event.get("id"))
                        elif request := valid_request_id(event.get("id")):
                            await gateway.broadcast(
                                {"type": "ended", "request": request}
                            )
                        else:
                            pass
                        continue
                    # A reply belongs to the question's conversation, even if the page has no conversation id.
                    target = event.get("question_id") if sender is not None else None
                    if target is not None and is_stop(text):
                        target = None
                    if target:
                        accepted = await gateway.answer_question(target, text)
                    elif target == 0 and awaiting_reply():
                        accepted = False
                    elif await gateway.open_conversation(
                        valid_request_id(event.get("conversation")), client=socket
                    ):
                        # note (shichangs): A question or confirmation can appear during the switch.
                        accepted = target is None or not awaiting_reply()
                        if accepted:
                            gateway.start_text(text, received, event.get("id"))
                    else:
                        if request := valid_request_id(event.get("id")):
                            await gateway.broadcast(
                                {"type": "ended", "request": request}
                            )
                        continue
                    if not accepted:
                        notice = {"type": "question_changed", "text": text}
                        writable = sender.enqueue(notice["type"], json.dumps(notice))
                        if writable is not None:
                            await writable.wait()
                elif event["type"] == "composing":
                    if event.get("on") is True:
                        gateway.composing_clients.add(socket)
                    else:
                        gateway.composing_clients.discard(socket)
                    gateway.set_composing(bool(gateway.composing_clients))
                elif event["type"] == "hello":
                    if "pid" in event:
                        pid = event["pid"]
                        gateway.client_process_id = pid if type(pid) is int else None
                    if event.get("frames") is False:
                        gateway.without_frames.add(socket)
                        if sender is not None:
                            sender.preview = None
                        else:
                            pass
                    elif event.get("frames") is True:
                        gateway.without_frames.discard(socket)
                    if gateway.native_controls_active and event.get("language") in (
                        "zh",
                        "en",
                    ):
                        gateway.bar.send(
                            {"type": "language", "language": event["language"]}
                        )
                    if CLIENT:
                        gateway.tabs.page.ready = event.get("screen") is True
                elif event["type"] == "call_result" and CLIENT:
                    gateway.tabs.page.answer(
                        event.get("call_id"), event.get("output"), event.get("image")
                    )
                elif event["type"] == "goto" and not DESKTOP:
                    await gateway.tabs.page.goto(event["url"])
    except WebSocketDisconnect:
        pass
    finally:
        gateway.clients.discard(socket)
        gateway.without_frames.discard(socket)
        gateway.browser_senders.pop(socket, None)
        if socket in gateway.local_pages:
            gateway.local_pages.remove(socket)
        else:
            pass
        gateway.refused_microphones.discard(socket)
        if gateway.microphone_page is socket:
            gateway.microphone_page = None
            if gateway.clients:
                await gateway.receive_mic_state({"active": False})
            else:
                pass
        else:
            pass
        if sender is not None:
            sender.closed = True
            sender.writable.set()
        else:
            pass
        if socket in gateway.composing_clients:
            gateway.composing_clients.remove(socket)
            if not DESKTOP:
                # Note (Jiaxin Deng): the task outlives this client, which can no longer say that the user is done.
                gateway.set_composing(bool(gateway.composing_clients))
        if not gateway.clients:
            gateway.client_process_id = None
            # Note (Zihao Wang): a route can finish and another client can arrive while TTS shuts down.
            gateway.track_progress = False
            gateway.task_progress = None
        else:
            pass
        closing_front = None
        if not DESKTOP and not gateway.clients:
            closing_front = gateway.front_task
            gateway.cancel_front()
        else:
            pass
        if DESKTOP:
            await gateway.stop("disconnect")
            gateway.forget_conversations()
            await gateway.close_front()
            gateway.mic_active = gateway.mic_pending = False
            gateway.native_controls_active = False
            await gateway.broadcast(
                {"type": "mic_state", "active": False, "pending": False}
            )
            await gateway.broadcast({"type": "session_state", "connected": False})
            gateway.set_composing(False)
            if CLIENT:
                gateway.tabs.page.ready = False
            gateway.desktop_connected = gateway.desktop_ending = False
        elif not gateway.clients:
            gateway.disconnect_browser_bar()
            gateway.preroll.clear()
            # Finished speech still being transcribed or routed could be a stop, so a running task must not go on without it.
            unresolved_speech = (
                gateway.pending
                and (gateway.pending_text is None or gateway.checking_stop)
                and not gateway.speech
            )
            # Note (Yanchuan Tang): the browser session outlives its clients, and what the last one said must not reach the next one's prompts.
            gateway.forget_conversations()
            # Nor may its speech still being transcribed be carried into the next client's first utterance.
            gateway.carried = gateway.pending_audio = b""
            needs_stop = (
                gateway.dictating
                or gateway.pending_question is not None
                or (gateway.pending_confirm and not gateway.pending_confirm.done())
                or (unresolved_speech and gateway.task and not gateway.task.done())
            )
            if needs_stop:
                await gateway.stop("disconnect")
            elif gateway.speech or unresolved_speech:
                # Cut off mid-sentence: a running task must not stay held for speech that will never end.
                gateway.drop_speech()
                if gateway.pending:
                    gateway.pending.cancel()
                    gateway.pending = None
                    gateway.pending_asr = None
                    gateway.checking_stop = False
                    gateway.pending_text = None
                    gateway.pending_request = None
                    gateway.utterance_final = None
                else:
                    pass
                gateway.release()
            else:
                pass
            if not needs_stop and gateway.tts is not None:
                await gateway.tts.cancel(
                    "disconnect", emit_stop=False, record_interruption=False
                )
            else:
                pass
        if sender is not None:
            await sender.stop()
        else:
            pass
        if closing_front is not None and gateway.front_task is closing_front:
            await gateway.close_front()
            gateway.start_front()
        else:
            pass
