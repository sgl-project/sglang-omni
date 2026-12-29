"""Screen frames for the realtime voice with --front-frames-on-change."""

import asyncio
import base64
import io
import json
from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.config import Settings
from gateway.executor.tabs import Tabs
from gateway.session.front_frames import CLOSE_UP_MAX_PIXELS, ChangeGate
from gateway.session.gateway import Gateway
from patching import patched
from PIL import Image, ImageDraw

TICK_S = 0.2
Box = tuple[int, int, int, int]
MESSAGE: Box = (800, 90, 1240, 160)
CARET: Box = (100, 300, 102, 320)


def screen(*boxes: Box, color: str = "black") -> bytes:
    image = Image.new("RGB", (1280, 800), "white")
    for box in boxes:
        ImageDraw.Draw(image).rectangle(box, fill=color)
    encoded = io.BytesIO()
    image.save(encoded, "JPEG", quality=55)
    return encoded.getvalue()


def sent_at(screens: list[bytes]) -> list[float]:
    """The times at which a gate that sees one screen per tick lets a frame through."""
    gate = ChangeGate()
    return [
        round(tick * TICK_S, 1)
        for tick, screenshot in enumerate(screens)
        if gate.frames_to_send(screenshot, 100 + tick * TICK_S)
    ]


def test_a_still_screen_is_sent_once_and_refreshed() -> None:
    assert sent_at([screen()] * 160) == [0, 30]


def test_a_message_shorter_than_the_timer_is_sent() -> None:
    screens = [screen()] * 25 + [screen(MESSAGE)] * 10 + [screen()] * 25
    shown, gone = sent_at(screens)[1:]
    assert 5 < shown < 6
    assert 7 < gone < 8


def test_a_color_change_of_equal_brightness_is_sent() -> None:
    light = (600, 400, 620, 420)
    red, green = screen(light, color="#ff0000"), screen(light, color="#008200")
    assert len(sent_at([red] * 10 + [green] * 10)) == 2


def test_a_caret_does_not_hide_a_message() -> None:
    caret = [screen(CARET), screen(CARET), screen(), screen()]
    with_message = [
        screen(CARET, MESSAGE),
        screen(CARET, MESSAGE),
        screen(MESSAGE),
        screen(MESSAGE),
    ]
    times = sent_at(caret * 10 + with_message * 5)
    assert [time for time in times if 4 < time < 8] == []
    assert len([time for time in times if 8 <= time <= 9]) == 1


def test_a_message_beside_a_caret_is_sent() -> None:
    beside: Box = (106, 284, 118, 318)
    caret = [screen(CARET), screen(CARET), screen(), screen()]
    with_message = [
        screen(CARET, beside),
        screen(CARET, beside),
        screen(beside),
        screen(beside),
    ]
    times = sent_at(caret * 10 + with_message * 3)
    assert len([time for time in times if 8 <= time <= 10]) == 1


@pytest.mark.parametrize("captures", [2, 3, 5])
def test_a_message_that_fades_in_is_sent_before_it_is_gone(captures: int) -> None:
    fade = [
        screen(MESSAGE, color=f"#ff{level:02x}{level:02x}")
        for level in (255 - 255 * step // captures for step in range(1, captures + 1))
    ]
    screens = [screen()] * 30 + fade + [fade[-1]] * (13 - captures) + [screen()] * 20
    gate = ChangeGate()
    sent = [
        screenshot
        for tick, screenshot in enumerate(screens)
        if gate.frames_to_send(screenshot, tick * TICK_S)
    ]
    assert fade[-1] in sent


def sent_after(before: list[bytes], after: bytes) -> list[bytes]:
    """The images that go out for the last screen once the gate has seen the ones before it."""
    gate = ChangeGate()
    images: list[bytes] = []
    for tick, screenshot in enumerate([*before, *[after] * 10]):
        sent = gate.frames_to_send(screenshot, tick * TICK_S)
        images = sent if sent and tick >= len(before) else images
    return images


@pytest.mark.parametrize("message", [MESSAGE, (0, 0, 200, 50), (1100, 760, 1279, 799)])
def test_a_small_change_comes_with_a_close_up(message: Box) -> None:
    frame, detail = sent_after([screen()] * 10, screen(message))
    assert frame == screen(message)
    image = Image.open(io.BytesIO(detail)).convert("L")
    left, top, right, bottom = image.point(lambda level: 255 * (level < 128)).getbbox()
    # The whole message is in the close-up, at its own size.
    assert abs(right - left - (message[2] - message[0] + 1)) <= 2
    assert abs(bottom - top - (message[3] - message[1] + 1)) <= 2
    assert image.width * image.height <= CLOSE_UP_MAX_PIXELS


def test_a_close_up_leaves_out_a_caret_elsewhere() -> None:
    caret = [screen(CARET), screen(CARET), screen(), screen()] * 10
    _, detail = sent_after(caret, screen(CARET, MESSAGE))
    assert Image.open(io.BytesIO(detail)).width < 600


def test_a_large_change_comes_without_a_close_up() -> None:
    page = screen((0, 0, 1200, 700))
    assert sent_after([screen()] * 10, page) == [page]


def test_a_first_or_refreshed_frame_comes_without_a_close_up() -> None:
    gate = ChangeGate()
    sent = [gate.frames_to_send(screen(), tick * TICK_S) for tick in range(160)]
    assert [images for images in sent if images] == [[screen()], [screen()]]


def test_a_screen_that_never_rests_sends_no_more_than_the_timer() -> None:
    moving = [
        screen((tick * 97 % 1100, tick * 61 % 700, tick * 97 % 1100 + 150, 780))
        for tick in range(100)
    ]
    times = sent_at(moving)
    assert len(times) >= 2
    assert all(later - earlier >= 4 for earlier, later in zip(times, times[1:]))


@pytest.fixture
def gateway(request: pytest.FixtureRequest) -> Iterator[Gateway]:
    settings = Settings(front_frames_on_change=request.param)
    with patched("session", "settings", settings):
        gateway = Gateway()
        gateway.tabs = Tabs([AsyncMock(url="about:blank")])
        client = AsyncMock()
        gateway.clients.add(client)
        gateway.without_frames.add(client)
        gateway.front = AsyncMock()
        yield gateway


async def play(
    gateway: Gateway, screens: list[bytes], *events: tuple[int, str]
) -> None:
    """Runs one tick of the frame loop per screen, with the microphone on unless an event pauses it."""
    ticks = iter(enumerate(screens))
    clock = Mock(monotonic=Mock(return_value=100.0), time=lambda: 0)
    is_microphone_on = True

    async def sleep(_: float) -> None:
        nonlocal is_microphone_on
        try:
            tick, screenshot = next(ticks)
        except StopIteration:
            raise StopAsyncIteration from None
        clock.monotonic.return_value = 100 + tick * TICK_S
        gateway.tabs.page.screenshot.return_value = screenshot
        for at, event in events:
            if at == tick and event == "reconnect":
                gateway.reset_front()
                gateway.front = AsyncMock()
            elif at == tick:
                is_microphone_on = event == "resume"
            else:
                pass
        if is_microphone_on:
            gateway.mic_ms += TICK_S * 1000
        else:
            pass

    with (
        patched("session", "asyncio", wraps=asyncio) as fake_asyncio,
        patched("session", "time", clock),
    ):
        fake_asyncio.sleep = sleep
        with pytest.raises(StopAsyncIteration):
            await gateway.frame_loop()
    await gateway.http.aclose()


def images(front: AsyncMock) -> list[bytes]:
    events = [json.loads(call.args[0]) for call in front.send.await_args_list]
    return [base64.b64decode(event["image"]) for event in events]


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_the_timer_stays_the_default(gateway: Gateway) -> None:
    assert Settings().front_frames_on_change is False
    front = gateway.front
    asyncio.run(play(gateway, [screen()] * 60))
    assert len(images(front)) == 3
    assert gateway.tabs.page.screenshot.await_count == 3


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_the_timer_waits_for_a_paused_microphone_and_then_sends_the_latest_screen(
    gateway: Gateway,
) -> None:
    front = gateway.front
    screens = [screen((left, 100, left + 40, 200)) for left in range(125)]
    asyncio.run(play(gateway, screens, (10, "pause"), (110, "resume")))
    assert images(front) == [screens[0], screens[110]]
    assert gateway.tabs.page.screenshot.await_count == 2


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_the_timer_sends_nothing_before_the_microphone_is_on(gateway: Gateway) -> None:
    front = gateway.front
    asyncio.run(play(gateway, [screen()] * 100, (0, "pause")))
    assert images(front) == []


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_the_timer_sends_at_most_one_frame_per_second_of_audio(
    gateway: Gateway,
) -> None:
    front = gateway.front
    pauses = [(tick, "pause") for tick in range(1, 600, 20)]
    resumes = [(tick, "resume") for tick in range(20, 600, 20)]
    asyncio.run(play(gateway, [screen()] * 600, *pauses, *resumes))
    events = [json.loads(call.args[0]) for call in front.send.await_args_list]
    seconds = [int(event["sglang"]["t_ms"] // 1000) for event in events]
    assert len(seconds) >= 3
    assert len(seconds) == len(set(seconds))


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_the_timer_goes_on_in_a_new_front_session(gateway: Gateway) -> None:
    """The clock of the audio starts again with the session."""
    asyncio.run(play(gateway, [screen()] * 160, (100, "reconnect")))
    assert len(images(gateway.front)) == 3


@pytest.mark.parametrize("gateway", [False], indirect=True)
def test_a_new_session_sends_on_audio_resume(gateway: Gateway) -> None:
    """A previous connection's four-second timer delayed the new session's first frame."""
    screens = [screen()] * 5 + [screen(MESSAGE)]
    asyncio.run(play(gateway, screens, (1, "pause"), (2, "reconnect"), (5, "resume")))
    assert images(gateway.front) == [screens[-1]]


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_the_front_gets_a_frame_after_a_change(gateway: Gateway) -> None:
    front = gateway.front
    asyncio.run(play(gateway, [screen()] * 30 + [screen(MESSAGE)] * 30))
    first, changed, detail = images(front)
    assert [first, changed] == [screen(), screen(MESSAGE)]
    assert Image.open(io.BytesIO(detail)).width < 600


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_a_new_front_session_gets_the_current_screen(gateway: Gateway) -> None:
    asyncio.run(play(gateway, [screen()] * 30, (15, "reconnect")))
    assert images(gateway.front) == [screen()]


@pytest.mark.parametrize(
    ("gateway", "reconnect_at", "sent_count", "upload_count"),
    [
        (False, "frame", 0, 1),
        (True, "frame", 0, 1),
        (False, "screen_upload", 0, 2),
        (True, "screen_upload", 1, 3),
        (True, "before_close_up", 2, 3),
    ],
    indirect=["gateway"],
)
def test_reconnect_discards_images_from_the_previous_session(
    gateway: Gateway, reconnect_at: str, sent_count: int, upload_count: int
) -> None:
    """A new session could receive an old screenshot or a close-up before its own first frame."""
    first, replacement = gateway.front, AsyncMock()
    blank, message = screen(), screen(MESSAGE)
    uploads: list[str] = []

    def reconnect(stage: str) -> None:
        if (
            stage == reconnect_at
            and gateway.front is first
            and first.send.await_count == sent_count
        ):
            gateway.reset_front()
            gateway.front = replacement
        else:
            pass

    def observe(event: dict[str, str]) -> None:
        if event["type"] == "screen_upload":
            uploads.append(event["state"])
        else:
            pass
        if event.get("state") != "end":
            reconnect(event["type"])
        else:
            pass

    gateway.without_frames.clear()
    gateway.observer = observe
    first.send.side_effect = lambda _: reconnect("before_close_up")
    screens = [blank] * 10 + [message] * 10 if sent_count else [blank, message]
    asyncio.run(play(gateway, screens))
    assert images(first) == [blank, message][:sent_count]
    assert images(replacement) == [message]
    assert uploads == ["start", "end"] * upload_count


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_a_change_during_a_pause_of_the_microphone_is_sent_after_it(
    gateway: Gateway,
) -> None:
    front = gateway.front
    screens = [screen()] * 20
    for left in range(100, 700, 100):
        screens += [screen((left, 100, left + 90, 200))] * 10
    asyncio.run(play(gateway, screens, (10, "pause"), (75, "resume")))
    first, changed, detail = images(front)
    assert [first, changed] == [screen(), screens[-1]]
    assert len(detail) < len(changed)


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_short_resumes_do_not_fill_a_second_of_audio(gateway: Gateway) -> None:
    """The session accepts four frames per second of audio, however long that second takes."""
    front = gateway.front
    screens = [
        screen((left, 100, left + 90, 200))
        for left in range(0, 1000, 100)
        for _ in range(40)
    ]
    pauses = [(tick, "pause") for tick in range(1, 400, 5)]
    resumes = [(tick, "resume") for tick in range(5, 400, 5)]
    asyncio.run(play(gateway, screens, *pauses, *resumes))
    audio_seconds = gateway.mic_ms / 1000
    # Every change here is small, so each frame after the first has a close-up.
    assert 10 < len(images(front)) <= 2 * (audio_seconds + 1)


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_change_mode_skips_screenshots_while_the_microphone_is_paused(
    gateway: Gateway,
) -> None:
    """With no preview viewer, change mode must not keep taking discarded screenshots while muted."""
    asyncio.run(play(gateway, [screen()] * 30, (2, "pause")))
    assert gateway.tabs.page.screenshot.await_count == 2


@pytest.mark.parametrize("gateway", [False], indirect=True)
@pytest.mark.parametrize("failure", ["error", "url_change"])
def test_the_timer_retries_a_due_frame_after_capture_failure_or_url_change(
    gateway: Gateway, failure: str
) -> None:
    """A failed or stale capture right before pausing must retry instead of dropping the due frame."""
    page = gateway.tabs.page
    shot = screen(MESSAGE)
    calls = 0

    async def capture(**_: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure == "error":
                raise RuntimeError("capture failed")
            page.url = "https://example.com"
        return shot

    page.screenshot.side_effect = capture
    asyncio.run(play(gateway, [shot] * 5, (1, "pause")))
    assert images(gateway.front) == [shot]
    assert page.screenshot.await_count == 2


@pytest.mark.parametrize("gateway", [True], indirect=True)
def test_change_mode_timestamps_gate_with_post_capture_mic_ms(
    gateway: Gateway,
) -> None:
    """A slow capture must align ChangeGate's clock with the t_ms sent to the front."""
    page = gateway.tabs.page
    blank, message = screen(), screen(MESSAGE)
    calls = 0

    async def capture(**_: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            gateway.mic_ms += 1200  # slow capture: 200 -> 1400 ms before send
            return blank
        return message

    page.screenshot.side_effect = capture
    # Ticks after the first frame: 1600, 1800, 2000, 2200 (gap from 1400 is 0.8s < MIN_GAP_S=1.0).
    # If sent_at lagged at 200 ms, the settled change would fire early at 2200 ms (0.8s after t_ms=1400).
    asyncio.run(play(gateway, [blank] + [message] * 4))
    events = [json.loads(call.args[0]) for call in gateway.front.send.await_args_list]
    times = [event["sglang"]["t_ms"] for event in events]
    assert times == [1400]
