"""Check adaptive WAIT pacing at the scheduler boundary."""

import asyncio
import io
import random
from types import SimpleNamespace

import pytest
from gateway.executor import browser, executor, screen, wait
from gateway.executor.screen import (
    ScreenSample,
    VisualChange,
    action_visual_effect,
    classify_wait_change,
    looks_same,
    ordinary_settle_ready,
    spatial_visual_change,
)
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright

CENTER_REGION = (0.44, 0.40, 0.56, 0.60)
TILE = (57, 33, 70, 46)


@pytest.mark.parametrize(
    "change,ready",
    [
        ("same", False),
        ("ticker", False),
        ("hover", False),
        ("periodic", False),
        ("random", False),
        ("control", True),
        ("remote", True),
    ],
)
def test_ordinary_settle_requires_visual_evidence(change, ready):
    before = structured_loading_frame(0, nonrepeating=True)
    region = (0.5 - 48 / 1280, 0.5 - 48 / 800, 0.5 + 48 / 1280, 0.5 + 48 / 800)
    if change == "same":
        after = before
    elif change == "ticker":
        after = with_ticker(before, 150)
    elif change == "hover":
        before = plain_frame(20)
        after = box_frame(20, (0, 0, 64, 79), (55,) * 3)
    elif change == "periodic":
        before = structured_loading_frame(0, nonrepeating=False)
        after = structured_loading_frame(1, nonrepeating=False)
    elif change == "random":
        after = structured_loading_frame(1, nonrepeating=True)
    elif change == "control":
        after = ready_control_frame(1)
    else:
        before = plain_frame(20)
        after = box_frame(20, (90, 10, 115, 30), (240,) * 3)
        region = (0.1, 0.4, 0.3, 0.6)
    assert ordinary_settle_ready(before, after, region) is ready
    if change == "remote":
        assert ordinary_settle_ready(
            before, after, None
        )  # Structural evidence is sufficient.
        assert not ordinary_settle_ready(before, plain_frame(100), None)
    else:
        pass


def jpeg_frame(image: Image.Image) -> ScreenSample:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG")
    return ScreenSample(buffer.getvalue())


def plain_frame(shade: int) -> ScreenSample:
    return jpeg_frame(Image.new("RGB", (128, 80), (shade,) * 3))


def box_frame(
    background: int, box: tuple[int, int, int, int], fill: tuple[int, int, int]
) -> ScreenSample:
    image = Image.new("RGB", (128, 80), (background,) * 3)
    ImageDraw.Draw(image).rectangle(box, fill=fill)
    return jpeg_frame(image)


def with_ticker(frame: ScreenSample, shade: int) -> ScreenSample:
    image = Image.open(io.BytesIO(frame.data)).convert("RGB")
    ImageDraw.Draw(image).rectangle((2, 2, 6, 6), fill=(shade,) * 3)
    return jpeg_frame(image)


def page_frame(state: int) -> ScreenSample:
    background, panel, accent, label = (
        (35, 70, 180, "Queued"),
        (105, 155, 40, "Loading"),
        (175, 55, 220, "Ready"),
    )[state]
    image = Image.new("RGB", (128, 80), (background,) * 3)
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 5, 119, 14), fill=(25,) * 3)
    draw.text((12, 5), "Dashboard", fill=(240,) * 3)
    draw.rectangle((8, 18, 119, 70), fill=(panel,) * 3)
    draw.rectangle((15, 45, 112, 58), fill=(accent,) * 3)
    draw.text((16, 25), label, fill=(245,) * 3)
    return jpeg_frame(image)


def loading_frame(shade: int) -> ScreenSample:
    image = Image.new("RGB", (128, 80), (shade, shade + 16, shade + 32))
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 20, 103, 59), fill=(30, 30, 30))
    draw.text((34, 26), "Loading", fill=(230, 230, 230))
    draw.rectangle((34, 45, 92, 48), fill=(110, 110, 110))
    return jpeg_frame(image)


def structured_loading_frame(phase: int, *, nonrepeating: bool) -> ScreenSample:
    image = Image.new("RGB", (128, 80), (20,) * 3)
    draw = ImageDraw.Draw(image)
    random_phase = random.Random(phase)
    for x in range(0, 128, 16):
        for y in range(0, 80, 16):
            if nonrepeating:
                shade = random_phase.randrange(4)
            else:
                shade = (x // 16 + y // 16 + phase) % 4
            draw.rectangle((x, y, x + 15, y + 15), fill=(25 + 40 * shade,) * 3)
    draw.rectangle((35, 22, 92, 57), fill=(30,) * 3)
    draw.text((42, 26), "Loading", fill="white")
    draw.rectangle((47, 42, 82, 52), fill=(90,) * 3)
    return jpeg_frame(image)


def structured_chroma_frame(
    phase: int,
    *,
    nonrepeating: bool,
    ready: bool = False,
    colored: bool = False,
) -> ScreenSample:
    image = Image.new("RGB", (1280, 800))
    draw = ImageDraw.Draw(image)
    seed = ((phase + 1) * 2654435761) & 0xFFFFFFFF
    for x in range(8):
        for y in range(5):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            shade = 25 + 40 * (seed >> 30 if nonrepeating else (x + y + phase) % 4)
            fill = (
                (
                    shade,
                    (shade + 40 + 20 * (phase % 3)) % 256,
                    (shade + 80 + 30 * (phase % 3)) % 256,
                )
                if colored
                else (shade,) * 3
            )
            draw.rectangle((x * 160, y * 160, x * 160 + 159, y * 160 + 159), fill=fill)
    draw.rectangle((346, 216, 934, 584), fill=(18, 109, 50) if ready else (30,) * 3)
    draw.rectangle((530, 474, 750, 554), fill=(0, 255, 0) if ready else (101,) * 3)
    return jpeg_frame(image)


def ready_control_frame(phase: int) -> ScreenSample:
    image = Image.open(
        io.BytesIO(structured_loading_frame(phase, nonrepeating=True).data)
    ).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((35, 22, 92, 57), fill="white")
    draw.text((42, 26), "Ready", fill="black")
    draw.rectangle((47, 42, 82, 52), fill="black")
    draw.text((49, 42), "Go", fill="white")
    return jpeg_frame(image)


@pytest.fixture
def virtual_clock(monkeypatch):
    timestamp = 0.0

    def now():
        return timestamp

    async def advance(seconds):
        nonlocal timestamp
        timestamp += seconds

    monkeypatch.setattr(wait, "monotonic", now)
    monkeypatch.setattr(wait, "sleep", advance)
    return now, advance


@pytest.mark.parametrize(
    ("pressure", "age", "first_kind", "capture_cost", "expected_probes"),
    [
        (0, 0.0, "weak", 0.0, [0.12, 0.37, 0.47]),
        (0, 0.04, "weak", 0.0, [0.08, 0.12, 0.22]),
        (0, 0.20, "weak", 0.0, [0, 0.12, 0.22]),
        (1, 0.0, "weak", 0.0, [0.12, 0.24, 0.34]),
        (1, 0.04, "weak", 0.0, [0.08, 0.12, 0.22]),
        (1, 0.20, "weak", 0.0, [0, 0.12, 0.22]),
        (2, 0.20, "weak", 0.0, [0.25, 0.5, 0.6]),
        (4, 0.0, "weak", 0.0, [0.25, 0.5, 0.6]),
        (0, 0.0, "unchanged", 0.0, [0.12, 0.37, 0.47]),
        (0, 0.0, "unavailable", 0.0, [0.12, 0.37, 0.47]),
        (0, 0.0, "weak", 0.20, [0.12, 0.57, 0.67]),
        (0, 0.04, "weak", 0.20, [0.08, 0.53, 0.63]),
    ],
)
def test_first_weak_backoff_allows_one_strong_only_probe(
    virtual_clock, pressure, age, first_kind, capture_cost, expected_probes
):
    now, advance = virtual_clock
    before, weak, strong = (
        plain_frame(20),
        with_ticker(plain_frame(20), 150),
        plain_frame(255),
    )
    assert classify_wait_change(before, weak) is VisualChange.WEAK
    assert classify_wait_change(before, strong) is VisualChange.STRONG

    async def run():
        pacing = wait.WaitPace(pressure=pressure, last_wake_change=VisualChange.WEAK)
        pacing.decision("tab", before, remaining_steps=24, observed_at=now())
        await advance(age)
        entered = now()
        probes = []

        async def capture(deadline):
            probes.append(now() - entered)
            if len(probes) == 1:
                await advance(capture_cost)
                return {"weak": weak, "unchanged": before, "unavailable": None}[
                    first_kind
                ]
            return strong

        assert await pacing.wait(capture) is strong
        assert probes == pytest.approx(expected_probes)
        assert pacing.last_wake_change is VisualChange.STRONG
        assert pacing.episode_saved_wait_s == pytest.approx(1.5 - (now() - entered))
        assert pacing.pressure == min(wait.MAX_WAIT_PRESSURE, pressure + 1)

    asyncio.run(run())


def test_wait_pacing_continuous_motion_then_quiet(virtual_clock):
    now, advance = virtual_clock
    black, white = plain_frame(0), plain_frame(255)

    async def run():
        growth = wait.WaitPace()
        before, after = black, white
        for index, duration in enumerate((0.22, 0.34, 0.35, 0.35)):
            growth.decision("tab", before, remaining_steps=24)
            entered = now()

            async def changed(deadline):
                return after

            assert await growth.wait(changed) is after
            assert now() - entered == pytest.approx(duration)
            assert growth.pressure == index + 1
            assert growth.last_wake_change is VisualChange.STRONG
            before, after = after, before
            if index < 3:
                growth.decision("tab", before, remaining_steps=24)
                debt, entered = growth.episode_saved_wait_s, now()

                async def unchanged(deadline):
                    return before

                assert await growth.wait(unchanged) is None
                payment = min(0.5, debt)
                assert now() - entered == pytest.approx(1.5 + payment)
                assert growth.episode_saved_wait_s == pytest.approx(debt - payment)

        pacing = wait.WaitPace(
            pressure=wait.MAX_WAIT_PRESSURE, saved_wait_s=0.8, episode_saved_wait_s=0.8
        )
        pacing.decision("tab", black, remaining_steps=24)
        entered, probes = now(), []

        async def capture(deadline):
            assert now() < deadline
            probes.append(now() - entered)
            return black if now() - entered < 0.7 else white

        assert await pacing.wait(capture) is white
        assert probes == pytest.approx([0.25, 0.5, 0.75, 0.85])
        assert pacing.pressure == wait.MAX_WAIT_PRESSURE
        assert pacing.last_wake_change is VisualChange.STRONG
        assert pacing.episode_saved_wait_s == pytest.approx(0.8 + 1.5 - 0.85)

        pacing.decision("tab", white, remaining_steps=24)
        entered, probes = now(), []

        async def quiet(deadline):
            probes.append(now() - entered)
            return white

        assert await pacing.wait(quiet) is None
        assert probes[:3] == pytest.approx([0.25, 0.5, 0.75])
        assert now() - entered == pytest.approx(2.0)
        assert pacing.episode_saved_wait_s == pytest.approx(0.95)
        assert pacing.pressure == wait.MAX_WAIT_PRESSURE

        frames = [plain_frame(80), plain_frame(160)]
        entered, previews = now(), []

        async def slow_preview(deadline):
            previews.append(now() - entered)
            await advance(0.03)
            return frames[len(previews) - 1]

        assert await wait.confirm_preview(black, slow_preview) is frames[-1]
        assert previews == pytest.approx([0.1, 0.2])

        entered, previews = now(), []

        async def unavailable(deadline):
            previews.append(now() - entered)
            return None

        assert await wait.confirm_preview(white, unavailable) is None
        assert previews == pytest.approx([0.1])

        pacing = wait.WaitPace()
        pacing.decision("tab", black, remaining_steps=24)
        entered, probes = now(), []

        async def transient(deadline):
            probes.append(now() - entered)
            return white if len(probes) == 1 or len(probes) >= 4 else black

        assert await pacing.wait(transient) is white
        assert probes == pytest.approx([0.12, 0.22, 0.32, 0.42, 0.52])
        assert not pacing.last_wait_deadline
        assert now() - entered == pytest.approx(0.52)
        assert pacing.last_wake_change is VisualChange.STRONG
        assert pacing.episode_saved_wait_s == pytest.approx(0.98)

        pacing = wait.WaitPace()
        pacing.decision("tab", black, remaining_steps=24)
        entered, probes = now(), []
        latest = with_ticker(white, 150)
        assert latest.data != white.data
        assert classify_wait_change(white, latest) is VisualChange.WEAK
        assert classify_wait_change(black, latest) is VisualChange.STRONG
        readiness = iter((white, latest))

        async def weak_motion(deadline):
            probes.append(now() - entered)
            return next(readiness)

        assert await pacing.wait(weak_motion) is latest
        assert probes == pytest.approx([0.12, 0.22])
        assert pacing.episode_saved_wait_s == pytest.approx(1.28)

        pacing = wait.WaitPace()
        pacing.decision("tab", black, remaining_steps=24)
        entered, probes = now(), []
        changing = iter((white, plain_frame(128), plain_frame(180), white, white))

        async def moving_preview(deadline):
            probes.append(now() - entered)
            return next(changing)

        assert await pacing.wait(moving_preview) is white
        assert probes == pytest.approx([0.12, 0.22, 0.32, 0.42, 0.52])
        assert not pacing.last_wait_deadline

        # Strong observations remain fast while credit delays admission.
        pacing = wait.WaitPace(episode_saved_wait_s=2, saved_wait_s=0.5)
        pacing.decision("tab", black, remaining_steps=13)
        entered, probes = now(), []

        async def credit_limited(deadline):
            probes.append(now() - entered)
            return white

        assert await pacing.wait(credit_limited) is white
        assert probes == pytest.approx(
            [0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.75, 0.85]
        )
        assert pacing.episode_saved_wait_s == pytest.approx(2.65)
        assert not pacing.last_wait_deadline and not pacing.late_wake_used

        # The provisional frame must not become the retained action effect.
        local = box_frame(40, (52, 28, 76, 52), (255, 255, 255))
        assert action_visual_effect(black, local, CENTER_REGION)
        assert not action_visual_effect(black, white, CENTER_REGION)
        for provisional, final in ((local, white), (white, local)):
            pacing = wait.WaitPace()
            pacing.decision("tab", black, remaining_steps=24)
            pacing.action_surface = "tab"
            pacing.action_origin = black
            pacing.action_region = CENTER_REGION
            samples = iter((provisional, final, final))

            async def action_preview(deadline):
                assert pacing.action_effect_sample is None
                return next(samples)

            assert await pacing.wait(action_preview) is final
            assert pacing.action_effect_sample is (local if final is local else None)

        # A provisional local effect cannot borrow late wake credit for a
        # final frame that has no localized or structural change.
        pacing = wait.WaitPace(episode_saved_wait_s=3)
        pacing.decision("tab", black, remaining_steps=8)
        pacing.action_surface = "tab"
        pacing.action_origin = black
        pacing.action_region = CENTER_REGION
        entered, probes = now(), []

        async def late_preview(deadline):
            elapsed = now() - entered
            probes.append(elapsed)
            if elapsed < 0.6:
                return black
            if elapsed < 0.7:
                return local
            assert pacing.action_effect_sample is None
            return white

        assert await pacing.wait(late_preview) is None
        assert probes[:5] == pytest.approx([0.12, 0.37, 0.62, 0.72, 0.82])
        assert len(probes) > 5
        assert now() - entered == pytest.approx(2.0)
        assert not pacing.late_wake_used and pacing.last_wait_deadline
        assert pacing.episode_saved_wait_s == pytest.approx(2.5)

        # A retained effect can agree with either the provisional or final
        # frame. Only the final frame may establish progress credit.
        gray = plain_frame(128)
        for evidence, resets in ((gray, True), (white, False)):
            pacing = wait.WaitPace(episode_saved_wait_s=2, saved_wait_s=0.5)
            pacing.decision("tab", black, remaining_steps=24)
            pacing.action_surface = "tab"
            pacing.action_origin = black
            pacing.action_effect_sample = evidence
            entered, probes = now(), []

            async def changing_preview(deadline):
                probes.append(now() - entered)
                assert pacing.action_effect_sample is evidence
                return gray if len(probes) == 1 else white

            assert await pacing.wait(changing_preview) is white
            assert probes == pytest.approx([0.12, 0.22, 0.32])
            assert pacing.last_wake_change is VisualChange.STRONG
            assert pacing.episode_saved_wait_s == pytest.approx(
                0 if resets else 2 + 1.5 - 0.32
            )
            assert pacing.saved_wait_s == pytest.approx(
                1.5 - 0.32 if resets else 0.5 + 1.5 - 0.32
            )

        pacing = wait.WaitPace()
        pacing.decision("tab", black, remaining_steps=24)
        entered, probes = now(), []

        async def failed_preview(deadline):
            probes.append(now() - entered)
            if len(probes) == 1:
                return white
            if len(probes) in (2, 4):
                return None
            return white

        assert await pacing.wait(failed_preview) is white
        assert not pacing.last_wait_deadline
        assert probes == pytest.approx([0.12, 0.22, 0.32, 0.42, 0.52, 0.62])
        assert now() - entered == pytest.approx(0.62)
        assert pacing.episode_saved_wait_s == pytest.approx(0.88)

        pacing.decision("other tab", black, remaining_steps=24)
        assert pacing.pressure == 0
        assert pacing.episode_saved_wait_s == 0 and pacing.progress_credit

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mixed_reply", "immediate_progress"),
    [(True, True), (True, False), (False, False)],
    ids=["mixed-immediate", "mixed-delayed", "pure-delayed"],
)
def test_mixed_wait_uses_anchor_without_consuming_delayed_progress(
    virtual_clock, mixed_reply, immediate_progress
):
    now, advance = virtual_clock
    before = plain_frame(0)
    immediate = box_frame(0, TILE, (128, 128, 128))
    delayed = box_frame(0, TILE, (255, 255, 255))

    async def run():
        pacing = wait.WaitPace(
            pressure=wait.MAX_WAIT_PRESSURE, episode_saved_wait_s=4, saved_wait_s=0.5
        )
        pacing.decision("tab", before, remaining_steps=2)
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        if not mixed_reply:
            pacing.decision("tab", before, remaining_steps=2)
        starts = []
        probes = iter(
            [ScreenSample(immediate.data), delayed]
            if immediate_progress
            else [immediate, ScreenSample(immediate.data), delayed]
        )

        async def capture(deadline):
            starts.append(now())
            assert now() < deadline
            assert pacing.pressure == wait.MAX_WAIT_PRESSURE
            assert pacing.episode_saved_wait_s == 4
            assert pacing.saved_wait_s == 0.5
            assert not pacing.progress_credit
            if mixed_reply and len(starts) == 1:
                await advance(0.15)
                return immediate if immediate_progress else before
            return next(probes)

        options = {"post_action_surface": "tab"} if mixed_reply else {}
        released = await pacing.wait(capture, **options)
        assert released is delayed
        expected = (
            [0, 0.15, 0.25]
            if immediate_progress
            else [0, 0.15, 0.25, 0.35] if mixed_reply else [0.12, 0.22, 0.32]
        )
        assert starts == pytest.approx(expected)
        assert pacing.pressure == 1
        assert pacing.episode_saved_wait_s == 0
        assert not pacing.progress_credit
        assert pacing.action_effect_sample is None
        assert pacing.last_wake_change is VisualChange.STRONG

        pacing.decision("tab", released, remaining_steps=2)
        entered = now()

        async def unrelated_change(deadline):
            return before

        await pacing.wait(unrelated_change)
        assert now() - entered == pytest.approx(1.5)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("update_s", "reply_s", "ready_s", "refresh_reply", "adaptive"),
    [
        pytest.param(*scenario, adaptive, id=f"{mode}-{name}")
        for name, scenario in [
            ("continuous-68s", (0.1, 1.6, 68, None)),
            ("upload-40s", (2.5, 0.3, 40, None)),
            ("mixed-refresh", (1, 0.3, 26.5, "mixed")),
            ("separate-refresh-19s", (1, 0.3, 19, "separate")),
            ("separate-refresh-26.5s", (1, 0.3, 26.5, "separate")),
            ("alternating-refresh", (1, 0.3, 26.5, "alternating")),
            ("local-feedback-mixed", (1, 0.3, 26.5, "local-mixed")),
            ("local-feedback-separate", (1, 0.3, 26.5, "local-separate")),
            (
                "delayed-local-feedback-separate",
                (1, 0.3, 26.5, "delayed-local-separate"),
            ),
            ("background-animation-separate", (1, 0.3, 26.5, "background-separate")),
            ("structured-periodic", (0.3, 0.3, 26.5, "structured-periodic")),
            ("structured-random", (1.0, 0.3, 26.5, "structured-random")),
        ]
        for adaptive, mode in ((False, "fixed"), (True, "adaptive"))
        if adaptive or name != "delayed-local-feedback-separate"
    ]
    + [
        pytest.param(
            1.0,
            0.3,
            24.70,
            "structured-random-settle-hit",
            True,
            id="adaptive-structured-random-settle-hit",
        ),
        pytest.param(
            0.3,
            0.22,
            26.65,
            "structured-periodic-late",
            True,
            id="adaptive-structured-periodic-late",
        ),
        pytest.param(
            1.0,
            0.18,
            26.75,
            "structured-random-early",
            True,
            id="adaptive-structured-random-late",
        ),
    ],
)
def test_long_wait_task_finishes_within_25_steps(
    virtual_clock, monkeypatch, update_s, reply_s, ready_s, refresh_reply, adaptive
):
    now, advance = virtual_clock
    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=now))
    monkeypatch.setattr(
        browser, "asyncio", SimpleNamespace(sleep=advance, timeout=asyncio.timeout)
    )
    progress = [plain_frame(shade) for shade in (0, 64, 128, 192)]
    refreshed_progress = [plain_frame(shade) for shade in (32, 96, 160, 224)]
    settle_hit_case = refresh_reply == "structured-random-settle-hit"
    actionable = (
        ready_control_frame(int(ready_s / update_s))
        if settle_hit_case
        else plain_frame(255)
    )
    settle_hits = []
    settle_misses = []
    refreshes = 0
    feedback_at = float("inf")
    probe_times = []
    local_feedback = refresh_reply in ("local-mixed", "local-separate")
    delayed_local_feedback = refresh_reply == "delayed-local-separate"
    background_animation = refresh_reply == "background-separate"
    structured_animation = refresh_reply in (
        "structured-periodic",
        "structured-periodic-late",
        "structured-random",
        "structured-random-early",
        "structured-random-settle-hit",
    )
    loading = [loading_frame(shade) for shade in (20, 65, 110, 155)]
    assert all(
        not spatial_visual_change(loading[index - 1], frame)
        for index, frame in enumerate(loading)
    )
    local_frames = []
    for tile in (50, 180):
        frames = []
        for ticker in (20, 150):
            image = Image.new("RGB", (128, 80), (20,) * 3)
            draw = ImageDraw.Draw(image)
            draw.rectangle(TILE, fill=(tile,) * 3)
            draw.rectangle((2, 2, 6, 6), fill=(ticker,) * 3)
            frames.append(jpeg_frame(image))
        assert classify_wait_change(*frames) is VisualChange.WEAK
        local_frames.append(frames)

    def current_frame():
        if now() >= ready_s:
            return actionable
        if delayed_local_feedback:
            index = refreshes if now() >= feedback_at else max(0, refreshes - 1)
            return local_frames[index % 2][0]
        elif local_feedback:
            return local_frames[refreshes % 2][int(now() / update_s) % 2]
        elif background_animation:
            return loading[int(now() / update_s) % len(loading)]
        elif structured_animation:
            phase = int(now() / update_s)
            if refresh_reply in ("structured-periodic", "structured-periodic-late"):
                return structured_loading_frame(phase % 4, nonrepeating=False)
            else:
                return structured_loading_frame(phase, nonrepeating=True)
        else:
            pass
        frames = refreshed_progress if refreshes % 2 else progress
        return frames[int(now() / update_s) % len(frames)]

    async def capture(deadline):
        probe_times.append(now())
        assert now() < deadline
        return current_frame()

    async def run():
        nonlocal refreshes, feedback_at
        pacing = wait.WaitPace()
        frame = current_frame()
        clicked = False
        awaiting_wait_reply = False
        fast_waits = credit_delayed_waits = 0
        ordinary_late_wakes = borrowed_late_wakes = 0
        late_wake_used = False
        ready_wait_remaining = None
        for step in range(1, 26):
            ready = frame is actionable
            if adaptive:
                saved_before_decision = pacing.episode_saved_wait_s
                pacing.decision("tab", frame, remaining_steps=25 - step)
                assert pacing.episode_saved_wait_s == saved_before_decision
            await advance(reply_s)
            if clicked:
                if settle_hit_case:
                    assert len(settle_hits) == 1
                    assert len(settle_misses) == 10
                if adaptive and refresh_reply and not local_feedback:
                    assert fast_waits and credit_delayed_waits
                if delayed_local_feedback:
                    assert ordinary_late_wakes and borrowed_late_wakes
                if refresh_reply == "structured-periodic-late":
                    assert ready_wait_remaining == 3
                elif refresh_reply == "structured-random-early":
                    assert ready_wait_remaining == 2
                return step  # DONE consumes a model decision.
            if ready:
                clicked = True
                await advance(0.4)  # Normal post-click settle.
                frame = current_frame()
                continue
            mixed_reply = not awaiting_wait_reply and (
                refresh_reply in ("mixed", "local-mixed")
                or (refresh_reply == "alternating" and refreshes % 2 == 0)
                or (refresh_reply == "structured-random-early" and refreshes == 0)
            )
            if refresh_reply and not awaiting_wait_reply:
                refreshes += 1
                if delayed_local_feedback:
                    feedback_at = now() + 0.8
                if adaptive:
                    if refresh_reply in (
                        "structured-random",
                        "structured-random-early",
                    ):
                        pacing.action_succeeded(origin=None, surface="tab")
                    else:
                        pacing.action_succeeded(
                            CENTER_REGION,
                            origin=(current_frame() if settle_hit_case else frame),
                            surface="tab",
                        )
                if not mixed_reply:
                    if (
                        adaptive
                        and (structured_animation or delayed_local_feedback)
                        and pacing.action_origin is not None
                    ):
                        started = now()
                        saved_wait_s = pacing.saved_wait_s
                        episode_saved_wait_s = pacing.episode_saved_wait_s
                        released = await browser.BrowserActions.observe_settle(
                            None,
                            SimpleNamespace(capture=capture),
                            pacing.action_origin,
                            pacing.action_region,
                            started + browser.ANSWERED_AT_S,
                            started + browser.SETTLE_S,
                        )
                        assert pacing.saved_wait_s == saved_wait_s
                        assert pacing.episode_saved_wait_s == episode_saved_wait_s
                        if released is not None:
                            settle_hits.append(now())
                            if settle_hit_case:
                                assert released is actionable
                                assert now() == pytest.approx(
                                    started + browser.ANSWERED_AT_S
                                )
                                assert now() == pytest.approx(24.90)
                                assert step == 21
                        else:
                            settle_misses.append(now())
                        frame = released if released is not None else current_frame()
                    else:
                        await advance(0.4)
                        frame = current_frame()
                    awaiting_wait_reply = True
                    continue
            awaiting_wait_reply = False
            if adaptive:
                previous_debt_s, entered = pacing.episode_saved_wait_s, now()
                limit_s = pacing.episode_credit_limit_s
                probe_times.clear()
                options = {"post_action_surface": "tab"} if mixed_reply else {}
                released = await pacing.wait(capture, **options)
                elapsed = now() - entered
                if released is actionable:
                    ready_wait_remaining = 25 - step
                late_feedback_released = delayed_local_feedback and released in (
                    local_frames[0][0],
                    local_frames[1][0],
                )
                if late_feedback_released:
                    assert pacing.last_wake_change is VisualChange.STRONG
                    assert pacing.episode_saved_wait_s == pytest.approx(
                        max(0, previous_debt_s + wait.WAIT_TIMEOUT_S - elapsed)
                    )
                else:
                    pass
                borrowed = not late_wake_used and pacing.late_wake_used
                late_wake_used = pacing.late_wake_used
                if borrowed:
                    assert released is not None
                    assert pacing.last_wake_change is VisualChange.STRONG
                    assert pacing.episode_saved_wait_s == pytest.approx(
                        max(0, previous_debt_s + wait.WAIT_TIMEOUT_S - elapsed)
                    )
                    assert pacing.episode_saved_wait_s <= wait.MAX_SAVED_WAIT_S + 1e-9
                else:
                    assert (
                        pacing.episode_saved_wait_s
                        <= max(previous_debt_s, limit_s) + 1e-9
                    )
                if borrowed:
                    pass
                elif structured_animation and released is actionable:
                    assert pacing.episode_saved_wait_s == 0 or (
                        pacing.episode_saved_wait_s
                        == pytest.approx(max(0, previous_debt_s + 1.5 - elapsed))
                    )
                elif (
                    local_feedback or delayed_local_feedback or background_animation
                ) and released is actionable:
                    assert pacing.episode_saved_wait_s == 0
                else:
                    assert pacing.episode_saved_wait_s == pytest.approx(
                        max(0, previous_debt_s + 1.5 - elapsed)
                    )
                if released is None:
                    assert pacing.action_effect_sample is None
                elif not borrowed:
                    release_limit_s = (
                        max(0, limit_s - 1.5)
                        if pacing.last_wake_change is VisualChange.WEAK
                        else limit_s
                    )
                    assert pacing.episode_saved_wait_s <= release_limit_s + 1e-9
                if late_feedback_released:
                    if borrowed:
                        borrowed_late_wakes += 1
                    else:
                        ordinary_late_wakes += 1
                if (
                    released is not None
                    and elapsed < 1.5
                    and not (local_feedback and released is actionable)
                    and not (structured_animation and released is actionable)
                ):
                    fast_waits += 1
                    if local_feedback:
                        assert pacing.last_wake_change is VisualChange.WEAK
                        assert pacing.action_effect_sample is not None
                change_probes = probe_times[int(mixed_reply) :]
                if (
                    change_probes
                    and not borrowed
                    and not (local_feedback and released is actionable)
                    and not (structured_animation and released is actionable)
                    and previous_debt_s + 1.5 - (change_probes[0] - entered)
                    > (max(0, limit_s - 1.5) if local_feedback else limit_s) + 1e-9
                ):
                    assert released is None or elapsed > change_probes[0] - entered
                    credit_delayed_waits += 1
                frame = released or current_frame()
            else:
                await advance(1.5)
                frame = current_frame()
        pytest.fail(f"25 decisions exhausted at {now():.2f}s")

    assert asyncio.run(run()) <= 25


@pytest.mark.parametrize("reset", ["progress", "surface"])
def test_late_wake_is_replenished_only_by_progress_or_surface(virtual_clock, reset):
    now, _ = virtual_clock
    before = plain_frame(20)
    first = box_frame(20, TILE, (100,) * 3)
    second = box_frame(20, TILE, (230,) * 3)
    third = box_frame(20, TILE, (40,) * 3)
    assert classify_wait_change(before, first) is VisualChange.STRONG
    assert classify_wait_change(first, second) is VisualChange.STRONG
    assert classify_wait_change(second, third) is VisualChange.STRONG
    assert action_visual_effect(second, third, CENTER_REGION)
    assert spatial_visual_change(first, second)

    async def run():
        pacing = wait.WaitPace()
        pacing.decision("tab", before, remaining_steps=24)
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        pacing.decision("tab", before, remaining_steps=24)

        async def first_capture(deadline):
            return first

        assert await pacing.wait(first_capture) is first
        assert not pacing.late_wake_used
        assert (
            pacing.action_effect_sample is first and pacing.effect_needs_spatial_change
        )
        assert pacing.episode_saved_wait_s == pytest.approx(1.28)

        pacing.action_succeeded(CENTER_REGION, origin=first, surface="tab")
        pacing.decision("tab", first, remaining_steps=3)

        async def second_capture(deadline):
            return second

        assert await pacing.wait(second_capture) is second
        assert pacing.late_wake_used and not pacing.progress_credit
        assert (
            pacing.action_effect_sample is second and pacing.effect_needs_spatial_change
        )
        assert pacing.episode_saved_wait_s == pytest.approx(2.66)

        pacing.action_succeeded(CENTER_REGION, origin=second, surface="tab")
        pacing.decision("tab", second, remaining_steps=3)
        assert pacing.late_wake_used
        entered = now()

        async def third_capture(deadline):
            if now() - entered < 0.25:
                return second
            else:
                assert (
                    2.66 + wait.WAIT_TIMEOUT_S - (now() - entered)
                    <= wait.MAX_SAVED_WAIT_S
                )
                return third

        assert await pacing.wait(third_capture) is None
        assert now() - entered == pytest.approx(3.5)
        assert pacing.late_wake_used and not pacing.progress_credit
        assert pacing.episode_saved_wait_s == pytest.approx(0.66)

        if reset == "surface":
            pacing.decision("other", third, remaining_steps=2)
            assert not pacing.late_wake_used and pacing.progress_credit
            assert pacing.episode_saved_wait_s == 0
        else:
            pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
            pacing.decision("tab", before, remaining_steps=2)
            entered = now()

            async def progress_capture(deadline):
                return first if now() - entered < 0.2 else second

            assert await pacing.wait(progress_capture) is second
            assert now() - entered == pytest.approx(0.22)
            assert not pacing.late_wake_used and not pacing.progress_credit
            assert pacing.episode_saved_wait_s == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("remaining_steps", "ready_s", "expected_s", "releases", "context"),
    [
        (2, 1.65, 1.72, True, "same"),
        (3, 3.25, 3.32, True, "same"),
        (2, None, 3.5, False, "same"),
        (3, None, 3.5, False, "same"),
        (1, 1.65, 1.72, True, "same"),
        (4, None, 2.0, False, "same"),
        (2, None, 2.0, False, "none"),
        (2, None, 2.0, False, "other"),
        (2, None, 2.0, False, "credit"),
        (2, None, 3.5, False, "mixed"),
        pytest.param(2, 2.10, 2.12, True, "no-origin", id="no-origin-high-pressure"),
    ],
)
def test_low_budget_wait_bounds_ambient_wakes_and_repays_debt(
    virtual_clock, remaining_steps, ready_s, expected_s, releases, context
):
    now, _ = virtual_clock
    baseline = structured_loading_frame(0, nonrepeating=True)
    ambient = structured_loading_frame(1, nonrepeating=True)
    ready = page_frame(2)
    assert classify_wait_change(baseline, ambient) is VisualChange.STRONG
    assert not spatial_visual_change(baseline, ambient)
    assert spatial_visual_change(baseline, ready)

    async def run():
        initial_debt = 0.8 if context == "no-origin" else 3.0
        pressure = wait.MAX_WAIT_PRESSURE if context == "no-origin" else 3
        pacing = wait.WaitPace(
            pressure=pressure, episode_saved_wait_s=initial_debt, saved_wait_s=0.5
        )
        pacing.decision("tab", baseline, remaining_steps=remaining_steps)
        if context != "none":
            pacing.action_succeeded(
                origin=None if context == "no-origin" else baseline,
                surface="other" if context == "other" else "tab",
            )
        if context != "mixed":
            pacing.decision("tab", baseline, remaining_steps=remaining_steps)
        if context == "no-origin":
            assert pacing.action_surface == "tab" and not pacing.action_pending
            assert pacing.action_origin is None and pacing.action_effect_sample is None
        else:
            pass
        pacing.progress_credit = context == "credit"
        entered, captures = now(), []

        async def capture(deadline):
            assert now() < deadline
            assert pacing.episode_saved_wait_s == initial_debt
            if context == "mixed" and not captures:
                sample = baseline
            elif context == "credit":
                sample = baseline
            else:
                sample = (
                    ready
                    if ready_s is not None and now() - entered >= ready_s
                    else ambient
                )
            captures.append((now() - entered, sample))
            return sample

        options = {"post_action_surface": "tab"} if context == "mixed" else {}
        released = await pacing.wait(capture, **options)
        assert released is (ready if releases else None)
        assert now() - entered == pytest.approx(expected_s)
        if releases:
            assert released is captures[-1][1]
            assert pacing.last_wake_change is VisualChange.STRONG
            assert pacing.late_wake_used and not pacing.progress_credit
            assert pacing.episode_saved_wait_s == pytest.approx(
                initial_debt + wait.WAIT_TIMEOUT_S - expected_s
            )
            if context == "no-origin":
                assert captures[0][0] == pytest.approx(0.12)
        else:
            assert not pacing.late_wake_used
            assert pacing.episode_saved_wait_s == pytest.approx(
                initial_debt + wait.WAIT_TIMEOUT_S - expected_s
            )
            assert pacing.saved_wait_s == pytest.approx(max(0, 0.5 + 1.5 - expected_s))

    asyncio.run(run())


@pytest.mark.parametrize(
    ("episode_debt_s", "elapsed_s", "releases", "remaining_debt_s", "weak_first"),
    [
        (3.6, 1.1, True, 4.0, False),
        (4.0, 1.5, False, 4.0, False),
        (4.25, 1.75, False, 4.0, False),
        (5.0, 2.0, False, 4.5, False),
        (2.4, 0.22, True, 3.68, True),
    ],
)
def test_mixed_wait_probes_before_credit_allows_release(
    virtual_clock, episode_debt_s, elapsed_s, releases, remaining_debt_s, weak_first
):
    now, _ = virtual_clock
    before, anchor = plain_frame(0), plain_frame(75)
    updated = box_frame(75, TILE, (0, 128, 0))
    weak = box_frame(75, (2, 2, 6, 6), (180, 180, 180))
    assert looks_same(anchor, updated)
    assert classify_wait_change(anchor, updated) is VisualChange.STRONG
    assert classify_wait_change(anchor, weak) is VisualChange.WEAK

    async def run():
        pacing = wait.WaitPace()
        pacing.decision("tab", before, remaining_steps=24)
        pacing.episode_saved_wait_s = episode_debt_s
        pacing.action_succeeded(origin=anchor, surface="tab")
        captures = []

        async def capture(deadline):
            assert now() < deadline
            if not captures:
                sample = anchor
            elif len(captures) == 1 and weak_first:
                sample = weak
            else:
                sample = ScreenSample(updated.data)
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(capture, post_action_surface="tab")
        assert released is (captures[-1][1] if releases else None)
        assert now() == pytest.approx(elapsed_s)
        assert [started for started, _ in captures[:2]] == pytest.approx([0.0, 0.12])
        assert pacing.episode_saved_wait_s == pytest.approx(remaining_debt_s)

    asyncio.run(run())


@pytest.fixture
def mixed_wait_frames():
    boxes = {
        "local": (20, 24, 38, 40),
        "wide": (8, 17, 64, 49),
        "remote": (72, 6, 112, 15),
        "external": (88, 20, 105, 40),
        "ready": (70, 20, 120, 65),
    }
    states = {
        "before": (),
        "broad": ("wide", "remote"),
        "external": ("external",),
        "both": ("local", "external"),
        "ready": ("ready",),
    }
    frames = {}
    for state, regions in states.items():
        image = Image.new("RGB", (128, 80), (20, 20, 20))
        draw = ImageDraw.Draw(image)
        for region in regions:
            draw.rectangle(boxes[region], fill=(230, 230, 230))
        frames[state] = jpeg_frame(image)
    return frames


def test_strong_only_wait_change_skips_full_resolution_comparison(monkeypatch):
    before = plain_frame(20)
    weak = with_ticker(before, 150)
    strong = plain_frame(230)
    assert classify_wait_change(before, weak) is VisualChange.WEAK

    def unexpected_small_change(*args, **kwargs):
        pytest.fail("A strong-only check must skip the full-resolution comparison")

    monkeypatch.setattr(screen, "small_change", unexpected_small_change)
    assert (
        classify_wait_change(before, before, strong_only=True) is VisualChange.UNCHANGED
    )
    assert (
        classify_wait_change(before, weak, strong_only=True) is VisualChange.UNCHANGED
    )
    assert classify_wait_change(before, strong, strong_only=True) is VisualChange.STRONG

    image = Image.new("RGB", (1280, 800), (20, 20, 20))
    original = jpeg_frame(image)
    ImageDraw.Draw(image).rectangle((100, 100, 107, 107), fill="white")
    tiny_change = jpeg_frame(image)
    brighter = jpeg_frame(Image.new("RGB", (1280, 800), (40, 40, 40)))
    unsupported = io.BytesIO()
    image.save(unsupported, "PNG")
    exact_calls = []

    def exact(first, second, *, strong_only=False):
        exact_calls.append((first, second, strong_only))
        return classify_wait_change(first, second, strong_only=strong_only)

    monkeypatch.setattr(screen, "classify_wait_change", exact)
    assert (
        screen.classify_wait_observation(original, original) is VisualChange.UNCHANGED
    )
    assert "reduced_observation" not in vars(original)
    assert (
        screen.classify_wait_observation(original, tiny_change)
        is VisualChange.UNCHANGED
    )
    assert not exact_calls
    assert "thumbnail" not in vars(original) and "pacing_thumbnail" not in vars(
        original
    )
    assert screen.classify_wait_observation(original, brighter) is classify_wait_change(
        original, brighter, strong_only=True
    )
    png = ScreenSample(unsupported.getvalue())
    screen.classify_wait_observation(original, png)
    assert exact_calls == [(original, brighter, True), (original, png, True)]


@pytest.mark.parametrize(
    ("scenario", "anchor_state", "probe_state", "elapsed_s"),
    [
        ("external_only", "external", "external", 0.25),
        ("transient_external", "external", "before", 1.5),
        ("wide_feedback", "broad", "broad", 1.5),
        ("local_and_remote", "both", "both", 1.5),
        ("credit_exhausted", "external", "external", 1.5),
        ("surface_changed", "both", "both", 1.5),
        ("no_action_region", "both", "both", 0.25),
    ],
)
def test_mixed_wait_preserves_unobserved_anchor_change(
    virtual_clock, mixed_wait_frames, scenario, anchor_state, probe_state, elapsed_s
):
    now, _ = virtual_clock
    before, anchor = mixed_wait_frames["before"], mixed_wait_frames[anchor_state]
    broad_feedback = mixed_wait_frames["broad"]
    region = (0.08, 0.14, 0.42, 0.66)
    assert classify_wait_change(before, broad_feedback) is VisualChange.STRONG
    assert action_visual_effect(before, broad_feedback, region)
    assert classify_wait_change(before, anchor) is VisualChange.STRONG
    surface_changed = scenario == "surface_changed"

    async def run():
        pacing = wait.WaitPace(pressure=3)
        pacing.decision(
            "tab", before, remaining_steps=2 if scenario == "credit_exhausted" else 7
        )
        pacing.action_succeeded(
            None if scenario == "no_action_region" else region,
            origin=before,
            surface="tab",
        )
        captures = []

        async def capture(deadline):
            assert deadline == pytest.approx(1.5)
            assert now() < deadline
            if not captures:
                sample = anchor
            else:
                assert pacing.pressure == (0 if surface_changed else 3)
                assert pacing.progress_credit is surface_changed
                assert pacing.episode_saved_wait_s == 0.0
                assert (pacing.action_effect_sample is anchor) is (
                    scenario in ("wide_feedback", "local_and_remote")
                )
                sample = ScreenSample(mixed_wait_frames[probe_state].data)
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(
            capture, post_action_surface="other tab" if surface_changed else "tab"
        )
        assert captures[0][0] == 0
        if elapsed_s < 1.5:
            assert released is captures[-1][1]
            assert [started for started, _ in captures] == pytest.approx(
                [0, 0.12, 0.22, 0.25]
            )
            assert pacing.last_wake_change is VisualChange.STRONG
            assert pacing.episode_saved_wait_s == pytest.approx(1.25)
            assert pacing.pressure == 4
        else:
            assert released is None
            assert pacing.last_wake_change is None
            assert pacing.episode_saved_wait_s == 0.0
            assert pacing.pressure == (0 if surface_changed else 3)
        assert now() == pytest.approx(elapsed_s)
        assert pacing.saved_wait_s == pytest.approx(1.5 - elapsed_s)
        assert not pacing.progress_credit

    asyncio.run(run())


@pytest.mark.parametrize("recovery", [False, True], ids=["wide-feedback", "recovery"])
def test_mixed_wait_can_confirm_progress_after_anchor_recovery(
    virtual_clock, mixed_wait_frames, monkeypatch, recovery
):
    def unexpected_spatial_check(before, after):
        pytest.fail("Pointer-local evidence must not use the spatial fallback")

    monkeypatch.setattr(wait, "spatial_visual_change", unexpected_spatial_check)
    now, _ = virtual_clock
    frames = mixed_wait_frames
    region = (0.08, 0.14, 0.42, 0.66)
    before = frames["before"]
    anchor = frames["external" if recovery else "broad"]
    first_probe = frames["both" if recovery else "broad"]
    ready = frames["ready"]
    assert action_visual_effect(before, anchor, region) is not recovery
    assert action_visual_effect(before, first_probe, region)
    assert classify_wait_change(first_probe, ready) is VisualChange.STRONG

    async def run():
        pacing = wait.WaitPace(pressure=3, episode_saved_wait_s=4.0)
        pacing.decision("tab", before, remaining_steps=24)
        pacing.action_succeeded(region, origin=before, surface="tab")
        captures = []

        async def capture(deadline):
            assert now() < deadline
            assert pacing.episode_saved_wait_s == 4.0
            assert pacing.pressure == 3
            assert not pacing.progress_credit
            if not captures:
                sample = anchor
            elif len(captures) == 1:
                assert pacing.action_effect_sample is (None if recovery else anchor)
                sample = ScreenSample(first_probe.data)
            else:
                assert pacing.action_effect_sample is (
                    captures[1][1] if recovery else anchor
                )
                sample = ScreenSample(ready.data)
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(capture, post_action_surface="tab")
        assert [started for started, _ in captures] == pytest.approx([0, 0.12, 0.22])
        assert released is captures[-1][1]
        assert pacing.last_wake_change is VisualChange.STRONG
        assert pacing.episode_saved_wait_s == 0
        assert pacing.pressure == 1
        assert not pacing.progress_credit
        assert pacing.action_effect_sample is None

    asyncio.run(run())


@pytest.mark.parametrize("origin_mode", ["last-action", "none", "other-surface"])
@pytest.mark.parametrize("ready_at_anchor", [False, True])
def test_mixed_wait_uses_only_the_last_action_origin(
    virtual_clock, mixed_wait_frames, origin_mode, ready_at_anchor
):
    now, _ = virtual_clock
    before = mixed_wait_frames["before"]
    panel = mixed_wait_frames["external"]
    ready = mixed_wait_frames["ready"]

    async def run():
        pacing = wait.WaitPace(pressure=3)
        pacing.decision("tab", before, remaining_steps=7)
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        pacing.action_attempted()
        pacing.action_succeeded(
            CENTER_REGION,
            origin=None if origin_mode == "none" else panel,
            surface="other tab" if origin_mode == "other-surface" else "tab",
        )
        captures = []

        async def capture(deadline):
            assert now() < deadline
            sample = ready if ready_at_anchor or now() >= 1.0 else panel
            sample = ScreenSample(sample.data)
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(capture, post_action_surface="tab")
        expected = (
            (0.25 if origin_mode == "last-action" else 1.5) if ready_at_anchor else 1.02
        )
        assert now() == pytest.approx(expected)
        assert captures[0][0] == 0
        if expected < 1.5:
            assert released is captures[-1][1] and released.data == ready.data
        else:
            assert released is None
        assert pacing.episode_saved_wait_s == pytest.approx(1.5 - expected)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("entered", "settle_until", "ready_at", "expected", "observed_at"),
    [
        (0.0, 0.4, 0.0, 0.4, None),
        (0.25, 0.4, 0.0, 0.4, None),
        (0.6, 0.4, 0.0, 0.72, None),
        (0.0, 0.4, 0.7, 0.7, None),
        (0.0, 0.4, 0.0, 0.4, -1.0),
    ],
)
def test_mixed_wait_overlaps_settle_without_releasing_early(
    virtual_clock, entered, settle_until, ready_at, expected, observed_at
):
    now, advance = virtual_clock
    before, ready = plain_frame(0), plain_frame(255)

    async def run():
        pacing = wait.WaitPace(progress_credit=True)
        timing = {"observed_at": observed_at} if observed_at is not None else {}
        pacing.decision("tab", before, remaining_steps=24, **timing)
        pacing.action_succeeded(origin=before, surface="tab")
        await advance(entered)
        captures = []

        async def capture(deadline):
            assert deadline == pytest.approx(entered + wait.WAIT_TIMEOUT_S)
            sample = ready if now() >= ready_at else before
            captures.append((now(), sample))
            return sample

        released = await pacing.wait(
            capture, post_action_surface="tab", release_not_before=settle_until
        )
        assert captures[0][0] == pytest.approx(entered)
        assert all(started >= settle_until for started, _ in captures[1:])
        assert now() == pytest.approx(expected)
        assert released is captures[-1][1] is ready

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reply", "action_kind"),
    [
        ("pure", "local"),
        ("mixed", "local"),
        ("mixed-delayed", "local"),
        ("pure", "keyboard"),
        ("pure", "remote"),
        ("pure", "full-page"),
        ("pure", "full-page-no-origin"),
        ("pure", "remote-no-origin"),
        ("pure-late", "local"),
        ("pure-late", "keyboard"),
        ("pure-late", "remote"),
        ("pure-late-capped", "local"),
        ("pure-provisional", "local"),
        ("pure-provisional-aged", "local"),
    ],
)
def test_ten_turn_interaction_keeps_fast_waits_at_the_same_position(
    virtual_clock, monkeypatch, reply, action_kind
):
    now, advance = virtual_clock
    if reply in (
        "pure-late",
        "pure-late-capped",
        "pure-provisional",
        "pure-provisional-aged",
    ):
        provisional_case = reply.startswith("pure-provisional")
        aged = reply == "pure-provisional-aged"
        capped = reply == "pure-late-capped"
        initial_debt = 4.0 if capped else 3.0 if provisional_case else 0.46
        before = plain_frame(20)
        provisional = box_frame(20, TILE, (100, 100, 100))
        ready = box_frame(20, TILE, (230, 230, 230))
        region = {
            "local": CENTER_REGION,
            "keyboard": None,
            "remote": (0.75, 0.15, 0.95, 0.65),
        }[action_kind]
        assert spatial_visual_change(before, ready)
        assert action_visual_effect(before, ready, region) is (action_kind == "local")
        origin = before if provisional_case else with_ticker(before, 150)
        effect_references = []

        def effect(reference, sample, action_region):
            effect_references.append(reference)
            return action_visual_effect(reference, sample, action_region)

        monkeypatch.setattr(wait, "action_visual_effect", effect)

        async def run_late():
            pacing = wait.WaitPace(pressure=3, episode_saved_wait_s=initial_debt)
            pacing.decision("tab", before, remaining_steps=1)
            pacing.action_succeeded(region, origin=origin, surface="tab")
            baseline = provisional if provisional_case else before
            pacing.decision("tab", baseline, remaining_steps=1)
            assert pacing.action_effect_sample is None
            checks = []
            if aged:
                baseline = with_ticker(provisional, 150)
                pacing.decision("tab", baseline, remaining_steps=1, observed_at=now())
                await advance(0.20)
                pacing.pressure = 0

                def classify_probe(before, after, *, strong_only=False):
                    checks.append((before, after, strong_only))
                    return classify_wait_change(before, after, strong_only=strong_only)

                monkeypatch.setattr(wait, "classify_wait_change", classify_probe)
            entered, captures = now(), []

            async def capture(deadline):
                assert now() < deadline
                assert pacing.episode_saved_wait_s == initial_debt
                if not captures:
                    assert pacing.action_effect_sample is (
                        provisional if provisional_case else None
                    )
                sample = (
                    baseline
                    if provisional_case and not aged and not captures
                    else ready
                )
                captures.append(now() - entered)
                return sample

            released = await pacing.wait(capture)
            if capped:
                assert released is None
                assert captures[:2] == pytest.approx([0.12, 0.22])
                assert now() - entered == pytest.approx(2.0)
                assert pacing.episode_saved_wait_s == pytest.approx(3.5)
                assert not pacing.late_wake_used and not pacing.progress_credit
            else:
                assert released is ready
                assert captures == pytest.approx(
                    [0] if aged else [0.12, 0.22] if provisional_case else [0.12]
                )
                assert pacing.last_wake_change is VisualChange.STRONG
                if provisional_case:
                    assert pacing.episode_saved_wait_s == 0
                    assert not pacing.late_wake_used and not pacing.progress_credit
                else:
                    assert pacing.late_wake_used and not pacing.progress_credit
                    assert pacing.episode_saved_wait_s == pytest.approx(
                        initial_debt + wait.WAIT_TIMEOUT_S - (now() - entered)
                    )
                    assert pacing.action_effect_sample is ready
                    assert pacing.effect_needs_spatial_change
                    assert pacing.pressure == 4
            if reply == "pure-late":
                assert any(reference is before for reference in effect_references)
            if aged:
                assert any(
                    first is provisional and second is ready
                    for first, second, _ in checks
                )
                assert all(strong_only for _, _, strong_only in checks)

        asyncio.run(run_late())
        return
    if action_kind in ("full-page", "full-page-no-origin", "remote-no-origin"):
        pages = (
            [box_frame(20, (78, 15, 115, 50), (shade,) * 3) for shade in (40, 130, 240)]
            if action_kind == "remote-no-origin"
            else [page_frame(state) for state in range(3)]
        )

        async def run_generic():
            pacing = wait.WaitPace(episode_saved_wait_s=3.0)
            frame = pages[0]
            for turn in range(10):
                pacing.decision("tab", frame, remaining_steps=24 - 2 * turn)
                anchor = pages[(2 * turn + 1) % 3]
                ready = pages[(2 * turn + 2) % 3]
                assert spatial_visual_change(frame, anchor)
                assert spatial_visual_change(anchor, ready)
                pacing.action_succeeded(
                    origin=frame if action_kind == "full-page" else None,
                    surface="tab",
                )
                pacing.decision("tab", anchor, remaining_steps=23 - 2 * turn)
                entered = now()
                captures = []

                async def capture(deadline):
                    captures.append(now() - entered)
                    assert now() < deadline
                    assert pacing.action_effect_sample is anchor
                    assert pacing.effect_needs_spatial_change == (
                        action_kind != "remote-no-origin"
                    )
                    return ready if now() >= entered + 0.08 else anchor

                frame = await pacing.wait(capture)
                assert frame is ready
                assert captures == pytest.approx([0.12, 0.22])
                assert now() - (entered + 0.08) == pytest.approx(0.14)
                assert pacing.last_wake_change is VisualChange.STRONG
                assert pacing.episode_saved_wait_s <= wait.MAX_SAVED_WAIT_S

        asyncio.run(run_generic())
        return
    else:
        pass
    mixed_reply = reply != "pure"
    delayed = reply == "mixed-delayed"
    # The delayed case must have enough ordinary credit to admit a weak wake on PR 2.3.
    mixed_steps = 24 if delayed else 11
    ready = [box_frame(shade, TILE, (0, 128, 0)) for shade in (20, 24)]
    waiting = [box_frame(shade, TILE, (75, 75, 75)) for shade in (20, 24)]

    async def run():
        pacing = wait.WaitPace()
        frame = ready[0]
        pacing.decision("tab", ready[1], remaining_steps=21)

        async def first_ambient_change(deadline):
            assert now() < deadline
            return frame

        assert await pacing.wait(first_ambient_change) is frame
        assert pacing.episode_saved_wait_s > 0

        for turn in range(10):
            remaining_steps = mixed_steps - turn if mixed_reply else 20 - 2 * turn
            pacing.decision("tab", frame, remaining_steps=remaining_steps)
            region = {
                "local": CENTER_REGION,
                "keyboard": None,
                "remote": (0.75, 0.15, 0.95, 0.65),
            }[action_kind]
            pacing.action_succeeded(region, origin=frame, surface="tab")
            anchor = waiting[turn % 2]
            updated = ready[(turn + 1) % 2]
            if delayed:
                weak_frames = [with_ticker(anchor, shade) for shade in (110, 150)]
                assert all(
                    classify_wait_change(anchor, sample) is VisualChange.WEAK
                    for sample in weak_frames
                )
            if mixed_reply:
                samples = iter((anchor, updated))
                options = {"post_action_surface": "tab"}
            else:
                pacing.decision("tab", anchor, remaining_steps=remaining_steps - 1)
                samples = iter((updated,))
                options = {}
            entered = now()
            capture_times = []

            async def capture(deadline):
                assert now() < deadline
                elapsed = now() - entered
                capture_times.append(elapsed)
                if not mixed_reply:
                    return updated
                if not delayed or len(capture_times) == 1:
                    return next(samples)
                assert pacing.pressure == 1
                assert (
                    pacing.action_effect_sample is anchor and pacing.baseline is anchor
                )
                if elapsed < 0.45:
                    return weak_frames[0 if elapsed < 0.2 else 1]
                return updated

            frame = await pacing.wait(capture, **options)
            assert frame is updated
            if delayed:
                assert now() - entered == pytest.approx(0.52)
                assert capture_times == pytest.approx([0, 0.12, 0.22, 0.32, 0.42, 0.52])
            else:
                confirmed = pacing.last_wait_eligible
                assert now() - entered == pytest.approx(0.22 if confirmed else 0.12)
                assert capture_times == pytest.approx(
                    [0, 0.12] if mixed_reply else [0.12, 0.22] if confirmed else [0.12]
                )
            assert pacing.last_wake_change is VisualChange.STRONG
            assert pacing.pressure == 1
            assert pacing.episode_saved_wait_s == 0
            assert not pacing.progress_credit
            assert pacing.action_effect_sample is None

        pacing.decision("tab", frame, remaining_steps=0)
        entered = now()

        async def ambient_change(deadline):
            return ready[1]

        await pacing.wait(ambient_change)
        assert now() - entered >= 1.5

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reply", "debt_s", "first_probe_cost_s", "expected_probes_s"),
    [
        pytest.param("mixed", 0.0, 0.0, [0.12, 0.22, 0.32, 0.42, 0.52], id="coalesced"),
        pytest.param("mixed-no-effect", 0.0, 0.0, [0.12], id="no-effect"),
        pytest.param("pure", 0.0, 0.0, [0.12], id="pure-with-effect"),
        pytest.param(
            "mixed",
            2.0,
            0.0,
            [0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.0],
            id="credit-limited",
        ),
        pytest.param(
            "mixed", 0.0, 0.45, [0.12, 0.57], id="fresh-probe-after-slow-capture"
        ),
    ],
)
def test_weak_wake_coalesces_only_with_a_provisional_mixed_effect(
    virtual_clock, reply, debt_s, first_probe_cost_s, expected_probes_s
):
    now, advance = virtual_clock
    before = plain_frame(20)
    anchor = before if reply == "mixed-no-effect" else box_frame(20, TILE, (75, 75, 75))
    weak = with_ticker(anchor, 150)
    assert classify_wait_change(anchor, weak) is VisualChange.WEAK

    async def run():
        pacing = wait.WaitPace(episode_saved_wait_s=debt_s)
        pacing.decision("tab", before, remaining_steps=24)
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        options = {"post_action_surface": "tab"} if reply != "pure" else {}
        if reply == "pure":
            pacing.decision("tab", anchor, remaining_steps=24)

        captures = []

        async def capture(deadline):
            assert deadline == pytest.approx(1.5)
            if options and now() == 0:
                return anchor
            assert pacing.action_effect_sample is (
                None if reply == "mixed-no-effect" else anchor
            )
            assert pacing.baseline is anchor and pacing.pressure == 0
            sample = ScreenSample(weak.data)
            captures.append((now(), sample))
            if len(captures) == 1:
                await advance(first_probe_cost_s)
            return sample

        released = await pacing.wait(capture, **options)
        if reply == "pure":
            assert released is None and pacing.last_wake_change is None
            assert now() == pytest.approx(1.5)
            assert [started for started, _ in captures[:3]] == pytest.approx(
                [0.12, 0.37, 0.62]
            )
            assert pacing.episode_saved_wait_s == pytest.approx(debt_s)
            return
        assert [started for started, _ in captures] == pytest.approx(expected_probes_s)
        assert released is captures[-1][1]
        assert now() == pytest.approx(expected_probes_s[-1])
        assert pacing.last_wake_change is VisualChange.WEAK
        assert pacing.pressure == 1
        assert pacing.episode_saved_wait_s == pytest.approx(debt_s + 1.5 - now())

    asyncio.run(run())


@pytest.mark.parametrize(
    ("nonrepeating", "ready_s", "colored"),
    [
        (False, 2.58, False),
        (True, 2.58, False),
        (False, None, False),
        (True, None, False),
        (False, None, True),
        (True, None, True),
    ],
    ids=[
        "periodic-ready",
        "random-ready",
        "periodic-pending",
        "random-pending",
        "colored-periodic-pending",
        "colored-random-pending",
    ],
)
def test_protected_wait_confirms_chroma_progress(
    virtual_clock, monkeypatch, nonrepeating, ready_s, colored
):
    now, _ = virtual_clock
    frames = [
        structured_chroma_frame(phase, nonrepeating=nonrepeating, colored=colored)
        for phase in range(14)
    ]
    origin, baseline, *ambient = frames
    ready = structured_chroma_frame(
        2, nonrepeating=nonrepeating, ready=True, colored=colored
    )

    assert all(not spatial_visual_change(baseline, frame) for frame in ambient)

    if ready_s is not None:
        assert classify_wait_change(baseline, ready) is VisualChange.STRONG
        assert not screen.localized_visual_change(baseline, ready)
        assert not screen.structural_change(screen.structural_residual(baseline, ready))
        assert spatial_visual_change(baseline, ready)
    else:
        pass

    if not nonrepeating and ready_s is None and not colored:
        image = Image.open(io.BytesIO(ambient[0].data)).convert("RGB")
        ImageDraw.Draw(image).rectangle((20, 20, 59, 59), fill=(255, 0, 0))
        assert not spatial_visual_change(baseline, jpeg_frame(image))
        white = jpeg_frame(Image.new("RGB", (1280, 800), "white"))
        yellow = jpeg_frame(Image.new("RGB", (1280, 800), "yellow"))
        assert not spatial_visual_change(white, yellow)
    else:
        pass

    async def run():
        pacing = wait.WaitPace(episode_saved_wait_s=0.74, saved_wait_s=0.5)
        pacing.decision("tab", origin, remaining_steps=2)
        pacing.action_succeeded((0.46, 0.58, 0.54, 0.70), origin=origin, surface="tab")
        pacing.decision("tab", baseline, remaining_steps=2)

        assert pacing.action_effect_sample is None
        assert not pacing.progress_credit

        reset_times = []
        start_episode = pacing._start_episode

        def observed_reset():
            reset_times.append(now())
            start_episode()

        monkeypatch.setattr(pacing, "_start_episode", observed_reset)

        first_capture = True

        async def capture(deadline):
            nonlocal first_capture
            assert now() < deadline
            assert pacing.episode_saved_wait_s == pytest.approx(0.74)
            if first_capture:
                first_capture = False
                assert pacing.action_effect_sample is baseline
                assert pacing.effect_needs_spatial_change
            if ready_s is not None and now() >= ready_s:
                return ready
            else:
                return ambient[int(now() / 0.22) % len(ambient)]

        released = await pacing.wait(capture)

        if ready_s is not None:
            assert released is ready
            assert now() == pytest.approx(2.62)
            assert reset_times == pytest.approx([2.62])
            assert pacing.last_wake_change is VisualChange.STRONG
        else:
            assert released is None
            assert now() == pytest.approx(3.5)
            assert not reset_times

        assert pacing.episode_saved_wait_s == pytest.approx(0)
        assert not pacing.progress_credit
        assert not pacing.late_wake_used

    asyncio.run(run())


def test_screen_sample_inherits_only_computed_features_for_identical_bytes():
    source = plain_frame(20)
    thumbnail = source.thumbnail
    target = ScreenSample(source.data)
    assert target.inherit_features_from(source) is target
    assert target is not source and target.thumbnail is thumbnail
    assert "pacing_thumbnail" not in vars(source)
    assert "pacing_thumbnail" not in vars(target)

    pacing_target = ScreenSample(source.data)
    pacing_thumbnail = source.pacing_thumbnail
    assert pacing_target.inherit_features_from(source) is pacing_target
    assert pacing_target.pacing_thumbnail is pacing_thumbnail
    existing = target.pacing_thumbnail
    target.inherit_features_from(source)
    assert target.pacing_thumbnail is existing
    different = plain_frame(200)
    different.inherit_features_from(source)
    assert "thumbnail" not in vars(different)
    assert "pacing_thumbnail" not in vars(different)


def test_screen_sample_shares_decoding_only_within_comparison(monkeypatch):
    samples = [
        jpeg_frame(Image.new("RGB", (160, 100), (35, 100, 180))),
        jpeg_frame(Image.new("L", (160, 100), 85)),
    ]
    original_open = Image.open
    expected = []
    for sample in samples:
        with original_open(io.BytesIO(sample.data)) as image:
            expected.append(
                [
                    image.convert("L").tobytes(),
                    image.convert("RGB").tobytes(),
                    image.convert("L").resize((128, 80)).tobytes(),
                    image.convert("RGB").resize(screen.PACING_THUMBNAIL_SIZE).tobytes(),
                ]
            )
    opens = []

    def count_open(*args, **kwargs):
        opens.append(True)
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", count_open)
    for sample, features in zip(samples, expected):
        opens.clear()
        identical = ScreenSample(sample.data)
        assert classify_wait_change(sample, identical) is VisualChange.UNCHANGED
        assert not opens
        with sample._comparison_scope():
            assert not opens
            assert sample.gray_image.tobytes() == features[0]
            with sample._comparison_scope():
                comparison = sample.comparison_image
                assert comparison.tobytes() == features[1]
                comparison.putpixel((0, 0), (0, 0, 0))
                assert sample.comparison_image.tobytes() == features[1]
                assert sample.thumbnail.tobytes() == features[2]
                assert sample.pacing_thumbnail.tobytes() == features[3]
            assert sample._source_image is not None and len(opens) == 1
            identical.inherit_features_from(sample)
            assert identical._source_image is None and not identical._comparison_active
            assert identical == sample
        assert sample._source_image is None and not sample._comparison_active
        with pytest.raises(ValueError), sample._comparison_scope():
            _ = sample.comparison_image
            raise ValueError("comparison failed")
        assert len(opens) == 2 and sample._source_image is None

    before, after = ScreenSample(samples[0].data), ScreenSample(samples[1].data)
    opens.clear()
    classify_wait_change(before, after, strong_only=True)
    assert len(opens) == 2
    assert "gray_image" not in vars(before) and "gray_image" not in vars(after)
    assert before._source_image is None and after._source_image is None


def test_lazy_effect_is_discarded_or_consumed_at_observation_boundaries(
    virtual_clock, monkeypatch
):
    before = plain_frame(20)
    after = box_frame(20, TILE, (230, 230, 230))
    calls = []

    def observe_effect(origin, sample, region):
        calls.append((origin, sample))
        return action_visual_effect(origin, sample, region)

    monkeypatch.setattr(wait, "action_visual_effect", observe_effect)

    async def run():
        pacing = wait.WaitPace()
        pacing.decision("tab", before, remaining_steps=24)
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        pacing.decision("tab", after, remaining_steps=24)
        assert not calls and pacing.action_effect_sample is None
        assert not pacing.action_pending and pacing.baseline is after
        pacing.action_attempted()
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        assert not calls
        pacing.decision("tab", after, remaining_steps=24)

        async def capture(deadline):
            assert len(calls) == 1
            assert pacing.action_effect_sample is after
            return after

        await pacing.wait(capture)
        assert len(calls) == 1
        pacing.action_succeeded(CENTER_REGION, origin=before, surface="tab")
        pacing.decision("tab", after, remaining_steps=24)
        pacing.decision("tab", after, remaining_steps=24)
        assert len(calls) == 2 and pacing.action_effect_sample is after

    asyncio.run(run())


@pytest.mark.parametrize("on", [False, True])
def test_a_task_ends_on_a_page_that_keeps_moving(monkeypatch, on):
    """A page that never stands still changes under every check of done."""
    monkeypatch.setattr(executor, "EVENT_DRIVEN", on)
    monkeypatch.setattr(executor, "DESKTOP", False)
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(browser, "DESKTOP", False)
    page_html = """<body style="margin:0"><div id=a style="position:fixed;inset:0"></div><script>
let n=0; setInterval(()=>{n++; a.style.background = `repeating-linear-gradient(${n*37%180}deg, hsl(${n*67%360} 90% 50%) 0 60px, hsl(${n*131%360} 90% 20%) 60px 130px)`}, 40)</script>"""

    async def run():
        async with async_playwright() as playwright:
            chromium = await playwright.chromium.launch()
            context = await chromium.new_context(viewport=executor.VIEWPORT)
            page = await context.new_page()
            await page.set_content(page_html)
            calls = []

            async def emit(event):
                pass

            async def confirm(action):
                return True

            async def reply(client, image, text, *more):
                calls.append(1)
                yield "wait\n" if len(calls) == 1 else "done Playing\n"

            runner = executor.Executor(
                "http://127.0.0.1:1/v1", "local", executor.Tabs([page]), emit, confirm
            )
            runner.may_act.set()
            monkeypatch.setattr(runner, "deltas", reply)
            try:
                assert (
                    await asyncio.wait_for(runner.run("play the video"), 60)
                    == "Playing"
                )
                assert len(calls) <= 3
            finally:
                await chromium.close()

    asyncio.run(run())
