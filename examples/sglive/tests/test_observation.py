"""Check adaptive WAIT pacing at the scheduler boundary."""

import asyncio
import io

import pytest
from gateway.executor import wait
from gateway.executor.screen import ScreenSample
from PIL import Image


def plain_frame(shade: int) -> ScreenSample:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 80), (shade,) * 3).save(buffer, "JPEG")
    return ScreenSample(buffer.getvalue())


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


def test_wait_pacing_continuous_motion_then_quiet(virtual_clock):
    now, advance = virtual_clock
    captures = []
    black, white = plain_frame(0), plain_frame(255)

    async def run():
        pacing = wait.WaitPace()
        baseline, changed = black, white
        saved = 0.0

        async def capture(deadline):
            captures.append(now())
            assert now() < deadline
            return changed

        async def quiet_capture(deadline):
            return baseline

        for index, minimum in enumerate((0.12, 0.24, 0.48, 0.96)):
            await advance(4)
            pacing.decision("tab", baseline, after_action=False)
            entered = now()
            assert await pacing.wait(capture) is changed
            assert now() - entered == pytest.approx(minimum)
            saved += 1.5 - minimum
            baseline, changed = changed, baseline
            if index < 3:
                pacing.decision("tab", baseline, after_action=False)
                entered = now()
                assert await pacing.wait(quiet_capture) is None
                payment = min(0.5, saved)
                assert now() - entered == pytest.approx(1.5 + payment)
                saved -= payment

        assert len(captures) == 4
        while saved > 0.00001:
            pacing.decision("tab", baseline, after_action=False)
            entered = now()
            assert await pacing.wait(capture) is None
            payment = min(0.5, saved)
            assert now() - entered == pytest.approx(1.5 + payment)
            saved -= payment
            baseline, changed = changed, baseline

        pacing.decision("tab", baseline, after_action=False)
        entered = now()
        assert await pacing.wait(capture) is None
        assert now() - entered == pytest.approx(1.5)
        assert len(captures) == 4

        pacing.decision("other tab", baseline, after_action=False)
        entered = now()
        assert await pacing.wait(capture) is changed
        assert now() - entered == pytest.approx(0.12)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("update_s", "reply_s", "ready_s"),
    [(0.1, 1.6, 68), (2.5, 0.3, 40)],
    ids=["continuous-68s", "upload-40s"],
)
@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_long_wait_task_finishes_within_25_steps(
    virtual_clock, update_s, reply_s, ready_s, adaptive
):
    now, advance = virtual_clock
    progress = [plain_frame(shade) for shade in (0, 64, 128, 192)]
    actionable = plain_frame(255)

    def current_frame():
        if now() >= ready_s:
            return actionable
        return progress[int(now() / update_s) % len(progress)]

    async def capture(deadline):
        assert now() < deadline
        return current_frame()

    async def run():
        pacing = wait.WaitPace()
        frame = current_frame()
        clicked = False
        for step in range(1, 26):
            ready = frame is actionable
            await advance(reply_s)
            if clicked:
                return step  # DONE consumes a model decision.
            if ready:
                clicked = True
                await advance(0.4)  # Normal post-click settle.
                frame = current_frame()
                continue
            if adaptive:
                pacing.decision("tab", frame, after_action=False)
                frame = await pacing.wait(capture) or current_frame()
            else:
                await advance(1.5)
                frame = current_frame()
        pytest.fail(f"25 decisions exhausted at {now():.2f}s")

    assert asyncio.run(run()) <= 25
