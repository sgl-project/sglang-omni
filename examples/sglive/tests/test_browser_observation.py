"""P7 observation behavior through the production browser executor."""

import asyncio
import base64
import io
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, create_autospec

import httpx
import pytest
from gateway import config
from gateway.executor import browser, executor, model, wait
from gateway.executor.executor import Executor, Tabs
from gateway.executor.prefill import FramePrefill
from gateway.executor.requests import data_url
from gateway.executor.screen import (
    ScreenSample,
    VisualChange,
    classify_wait_change,
    spatial_visual_change,
)
from gateway.executor.targets import changed_under
from patching import patch_all
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page, async_playwright


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def reject(*args, **kwargs):
        pytest.fail("Tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    monkeypatch.setattr(browser, "DRAFT_STEPS", False)
    monkeypatch.setattr(executor, "DESKTOP", False)
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(browser, "DESKTOP", False)


@asynccontextmanager
async def browser_page(content):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            context = await browser.new_context(viewport=executor.VIEWPORT)
            page = await context.new_page()
            await page.set_content(content)
            yield page
        finally:
            await browser.close()


def runner_for(page):
    async def emit(event):
        pass

    async def confirm(action):
        return True

    runner = Executor("http://127.0.0.1:1/v1", "local", Tabs([page]), emit, confirm)
    runner.may_act.set()
    return runner


@pytest.mark.parametrize(
    ("outcome", "drafted"),
    [
        ("hit", False),
        ("miss", False),
        ("timeout", False),
        ("navigation", False),
        ("permission", False),
        ("opening", False),
        ("hit", True),
        ("opening", True),
    ],
)
def test_ordinary_settle_handoff(monkeypatch, outcome, drafted):
    monkeypatch.setattr(browser, "DRAFT_STEPS", drafted)

    async def run():
        html = """<style>
        body{margin:0;background:#141414}
        button,button:hover,button:active{position:absolute;left:50px;top:350px;width:100px;height:80px;background:#555;color:white}
        #target{position:absolute;left:800px;top:150px;width:220px;height:180px;background:white;display:none}
        </style><button onclick="window.clicks=(window.clicks||0)+1;document.querySelector('#target').style.display='block'">Go</button>
        <div id="target">Ready</div>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            captures, probes, frames, observed = [], [], [], []
            previews, warmed, deadlines, opening_waits = [], [], [], []
            preview_samples = []
            prefill_previews = runner.prefill_previews
            screenshot = page.screenshot
            capture = browser.WaitCapture.capture
            settle = runner.observe_settle
            decision = wait.WaitPace.decision
            sleep = asyncio.sleep
            destination = None
            opening = False

            async def finish_opening(seconds):
                nonlocal opening
                if opening:
                    opening = False
                    opening_waits.append((time.monotonic(), seconds))
                    runner.tabs.opening.remove(destination)
                    runner.tabs.opened.append(destination)
                    await sleep(0)
                else:
                    await sleep(seconds)

            async def physical(**options):
                jpeg = await screenshot(**options)
                captures.append(jpeg)
                return jpeg

            async def probe(self, deadline):
                if outcome == "timeout":
                    raise TimeoutError
                return await capture(self, deadline)

            async def observe(capture, origin, region, probe_at, deadline, **options):
                nonlocal destination, opening
                deadlines.append(deadline)
                sample = await settle(
                    capture, origin, region, probe_at, deadline, **options
                )
                if outcome == "hit" and drafted and sample is not None:
                    preview_sample = preview_samples[-1]
                    assert sample is not preview_sample
                    assert sample.data == preview_sample.data
                    assert sample.thumbnail is preview_sample.thumbnail
                probes.append((sample, capture.started_at))
                if outcome in ("navigation", "permission"):
                    assert sample is not None
                    if outcome == "navigation":
                        await page.goto(
                            "data:text/html,<body style='background:blue'>New"
                        )
                    else:
                        runner.may_act.clear()
                        runner.may_act.set()
                elif outcome == "opening":
                    assert sample is not None
                    destination = await page.context.new_page()
                    await destination.set_content(
                        "<body style='background:blue'>Destination"
                    )
                    runner.tabs.opening.add(destination)
                    opening = True
                else:
                    pass
                return sample

            async def preview(*args):
                before = len(captures)
                last = await prefill_previews(*args)
                if last is not None:
                    preview_samples.append(last)
                    _ = last.thumbnail
                previews.append(captures[before:])
                return last

            def warm(self, body, *, retry_until=None):
                warmed.append(body)

            def decide(self, surface, sample, **options):
                observed.append(options["observed_at"])
                return decision(self, surface, sample, **options)

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    if outcome == "miss":
                        await page.locator("#target").evaluate("e=>e.remove()")
                        await page.locator("button").evaluate(
                            "e=>e.onclick=()=>window.clicks=(window.clicks||0)+1"
                        )
                    yield "click 80 490 Go\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", physical)
            monkeypatch.setattr(browser.WaitCapture, "capture", probe)
            monkeypatch.setattr(runner, "observe_settle", observe)
            monkeypatch.setattr(runner, "prefill_previews", preview)
            monkeypatch.setattr(FramePrefill, "warm", warm)
            monkeypatch.setattr(wait.WaitPace, "decision", decide)
            monkeypatch.setattr(Executor, "deltas", deltas)
            if outcome == "opening":
                monkeypatch.setattr(asyncio, "sleep", finish_opening)
            else:
                pass
            assert await runner.run("Click Go") == "finished"
            assert len(probes) == 1
            sample, started_at = probes[0]
            if outcome == "hit":
                assert sample is not None
                assert frames[1] == sample.data == captures[-1]
                assert observed[1] == started_at
                assert len(captures) == (5 if drafted else 3)
            elif outcome == "opening":
                assert sample is not None and frames[1] != sample.data
                assert runner.page is destination
                red, _, blue = image_from_request(
                    "data," + base64.b64encode(frames[1]).decode()
                ).getpixel((20, 700))
                assert blue > 220 and red < 30
                assert observed[1] != started_at
                assert len(opening_waits) == 1
                started, seconds = opening_waits[0]
                assert seconds == pytest.approx(
                    max(0, deadlines[0] - started), abs=0.01
                )
            elif outcome in ("navigation", "permission"):
                assert (
                    sample is not None
                    and frames[1] != sample.data
                    or outcome == "permission"
                )
                assert len(captures) == 4
                assert observed[1] != started_at
            else:
                assert sample is None
                assert len(captures) == (4 if outcome == "miss" else 3)
                assert observed[1] != started_at or outcome == "timeout"
            assert [metric.action["action"] for metric in runner.metrics] == ["click"]
            assert len(previews) == int(drafted)
            if drafted:
                assert len(previews[0]) == 2
                assert len(warmed) == 2
                assert [
                    body["messages"][1]["content"][0]["image_url"]["url"]
                    for body in warmed
                ] == [data_url(shot) for shot in previews[0]]
            if outcome != "navigation":
                assert await page.evaluate("window.clicks") == 1

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["miss", "late", "timeout"])
def test_ordinary_probe_miss_keeps_original_deadline(monkeypatch, outcome):
    now = 0.3 if outcome == "late" else 0.0
    probes = []

    async def sleep(seconds):
        nonlocal now
        now += seconds

    async def capture(deadline):
        probes.append(now)
        if outcome == "timeout":
            await sleep(deadline - now)
            raise TimeoutError
        else:
            await sleep(0.05)
        return None

    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        browser, "asyncio", SimpleNamespace(sleep=sleep, timeout=asyncio.timeout)
    )
    origin = ScreenSample(b"unused")
    result = asyncio.run(
        browser.BrowserActions.observe_settle(
            None, SimpleNamespace(capture=capture), origin, None, 0.25, 0.4
        )
    )
    assert result is None
    assert probes == [0.3 if outcome == "late" else 0.25]
    assert now == pytest.approx(0.4)


def image_from_request(image):
    return Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert(
        "RGB"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_click_batch_only_cuts_for_changed_target(monkeypatch, enabled):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)
    # A draft takes screenshots of its own.
    monkeypatch.setattr(browser, "DRAFT_STEPS", False)

    async def run():
        html = """<style>body{margin:0;display:flex}button{width:25vw;height:800px}</style>
        <script>window.clicks=[0,0,0,0];</script>""" + "".join(
            f"""<button onclick="window.clicks[{index}]++;this.textContent='Added'">Add</button>"""
            for index in range(4)
        )
        async with browser_page(html) as page:
            runner = runner_for(page)
            turns, captures, probes = [], [], []
            capture = page.screenshot
            capture_wait = browser.WaitCapture.capture

            async def screenshot(**options):
                captures.append(True)
                return await capture(**options)

            async def unexpected(*args, **kwargs):
                pytest.fail("ordinary actions must not enter WAIT")

            async def probe(self, deadline):
                assert await page.evaluate("window.clicks") == [1, 1, 1, 1]
                sample = await capture_wait(self, deadline)
                probes.append(sample)
                return sample

            async def deltas(self, client, image, text):
                turns.append(len(captures))
                if len(turns) == 1:
                    yield "".join(
                        f"click {point} 500 Add\n" for point in (125, 375, 625, 875)
                    )
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(browser.WaitCapture, "capture", probe)
            monkeypatch.setattr(wait.WaitPace, "wait", unexpected)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert (
                await asyncio.wait_for(runner.run("Add all four items"), 5)
                == "finished"
            )
            assert await page.evaluate("window.clicks") == [1, 1, 1, 1]
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click"
            ] * 4
            assert turns[0] == 1
            assert len(probes) == int(enabled)
            assert turns[1] in ((9, 10) if enabled else (9,))

    asyncio.run(run())


@pytest.mark.parametrize(
    ("enabled", "mixed_reply"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_ambient_navigation_and_delayed_result(monkeypatch, enabled, mixed_reply):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<body style="margin:0;background:black">
        <input type="checkbox" aria-label="Go" style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.clicks=(window.clicks||0)+1;setTimeout(()=>{document.body.style.background='white';window.ready=true},250)">
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            decisions, legacy_waits, samples = [], [], []
            legacy_wait = Executor.wait_still
            capture = browser.WaitCapture.capture

            async def wait_still(self):
                legacy_waits.append(True)
                await legacy_wait(self)

            async def capture_wait(self, deadline):
                assert await page.locator("input").is_checked()
                sample = await capture(self, deadline)
                assert sample is not None
                with Image.open(io.BytesIO(sample.data)) as image:
                    samples.append(image.getpixel((20, 700))[0])
                return sample

            async def deltas(self, client, image, text):
                decisions.append(image_from_request(image).getpixel((20, 700))[0])
                if len(decisions) == 1:
                    yield "click 500 500 Go\n" + ("wait\n" if mixed_reply else "")
                else:
                    assert await page.evaluate("window.ready")
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(Executor, "wait_still", wait_still)
            monkeypatch.setattr(browser.WaitCapture, "capture", capture_wait)
            assert await runner.run("Apply the change") == "finished"
            assert await page.locator("input").is_checked()
            assert await page.evaluate("window.clicks") == 1
            assert len(legacy_waits) == int(mixed_reply and not enabled)
            assert len(decisions) == 2 and decisions[0] < 30 and decisions[1] > 220
            if enabled and mixed_reply:
                assert len(samples) >= 2 and samples[0] < 30 and samples[-1] > 220
            elif enabled:
                assert len(samples) == 1 and samples[0] > 220
            else:
                assert samples == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode", ["visual", "canvas", "clock", "button", "pushState", "replaceState"]
)
def test_delayed_change_wakes_and_model_gets_fresh_jpeg(monkeypatch, mode):
    async def run():
        html = """<body style="margin:0;background:red;color:white">
        <span id="clock" style="font:12px Arial">waiting</span>
        <button id="go" hidden>Go</button>
        <canvas width="1280" height="760" style="position:absolute;left:0;bottom:0"></canvas>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            frames, outcomes = [], []
            adaptive = wait.WaitPace.wait

            async def observe(self, capture):
                started = time.monotonic()
                result = await adaptive(self, capture)
                outcomes.append((result, time.monotonic() - started))
                return result

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    await page.evaluate(
                        """mode => setTimeout(() => {
                            if (mode === 'clock') document.querySelector('#clock').textContent = 'ready';
                            else if (mode === 'button') document.querySelector('#go').hidden = false;
                            else if (mode === 'canvas') {
                                const ctx = document.querySelector('canvas').getContext('2d');
                                ctx.fillStyle = 'lime';
                                ctx.fillRect(0, 0, 1280, 760);
                            } else {
                                if (mode === 'pushState' || mode === 'replaceState')
                                    history[mode]({}, '', '#ready');
                                document.body.style.background = 'lime';
                            }
                        }, 150)""",
                        mode,
                    )
                    yield "wait\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait for the update") == "finished"
            assert len(outcomes) == 1 and len(frames) == 2
            result, elapsed = outcomes[0]
            if mode in ("clock", "button"):
                assert result is None and elapsed >= wait.WAIT_TIMEOUT_S
                assert frames[1] != frames[0]
            else:
                assert result is not None and elapsed < 1.0
                assert frames[1] == result.data and frames[1] != frames[0]
            if mode not in ("clock", "button"):
                with Image.open(io.BytesIO(frames[1])) as ready:
                    assert ready.getpixel((20, 700))[1] > 220

    asyncio.run(run())


def test_wait_pressure_survives_no_effect_click_and_resets_on_progress(monkeypatch):
    async def run():
        html = """<body style="background:black">
        <style>button {appearance:none;outline:none;background:#151515;color:white;border:0}</style>
        <span id="ticker" style="color:white">0</span>
        <button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.clicks=(window.clicks||0)+1;if(window.clicks===2){this.style.background='white';this.style.color='black'}">Go</button>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            observations, frames = [], []
            adaptive = wait.WaitPace.wait
            replies = [
                "wait",
                "wait",
                "click 500 500 Go",
                "wait",
                "click 500 500 Go",
                "wait",
                "wait",
                "wait",
                "done finished",
            ]

            async def observe(self, capture):
                pressure = self.pressure
                had_evidence = False
                first_capture = True
                started = time.monotonic()

                async def capture_with_evidence(deadline):
                    nonlocal first_capture, had_evidence
                    if first_capture:
                        had_evidence = self.action_effect_sample is not None
                        first_capture = False
                    return await capture(deadline)

                result = await adaptive(self, capture_with_evidence)
                observations.append(
                    (
                        pressure,
                        had_evidence,
                        self.pressure,
                        self.last_wake_change,
                        self.episode_saved_wait_s,
                        time.monotonic() - started,
                    )
                )
                return result

            async def deltas(self, client, image, text):
                turn = len(frames)
                frames.append(image_from_request(image).getpixel((600, 388))[0])
                if turn == 6:
                    await page.evaluate("document.body.style.background='navy'")
                elif replies[turn] == "wait":
                    await page.locator("#ticker").evaluate(
                        "(e,n)=>e.textContent=n", turn + 1
                    )
                yield replies[turn] + "\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait and click Go twice") == "finished"
            assert await page.evaluate("window.clicks") == 2
            assert [item[0] for item in observations[:3]] == [0, 0, 0]
            assert not observations[2][1]
            assert observations[2][2] == 0
            assert observations[3][0] == 0
            assert observations[3][1] and observations[3][3] is None
            assert observations[3][4] == 0
            assert not observations[4][1] and observations[4][3] is VisualChange.STRONG
            assert observations[4][2] == 1 and observations[4][4] > 0
            assert observations[5][0] == 1
            assert observations[5][3] in (None, VisualChange.WEAK)
            assert observations[5][5] >= wait.WAIT_TIMEOUT_S
            assert all(value < 30 for value in frames[:5])
            assert all(value > 220 for value in frames[5:])

    asyncio.run(run())


@pytest.fixture
def fresh_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated click must be planned on the released frame, even on a slow Chromium host."""
    capture = browser.WaitCapture.capture

    async def capture_fresh(
        frame: browser.WaitCapture, deadline: float
    ) -> ScreenSample | None:
        sample = await capture(frame, deadline)
        if sample is not None:
            frame.started_at = time.monotonic()
        else:
            pass
        return sample

    # These pages update synchronously on click. Leave the full settle interval for capture.
    monkeypatch.setattr(browser, "ANSWERED_AT_S", 0)
    monkeypatch.setattr(browser.WaitCapture, "capture", capture_fresh)


@pytest.mark.usefixtures("fresh_observation")
@pytest.mark.parametrize("ready", [True, False])
def test_repeat_after_early_settle_checks_controls(
    monkeypatch: pytest.MonkeyPatch, ready: bool
) -> None:
    """A second Refresh ran after Finish appeared while the model was answering."""

    async def run() -> None:
        html = """<style>
        body{margin:0;background:#222}
        button{position:absolute;left:150px;top:380px;width:100px;height:40px;outline:none}
        #panel{position:absolute;left:760px;right:0;top:0;bottom:0}
        </style>
        <script>window.refreshes=0</script>
        <button onclick="panel.style.background='navy';if(++window.refreshes===2)finish.hidden=false">Refresh</button>
        <section id="panel"><button id="finish" hidden>Finish</button></section>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            settle = create_autospec(runner.settle, side_effect=runner.settle)
            screenshot = create_autospec(
                runner.screenshot, side_effect=runner.screenshot
            )
            turn = 0

            async def deltas(
                self: Executor, client: httpx.AsyncClient, image: str, text: str
            ) -> AsyncIterator[str]:
                nonlocal turn
                turn += 1
                if turn == 2:
                    # Initial look and first dispatch. A fallback capture would be a third.
                    assert screenshot.await_count == 2
                    await page.evaluate(
                        "ready => {panel.style.background='purple'; finish.hidden=!ready}",
                        ready,
                    )
                else:
                    pass
                yield "click 156 500 Refresh\n" if turn < 3 else "done finished\n"

            monkeypatch.setattr(runner, "settle", settle)
            monkeypatch.setattr(runner, "screenshot", screenshot)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Refresh until Finish appears") == "finished"
            assert await page.evaluate("window.refreshes") == (1 if ready else 2)
            assert await page.locator("#finish").is_visible()
            assert settle.await_count == 0

    asyncio.run(run())


@pytest.mark.usefixtures("fresh_observation")
@pytest.mark.parametrize(
    "scenario",
    [
        "weak-ready",
        "weak-ticker",
        "strong-animation",
        "strong-ready",
        "weak-structured-periodic",
        "weak-structured-random",
        "weak-structured-ready",
    ],
)
def test_post_wait_repeated_click_revalidates_changed_context(monkeypatch, scenario):
    monkeypatch.setattr(executor, "MAX_STEPS", 25)

    async def run():
        html = """<style>
        body{background:#222;color:white;margin:0}
        #ticker{font:32px Arial;position:absolute;left:10px;top:10px}
        #refresh{position:absolute;left:150px;top:380px;width:100px;height:40px;outline:none}
        #panel{position:absolute;left:760px;right:0;top:0;bottom:0}
        #panel.ready{background:white;color:black}
        #finish{position:absolute;left:190px;top:380px;width:100px;height:40px}
        </style>
        <script>window.refreshes=window.finishes=0</script>
        <span id="ticker">0</span><button id="refresh" onclick="window.refreshes++">Refresh</button>
        <section id="panel"><button id="finish" hidden onclick="window.finishes++">Finish</button></section>"""
        structured = scenario.startswith("weak-structured-")
        if structured:
            html += """<style>
            canvas{position:absolute;left:0;top:0;pointer-events:none}
            #target-bg{position:absolute;left:100px;top:340px;width:200px;height:120px;background:#222;z-index:1}
            #refresh,#panel{z-index:2} #ticker{z-index:3}
            button,button:hover,button:active,button:focus{
                appearance:none;background:#eee;color:#000;border:1px solid #767676;outline:none;box-shadow:none
            }
            </style>
            <canvas id="background" width="1280" height="800"></canvas><div id="target-bg"></div>
            <script>
            window.paint=(phase,random)=>{const ctx=document.querySelector('#background').getContext('2d');
                let seed=phase;for(let x=0;x<8;x++)for(let y=0;y<5;y++){
                    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
                    const k=random?seed>>>30:(x+y+phase)%4,v=25+40*k;
                    ctx.fillStyle=`rgb(${v},${v},${v})`;ctx.fillRect(x*160,y*160,160,160);
                }};
            </script>"""
            html += f"<script>paint(0,{str(scenario != 'weak-structured-periodic').lower()})</script>"
        async with browser_page(html) as page:
            runner = runner_for(page)
            captured, frames, capture_counts, releases, feedback = [], [], [], [], []
            wait_capture_end = None
            real_screenshot = page.screenshot
            adaptive = wait.WaitPace.wait
            stale = scenario.endswith("-ready")
            strong_wake = scenario.startswith("strong-")
            moved_on, place = runner.moved_on, runner.place
            context_checks, context_results = [], []
            settle_misses = []
            misses_at_decision = []
            observe_settle = runner.observe_settle

            async def ordinary_probe(*args, **options):
                sample = await observe_settle(*args, **options)
                settle_misses.append(sample is None)
                return sample

            async def screenshot(**options):
                sample = await real_screenshot(**options)
                captured.append(sample)
                return sample

            async def checked_place(*args, **options):
                result = await place(*args, **options)
                if options.get("check_context"):
                    assert result[0] is True
                    context_results.append(result[1])
                return result

            async def checked_move(*args, **options):
                result = await moved_on(*args, **options)
                context_checks.append(options["check_context"])
                if structured and options["check_context"]:
                    before, after = ScreenSample(args[0]), ScreenSample(captured[-1])
                    assert classify_wait_change(before, after) is VisualChange.STRONG
                    assert not spatial_visual_change(before, after)
                    assert not changed_under(
                        before.data, after.data, runner.pixel(args[1]), 96
                    )
                return result

            async def observe(self, capture, **options):
                nonlocal wait_capture_end
                assert not releases
                # Initial observation and first dispatch check.
                assert len(captured) == 2
                anchor_seen = False

                async def change_after_anchor(deadline):
                    nonlocal anchor_seen
                    sample = await capture(deadline)
                    if not anchor_seen:
                        assert sample is not None
                        anchor_seen = True
                        if strong_wake:
                            await page.evaluate(
                                "document.querySelector('#panel').style.background='navy'"
                            )
                        else:
                            await page.locator("#ticker").evaluate(
                                "e => e.textContent='1'"
                            )
                    return sample

                sample = await adaptive(self, change_after_anchor, **options)
                assert sample is not None
                assert self.last_wake_change is (
                    VisualChange.STRONG if strong_wake else VisualChange.WEAK
                )
                wait_capture_end = len(captured)
                releases.append(sample.data)
                return sample

            async def emit(event):
                if event["type"] == "action_feedback" and event["status"] == "skipped":
                    feedback.append(event)

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                capture_counts.append(len(captured))
                misses_at_decision.append(sum(settle_misses))
                if len(frames) == 1:
                    yield "click 156 500 Refresh\nwait\n"
                elif len(frames) == 2:
                    assert frames[-1] == releases[0]
                    if structured:
                        await page.evaluate(
                            "([random,ready])=>{paint(1,random);document.querySelector('#finish').hidden=!ready}",
                            [scenario != "weak-structured-periodic", stale],
                        )
                    elif stale:
                        assert image_from_request(image).getpixel((1200, 600))[0] < 100
                        await page.evaluate(
                            """() => {
                            document.querySelector('#panel').style.background = '';
                            document.querySelector('#panel').classList.add('ready');
                            document.querySelector('#finish').hidden = false;
                        }"""
                        )
                    elif strong_wake:
                        assert image_from_request(image).getpixel((1200, 600))[0] < 100
                        await page.evaluate(
                            "document.querySelector('#panel').style.background='purple'"
                        )
                    else:
                        assert image_from_request(image).getpixel((1200, 600))[0] < 100
                        await page.locator("#ticker").evaluate("e => e.textContent='2'")
                    yield "click 156 500 Refresh\n" + ("wait\n" if stale else "")
                elif len(frames) == 3 and stale:
                    assert "SKIPPED" in text
                    if structured:
                        assert frames[-1] == captured[-1] and frames[-1] != releases[0]
                    else:
                        assert image_from_request(image).getpixel((1200, 600))[0] > 220
                    assert await page.evaluate("window.refreshes") == 1
                    yield "click 781 500 Finish\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(runner, "observe_settle", ordinary_probe)
            monkeypatch.setattr(runner, "emit", emit)
            if structured:
                monkeypatch.setattr(runner, "place", checked_place)
                monkeypatch.setattr(runner, "moved_on", checked_move)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Use the available control") == "finished"
            assert await page.evaluate("[window.refreshes,window.finishes]") == (
                [1, 1] if stale else [2, 0]
            )
            assert len(feedback) == int(stale)
            if structured:
                assert context_checks.count(True) == 1
                assert context_results == [stale]
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click",
                "wait",
                "click",
            ]
            assert wait_capture_end is not None
            if strong_wake:
                assert wait_capture_end == 4  # Anchor and one probe.
            else:
                assert wait_capture_end >= 4  # Weak wakes may need follow-up probes.
            expected_counts = [
                1,
                wait_capture_end,
                wait_capture_end + 2 + misses_at_decision[2],
            ]
            if stale:
                expected_counts.append(wait_capture_end + 4 + misses_at_decision[3])
            assert capture_counts == expected_counts
            assert len(captured) == capture_counts[-1]
            assert classify_wait_change(
                ScreenSample(frames[1]), ScreenSample(captured[wait_capture_end])
            ) is (
                VisualChange.WEAK if scenario == "weak-ticker" else VisualChange.STRONG
            )

    asyncio.run(run())


def test_mixed_wait_coalesces_eligible_weak_wakes_before_ready(monkeypatch):
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    timestamp = 0.0

    def now():
        return timestamp

    async def advance(seconds):
        nonlocal timestamp
        timestamp += seconds

    monkeypatch.setattr(wait, "monotonic", now)
    monkeypatch.setattr(wait, "sleep", advance)
    monkeypatch.setattr(executor, "monotonic", now)

    async def run():
        html = """<body style="margin:0;background:#222;color:white">
        <style>
        button{position:absolute;left:150px;top:380px;width:100px;height:40px;
               border:0;outline:none;background:#444;color:white}
        #ticker{position:absolute;left:10px;top:10px;width:36px;height:36px;background:#222}
        #panel{position:absolute;left:760px;right:0;top:0;bottom:0}
        #finish{left:190px}
        </style>
        <div id="ticker"></div>
        <button id="start" onclick="this.style.background='#eee';this.style.color='#222';window.starts++">Start</button>
        <section id="panel"><button id="finish" hidden onclick="window.finishes++">Finish</button></section>
        <script>window.starts = window.finishes = 0</script>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            adaptive = wait.WaitPace.wait
            expected_times = (0.0, 0.12, 0.22, 0.32, 0.42, 0.52)
            capture_times, samples, releases, frames = [], [], [], []

            async def observe(
                pacing, capture, *, post_action_surface, release_not_before
            ):
                assert post_action_surface is not None and not releases
                assert pacing.remaining_steps == executor.MAX_STEPS - 1
                entered = now()

                async def capture_state(deadline):
                    probe = len(samples)
                    elapsed_s = now() - entered
                    assert elapsed_s == pytest.approx(expected_times[probe])
                    capture_times.append(elapsed_s)
                    if probe in (1, 2, 3, 4):
                        anchor = samples[0]
                        assert pacing.action_effect_sample is anchor
                        assert pacing.baseline is anchor
                        weak_limit_s = max(
                            0.0, pacing.episode_credit_limit_s - wait.WAIT_TIMEOUT_S
                        )
                        assert (
                            pacing.episode_saved_wait_s
                            + wait.WAIT_TIMEOUT_S
                            - elapsed_s
                            <= weak_limit_s
                        )
                        await page.locator("#ticker").evaluate(
                            "(ticker, color) => ticker.style.background = color",
                            "#777" if probe == 1 else "#bbb",
                        )
                    elif probe == 5:
                        await page.evaluate(
                            """() => {
                            document.querySelector('#panel').style.background = 'white';
                            document.querySelector('#finish').hidden = false;
                        }"""
                        )
                    sample = await capture(time.monotonic() + (deadline - now()))
                    assert sample is not None
                    if probe in (1, 2, 3, 4):
                        assert (
                            classify_wait_change(samples[0], sample)
                            is VisualChange.WEAK
                        )
                    elif probe == 5:
                        assert (
                            classify_wait_change(samples[0], sample)
                            is VisualChange.STRONG
                        )
                    samples.append(sample)
                    return sample

                released = await adaptive(
                    pacing,
                    capture_state,
                    post_action_surface=post_action_surface,
                    release_not_before=release_not_before,
                )
                assert (
                    pacing.last_wake_change is VisualChange.STRONG
                ), f"Expected a STRONG wake, got {pacing.last_wake_change} at {now() - entered:.2f}s"
                assert capture_times == pytest.approx(expected_times)
                assert released is samples[5]
                releases.append(released.data)
                return released

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    yield "click 156 500 Start\nwait\n"
                elif len(frames) == 2:
                    assert frames[-1] == releases[0]
                    assert image_from_request(image).getpixel((1200, 600))[0] > 220
                    assert await page.evaluate("[window.starts, window.finishes]") == [
                        1,
                        0,
                    ]
                    yield "click 781 500 Finish\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Start, then finish when available") == "finished"
            assert await page.evaluate("[window.starts, window.finishes]") == [1, 1]
            assert len(frames) == 3 and len(releases) == 1
            assert all(sample.data not in frames for sample in samples[1:5])
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click",
                "wait",
                "click",
            ]

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["early", "deadline", "opening", "disabled"])
def test_observed_wait_feedback_does_not_claim_it_is_your_move(monkeypatch, mode):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", mode != "disabled")

    async def run():
        async with browser_page("<p>Waiting</p>") as page:
            runner = runner_for(page)
            prompts = []

            async def deltas(self, client, image, text):
                prompts.append(text)
                if len(prompts) == 1:
                    if mode == "early":
                        await page.locator("p").evaluate("el=>el.textContent='Ready'")
                    if mode == "opening":
                        runner.tabs.opening.add(page)
                    yield "progress Waiting for the application\nwait\n"
                else:
                    # The opening tab has finished by the time the model replies.
                    if mode == "opening":
                        runner.tabs.opening.discard(page)
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait for an update") == "finished"
            assert len(prompts) == 2
            assert ("do not do it again while the screen" in prompts[1]) == (
                mode == "disabled"
            )
            assert ("a new tab is still opening" in prompts[1]) == (mode == "opening")

    asyncio.run(run())


@pytest.mark.parametrize("ready_at_anchor", [False, True])
def test_mixed_wait_uses_last_dispatch_and_overlaps_settle(
    monkeypatch, ready_at_anchor
):
    timestamp = 0.0

    def now():
        return timestamp

    async def advance(seconds):
        nonlocal timestamp
        timestamp += seconds

    monkeypatch.setattr(wait, "monotonic", now)
    monkeypatch.setattr(wait, "sleep", advance)
    monkeypatch.setattr(executor, "monotonic", now)
    monkeypatch.setattr(browser, "SETTLE_S", 0.4)

    async def run():
        html = """<body style="margin:0;background:black">
        <style>
        button{position:absolute;top:380px;width:100px;height:40px;
               appearance:none;outline:none;border:0;background:#444;color:white}
        #open{left:100px} #submit{left:400px}
        #panel,#dialog{position:absolute;left:760px;right:0;top:0;bottom:0}
        #panel{background:#3344aa} #dialog{background:red}
        </style>
        <button id="open" onclick="document.querySelector('#panel').hidden=false">Open</button>
        <button id="submit" onclick="document.querySelector('#dialog').hidden=false">Submit</button>
        <div id="panel" hidden></div><div id="dialog" hidden></div>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            captured, origins, probes, releases, frames = [], [], [], [], []
            screenshot = page.screenshot
            succeeded = wait.WaitPace.action_succeeded
            adaptive = wait.WaitPace.wait

            async def record_screenshot(**options):
                data = await screenshot(**options)
                captured.append(data)
                return data

            def record_origin(pacing, region=None, *, origin, surface):
                assert origin is not None and origin.data is captured[-1]
                origins.append(origin)
                succeeded(pacing, region, origin=origin, surface=surface)

            async def observe(pacing, capture, **options):
                assert options["release_not_before"] == pytest.approx(0.4)
                assert pacing.action_origin is origins[1]

                async def capture_state(deadline):
                    probes.append(now())
                    if ready_at_anchor or now() >= 0.3:
                        await page.evaluate(
                            "document.querySelector('#dialog').style.background='white'"
                        )
                    sample = await capture(time.monotonic() + deadline - now())
                    assert sample is not None
                    return sample

                released = await adaptive(pacing, capture_state, **options)
                assert released is not None
                releases.append(released)
                return released

            async def unexpected_settle(*args, **kwargs):
                pytest.fail("Mixed WAIT must not repeat the settle")

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    yield "click 117 500 Open\nclick 352 500 Submit\nwait\n"
                else:
                    assert frames[-1] == releases[0].data
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", record_screenshot)
            monkeypatch.setattr(wait.WaitPace, "action_succeeded", record_origin)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "settle", unexpected_settle)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Open the panel, submit, and wait") == "finished"
            assert probes == pytest.approx([0, 0.4])
            assert len(origins) == 2 and len(captured) == 6
            with Image.open(io.BytesIO(origins[0].data)) as first:
                assert max(first.getpixel((1000, 400))) < 30
            with Image.open(io.BytesIO(origins[1].data)) as last:
                red, _, blue = last.getpixel((1000, 400))
                assert blue > 140 and red < 100
            with Image.open(io.BytesIO(releases[0].data)) as ready:
                assert min(ready.getpixel((1000, 400))) > 220
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click",
                "click",
                "wait",
            ]

    asyncio.run(run())


def test_mixed_wait_without_dispatch_origin_ignores_stale_decision(monkeypatch):
    timestamp = 0.0

    def now():
        return timestamp

    async def advance(seconds):
        nonlocal timestamp
        timestamp += seconds

    monkeypatch.setattr(wait, "monotonic", now)
    monkeypatch.setattr(wait, "sleep", advance)
    monkeypatch.setattr(executor, "monotonic", now)

    async def run():
        html = """<body style="margin:0;background:black">
        <script>window.keys=[];addEventListener('keydown',e=>keys.push(e.key))</script>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            captured, origins, probes, releases, frames = [], [], [], [], []
            screenshot = page.screenshot
            succeeded = wait.WaitPace.action_succeeded
            adaptive = wait.WaitPace.wait

            async def record_screenshot(**options):
                data = await screenshot(**options)
                captured.append(data)
                return data

            def record_origin(pacing, region=None, *, origin, surface):
                assert origin is None
                origins.append(origin)
                succeeded(pacing, region, origin=origin, surface=surface)

            async def observe(pacing, capture, **options):
                assert pacing.action_origin is None
                assert "release_not_before" not in options

                async def capture_state(deadline):
                    probes.append(now())
                    if now() >= 1.0:
                        await page.evaluate("document.body.style.background='white'")
                    sample = await capture(time.monotonic() + deadline - now())
                    assert sample is not None
                    return sample

                released = await adaptive(pacing, capture_state, **options)
                assert released is not None
                releases.append(released)
                return released

            async def unexpected_settle(*args, **kwargs):
                pytest.fail("A non-Enter key must not settle")

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    await page.evaluate("document.body.style.background='#0044aa'")
                    yield "key ArrowRight\nwait\n"
                else:
                    assert frames[-1] == releases[0].data
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", record_screenshot)
            monkeypatch.setattr(wait.WaitPace, "action_succeeded", record_origin)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "settle", unexpected_settle)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Press the right arrow and wait") == "finished"
            assert await page.evaluate("window.keys") == ["ArrowRight"]
            assert origins == [None]
            assert probes == pytest.approx(
                [0, 0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.02]
            )
            assert len(captured) == 1 + len(probes)
            assert frames == [captured[0], captured[-1]]
            with Image.open(io.BytesIO(captured[1])) as anchor:
                red, _, blue = anchor.getpixel((1000, 400))
                assert red < 30 and blue > 140
            with Image.open(io.BytesIO(releases[0].data)) as ready:
                assert min(ready.getpixel((1000, 400))) > 220
            assert [metric.action["action"] for metric in runner.metrics] == [
                "key",
                "wait",
            ]

    asyncio.run(run())


@pytest.mark.parametrize("mixed_reply", [False, True], ids=["pure", "mixed"])
def test_wait_navigation_handoff_waits_for_destination_body(monkeypatch, mixed_reply):
    async def run():
        headers_sent = asyncio.Event()
        body_sent = asyncio.Event()

        async def destination(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                head = b"<html><head><link rel='icon' href='data:,'></head>"
                body = b"<body style='background:lime'>Ready</body></html>"
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n"
                    + f"Content-Length: {len(head) + len(body)}\r\n\r\n".encode()
                    + head
                )
                await writer.drain()
                headers_sent.set()
                await asyncio.sleep(2.5)
                writer.write(body)
                await writer.drain()
                body_sent.set()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(destination, "127.0.0.1", 0)
        async with server, browser_page('<body style="background:black">') as page:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/destination"
            runner = runner_for(page)
            frames, releases = [], []
            adaptive = wait.WaitPace.wait
            await page.set_content(
                f'<body style="background:black"><button style="position:absolute;'
                f'left:590px;top:380px;width:100px;height:40px" '
                f"onclick=\"location.href='{url}'\">Go</button>"
            )

            async def observe(self, capture, **options):
                if mixed_reply:
                    assert options["post_action_surface"][0] is page
                    await page.wait_for_url(url, wait_until="commit")
                else:
                    await page.evaluate(
                        "url => setTimeout(() => location.href = url, 20)", url
                    )
                result = await adaptive(self, capture, **options)
                assert headers_sent.is_set() and not body_sent.is_set()
                releases.append(result)
                return result

            async def legacy_wait(self):
                pytest.fail("an adaptive navigation WAIT must not wait again")

            async def deltas(self, client, image, text):
                frames.append(image_from_request(image).getpixel((20, 700)))
                if len(frames) == 1:
                    yield ("click 500 500 Go\n" if mixed_reply else "") + "wait\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(Executor, "wait_still", legacy_wait)
            assert await runner.run("Wait for the destination") == "finished"
            assert releases == [None]
            assert len(frames) == 2 and body_sent.is_set()
            assert max(frames[0]) < 30
            red, green, blue = frames[1]
            assert green > 220 and max(red, blue) < 30

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mixed_reply", "invalidation", "prefill"),
    [
        (False, mode, False)
        for mode in (None, "age", "surface", "navigation", "hold", "aged")
    ]
    + [(True, None, False), (True, "surface", False), (True, "quiet", False)]
    + [(True, None, True), (False, "navigation", True)],
)
def test_releasing_frame_is_handed_to_next_decision_once(
    monkeypatch: pytest.MonkeyPatch,
    mixed_reply: bool,
    invalidation: (
        Literal["age", "surface", "navigation", "hold", "quiet", "aged"] | None
    ),
    prefill: bool,
) -> None:
    monkeypatch.setattr(browser, "DRAFT_STEPS", prefill)

    async def run():
        html = '<body style="background:black">'
        if mixed_reply:
            html += """<style>
            button,button:hover,button:active,button:focus{
                width:45vw;height:780px;box-sizing:border-box;appearance:none;
                background:#eee;color:#000;border:1px solid #767676;outline:none;box-shadow:none
            }
            </style>
            <script>window.clicks=[]</script>
            <button onclick="window.clicks.push(1);this.textContent='Added'">First</button>
            <button onclick="window.clicks.push(2);this.textContent='Added'">Second</button>"""
        async with browser_page(html) as page:
            form = await page.context.new_page()
            await form.set_content('<body style="background:blue">')
            runner = runner_for(page)
            runner.tabs.pages.append(form)
            captured, frames, released, anchors, quiet_capture_counts = (
                [],
                [],
                [],
                [],
                [],
            )
            released_samples = []
            receipts = []
            consumed_receipts = []
            decision = wait.WaitPace.decision

            def decide(self, surface, sample, **options):
                if invalidation is None and released_samples:
                    released_sample = released_samples[-1]
                    assert options["observed_at"] == receipts[-1]
                    assert sample.data == released_sample.data
                    assert sample is not released_sample
                    assert sample.thumbnail is released_sample.thumbnail
                    consumed_receipts.append(receipts[-1])
                    released_samples.clear()
                return decision(self, surface, sample, **options)

            claim = create_autospec(FramePrefill.claim, side_effect=FramePrefill.claim)
            warm = create_autospec(FramePrefill.warm, side_effect=FramePrefill.warm)
            adaptive = wait.WaitPace.wait
            physical_capture = page.screenshot
            capture_starts, release_starts, accelerated_delays, wait_capture_counts = (
                [],
                [],
                [],
                [],
            )

            async def screenshot(**options):
                capture_starts.append(time.monotonic())
                jpeg = await physical_capture(**options)
                captured.append(jpeg)
                return jpeg

            async def observe(self, capture, **options):
                started_count = len(captured)
                if invalidation == "aged":
                    if release_starts:
                        assert self.observed_at == release_starts[0]
                        assert time.monotonic() - self.observed_at >= 0.15
                    else:
                        assert self.observed_at <= capture_starts[0]

                async def capture_after_batch(deadline):
                    sample = await capture(deadline)
                    if not anchors:
                        assert sample is not None
                        assert captured[4:] == [sample.data]
                        anchors.append(sample.data)
                        if invalidation != "quiet":
                            await page.evaluate(
                                "document.body.style.background='white'"
                            )
                    return sample

                if mixed_reply:
                    assert await page.evaluate("window.clicks") == [1, 2]
                    # Initial look, first click check, second click refresh and check.
                    assert len(captured) == 4
                outcome = await adaptive(
                    self, capture_after_batch if mixed_reply else capture, **options
                )
                if invalidation == "quiet":
                    assert outcome is None
                    quiet_capture_counts.append(len(captured))
                    return outcome
                assert outcome is not None
                _ = outcome.thumbnail
                released_samples.append(outcome)
                receipts.append(capture.__self__.started_at)
                released.append(outcome.data)
                if invalidation == "aged":
                    assert self.last_wake_change is (VisualChange.STRONG)
                    release_starts.append(capture.__self__.started_at)
                    wait_capture_counts.append(len(captured) - started_count)
                if invalidation == "age":
                    capture.__self__.started_at -= 1
                if invalidation == "surface":
                    runner.tabs.select(1)
                if invalidation == "navigation":
                    await page.goto("data:text/html,<body style='background:blue'>")
                if invalidation == "hold":
                    runner.may_act.clear()
                    runner.may_act.set()
                return outcome

            async def deltas(self, client, image, text):
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                if len(frames) == 1:
                    if mixed_reply:
                        yield "click 225 500 First\nclick 675 500 Second\nwait\n"
                    else:
                        if invalidation == "aged":
                            await page.evaluate(
                                "document.body.innerHTML='<div style=\"width:300px;height:300px;background:white\"></div>'"
                            )
                        else:
                            await page.evaluate(
                                "document.body.style.background='white'"
                            )
                        yield "wait\n"
                elif len(frames) == 2:
                    if invalidation == "aged":
                        await page.evaluate("document.body.style.background='white'")
                        await asyncio.sleep(
                            0.16
                        )  # Time spent on the model's next decision.
                        yield "wait\n"
                    else:
                        yield "progress Observed the update\n"
                else:
                    yield "done finished\n"

            async def sleep(seconds):
                if invalidation == "aged" and release_starts:
                    accelerated_delays.append(seconds)
                await asyncio.sleep(seconds)

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(wait.WaitPace, "decision", decide)
            monkeypatch.setattr(Executor, "deltas", deltas)
            if invalidation == "aged":
                monkeypatch.setattr(wait, "sleep", sleep)
            monkeypatch.setattr(FramePrefill, "claim", claim)
            monkeypatch.setattr(FramePrefill, "warm", warm)
            assert await runner.run("Observe the update") == "finished"
            assert len(frames) == 3
            claimed_images = [
                call.args[1]["messages"][1]["content"][0]["image_url"]["url"]
                for call in claim.await_args_list
            ]
            assert claimed_images == (
                [data_url(frame) for frame in frames] if prefill else []
            )
            warm.assert_not_called()
            prefix = captured[:4] + anchors if mixed_reply else [frames[0]]
            if invalidation == "aged":
                assert len(released) == 2 and frames[1:] == released
                first_count, second_count = wait_capture_counts
                assert first_count >= 2 and second_count >= 2
                assert captured[0] == frames[0]
                assert captured[-1] == released[-1]
                assert accelerated_delays == pytest.approx([0.24, 0.1], abs=0.01)
            elif invalidation == "quiet":
                assert released == []
                assert len(anchors) == 1 and frames[1] == anchors[0]
                assert quiet_capture_counts[0] > len(prefix)
                assert captured[quiet_capture_counts[0] :] == frames[1:]
            elif invalidation is None:
                assert consumed_receipts == receipts and len(receipts) == 1
                assert frames[1] == released[0]
                assert captured[: len(prefix)] == prefix
                assert captured[-2:] == [released[0], frames[2]]
            elif invalidation in ("surface", "navigation"):
                assert len(released) == 1 and frames[1] != released[0]
                with Image.open(io.BytesIO(frames[1])) as new_surface:
                    red, _, blue = new_surface.getpixel((20, 700))
                    assert blue > 220 and red < 30
                if invalidation == "navigation":
                    assert captured[: len(prefix)] == prefix
                    assert captured[-3:] == [released[0], frames[1], frames[2]]
            else:
                assert captured[: len(prefix)] == prefix
                assert captured[-3:] == [released[0], frames[1], frames[2]]

    asyncio.run(run())


@pytest.mark.parametrize(
    "event_driven,desktop,style,draft_resolved,eligible",
    [
        (True, False, "line", None, True),
        (False, False, "line", None, False),
        (True, True, "line", None, False),
        (False, True, "line", None, False),
        (True, False, "tools", None, False),
        (False, False, "tools", None, False),
        (True, False, "line", False, True),
        (True, False, "line", True, True),
    ],
    ids=[
        "browser",
        "disabled",
        "desktop",
        "desktop-default",
        "tools",
        "tools-default",
        "pending-adoption",
        "resolved-adoption",
    ],
)
def test_adaptive_wait_eligibility_and_prompt(
    monkeypatch: pytest.MonkeyPatch,
    event_driven: bool,
    desktop: bool,
    style: Literal["line", "tools"],
    draft_resolved: bool | None,
    eligible: bool,
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    monkeypatch.setattr(executor, "DESKTOP", desktop)
    monkeypatch.setattr(executor, "STYLE", style)

    async def run() -> None:
        runner = runner_for(None)
        if draft_resolved is not None:
            runner.drafted = asyncio.get_running_loop().create_future()
            if draft_resolved:
                runner.drafted.set_result({"action": "click", "x": 10, "y": 10})

        async def step_text(*args):
            return "request"

        monkeypatch.setattr(Executor, "step_text", step_text)
        assert runner.adaptive_wait_enabled() is eligible
        for model_name in ("local", "claude-sonnet", "deepseek-v4-flash"):
            runner.model = model_name
            upstream_prompt = model.ModelCalls.line_system_prompt(runner)
            prompt = (await runner.step_request("request", [], b"jpeg"))["messages"][0][
                "content"
            ]
            if not desktop and style == "line":
                assert prompt.count(executor.WAIT_INSTRUCTION) == 1
                assert f"{executor.WAIT_INSTRUCTION}\ndone ANSWER" in prompt
                assert (
                    prompt.replace(executor.WAIT_INSTRUCTION + "\n", "")
                    == upstream_prompt
                )
            else:
                assert prompt == upstream_prompt

    asyncio.run(run())


@pytest.mark.parametrize("setting,enabled", [(None, True), ("0", False), ("1", True)])
def test_event_driven_shipped_default(setting: str | None, enabled: bool) -> None:
    environment = os.environ.copy()
    environment.pop("EXECUTOR_EVENT_DRIVEN", None)
    if setting is not None:
        environment["EXECUTOR_EVENT_DRIVEN"] = setting
    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from gateway.executor.executor import EVENT_DRIVEN; print(EVENT_DRIVEN)",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        text=True,
    )
    assert result.strip() == str(enabled)


@pytest.mark.parametrize("event_driven", [False, True])
def test_event_driven_wait_and_step_drafts_are_independent(
    monkeypatch: pytest.MonkeyPatch, event_driven: bool
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    monkeypatch.setattr(browser, "DRAFT_STEPS", True)

    async def run() -> None:
        runner = runner_for(None)
        async with httpx.AsyncClient() as client, runner.prefilling(client):
            assert runner.adaptive_wait_enabled() is event_driven
            assert runner.prefill is not None

    asyncio.run(run())


STREAMING_LOG = """<body style="margin:0;background:black;color:white">
<div id="log" style="height:100vh;overflow:hidden;width:100%"></div>
<button id="finish" hidden
 style="position:fixed;right:0;top:0;width:160px;height:100px;background:lime"
 onclick="window.clicked=(window.clicked||0)+1">Finish</button>
<script>
window.startLog = (delay) => {
    const log = document.querySelector('#log');
    const finish = document.querySelector('#finish');
    let line = 0;
    const tick = setInterval(() => {
        const row = document.createElement('div');
        row.style.cssText = 'height:54px;font:24px monospace;background:' +
            ['#214655','#79335c','#4d5120','#132b6d'][line % 4];
        row.textContent = 'Processing record ' + ++line + ' • ' + '█'.repeat(4+line%27);
        log.append(row);
        log.scrollTop = log.scrollHeight;
    }, 100);
    setTimeout(() => {
        clearInterval(tick);
        finish.hidden = false;
        window.readyAt = performance.now();
    }, delay);
};
</script>"""


def test_streaming_log_finishes_before_step_cap(monkeypatch):
    monkeypatch.setattr(executor, "MAX_STEPS", 25)

    async def run():
        async with browser_page(STREAMING_LOG) as page:
            runner = runner_for(page)
            decisions, pressure = [], []
            adaptive = wait.WaitPace.wait

            async def observe(self, capture):
                pressure.append(self.pressure)
                return await adaptive(self, capture)

            async def deltas(self, client, image, text):
                if not decisions:
                    await page.evaluate("startLog(25000)")
                red, green, _ = image_from_request(image).getpixel((1140, 25))
                actionable = green > 220 and red < 40
                decisions.append(actionable)
                await asyncio.sleep(0.30)
                if len(decisions) > 1 and decisions[-2]:
                    yield "done finished\n"
                elif actionable:
                    yield "click 937 60 Finish\n"
                else:
                    yield "wait\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Click Finish once the log is ready") == "finished"
            assert await page.evaluate("window.clicked") == 1
            assert len(decisions) < 25
            # Changing previews can now keep WAIT at its deadline without
            # repeatedly spending early decisions.
            assert pressure and all(
                0 <= value <= wait.MAX_WAIT_PRESSURE for value in pressure
            )
            if wait.MAX_WAIT_PRESSURE in pressure:
                cap_at = pressure.index(wait.MAX_WAIT_PRESSURE)
                assert all(
                    value == wait.MAX_WAIT_PRESSURE for value in pressure[cap_at:]
                )

    asyncio.run(run())


@pytest.mark.parametrize("elapsed", [0.25, 1.0])
def test_zoom_probe_shares_the_screenshot_deadline(
    monkeypatch: pytest.MonkeyPatch, elapsed: float
) -> None:
    monkeypatch.setattr(
        config, "settings", SimpleNamespace(browser_profile="temporary")
    )
    clock = iter([0.0, elapsed])
    monkeypatch.setattr(browser, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    page = SimpleNamespace(
        evaluate=AsyncMock(return_value=[1, 0]),
        screenshot=AsyncMock(return_value=b"frame"),
    )
    if elapsed == 1:
        with pytest.raises(PlaywrightError, match="timed out"):
            asyncio.run(browser.capture_viewport(page, 1000))
        page.screenshot.assert_not_awaited()
    else:
        asyncio.run(browser.capture_viewport(page, 1000))
        assert page.screenshot.await_args.kwargs["timeout"] == 750


@asynccontextmanager
async def profile_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncIterator[tuple[Page, Locator]]:
    monkeypatch.setattr(
        config,
        "settings",
        executor.settings.model_copy(update={"browser_profile": str(tmp_path)}),
    )

    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(
            str(tmp_path),
            channel="chromium",
            viewport=executor.VIEWPORT,
            offline=True,
            args=["--disable-gpu"],
        )
        try:
            settings = context.pages[0]
            await settings.goto("chrome://settings/appearance")
            zoom = settings.locator('select:has(option[value="1.5"])')
            yield await context.new_page(), zoom
        finally:
            await context.close()


def test_an_intermediate_screenshot_cannot_hide_a_zoom_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with profile_page(monkeypatch, tmp_path) as (page, zoom):
            await page.set_content(
                '<canvas width="1280" height="800"></canvas><script>let points=[];'
                "document.onpointerdown=e=>points.push(e.clientX)</script>"
            )
            runner = runner_for(page)
            replies = iter(["click 200 250\nclick 600 250\n", "done finished\n"])

            async def deltas(
                self: Executor, client: httpx.AsyncClient, image: str, text: str
            ) -> AsyncIterator[str]:
                yield next(replies)

            async def emit(event: dict[str, str | dict[str, int]]) -> None:
                if event["type"] == "action":
                    await zoom.select_option(value="1.5", timeout=5000)
                    await page.wait_for_function(
                        "devicePixelRatio === 1.5", timeout=5000
                    )
                else:
                    pass

            monkeypatch.setattr(Executor, "deltas", deltas)
            runner.emit = emit
            await runner.run("Mark two points")
            assert await page.evaluate("points") == [256]

    asyncio.run(run())


@pytest.mark.parametrize("zoom", [1, 1.25, 1.5, 2])
@pytest.mark.parametrize("model_name", ["local", "deepseek-flash"])
def test_zoomed_profile_selects_at_the_dropdown_in_the_scrolled_screenshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, zoom: float, model_name: str
) -> None:
    """The dropdown hint used CSS coordinates even when the model saw a zoomed screenshot."""

    async def run() -> None:
        async with profile_page(monkeypatch, tmp_path) as (page, setting):
            await setting.select_option(value=str(zoom), timeout=5000)
            await page.wait_for_function(
                "z => devicePixelRatio === z", arg=zoom, timeout=5000
            )
            await page.set_content(
                """<style>select, ::picker(select) {appearance:base-select}</style>
                <body style="height:1600px"><select style="position:absolute;left:428px;top:196px;
                width:120px;height:40px;box-sizing:border-box;border:none;background:black;color:black">
                <option>Small<option>Large</select>
                <script>scrollTo(0,64)</script>"""
            )
            runner = runner_for(page)
            runner.model = model_name
            with Image.open(io.BytesIO(await runner.screenshot())) as image:
                assert image.size == (1280, 800)
                mark = (
                    image.convert("L").point(lambda p: 255 if p < 64 else 0).getbbox()
                )
                assert mark is not None
                left, top, right, bottom = mark
                x, y = (left + right) / 2, (top + bottom) / 2
                assert (x, y) == pytest.approx((488 * zoom, (216 - 64) * zoom), abs=1)
                width, height = runner.coordinate_range
                point = f"{round(x * width / image.width)} {round(y * height / image.height)}"
            await runner.execute(runner.read_action(f"click {point} Size"))
            position = await runner.open_dropdown_position()
            assert position == point
            await runner.execute(runner.read_action(f"select {position} Large"))
            assert await page.locator("select").input_value() == "Large"
            with pytest.raises(PlaywrightError, match=r"no dropdown at \(320, 120\)"):
                await runner.execute(runner.read_action("select 320 120 Small"))

    asyncio.run(run())


@pytest.mark.parametrize("zoom", [1, 1.25, 1.5, 2])
@pytest.mark.parametrize("model_name", ["local", "deepseek-flash"])
def test_zoomed_profile_lists_a_control_where_a_click_reaches_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, zoom: float, model_name: str
) -> None:
    """The list of the page used CSS coordinates even when the model saw a zoomed screenshot."""

    async def run() -> None:
        async with profile_page(monkeypatch, tmp_path) as (page, setting):
            await setting.select_option(value=str(zoom), timeout=5000)
            await page.wait_for_function(
                "z => devicePixelRatio === z", arg=zoom, timeout=5000
            )
            await page.set_content(
                """<body style="margin:0"><button onclick="window.hit='save'"
                style="position:absolute;left:428px;top:196px;width:120px;height:40px">Save</button>
                <button onclick="window.hit='delete'"
                style="position:absolute;left:240px;top:120px;width:120px;height:40px">Delete all</button>"""
            )
            runner = runner_for(page)
            runner.model = model_name
            with Image.open(io.BytesIO(await runner.screenshot())) as image:
                assert image.size == (1280, 800)
                width, height = runner.coordinate_range
                point = f"{round(488 * zoom * width / image.width)} {round(216 * zoom * height / image.height)}"
            assert f'{point} button "Save"\n' in await runner.page_controls()
            await runner.execute(runner.read_action(f"click {point} Save"))
            assert await page.evaluate("window.hit") == "save"

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["checkbox", "radio"])
def test_zoomed_list_keeps_a_box_separate_from_a_link_in_its_label(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    """Clicking the listed point for a hidden box followed the link in its label."""

    async def run() -> None:
        async with profile_page(monkeypatch, tmp_path) as (page, setting):
            await setting.select_option(value="1.5", timeout=5000)
            await page.wait_for_function("devicePixelRatio === 1.5", timeout=5000)
            await page.set_content(
                f"""<style>label {{display:inline-block;padding:8px}}
                label::before {{content:'□ '}} input:checked + label::before {{content:'☑ '}}</style>
                <div style="height:100px;overflow:auto;font:16px Arial">
                <div style="height:200px"></div>
                <input hidden id=weekly type={kind}>
                <label for=weekly>Include <a href="#notes">project updates</a> weekly</label>
                </div><script>document.querySelector('div').scrollTop=160</script>"""
            )
            runner = runner_for(page)
            await runner.screenshot()
            lines = (await runner.page_controls()).splitlines()
            assert any('link "project updates"' in line for line in lines)
            name = "Include project updates weekly"
            row = next(line for line in lines if f'{kind} "{name}"' in line)
            x, y = row.split()[:2]
            await runner.execute(runner.read_action(f"click {x} {y} {name}"))
            assert await page.locator("#weekly").is_checked()
            assert not await page.evaluate("location.hash")

    asyncio.run(run())


def test_the_screenshot_after_a_scroll_shows_the_page_there():
    async def run():
        rows = "".join(
            f'<div style="height:50px;background:rgb({40 + row % 10 * 20},{40 + row // 10 * 10},90)"></div>'
            for row in range(200)
        )
        async with browser_page(f'<body style="margin:0">{rows}') as page:
            runner = runner_for(page)
            await page.mouse.move(600, 400)
            for dy in (300, 560, 500, -2000, 650, 1200, -600, -2000):
                await runner.execute({"action": "scroll", "dy": dy})
                shot = await runner.screenshot()
                await asyncio.sleep(0.3)
                assert shot == await runner.screenshot(), f"scroll {dy}"

    asyncio.run(run())


@pytest.mark.parametrize("move_pointer", [True, False])
def test_scroll_snapshot_shows_the_button_where_the_list_snaps(
    move_pointer: bool,
) -> None:
    """A button moved after the executor had already shown its position to the model."""

    async def run() -> None:
        rows = "".join(
            f'<div style="height:150px;scroll-snap-align:start"><button>Open {i}</button></div>'
            for i in range(10)
        )
        async with browser_page(
            f'<body style="margin:0"><div id="items" style="height:400px;overflow:auto;scroll-snap-type:y mandatory">{rows}</div>'
        ) as page:
            runner = runner_for(page)
            if move_pointer:
                await page.mouse.move(300, 200)
            else:
                # Chromium waits for a non-passive listener before acknowledging the wheel.
                await page.evaluate(
                    "document.addEventListener('wheel', () => {}, {passive: false})"
                )
            await runner.execute({"action": "scroll", "dy": 400})
            shot = await runner.screenshot()
            await page.wait_for_function(
                "document.querySelector('#items').scrollTop === 450"
            )
            assert shot == await runner.screenshot()

    asyncio.run(run())


def test_scroll_in_quirks_mode_without_a_scrolling_element() -> None:
    """Observing a document scroll raised a page error when scrollingElement was null."""

    async def run() -> None:
        async with browser_page(
            '<style>html,body{overflow:auto}</style><div style="height:2000px"></div>'
        ) as page:
            errors = []
            page.on("pageerror", errors.append)
            assert await page.evaluate("document.scrollingElement === null")
            await page.mouse.move(300, 200)
            await runner_for(page).execute({"action": "scroll", "dy": 400})
            assert await page.evaluate("scrollY") == 400
            assert not errors

    asyncio.run(run())


def test_only_a_scroll_to_an_end_of_the_page_waits_for_the_bounce(monkeypatch):
    async def seconds(runner, dy):
        started = time.perf_counter()
        await runner.execute({"action": "scroll", "dy": dy})
        return time.perf_counter() - started

    async def run():
        async with browser_page('<div style="height:5000px">long') as page:
            runner = runner_for(page)
            await page.mouse.move(600, 400)
            assert await seconds(runner, 500) < 1
            assert await seconds(runner, -2000) >= 1
            assert await seconds(runner, 500) < 1
            assert await seconds(runner, 9000) >= 1
        async with browser_page(
            '<div style="height:300px;overflow:auto"><div style="height:5000px">list'
        ) as page:
            runner = runner_for(page)
            await page.mouse.move(100, 100)
            assert await seconds(runner, 500) < 1

        async with browser_page(
            '<body style="height:2000px"><div id="items" style="height:400px;overflow:auto;scroll-snap-type:y mandatory">'
            + '<div style="height:150px;scroll-snap-align:start">Article</div>' * 10
            + "</div>"
        ) as page:
            runner = runner_for(page)
            await page.mouse.move(100, 100)
            assert await seconds(runner, 400) < 1
            assert await page.evaluate(
                "[scrollY, document.querySelector('#items').scrollTop]"
            ) == [0, 450]
            await page.evaluate("items.firstElementChild.style.width='120%'")
            assert await seconds(runner, -150) < 1
            assert await page.evaluate("[scrollY, items.scrollTop]") == [0, 300]
            await runner.execute({"action": "scroll", "dy": -400})
            assert await page.evaluate("[scrollY, items.scrollTop]") == [0, 0]
            assert await seconds(runner, -400) >= 1

        async with browser_page(
            '<body style="height:2000px"><div id="items" style="height:400px;overflow:hidden">'
            '<div style="height:2000px">Articles</div></div>'
        ) as page:
            runner = runner_for(page)
            await page.mouse.move(100, 100)
            await page.evaluate(
                "items.scrollTop=800; items.addEventListener('wheel', e=>items.scrollTop+=e.deltaY, {passive:true})"
            )
            assert await seconds(runner, -400) >= 1
            assert await page.evaluate("[scrollY, items.scrollTop]") == [0, 400]

        async with browser_page(
            '<body style="height:2000px"><div id="rail" style="width:300px;height:180px;display:flex;overflow:auto;scroll-snap-type:x mandatory" '
            'onwheel="this.scrollLeft+=event.deltaY">'
            + '<div style="flex:0 0 300px;scroll-snap-align:start">Card</div>' * 4
            + "</div>"
        ) as page:
            runner = runner_for(page)
            await page.evaluate("rail.scrollLeft=900")
            await page.mouse.move(100, 100)
            assert await seconds(runner, -300) >= 1
            await page.evaluate(
                "rail.firstElementChild.style.height='300px'; rail.scrollLeft=900"
            )
            assert await seconds(runner, -300) >= 1
            assert await page.evaluate(
                "[scrollY, rail.scrollTop, rail.scrollLeft]"
            ) == [0, 0, 600]
            await page.evaluate(
                "rail.addEventListener('wheel', e=>e.preventDefault(), {passive:false})"
            )
            assert await seconds(runner, -300) < 1
            assert await page.evaluate("[scrollY, rail.scrollLeft]") == [0, 300]

    monkeypatch.setattr(browser, "EDGE_BOUNCE_S", 1)
    asyncio.run(run())


def test_a_scroll_on_a_page_that_hangs_still_succeeds():
    async def run():
        async with browser_page("<p>page") as page:
            runner = runner_for(page)
            await page.evaluate("window.requestAnimationFrame = () => 0")
            started = time.perf_counter()
            await runner.execute({"action": "scroll", "dy": 300})
            assert time.perf_counter() - started < 3

    asyncio.run(run())


@pytest.mark.parametrize(
    "scenario",
    [
        "unchanged",
        "changed",
        "navigation",
        "permission",
        "unavailable",
        "stop",
        "slow-unchanged",
        "slow-changed",
        "popup-before",
        "popup-during",
        "deadline-unchanged",
        "deadline-changed",
        "deadline-after-failed",
        "deadline-pause",
        "deadline-resumed",
        "deadline-stop",
        "changed_twice",
        "changed_twice_expired",
        "expired-changed",
    ],
)
def test_pure_wait_terminal_freshness(monkeypatch, scenario):
    async def run():
        html = """<body style="margin:0;background:red">
        <button style="position:absolute;left:45%;top:45%;width:10%;height:10%"
        onclick="window.finished=(window.finished||0)+1;document.body.style.background='white'">Finish</button>
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            frames, releases, refreshes, events, normal_shots = [], [], [], [], []
            fallback_shots = []
            fallback_confirmations = []
            confirm_preview = executor.confirm_preview
            screenshots, steps, paused_at = [], [], []
            waiting_for_permission = asyncio.Event()
            page_screenshot = page.screenshot
            permission_wait = runner.may_act.wait

            async def screenshot_page(**options):
                shot = await page_screenshot(**options)
                screenshots.append(shot)
                return shot

            async def wait_for_permission():
                if not runner.may_act.is_set():
                    waiting_for_permission.set()
                return await permission_wait()

            async def confirm_fallback(sample, capture, **options):
                async def interrupted_capture(deadline):
                    paused_at.append((len(screenshots), len(frames), runner.step))
                    if scenario == "deadline-stop":
                        runner.stopped.set()
                    else:
                        runner.may_act.clear()
                        if scenario == "deadline-resumed":
                            await page.evaluate(
                                "document.body.style.background = 'purple'"
                            )
                            runner.may_act.set()
                    return await capture(deadline)

                if scenario in ("deadline-pause", "deadline-resumed", "deadline-stop"):
                    result = await confirm_preview(
                        sample, interrupted_capture, **options
                    )
                else:
                    result = await confirm_preview(sample, capture, **options)
                if scenario in ("deadline-pause", "deadline-stop"):
                    assert len(screenshots) == paused_at[0][0]
                fallback_confirmations.append((sample, result))
                return result

            monkeypatch.setattr(executor, "confirm_preview", confirm_fallback)
            capture = browser.WaitCapture.capture
            adaptive = wait.WaitPace.wait
            screenshot = runner.screenshot
            proposing = False
            popup = None
            if scenario in ("popup-before", "popup-during"):
                popup = await page.context.new_page()
                await popup.set_content("<body style='background:lime'>Popup")

            async def normal_screenshot():
                if popup is not None and popup in runner.tabs.opening:
                    runner.tabs.opening.remove(popup)
                    runner.tabs.opened.append(popup)
                    runner.tabs.follow()
                shot = await screenshot()
                if len(frames) == 2:
                    normal_shots.append(shot)
                elif len(frames) == 3 and scenario == "changed_twice_expired":
                    normal_shots.append(shot)
                elif len(frames) == 1:
                    fallback_shots.append(shot)
                return shot

            async def emit(event):
                events.append(event)

            async def observe(self, capture):
                first = True
                attempts = 0

                async def capture_transition(deadline):
                    nonlocal first, attempts
                    attempts += 1
                    if scenario == "deadline-after-failed" and attempts == 3:
                        await page.evaluate("document.body.style.background = 'red'")
                        return None
                    sample = await capture(deadline)
                    if first:
                        first = False
                        if scenario not in (
                            "deadline-unchanged",
                            "deadline-changed",
                            "deadline-pause",
                            "deadline-resumed",
                            "deadline-stop",
                        ):
                            await page.evaluate(
                                "document.body.style.background = 'blue'"
                            )
                    return sample

                result = await adaptive(self, capture_transition)
                releases.append(result)
                if scenario in (
                    "deadline-unchanged",
                    "deadline-changed",
                    "deadline-after-failed",
                    "deadline-pause",
                    "deadline-resumed",
                    "deadline-stop",
                ):
                    assert result is None
                    if scenario in (
                        "deadline-changed",
                        "deadline-after-failed",
                        "deadline-pause",
                        "deadline-resumed",
                        "deadline-stop",
                    ):
                        await page.evaluate("document.body.style.background = 'blue'")
                elif scenario == "expired-changed":
                    assert result is not None
                    capture.__self__.started_at -= 1
                return result

            async def probe(self, deadline):
                nonlocal proposing
                if (
                    proposing
                    or (scenario == "changed" and len(frames) == 2)
                    or (
                        scenario in ("changed_twice", "changed_twice_expired")
                        and len(frames) in (2, 3)
                    )
                ):
                    proposing = False
                    if scenario == "unavailable":
                        refreshes.append(None)
                        return None
                    sample = await capture(self, deadline)
                    assert sample is not None
                    if scenario in ("slow-unchanged", "slow-changed"):
                        self.started_at -= 0.2
                        assert not self.reusable(
                            page, runner.tabs.generation, runner.may_act.generation
                        )
                        assert time.monotonic() < deadline
                    elif scenario == "changed_twice_expired" and len(frames) == 3:
                        self.started_at -= 0.2
                    elif scenario == "popup-during":
                        runner.tabs.opening.add(popup)
                    refreshes.append(sample)
                    return sample
                return await capture(self, deadline)

            async def deltas(self, client, image, text):
                nonlocal proposing
                proposing = False
                frames.append(base64.b64decode(image.split(",", 1)[1]))
                steps.append(runner.step)
                if len(frames) == 1:
                    yield "wait\n"
                elif len(frames) == 2:
                    if scenario in ("deadline-pause", "deadline-resumed"):
                        assert len(fallback_confirmations) == 1
                        initial, confirmed = fallback_confirmations[0]
                        assert confirmed is None
                        assert frames[-1] != initial.data
                        assert steps[-1] == paused_at[0][2]
                        await page.evaluate("document.body.style.background = 'lime'")
                        proposing = True
                        yield "done old answer\n"
                        return
                    if scenario in (
                        "deadline-unchanged",
                        "deadline-changed",
                        "deadline-after-failed",
                        "expired-changed",
                    ):
                        if scenario in ("deadline-changed", "deadline-after-failed"):
                            assert len(fallback_confirmations) == 1
                            initial, confirmed = fallback_confirmations[0]
                            assert initial.data == fallback_shots[0]
                            assert (
                                confirmed is not None and frames[-1] == confirmed.data
                            )
                        else:
                            assert not fallback_confirmations
                            assert (
                                len(fallback_shots) == 1
                                and frames[-1] == fallback_shots[0]
                            )
                    else:
                        assert frames[-1] == releases[0].data
                    if scenario in (
                        "changed",
                        "changed_twice",
                        "changed_twice_expired",
                        "slow-changed",
                        "deadline-changed",
                        "deadline-after-failed",
                        "expired-changed",
                    ):
                        await page.evaluate("document.body.style.background = 'lime'")
                    elif scenario == "navigation":
                        await page.goto(
                            "data:text/html,<body style='background:lime'>New"
                        )
                    elif scenario == "permission":
                        runner.may_act.clear()
                        runner.may_act.set()
                    elif scenario == "stop":
                        runner.stopped.set()
                    elif scenario == "popup-before":
                        runner.tabs.opening.add(popup)
                    proposing = True
                    yield (
                        "progress Checking the result\nnote Finish button appeared\ndone old answer\n"
                        if scenario
                        in (
                            "changed",
                            "changed_twice",
                            "changed_twice_expired",
                            "slow-changed",
                            "deadline-changed",
                            "deadline-after-failed",
                            "expired-changed",
                        )
                        else "done old answer\n"
                    )
                elif (
                    scenario in ("deadline-pause", "deadline-resumed")
                    and len(frames) == 3
                ):
                    assert not any(e.get("status") == "completed" for e in events)
                    yield "click 500 500 Finish\n"
                elif (
                    scenario in ("changed_twice", "changed_twice_expired")
                    and len(frames) == 3
                ):
                    assert frames[-1] == refreshes[0].data
                    assert not any(e.get("status") == "completed" for e in events)
                    await page.evaluate("document.body.style.background = 'purple'")
                    proposing = True
                    yield "progress Checking again\nnote Page changed again\ndone second old answer\n"
                elif (
                    scenario in ("changed_twice", "changed_twice_expired")
                    and len(frames) == 4
                ):
                    assert len(refreshes) == 2
                    if scenario == "changed_twice_expired":
                        assert frames[-1] == normal_shots[-1]
                    else:
                        assert frames[-1] == refreshes[-1].data
                    assert not any(e.get("status") == "completed" for e in events)
                    yield "click 500 500 Finish\n"
                elif (
                    scenario
                    in (
                        "changed",
                        "changed_twice",
                        "changed_twice_expired",
                        "slow-changed",
                        "deadline-changed",
                        "deadline-after-failed",
                        "expired-changed",
                    )
                    and len(frames) == 3
                ):
                    if scenario == "slow-changed":
                        assert len(normal_shots) == 1
                        assert frames[-1] == normal_shots[0]
                    else:
                        assert frames[-1] == refreshes[0].data
                    assert any(
                        text == "Finish button appeared" for _, text in runner.notes
                    )
                    assert any(
                        e.get("kind") == "progress"
                        and e.get("text") == "Checking the result"
                        for e in events
                    )
                    assert not any(e.get("status") == "completed" for e in events)
                    yield "click 500 500 Finish\n"
                else:
                    if scenario in (
                        "changed",
                        "changed_twice",
                        "changed_twice_expired",
                        "slow-changed",
                        "deadline-changed",
                        "deadline-after-failed",
                        "expired-changed",
                    ):
                        assert await page.evaluate("window.finished === 1")
                    if scenario in ("changed_twice", "changed_twice_expired"):
                        assert await page.evaluate("window.finished") == 1
                    yield "done new answer\n"

            async def resume_after_pause():
                await asyncio.wait_for(waiting_for_permission.wait(), timeout=5)
                assert not runner.may_act.is_set()
                assert len(screenshots) == paused_at[0][0]
                assert len(frames) == paused_at[0][1] == 1
                await page.evaluate("document.body.style.background = 'purple'")
                runner.may_act.set()

            monkeypatch.setattr(page, "screenshot", screenshot_page)
            monkeypatch.setattr(runner.may_act, "wait", wait_for_permission)
            runner.emit = emit
            monkeypatch.setattr(executor, "CHECKS", False)
            patch_all(monkeypatch, "executor", "NOTES", True)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(browser.WaitCapture, "capture", probe)
            monkeypatch.setattr(runner, "screenshot", normal_screenshot)
            monkeypatch.setattr(Executor, "deltas", deltas)
            resume = (
                asyncio.create_task(resume_after_pause())
                if scenario == "deadline-pause"
                else None
            )
            try:
                if resume is not None:
                    result = await asyncio.wait_for(
                        runner.run("Finish when ready"), timeout=15
                    )
                    await resume
                else:
                    result = await runner.run("Finish when ready")
            finally:
                if resume is not None and not resume.done():
                    resume.cancel()
                    await asyncio.gather(resume, return_exceptions=True)
            if scenario == "deadline-stop":
                assert result is None and len(frames) == 1
                assert len(screenshots) == paused_at[0][0]
                assert len(fallback_confirmations) == 1
                assert not any(e.get("status") == "completed" for e in events)
            elif scenario in ("unchanged", "slow-unchanged", "deadline-unchanged"):
                assert result == "old answer" and len(frames) == 2
                assert len(refreshes) == 1
                assert not normal_shots
            elif scenario == "stop":
                assert result is None and len(frames) == 2 and not refreshes
                assert not any(e.get("status") == "completed" for e in events)
            else:
                assert result == "new answer" and len(frames) >= 3
                assert not any(
                    e.get("status") == "completed" and e.get("answer") == "old answer"
                    for e in events
                )
                if scenario in ("deadline-pause", "deadline-resumed"):
                    assert (
                        len(frames) == 4 and await page.evaluate("window.finished") == 1
                    )
                    assert len(refreshes) == 1
                elif scenario in ("changed_twice", "changed_twice_expired"):
                    assert len(refreshes) == 2 and len(frames) == 5
                else:
                    assert len(refreshes) == int(
                        scenario
                        in (
                            "changed",
                            "changed_twice",
                            "changed_twice_expired",
                            "slow-changed",
                            "deadline-changed",
                            "deadline-after-failed",
                            "expired-changed",
                            "unavailable",
                            "popup-during",
                        )
                    )
                if scenario in ("slow-changed", "popup-before", "popup-during"):
                    assert len(normal_shots) == 1 and frames[2] == normal_shots[0]

    asyncio.run(run())
