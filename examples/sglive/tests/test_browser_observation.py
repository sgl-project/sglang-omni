"""P7 observation behavior through the production browser executor."""

import asyncio
import base64
import io
import time
from contextlib import asynccontextmanager

import httpx
import pytest
from gateway.executor import browser, executor, model, wait
from gateway.executor.executor import Executor, Tabs
from PIL import Image
from playwright.async_api import async_playwright


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    async def reject(*args, **kwargs):
        pytest.fail("Tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    monkeypatch.setattr(executor, "LISTEN_AHEAD", False)
    monkeypatch.setattr(executor, "LISTEN_PREFILL", False)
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

    runner = Executor("", "local", Tabs([page]), emit, confirm)
    runner.may_act.set()
    return runner


def image_from_request(image):
    return Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert(
        "RGB"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_click_batch_only_cuts_for_changed_target(monkeypatch, enabled):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<style>body{margin:0;display:flex}button{width:25vw;height:800px}</style>
        <script>window.clicks=[0,0,0,0];</script>""" + "".join(
            f"""<button onclick="window.clicks[{index}]++;this.textContent='Added'">Add</button>"""
            for index in range(4)
        )
        async with browser_page(html) as page:
            runner = runner_for(page)
            turns, captures = [], []
            capture = page.screenshot

            async def screenshot(**options):
                captures.append(True)
                return await capture(**options)

            async def unexpected(*args, **kwargs):
                pytest.fail("ordinary actions must neither subscribe nor observe WAIT")

            async def deltas(self, client, image, text):
                turns.append(len(captures))
                if len(turns) == 1:
                    yield "".join(
                        f"click {point} 500 Add\n" for point in (125, 375, 625, 875)
                    )
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(browser.WaitCapture, "capture", unexpected)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert (
                await asyncio.wait_for(runner.run("Add all four items"), 5)
                == "finished"
            )
            assert await page.evaluate("window.clicks") == [1, 1, 1, 1]
            assert [metric.action["action"] for metric in runner.metrics] == [
                "click"
            ] * 4
            assert turns == [1, 9]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("enabled", "mixed_reply"), [(False, False), (True, False), (True, True)]
)
def test_ambient_navigation_and_delayed_result(monkeypatch, enabled, mixed_reply):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", enabled)

    async def run():
        html = """<body style="margin:0;background:black">
        <input type="checkbox" aria-label="Go" style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="setTimeout(()=>{document.body.style.background='white';window.ready=true},250)">
        </body>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            decisions, legacy_waits = [], []
            legacy_wait = Executor.wait_still

            async def wait_still(self):
                legacy_waits.append(True)
                await legacy_wait(self)

            async def deltas(self, client, image, text):
                decisions.append(image_from_request(image).getpixel((20, 700))[0])
                if len(decisions) == 1:
                    yield "click 500 500 Go\n" + ("wait\n" if mixed_reply else "")
                else:
                    assert await page.evaluate("window.ready")
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(Executor, "wait_still", wait_still)
            assert await runner.run("Apply the change") == "finished"
            assert await page.locator("input").is_checked()
            assert len(legacy_waits) == int(mixed_reply)
            assert len(decisions) == 2 and decisions[0] < 30 and decisions[1] > 220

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
            assert result is not None and elapsed < 1.0
            assert frames[1] == result.data and frames[1] != frames[0]
            if mode not in ("clock", "button"):
                with Image.open(io.BytesIO(frames[1])) as ready:
                    assert ready.getpixel((20, 700))[1] > 220

    asyncio.run(run())


def test_wait_pressure_survives_no_effect_click_and_resets_on_progress(monkeypatch):
    async def run():
        html = """<body style="background:black">
        <style>button {appearance:none;outline:none;background:#eee;color:black;border:0}</style>
        <span id="ticker" style="color:white">0</span>
        <button style="position:absolute;left:590px;top:380px;width:100px;height:40px"
        onclick="window.clicks=(window.clicks||0)+1;if(window.clicks===2)document.body.style.background='white'">Go</button>"""
        async with browser_page(html) as page:
            runner = runner_for(page)
            pressures, frames = [], []
            adaptive = wait.WaitPace.wait
            replies = [
                "wait",
                "wait",
                "click 500 500 Go",
                "wait",
                "click 500 500 Go",
                "wait",
                "done finished",
            ]

            async def observe(self, capture):
                pressures.append(self.pressure)
                return await adaptive(self, capture)

            async def deltas(self, client, image, text):
                turn = len(frames)
                frames.append(image_from_request(image).getpixel((20, 700))[0])
                if replies[turn] == "wait":
                    await page.locator("#ticker").evaluate(
                        "(e,n)=>e.textContent=n", turn + 1
                    )
                yield replies[turn] + "\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait and click Go twice") == "finished"
            assert await page.evaluate("window.clicks") == 2
            assert pressures == [0, 1, 2, 0]
            assert all(value < 30 for value in frames[:5])
            assert all(value > 220 for value in frames[5:])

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
                    yield "done finished\n"

            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait for an update") == "finished"
            assert len(prompts) == 2
            assert ("do not do it again while the screen" in prompts[1]) == (
                mode == "disabled"
            )
            assert ("a new tab is still opening" in prompts[1]) == (mode == "opening")

    asyncio.run(run())


def test_wait_navigation_handoff_waits_for_destination_body(monkeypatch):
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

            async def observe(self, capture):
                await page.evaluate(
                    "url => setTimeout(() => location.href = url, 20)", url
                )
                result = await adaptive(self, capture)
                assert headers_sent.is_set() and not body_sent.is_set()
                releases.append(result)
                return result

            async def deltas(self, client, image, text):
                frames.append(image_from_request(image).getpixel((20, 700)))
                yield "wait\n" if len(frames) == 1 else "done finished\n"

            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Wait for the destination") == "finished"
            assert releases == [None]
            assert len(frames) == 2 and body_sent.is_set()
            assert max(frames[0]) < 30
            red, green, blue = frames[1]
            assert green > 220 and max(red, blue) < 30

    asyncio.run(run())


@pytest.mark.parametrize("invalidation", [None, "age", "surface", "navigation", "hold"])
def test_releasing_frame_is_handed_to_next_decision_once(monkeypatch, invalidation):
    async def run():
        async with browser_page('<body style="background:black">') as page:
            form = await page.context.new_page()
            await form.set_content('<body style="background:blue">')
            runner = runner_for(page)
            runner.tabs.pages.append(form)
            captured, frames, released = [], [], []
            adaptive = wait.WaitPace.wait
            physical_capture = page.screenshot

            async def screenshot(**options):
                jpeg = await physical_capture(**options)
                captured.append(jpeg)
                return jpeg

            async def observe(self, capture):
                outcome = await adaptive(self, capture)
                assert outcome is not None
                released.append(outcome.data)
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
                    await page.evaluate("document.body.style.background='white'")
                    yield "wait\n"
                elif len(frames) == 2:
                    yield "progress Observed the update\n"
                else:
                    yield "done finished\n"

            monkeypatch.setattr(page, "screenshot", screenshot)
            monkeypatch.setattr(wait.WaitPace, "wait", observe)
            monkeypatch.setattr(Executor, "deltas", deltas)
            assert await runner.run("Observe the update") == "finished"
            assert len(frames) == 3 and len(released) == 1
            if invalidation is None:
                assert frames[1] == released[0]
                assert captured == [frames[0], released[0], frames[2]]
            elif invalidation in ("surface", "navigation"):
                with Image.open(io.BytesIO(frames[1])) as new_surface:
                    red, _, blue = new_surface.getpixel((20, 700))
                    assert blue > 220 and red < 30
            else:
                assert captured == [frames[0], released[0], frames[1], frames[2]]

    asyncio.run(run())


@pytest.mark.parametrize(
    "flag,desktop,style,listen,draft,listen_prefill",
    [
        (True, False, "line", False, False, False),
        (False, False, "line", False, False, False),
        (True, True, "line", False, False, False),
        (True, False, "tools", False, False, False),
        (True, False, "line", True, False, False),
        (True, False, "line", False, True, False),
        (True, False, "line", False, False, True),
    ],
)
def test_ineligible_modes_keep_original_prompt(
    monkeypatch, flag, desktop, style, listen, draft, listen_prefill
):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", flag)
    monkeypatch.setattr(executor, "DESKTOP", desktop)
    monkeypatch.setattr(executor, "STYLE", style)
    monkeypatch.setattr(executor, "LISTEN_AHEAD", listen)
    monkeypatch.setattr(executor, "LISTEN_PREFILL", listen_prefill)

    async def run():
        runner = runner_for(None)
        if draft:
            runner.drafted = asyncio.get_running_loop().create_future()

        async def step_text(*args):
            return "request"

        monkeypatch.setattr(Executor, "step_text", step_text)
        eligible = flag and not any(
            (desktop, style != "line", listen, draft, listen_prefill)
        )
        for model_name in ("local", "claude-sonnet", "deepseek-v4-flash"):
            runner.model = model_name
            upstream_prompt = model.ModelCalls.line_system_prompt(runner)
            prompt = (await runner.step_request("request", [], b"jpeg"))["messages"][0][
                "content"
            ]
            if eligible:
                assert prompt.count(executor.WAIT_INSTRUCTION) == 1
                assert f"{executor.WAIT_INSTRUCTION}\ndone ANSWER" in prompt
                assert (
                    prompt.replace(executor.WAIT_INSTRUCTION + "\n", "")
                    == upstream_prompt
                )
            else:
                assert prompt == upstream_prompt

    asyncio.run(run())


@pytest.mark.parametrize("flag", [True, False])
def test_event_driven_wait_turns_off_step_drafts(monkeypatch, flag):
    monkeypatch.setattr(executor, "EVENT_DRIVEN", flag)
    monkeypatch.setattr(browser, "DRAFT_STEPS", True)

    async def run():
        runner = runner_for(None)
        runner.base_url = "http://127.0.0.1:1/v1"
        async with httpx.AsyncClient() as client, runner.prefilling(client):
            assert (runner.prefill is None) == flag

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
            cap_at = pressure.index(wait.MAX_WAIT_PRESSURE)
            assert all(value == wait.MAX_WAIT_PRESSURE for value in pressure[cap_at:])

    asyncio.run(run())
