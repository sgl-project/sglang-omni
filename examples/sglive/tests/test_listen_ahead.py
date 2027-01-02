"""Listen ahead on a local page: drafting from partial transcripts, the commit, and the irreversible guard."""

import asyncio
import io
import json
import os
import subprocess
import sys
import time
from array import array
from collections.abc import AsyncIterator
from itertools import groupby
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import anthropic
import httpx
import pytest
from gateway.bar.state import Bar
from gateway.executor import browser as executor_browser
from gateway.executor import executor, options, prefill, wait
from gateway.executor.executor import Executor
from gateway.executor.requests import LineImages, data_url
from gateway.executor.tabs import Tabs
from gateway.session import listen_ahead, routing
from gateway.session.gateway import Gateway
from patching import patched, patched_all
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

PAGE = """<input id=name placeholder=Name style="position:absolute;left:100px;top:100px;width:300px">
<button id=send style="position:absolute;left:100px;top:300px" onclick="document.title='sent'">Send</button>
<form method=post onsubmit="event.preventDefault();document.title='submitted'">
<input type=submit id=submit value=Submit style="position:absolute;left:100px;top:500px"></form>
<button id=spaced style="position:absolute;left:100px;top:600px">发 送</button>
<script>window.clicks=[];document.addEventListener('click',e=>window.clicks.push(e.target.id),true)</script>"""
LOUD = array("h", [2000] * 2048).tobytes()
QUIET = bytes(4096)


class Session:
    """A gateway on a real Chromium page with scripted ASR, router, verifier and executor replies."""

    def __init__(self, page, listen_ahead: bool) -> None:
        self.page = page
        self.asr_text = ""
        self.verdict = "yes"
        self.router_delay_s = 0.0
        self.approve = False
        self.calls = {"asr": 0, "router": 0, "verify": 0}
        self.router_texts: list[str] = []
        self.events: list[dict] = []
        self.asked: list[dict] = []
        with patched("session", "LISTEN_AHEAD", listen_ahead):
            self.gateway = Gateway()
        self.gateway.tabs = Tabs([page])
        self.gateway.broadcast = self.record
        self.gateway.ask_confirm = self.decline

    async def start(self) -> None:
        await self.gateway.http.aclose()
        self.gateway.http = httpx.AsyncClient(
            transport=httpx.MockTransport(self.respond)
        )

    async def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            self.calls["asr"] += 1
            return httpx.Response(200, json={"text": self.asr_text})
        if request.url.path.endswith("/loads"):
            return httpx.Response(200, json={"loads": [{"num_running_reqs": 1}]})
        body = json.loads(request.content)
        if "tools" in body:
            self.calls["router"] += 1
            self.router_texts.append(body["messages"][-1]["content"])
            await asyncio.sleep(self.router_delay_s)
            content = "<function=look></function>"
        else:
            self.calls["verify"] += 1
            content = self.verdict
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def record(self, event: dict) -> None:
        self.events.append(event)

    async def decline(self, action: dict) -> bool:
        self.asked.append(action)
        self.events.append({"type": "asked", "action": action})
        return self.approve

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]

    async def grid(self, selector: str) -> tuple[int, int]:
        box = await self.page.locator(selector).bounding_box()
        return (
            round((box["x"] + box["width"] / 2) / options.VIEWPORT["width"] * 1000),
            round((box["y"] + box["height"] / 2) / options.VIEWPORT["height"] * 1000),
        )

    async def draft(self, text: str) -> None:
        await self.gateway.listen_ahead.hear(text, False)
        await asyncio.wait_for(self.gateway.listen_ahead.job, 10)

    async def say_final(self, text: str) -> None:
        """The committed transcript of the utterance the drafts came from, as the end of speech hands it over."""
        final = asyncio.Event()
        final.set()
        self.gateway.pending = asyncio.create_task(
            self.gateway.handle_utterance(text, time.perf_counter(), final)
        )
        await asyncio.wait_for(self.gateway.pending, 10)

    async def type_request(self, text: str) -> None:
        self.gateway.start_text(text, time.perf_counter())
        await asyncio.wait_for(self.gateway.pending, 10)

    async def clicks(self) -> list[str]:
        return await self.page.evaluate("window.clicks")


def run(check, script, listen_ahead: bool = True, deltas=None) -> None:
    """script(request text) is the executor's reply to a first step; later steps answer done."""

    async def reply(self, client, image: str, text: str):
        yield (
            script(text)
            if text.endswith("Actions already done for what the user now says:\nnone")
            else "done ok"
        )

    async def main() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(PAGE)
            session = Session(page, listen_ahead)
            await session.start()
            try:
                await check(session)
            finally:
                await session.gateway.http.aclose()
                await browser.close()

    with (
        patch.object(Executor, "deltas", deltas or reply),
        patch.object(executor_browser, "SETTLE_S", 0),
    ):
        asyncio.run(main())


async def speak(session: Session, chunks: int) -> None:
    for _ in range(chunks):
        await session.gateway.on_mic(LOUD)
        await asyncio.sleep(0.03)


async def pause(session: Session) -> asyncio.Task:
    """Silence until the utterance is committed; returns the task handling it."""
    request = None
    for _ in range(6):
        await session.gateway.on_mic(QUIET)
        request = request or session.gateway.pending
        await asyncio.sleep(0.03)
    return request


def test_dictation_start_with_nonbreaking_space_does_not_draft() -> None:
    """A partial start command should not be planned as a browser action."""

    async def run() -> None:
        gateway = Gateway()
        try:
            planner = listen_ahead.ListenAhead(gateway)
            assert not planner.can_draft("Start dictation\u00a0please.")
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_flag_off_changes_nothing() -> None:
    async def check(session: Session) -> None:
        assert session.gateway.listen_ahead is None
        session.asr_text = "fill the name"
        await speak(session, 12)
        await asyncio.wait_for(await pause(session), 10)
        assert session.calls == {"asr": 1, "router": 1, "verify": 0}
        assert not session.of("draft")
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: "done ok", listen_ahead=False)


def test_partial_transcript_starts_a_draft() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.asr_text = "fill the name"
        await speak(session, 12)
        await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
        drafts = session.gateway.listen_ahead.drafts
        assert session.calls["asr"] >= 1
        assert drafts and drafts[0].text == "fill the name"
        assert drafts[0].action["action"] == "click"
        assert session.of("draft")
        # Drafting only plans: nothing reaches the page while the user is talking.
        assert await session.clicks() == []
        assert not session.of("action")

    run(check, lambda text: state["line"])


@pytest.mark.parametrize("end", ["continue", "final", "stop", "repeat", "dictating"])
def test_busy_planner_keeps_only_the_latest_partial(end: str) -> None:
    async def check(session: Session) -> None:
        listener = session.gateway.listen_ahead
        first = "fill the name"
        latest = "fill the name with Ada"
        await listener.hear(first, False)
        job = listener.job
        await asyncio.sleep(0)
        await listener.hear("fill the name with Al", False)
        await listener.hear(latest, False)
        if end == "stop":
            await listener.hear("stop", False)
            with pytest.raises(asyncio.CancelledError):
                await job
            assert not session.of("draft")
            return
        if end == "final":
            await listener.hear(latest, True)
        elif end == "dictating":
            session.gateway.dictating = True
        elif end == "repeat":
            await listener.hear(first, False)
        await asyncio.wait_for(job, 10)
        expected = [first, latest] if end == "continue" else [first]
        assert [event["text"] for event in session.of("draft")] == expected
        assert await session.clicks() == []
        assert not session.of("action")

    run(check, lambda text: "scroll 200")


def test_late_partial_cannot_start_a_draft_after_the_final_transcript() -> None:
    async def check(session: Session) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def transcribe(pcm, sample):
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
            return "click the name field"

        gateway = session.gateway
        gateway.transcribe = transcribe
        gateway.partials.feed([LOUD], listen_ahead.PARTIAL_EVERY_S)
        job = gateway.partials.job
        await asyncio.wait_for(started.wait(), 5)
        await gateway.listen_ahead.hear("scroll down", True)
        release.set()
        await asyncio.wait_for(job, 5)
        if gateway.listen_ahead.job:
            await asyncio.wait_for(gateway.listen_ahead.job, 5)
        assert not session.of("draft")

    run(check, lambda text: "scroll 200")


@pytest.mark.parametrize("queued", [True, False])
def test_draft_checks_a_direction_added_at_the_end(queued: bool) -> None:
    state = {}

    async def check(session: Session) -> None:
        await session.page.set_content(
            '<button id="left">Left</button><button id="right">Right</button>'
            "<script>window.clicks=[]; document.onclick=e=>clicks.push(e.target.id)</script>"
        )
        for name in ("left", "right"):
            x, y = await session.grid(f"#{name}")
            state[name] = f"click {x} {y} {name.title()}"
        session.verdict = "no"
        listener = session.gateway.listen_ahead
        await listener.hear("Click the button", False)
        if not queued:
            await asyncio.wait_for(listener.job, 10)
        await listener.hear("Click the button on", False)
        await asyncio.wait_for(listener.job, 10)
        assert len(session.of("draft")) == 2
        await session.say_final("Click the button on the right")
        assert await session.clicks() == ["right"]
        assert session.calls["verify"] == 1

    run(check, lambda text: state["right" if "on the right" in text else "left"])


@pytest.mark.parametrize("queued", [True, False])
def test_draft_is_performed_at_commit_without_the_router(queued: bool) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        if queued:
            await session.gateway.listen_ahead.hear("fill the name", False)
        else:
            await session.draft("fill the name")
        await session.draft("fill the name with Alan")
        assert await session.clicks() == []
        session.router_delay_s = 30
        started = time.perf_counter()
        await session.say_final("fill the name with Alan Turing")
        assert time.perf_counter() - started < 5
        actions = session.of("action")
        assert actions[0].get("from_draft") is True
        assert actions[0].get("status") == "succeeded"
        assert (await session.clicks())[0] == "name"
        assert session.calls["verify"] == (1 if queued else 0)

    run(check, lambda text: state["line"])


@pytest.mark.parametrize(
    "mode,limit,plan,expected_clicks",
    [
        ("speculate", 2, ["left", "right", "left"], ["left", "right"]),
        ("speculate", 1, ["right", "done"], ["left"]),
        ("fresh", 1, ["right"], ["left"]),
        ("fresh", 2, ["right", "left"], ["left", "right"]),
        ("replan", 1, ["interrupt", "right"], ["left"]),
        ("replan", 2, ["interrupt", "right", "left"], ["left", "right"]),
        (
            "replan",
            3,
            ["left", "progress", "interrupt", "right", "left"],
            ["left", "right"],
        ),
        ("discard", 1, ["right", "left"], ["right"]),
    ],
)
def test_a_draft_click_counts_as_the_first_step(
    mode: Literal["speculate", "fresh", "replan", "discard"],
    limit: int,
    plan: list[str],
    expected_clicks: list[str],
) -> None:
    """A fresh plan after a draft could click once more than the step limit."""
    replies: list[str] = []

    async def deltas(
        self: Executor,
        client: httpx.AsyncClient,
        image: str,
        text: str,
        system: str = "",
    ) -> AsyncIterator[str]:
        if system:
            assert "out of steps" in system
            yield "Purple is missing."
            return
        else:
            reply = replies.pop(0)
        if reply == "interrupt":
            await self.page.wait_for_function("window.clicks.length > 0")
            raise httpx.ReadError("Interrupted after the draft click")
        else:
            yield reply

    async def check(session: Session) -> None:
        await session.page.set_content(
            '<button id="left">Left</button><button id="right">Right</button>'
            "<script>window.clicks=[]; document.onclick=e=>clicks.push(e.target.id)</script>"
        )
        commands = {
            "done": "done Finished",
            "interrupt": "interrupt",
            "progress": "progress Looking for Purple.",
        }
        for name in ("left", "right"):
            x, y = await session.grid(f"#{name}")
            commands[name] = f"click {x} {y} {name.title()}"
        replies.extend(commands[name] for name in ["left", *plan])
        request = "Click Left and find Purple"
        await session.draft(request)
        if mode == "discard":
            await session.page.evaluate("history.pushState(null, '', '#other')")
        else:
            pass
        with (
            patch.object(executor, "MAX_STEPS", limit),
            patch.object(routing, "SPECULATE", mode in ("speculate", "replan")),
            patch.object(executor_browser, "DRAFT_STEPS", False),
        ):
            await session.say_final(request)

        assert await session.clicks() == expected_clicks
        assert session.of("action")[0].get("from_draft", False) == (mode != "discard")
        assert not replies
        bar = Bar()
        views = [bar.apply(event) for event in session.events]
        steps = [view.step.split(" · ")[0] for view in views if view.step]
        expected_steps = ["Step 1"] if limit == 1 else ["Step 1", f"Step {limit}"]
        assert [step for step, _ in groupby(steps)] == expected_steps
        assert session.of("phase")[-1]["phase"] == "verifying"
        if plan[-1] == "done":
            assert session.of("done")[0]["answer"] == "Finished"
        else:
            assert session.of("done")[0]["reason"] == "action_limit"
            assert session.of("done")[0]["partial_result"] == "Purple is missing."
            count = "1 step" if limit == 1 else f"{limit} steps"
            assert f"Stopped after {count}," in bar.view().notice

    run(check, None, deltas=deltas)


@pytest.mark.parametrize("speculate", [False, True], ids=["fresh", "replan"])
def test_repeat_review_after_a_draft_click(speculate: bool) -> None:
    """The first click of a plan after a draft was repeated without visual review."""
    replies = [
        "click 250 500 Red",
        "click 750 500 Blue",
        "click 750 500 Blue",
        "done Blue",
    ]
    reviews = []

    async def deltas(
        self: Executor, client: httpx.AsyncClient, image: LineImages, text: str
    ) -> AsyncIterator[str]:
        if self.drafted is not None:
            await self.page.wait_for_function("window.clicks.length > 0")
            raise httpx.ReadError("Interrupted after the draft click")
        elif isinstance(image, tuple):
            reviews.append(image)
        else:
            pass
        yield replies.pop(0)

    async def check(session: Session) -> None:
        await session.page.set_content(
            "<style>body{margin:0}button{width:50vw;height:100vh}</style>"
            "<button id=red>Red</button><button id=blue>Blue</button>"
            "<script>window.clicks=[];document.onclick=e=>{clicks.push(e.target.id);"
            "e.target.style.background=e.target.id}</script>"
        )
        request = "Click Red and Blue once each"
        await session.draft(request)
        with (
            patch.object(executor, "MAX_STEPS", 4),
            patch.object(executor, "REVIEW_REPEAT", True),
            patch.object(routing, "SPECULATE", speculate),
            patch.object(executor_browser, "DRAFT_STEPS", False),
        ):
            await session.say_final(request)

        assert session.of("action")[0].get("from_draft")
        assert await session.clicks() == ["red", "blue"]
        assert len(reviews) == 1
        assert session.of("done")[0]["answer"] == "Blue"

    run(check, None, deltas=deltas)


def test_ignore_after_a_draft_keeps_the_action_in_memory() -> None:
    """The draft may have clicked before the executor's first reply is ignore."""
    replies: list[str] = []

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        replies.extend([f"click {x} {y} Name", "ignore"])
        await session.draft("Click the name field")
        with patch.object(routing, "SPECULATE", False):
            await session.say_final("Click the name field")
        assert await session.clicks() == ["name"]
        assert session.of("ignored")
        assert session.gateway.memory.lines()[0] == 'User: "Click the name field"'
        assert "click" in session.gateway.memory.lines()[1]

    run(check, lambda text: replies.pop(0))


@pytest.mark.parametrize("same", [True, False])
def test_held_draft_keeps_the_rest_of_the_speculative_step(
    monkeypatch: pytest.MonkeyPatch, same: bool
) -> None:
    """An adopted click can wake a mixed WAIT without repeating or settling the click."""
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    state: dict = {"requests": []}
    released_images: list[str] = []
    request_images: list[str] = []
    anchors: list[bytes] = []
    successes = []
    settles = []
    settle_s = executor_browser.SETTLE_S

    async def check(session: Session) -> None:
        await session.page.evaluate("document.body.style.background = 'black'")
        x, y = await session.grid("#name")
        state["draft"] = f"click {x} {y} Name"
        state["step"] = state["draft"] if same else "scroll 200"
        await session.draft("fill the name")
        state["requests"].clear()
        request_images.clear()

        adaptive_wait = wait.WaitPace.wait
        action_succeeded = wait.WaitPace.action_succeeded
        settle = Executor.settle

        def succeeded(self, region=None, *, origin, surface):
            successes.append((region, origin, surface, time.monotonic()))
            return action_succeeded(self, region, origin=origin, surface=surface)

        async def settled(self, *args, **kwargs):
            settles.append(self)
            return await settle(self, *args, **kwargs)

        async def observe(self, capture, **options):
            assert self.action_pending
            assert self.action_region is None
            assert self.action_origin is None
            assert options["post_action_surface"] == (
                session.page,
                session.gateway.tabs.generation,
            )
            release_not_before = options["release_not_before"]
            assert successes[0][3] + settle_s <= release_not_before
            assert release_not_before <= time.monotonic() + settle_s

            async def change_after_anchor(deadline):
                if anchors:
                    assert time.monotonic() >= release_not_before
                sample = await capture(deadline)
                if not anchors:
                    assert sample is not None
                    anchors.append(sample.data)
                    await session.page.evaluate(
                        "document.body.style.background = 'white'"
                    )
                return sample

            released = await adaptive_wait(self, change_after_anchor, **options)
            assert released is not None
            released_images.append(data_url(released.data))
            await session.page.evaluate("document.body.style.background = 'blue'")
            return released

        monkeypatch.setattr(wait.WaitPace, "action_succeeded", succeeded)
        monkeypatch.setattr(wait.WaitPace, "wait", observe)
        monkeypatch.setattr(Executor, "settle", settled)
        with (
            patch.object(routing, "SPECULATE", True),
            patch.object(executor_browser, "SETTLE_S", settle_s),
        ):
            await session.say_final("fill the name with Ada")
        assert await session.clicks() == ["name"]
        actions = session.of("action")
        kinds = [
            (event["action"]["action"], event.get("from_draft")) for event in actions
        ]
        assert kinds == [("click", True)] + ([("wait", None)] if same else [])
        assert await session.page.input_value("#name") == ""
        assert len(successes) == 1
        assert successes[0][:3] == (
            None,
            None,
            (session.page, session.gateway.tabs.generation),
        )
        assert len(settles) == (0 if same else 1)
        assert len(anchors) == (1 if same else 0)
        assert len(state["requests"]) == 2
        assert (
            "click"
            in state["requests"][1].split(
                "Actions already done for what the user now says:"
            )[1]
        )
        if same:
            assert released_images == request_images[-1:]
            assert released_images[0] != data_url(anchors[0])
        else:
            assert released_images == []

    def script(text: str) -> str:
        state["requests"].append(text)
        if "with Ada" in text:
            return (
                state["step"] + "\nwait\n" if same else "scroll 200\ntype Ada\nwait\n"
            )
        return state["draft"]

    async def deltas(self, client, image: str, text: str):
        request_images.append(image)
        if text.endswith("Actions already done for what the user now says:\nnone"):
            yield script(text)
        else:
            state["requests"].append(text)
            yield "done ok\n"

    run(check, script, deltas=deltas)


def run_with_ada(check, state: dict) -> None:
    """The draft and the step both start by clicking the name field, and the step then types Ada."""

    async def deltas(self, client, image: str, text: str):
        first = "Actions already done for what the user now says:\nnone" in text
        if "with Ada" in text:
            state["requests"].append(text)
            if error := state.pop("fail", None):
                raise error
            if "Already done" in text and first:
                yield "type Ada"
                return
        yield state["draft"] + "\ntype Ada" if first else "done ok"

    async def prepared(session: Session) -> None:
        x, y = await session.grid("#name")
        state.update(draft=f"click {x} {y} Name", requests=[])
        await session.draft("fill the name")
        with patch.object(routing, "SPECULATE", True):
            await check(session)
        assert await session.clicks() == ["name"]
        assert await session.page.input_value("#name") == "Ada"
        assert not session.of("error")

    run(prepared, None, deltas=deltas)


def test_late_first_screenshot_does_not_call_the_draft_ineffective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The speculative step may see the page only after the draft's click; that frame is no "before" picture."""
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    state: dict = {}

    async def check(session: Session) -> None:
        screenshot = Executor.screenshot

        async def late(self):
            if self.drafted is not None and not self.drafted.done():
                await session.page.wait_for_function("window.clicks.length > 0")
            return await screenshot(self)

        execute = Executor.execute

        async def invisible(self, action: dict) -> None:
            await execute(self, action)
            await session.page.evaluate("document.activeElement.style.opacity = 0")

        with (
            patch.object(Executor, "screenshot", late),
            patch.object(Executor, "execute", invisible),
        ):
            await session.say_final("fill the name with Ada")
        assert "NO EFFECT" not in state["requests"][1]

    run_with_ada(check, state)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadError("dropped"),
        anthropic.APIConnectionError(request=httpx.Request("POST", "http://model")),
    ],
)
@pytest.mark.parametrize("fails_first", [True, False])
def test_failed_speculative_request_is_planned_again_after_the_draft(
    fails_first: bool, error: Exception
) -> None:
    """The rest of the request survives a dropped request, whether it drops before or after the draft's action."""
    state: dict = {"fail": error}

    async def check(session: Session) -> None:
        verify = session.gateway.listen_ahead.verify
        screenshot = Executor.screenshot

        async def slow(draft, text):
            if fails_first:
                await asyncio.sleep(0.6)
            return await verify(draft, text)

        async def late(self):
            if not fails_first and self.drafted is not None:
                await session.page.wait_for_function("window.clicks.length > 0")
            return await screenshot(self)

        session.gateway.listen_ahead.verify = slow
        with patch.object(Executor, "screenshot", late):
            await session.say_final("fill the name with Ada")
        assert len(state["requests"]) > 1 and "Already done" in state["requests"][1]

    run_with_ada(check, state)


def test_planning_again_does_not_warm_frames_for_the_failed_run() -> None:
    state: dict = {"fail": httpx.ReadError("dropped")}
    warmed_after_close: list[bool] = []

    class Prefill(prefill.FramePrefill):
        closed = False

        def warm(self, body: dict) -> None:
            warmed_after_close.append(self.closed)

        def close(self) -> None:
            self.closed = True

    async def check(session: Session) -> None:
        with (
            patched("executor", "FramePrefill", Prefill),
            patch.object(executor_browser, "DRAFT_STEPS", True),
            patch.object(executor_browser, "SETTLE_S", 0.3),
        ):
            await session.say_final("fill the name with Ada")
        assert len(state["requests"]) > 1 and True not in warmed_after_close

    run_with_ada(check, state)


def test_model_time_leaves_out_the_wait_for_the_draft() -> None:
    async def check(session: Session) -> None:
        verify = session.gateway.listen_ahead.verify

        async def slow(draft, text):
            await asyncio.sleep(0.6)
            return await verify(draft, text)

        session.gateway.listen_ahead.verify = slow
        await session.say_final("fill the name with Ada")
        assert session.of("action")[1]["model_ms"] < 300

    run_with_ada(check, {})


def test_refused_draft_leaves_the_speculative_step_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        session.verdict = "no"
        with patch.object(routing, "SPECULATE", True):
            await session.say_final("focus the name box")
        assert await session.clicks() == ["name"]
        assert not session.of("action")[0].get("from_draft")

    run(check, lambda text: state["line"])


@pytest.mark.parametrize(
    "target,line,pays",
    [
        ("#send", "click {x} {y} Send", False),
        ("#send", "enter", False),
        ("#send", "key Enter", False),
        ("#submit", "click {x} {y} Submit", False),
        ("#send", "click {x} {y} Pay now", True),
        ("#send", "key Enter", True),
        ("#spaced", "click {x} {y} 发送", False),
    ],
)
def test_draft_never_performs_a_risky_action(
    target: str, line: str, pays: bool
) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid(target)
        state["line"] = line.format(x=x, y=y)
        if pays:
            await session.page.locator(target).evaluate(
                "button => button.textContent = 'Pay now'"
            )
        await session.page.focus(target)
        await session.draft("send it")
        assert await session.clicks() == []
        await session.say_final("send it")
        assert not any(event.get("from_draft") for event in session.of("action"))
        if pays:
            assert await session.clicks() == []
            # The executor's own step still asks, and the declined confirmation stops it.
            assert len(session.asked) == 1 and session.of("declined")
        else:
            assert not session.asked

    run(check, lambda text: state["line"])


@pytest.mark.parametrize("line", ["click 156 375 July", "select 156 275 July"])
def test_draft_cannot_act_through_an_open_dropdown(line: str) -> None:
    """A drafted choice activated another control underneath the open month picker."""

    async def check(session: Session) -> None:
        await session.page.set_content(
            "<style>select,button{position:absolute;left:100px;width:200px;height:40px}</style>"
            '<select style="top:100px"><option>January<option>February<option>March<option>April<option>May<option>June<option>July</select>'
            '<select style="top:200px" onchange="document.title=value"><option>January<option>July</select>'
            '<button style="top:280px" onclick="document.title=1">Archive</button>'
        )
        await session.page.locator("select").first.click()
        await session.draft("choose July")
        await session.say_final("choose July")
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert await session.page.title() == ""

    run(check, lambda text: line)


def test_maxlength_only_enters_a_partial_code_once() -> None:
    """A failed draft is retried, so it must not fill a prefix before the real action."""

    async def check(session: Session) -> None:
        await session.page.focus("#name")
        await session.page.locator("#name").evaluate(
            """field => {
                field.maxLength = 1;
                window.changes = [];
                field.oninput = () => changes.push(field.value);
            }"""
        )
        await session.draft("type Ada")
        await session.say_final("type Ada")
        assert await session.page.evaluate("changes") == ["A"]
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert session.of("action")[0]["status"] == "failed"
        assert "1 of 3" in session.of("action")[0]["message"]

    run(check, lambda text: "type Ada")


def test_maxlength_also_blocks_a_drafted_replacement() -> None:
    async def check(session: Session) -> None:
        await session.page.fill("#name", "Li")
        await session.page.locator("#name").evaluate("field=>field.maxLength=2")
        await session.draft("type Ada")
        await session.say_final("type Ada")
        assert await session.page.input_value("#name") == "Li"
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert session.of("action")[0]["status"] == "failed"

    run(check, lambda text: "type Ada")


def test_final_that_differs_discards_the_draft() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        session.verdict = "no"
        await session.say_final("never mind, scroll down")
        actions = session.of("action")
        assert session.calls["verify"] == 1 and session.calls["router"] == 1
        assert not any(event.get("from_draft") for event in actions)
        assert actions[0]["action"]["action"] == "scroll"
        assert await session.clicks() == []

    def script(text: str) -> str:
        return "scroll 300" if "never mind" in text else state["line"]

    run(check, script)


def running_task(session: Session) -> asyncio.Task:
    gateway = session.gateway
    gateway.executor = Executor("", "", gateway.tabs, session.record, session.decline)
    gateway.executor.may_act.set()
    gateway.task = asyncio.create_task(asyncio.sleep(60))
    return gateway.task


def test_wait_then_correction_routes_the_whole_utterance() -> None:
    async def check(session: Session) -> None:
        running_task(session)
        await session.gateway.listen_ahead.hear("等等", False)
        await session.say_final("等等，改搜 vLLM。")
        assert "voice" not in [event["reason"] for event in session.of("stopped")]
        assert any("等等，改搜 vLLM。" in text for text in session.router_texts)
        assert session.of("task")[-1]["text"] == "等等，改搜 vLLM。"

    run(check, lambda text: "done ok")


def test_standalone_stop_word_still_stops_at_the_final() -> None:
    async def check(session: Session) -> None:
        running = running_task(session)
        await session.gateway.listen_ahead.hear("停", False)
        await asyncio.sleep(0)
        assert not running.done()
        await session.say_final("停。")
        assert running.cancelled()
        assert session.gateway.executor.stopped.is_set()
        assert [event["reason"] for event in session.of("stopped")] == ["voice"]

    run(check, lambda text: "done ok")


FORMS = {
    "post-button": "<form method=post><input id=q><button id=go>Continue</button></form>",
    "get-button": "<form><input id=q><button id=go>Continue</button></form>",
    "post-input": "<form method=post><input id=q><input type=submit id=go value=Continue></form>",
}


@pytest.mark.parametrize("form", FORMS)
def test_draft_never_presses_a_submit_control_of_any_form(form: str) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        await session.page.set_content(
            FORMS[form].replace(
                "<form",
                "<form onsubmit=\"event.preventDefault();document.title='submitted'\"",
            )
            + "<script>window.clicks=[];document.addEventListener('click',e=>window.clicks.push(e.target.id),true)</script>"
        )
        x, y = await session.grid("#go")
        state["lines"] = [f"click {x} {y} Continue"]
        await session.draft("continue")
        await session.say_final("continue")
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert await session.page.title() == ""

    # Only the draft plans the click; the executor's own step has nothing left to do.
    run(check, lambda text: state["lines"].pop() if state["lines"] else "done ok")


def test_draft_never_acts_after_a_confirmation() -> None:
    state: dict = {}
    calls = {"n": 0}
    real = Executor.is_risky

    async def flipping(self, action: dict) -> bool:
        # The target reads safe twice, then risky: the read after any check must not lead to a confirmed draft.
        calls["n"] += 1
        return calls["n"] > 2 or await real(self, action)

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.approve = True
        await session.draft("fill the name")
        with patch.object(Executor, "is_risky", flipping):
            await session.say_final("fill the name")
        kinds = [
            "draft" if event.get("from_draft") else event["type"]
            for event in session.events
            if event["type"] == "asked" or event.get("from_draft")
        ]
        assert "draft" not in kinds or kinds.index("draft") < (
            kinds.index("asked") if "asked" in kinds else len(kinds)
        )

    run(check, lambda text: state["line"])


@pytest.mark.parametrize("change", ["url", "element"])
def test_draft_is_dropped_when_the_page_changed(change: str) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        if change == "url":
            # The same document under another address looks identical.
            await session.page.evaluate("history.pushState(null, '', '#other')")
        else:
            await session.page.evaluate(
                "const e=document.getElementById('name');e.id='city';e.setAttribute('aria-label','City')"
            )
        await session.say_final("fill the name")
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: state["line"])


def test_typed_request_does_not_use_drafts_of_earlier_speech() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        await session.type_request("fill the name")
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: state["line"])


def test_new_task_forgets_drafts_of_the_last_utterance() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        gateway = session.gateway
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        session.verdict = "no"
        final = asyncio.Event()
        final.set()
        gateway.pending = asyncio.create_task(
            gateway.handle_utterance(
                "never mind, scroll down", time.perf_counter(), final
            )
        )
        await asyncio.wait_for(gateway.pending, 10)
        await session.say_final("fill the name")
        assert not any(event.get("from_draft") for event in session.of("action"))

    def script(text: str) -> str:
        return "scroll 300" if "never mind" in text else state["line"]

    run(check, script)


def test_draft_held_by_new_speech_never_runs() -> None:
    state: dict = {"calls": 0}
    real = Executor.is_risky

    async def interrupted(self, action: dict) -> bool:
        state["calls"] += 1
        if state["calls"] == 2:
            # While the draft is being performed new speech holds it; the new words come to nothing and are released.
            gateway = state["gateway"]
            await gateway.on_mic(LOUD)
            loop = asyncio.get_running_loop()
            loop.call_later(0.2, lambda: (gateway.speech.clear(), gateway.release()))
        return await real(self, action)

    async def check(session: Session) -> None:
        state["gateway"] = session.gateway
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        with patch.object(Executor, "is_risky", interrupted):
            await session.say_final("fill the name")
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: state["line"])


@pytest.mark.parametrize(
    "partial, final",
    [("1.50", "150"), ("150", "-150"), ("150", "150 %"), ("150", "150")],
)
def test_typed_literal_keeps_its_punctuation(partial: str, final: str) -> None:
    """A draft typed a positive amount when the final transcript added a minus sign."""

    async def check(session: Session) -> None:
        await session.page.focus("#name")
        await session.draft(f"type {partial}")
        await session.say_final(f"type {final}")
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert await session.page.input_value("#name") == final

    run(
        check,
        lambda text: f"type {final}" if f"type {final}" in text else f"type {partial}",
    )


@pytest.mark.parametrize(
    "partial, final, expected",
    [
        ("150", "-150", "-150"),
        ("150", "150", "150"),
        ("150", "-150 then continue", "-150"),
        ("15", "150", "150"),
        ("150", "150 000", "150 000"),
        ("150", "150 % then continue", "150 %"),
        ("150", "150 then continue", "150"),
        ("New", "New York", "New York"),
        ("-150", "-150 then continue", "-150"),
    ],
)
def test_selected_option_matches_the_final_request(
    partial: str, final: str, expected: str
) -> None:
    """A dropdown changed to the old amount after speech added a sign or another digit."""

    async def check(session: Session) -> None:
        await session.page.set_content(
            '<select style="width:100vw;height:100vh" onchange="document.title+=value">'
            "<option>Choose<option>15<option>150<option>-150<option>150 000"
            "<option>150 %<option>New<option>New York</select>"
        )
        await session.draft(f"select {partial[:-1]}")
        await session.draft(f"select {partial}")
        await session.say_final(f"select {final}")
        assert await session.page.title() == expected
        assert await session.page.input_value("select") == expected
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(
        check,
        lambda text: (
            f"select 500 500 {expected}"
            if f"select {final}" in text
            else f"select 500 500 {partial}"
        ),
    )


@pytest.mark.parametrize(
    "said,final",
    [
        ("Focus the name", "Focus the name after you send it"),
        ("Focus the name after", "Focus the name after you send it"),
        ("Focus the name", "Focus the name if it is empty"),
        ("点一下名字框", "点一下名字框之前告诉我"),
    ],
)
def test_condition_in_the_rest_of_the_sentence_asks_the_verifier(
    said: str, final: str
) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft(said[:-1])
        await session.draft(said)
        session.verdict = "no"
        await session.say_final(final)
        assert session.calls["verify"] == 1
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: state["line"])


@pytest.mark.parametrize(
    "text,revises",
    [
        ("open the piano page", False),
        ("search for Casino", False),
        ("点一下特别推荐", False),
        ("click Send, no, Help", True),
        ("点右边no", True),
        ("I cannot see it", True),
        ("点发送，别点", True),
    ],
)
def test_a_revision_is_a_whole_word(text: str, revises: bool) -> None:
    assert bool(listen_ahead.REVISION.search(text)) is revises


@pytest.mark.parametrize("target", ["input", "label", "span"])
@pytest.mark.parametrize("synced", [True, False])
def test_checkbox_uses_the_current_page(target: str, synced: bool) -> None:
    """A click planned before a setting synced turned it back on after it was off."""
    reply = ""

    async def check(session: Session) -> None:
        nonlocal reply
        label = (
            "<span role=button>Analytics</span>" if target == "span" else "Analytics"
        )
        await session.page.set_content(
            """<input id="analytics" type="checkbox" checked onchange="document.title='changed'">"""
            f'<label for="analytics">{label}</label>'
        )
        x, y = await session.grid(target)
        reply = f"click {x} {y} Analytics"
        await session.draft("turn off analytics")
        if synced:
            await session.page.locator("input").evaluate("box => box.checked = false")
            reply = "done off"
        await session.say_final("turn off analytics")
        assert not await session.page.is_checked("input")
        assert await session.page.title() == ("" if synced else "changed")
        assert not any(event.get("from_draft") for event in session.of("action"))

    run(check, lambda text: reply)


def test_draft_is_dropped_when_its_row_moved() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        await session.page.set_content(
            "<ul id=list>"
            + "".join(
                f"<li style='height:40px'><input type=checkbox id=''>{name}</li>"
                for name in ("Call mom", "Get milk", "Pay rent")
            )
            + "</ul>"
        )
        x, y = await session.grid("li:nth-child(2) input")
        state["line"] = f"click {x} {y} Get milk"
        await session.draft("tick get milk")
        await session.page.evaluate(
            "() => { const row = document.querySelector('li').cloneNode(true);"
            "row.lastChild.data = 'New row'; document.querySelector('ul').prepend(row); }"
        )
        with patch.object(listen_ahead, "looks_same", lambda *shots: True):
            await session.say_final("tick get milk")
        assert [event["why"] for event in session.of("draft_check")] == [
            "target changed"
        ]

    run(check, lambda text: state["line"])


def test_unreadable_page_leaves_the_request_to_the_executor() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")

        async def navigating(self, executor, action):
            raise PlaywrightError("Execution context was destroyed")

        with patch.object(listen_ahead.ListenAhead, "read_page", navigating):
            await session.say_final("fill the name")
        assert not session.of("error")
        assert await session.clicks() == ["name"]
        assert not session.of("action")[0].get("from_draft")

    run(check, lambda text: "done ok" if "Already" in text else state["line"])


def test_first_step_after_a_draft_click_waits_for_the_page() -> None:
    state: dict = {"steps": []}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        await session.page.evaluate(
            "() => document.addEventListener('click', () => { window.clicked = performance.now(); })"
        )
        screenshot = Executor.screenshot

        async def timed(self):
            state["steps"].append(
                await self.page.evaluate("performance.now() - window.clicked")
            )
            return await screenshot(self)

        # An early frame of --draft-steps comes before the page has settled.
        with (
            patch.object(executor_browser, "DRAFT_STEPS", False),
            patch.object(executor_browser, "SETTLE_S", 0.4),
            patch.object(Executor, "screenshot", timed),
        ):
            await session.say_final("fill the name")
        # NaN before the click: only the screenshots taken after it are timed.
        after = [ms for ms in state["steps"] if ms is not None and ms == ms]
        assert after and after[0] >= 380

    run(check, lambda text: "done ok" if "Already" in text else state["line"])


@pytest.mark.parametrize(
    ("model", "style", "expected"),
    [
        ("deepseek-chat", "line", "click 1050 620 Go"),
        ("deepseek-chat", "tools", "click 1050 620 Go"),
        ("Qwen/Qwen3.8-27B", "line", "click 820 775 Go"),
    ],
)
def test_speculative_mismatch_records_early_click_in_model_coordinates(
    model: str, style: str, expected: str
) -> None:
    """When step 0 differs from the draft click, history uses the model's coordinate space."""
    buf = io.BytesIO()
    Image.new("RGB", (1280, 800), (240, 240, 240)).save(buf, format="JPEG")
    shot = buf.getvalue()

    class StubPage:
        url = "https://example.com"
        viewport_size = {"width": 1280, "height": 800}

        async def wait_for_load_state(self, *args, **kwargs) -> None:
            return None

        async def screenshot(self, **kwargs) -> bytes:
            return shot

        async def title(self) -> str:
            return "Example"

        async def evaluate(self, *args, **kwargs):
            return None

    class StubTabs:
        page = StubPage()
        index = 0
        generation = 0
        dialogs = ()

        def follow(self) -> None:
            return None

        def dialog_note(self) -> str:
            return ""

        async def describe(self) -> str:
            return "1. Example"

        async def describe_for_executor(self, size: tuple[int, int]) -> str:
            return "1. Example"

    async def noop(*args, **kwargs) -> None:
        return None

    async def confirm(*args, **kwargs) -> bool:
        return True

    async def run_case() -> None:
        ex = Executor(
            tabs=StubTabs(),
            model=model,
            base_url="http://example.invalid",
            key_variable="",
            emit=noop,
            confirm=confirm,
        )
        ex.image_size = (1280, 800)
        done = (
            ex.from_pixels({"action": "click", "x": 1050, "y": 620, "element": "Go"})
            if ex.pixel_coordinates
            else {"action": "click", "x": 820, "y": 775, "element": "Go"}
        )
        ex.drafted = asyncio.get_running_loop().create_future()
        ex.drafted.set_result(done)

        seen_prompts: list[str] = []
        seen_outcomes: list[str] = []

        async def fake_deltas(self, client, image: str, text: str):
            seen_prompts.append(text)
            yield "scroll 200" if len(seen_prompts) == 1 else "done ok"

        async def fake_tools(self, client, task: str, outcome: str, image: str):
            seen_outcomes.append(outcome)
            if len(seen_outcomes) == 1:
                yield (
                    {"action": "scroll", "dy": 200},
                    {
                        "id": "c1",
                        "function": {"name": "scroll", "arguments": '{"dy": 200}'},
                    },
                )
            else:
                yield (
                    {"action": "done", "answer": "ok"},
                    {
                        "id": "c2",
                        "function": {"name": "done", "arguments": '{"answer": "ok"}'},
                    },
                )

        with (
            patched_all("executor", STYLE=style, NOTES=False),
            patch.object(Executor, "deltas", fake_deltas),
            patch.object(Executor, "ask_tools_model", fake_tools),
            patch.object(Executor, "settle", noop),
            patch.object(Executor, "laid_out", noop),
        ):
            await ex.run("click Go")

        assert done == {"action": "click", "x": 820, "y": 775, "element": "Go"}
        if style == "line":
            history = seen_prompts[1].split(
                "Actions already done for what the user now says:"
            )[1]
            assert expected in history
            if ex.pixel_coordinates:
                assert "click 820 775" not in history
        else:
            assert (
                seen_outcomes[1]
                == f"scroll 200   SKIPPED: {expected} was done first, look again"
            )

    asyncio.run(run_case())


@pytest.mark.parametrize(
    ("asked", "desktop", "macos", "style", "click_count", "on"),
    [
        (None, False, False, "line", False, True),
        (None, True, True, "line", False, True),
        (None, True, False, "line", False, False),
        (None, False, False, "tick", False, False),
        (None, False, False, "line", True, False),
        ("0", False, False, "line", False, False),
        ("1", False, False, "line", True, True),
    ],
)
def test_listen_ahead_is_on_where_the_launch_can_have_it(
    asked, desktop, macos, style, click_count, on
):
    assert (
        listen_ahead.listen_ahead_enabled(
            asked,
            desktop=desktop,
            macos=macos,
            style=style,
            click_count=click_count,
        )
        is on
    )


@pytest.mark.parametrize(("desktop", "style"), [(True, "line"), (False, "tick")])
def test_listen_ahead_asked_for_where_it_cannot_run_stops_the_start(desktop, style):
    with pytest.raises(RuntimeError):
        listen_ahead.listen_ahead_enabled(
            "1", desktop=desktop, macos=False, style=style, click_count=False
        )


def test_listen_flags_are_on_by_default():
    code = "from gateway.session import listen_ahead, speech; print(listen_ahead.LISTEN_AHEAD, speech.LISTEN_PREFILL)"
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("LISTEN_") and name != "EXPLICIT_CLICK_COUNT"
    }
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert shown.stdout.split() == ["True", "True"]
