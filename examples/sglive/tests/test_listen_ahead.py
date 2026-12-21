"""Listen ahead on a local page: drafting from partial transcripts, the commit, and the irreversible guard."""

import asyncio
import json
import os
import subprocess
import sys
import time
from array import array
from unittest.mock import patch

import anthropic
import httpx
import pytest
from gateway import executor, listen_ahead, server
from gateway.executor import Executor, Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

PAGE = """<input id=name placeholder=Name style="position:absolute;left:100px;top:100px;width:300px">
<button id=send style="position:absolute;left:100px;top:300px" onclick="document.title='sent'">Send</button>
<form method=post onsubmit="event.preventDefault();document.title='submitted'">
<input type=submit id=submit value=Submit style="position:absolute;left:100px;top:500px"></form>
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
        self.route = "look"
        self.approve = False
        self.chunk_times: list[float] = []
        self.calls = {"asr": 0, "router": 0, "verify": 0}
        self.router_texts: list[str] = []
        self.events: list[dict] = []
        self.asked: list[dict] = []
        with patch.object(server, "LISTEN_AHEAD", listen_ahead):
            self.gateway = server.Gateway()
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
        body = json.loads(request.content)
        if "tools" in body:
            self.calls["router"] += 1
            self.router_texts.append(body["messages"][-1]["content"])
            await asyncio.sleep(self.router_delay_s)
            content = f"<function={self.route}></function>"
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
            round((box["x"] + box["width"] / 2) / executor.VIEWPORT["width"] * 1000),
            round((box["y"] + box["height"] / 2) / executor.VIEWPORT["height"] * 1000),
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
        yield (script(text) if text.endswith("Previous actions:\nnone") else "done ok")

    async def main() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=executor.VIEWPORT)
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
        patch.object(executor, "SETTLE_S", 0),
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


def test_draft_is_performed_at_commit_without_the_router() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        await session.draft("fill the name with Alan")
        assert await session.clicks() == []
        session.router_delay_s = 30
        started = time.perf_counter()
        await session.say_final("fill the name with Alan Turing")
        assert time.perf_counter() - started < 5
        actions = session.of("action")
        assert actions[0].get("from_draft") is True
        assert (await session.clicks())[0] == "name"
        assert session.calls["verify"] == 0

    run(check, lambda text: state["line"])


@pytest.mark.parametrize("same", [True, False])
def test_held_draft_keeps_the_rest_of_the_speculative_step(same: bool) -> None:
    """The step's own first action is not repeated; a step that starts differently is dropped and planned again."""
    state: dict = {"requests": []}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["draft"] = f"click {x} {y} Name"
        state["step"] = state["draft"] if same else "scroll 200"
        await session.draft("fill the name")
        state["requests"].clear()
        with patch.object(server, "SPECULATE", True):
            await session.say_final("fill the name with Ada")
        assert await session.clicks() == ["name"]
        actions = session.of("action")
        kinds = [
            (event["action"]["action"], event.get("from_draft")) for event in actions
        ]
        assert kinds == [("click", True)] + ([("type", None)] if same else [])
        assert await session.page.input_value("#name") == ("Ada" if same else "")
        # The next request sees the draft's action as done, and there is no other first step.
        assert len(state["requests"]) == 2
        assert "click" in state["requests"][1].split("Previous actions:")[1]

    def script(text: str) -> str:
        state["requests"].append(text)
        if "with Ada" in text:
            return state["step"] + "\ntype Ada"
        return state["draft"]

    async def deltas(self, client, image: str, text: str):
        if text.endswith("Previous actions:\nnone"):
            yield script(text)
        else:
            state["requests"].append(text)
            yield "done ok"

    run(check, script, deltas=deltas)


def run_with_ada(check, state: dict) -> None:
    """The draft and the step both start by clicking the name field, and the step then types Ada."""

    async def deltas(self, client, image: str, text: str):
        first = "Previous actions:\nnone" in text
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
        with patch.object(server, "SPECULATE", True):
            await check(session)
        assert await session.clicks() == ["name"]
        assert await session.page.input_value("#name") == "Ada"
        assert not session.of("error")

    run(prepared, None, deltas=deltas)


def test_late_first_screenshot_does_not_call_the_draft_ineffective() -> None:
    """The speculative step may see the page only after the draft's click; that frame is no "before" picture."""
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

    class Prefill(executor.FramePrefill):
        closed = False

        def warm(self, body: dict) -> None:
            warmed_after_close.append(self.closed)

        def close(self) -> None:
            self.closed = True

    async def check(session: Session) -> None:
        with (
            patch.object(executor, "FramePrefill", Prefill),
            patch.object(executor, "PREFILL", True),
            patch.object(executor, "SETTLE_S", 0.3),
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


def test_refused_draft_leaves_the_speculative_step_in_place() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        await session.draft("fill the name")
        session.verdict = "no"
        with patch.object(server, "SPECULATE", True):
            await session.say_final("focus the name box")
        assert await session.clicks() == ["name"]
        assert not session.of("action")[0].get("from_draft")

    run(check, lambda text: state["line"])


@pytest.mark.parametrize(
    "target,line",
    [
        ("#send", "click {x} {y} Send"),
        ("#send", "enter"),
        ("#send", "key Enter"),
        ("#submit", "click {x} {y} Submit"),
    ],
)
def test_draft_never_performs_a_risky_action(target: str, line: str) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid(target)
        state["line"] = line.format(x=x, y=y)
        await session.page.focus(target)
        await session.draft("send it")
        await session.say_final("send it")
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert [
            entry for entry in await session.clicks() if entry in ("send", "submit")
        ] == []
        assert await session.page.title() == ""
        # The executor's own step still asks, and the declined confirmation stops it.
        assert len(session.asked) == 1 and session.of("declined")

    run(check, lambda text: state["line"])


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


def test_stop_word_in_a_partial_only_holds_the_task() -> None:
    async def check(session: Session) -> None:
        running = running_task(session)
        await session.gateway.listen_ahead.hear("等等", False)
        acting = asyncio.create_task(
            session.gateway.executor.allowed({"action": "scroll", "dy": 300}, None)
        )
        await asyncio.sleep(0.2)
        # No new action until the final transcript decides, and the task is still there to correct.
        assert not acting.done() and not running.done()
        assert not session.of("stopped")
        acting.cancel()

    run(check, lambda text: "done ok")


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


def test_typed_literal_keeps_its_punctuation() -> None:
    async def check(session: Session) -> None:
        await session.page.focus("#name")
        await session.draft("type 1.50")
        session.verdict = "no"
        await session.say_final("type 150")
        assert not any(event.get("from_draft") for event in session.of("action"))
        assert await session.page.input_value("#name") != "1.50"

    run(check, lambda text: "type 1.50" if "1.50" in text else "type 150")


def test_bad_partial_interval_is_ignored_when_the_flag_is_off() -> None:
    env = {k: v for k, v in os.environ.items() if k != "LISTEN_AHEAD"}
    env["PARTIAL_EVERY_S"] = "soon"
    result = subprocess.run(
        [sys.executable, "-c", "import gateway.listen_ahead"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


async def silent_chunks_to_commit(
    session: Session, pace_s: float = 0.4, before=None
) -> int:
    """Silence after the speech; how many 128 ms chunks pass before the utterance is committed (0 if it is not)."""
    for count in range(1, 9):
        if before:
            await before(count)
        session.chunk_times.append(time.perf_counter())
        await session.gateway.on_mic(QUIET)
        if session.of("speech_stopped"):
            return count
        await asyncio.sleep(pace_s)
    return 0


@pytest.mark.parametrize(
    "short,heard,target,expected",
    [
        (True, "Fill the name.", "#name", 3),
        (True, "Fill the name", "#name", 5),
        (True, "Send it.", "#send", 5),
        (False, "Fill the name.", "#name", 5),
    ],
    ids=["sentence-end-revocable", "no-sentence-end", "risky-draft", "flag-off"],
)
def test_short_silence_only_after_a_revocable_draft_at_sentence_end(
    short: bool, heard: str, target: str, expected: int
) -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid(target)
        state["line"] = f"click {x} {y} {target[1:]}"
        session.asr_text = heard
        with patch.object(listen_ahead, "SHORT_SILENCE", short):
            await speak(session, 12)
            await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
            # 2048-sample chunks: the first check at or past 0.3 s of silence is the third, at 384 ms.
            assert await silent_chunks_to_commit(session) == expected

    run(check, lambda text: state["line"])


def test_short_silence_off_keeps_the_normal_wait() -> None:
    async def check(session: Session) -> None:
        session.asr_text = "Fill the name."
        await speak(session, 12)
        assert await silent_chunks_to_commit(session) == 5

    run(check, lambda text: "done ok", listen_ahead=False)


def test_short_silence_rechecks_the_draft_before_committing() -> None:
    state: dict = {}

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.asr_text = "Fill the name."

        async def navigate(count: int) -> None:
            if count == 3:
                await session.page.evaluate("history.pushState(null, '', '#other')")

        with patch.object(listen_ahead, "SHORT_SILENCE", True):
            await speak(session, 12)
            await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
            assert await silent_chunks_to_commit(session, before=navigate) == 5

    run(check, lambda text: state["line"])


def test_early_commit_with_a_dropped_draft_waits_for_more_words() -> None:
    state: dict = {"calls": 0}
    real = Executor.is_risky

    async def changing(self, action: dict) -> bool:
        state["calls"] += 1
        if state["calls"] == 3:
            # Settled, rechecked at the early commit, then the page changes before the draft runs.
            await self.page.evaluate("history.pushState(null, '', '#other')")
        return await real(self, action)

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.asr_text = "Fill the name."
        with (
            patch.object(listen_ahead, "SHORT_SILENCE", True),
            patch.object(Executor, "is_risky", changing),
        ):
            await speak(session, 12)
            await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
            assert 0 < await silent_chunks_to_commit(session, pace_s=0.128) < 5
            # The gateway dates the end of speech 256 ms before the second silent chunk.
            speech_end = session.chunk_times[1] - 0.256
            await asyncio.sleep(max(0.0, speech_end + 0.5 - time.perf_counter()))
            assert session.of("draft_dropped")
            # The user goes on within the normal 0.6 s with words the router ignores; the truncated request must not act.
            session.asr_text, session.route = "um", "ignore"
            for _ in range(4):
                await session.gateway.on_mic(LOUD)
                await asyncio.sleep(0.128)
            await pause(session)
            await asyncio.sleep(1)
            assert session.of("ignored")
        assert session.of("draft_dropped")
        assert not session.of("action")

    run(check, lambda text: state["line"])


def test_bad_short_silence_value_is_ignored_when_the_flag_is_off() -> None:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LISTEN_AHEAD", "SHORT_SILENCE")
    }
    env["SHORT_SILENCE_S"] = "soon"
    result = subprocess.run(
        [sys.executable, "-c", "import gateway.listen_ahead"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_partials_come_every_second_by_default() -> None:
    # 0.6 s drafted 4.6 times a voice request against 3.4 at 1.0 s, with the same first action time.
    env = {k: v for k, v in os.environ.items() if k != "PARTIAL_EVERY_S"}
    env["LISTEN_AHEAD"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import gateway.listen_ahead as m; print(m.PARTIAL_EVERY_S)",
        ],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "1.0", result.stderr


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

        with patch.object(executor, "SETTLE_S", 0.4):
            with patch.object(Executor, "screenshot", timed):
                await session.say_final("fill the name")
        # NaN before the click: only the screenshots taken after it are timed.
        after = [ms for ms in state["steps"] if ms is not None and ms == ms]
        assert after and after[0] >= 380

    run(check, lambda text: "done ok" if "Already" in text else state["line"])


@pytest.mark.parametrize("problem", ["navigating", "busy"])
def test_early_check_never_breaks_or_blocks_the_microphone(problem: str) -> None:
    state: dict = {"slowest": 0.0}

    async def recheck(self, checker, draft) -> str:
        if state.get("settled"):
            if problem == "navigating":
                raise PlaywrightError("Execution context was destroyed")
            await asyncio.sleep(5)
        state["settled"] = True
        return ""

    async def check(session: Session) -> None:
        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.asr_text = "Fill the name."
        on_mic = session.gateway.on_mic

        async def timed(pcm: bytes) -> None:
            started = time.perf_counter()
            await on_mic(pcm)
            state["slowest"] = max(state["slowest"], time.perf_counter() - started)

        session.gateway.on_mic = timed
        with (
            patch.object(listen_ahead, "SHORT_SILENCE", True),
            patch.object(listen_ahead.ListenAhead, "recheck", recheck),
        ):
            await speak(session, 12)
            await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
            assert await silent_chunks_to_commit(session) == 5
        assert state["slowest"] < 1

    run(check, lambda text: state["line"])


def test_speech_during_the_last_check_stops_the_truncated_request() -> None:
    state: dict = {"calls": 0}
    real = Executor.is_risky

    async def check(session: Session) -> None:
        async def resuming(self, action: dict) -> bool:
            state["calls"] += 1
            risky = await real(self, action)
            if state["calls"] == 3:
                # The user goes on while the committed draft is being checked for the last time.
                session.asr_text, session.route = "um", "ignore"
                await session.gateway.on_mic(LOUD)
            return risky

        x, y = await session.grid("#name")
        state["line"] = f"click {x} {y} Name"
        session.asr_text = "Fill the name."
        with (
            patch.object(listen_ahead, "SHORT_SILENCE", True),
            patch.object(Executor, "is_risky", resuming),
        ):
            await speak(session, 12)
            await asyncio.wait_for(session.gateway.listen_ahead.job, 10)
            assert 0 < await silent_chunks_to_commit(session, pace_s=0.128) < 5
            await asyncio.sleep(0.3)
            assert session.of("draft_dropped")
            await pause(session)
            await asyncio.sleep(1)
        assert not session.of("action")
        # The dropped request is reported, never silently lost.
        assert "Fill the name." in [event["text"] for event in session.of("ignored")]

    run(check, lambda text: state["line"])
