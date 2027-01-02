"""A step uses the finished reply its prefill drafted, against a mock model server."""

import asyncio
import itertools
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from gateway import config
from gateway.executor import browser, executor, prompts
from gateway.executor import requests as executor_requests
from gateway.executor import wait
from gateway.executor.checks import Unanswered
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.screen import ScreenSample
from gateway.executor.tabs import Tabs
from gateway.executor.task_speech import TaskSpeech
from patching import unfocused_page
from playwright.async_api import Error as PlaywrightError
from test_frame_prefill import jpeg

DONE = b"data: [DONE]\n\n"
FIRST = "click 10 10 field\n"


ERROR = b'data: {"error": {"message": "CUDA out of memory", "code": 500}}\n\n'


def chunk(text: str, finish: str | None = None) -> bytes:
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice]}, ensure_ascii=False)}\n\n".encode()


ENDS = {
    "done": [chunk("", "stop"), DONE],
    "compact": [
        chunk(" answer", "stop").replace(b"data: ", b"data:"),
        b"data:[DONE]\n\n",
    ],
    "length": [chunk("", "length"), DONE],
    "abort": [chunk("", "abort"), DONE],
    "content_filter": [chunk("", "content_filter"), DONE],
    "error": [ERROR, DONE],
    "late error": [chunk("", "stop"), ERROR, DONE],
    "compact error": [chunk("", "stop"), ERROR.replace(b"data: ", b"data:"), DONE],
    "compact malformed": [chunk("", "stop"), b'data:{"error":\n\n', DONE],
    "no marker": [chunk("", "stop")],
}


class Reply(httpx.AsyncByteStream):
    """Sends the text, then hangs, breaks, or ends in one of ENDS."""

    def __init__(self, text: str, end: str = "done") -> None:
        self.text, self.end, self.closed = text, end, False

    async def __aiter__(self):
        await asyncio.sleep(0.01)
        yield chunk(self.text)
        if self.end == "hang":
            await asyncio.Event().wait()
        elif self.end == "cut":
            raise httpx.ReadError("cut")
        elif self.end == "late cut":
            await asyncio.sleep(0.6)
            raise httpx.ReadError("cut")
        for data in ENDS[self.end]:
            yield data

    async def aclose(self) -> None:
        self.closed = True


class Run:
    """One executor task on a mock page; replies answer in order, and draft answers any prefill."""

    def __init__(
        self,
        replies: list,
        *,
        draft=None,
        moving: bool = False,
        tabs: int = 1,
        loads=None,
    ) -> None:
        self.bodies: list[dict] = []
        self.methods: list[str] = []
        self.streams: list[Reply] = []
        self.replies, self.draft, self.settling = replies, draft, False
        self.loads = iter(loads) if loads is not None else None
        self.load_checks = self.draft_posts = 0
        self.shades = itertools.count(10, 20) if moving else itertools.repeat(200)
        self.page = unfocused_page()
        self.page.is_closed = MagicMock(return_value=False)
        self.page.on = MagicMock()
        self.page.remove_listener = MagicMock()
        self.page.screenshot = AsyncMock(side_effect=self.screenshot)
        self.page.wait_for_load_state = AsyncMock()
        self.page.evaluate = AsyncMock(side_effect=self.evaluate)
        self.page.title = AsyncMock(return_value="Inbox")
        self.page.mouse.click = AsyncMock()
        self.page.keyboard.press = AsyncMock()
        self.confirm = AsyncMock(return_value=False)
        self.emit = AsyncMock()
        self.agent = Executor(
            "http://127.0.0.1:1/v1",
            "test",
            Tabs([self.page] * tabs),
            self.emit,
            self.confirm,
        )
        self.agent.may_act.set()
        self.real_settle, self.agent.settle = self.agent.settle, self.settle
        self.real_observe_settle, self.agent.observe_settle = (
            self.agent.observe_settle,
            self.observe_settle,
        )

    async def settle(self, *args) -> bytes | None:
        self.settling = True
        shot = await self.real_settle(*args)
        self.settling = False
        return shot

    async def observe_settle(self, *args, **kwargs) -> ScreenSample | None:
        self.settling = True
        shot = await self.real_observe_settle(*args, **kwargs)
        self.settling = False
        return shot

    async def screenshot(self, **kwargs) -> bytes:
        return jpeg(next(self.shades))

    async def evaluate(self, script: str, *args):
        if script.startswith("e=>e===document.activeElement"):
            return True
        reads_target = script.startswith(("([x,y])=>", "(enter)=>"))
        return ["", False, False] if reads_target else None

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.methods.append(request.method)
        if request.method == "GET":
            self.load_checks += 1
            if self.loads is not None:
                return httpx.Response(200, json={"loads": [next(self.loads)]})
            return httpx.Response(404)
        self.bodies.append(json.loads(request.content))
        is_draft = self.agent.prefill and self.agent.prefill.sent > self.draft_posts
        if is_draft:
            self.draft_posts += 1
        if self.draft is not None and is_draft:
            reply = self.draft
        else:
            reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply)
        self.streams.append(reply if isinstance(reply, Reply) else Reply(reply))
        return httpx.Response(200, stream=self.streams[-1])

    async def answer(self) -> str | None:
        transport = httpx.MockTransport(self.handle)
        async with httpx.AsyncClient(transport=transport) as client:
            self.agent.http = client
            answer = await asyncio.wait_for(self.agent.run("task"), 10)
            # Note (Jiaxin Deng): checked before the loop shuts down, which would close any stream the step left open.
            assert all(stream.closed for stream in self.streams)
            return answer

    @property
    def clicks(self) -> int:
        return self.page.mouse.click.await_count

    @property
    def actions(self) -> list[dict]:
        return self.events("action")

    def events(self, kind: str) -> list[dict]:
        events = [call.args[0] for call in self.emit.await_args_list]
        return [event for event in events if event["type"] == kind]


@pytest.fixture(autouse=True)
def flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(browser, "DRAFT_STEPS", True)


@pytest.mark.parametrize("event_driven", [False, True])
def test_same_request_uses_the_draft(
    monkeypatch: pytest.MonkeyPatch, event_driven: bool
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    run = Run(
        [FIRST, "done drafted"],
        loads=[
            {"num_running_reqs": 1},
            {"num_running_reqs": 0, "num_waiting_reqs": 0, "num_total_tokens": 0},
        ],
    )
    assert asyncio.run(run.answer()) == "drafted"
    assert [body["max_tokens"] for body in run.bodies] == [
        executor_requests.LINE_MAX_TOKENS,
        executor_requests.LINE_MAX_TOKENS,
    ]
    system = run.bodies[0]["messages"][0]
    assert system["content"].count(executor.WAIT_INSTRUCTION) == 1
    assert run.bodies[1]["messages"][0] == system
    assert [event["drafted"] for event in run.events("done")] == [True]
    assert run.load_checks == 2 and run.draft_posts == 1
    assert [event["action"]["action"] for event in run.actions] == ["click"]
    assert run.clicks == 1


@pytest.mark.parametrize("event_driven", [False, True])
@pytest.mark.parametrize("skipped", [False, True])
def test_draft_keeps_history_after_the_last_screen_action(
    monkeypatch: pytest.MonkeyPatch, event_driven: bool, skipped: bool
) -> None:
    """Dropping progress or a skipped click made the step send the same image twice."""
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    tail = "click 90 90 next\n" if skipped else "progress Checking the field\n"
    run = Run([FIRST + tail, "done fresh"], draft="done drafted")
    if skipped:
        run.agent.place = AsyncMock(side_effect=[(True, False), (False, False)])
    else:
        pass
    assert asyncio.run(run.answer()) == "drafted"
    assert run.clicks == 1
    assert len(run.bodies) == 2
    text = run.bodies[1]["messages"][-1]["content"][1]["text"]
    click, update = text.splitlines()[-2:]
    assert click.startswith("click 10 10 field   NO EFFECT:")
    assert update.startswith("SKIPPED:" if skipped else tail.strip())
    assert [event["drafted"] for event in run.events("done")] == [True]


@pytest.mark.parametrize("drafted", [False, True])
def test_compact_stream_keeps_the_last_answer_fragment(drafted: bool) -> None:
    """A missing space after the SSE colon dropped text or discarded a finished draft."""
    reply = Reply("done full", "compact")
    run = Run([FIRST, reply, "done fresh"] if drafted else [reply])
    assert asyncio.run(run.answer()) == "full answer"
    assert [event["drafted"] for event in run.events("done")] == [drafted]


@pytest.mark.parametrize("drafted", [False, True])
def test_unicode_separators_stay_in_the_answer(
    monkeypatch: pytest.MonkeyPatch, drafted: bool
) -> None:
    """A UTF-8 line separator split one JSON event and broke the step or discarded its draft."""
    text = "first\u2028second\u2029third\u0085last"
    data = chunk(text, "stop").replace(b"\n", b"\r\n")
    # Split inside a multibyte character and between CR and LF.
    cut = data.index(b"\xe2") + 1
    monkeypatch.setitem(ENDS, "unicode", [data[:cut], data[cut:-1], data[-1:], DONE])
    reply = Reply("done Heading\n", "unicode")
    run = Run([FIRST, reply, "done fresh"] if drafted else [reply])
    assert asyncio.run(run.answer()) == "Heading\n" + text
    assert [event["drafted"] for event in run.events("done")] == [drafted]


@pytest.mark.parametrize("drafted", [False, True])
def test_only_the_first_completion_can_act(
    monkeypatch: pytest.MonkeyPatch, drafted: bool
) -> None:
    """The executor used to click from an alternative completion before answering."""
    monkeypatch.setattr(
        config, "request_shape", config.RequestShape(extra_body={"n": 2})
    )
    choices = [
        {"index": 1, "delta": {"content": "click 80 80 other\n"}},
        {"index": 0, "delta": {"content": "done ready"}, "finish_reason": "stop"},
    ]
    event = f"data: {json.dumps({'choices': choices})}\n\n".encode()
    trailer = b'data: {"choices":[{"index":1,"finish_reason":"length"}]}\n\n'
    monkeypatch.setitem(ENDS, "alternatives", [event, trailer, DONE])
    reply = Reply("", "alternatives")
    run = Run([FIRST, reply, "done retried"] if drafted else [reply, "done retried"])
    answer = asyncio.run(run.answer())
    assert run.clicks == int(drafted)
    assert answer == "ready"
    assert run.bodies[-1]["n"] == 2
    assert [event["drafted"] for event in run.events("done")] == [drafted]


@pytest.mark.parametrize("text", ["click 10 10 field", "done partial"])
def test_live_stream_error_discards_the_last_line(text: str) -> None:
    """An error followed by [DONE] used to run the buffered line as a complete action."""
    run = Run([Reply(text, "error"), "done fresh"])
    assert asyncio.run(run.answer()) == "fresh"
    assert run.clicks == 0
    assert len(run.events("done")) == 1


@pytest.mark.parametrize("text", ["click 10 10 field", "done partial"])
@pytest.mark.parametrize("reason", ["abort", "content_filter"])
def test_rejected_live_reply_does_not_dispatch_its_last_line(
    text: str, reason: str
) -> None:
    """An aborted or filtered reply could click a control or claim success; only an aborted one is asked for again."""
    run = Run([Reply(text, reason), "done fresh"])
    if reason == "abort":
        assert asyncio.run(run.answer()) == "fresh"
    else:
        with pytest.raises(ValueError, match=reason):
            asyncio.run(run.answer())
    assert not run.clicks
    assert len(run.events("done")) == (reason == "abort")


@pytest.mark.parametrize("draft", ["", "<think>\nclick 90 90 example\n"])
def test_draft_without_an_action_is_asked_again(draft: str) -> None:
    """An example in an unfinished think block used to cause an extra click."""
    run = Run([FIRST, draft, "done fresh"])
    assert asyncio.run(run.answer()) == "fresh"
    assert run.clicks == 1
    drafted, again = (body["messages"][-1]["content"] for body in run.bodies[1:])
    assert again[0] == drafted[0]
    assert again[1]["text"].startswith(drafted[1]["text"] + "\nYour last reply ")
    assert again[1]["text"].endswith(prompts.NO_ACTION_NOTE)
    assert [event["drafted"] for event in run.events("done")] == [False]


def test_every_line_of_a_draft_runs_and_is_counted() -> None:
    run = Run([FIRST, "click 90 90 a\nclick 80 80 b\n", "done ok"])
    assert asyncio.run(run.answer()) == "ok"
    assert run.clicks == 3
    assert len(run.bodies) == 3
    assert [event["drafted"] for event in run.actions] == [False, True, True]


def test_drafted_wait_uses_adaptive_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", True)
    run = Run([FIRST, "wait\n", "done stale", "done fresh"])
    run.page.is_closed.return_value = False
    adaptive_wait = wait.WaitPace.wait
    released_frames: list[bytes] = []

    async def observe(self: wait.WaitPace, capture, **options) -> ScreenSample:
        run.shades = itertools.repeat(40)
        released = await adaptive_wait(self, capture, **options)
        assert released is not None
        released_frames.append(released.data)
        run.shades = itertools.repeat(80)
        return released

    monkeypatch.setattr(wait.WaitPace, "wait", observe)

    assert asyncio.run(run.answer()) == "fresh"
    assert run.clicks == 1
    assert len(run.bodies) == 4
    assert [event["action"]["action"] for event in run.actions] == ["click", "wait"]
    assert [event["drafted"] for event in run.actions] == [False, True]
    assert len(released_frames) == 1
    actual_image = run.bodies[-2]["messages"][1]["content"][0]["image_url"]["url"]
    assert actual_image == executor_requests.data_url(released_frames[0])
    refreshed_image = run.bodies[-1]["messages"][1]["content"][0]["image_url"]["url"]
    assert refreshed_image == executor_requests.data_url(jpeg(80))
    assert [event["drafted"] for event in run.events("done")] == [False]


@pytest.mark.parametrize("event_driven", [False, True])
def test_changed_frame_gets_a_fresh_reply(
    monkeypatch: pytest.MonkeyPatch, event_driven: bool
) -> None:
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    draft = Reply("done stale")
    run = Run([FIRST, "done fresh"], draft=draft, moving=True)
    assert asyncio.run(run.answer()) == "fresh"
    assert len(run.bodies) == 3
    assert run.draft_posts == 1 and draft in run.streams and draft.closed
    assert [event["drafted"] for event in run.events("done")] == [False]


@pytest.mark.parametrize(
    "case",
    [
        "done",
        "click",
        "empty",
        "wait",
        "held",
        "surface",
        "reload",
        "stopped",
        "unconfirmed",
        "plain",
        "failed",
        "uncertain",
    ],
)
def test_terminal_verification_at_the_action_limit(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setattr(executor, "MAX_STEPS", 2)
    monkeypatch.setattr(executor, "EVENT_DRIVEN", case == "done")
    if case == "plain":
        monkeypatch.setattr(browser, "DRAFT_STEPS", False)
    decisions = []
    decision = wait.WaitPace.decision

    def record_decision(self, *args, **kwargs):
        decisions.append(kwargs["remaining_steps"])
        return decision(self, *args, **kwargs)

    monkeypatch.setattr(wait.WaitPace, "decision", record_decision)

    async def check() -> None:
        received, release = asyncio.Event(), asyncio.Event()

        class HeldReply(Reply):
            async def __aiter__(self):
                received.set()
                await release.wait()
                async for data in super().__aiter__():
                    yield data

        terminal = {
            "done": "done finished\n",
            "click": "click 30 30 Send\n",
            "empty": "",
            "wait": "done unexpected\n",
            "held": HeldReply("done stale\n"),
            "surface": HeldReply("done stale\n"),
            "reload": HeldReply("done stale\n"),
            "stopped": HeldReply("done stale\n"),
            "unconfirmed": "done\n",
            "plain": "note 42\ndone finished\n",
            "failed": "done unexpected\n",
            "uncertain": "done unexpected\n",
        }[case]
        second = "click 20 20 next\n"
        draft_text = second
        if case == "plain":
            second += "note 41\n"
        else:
            pass
        if case == "wait":
            draft_text = "wait\n"
        elif case == "unconfirmed":
            draft_text += "done prior answer\n"
        elif case in ("failed", "uncertain"):
            draft_text += "click 40 40 broken\n"
        so_far = "Checked so far\n"
        run = Run(
            (
                [FIRST, second, terminal]
                if case == "plain"
                else [FIRST, terminal, so_far]
            ),
            draft=Reply(draft_text),
        )
        if case in ("failed", "uncertain"):
            error = (
                PlaywrightError("failed") if case == "failed" else Unanswered("unsure")
            )
            run.page.mouse.click.side_effect = [None, None, error]
        snap = run.agent.snap = AsyncMock(wraps=run.agent.snap)
        task = asyncio.create_task(run.answer())
        if case in ("held", "surface", "reload", "stopped"):
            await asyncio.wait_for(received.wait(), 5)
            if case == "held":
                run.agent.may_act.clear()
                run.agent.may_act.set()
            elif case == "surface":
                run.page.url = "https://example.com/other"
            elif case == "reload":
                event, navigated = run.page.on.call_args.args
                assert event == "framenavigated"
                navigated(run.page.main_frame)
            else:
                run.agent.stopped.set()
            release.set()
        answer = await task

        expected_actions = ["click", "wait" if case == "wait" else "click"]
        if case in ("failed", "uncertain"):
            expected_actions.append("click")
            assert run.actions[-1]["status"] == case
        assert [event["action"]["action"] for event in run.actions] == expected_actions
        assert run.clicks == expected_actions.count("click")
        assert decisions == ([1, 0] if case == "done" else [])
        if case == "plain":
            assert all("drafted" not in event for event in run.actions)
        else:
            assert [event["drafted"] for event in run.actions] == [False] + [True] * (
                len(run.actions) - 1
            )
        is_looked_at = case not in ("wait", "failed", "uncertain")
        is_summed_up = case not in ("done", "unconfirmed", "plain", "stopped")
        assert len(run.bodies) == 2 + is_looked_at + is_summed_up
        assert not run.confirm.await_count
        assert all(call.args[0].get("x") != 30 for call in snap.await_args_list)
        done = run.events("done")
        if case == "stopped":
            assert answer is None
            assert not done
            return
        assert len(done) == 1
        if case in ("done", "unconfirmed", "plain"):
            assert answer == ("prior answer" if case == "unconfirmed" else "finished")
            assert done[0]["status"] == "completed"
            if case == "plain":
                assert "drafted" not in done[0]
            else:
                assert done[0]["drafted"] is False
            if case == "unconfirmed":
                assert "NOT CONFIRMED YET" in json.dumps(run.bodies[-1])
        else:
            assert answer is None
            assert done[0]["status"] == "stuck"
            assert done[0]["partial_result"] == (
                "Checked so far" if is_looked_at else ""
            )

    asyncio.run(check())


@pytest.mark.parametrize(
    "draft",
    [
        503,
        Reply("click 90 90 bad\n", "cut"),
        Reply("done half", "no marker"),
        Reply("", "error"),
        Reply("click 90 90 ba", "error"),
        Reply("click 90 90 ba", "late error"),
        Reply("click 90 90 bad\n", "compact error"),
        Reply("click 90 90 bad\n", "compact malformed"),
        Reply("click 90 90 ba", "abort"),
        Reply("click 90 90 ba", "length"),
    ],
    ids=lambda draft: f"{draft.end}-{draft.text}" if isinstance(draft, Reply) else None,
)
def test_unfinished_draft_is_not_used(draft) -> None:
    run = Run([FIRST, "done fresh"], draft=draft)
    assert asyncio.run(run.answer()) == "fresh"
    assert len(run.bodies) >= 3
    assert run.clicks == 1


def test_enter_ends_a_drafted_step() -> None:
    run = Run([FIRST, "enter\nclick 90 90 z\n", "done ok"])
    assert asyncio.run(run.answer()) == "ok"
    run.page.keyboard.press.assert_awaited_once_with("Enter")
    assert run.clicks == 1


def test_drafted_payment_still_asks() -> None:
    run = Run([FIRST, "click 90 90 Pay now\n"])
    assert asyncio.run(run.answer()) is None
    assert run.confirm.await_args.args[0]["element"] == "Pay now"
    assert run.clicks == 1
    assert len(run.bodies) == 2


@pytest.mark.parametrize(
    ("words", "revised"),
    [("Saturday instead", True), ("The date is Saturday", False)],
)
def test_speech_during_settle_does_not_change_what_the_draft_saw(
    words: str, revised: bool
) -> None:
    async def check() -> None:
        run = Run([FIRST, "done Friday", f'retain ["{words}"]\ndone Saturday'])
        permission = run.agent.may_act
        # Note (Zihao Wang): the first transcript must reach the next request even if another pause would outlast the task.
        speech = permission.speech = TaskSpeech(pause_seconds=30.0)
        task = asyncio.create_task(run.answer())
        while not run.settling:
            assert not task.done()
            await asyncio.sleep(0.01)
        permission.user_speaks()
        speech.pending.append(words)
        speech.revised = revised
        permission.set()
        assert await task == "Saturday"
        assert run.clicks == 1 and len(run.bodies) == 3
        assert words not in str(run.bodies[1])
        assert words in str(run.bodies[2])

    asyncio.run(check())


@pytest.mark.parametrize(
    ("selection", "accepted"),
    [
        ('retain ["Saturday instead"]', True),
        ('retain "Saturday instead"', True),
        ('retain "is"', False),
        ('retain "Saturday', False),
        ('retain ["Saturday instead", "Sunday"]', False),
        ("retain 1", False),
        ('retain ["Saturday', False),
        ('retain ["is"]', False),
    ],
)
def test_draft_remembers_only_valid_selections(selection: str, accepted: bool) -> None:
    run = Run([f"<think>retain none</think>\n{selection}\n{FIRST}", "done ok"])
    run.agent.may_act.speech = TaskSpeech(
        pending=["Lunch is ready. The day is Saturday instead, do not submit."]
    )
    assert asyncio.run(run.answer()) == "ok"
    assert run.clicks == 1 and len(run.bodies) == 2
    prompt = str(run.bodies[-1])
    assert "The day is Saturday instead, do not submit." in prompt
    assert ("Lunch is ready" in prompt) != accepted
    # The user is told once the model has said which words it took.
    verdicts = [
        (event["accepted"], event["dismissed"])
        for (event,), _ in run.emit.await_args_list
        if event["type"] == "speech_verdict"
    ]
    correction = "The day is Saturday instead, do not submit."
    assert verdicts == ([([correction], ["Lunch is ready."])] if accepted else [])


def test_the_user_is_told_that_the_model_dismissed_their_words() -> None:
    run = Run([f"retain none\n{FIRST}", FIRST, "done ok"])
    run.agent.may_act.speech = TaskSpeech(pending=["Lunch is ready."])
    asyncio.run(run.answer())
    run.emit.assert_any_await(
        {
            "type": "speech_verdict",
            "accepted": [],
            "dismissed": ["Lunch is ready."],
        }
    )


def test_a_spoken_revision_outlasts_later_background_speech() -> None:
    speech = TaskSpeech(pending=["天气还挺好的。", "小助手，后面的日期改成周六。"])
    speech.observe()
    speech.remember('retain "改成周六"\nclick 500 500 Saturday')
    speech.pending.append("回头见。")
    speech.observe()
    speech.remember("retain none\nclick 500 500 Saturday")
    prompt = speech.observe()
    assert "小助手，后面的日期改成周六。" in prompt
    assert "天气" not in prompt and "回头见" not in prompt


@pytest.mark.parametrize(
    "selection",
    [
        'retain ["a pair"] total 0',
        'retain ["a pair"] total -1',
        'retain ["a pair"] total 2.5',
        'retain ["a pair"] total 2 extra',
        'retain ["unknown"] total 2',
        "retain [] total 2",
        "retain none total 2",
    ],
)
def test_an_invalid_total_cannot_extend_the_sequence(selection: str) -> None:
    speech = TaskSpeech(clicks=1, shown=["Just a pair."])
    speech.remember(selection)
    assert not speech.wrong_count({"action": "done"})


def test_a_total_survives_a_remark_but_not_a_new_target() -> None:
    speech = TaskSpeech(clicks=1, pending=["Just a pair."])
    speech.observe()
    speech.remember('retain ["a pair"] total 2')
    speech.pending.append("See you later.")
    speech.observe()
    speech.remember("retain none")
    assert speech.wrong_count({"action": "done"})
    speech.pending.append("Switch to the other folder.")
    speech.observe()
    speech.remember('retain ["other folder"]')
    assert not speech.wrong_count({"action": "done"})


def test_a_new_button_starts_a_new_sequence() -> None:
    speech = TaskSpeech(clicks=1, click_label="star", total=2)
    speech.record_click({"action": "click", "element": "Like"})
    assert not speech.wrong_count({"action": "done"})
    assert speech.clicks == 1


def test_hold_during_settle_keeps_the_draft_from_acting() -> None:
    async def check() -> None:
        run = Run([FIRST, "click 90 90 next\n", "done ok"])
        task = asyncio.create_task(run.answer())
        while not run.settling:
            await asyncio.sleep(0.01)
        run.agent.may_act.clear()
        await asyncio.sleep(1)
        assert len(run.bodies) == 2
        assert run.clicks == 1
        run.agent.may_act.set()
        assert await task == "ok"
        assert run.clicks == 2
        assert run.actions[1]["drafted"]

    asyncio.run(check())


def test_a_line_of_a_draft_runs_while_the_next_one_is_written() -> None:
    """A step that waited for the whole draft would hang here, as this one never ends."""

    async def check() -> None:
        run = Run([FIRST, Reply("click 90 90 next\nclick 80", "hang")])
        task = asyncio.create_task(run.answer())
        async with asyncio.timeout(5):
            while run.clicks < 2:
                await asyncio.sleep(0.01)
        assert len(run.bodies) == 2
        assert not run.streams[1].closed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert run.streams[1].closed

    asyncio.run(check())


def test_a_draft_that_breaks_after_its_first_line_does_not_repeat_it() -> None:
    """The line has been done by then, so another reply to the same screen would do it twice."""
    run = Run([FIRST, Reply("click 90 90 next\nclick 80", "late cut"), "done ok"])
    assert asyncio.run(run.answer()) == "ok"
    assert run.clicks == 2
    assert "next" in run.bodies[-1]["messages"][1]["content"][1]["text"]


def test_stop_during_settle_closes_the_draft() -> None:
    async def check() -> None:
        run = Run([FIRST, Reply("click 90 90 next\n", "hang")])
        task = asyncio.create_task(run.answer())
        while len(run.streams) < 2:
            await asyncio.sleep(0.01)
        assert not run.streams[1].closed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert run.streams[1].closed
        assert run.clicks == 1

    asyncio.run(check())


def test_title_change_after_the_claim_drops_the_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Run([FIRST, "done stale", "done fresh"], tabs=2)
    claim = FramePrefill.claim

    async def claimed(self, request: dict) -> bool:
        found = await claim(self, request)
        if len(run.bodies) == 2:
            assert found and self.replies
            run.page.title.return_value = "Sent"
        return found

    monkeypatch.setattr(FramePrefill, "claim", claimed)
    assert asyncio.run(run.answer()) == "fresh"
    text = [body["messages"][1]["content"][1]["text"] for body in run.bodies]
    assert "Inbox" in text[1] and "Sent" in text[2]


def test_no_draft_when_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(browser, "DRAFT_STEPS", False)
    run = Run([FIRST, "done ok"])
    assert asyncio.run(run.answer()) == "ok"
    assert len(run.bodies) == 2
    assert "drafted" not in run.actions[0]


@pytest.mark.parametrize("event_driven", [False, True])
@pytest.mark.parametrize(
    ("after_click", "is_loading", "drafted", "requests"),
    [
        ([90], False, True, 2),
        ([200], False, False, 2),
        ([90, 90, 60], False, False, 3),
        ([90, 80, 70, 60], False, False, 2),
        ([90], True, False, 2),
        ([90, 80, 70, 70], False, True, 2),
    ],
    ids=[
        "answered",
        "unchanged",
        "changes later",
        "keeps moving",
        "loading",
        "last preview",
    ],
)
def test_hosted_endpoint_gets_one_draft_of_a_still_page(
    monkeypatch: pytest.MonkeyPatch,
    event_driven: bool,
    after_click: list[int],
    is_loading: bool,
    drafted: bool,
    requests: int,
) -> None:
    """A hosted endpoint may charge for a draft that is thrown away, so a page that has not answered yet or still moves gets none."""
    monkeypatch.setattr(executor, "EVENT_DRIVEN", event_driven)
    run = Run([FIRST, "done drafted"], draft="done drafted" if drafted else "done old")
    if not drafted:
        run.replies[1] = "done fresh"
    else:
        pass
    # The last shade stays.
    shades = iter(after_click)
    last = 200

    async def screenshot(**kwargs: str | int) -> bytes:
        nonlocal last
        last = next(shades, last) if run.clicks else last
        return jpeg(last)

    run.page.screenshot.side_effect = screenshot
    run.agent.base_url = "https://example.org/v1"
    run.agent.tabs.is_loading = lambda: is_loading
    assert asyncio.run(run.answer()) == ("drafted" if drafted else "fresh")
    assert len(run.bodies) == requests
    assert [event["drafted"] for event in run.events("done")] == [drafted]
    assert run.draft_posts <= 1
    assert run.load_checks == 0
    assert "GET" not in run.methods
