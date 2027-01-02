"""A desktop request as one conversation that keeps its earlier screenshots."""

from __future__ import annotations

import asyncio
import io
import json
import re
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser, model, prompts
from gateway.executor.executor import Executor
from gateway.executor.requests import data_url
from gateway.executor.screen import ScreenSample
from gateway.executor.tabs import Tabs
from gateway.executor.task_speech import TaskSpeech
from gateway.session.first_words import record_transcript
from patching import patch_all
from PIL import Image, ImageDraw

Box = tuple[int, int, int, int]
# What the screen shows after so many inputs and looks.
Draw = Callable[[int, int], bytes]


def picture(shade: int, marks: tuple[Box, ...] = ()) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (1280, 800), (shade, 90, 90))
    for box in marks:
        ImageDraw.Draw(image).rectangle(box, fill="white")
    image.save(buffer, "PNG")
    return buffer.getvalue()


class Screen:
    """A desktop without a list of controls."""

    url = "desktop://test"

    def __init__(self, draw: Draw) -> None:
        self.draw, self.inputs, self.looks = draw, [], 0
        self.mouse = AsyncMock()
        self.mouse.point = lambda x, y: (x, y)
        self.mouse.size = (1280, 800)
        self.keyboard = AsyncMock()

    async def screenshot(self, **_) -> bytes:
        self.looks += 1
        return self.draw(len(self.inputs), self.looks)

    def foreground(self) -> int:
        return 1

    async def title(self) -> str:
        return f"Window {len(self.inputs)}"

    async def elements(self) -> list[dict]:
        return []

    async def focused_label(self) -> str:
        return ""


class Play:
    """One request against a model that gives these replies, then done."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        replies: list[str],
        draw: Draw,
        model: str = "deepseek-test",
        prefill: object | None = None,
    ) -> None:
        for name, value in (("DESKTOP", True), ("MACOS", False), ("WINDOWS", False)):
            patch_all(monkeypatch, "executor", name, value)
        monkeypatch.setattr(browser, "SETTLE_S", 0)
        self.bodies: list[dict] = []
        self.note_bodies: list[dict] = []
        # What the model answers when asked for notes; the request fails when empty.
        self.notes: str | list[str] | None = "Total: 40"
        # How many of the first requests for notes get no notes, only thinking.
        self.only_thought = 0
        # How the first requests for notes fail.
        self.failures: list[httpx.Response] = []
        self.is_cut = False
        self.events: list[dict] = []
        self.page = Screen(draw)
        self.confirm = AsyncMock(return_value=True)
        self.replies = replies
        self.model = model
        self.prefill = prefill
        self.answer: str | None = None

    def start(self) -> Play:
        self.answer = asyncio.run(self.run())
        return self

    def reply(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if not body.get("stream"):
            self.note_bodies.append(body)
            if len(self.note_bodies) <= len(self.failures):
                return self.failures[len(self.note_bodies) - 1]
            else:
                pass
            has_notes = len(self.note_bodies) > self.only_thought
            content = self.notes if has_notes else None
            reason = "length" if self.is_cut else "stop"
            choice = {"message": {"content": content}, "finish_reason": reason}
            answer = {"choices": [choice]}
            return httpx.Response(200 if self.notes else 500, json=answer)
        self.bodies.append(body)
        count = len(self.bodies)
        text = self.replies[count - 1] if count <= len(self.replies) else "done ok"
        if text == "HTTP 400":
            return httpx.Response(400, request=request)
        else:
            pass
        chunk = {"choices": [{"delta": {"content": text}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    async def emit(self, event: dict) -> None:
        self.events.append(event)

    async def run(self) -> str | None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(self.reply)
        ) as client:
            self.runner = runner = Executor(
                "http://test/v1",
                self.model,
                Tabs([self.page]),
                self.emit,
                self.confirm,
                http=client,
                prefill=self.prefill,
            )

            async def execute(action: dict) -> None:
                if action["action"] == "wait":
                    await runner.wait_still()
                else:
                    self.page.inputs.append(action)

            runner.execute = execute
            runner.may_act.set()
            return await runner.run("Compare both records")

    def pictures(self) -> list[list[str]]:
        return [
            [
                part["image_url"]["url"]
                for message in body["messages"][1:]
                if message["role"] == "user"
                for part in message["content"]
                if part["type"] == "image_url"
            ]
            for body in self.bodies
        ]

    def newest_texts(self) -> list[str]:
        return [body["messages"][-1]["content"][-1]["text"] for body in self.bodies]


def test_each_request_is_the_last_one_and_more(monkeypatch) -> None:
    play = Play(
        monkeypatch,
        ["click 100 100 First", "click 200 200 Second", "done Both match."],
        lambda inputs, looks: picture(inputs * 60),
    ).start()
    assert play.answer == "Both match."
    assert [len(urls) for urls in play.pictures()] == [1, 2, 3]
    for before, after in zip(play.bodies, play.bodies[1:]):
        *shared, newest = before["messages"]
        kept = after["messages"][len(shared)]
        assert after["messages"][: len(shared)] == shared
        # Up to the part that was true only at that moment.
        assert kept["content"][0] == newest["content"][0]
        assert newest["content"][1]["text"].startswith(kept["content"][1]["text"])
    last = play.bodies[2]["messages"]
    assert last[2] == {"role": "assistant", "content": "click 100 100 First"}
    assert "click 100 100 First" in last[3]["content"][1]["text"]
    assert "Compare both records" not in json.dumps(last[2:])
    assert "Window 0" not in json.dumps(last) and "Window 2" in json.dumps(last[-1])
    assert not play.runner.turns


@pytest.mark.parametrize("screens", [0, 12])
def test_pause_during_capture_discards_the_old_document(
    monkeypatch: pytest.MonkeyPatch, screens: int
) -> None:
    """The same window can show another document before its screenshot arrives."""
    monkeypatch.setattr(Executor, "kept_screens", screens)

    def draw(inputs: int, looks: int) -> bytes:
        if not inputs:
            return picture(0)
        elif play.runner.may_act.resumed:
            return picture(180)
        play.runner.may_act.stand_still()
        play.runner.may_act.go_on(look_again=True)
        play.runner.may_act.set()
        return picture(90)

    play = Play(monkeypatch, ["click 640 400 Open", "done ok"], draw)
    play.start()
    first = data_url(picture(0))
    latest = data_url(picture(180))
    assert play.pictures() == [[first], [first, latest] if screens else [latest]]
    assert len(play.page.inputs) == 1


def test_current_speech_is_visible_but_not_saved_with_a_screen(monkeypatch) -> None:
    speech = '\nNew speech:\n"Use Saturday instead."'
    monkeypatch.setattr(Executor, "speech_context", speech)
    play = Play(
        monkeypatch,
        ["click 100 100 First", "done Both match."],
        lambda inputs, looks: picture(inputs * 60),
    ).start()
    assert len(play.bodies) == 2
    assert all(text.endswith(speech) for text in play.newest_texts())
    assert "Use Saturday instead." not in json.dumps(play.bodies[1]["messages"][:-1])


def test_a_kept_reply_says_which_control_its_number_meant(monkeypatch) -> None:
    async def elements(screen: Screen) -> list[dict]:
        names = ["Cancel", "Send"] if not screen.inputs else ["Undo", "Close"]
        return [
            {"role": "button", "name": name, "rect": (490, 490, 510, 510)}
            for name in names
        ]

    monkeypatch.setattr(Screen, "elements", elements)
    play = Play(
        monkeypatch, ["click #1", "done"], lambda inputs, looks: picture(inputs * 60)
    ).start()
    first, _, newest = play.bodies[1]["messages"][1:]
    assert first["content"][-1]["text"].endswith("Controls used:\n#1 button Cancel\n")
    assert "Send" not in json.dumps(first)
    assert "#1 button Undo" in json.dumps(newest)


def test_what_the_user_adds_changes_nothing_before_it(monkeypatch) -> None:
    def draw(inputs: int, looks: int) -> bytes:
        runner = play.runner
        if inputs == 1 and not runner.clarifications:
            runner.clarifications.append(("Anything to add?", "Only this year"))
        return picture(inputs * 60)

    play = Play(monkeypatch, ["click 1 1 A", "click 2 2 B", "done"], draw)
    play.start()
    texts = [
        message["content"][-1]["text"]
        for message in play.bodies[2]["messages"]
        if message["role"] == "user"
    ]
    assert ["Only this year" in text for text in texts] == [False, True, False]


class Early:
    """Takes the early requests of a settle and has no reply for the step."""

    frames_at_s = (0.0,)
    waits_for_still_page = drafts = False

    def __init__(self) -> None:
        self.warmed: list[dict] = []
        self.claimed: list[dict] = []

    def warm(self, body: dict) -> None:
        self.warmed.append(body)

    async def claim(self, body: dict) -> bool:
        self.claimed.append(body)
        return False

    def take(self, body: dict) -> None:
        return None

    def close(self) -> None:
        pass


def test_an_early_request_is_the_one_the_step_sends(monkeypatch) -> None:
    early = Early()
    play = Play(
        monkeypatch,
        ["click 1 1 A", "click 2 2 B", "done"],
        lambda inputs, looks: picture(inputs * 60),
        prefill=early,
    ).start()
    sent = [body["messages"] for body in play.bodies]
    assert [body["messages"] for body in early.claimed] == sent
    assert [body["messages"] for body in early.warmed] == sent[1:]


def test_the_older_half_of_the_screenshots_goes_at_once(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    play = Play(
        monkeypatch,
        [f"click {n} {n} Item {n}" for n in range(12)],
        lambda inputs, looks: picture(inputs * 20),
    ).start()
    counts = [len(urls) for urls in play.pictures()]
    assert counts == [1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5]
    # The newest ones stay, and so does what was done on the others.
    assert play.pictures()[-1][:-1] == [urls[-1] for urls in play.pictures()[8:12]]
    assert all(f"Item {n}" in json.dumps(play.bodies[-1]) for n in range(12))


def test_what_was_read_stays_when_a_screenshot_goes(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    play = Play(
        monkeypatch,
        [f"click {n} {n} Item {n}" for n in range(8)],
        lambda inputs, looks: picture(inputs * 20),
    )
    play.start()
    # Asked with the screenshots still there, and before the step that no longer has them.
    asked = json.dumps(play.note_bodies[0])
    assert asked.count("image_url") == 2 * 4
    counts = [len(urls) for urls in play.pictures()]
    assert counts == [1, 2, 3, 4, 5, 6, 7, 4, 5]
    uploads = [e["state"] for e in play.events if e["type"] == "screen_upload"]
    requests = len(play.bodies) + len(play.note_bodies)
    assert uploads.count("start") == uploads.count("end") == requests
    told = [json.dumps(body).count("Total: 40") for body in play.bodies]
    assert told == [0] * 7 + [1, 1]


def test_screenshots_stay_until_there_are_notes(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    play = Play(
        monkeypatch,
        [f"click {n} {n} Item {n}" for n in range(9)],
        lambda inputs, looks: picture(inputs * 20),
    )
    play.only_thought = 2
    play.start()
    counts = [len(urls) for urls in play.pictures()]
    cut = next(at for at in range(1, len(counts)) if counts[at] < counts[at - 1])
    told = [json.dumps(body).count("Total: 40") for body in play.bodies]
    assert told == [0] * cut + [1] * (len(told) - cut)
    first, *again = [body["max_tokens"] for body in play.note_bodies[:3]]
    assert again == [2 * first, 4 * first]


@pytest.mark.parametrize("notes", ["", None, ["Total: 40"]])
def test_without_any_notes_the_screenshots_have_a_limit(
    monkeypatch, caplog: pytest.LogCaptureFixture, notes: str | list[str] | None
) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    play = Play(
        monkeypatch,
        [f"click {n} {n} Item {n}" for n in range(10)],
        lambda inputs, looks: picture(inputs * 20),
    )
    play.notes = notes
    play.start()
    counts = [len(urls) for urls in play.pictures()]
    assert counts == [1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7]
    assert "Total: 40" not in json.dumps(play.bodies)
    assert "4 screenshots are gone without notes" in caplog.text


def test_notes_that_were_cut_off_are_asked_for_again(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    replies = [f"click {n} {n} Item {n}" for n in range(9)]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 20))
    play.is_cut = True
    play.start()
    assert "Total: 40" not in json.dumps(play.bodies)
    first, second, *_ = [body["max_tokens"] for body in play.note_bodies]
    assert second == 2 * first


@pytest.mark.parametrize(
    "failure,requests",
    [
        (httpx.Response(429), 4),
        (httpx.Response(503), 4),
        (httpx.Response(400), 1),
        (httpx.Response(200, text="<html>"), 1),
        (httpx.Response(200, json={"choices": []}), 1),
    ],
)
def test_only_a_failure_that_can_pass_is_asked_again(
    monkeypatch, failure: httpx.Response, requests: int
) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 12)
    monkeypatch.setattr(model, "LOST_REPLY_WAITS_S", (0, 0, 0))
    replies = [f"click {n} {n} Item {n}" for n in range(17)]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 12))
    play.failures = [failure] * 9
    play.start()
    assert len(play.note_bodies) == requests
    # Nothing was cut off, so more room would not help.
    assert len({body["max_tokens"] for body in play.note_bodies}) == 1


def test_notes_come_after_a_busy_server(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 6)
    monkeypatch.setattr(model, "LOST_REPLY_WAITS_S", (0, 0, 0))
    replies = [f"click {n} {n} Item {n}" for n in range(9)]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 20))
    play.failures = [httpx.Response(429)]
    play.start()
    assert len(play.note_bodies) == 2
    assert "Total: 40" in json.dumps(play.bodies[-1])


def test_a_note_is_prose_while_screenshots_are_kept(monkeypatch) -> None:
    replies = ["note the owner is Hugo\nclick 1 1 A", "note 42", "done ok"]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 60)).start()
    assert play.answer == "ok"
    assert [action["action"] for action in play.page.inputs] == ["click"]
    assert not play.runner.notes and "saved under Notes" not in json.dumps(play.bodies)


def test_the_partial_result_is_told_from_the_whole_conversation(monkeypatch) -> None:
    patch_all(monkeypatch, "executor", "MAX_STEPS", 2)
    replies = ["click 1 1 A", "click 2 2 B", "Both records say 40."]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 60)).start()
    system, *sent = play.bodies[-1]["messages"]
    assert "ran out of steps" in system["content"]
    assert "the screenshots;" in system["content"]
    assert [len(urls) for urls in play.pictures()] == [1, 2, 3]
    assert "Request: Compare both records" in sent[0]["content"][-1]["text"]
    assert "click 1 1 A" in json.dumps(sent) and "click 2 2 B" in json.dumps(sent[-1])
    assert "write click X Y NAME" not in play.newest_texts()[-1]
    done = [event for event in play.events if event["type"] == "done"]
    assert [event["partial_result"] for event in done] == ["Both records say 40."]


def test_notes_are_asked_for_on_no_other_screenshots(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 4)
    replies = [f"click {n} {n} Item {n}" for n in range(12)]
    play = Play(monkeypatch, replies, lambda i, n: picture(i * 20)).start()
    sent = [re.findall(r"data:image[^\"]+", json.dumps(b)) for b in play.note_bodies]
    assert len(sent) > 2 and all(len(urls) == 3 for urls in sent)
    assert len({url for urls in sent for url in urls}) == 3 * len(sent)


def test_a_model_that_always_thinks_gets_more_room_for_notes(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 2)
    room = {}
    for model in ("deepseek-test", "kimi-k3"):
        replies = [f"click {n} {n} Item {n}" for n in range(3)]
        play = Play(monkeypatch, replies, lambda i, n: picture(i * 20), model=model)
        play.start()
        room[model] = play.note_bodies[0]["max_tokens"]
    # Kimi needed up to 1900 tokens to think before it wrote its notes.
    assert room["kimi-k3"] - room["deepseek-test"] > 2 * 1900


def test_a_failed_request_leaves_no_screenshot_behind(monkeypatch) -> None:
    play = Play(
        monkeypatch,
        ["click 1 1 A", "click 2 2 B", "HTTP 400"],
        lambda inputs, looks: picture(inputs * 60),
    )
    with pytest.raises(httpx.HTTPStatusError) as failed:
        play.start()
    assert failed.value.request.content.count(b"image_url") == 2 * 3
    assert play.runner.lost_reply is None and not play.runner.turns


@pytest.mark.parametrize("model", ["kimi-k3", "deepseek-test"])
@pytest.mark.parametrize("failed_look", [2, 3])
def test_a_resumed_request_goes_on_with_its_screens_and_history(
    monkeypatch, model: str, failed_look: int
) -> None:
    """The model saw only the request again, not what was done or that it must not be repeated."""
    play = Play(
        monkeypatch,
        ["click 1 1 A", "click 2 2 B"][: failed_look - 1],
        lambda inputs, looks: picture(inputs * 60),
        model,
    )
    screenshot, failures = play.page.screenshot, [RuntimeError("no screen")]

    async def look(**options: object) -> bytes:
        if len(play.page.inputs) == failed_look - 1 and failures:
            raise failures.pop()
        else:
            return await screenshot(**options)

    play.page.screenshot = look
    first_run = Executor.run

    async def run(runner: Executor, task: str, **options: object) -> object:
        try:
            return await first_run(runner, task, **options)
        except RuntimeError:
            return await runner.resume()

    monkeypatch.setattr(Executor, "run", run)
    assert play.start().answer == "ok"
    assert len(play.page.inputs) == failed_look - 1
    before, after = play.bodies[-2:]
    assert after["messages"][: len(before["messages"]) - 1] == before["messages"][:-1]
    assert len(play.pictures()[-1]) == failed_look
    newest = play.newest_texts()[-1]
    assert play.page.inputs[-1]["element"] in newest and "do not repeat it" in newest


def test_a_request_resumed_in_its_first_step_tells_what_was_done(monkeypatch) -> None:
    play = Play(
        monkeypatch,
        ["click 1 1 A\n"],
        lambda inputs, looks: picture(inputs * 60),
        "kimi-k3",
    )
    run, deltas = Executor.run, Executor.deltas

    async def broken(runner: Executor, *arguments: object) -> AsyncIterator[str]:
        async for text in deltas(runner, *arguments):
            yield text
        if len(play.bodies) == 1:
            raise RuntimeError("malformed stream")
        else:
            pass

    async def run_twice(runner: Executor, task: str, **options: object) -> object:
        try:
            return await run(runner, task, **options)
        except RuntimeError:
            return await runner.resume()

    monkeypatch.setattr(Executor, "deltas", broken)
    monkeypatch.setattr(Executor, "run", run_twice)
    assert play.start().answer == "ok" and len(play.page.inputs) == 1
    newest = play.newest_texts()[-1]
    assert newest.startswith("Request: Compare both records")
    assert "\nclick 1 1 A\n" in newest and "do not repeat it" in newest


def test_notes_that_never_come_leave_nothing_behind(monkeypatch) -> None:
    monkeypatch.setattr(Executor, "kept_screens", 2)
    ended = []

    async def never(runner: Executor, older: list) -> str:
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(len(older))

    monkeypatch.setattr(Executor, "screen_notes", never)
    play = Play(
        monkeypatch,
        [f"click {n} {n} Item {n}" for n in range(4)],
        lambda inputs, looks: picture(inputs * 20),
    ).start()
    # Notes that take too long are not waited for, so there is a limit to the screenshots.
    assert ended == [2, 2] and play.runner.notes_request is None
    assert [len(urls) for urls in play.pictures()] == [1, 2, 3, 2, 3]


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3.8-27B", "gpt-6", "anthropic/claude-sonnet-5-5"]
)
def test_other_models_get_one_screenshot_as_before(monkeypatch, model: str) -> None:
    play = Play(
        monkeypatch, ["click 1 1 A"], lambda i, n: picture(i * 60), model=model
    ).start()
    assert [len(body["messages"]) for body in play.bodies] == [2, 2]
    assert play.newest_texts()[1].endswith(
        "Actions already done for what the user now says:\nclick 1 1 A"
    )


def test_every_line_to_replace_is_in_the_desktop_prompt() -> None:
    text = prompts.DESKTOP_RULES + prompts.DESKTOP_LINES
    assert all(text.count(usual) == 1 for usual in prompts.KEPT_SCREENS_LINES)


@pytest.mark.parametrize(
    "router,model,screens",
    [
        ("deepseek-v4.1-flash", "deepseek-v4.1-flash", [1, 2, 3]),
        ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B", [1, 1, 1]),
        ("deepseek-v4.1-flash", "Qwen/Qwen3.8-27B", [1, 1, 1]),
        ("Qwen/Qwen3.8-27B", "kimi-k3", [1, 2, 3]),
    ],
)
def test_voxt_gets_kept_screens_or_notes_but_not_both(
    router: str, model: str, screens: list[int]
) -> None:
    """The options are read on import, so in another process, with those that Voxt passes but --native-client, which needs macOS."""
    code = f"""
import json, sys
import pytest
from gateway import config
sys.path.insert(0, "tests")
options = ["--supervised", "--desktop", "--executor-notes"]
options += ["--executor-model", {router!r}, "--vision-model", {model!r}]
config.settings = config.from_command_line(options)
from test_kept_screens import Play, picture
with pytest.MonkeyPatch.context() as patches:
    replies = ["click 1 1 A", "open Notepad", "open Notepad", "done ok"]
    play = Play(patches, replies, lambda i, n: picture(i * 60), model={model!r}).start()
print(json.dumps([[len(urls) for urls in play.pictures()], play.bodies]))
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        check=True,
    )
    counts, bodies = json.loads(run.stdout.splitlines()[-1])
    assert counts[:3] == screens
    sent = json.dumps(bodies)
    has_notes = screens == [1, 1, 1]
    for part in ("\\nnote TEXT", "without a note is lost", "Notes:", "HELD ONCE"):
        assert (part in sent) == has_notes, part


def ticking(looks: int) -> tuple[Box, ...]:
    return ((1200 + looks % 4 * 14, 10, 1208 + looks % 4 * 14, 26),)


NEWS = (300, 500, 340, 516)


class SleepTime:
    """Time that passes only in a sleep, so that a slow machine gets as many looks as a fast one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now_s = 0.0
        clock = {**vars(time), "monotonic": lambda: self.now_s}
        monkeypatch.setattr(browser, "time", SimpleNamespace(**clock))
        loop = {**vars(asyncio), "sleep": self.sleep}
        monkeypatch.setattr(browser, "asyncio", SimpleNamespace(**loop))

    async def sleep(self, seconds: float) -> None:
        self.now_s += seconds
        await asyncio.sleep(0)


def watch(monkeypatch, news_at: int, news: Box = NEWS) -> Play:
    """Two waits in front of a clock that moves at every look, and something that comes with one of the looks."""
    SleepTime(monkeypatch)

    async def look(runner: Executor) -> ScreenSample:
        return ScreenSample(await runner.screenshot())

    monkeypatch.setattr(Executor, "until_still", look)
    return Play(
        monkeypatch,
        ["wait", "wait", "done It came."],
        lambda inputs, looks: picture(
            90, ticking(looks) + ((news,) if looks >= news_at else ())
        ),
    )


# The model has seen the third look when the second wait starts.
@pytest.mark.parametrize("news_at", [4, 6, 12])
@pytest.mark.parametrize("news", [NEWS, (1130, 10, 1160, 26)])
def test_a_second_wait_lasts_until_something_happens(
    monkeypatch, news_at: int, news: Box
) -> None:
    play = watch(monkeypatch, news_at, news).start()
    assert play.runner.quiet_waits == 0 and len(play.bodies) == 3
    assert play.page.looks > news_at


def test_news_away_from_a_known_clock_ends_a_wait_at_once(monkeypatch) -> None:
    play = watch(monkeypatch, news_at=12)
    monkeypatch.setattr(browser, "WATCH_REST_S", 10)
    play.start()
    assert play.runner.quiet_waits == 0 and play.page.looks <= 14


def test_a_clock_alone_does_not_end_a_wait(monkeypatch) -> None:
    play = watch(monkeypatch, news_at=10**6)
    play.start()
    assert browser.time.monotonic() >= browser.WATCH_S[1]
    assert play.runner.quiet_waits == 2


def test_a_wait_after_an_action_is_a_first_wait_again(monkeypatch) -> None:
    play = watch(monkeypatch, news_at=10**6)
    play.replies[1:1] = ["click 300 300 Next"]
    assert play.start().runner.quiet_waits == 1


def test_a_first_wait_that_the_screen_moved_on_in_was_not_quiet(monkeypatch) -> None:
    play = watch(monkeypatch, news_at=10**6)
    play.replies[1:2] = []
    play.page.draw = lambda inputs, looks: picture(90 if looks < 2 else 200)
    assert play.start().runner.quiet_waits == 0


class Uncompressed(ScreenSample):
    """A step's screen on a Mac: the bitmap itself, while every look after it is a JPEG."""

    @property
    def comparison_image(self) -> Image.Image:
        return Image.new("RGB", (1280, 800), "white")


@pytest.mark.parametrize("may_act, quiet_waits", [(True, 2), (False, 0)])
def test_a_watch_of_a_still_screen_is_quiet_unless_the_user_steps_in(
    monkeypatch, may_act: bool, quiet_waits: int
) -> None:
    play = watch(monkeypatch, news_at=10**6)
    play.page.draw = lambda inputs, looks: picture(90)

    async def second_wait() -> int:
        runner = Executor("", play.model, Tabs([play.page]), AsyncMock(), AsyncMock())
        runner.seen, runner.quiet_waits = Uncompressed(picture(90)), 1
        if may_act:
            runner.may_act.set()
        else:
            runner.may_act.clear()
        await runner.wait_still()
        return runner.quiet_waits

    assert asyncio.run(second_wait()) == quiet_waits


def test_words_of_the_user_end_a_wait(monkeypatch) -> None:
    play = watch(monkeypatch, news_at=10**6)
    draw = play.page.draw

    def speak(inputs: int, looks: int) -> bytes:
        if looks == 10:
            play.runner.clarifications.append(("Anything else?", "Skip it."))
        else:
            pass
        return draw(inputs, looks)

    play.page.draw = speak
    play.start()
    assert play.runner.quiet_waits == 0 and play.page.looks < 15


def test_a_correction_but_not_side_talk_ends_a_long_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A correction on a still screen used to wait out the full ten seconds."""
    clock = SleepTime(monkeypatch)
    speech = TaskSpeech()
    screen = picture(90)

    def speak(inputs: int, looks: int) -> bytes:
        if looks == 2:
            record_transcript(speech, "它怎么又点错了")
        elif looks == 10:
            record_transcript(speech, "改一下，只点赞前两条，第三条不要点。")
        else:
            pass
        return screen

    play = Play(monkeypatch, [], speak)
    runner = Executor("", play.model, Tabs([play.page]), AsyncMock(), AsyncMock())
    runner.seen, runner.quiet_waits = ScreenSample(screen), 2
    runner.may_act.speech = speech
    runner.may_act.set()
    asyncio.run(runner.wait_still())
    assert clock.now_s == 10 * browser.WATCH_POLL_S
    assert runner.quiet_waits == 0
