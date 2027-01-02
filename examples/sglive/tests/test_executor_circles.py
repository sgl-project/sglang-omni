"""A task that only repeats the same few steps is told so, and then ends."""

import asyncio
import io
import json
import threading
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor.actions import parse_action
from gateway.executor.executor import ASKED_TIMES, StepMetric
from gateway.executor.screen import (
    GOING_ROUND_NOTE,
    GOING_ROUND_PAUSE_S,
    KeptSample,
    RepeatedPath,
    ScreenSample,
)
from gateway.executor.task_speech import TaskSpeech
from patching import patch_all
from PIL import Image, ImageDraw
from test_executor_dialogue import line_executor

WRONG, BACK = "click 566 975 Search emoji", "click 484 988 WeChat"
PLACES = [("chat",), ("other",), ("chat", 3)]


def picture(app: str, rows: int = 0) -> bytes:
    image = Image.new("RGB", (1280, 800), "white" if app == "chat" else "navy")
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        draw.text((300, 60 + 30 * row), f"Row {row}", fill="black")
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses before another look, which take no time here."""
    taken, sleep = [], asyncio.sleep

    async def pause(seconds: float, *args: object) -> None:
        if seconds == GOING_ROUND_PAUSE_S:
            taken.append(seconds)
            seconds = 0
        await sleep(seconds, *args)

    monkeypatch.setattr(asyncio, "sleep", pause)
    return taken


def start(monkeypatch: pytest.MonkeyPatch, replies: list[str], *, grows: bool):
    """Every click switches between two windows. With grows, each round also adds a row."""
    agent, prompts, _ = line_executor(monkeypatch, [f"{line}\n" for line in replies])
    agent.may_act.set()

    async def screenshot(*_, **__) -> bytes:
        clicks = agent.execute.await_count
        return picture("other" if clicks % 2 else "chat", clicks // 2 if grows else 0)

    agent.screenshot = screenshot
    return agent, prompts


def test_going_round_between_two_windows_is_told_and_then_ends(
    monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    """Every click changed the screen, so one task did this 16 times, up to its last step."""
    agent, prompts = start(monkeypatch, [WRONG, BACK] * 13, grows=False)
    assert asyncio.run(agent.run("Send an emoji")) is None
    done = agent.emit.await_args.args[0]
    assert (done["status"], done["reason"]) == ("stuck", "going_round")
    assert agent.execute.await_count == 22
    told = [GOING_ROUND_NOTE in prompt for prompt in prompts]
    assert told == [False] * 5 + [True] * 17
    assert len(pauses) == 17
    assert f"{GOING_ROUND_NOTE}: {WRONG}; {BACK}." in prompts[5]


@pytest.mark.parametrize(
    "first, grows", [(WRONG, True), ("click 500 500 Refresh", False)]
)
def test_the_same_steps_go_on_while_they_bring_something_new(
    monkeypatch: pytest.MonkeyPatch, first: str, grows: bool
) -> None:
    """A row is added each time, or the page is loaded again to see whether something came."""
    agent, prompts = start(
        monkeypatch,
        [first, first if not grows else BACK] * 13 + ["done Ready"],
        grows=grows,
    )
    assert asyncio.run(agent.run("Go on until it is ready")) == "Ready"
    assert agent.execute.await_count == 26
    assert not any(GOING_ROUND_NOTE in prompt for prompt in prompts)


def test_the_number_of_equal_clicks_in_a_reply_does_not_make_it_new(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One model sent the same click one to nine times in each reply, and did 223 in one task."""
    replies = [
        "\n".join([line] * count) for count in range(1, 13) for line in (WRONG, BACK)
    ]
    agent, _ = start(monkeypatch, replies, grows=False)

    async def screenshot(*_, **__) -> bytes:
        last = str(agent.execute.await_args)
        return picture("other" if "Search emoji" in last else "chat")

    agent.screenshot = screenshot
    assert asyncio.run(agent.run("Send an emoji")) is None
    assert agent.emit.await_args.args[0]["reason"] == "going_round"


def test_progress_does_not_keep_a_loop_going(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [f"progress Trying again\n{line}" for line in (WRONG, BACK)] * 13
    agent, prompts = start(monkeypatch, replies, grows=False)
    assert asyncio.run(agent.run("Send an emoji")) is None
    assert agent.emit.await_args.args[0]["reason"] == "going_round"
    assert agent.execute.await_count == 22
    assert GOING_ROUND_NOTE in prompts[5]


@pytest.mark.parametrize(
    "look",
    [
        "{}\nwait",
        "{}|wait",
        "{}|wait.",
        "{}|wait 2",
        "{}|click 300 20 Refresh",
        "{}|key F5",
        "{}|key Command+R",
    ],
    ids=str,
)
def test_watching_two_windows_goes_on(
    monkeypatch: pytest.MonkeyPatch, look: str
) -> None:
    """A reply may come in either, so looking at both again is the task, with the wait in the same reply or in its own."""
    replies = [r for line in (WRONG, BACK) * 7 for r in look.format(line).split("|")]
    agent, prompts = start(monkeypatch, [*replies, "done Bob replied"], grows=False)

    async def screenshot(*_, **__) -> bytes:
        clicks = [
            call
            for call in agent.execute.await_args_list
            if "click" in str(call) and "Refresh" not in str(call)
        ]
        return picture("other" if len(clicks) % 2 else "chat")

    agent.screenshot = screenshot
    assert asyncio.run(agent.run("Tell me when Bob replies")) == "Bob replied"
    assert not any(GOING_ROUND_NOTE in prompt for prompt in prompts)


def test_a_spoken_correction_starts_the_count_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user may ask for the same steps once more."""
    agent, prompts = start(
        monkeypatch, [WRONG, BACK] * 12 + ["done Ready"], grows=False
    )
    speech = agent.may_act.speech = TaskSpeech()

    async def screenshot(*_, **__) -> bytes:
        clicks = agent.execute.await_count
        speech.corrections = ["Once more"] * (clicks // 4)
        return picture("other" if clicks % 2 else "chat")

    agent.screenshot = screenshot
    assert asyncio.run(agent.run("Send an emoji")) == "Ready"
    assert not any(GOING_ROUND_NOTE in prompt for prompt in prompts)


@pytest.mark.parametrize("count", [None, (28, 1)])
@pytest.mark.parametrize(
    "request_, later",
    [("Press the switch 28 times", []), ("Press the switch", ["按二十八次"])],
)
def test_requested_clicks_are_all_made(
    monkeypatch: pytest.MonkeyPatch,
    count: tuple[int, int] | None,
    request_: str,
    later: list[str],
) -> None:
    """Also when the router did not pass on the count."""
    switch = "click 500 500 Switch"
    agent, prompts = start(monkeypatch, [switch] * 28 + ["done Ready"], grows=False)
    agent.click_count = count
    agent.may_act.speech = TaskSpeech()
    agent.may_act.speech.corrections = later
    asyncio.run(agent.run(request_))
    assert agent.emit.await_args.args[0]["status"] == "completed"
    assert agent.execute.await_count == 28
    assert not any(GOING_ROUND_NOTE in prompt for prompt in prompts)


@pytest.mark.parametrize(
    "words, asked",
    [
        ("点 28 次翻转按钮", True),
        ("再来三遍", True),
        ("多点几下", True),
        ("click it twenty-eight times", True),
        ("do it 3 more times", True),
        ("点一下发送", False),
        ("三下午开会", False),
        ("把 1280 元填进去，10 点提醒我", False),
        ("open the New York Times", False),
        ("send it to 28 people at 10:20", False),
    ],
)
def test_what_asks_for_repeats(words: str, asked: bool) -> None:
    assert bool(ASKED_TIMES.search(words)) is asked


def test_a_new_screen_ends_the_count_although_the_click_is_old() -> None:
    path = RepeatedPath()
    chat, other, found = (ScreenSample(picture(*a)) for a in PLACES)
    counts = [path.arrive(chat, None, ())]
    for _ in range(3):
        counts.append(path.arrive(other, None, (WRONG,)))
        counts.append(path.arrive(chat, None, (BACK,)))
    assert counts == [0, 0, 0, 1, 2, 3, 4]
    assert path.arrive(found, None, (WRONG,)) == 0


def test_a_kept_screen_is_found_again_without_its_screenshot() -> None:
    """A native screenshot takes 8 MB with its decoded images."""

    class Native(ScreenSample):
        def to_keep(self) -> ScreenSample:
            return KeptSample(self)

    path = RepeatedPath()
    screens = [Native(picture(*place)) for place in PLACES]
    assert [path.find(screen, None) for screen in screens] == [1, 2, 3]
    assert [path.find(Native(picture(*place)), None) for place in PLACES] == [1, 2, 3]
    assert not any("data" in vars(screen) for _, screen, _ in path.screens)


def test_the_tools_style_is_told_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """This style reads the tool results, not the history."""
    bodies: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        key = "ArrowRight" if len(bodies) % 2 else "ArrowLeft"
        call = {
            "index": 0,
            "id": f"call-{len(bodies)}",
            "type": "function",
            "function": {
                "name": "key",
                "arguments": json.dumps({"key": key}),
            },
        }
        event = {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [call]},
                    "finish_reason": "tool_calls",
                }
            ]
        }
        return httpx.Response(
            200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
        )

    async def run() -> None:
        agent, _ = start(monkeypatch, [], grows=False)
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Send an emoji") is None
        assert agent.emit.await_args.args[0]["reason"] == "going_round"

    asyncio.run(run())
    told = [GOING_ROUND_NOTE in json.dumps(body["messages"]) for body in bodies]
    assert told.index(True) == 5


def test_a_new_look_after_bad_replies_keeps_the_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step is judged again on a new screenshot, which neither counts twice nor forgets the reminder."""
    replies = [WRONG, BACK] * 13
    replies[5:5] = ["Hm.", "Hm."]
    agent, prompts = start(monkeypatch, replies, grows=False)
    assert asyncio.run(agent.run("Send an emoji")) is None
    assert agent.emit.await_args.args[0]["reason"] == "going_round"
    assert agent.execute.await_count == 22
    told = [GOING_ROUND_NOTE in prompt for prompt in prompts]
    assert told == [False] * 5 + [True] * 19


def test_a_model_that_polls_without_a_wait_is_told_to_write_one_and_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Command+Tab between two windows for a reply looks the same as a wrong click and back."""
    switch = "key Command+Tab"
    replies = [switch] * 5 + [r for _ in range(8) for r in ("wait", switch)]
    agent, prompts = start(monkeypatch, [*replies, "done Bob replied"], grows=False)

    async def screenshot(*_, **__) -> bytes:
        switches = [c for c in agent.execute.await_args_list if "Tab" in str(c)]
        return picture("other" if len(switches) % 2 else "chat")

    agent.screenshot = screenshot
    assert asyncio.run(agent.run("Tell me when Bob replies")) == "Bob replied"
    told = [prompt for prompt in prompts if GOING_ROUND_NOTE in prompt]
    assert "write wait" in told[0]


def test_screens_are_compared_off_the_event_loop_and_few_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads, paths = set(), []

    class Path(RepeatedPath):
        def arrive(self, *args: object) -> int:
            threads.add(threading.current_thread())
            paths.append(self)
            return super().arrive(*args)

    patch_all(monkeypatch, "executor", "RepeatedPath", Path)
    replies = [f"click 500 {row} Row" for row in range(20, 40)]
    agent, _ = start(monkeypatch, [*replies, "done Ready"], grows=True)
    assert asyncio.run(agent.run("Go on")) == "Ready"
    assert threading.main_thread() not in threads
    assert len(paths[-1].screens) == 6


@pytest.mark.parametrize(
    "drafted, older, is_counted",
    [("key F5", [], False), (WRONG, [{"action": "wait"}], True)],
)
def test_a_drafted_first_action_counts_as_itself(
    monkeypatch: pytest.MonkeyPatch, drafted: str, older: list[dict], is_counted: bool
) -> None:
    """It ran before the request was sent, so it has no metric, and the last metric can be of an older wait."""
    agent, _ = start(monkeypatch, [drafted, "done Ready"], grows=False)
    agent.metrics = [StepMetric(0, 1.0, 1.0, None, None, old) for old in older]
    agent.snap = AsyncMock()
    came = []

    def arrive(self, screen, words, actions):
        came.append(actions)
        return 0

    monkeypatch.setattr(RepeatedPath, "arrive", arrive)

    async def run() -> str | None:
        agent.drafted = asyncio.get_running_loop().create_future()
        agent.drafted.set_result(parse_action(drafted))
        return await agent.run("Show the newest list")

    assert asyncio.run(run()) == "Ready"
    agent.execute.assert_not_awaited()
    assert came == [(), (drafted,) if is_counted else ()]
