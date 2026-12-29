"""A reply without a valid command line does nothing and is asked for again, without telling the user before the last try."""

import asyncio
import io
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway import config
from gateway.executor import executor, model, requests
from gateway.executor.model import ModelCalls
from gateway.executor.requests import (
    LINE_MAX_TOKENS,
    REASONING_TOKENS,
    line_body,
    with_more_room,
    with_reasoning,
)
from PIL import Image
from test_executor_dialogue import line_executor

FAILED = "The model gave no usable step. Say it again, or choose another model."


END = "data: [DONE]\n\n"


def chunk(delta: dict, finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice]})}\n\n"


def reply(text: str, finish: str = "stop") -> str:
    return chunk({"content": text}, finish) + "data: [DONE]\n\n"


THOUGHT = chunk({"reasoning_content": "Send is at 53 187"}, "stop") + "data: [DONE]\n\n"
CALLED = (
    chunk({"tool_calls": [{"index": 0, "function": {"name": "key"}}]})
    + chunk(
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"key": "a"}'}}]},
        "tool_calls",
    )
    + "data: [DONE]\n\n"
)


def run_task(
    monkeypatch: pytest.MonkeyPatch,
    replies: list,
    ask=None,
    on_request=None,
    steps: int = 30,
) -> tuple[str | None, list[dict], list[dict], list[dict]]:
    """The answer, the bodies of the requests, the actions performed and the events of one task."""
    agent, _, _ = line_executor(monkeypatch, [], ask)
    monkeypatch.setattr(executor, "MAX_STEPS", steps)
    monkeypatch.setattr(agent, "deltas", ModelCalls.deltas.__get__(agent))
    agent.may_act.set()
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if on_request:
            on_request(agent, len(bodies))
        text = replies[len(bodies) - 1]
        return httpx.Response(200, text=text(bodies[-1]) if callable(text) else text)

    async def run() -> str | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            agent.http = client
            return await agent.run("Press the key")

    ended = asyncio.run(run())
    done = [call.args[0] for call in agent.execute.await_args_list]
    return ended, bodies, done, [call.args[0] for call in agent.emit.await_args_list]


def told(body: dict) -> str:
    return body["messages"][1]["content"][-1]["text"]


@pytest.mark.parametrize(
    "bad, reason",
    [
        (reply(""), "was empty"),
        (THOUGHT, "only thinking"),
        (reply("", "length"), "cut off"),
        (reply("I will press it.", "length"), "cut off"),
        (reply("Click 53 1", "length"), "cut off"),
        (chunk({"content": "Click 53 1"}), "broke off"),
        ("", "broke off"),
        (reply("I will press it."), '"I will press it."'),
        (reply("[CLICK] OK"), '"[CLICK] OK"'),
    ],
)
def test_three_bad_replies_in_a_row_are_asked_again_in_silence(
    monkeypatch: pytest.MonkeyPatch, bad: str, reason: str
) -> None:
    replies = [bad, bad, bad, reply("key a\n"), reply("done Finished\n")]
    ended, bodies, performed, events = run_task(monkeypatch, replies)
    assert ended == "Finished"
    assert [action["action"] for action in performed] == ["key"]
    assert all(reason in told(body) for body in bodies[1:4])
    assert reason not in told(bodies[0]) + told(bodies[4])
    assert [e["status"] for e in events if e["type"] == "done"] == ["completed"]
    assert not [e for e in events if e["type"] in ("error", "assistant_message")]


@pytest.mark.parametrize("text", ["Done", "Done. Both are sent.", "[ANSWER] Sent"])
def test_a_claim_to_be_done_before_any_action_is_asked_again(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    replies = [reply(text), reply("key a\n"), reply("done Finished\n")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies)
    assert ended == "Finished" and len(bodies) == 3
    assert [action["action"] for action in performed] == ["key"]


def test_done_without_an_answer_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [reply("key a\n"), reply("Done"), reply("done Open until 22:30")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies)
    assert ended == "Open until 22:30" and len(bodies) == 3 and len(performed) == 1


def test_the_user_hears_of_it_only_when_every_try_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended, bodies, performed, events = run_task(monkeypatch, [reply("Hm.")] * 9)
    assert ended is None and not performed
    assert len(bodies) == model.REPLIES_PER_STEP == 4
    assert [e for e in events if e["type"] == "done"] == [
        {"type": "done", "status": "failed", "reason": "no_command", "answer": FAILED}
    ]


@pytest.mark.parametrize("bad", ["", "Hm.", "[CLICK] OK"])
def test_an_action_before_a_bad_reply_is_not_done_again(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """The first step presses, the next replies are bad: the press is in what the model is told, and stays one press."""
    replies = [reply("key Control+Enter\n"), *[reply(bad)] * 3, reply("done Sent\n")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies)
    assert ended == "Sent" and len(performed) == 1
    for body in bodies[2:]:
        assert "key Control+Enter" in told(body)
    for body in bodies[2:4]:
        assert "do not repeat them" in told(body)


def test_a_command_before_the_bad_words_is_performed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = [reply("key a\nClick 53 187 Send"), reply("done Finished\n")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies)
    assert ended == "Finished" and len(bodies) == 2
    assert [action["action"] for action in performed] == ["key"]


@pytest.mark.parametrize(
    "bad, fault",
    [
        (reply(""), "empty"),
        (THOUGHT, "only thinking"),
        (reply("<think>secret</think>"), "only thinking"),
        (chunk({"reasoning_content": "secret"}, "length"), "cut off while thinking"),
        (reply("secret", "length"), "cut off"),
        (chunk({"content": "secret"}), "broke off"),
        (reply("[CLICK] secret"), "wrong format"),
        (reply("Click the secret button"), "wrong format"),
        (CALLED.replace("key", "secret"), "wrong format"),
        (reply("I see the secret."), "plain words"),
    ],
)
def test_the_log_that_voxt_keeps_names_the_kind_and_nothing_of_the_reply(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bad: str,
    fault: str,
) -> None:
    run_task(monkeypatch, [bad, bad, reply("done Finished")])
    lines = [r.getMessage() for r in caplog.records]
    kept = [line for line in lines if line.startswith(requests.LOG_PREFIX)]
    assert kept == [
        f"{requests.LOG_PREFIX}test gave no command ({fault}), reply {number} of 4"
        for number in (1, 2)
    ]


@pytest.mark.parametrize(
    "refused",
    [
        reply("", "refusal"),
        chunk({"refusal": "No secret."}) + reply(""),
        chunk({"refusal": "No secret."}) + reply("[CLICK] 200 500 Send"),
        chunk({"refusal": "No secret."}) + reply("", "length"),
        chunk({"refusal": "No secret."}) + reply("key x\n"),
        chunk({"content": "done Finished"}) + reply("", "refusal"),
    ],
    ids=[
        "finish reason",
        "delta",
        "delta with words",
        "delta cut off",
        "command after refusal",
        "buffered answer",
    ],
)
@pytest.mark.parametrize("before", [[], [""]], ids=["first", "after an empty reply"])
def test_a_refusal_ends_the_task_and_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refused: str,
    before: list[str],
) -> None:
    """The command that would follow must never run."""
    replies = [*map(reply, before), refused, reply("type hello\n"), reply("done Ok")]
    ended, bodies, performed, events = run_task(monkeypatch, replies)
    assert ended is None and not performed
    assert len(bodies) == len(before) + 1
    assert [e for e in events if e["type"] == "done"] == [
        {"type": "done", "status": "failed", "reason": "refused", "answer": FAILED}
    ]
    lines = [r.getMessage() for r in caplog.records]
    kept = [line for line in lines if line.startswith(requests.LOG_PREFIX)]
    assert "(refused)" in kept[-1] and "secret" not in "".join(kept)


def test_refusal_after_a_key_stops_the_remaining_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal after one key still pressed the buffered key and started another step."""
    stream = chunk({"content": "key a\nkey b"}) + reply("", "refusal")
    ended, bodies, performed, events = run_task(monkeypatch, [stream, reply("done Ok")])
    assert ended is None and len(bodies) == 1
    assert performed == [{"action": "key", "key": "a"}]
    assert [event["reason"] for event in events if event["type"] == "done"] == [
        "refused"
    ]


def picture(body: dict) -> str:
    return body["messages"][1]["content"][0]["image_url"]["url"]


def painted() -> bytes:
    screen = io.BytesIO()
    Image.new("RGB", (16, 10), "white").save(screen, "PNG")
    return screen.getvalue()


@pytest.mark.parametrize("bad", ["", "Hm.", "[CLICK] OK"])
def test_text_that_shows_late_is_seen_before_the_third_try(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """The text shows after two replies without a command: a model that is still told of no effect types it again."""

    def show(agent, count: int) -> None:
        if count == 3:
            agent.screenshot.return_value = painted()

    def look(body: dict) -> str:
        if "NO EFFECT" in told(body):
            return reply("append hello\n")
        else:
            return reply("done Typed\n")

    replies = [reply("append hello\n"), reply(bad), reply(bad), look, reply("done Ok")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies, on_request=show)
    assert "NO EFFECT" in told(bodies[1]) and "NO EFFECT" in told(bodies[2])
    assert picture(bodies[1]) == picture(bodies[2]) != picture(bodies[3])
    assert "NO EFFECT" not in told(bodies[3])
    assert ended == "Typed" and [a["action"] for a in performed] == ["append"]


def test_a_new_look_counts_neither_a_step_nor_an_idle_action_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    round_ = [reply("key a\n"), reply("Hm."), reply("Hm.")]
    replies = [*round_, *round_, reply("done Finished\n")]
    limits = []

    def limit(agent, count: int) -> None:
        limits.append(agent.screenshot.await_count)

    ended, bodies, performed, _ = run_task(
        monkeypatch, replies, on_request=limit, steps=3
    )
    assert ended == "Finished" and len(performed) == 2
    assert limits == [1, 2, 2, 3, 4, 4, 5]
    assert told(bodies[3]).count("NO EFFECT") == 1
    assert told(bodies[6]).count("NO EFFECT") == 2


@pytest.mark.parametrize("number", [1, 2, 3, 4])
@pytest.mark.parametrize("text", ["Hm.", "Click 53 187 Send"])
def test_stop_ends_the_tries_at_once(
    monkeypatch: pytest.MonkeyPatch, number: int, text: str
) -> None:
    def stop(agent, count: int) -> None:
        if count == number:
            agent.stopped.set()

    replies = [reply("Hm.")] * (number - 1) + [reply(text)] * 5
    ended, bodies, performed, events = run_task(monkeypatch, replies, on_request=stop)
    assert ended is None and len(bodies) == number and not performed
    assert not [e for e in events if e["type"] == "done"]


def test_a_question_in_plain_words_reaches_the_user_after_a_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask = AsyncMock(return_value="The first")
    replies = [reply("Which one?"), reply("question Which one?\n"), reply("done Ok\n")]
    ended, bodies, _, _ = run_task(monkeypatch, replies, ask)
    assert ended == "Ok" and "what you must ask them after question" in told(bodies[1])
    ask.assert_awaited_once_with("Which one?")


@pytest.mark.parametrize("fragment", ["", "click 500 5"])
def test_a_cut_off_reply_gets_more_room_and_less_thinking(
    monkeypatch: pytest.MonkeyPatch,
    fragment: str,
) -> None:
    replies = [reply(fragment, "length"), reply("key a\n"), reply("done Finished\n")]
    _, bodies, _, _ = run_task(monkeypatch, replies)
    limits = [body["max_tokens"] for body in bodies]
    assert limits == [LINE_MAX_TOKENS, 2 * LINE_MAX_TOKENS, LINE_MAX_TOKENS]


@pytest.mark.parametrize(
    "name, effort, asked",
    [
        ("kimi-k3.1", None, "low"),
        ("kimi-k3.1", "high", "low"),
        ("other", "medium", "low"),
        ("other", "minimal", "minimal"),
        ("other", None, None),
    ],
)
def test_more_room_lowers_only_an_effort_that_is_there(
    name: str, effort: str | None, asked: str | None
) -> None:
    body = {"model": name, "max_tokens": 6096}
    if effort:
        body["reasoning_effort"] = effort
    roomy = with_more_room(body)
    assert roomy.get("reasoning_effort") == asked
    assert roomy["max_tokens"] == 8192
    assert with_more_room({"model": "m", "max_completion_tokens": 9000}) == {
        "model": "m",
        "max_completion_tokens": 9000,
    }


@pytest.mark.parametrize("field", ["thinking", "reasoning"])
def test_more_room_adds_no_effort_next_to_another_switch(field: str) -> None:
    body = {"model": "kimi-k3.1", "max_tokens": 6096, field: {"type": "enabled"}}
    assert "reasoning_effort" not in with_more_room(body)


@pytest.mark.parametrize("effort", [None, "max"])
def test_long_thinking_does_not_use_up_every_try(
    monkeypatch: pytest.MonkeyPatch, effort: str | None
) -> None:
    """A stand-in for Kimi K3.1: 7000 tokens of thinking, 1500 at low effort, all within the limit of the request."""
    extra = {"reasoning_effort": effort} if effort else {}
    shape = config.RequestShape(extra_body=extra)
    monkeypatch.setattr(config, "request_shape", shape)
    agent, _, _ = line_executor(monkeypatch, [])
    agent.model = "kimi-k3.1"
    monkeypatch.setattr(agent, "deltas", ModelCalls.deltas.__get__(agent))
    agent.may_act.set()
    limits: list[int] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        limits.append(body["max_tokens"])
        thinks = 1500 if body.get("reasoning_effort") == "low" else 7000
        if thinks >= body["max_tokens"]:
            text = chunk({"reasoning_content": "hm"}, "length") + "data: [DONE]\n\n"
        else:
            text = reply("done Finished")
        return httpx.Response(200, text=text)

    async def run() -> str | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            agent.http = client
            return await agent.run("Open the report")

    assert asyncio.run(run()) == "Finished"
    assert limits == [6096, 8192]


def test_a_model_that_always_thinks_has_room_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "request_shape", None)
    url = "https://api.moonshot.ai/v1"
    body = with_reasoning(line_body("kimi-k3.1", "image", "text"), None, url)
    assert body["max_tokens"] == LINE_MAX_TOKENS + REASONING_TOKENS
    assert requests.MOST_TOKENS >= body["max_tokens"]


def ended_with(text: str, finish: str) -> str:
    return chunk({"content": text}) + chunk({"content": ""}, finish) + END


def send_call(text: str, arguments: str) -> str:
    call = {"index": 0, "function": {"name": "click", "arguments": arguments}}
    return chunk({"content": text, "tool_calls": [call]}, "tool_calls") + END


XML_SEND = "<function=click>\n<parameter=element>\nSend\n</parameter>\n</function>"


@pytest.mark.parametrize(
    "bad",
    [
        ended_with("[CLICK] 200 500 Send", "stop"),
        send_call("", '{"x": 200, "y": 500}'),
        send_call("", '{"x": 200, "width": 500}'),
        send_call("[TYPE] new draft", '{"x": 200, "y": 500}'),
        reply("[TYPE] new draft\n" + XML_SEND),
        reply("<tool_call>\n" + XML_SEND),
        reply("[TYPE] new draft\n[CLICK] 200 500 Send"),
        reply("[CLICK] 200 500 Send; [TYPE] new draft"),
        reply("[CLICK] 200 500 Send; [CLICK] 200 600 Delete"),
        reply("**click 200 500 Send**"),
        reply("Click 200 500 Send"),
    ],
)
def test_a_reply_in_another_form_is_never_performed(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    replies = [bad, bad, bad, reply("key a\n"), reply("done Finished\n")]
    ended, bodies, performed, _ = run_task(monkeypatch, replies)
    assert ended == "Finished" and len(bodies) == 5
    assert [action["action"] for action in performed] == ["key"]


@pytest.mark.parametrize(
    "kimi_reply, expected_actions",
    [
        pytest.param(
            'I\'ll check today\'s new emails.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|><|open|>argument key="action" type="string"<|sep|>click 200 500 First email<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>',
            [{"action": "click", "x": 200, "y": 500, "element": "First email"}],
            id="single-coordinate-click",
        ),
        pytest.param(
            '<|open|>think<|sep|>Switch to the Sum tab.<|close|>think<|sep|>Let me open it.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|><|open|>argument key="action" type="string"<|sep|>key a<|close|>argument<|sep|><|close|>call<|sep|><|open|>call tool="computer" index="2"<|sep|><|open|>argument key="action" type="string"<|sep|>key b<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>',
            [{"action": "key", "key": "a"}, {"action": "key", "key": "b"}],
            id="think-then-two-calls",
        ),
    ],
)
def test_kimi_tool_call_action_argument_is_performed(
    monkeypatch: pytest.MonkeyPatch,
    kimi_reply: str,
    expected_actions: list[dict[str, str | int]],
) -> None:
    """Complete line commands inside Kimi tool-call action arguments execute without retrying."""
    ended, bodies, performed, _ = run_task(
        monkeypatch, [reply(kimi_reply), reply("done Finished\n")]
    )
    assert ended == "Finished" and len(bodies) == 2
    assert performed == expected_actions


def test_kimi_tool_call_numbered_click_resolves_desktop_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A numbered click inside Kimi's action argument resolves against the listed controls."""
    kimi_reply = (
        'I need to read the sum.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
        '<|open|>argument key="action" type="string"<|sep|>click #1<|close|>argument<|sep|>'
        "<|close|>call<|sep|><|close|>tools<|sep|>"
    )

    def populate_controls(agent: executor.Executor, count: int) -> None:
        if count == 1:
            agent.page.mouse.size = (1280, 800)
            agent.table = [{"role": "tab", "name": "Sum", "rect": (100, 20, 200, 50)}]
        else:
            pass

    ended, bodies, performed, _ = run_task(
        monkeypatch,
        [reply(kimi_reply), reply("done Finished\n")],
        on_request=populate_controls,
    )
    assert ended == "Finished" and len(bodies) == 2
    assert len(performed) == 1
    assert performed[0]["action"] == "click"
    assert performed[0]["element"] == "Sum"


@pytest.mark.parametrize(
    "bad_kimi",
    [
        pytest.param(
            reply(
                'Let me switch tabs.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
                '<|open|>argument key="action" type="string"<|sep|>click<|close|>argument<|sep|>'
                '<|open|>argument key="coordinate" type="array"<|sep|>[123, 50]<|close|>argument<|sep|>'
                "<|close|>call<|sep|><|close|>tools<|sep|>"
            ),
            id="separate-coordinate-argument",
        ),
        pytest.param(
            reply(
                '<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
                '<|open|>argument key="action" type="string"<|sep|>key a<|close|>argument<|sep|>'
                "<|close|>call<|sep|><|close|>tools<|sep|>",
                "length",
            ),
            id="cut-off-at-token-limit",
        ),
        pytest.param(
            reply(
                '<|open|>think<|sep|><|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
                '<|open|>argument key="action" type="string"<|sep|>key a<|close|>argument<|sep|>'
                "<|close|>call<|sep|><|close|>tools<|sep|><|close|>think<|sep|>Still deciding."
            ),
            id="tool-markup-inside-thinking",
        ),
        pytest.param(
            reply(
                '<|open|>think<|sep|>For example:<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
                '<|open|>argument key="action" type="string"<|sep|>key x<|close|>argument<|sep|>'
                "<|close|>call<|sep|><|close|>tools<|sep|>"
            ),
            id="example-in-unfinished-thought",
        ),
        pytest.param(
            reply(
                '<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>'
                '<|open|>argument key="action" type="string"<|sep|>key a<|close|>argument<|sep|>'
                '<|open|>argument key="coordinate" type="array"<|sep|>[123'
                "<|close|>call<|sep|><|close|>tools<|sep|>"
            ),
            id="unclosed-second-argument",
        ),
    ],
)
def test_kimi_tool_call_with_unchecked_arguments_or_cutoff_is_not_performed(
    monkeypatch: pytest.MonkeyPatch, bad_kimi: str
) -> None:
    """Separate coordinate arguments, cut-off replies, and thinking blocks must never execute."""
    ended, bodies, performed, _ = run_task(
        monkeypatch, [bad_kimi, reply("key a\n"), reply("done Finished\n")]
    )
    assert ended == "Finished" and len(bodies) == 3
    assert performed == [{"action": "key", "key": "a"}]
