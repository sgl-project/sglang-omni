"""What the acts of a task become in the calls to a client, with --client-screen."""

from __future__ import annotations

import asyncio

import pytest
from test_client_screen import Voxt, work


@pytest.mark.parametrize(
    "command,why",
    [
        ("click Shift 140 430 Send", "with a key held"),
        ("double #2", "double_click does not work"),
        ("drag #2 500 600", "drag does not work"),
        ("scroll 300", "scroll does not work"),
        ("hold d 3001", "1 to 3000 milliseconds"),
        ("hold d 0", "1 to 3000 milliseconds"),
    ],
)
def test_the_client_is_not_asked_for_what_it_cannot_do_yet(
    monkeypatch: pytest.MonkeyPatch, command: str, why: str
) -> None:
    voxt = Voxt()
    _, _, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == [] and "FAILED: " in asked[1] and why in asked[1]


@pytest.mark.parametrize(
    "command,act",
    [
        ("type hello there", {"action": "type", "text": "hello there"}),
        ('type_json "a\\nb "', {"action": "type", "text": "a\nb "}),
        ('append_json " more"', {"action": "type", "text": " more"}),
        ("enter", {"action": "key", "key": "Enter"}),
        ("key Command+l", {"action": "key", "key": "Command+l"}),
        ("hold ArrowRight+d 800", {"action": "key", "key": "ArrowRight+d", "ms": 800}),
    ],
)
def test_text_and_keys_go_to_the_window_of_the_look(
    monkeypatch: pytest.MonkeyPatch, command: str, act: dict
) -> None:
    voxt = Voxt({"result": "done", "change": "seen", "checked": "value"})
    asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == [{**act, "view": "v1"}]


@pytest.mark.parametrize(
    "command,act",
    [
        ("ask enter", {"action": "key", "key": "Enter"}),
        ("ask key Command+d", {"action": "key", "key": "Command+d"}),
        ("ask hold d 800", {"action": "key", "key": "d", "ms": 800}),
        (
            "ask click #6 Yes",
            {"action": "click", "control": 6, "element": "Yes"},
        ),
    ],
)
def test_the_models_mark_reaches_the_client(
    monkeypatch: pytest.MonkeyPatch, command: str, act: dict
) -> None:
    """A chat box sends on Return, and only the model knows: the client got the key without the mark and did not ask."""
    done = {"result": "done", "change": "seen"}
    voxt = Voxt(done, done)
    asyncio.run(work(monkeypatch, voxt, f"type hello\n{command}", "done ok"))
    assert voxt.acts == [
        {"action": "type", "text": "hello", "view": "v1"},
        {**act, "view": "v1", "ask": True},
    ]


def test_an_app_opens_from_any_window(monkeypatch: pytest.MonkeyPatch) -> None:
    voxt = Voxt({"result": "done"})
    # What comes after it was planned on another window.
    reply = "open TextEdit\ntype hello"
    _, events, _ = asyncio.run(work(monkeypatch, voxt, reply, "done ok"))
    assert voxt.acts == [{"action": "open_app", "name": "TextEdit"}]
    statuses = [event["status"] for event in events if event["type"] == "action"]
    assert statuses == ["succeeded"]


@pytest.mark.parametrize(
    "result,message",
    [
        ({"result": "done", "change": "none"}, "no change seen"),
        ({"result": "done"}, "nobody checked whether the screen changed"),
        ({"result": "done", "change": "seen"}, ""),
        ({"result": "unsure", "message": "It may be there."}, "It may be there."),
    ],
)
def test_the_event_says_what_the_client_said(
    monkeypatch: pytest.MonkeyPatch, result: dict, message: str
) -> None:
    run = work(monkeypatch, Voxt(result), "click #2", "done ok")
    _, events, _ = asyncio.run(run)
    assert [event["message"] for event in events if event["type"] == "action"] == [
        message
    ]


@pytest.mark.parametrize("first", ["click #1", "key Command+l"])
def test_one_reply_focuses_a_field_and_types_into_it(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """The client did not check whether the first act changed anything, which does not end the reply."""
    voxt = Voxt({"result": "done"}, {"result": "done", "change": "seen"})
    asyncio.run(work(monkeypatch, voxt, f"{first}\ntype hello", "done ok"))
    assert [act["view"] for act in voxt.acts] == ["v1", "v1"]
    assert voxt.acts[1] == {"action": "type", "text": "hello", "view": "v1"}


def test_text_that_may_be_there_is_looked_at_before_the_next_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt({"result": "unsure", "message": "The field does not say."})
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "type hello\nenter", "done ok"))
    assert len(voxt.acts) == 1 and voxt.looks == 2
    assert "UNSURE: The field does not say; check" in asked[1]


def test_a_key_that_the_user_allowed_cannot_be_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt({"result": "done", "confirmed": True})
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "enter", "done ok"))
    assert "cannot be undone" in asked[1]
