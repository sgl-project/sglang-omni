"""What a model that stops too soon is told when it says done or aims at an earlier view, in a real page with scripted replies."""

import asyncio

import pytest
from gateway.executor import model
from gateway.executor.actions import is_command, parse_action
from gateway.model_profiles import ModelProfile
from test_executor_lines import run_script

STYLE = "<style>button{position:absolute;left:0;width:200px;height:40px}</style>"
OFFERS = f"""<!doctype html>{STYLE}<body><button style="top:0" aria-expanded=false>Details of A</button>
<button style="top:100px" onclick="document.body.innerHTML='<button style=top:200px>Pick a seat</button>'">Choose A</button>"""
FORM = f"""<!doctype html>{STYLE}<body><input aria-label=Name style="position:absolute;top:0;left:0;width:200px;height:40px">
<button style="top:100px" onclick="this.dataset.pressed=1">Save plan</button>"""


@pytest.fixture(autouse=True)
def listed(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = ModelProfile(page_controls=True)
    monkeypatch.setattr(model, "model_profile", lambda _: profile)


def test_a_click_on_a_control_of_an_earlier_view_is_not_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "Details of A is not on the page now, it was on an earlier" in texts[2]
        assert 'everything: "Details of A" on an earlier view. Doubt' in texts[3]

    lines = ["click 78 150 Choose A", "click 500 800 Details of A", "done", "done"]
    run_script(monkeypatch, lines, check, OFFERS)


def test_a_click_on_the_title_of_another_tab_switches_to_it() -> None:
    class Tabs:
        pages, index = [None, None], 0

        async def titles(self) -> list[str]:
            return ["Report", "Receipts"]

    calls = model.ModelCalls()
    calls.tabs = Tabs()
    click = {"action": "click", "x": 450, "y": 28, "element": 'tab "Receipts"'}
    assert asyncio.run(calls.tab_titled(click)) == 2
    calls.names = {"receipts": (450, 28)}
    assert asyncio.run(calls.tab_titled(click)) == 0


def test_an_earlier_view_keeps_the_lines_that_the_page_has_too() -> None:
    calls = model.ModelCalls()
    pantry = ["Pantry", "salt", "charcoal", "rice", "mustard", "oil"]
    calls.keep_seen(pantry, ["Barbecue", "charcoal"])
    calls.page_lines = ["Barbecue", "bread", "charcoal", "mustard"]
    assert "\n".join(pantry) in "".join(calls.text_elsewhere(()))
    calls.page_lines = pantry
    assert not calls.text_elsewhere(())
    # The next page of a list shares most lines with this one, and what is gone from it stays in sight.
    calls.page_lines = ["Pantry", "salt", "charcoal", "rice", "flour"]
    assert calls.text_elsewhere(())[0].endswith(":\nmustard\noil\n")


def test_a_done_with_a_change_that_is_not_saved_is_doubted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert 'did not press "Save plan" after that' in texts[2]
        assert answer == "Changed" and len(texts) == 3

    lines = ["click 78 25 Name\ntype Mia", "done Changed", "done Changed"]
    run_script(monkeypatch, lines, check, FORM)


def test_a_saved_change_is_not_doubted(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert not any("did not press" in text for text in texts)

    lines = ["click 78 25 Name\ntype Mia\nclick 78 150 Save plan", "done", "done"]
    run_script(monkeypatch, lines, check, FORM)


def test_the_first_thought_stays_in_sight(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert runner.thoughts[0] == "plan 1" and len(runner.thoughts) == 7
        assert runner.thoughts[1] == "plan 6"

    def think(runner, number: int) -> None:
        runner.last_reasoning = f"plan {number}"

    lines = [f"click 78 25 Name\ntype {n}\n" for n in range(9)]
    lines = [*lines, "click 78 150 Save plan", "done"]
    run_script(monkeypatch, lines, check, FORM, on_request=think)


@pytest.mark.parametrize(
    "line, wanted",
    [
        (
            "hold Control 201 495 Report.pdf",
            {"action": "click", "modifiers": "Control"},
        ),
        ("hold Shift 201 495", {"action": "click", "modifiers": "Shift"}),
        ("hold Shift 800", {"action": "hold", "key": "Shift", "ms": 800}),
        ("hold 201 495 800 Record", {"action": "long_press", "ms": 800}),
    ],
)
def test_a_click_with_a_key_held_can_be_written_as_hold(line, wanted) -> None:
    assert is_command(line)
    assert wanted.items() <= parse_action(line).items()
