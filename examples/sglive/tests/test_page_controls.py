"""The list of a page's controls, for a model whose profile asks for it, in a real page with scripted replies."""

import json

import pytest
from gateway.executor import browser, model
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.model_profiles import ModelProfile
from test_executor_lines import run_script

PAGE = """<!doctype html><body style="margin:0">
<label>Owner <select id=owner><option>Dev<option>Omar</select></label>
<p>Ann: hello <button>React</button></p><p>Ben: bye <button aria-pressed=true>React</button></p>
<label><input type=checkbox checked>Captions</label><input type=password value=secret aria-label=Code>
<button disabled>Save</button><div style="cursor:pointer">Card</div><p>Plain words</p><label>Reason <input id=reason></label>
<div draggable=true style="position:absolute;top:400px;left:0;width:128px;height:80px">First</div>
<button style="position:absolute;top:600px;left:0;width:20px;height:20px"></button>
<button style="position:absolute;top:600px;left:50px;width:20px;height:20px"></button>
<table><tr><th></th><th>D</th></tr><tr><th>4</th><td style="user-select:none">380</td></tr></table><p style="height:2000px"></p>"""


@pytest.fixture
def listed(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (model, browser):
        monkeypatch.setattr(
            module, "model_profile", lambda _: ModelProfile(page_controls=True)
        )


def test_the_prompt_lists_the_controls_with_their_state(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        for line in (
            'dropdown "Owner" (now "Dev", options Dev | Omar)',
            'button "React" in "Ann: hello React"',
            'button "React" in "Ben: bye React" (on)',
            'checkbox "Captions" (checked)',
            'field "Code" (filled)',
            'button "Save" (greyed out)',
            'item "Card"',
            '50 550 item "First"',
            '47 762 button ""',
            "scroll 600   shows more of the page below",
        ):
            assert line in texts[0]
        assert "Plain words" not in texts[0] and "secret" not in texts[0]

    run_script(monkeypatch, ["done"], check, PAGE)


def test_a_click_on_an_option_of_the_open_dropdown_chooses_it(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("owner.value") == "Omar"

    run_script(
        monkeypatch, ["click 65 14 Owner\n", "click 65 60 Omar option\n"], check, PAGE
    )


@pytest.mark.parametrize("option", ["OPTION Omar", 'dropdown "Omar"'])
def test_words_copied_in_front_of_an_option_are_dropped(
    monkeypatch: pytest.MonkeyPatch, listed: None, option: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("owner.value") == "Omar"

    run_script(monkeypatch, [f"select 57 12 {option}\n"], check, PAGE)


def test_a_click_beside_the_open_dropdown_closes_it(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("reason === document.activeElement")
        assert await page.evaluate("owner.value") == "Dev"

    replies = ["click 57 12 Owner\n", "click 100 262 Reason\n"]
    run_script(monkeypatch, replies, check, PAGE)


@pytest.mark.parametrize(
    ("name", "shown"),
    [("tab 2 Mail", True), ('tab 2 "Mail"', True), ("tab 2 Bikes", False)],
)
def test_a_click_on_a_named_browser_tab_switches_to_it(
    monkeypatch: pytest.MonkeyPatch, listed: None, name: str, shown: bool
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert 'tab 2   opens the browser tab "Mail"' in texts[0]
        assert ("\ntab 2" in texts[1].partition("Actions already done")[2]) == shown

    async def two_tabs(self) -> list[str]:
        return ["Shop", "Mail"]

    def second_tab(runner, step) -> None:
        if step == 1:
            runner.tabs.pages.append(runner.page)

    monkeypatch.setattr(Tabs, "titles", two_tabs)
    run_script(
        monkeypatch, [f"click 500 960 {name}\n"], check, PAGE, on_request=second_tab
    )


def test_text_after_a_select_does_not_replace_another_field(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("[reason.value, owner.value]") == ["Trip", "Omar"]
        assert "type 6208   FAILED: nothing was typed" in texts[1]

    content = PAGE + "<script>reason.focus()</script>"
    replies = ["type Trip\nselect 60 14 Omar\ntype 6208\n"]
    run_script(monkeypatch, replies, check, content)


def test_a_step_sees_the_thoughts_before_it(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "What you thought" not in texts[0]
        assert "on earlier screens:\n- Omar is next.\nActions" in texts[1]

    def think(runner, step) -> None:
        runner.last_reasoning = "Omar is next.\n"

    run_script(
        monkeypatch, ["select 57 12 Omar\n", "done"], check, PAGE, on_request=think
    )


UNSEEN = """<!doctype html><body style="margin:0"><div id=list style="height:300px;width:300px;overflow:auto">
<p style="height:500px">Ann</p><p>Ben <select><option>open<option selected>late</select></p></div>
<details><summary>More</summary>Hidden words</details>"""


def test_the_list_tells_what_is_out_of_sight_and_scroll_goes_there(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            'out of sight below, scroll there before you click it:\n"Ben | late"\n'
            in texts[0]
        )
        assert (
            'item "More" (closed)' in texts[0] and '"More: Hidden words"\n' in texts[0]
        )
        assert await page.evaluate("list.scrollTop") > 0

    run_script(monkeypatch, ["scroll 300\n", "done"], check, UNSEEN)


VIEWS = """<!doctype html><body><button style="position:absolute;top:400px;left:0" onclick="list.innerText='6 Fay'">Next</button>
<div id=list style="white-space:pre-line">1 Ann
2 Ben
3 Cem
4 Dot
5 Eli</div>"""


def test_the_lines_of_an_earlier_view_stay_in_the_prompt(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            'not on the page now:\n"Next"\n"1 Ann"\n"2 Ben"\n"3 Cem"\n"4 Dot"\n"5 Eli"\n'
            in texts[1]
        )
        assert "On earlier views" not in texts[0]

    run_script(monkeypatch, ["click 15 515 Next\n", "done"], check, VIEWS)


def test_a_done_with_more_to_look_at_is_doubted_once(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "Eli" and len(texts) == 3
        assert (
            'done Ann   NOT CONFIRMED YET. You did not look at everything: "Next"'
            in texts[1]
        )

    run_script(
        monkeypatch, ["done Ann", "click 15 515 Next\n", "done Eli"], check, VIEWS
    )


def test_a_done_on_a_page_that_shows_everything_counts(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "Ann" and len(texts) == 1

    run_script(monkeypatch, ["done Ann"], check, "<!doctype html><body><p>Ann</p>")


@pytest.mark.parametrize(
    "budget, content", ((400, "click 5 5 Next\nwait 100"), (0, ""))
)
def test_the_last_commands_of_a_thought_that_was_not_closed_count(
    monkeypatch: pytest.MonkeyPatch, budget: int, content: str
) -> None:
    profile = ModelProfile(thinking_budget=budget)
    monkeypatch.setattr(model, "model_profile", lambda _: profile)
    runner = Executor("", "local", Tabs([]), None, None)
    # What it only considered is not done.
    text = "I could write\nclick 9 9 Delete\nbut this is better:\nclick 5 5 Next\nwait 100\n"
    thought = {"reasoning_content": text}
    for choice in ({"delta": thought}, {"delta": {}, "finish_reason": "stop"}):
        contents = runner.read_chunk("data: " + json.dumps({"choices": [choice]}))
    assert contents == [content]


def test_a_table_with_headers_tells_where_its_cells_are(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    content = """<!doctype html><body style="margin:0"><style>td,th{width:128px;height:40px;padding:0}table{border-spacing:0;table-layout:fixed;width:384px}</style>
<table><tr><th></th><th>Mar</th><th>Apr</th></tr><tr><th>Rent</th><td>10</td><td>20</td></tr><tr><th>Food</th><td></td><td></td></tr></table>
<table><tr><th>Plain</th><th>List</th></tr><tr><td>a</td><td>b</td></tr></table>"""

    async def check(page, runner, answer, texts) -> None:
        assert "X of the columns: Mar 150, Apr 250\n" in texts[0]
        assert 'Y 75 row "Rent": Mar "10" | Apr "20"\n' in texts[0]
        assert 'row "Food": empty\n' in texts[0] and "Plain" not in texts[0]

    run_script(monkeypatch, ["done"], check, content)


def test_a_scroll_in_an_open_dropdown_closes_it_and_says_to_select(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "Choose with select 50 25 and" in texts[2]
        assert "A dropdown is open" in texts[1] and "is open" not in texts[2]
        assert await page.evaluate("time.value") == "17:00"

    run_script(
        monkeypatch,
        ["click 50 25 Start\n", "scroll 500\n", "select 50 25 17:00\n", "done"],
        check,
        """<!doctype html><body style="margin:0"><select id=time aria-label=Start style="width:128px;height:40px">
<option>9:00<option>15:30<option>17:00</select><p style="height:2000px">x</p>""",
    )


def test_the_amount_between_two_buttons_is_listed(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    content = """<!doctype html><body><button aria-label="Less">−</button><span id=n>1</span>
<button aria-label="More" onclick="n.textContent=+n.textContent+1">+</button><b>Free</b><button>Pay</button>"""

    async def check(page, runner, answer, texts) -> None:
        assert '"Less" (beside the number 1)' in texts[0]
        assert '"More" (beside the number 1)' in texts[0]
        assert '"Pay"\n' in texts[0]
        assert '"More" (beside the number 2' in texts[1]

    run_script(monkeypatch, ["click 57 23 More\n", "done"], check, content)


def test_an_action_without_effect_is_followed_by_a_freer_choice(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert not runner.goes_in_circles

    async def record(self, *args, **kwargs):
        text = await kept(self, *args, **kwargs)
        seen.append(self.request({"temperature": 0, "max_tokens": 1, "model": "x"}))
        return text

    seen: list[dict] = []
    kept = Executor.step_text
    monkeypatch.setattr(Executor, "step_text", record)
    run_script(
        monkeypatch,
        ["click 500 900 Nothing\n", "click 25 23 Go\n", "done"],
        check,
        "<!doctype html><body><button onclick=\"document.body.textContent='A new page'\">Go now</button>",
    )
    assert [body["temperature"] for body in seen][:3] == [0, 0.8, 0]


EXTRAS = """<!doctype html><body><button aria-expanded=false>Details</button>
<button>+</button><span>3</span><button>-</button>
<table><tr><th></th><th>May</th><th>June</th></tr>
<tr><th>Rent</th><td>7100</td><td><span contenteditable aria-label=Password>tulip-90</span></td></tr></table>"""


def test_a_profile_adds_tables_and_amounts_to_the_list_without_private_text(
    monkeypatch: pytest.MonkeyPatch, listed: None
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "beside the number 3" in texts[0] and "7100" in texts[0]
        assert "tulip" not in texts[0]
        assert "NOT CONFIRMED YET" in texts[1]

    run_script(monkeypatch, ["done 7100", "done 7100"], check, EXTRAS)


def test_other_models_get_the_list_without_the_extras_and_are_not_doubted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert 'button "Details" (closed)' in texts[0]
        assert "beside the number" not in texts[0] and "7100" not in texts[0]
        assert answer == "7100" and len(texts) == 1

    run_script(monkeypatch, ["done 7100"], check, EXTRAS)
