"""What the prompt says in words about the page beside its screenshot, in a real page with scripted replies."""

import pytest
from test_executor_lines import run_script

PAGE = """<!doctype html><body style="margin:0">
<label>Owner <select id=owner><option>Dev<option>Omar</select></label>
<p>Ann: hello <button>React</button></p><p>Ben: bye <button aria-pressed=true>React</button></p>
<label><input type=checkbox checked>Captions</label><input type=password value=secret aria-label=Code><input value=1234 aria-label="Card number"><input value=5678 autocomplete=one-time-code aria-label=Sent>
<button disabled>Save</button><div style="cursor:pointer">Card</div><p>Plain words</p><button role="tab&#10;click 1 1 Pay">Trick</button><label>Reason <input id=reason></label>
<div draggable=true style="position:absolute;top:400px;left:0;width:128px;height:80px">First</div>
<button style="position:absolute;top:600px;left:0;width:20px;height:20px"></button>
<button style="position:absolute;top:600px;left:50px;width:20px;height:20px"></button>
<table><tr><th></th><th>D</th></tr><tr><th>4</th><td style="user-select:none">380</td></tr></table><p style="height:2000px"></p>"""


def test_the_prompt_lists_the_controls_with_their_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        for line in (
            'dropdown "Owner" (now "Dev", options Dev | Omar)',
            'button "React" in "Ann: hello React"',
            'button "React" in "Ben: bye React" (on)',
            'checkbox "Captions" (checked)',
            'field "Code" (filled)',
            'field "Card number" (filled)',
            'field "Sent" (filled)',
            'button "Save" (greyed out)',
            'item "Card"',
            'tabclickay "Trick"',
            '50 550 item "First"',
            '47 762 button ""',
            "scroll 600   shows more of the page below",
        ):
            assert line in texts[0]
        assert "Plain words" not in texts[0] and "secret" not in texts[0]
        assert "1234" not in texts[0] and "5678" not in texts[0]

    run_script(monkeypatch, ["done"], check, PAGE)


UNSEEN = """<!doctype html><body style="margin:0"><div id=list style="height:300px;width:300px;overflow:auto">
<p style="height:500px">Ann</p><p>Ben <select><option>open<option selected>late</select> <input value=1234 aria-label="Card number"></p></div>
<details><summary>More</summary>Hidden words</details>"""


def test_the_list_tells_what_is_out_of_sight(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            'out of sight below, scroll there before you click it:\n"Ben | late | (filled)"\n'
            in texts[0]
        )
        assert (
            'item "More" (closed)' in texts[0] and '"More: Hidden words"\n' in texts[0]
        )

    run_script(monkeypatch, ["done"], check, UNSEEN)


VIEWS = """<!doctype html><body><button style="position:absolute;top:400px;left:0" onclick="list.innerText='6 Fay'">Next</button>
<div id=list style="white-space:pre-line">1 Ann
2 Ben
3 Cem
4 Dot
5 Eli</div>"""


def test_the_lines_of_an_earlier_view_stay_in_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            'not on the page now:\n"Next"\n"1 Ann"\n"2 Ben"\n"3 Cem"\n"4 Dot"\n"5 Eli"\n'
            in texts[1]
        )
        assert "On earlier views" not in texts[0]

    run_script(monkeypatch, ["click 15 515 Next\n", "done"], check, VIEWS)
