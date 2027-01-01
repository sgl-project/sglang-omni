"""The history tells the model which text its actions brought up and took away."""

from __future__ import annotations

import pytest
from gateway.executor import browser
from gateway.executor.browser import page_change
from gateway.executor.prompts import UNSEEN_DONE
from test_executor_lines import run_script

MAIL = """<body style="margin:0"><button style="width:200px;height:80px" onclick="msg.textContent = '请输入有效的邮箱地址'">Send</button>
<p id=msg></p><input type=password value=hunter2><p>Inbox</p><p>Sent</p></body>"""
ROWS = """<body style="margin:0"><style>li{height:80px}button{width:200px;height:80px}</style><ul style="margin:0;padding:0">
<li><button onclick="this.parentElement.remove()">Delete</button> Book flights</li><li>Call the bank</li><li>Rent</li></ul>
<label><input type=checkbox style="width:200px;height:80px">Lunch</label></body>"""

OPEN = """<title>Course</title><body style="margin:0"><div style="height:80px" onclick="{}">Open</div>
<ul style="margin-top:900px"></ul></body>"""
COPY_IN_A_TAB = OPEN.format(
    "window.open().document.write(document.documentElement.outerHTML)"
)
MORE_BELOW = OPEN.format("document.querySelector('ul').innerHTML = '<li>Rust</li>'")


@pytest.mark.parametrize(
    "content,reply,note",
    [
        (MAIL, "click 50 50 Send\n", "NEW ON THE PAGE: 请输入有效的邮箱地址"),
        (ROWS, "click 50 50 Delete\n", "GONE FROM THE PAGE: Delete Book flights"),
        (ROWS, "click 50 350 Lunch\n", "NEW ON THE PAGE: ticked: Lunch"),
    ],
)
def test_the_history_says_what_a_click_changed(
    monkeypatch: pytest.MonkeyPatch, content: str, reply: str, note: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "THE PAGE:" not in texts[0]
        last_action = texts[1].splitlines()[-1]
        assert last_action.startswith("click") and note in last_action
        assert "hunter2" not in texts[1]

    run_script(monkeypatch, [reply, "done"], check, content)


@pytest.mark.parametrize("between", ["", "progress Deleting it\n"])
def test_a_change_goes_on_the_line_of_the_click_not_of_the_done_after_it(
    monkeypatch: pytest.MonkeyPatch, between: str
) -> None:
    """With the change on the line of the done, the model clicked again."""

    async def check(page, runner, answer, texts) -> None:
        *_, click, done = (
            line for line in texts[1].splitlines() if not line.startswith("progress")
        )
        assert click.startswith("click") and "GONE FROM THE PAGE: Delete Book" in click
        assert done.startswith("done   NOT CONFIRMED")
        assert texts[1].count("THE PAGE:") == 1

    reply = f"click 50 50 Delete\n{between}done\n"
    run_script(monkeypatch, [reply, "done"], check, ROWS)


@pytest.mark.parametrize(
    "click,is_dead", [("click 50 500 Rent", True), ("click 50 50 Delete", False)]
)
def test_a_done_right_after_a_click_hears_whether_the_screen_changed(
    monkeypatch: pytest.MonkeyPatch, click: str, is_dead: bool
) -> None:
    """The model confirmed that it had opened a page which never opened."""

    async def check(page, runner, answer, texts) -> None:
        *_, done = texts[1].splitlines()
        assert done.startswith("done   NOT CONFIRMED")
        assert ("THE VISIBLE PART LOOKS THE SAME" in done) is is_dead

    run_script(monkeypatch, [f"{click}\ndone Opened it\n", "done"], check, ROWS)


@pytest.mark.parametrize(
    "content,reported",
    [(COPY_IN_A_TAB, "[2] Course (active)"), (MORE_BELOW, "NEW ON THE PAGE: Rust")],
)
def test_a_done_after_a_change_out_of_view_does_not_hear_that_nothing_changed(
    monkeypatch: pytest.MonkeyPatch, content: str, reported: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert reported in texts[1]
        assert texts[1].splitlines()[-1] == UNSEEN_DONE

    def watch(runner, looks: int) -> None:
        if looks == 1:
            runner.tabs.watch(runner.page.context)
            # The new tab needs a moment to load.
            monkeypatch.setattr(browser, "SETTLE_S", 0.5)

    replies = ["click 50 50 Open\ndone Opened it\n", "done"]
    run_script(monkeypatch, replies, check, content, on_request=watch)


def test_a_page_that_stays_the_same_gets_no_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "THE PAGE:" not in texts[1]

    run_script(monkeypatch, ["click 50 500 Rent\n", "done"], check, ROWS)


def test_another_view_does_not_list_the_old_one() -> None:
    note = page_change(["Inbox", "Nora", "Hugo"], ["Contacts", "nora@example.com"])
    assert note == "NEW ON THE PAGE: Contacts | nora@example.com"


def test_a_long_text_without_spaces_is_cut_and_not_dropped() -> None:
    limit = browser.PAGE_CHANGE_CHARS
    assert (
        page_change([], ["邮" * (limit + 1)]) == f"NEW ON THE PAGE: {'邮' * limit}..."
    )
