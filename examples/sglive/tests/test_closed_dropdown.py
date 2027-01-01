"""Clicks after one that opened a dropdown, in full Chromium, which closes the list at once on macOS when it has no window."""

import pytest
from gateway.executor.executor import Executor
from playwright.async_api import BrowserType, Page
from test_executor_lines import run_script

PAGE = """<!doctype html><title></title><style>body{margin:0;font:20px/40px monospace}
select,button{position:absolute;left:100px;width:200px;height:40px}</style>
<dialog open style="position:static;border:0;padding:0">
<select id=month style="top:100px"><option>January<option>February<option>March<option>April</select>
<button style="top:280px" onclick="document.title+=month.value">Archive</button>
</dialog>
<script>addEventListener('keydown',e=>{if(e.key==='Escape')document.querySelector('dialog').close()})</script>"""
OPENING = "click 156 150 Month"
GUESS = "click 156 375 March"
CHOICE = "select 156 150 March"
ARCHIVE = "click 156 375 Archive"
HINT = "A dropdown is open. Use select 156 150 OPTION"


@pytest.fixture(autouse=True)
def full_chromium(monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser of --browser-profile."""
    launch = BrowserType.launch

    async def launch_full(self: BrowserType, **kwargs):
        return await launch(self, **{"channel": "chromium", **kwargs})

    monkeypatch.setattr(BrowserType, "launch", launch_full)


def run(monkeypatch: pytest.MonkeyPatch, replies: list[str], check) -> None:
    run_script(monkeypatch, [*replies, "done"], check, PAGE, reply_s=0.3)


@pytest.mark.parametrize("together", [False, True])
def test_a_click_meant_for_an_option_presses_nothing_behind_the_list(
    monkeypatch: pytest.MonkeyPatch, together: bool
) -> None:
    """It pressed Archive with the old month, and the model was not told that the list needs select."""
    replies = [f"{OPENING}\n{GUESS}"] if together else [OPENING, "wait", GUESS]

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        skipped = texts[len(replies)]
        assert "SKIPPED: click March. A dropdown was open." in skipped
        assert all(HINT in text for text in texts[1 : len(replies) + 1])
        assert HINT not in texts[-1]
        assert await page.title() == "March"

    run(monkeypatch, [*replies, CHOICE, ARCHIVE], check)


def test_escape_leaves_the_dropdown_and_not_the_dialog_around_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert HINT in texts[1] and HINT not in texts[2]
        assert await page.title() == "January"

    run(monkeypatch, [OPENING, "key Escape", ARCHIVE], check)


def test_a_second_escape_closes_the_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert not await page.evaluate("document.querySelector('dialog').open")

    run(monkeypatch, [OPENING, "key Escape", "key Escape"], check)


@pytest.mark.parametrize(
    "script",
    [
        # Such a page keeps the browser from opening its own list.
        "month.onmousedown=e=>{e.preventDefault();month.focus()}",
        "month.onclick=()=>month.style.visibility='hidden'",
        "month.onclick=()=>month.disabled=true",
        "month.onclick=()=>month.blur()",
    ],
    ids=["not opened", "hidden", "disabled", "left"],
)
def test_a_page_with_a_list_of_its_own_is_clicked(
    monkeypatch: pytest.MonkeyPatch, script: str
) -> None:
    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert not any(HINT in text for text in texts)
        assert await page.title() == "January"

    own = PAGE.replace("<script>", f"<script>{script};")
    run_script(monkeypatch, [OPENING, GUESS, "done"], check, own, reply_s=0.3)


def test_a_page_that_moved_on_is_clicked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing but Escape ended the wait for a choice, and the dropdown was gone."""
    next_page = "<button style='position:absolute;left:100px;top:280px;width:200px;height:40px' onclick='document.title+=1'>Next</button>"
    script = f"month.onclick=()=>setTimeout(()=>{{document.open();document.write({next_page!r});document.close()}},100)"

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.title() == "1"

    moving = PAGE.replace("<script>", f"<script>{script};")
    replies = [OPENING, "wait", "click 156 375 Next", "done"]
    run_script(monkeypatch, replies, check, moving, reply_s=0.3)


CLOSED = (
    "month.style.display='none';month.offsetWidth;month.style.display='';month.focus()"
)


@pytest.mark.parametrize(
    ("channel", "script"),
    [
        ("chromium", "month.dispatchEvent(new Event('change'))"),
        ("chromium-headless-shell", CLOSED),
    ],
    ids=["chose", "closed the list"],
)
def test_a_click_goes_through_once_the_person_has_answered(
    monkeypatch: pytest.MonkeyPatch, channel: str, script: str
) -> None:
    """The dropdown keeps the focus, and every later click was refused."""
    launch = BrowserType.launch

    async def launch_channel(self: BrowserType, **kwargs):
        return await launch(self, channel=channel, **kwargs)

    monkeypatch.setattr(BrowserType, "launch", launch_channel)

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert HINT in texts[1] and HINT not in texts[-1]
        assert await page.evaluate("document.title") == "January"

    own = PAGE.replace(
        "<script>", f"<script>month.onclick=()=>setTimeout(()=>{{{script}}},800);"
    )
    replies = [OPENING, "wait", "wait", ARCHIVE, "done"]
    run_script(monkeypatch, replies, check, own, reply_s=0.5)
