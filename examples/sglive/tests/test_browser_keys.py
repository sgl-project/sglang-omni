"""Shortcuts of the browser itself, run by scripted model replies against real tabs."""

import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Protocol

import httpx
import pytest
from gateway import browser_input, executor
from gateway.browser_input import browser_key
from gateway.executor import Executor, Tabs
from playwright.async_api import Route, async_playwright

SITE = "http://site.test"
# The whole page is a button, so a click that was planned on another page shows in the title.
PAGE = """<title>{path}</title><body style="margin:0">
<button style="position:absolute;inset:0;width:100%;height:100%" onclick="document.title+=' pressed'">{path}</button>"""

FIELD = (
    "<style>body>* {{position:absolute;left:0;top:0;width:640px;height:400px}}</style>"
    "<body>{}"
)
TYPE = "click 100 100\ntype Ada\n"
WHOLE_PAGE = "style='position:absolute;inset:0;width:100%;height:100%'"
# What a framework does: the value is written back into the attribute, so it equals the default.
SYNCED = "<input oninput=\"setAttribute('value',value)\">"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)


@dataclass
class Browsing:
    """The browser after a run, with what the site, the model and the user saw of it."""

    tabs: Tabs
    # The paths the site was asked for, in order.
    loads: list[str] = field(default_factory=list)
    # The text of every model turn.
    texts: list[str] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    settles: int = 0

    @property
    def paths(self) -> list[str]:
        return [page.url.removeprefix(SITE) for page in self.tabs.pages]

    @property
    def front(self) -> str:
        return self.tabs.page.url.removeprefix(SITE)


class Check(Protocol):
    def __call__(self, browsing: Browsing) -> Awaitable[None]: ...


def browse(
    monkeypatch: pytest.MonkeyPatch,
    starts: list[str],
    replies: list[str],
    check: Check,
    pages: dict[str, str] | None = None,
    is_approved: bool = True,
) -> None:
    """Opens a tab on each of starts, runs one request whose model turns are replies, then check(browsing). A click is always approved."""

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            context = await browser.new_context(viewport=executor.VIEWPORT)
            tabs = Tabs([await context.new_page() for _ in starts])
            tabs.watch(context)
            browsing = Browsing(tabs)

            async def answer(route: Route) -> None:
                path = route.request.url.removeprefix(SITE)
                browsing.loads.append(path)
                body = (pages or {}).get(path) or PAGE.format(path=path)
                headers = {"content-type": "text/html"}
                if path == "/slow":
                    await asyncio.sleep(1)
                elif path == "/file":
                    headers["content-disposition"] = "attachment"
                else:
                    pass
                # The second look at /hung is never answered.
                if path != "/hung" or browsing.loads.count(path) == 1:
                    await route.fulfill(headers=headers, body=body)
                else:
                    pass

            async def deltas(self, client, image: str, text: str):
                browsing.texts.append(text)
                turn = len(browsing.texts) - 1
                yield replies[turn] if turn < len(replies) else "done"

            settle = Executor.settle

            async def settled(self, *args, **kwargs) -> None:
                browsing.settles += 1
                await settle(self, *args, **kwargs)

            async def confirm(action: dict) -> bool:
                browsing.questions.append(action)
                return is_approved or action["action"] == "click"

            async def ignore(event: dict) -> None:
                pass

            monkeypatch.setattr(executor, "SETTLE_S", 0)
            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(Executor, "settle", settled)
            await context.route(f"{SITE}/**", answer)
            for page, path in zip(tabs.pages, starts):
                for part in path.split():
                    await page.goto(SITE + part)
            runner = Executor("", "local", tabs, ignore, confirm)
            runner.may_act.set()
            try:
                await asyncio.wait_for(runner.run("request"), timeout=30)
                await check(browsing)
            finally:
                await browser.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "keys,loads",
    [
        (["Alt+ArrowLeft"], ["/one", "/two", "/one"]),
        (["Alt+ArrowLeft", "Alt+ArrowRight"], ["/one", "/two", "/one", "/two"]),
        (["F5"], ["/one", "/two", "/two"]),
        (["Control+R"], ["/one", "/two", "/two"]),
    ],
)
def test_a_navigation_key_loads_the_page_settles_and_ends_the_step(
    monkeypatch: pytest.MonkeyPatch, keys: list[str], loads: list[str]
) -> None:
    async def check(browsing: Browsing) -> None:
        assert browsing.loads == loads
        # The click was planned on the page that the key has left.
        assert await browsing.tabs.page.title() == loads[-1]
        assert browsing.settles == len(keys)

    replies = [f"key {key}\nclick 500 500 Buy\n" for key in keys]
    browse(monkeypatch, ["/one /two"], replies, check)


def test_going_back_inside_a_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(browsing: Browsing) -> None:
        assert "FAILED" not in browsing.texts[-1]
        # The first key goes back in the frame only, the second one in the tab.
        assert browsing.loads == ["/one", "/outer", "/in", "/in2", "/in", "/one"]

    pages = {
        "/outer": f"<iframe src=/in {WHOLE_PAGE}></iframe>",
        "/in": f"<a href=/in2 {WHOLE_PAGE}>Next</a>",
    }
    replies = ["click 500 500 Next\n", "key Alt+ArrowLeft\n", "key Alt+ArrowLeft\n"]
    browse(monkeypatch, ["/one /outer"], replies, check, pages)


@pytest.mark.parametrize(
    "replies,loads,is_asked",
    [
        ([], [], True),
        # A download leaves the result of the form in the tab.
        ([f"goto {SITE}/file\n"], ["/file"], True),
        ([f"goto {SITE}/two\n"], ["/two", "/two"], False),
        (
            [f"goto {SITE}/two\n", "key Alt+ArrowLeft\n"],
            ["/two", "/order"],
            True,
        ),
    ],
)
def test_a_reload_that_sends_a_form_again_asks(
    monkeypatch: pytest.MonkeyPatch,
    replies: list[str],
    loads: list[str],
    is_asked: bool,
) -> None:
    async def check(browsing: Browsing) -> None:
        # The first question is about the click.
        asked = [question["key"] for question in browsing.questions[1:]]
        assert asked == ["F5"] * is_asked
        assert browsing.loads == ["/shop", "/order", *loads]

    shop = f"<form method=post action=/order><button {WHOLE_PAGE}>Buy</button></form>"
    browse(
        monkeypatch,
        ["/shop"],
        ["click 500 500 Buy\n", *replies, "key F5\n"],
        check,
        {"/shop": shop},
        is_approved=False,
    )


def test_a_key_that_worked_is_not_reported_as_no_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(browsing: Browsing) -> None:
        assert "NO EFFECT" not in browsing.texts[2]
        assert browsing.front == "/two"
        # Nothing to go forward to: here the comparison does tell the model something.
        assert "key Alt+ArrowRight   NO EFFECT" in browsing.texts[3]

    replies = ["key F5\n", "key Control+Tab\n", "key Alt+ArrowRight\n"]
    pages = {"/one": "same", "/two": "same"}
    browse(monkeypatch, ["/one", "/two"], replies, check, pages)


def test_a_page_that_no_longer_answers_leaves_the_browser_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(executor.COMMITTED, "timeout", 500)

    async def check(browsing: Browsing) -> None:
        assert "key Alt+ArrowLeft   FAILED: " in browsing.texts[1]
        assert browsing.front == "/three"

    replies = ["key Alt+ArrowLeft\n", f"goto {SITE}/three\n"]
    browse(monkeypatch, ["/hung /two"], replies, check)


def test_a_new_tab_takes_the_address_written_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(browsing: Browsing) -> None:
        assert (browsing.paths, browsing.front) == (["/one", "/two"], "/two")
        # Both lines ran in the first turn.
        assert "key Control+t\ngoto" in browsing.texts[1]
        await asyncio.sleep(0.2)
        browsing.tabs.follow()
        assert browsing.paths == ["/one", "/two"], "watch() reported the tab again"

    browse(monkeypatch, ["/one"], [f"key Control+t\ngoto {SITE}/two\n"], check)


@pytest.mark.parametrize(
    "keys,paths,front",
    [
        (["Control+Tab"], ["/one", "/two", "/three"], "/two"),
        (["Control+Shift+Tab"], ["/one", "/two", "/three"], "/three"),
        (["Control+Tab", "Control+w"], ["/one", "/three"], "/three"),
        (["Control+Shift+Tab", "Control+w"], ["/one", "/two"], "/two"),
        (["Control+w", "Control+Shift+t"], ["/two", "/three", "/one"], "/one"),
        # A new tab goes back to the one it was opened from.
        (
            ["Control+Tab", "Control+t", "Control+w"],
            ["/one", "/two", "/three"],
            "/two",
        ),
    ],
)
def test_keys_that_change_the_tab(
    monkeypatch: pytest.MonkeyPatch, keys: list[str], paths: list[str], front: str
) -> None:
    async def check(browsing: Browsing) -> None:
        assert (browsing.paths, browsing.front) == (paths, front)
        assert not browsing.questions

    starts = ["/one", "/two", "/three"]
    browse(monkeypatch, starts, [f"key {key}\n" for key in keys], check)


def test_the_last_tab_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(browsing: Browsing) -> None:
        assert "key Control+w   FAILED: this is the only tab" in browsing.texts[2]
        assert "key Control+Shift+t   FAILED: no tab was closed" in browsing.texts[3]
        assert browsing.paths == ["/form"] and not browsing.tabs.page.is_closed()
        assert not browsing.questions, "asked about a tab that is not closed"

    replies = [TYPE, "key Control+w\n", "key Control+Shift+t\n"]
    pages = {"/form": FIELD.format("<input>")}
    browse(monkeypatch, ["/form"], replies, check, pages)


@pytest.mark.parametrize("key", ["Control+w", "Control+Shift+t"])
def test_a_refused_key_does_not_stop_the_page_that_is_opening(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    async def check(browsing: Browsing) -> None:
        assert f"key {key}   FAILED: " in browsing.texts[1]
        assert browsing.front == "/slow"

    link = f"<a href=/slow {WHOLE_PAGE}>Next</a>"
    replies = [f"click 500 500 Next\nkey {key}\n", "wait\n"]
    browse(monkeypatch, ["/link"], replies, check, {"/link": link})


@pytest.mark.parametrize(
    "starts,paths", [(["/opener"], ["/opener"]), (["/one", "/opener"], ["/one"])]
)
def test_a_window_that_closed_itself_does_not_count_as_a_tab(
    monkeypatch: pytest.MonkeyPatch, starts: list[str], paths: list[str]
) -> None:
    async def check(browsing: Browsing) -> None:
        assert browsing.paths == paths
        assert not browsing.tabs.page.is_closed()
        assert ("this is the only tab" in browsing.texts[-1]) == (starts == paths)

    opener = f"<button {WHOLE_PAGE} onclick=\"window.w?w.close():w=window.open('/two')\">Preview</button>"
    replies = [
        "key Control+Shift+Tab\n",
        "click 500 500 Preview\n",
        "wait\n",
        "key Control+Shift+Tab\n",
        "click 500 500 Preview\nkey Control+w\n",
    ]
    browse(monkeypatch, starts, replies, check, {"/opener": opener})


def test_a_window_outlives_the_tab_it_came_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(browsing: Browsing) -> None:
        tabs = browsing.tabs
        assert browsing.paths == ["/two"]
        # A page that leads back to itself would keep follow() searching for ever once it closes.
        assert tabs.page not in tabs.openers

    opener = f"<button {WHOLE_PAGE} onclick=\"window.open('/two')\">Open</button>"
    replies = ["click 500 500 Open\n", "wait\n", "key Control+Tab\n", "key Control+w\n"]
    browse(monkeypatch, ["/opener"], replies, check, {"/opener": opener})


@pytest.mark.parametrize(
    "content,edit,is_asked",
    [
        ("<input value=Bob>", TYPE, True),
        ("<div contenteditable></div>", TYPE, True),
        ("<div contenteditable></div>", TYPE + "click 900 900\n", True),
        (
            "<iframe srcdoc='<input style=width:600px;height:300px>'></iframe>",
            TYPE,
            True,
        ),
        (SYNCED, TYPE, True),
        (SYNCED, TYPE + "click 900 900\n", True),
        ("<select><option>1<option>2</select>", "select 100 100 2\n", True),
        ("<input type=checkbox>", "click 100 100\n", True),
        ("<input type=checkbox>", "click 100 100\n" * 2, False),
        ("<input type=submit value=Search>", "click 100 100\n", False),
        ("<select><option>1</select>", "click 100 100\n", False),
        (
            "<input value=Bob><input type=color><input type=range><select><option>1<option selected>2</select>",
            "click 900 900\n",
            False,
        ),
    ],
)
def test_closing_a_tab_with_edited_fields_asks(
    monkeypatch: pytest.MonkeyPatch, content: str, edit: str, is_asked: bool
) -> None:
    async def check(browsing: Browsing) -> None:
        keys = [question["key"] for question in browsing.questions]
        assert keys == ["Control+w"] * is_asked
        assert browsing.paths == ["/form", "/other"][not is_asked :]

    browse(
        monkeypatch,
        ["/form", "/other"],
        [edit, "key Control+w\n"],
        check,
        {"/form": FIELD.format(content)},
        is_approved=False,
    )


def test_a_tab_with_edited_fields_closes_once_the_user_agrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(browsing: Browsing) -> None:
        assert browsing.paths == ["/other"]
        # The second question is about another tab, not the first one over again.
        assert ["again" in question for question in browsing.questions] == [False] * 2

    form = FIELD.format("<input>")
    browse(
        monkeypatch,
        ["/form", "/form2", "/other"],
        [TYPE, "key Control+w\n"] * 2,
        check,
        {"/form": form, "/form2": form},
    )


def test_a_page_cannot_keep_a_shortcut_for_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(browsing: Browsing) -> None:
        assert browsing.paths == ["/app", "about:blank"]
        # Any other combination still reaches the page.
        assert await browsing.tabs.pages[0].title() == "Controlb"

    app = "<title></title><script>onkeydown=e=>{e.preventDefault();document.title+=e.key}</script>"
    browse(
        monkeypatch,
        ["/app"],
        ["key Control+b\nkey Control+t\n"],
        check,
        {"/app": app},
    )


@pytest.mark.parametrize(
    "platform,command", [("darwin", "open_blank"), ("win32", None)]
)
def test_meta_is_the_browser_key_of_a_mac_only(
    monkeypatch: pytest.MonkeyPatch, platform: str, command: str | None
) -> None:
    monkeypatch.setattr(browser_input, "sys", SimpleNamespace(platform=platform))
    assert browser_key("Meta+t") == command
    assert browser_key("Control+t") == "open_blank"
