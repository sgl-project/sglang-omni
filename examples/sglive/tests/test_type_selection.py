"""Typing over a selected part of a longer text, in real pages with scripted replies."""

import asyncio
import html
import json
import subprocess
import sys
from pathlib import Path

import pytest
from gateway.executor import actions, model, options
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright
from test_executor_lines import run_script
from test_type_in_parts import FIRST, REST, run_typing

STYLE = """<!doctype html><style>body,p{margin:0}
.note{position:fixed;left:0;top:0;width:900px;height:400px;padding:0;border:0;font:20px/40px monospace}</style>"""
TEXTAREA = (
    STYLE + "<textarea class=note>Meet Monday at 10\nBring the plan\nThanks</textarea>"
)
EDITOR = (
    STYLE
    + """<div class=note contenteditable>
  <p>Meet Monday at 10</p>
  <p>Bring the <b>plan</b></p>
  <p>Thanks</p>
</div><p>Saved</p>"""
)
# "Monday" in the first line.
WORD = "double 70 25 Monday"
READ_LINES = """() => {
    const read = root => {
        const note = root.querySelector('.note') || (root.designMode === 'on' ? root.body : null);
        if (note?.matches('textarea')) return note.value.split('\\n');
        if (note) return [...note.querySelectorAll('p')].map(line => line.textContent);
        return read(root.querySelector('iframe')?.contentDocument || root.querySelector('section').shadowRoot);
    };
    return read(document);
}"""


def framed(content: str) -> str:
    return (
        "<body style='margin:0'><iframe style='border:0;width:1000px;height:500px' "
        f'srcdoc="{html.escape(content)}"></iframe>'
    )


def shadowed(content: str) -> str:
    return f"<section></section><script>document.querySelector('section').attachShadow({{mode:'open'}}).innerHTML={json.dumps(content)}</script>"


DESIGN = (
    STYLE
    + """<body style="font:20px/40px monospace"><p>Meet Monday at 10</p><p>Bring the plan</p><p>Thanks</p>
<script>document.designMode='on'</script>"""
)


@pytest.mark.parametrize(
    "content",
    [
        TEXTAREA,
        EDITOR,
        framed(TEXTAREA),
        framed(EDITOR),
        framed(DESIGN),
        shadowed(TEXTAREA),
        shadowed(EDITOR),
    ],
    ids=[
        "textarea",
        "editor",
        "frame-textarea",
        "frame-editor",
        "frame-design-mode",
        "shadow-textarea",
        "shadow-editor",
    ],
)
def test_type_replaces_only_the_selected_word(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    """ "Change Monday to Tuesday" left only the word Tuesday of the whole note."""

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate(READ_LINES) == [
            "Meet Tuesday at 10",
            "Bring the plan",
            "Thanks",
        ]
        assert "FAILED" not in texts[1]

    run_script(monkeypatch, [f"{WORD}\ntype Tuesday\n", "done"], check, content)


def test_type_replaces_an_indented_word_with_a_backtick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backtick was dropped, or typing it erased the spaces before the selected word."""
    content = (
        STYLE
        + '<div class=note contenteditable style="white-space:pre-wrap"><p>    Monday</p></div>'
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.evaluate(READ_LINES) == ["    `"]

    run_script(monkeypatch, [f"{WORD}\ntype `\n", "done"], check, content)


@pytest.mark.parametrize("content", [TEXTAREA, EDITOR], ids=["textarea", "editor"])
def test_lines_typed_over_a_selected_line_leave_the_others(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate(READ_LINES) == [
            "Meet Monday at 10",
            "Bring the slides",
            "and the budget",
            "Thanks",
        ]

    replies = [
        "drag 1 75 400 75 second line",
        'type_json "Bring the slides\\nand the budget"',
        "done",
    ]
    run_script(monkeypatch, replies, check, content)


def execute_on(content: str, prepare, action: dict, read: str = READ_LINES):
    """What the page holds after one action that follows prepare(page), and the error of the action."""

    async def run() -> tuple:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(content)
            await prepare(page)
            runner = Executor("", "local", Tabs([page]), None, None)
            runner.may_act.set()
            error = None
            try:
                await runner.execute(action)
            except PlaywrightError as exc:
                error = str(exc)
            found = await page.evaluate(read)
            await browser.close()
            return found, error

    return asyncio.run(run())


def test_pixel_drag_keeps_the_first_letter_of_a_selection() -> None:
    """Rounding the drag end from 363 to 363.52 pixels left the r out of reply."""
    content = STYLE + "<div class=note contenteditable>Send a reply</div>"

    async def prepare(page: Page) -> None:
        # Put the middle of the r between the requested endpoint and the rounded one.
        await page.locator(".note").evaluate(
            """e => {const r = document.createRange();
            r.setStart(e.firstChild, 7); r.setEnd(e.firstChild, 8);
            const box = r.getBoundingClientRect();
            e.style.left = (363.25 - box.left - box.width / 2) + 'px'}"""
        )

    runner = Executor("", "kimi-k3", Tabs([]), None, None)
    drag = runner.read_action("drag 487 20 363 20 reply")
    assert execute_on(content, prepare, drag, "String(getSelection())") == (
        "reply",
        None,
    )


def test_a_triple_click_selects_the_last_paragraph_of_an_editor() -> None:
    async def triple_click(page: Page) -> None:
        await page.mouse.click(30, 100, click_count=3)

    found = execute_on(EDITOR, triple_click, {"action": "type", "text": "New"})
    assert found == (["Meet Monday at 10", "Bring the plan", "New"], None)


def test_reformatting_the_selection_does_not_replace_the_whole_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redrawing the selected word in bold during the focus check erased the whole note."""
    focused_kind = Executor.focused_kind

    async def reformat(self: Executor) -> str:
        focus = await focused_kind(self)
        await self.page.evaluate(
            """document.querySelector('.note p').innerHTML = 'Meet <strong>Monday</strong> at 10'"""
        )
        return focus

    monkeypatch.setattr(Executor, "focused_kind", reformat)
    lines, error = execute_on(
        EDITOR, double_click, {"action": "type", "text": "Tuesday"}
    )
    assert lines == ["Meet Monday at 10", "Bring the plan", "Thanks"]
    assert error


async def select_all(page: Page) -> None:
    await page.mouse.click(30, 20)
    await page.keyboard.press("ControlOrMeta+a")


async def select_all_paragraphs(page: Page) -> None:
    """All of the text, without the line breaks of the HTML around it."""
    await page.mouse.click(30, 20)
    await page.evaluate(
        "()=>{const lines=document.querySelectorAll('.note p');"
        "getSelection().setBaseAndExtent(lines[0].firstChild,0,lines[2].firstChild,6)}"
    )


async def only_click(page: Page) -> None:
    await page.mouse.click(70, 20)


async def double_click(page: Page) -> None:
    await page.mouse.dblclick(90, 20)


async def select_line_break(page: Page) -> None:
    """What a double click beside the line selects on a Mac."""
    await page.mouse.click(700, 20)
    await page.keyboard.press("Shift+ArrowRight")
    assert await page.evaluate("()=>getSelection().toString()") == "\n"


async def clear_selection(page: Page) -> None:
    """A page script can take the caret out of the editor that keeps the focus."""
    await page.mouse.click(30, 20)
    await page.evaluate("()=>getSelection().removeAllRanges()")


@pytest.mark.parametrize(
    "content,prepare",
    [
        (TEXTAREA, select_all),
        (TEXTAREA, only_click),
        (TEXTAREA, select_line_break),
        (EDITOR, select_all),
        (EDITOR.replace("Thanks</p>", "Thanks<br></p>"), select_all),
        (EDITOR, select_all_paragraphs),
        (EDITOR, only_click),
        (EDITOR, clear_selection),
        (STYLE + "<input class=note value='Meet Monday at 10'>", double_click),
        (STYLE + "<div class=note contenteditable><p>Monday</p></div>", double_click),
    ],
    ids=[
        "textarea-all",
        "textarea-none",
        "textarea-line-break",
        "editor-all",
        "editor-all-trailing-break",
        "editor-all-paragraphs",
        "editor-none",
        "editor-no-caret",
        "input-word",
        "editor-only-word",
    ],
)
def test_type_still_replaces_the_whole_field_otherwise(content: str, prepare) -> None:
    read = "()=>{const e=document.querySelector('.note');return (e.value??e.innerText).trim()}"
    keys = "()=>{window.keys=[];document.addEventListener('keydown',e=>keys.push(e.key),true)}"

    async def prepared(page: Page) -> None:
        await prepare(page)
        await page.evaluate(keys)

    found, error = execute_on(
        content,
        prepared,
        {"action": "type", "text": "New"},
        f"()=>[({read})(),keys.includes('a')]",
    )
    assert (found, error) == (["New", True], None)


PICTURE = '<img width=40 height=40 src="data:image/gif;base64,R0lGODlhAQABAAAAACw=">'


@pytest.mark.parametrize(
    "selected", ["Meet</p><p>Monday", PICTURE], ids=["words", "picture"]
)
def test_typing_preserves_unselected_indentation(selected: str) -> None:
    """Replacing the contents after four spaces also erased the spaces."""
    content = (
        STYLE
        + f'<div class=note contenteditable style="white-space:pre-wrap"><p>    {selected}</p></div>'
    )

    async def select_after_spaces(page: Page) -> None:
        await page.focus(".note")
        await page.evaluate(
            """() => {
                const note = document.querySelector('.note'), last = note.lastChild;
                getSelection().setBaseAndExtent(note.firstChild.firstChild, 4, last, last.childNodes.length);
            }"""
        )

    found = execute_on(
        content, select_after_spaces, {"action": "type", "text": "Tuesday"}
    )
    assert found == (["    Tuesday"], None)


@pytest.mark.parametrize(
    "selected, left",
    [
        ("text", ["IMG", "New", "IMG"]),
        ("picture", ["IMG", "MondayNew"]),
        ("all", ["New"]),
    ],
)
def test_a_picture_counts_as_a_part_of_the_text(selected: str, left: list[str]) -> None:
    """A word between two pictures is all of the text, and typing over it took the pictures too."""

    async def select(page: Page) -> None:
        await page.evaluate(
            """selected => {
                const note = document.querySelector('.note'), line = note.firstElementChild, range = document.createRange();
                note.focus();
                if (selected === 'text') range.selectNodeContents(line.childNodes[1]);
                else if (selected === 'picture') range.selectNode(line.lastChild);
                else return document.execCommand('selectAll');
                getSelection().removeAllRanges();
                getSelection().addRange(range);
            }""",
            selected,
        )

    content = (
        f"{STYLE}<div class=note contenteditable><p>{PICTURE}Monday{PICTURE}</p></div>"
    )
    read = """() => {
        const found = [];
        const walk = document.createTreeWalker(document.querySelector('.note'), NodeFilter.SHOW_ALL);
        while (walk.nextNode()) {
            if (walk.currentNode.nodeName === 'IMG') found.push('IMG');
            else if (walk.currentNode.nodeName === '#text') found.push(walk.currentNode.data);
        }
        return found;
    }"""
    found = execute_on(content, select, {"action": "type", "text": "New"}, read)
    assert found == (left, None)


def test_nothing_is_typed_when_the_selection_is_lost_before_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check = Executor.check_text_length

    async def lose_selection(self, *args, **kwargs):
        number = await check(self, *args, **kwargs)
        await clear_selection(self.page)
        return number

    monkeypatch.setattr(Executor, "check_text_length", lose_selection)
    lines, error = execute_on(TEXTAREA, double_click, {"action": "type", "text": "New"})
    assert lines == ["Meet Monday at 10", "Bring the plan", "Thanks"]
    assert error


@pytest.mark.parametrize("content", [TEXTAREA, EDITOR], ids=["textarea", "editor"])
def test_append_leaves_the_selected_word_and_goes_to_the_end(content: str) -> None:
    action = {"action": "append", "text": " all"}
    found = execute_on(content, double_click, action)
    assert found == (["Meet Monday at 10", "Bring the plan", "Thanks all"], None)


@pytest.mark.parametrize(
    "text,line,available",
    [("Tuesday", "Meet Tuesday at 10", None), ("Wednesday", "Meet Monday at 10", 7)],
)
def test_maxlength_counts_the_text_that_stays(
    text: str, line: str, available: int | None
) -> None:
    content = TEXTAREA.replace("<textarea ", "<textarea maxlength=40 ")
    found, error = execute_on(content, double_click, {"action": "type", "text": text})
    assert found == [line, "Bring the plan", "Thanks"]
    if available is None:
        assert error is None
    else:
        assert f"only {available} are available. It was not entered." in error


def test_nothing_is_typed_when_the_focus_leaves_the_selected_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_text_length = Executor.check_text_length

    async def leave(self: Executor, text: str, **kwargs):
        number = await check_text_length(self, text, **kwargs)
        await self.page.focus("input")
        return number

    monkeypatch.setattr(Executor, "check_text_length", leave)
    found, error = execute_on(
        TEXTAREA + "<input value=Anna style='position:fixed;top:500px'>",
        double_click,
        {"action": "type", "text": "Tuesday"},
        "()=>[document.querySelector('input').value,document.querySelector('textarea').value]",
    )
    assert found == ["Anna", "Meet Monday at 10\nBring the plan\nThanks"]
    assert "focus" in error


@pytest.mark.parametrize("command", ["type", "type_json"])
@pytest.mark.parametrize("content", [TEXTAREA, EDITOR], ids=["textarea", "editor"])
def test_a_long_text_over_a_selected_word_is_typed_in_one_go(
    monkeypatch: pytest.MonkeyPatch, content: str, command: str
) -> None:
    """Typed in parts, all but the first would land at the end of the note."""
    lines = ["Meet Monday at 10", "Bring the plan", "Thanks"]
    text = FIRST + REST
    line = f"{command} " + (text if command == "type" else json.dumps(text))
    assert len(line[:75]) > model.TEXT_PART_CHARS

    async def between(page: Page, runner: Executor) -> None:
        assert await page.evaluate(READ_LINES) == lines

    async def check(page, runner, texts, events) -> None:
        assert await page.evaluate(READ_LINES) == [
            f"Meet {text} at 10",
            *lines[1:],
        ]

    pieces = [f"{WORD}\n", line[:75], line[75:] + "\n"]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check, content)


SELECTED = "()=>[String(getSelection()),document.querySelector('.note').innerText]"


@pytest.mark.parametrize(
    "line,selected,error",
    [
        ('select "the plan"', "the plan", None),
        ('select "n"', "", "times"),
        ('select "Thanks\u00a0Saved"', "", "not in the editor"),
    ],
)
def test_select_text_selects_only_a_unique_match(
    monkeypatch: pytest.MonkeyPatch, line: str, selected: str, error: str | None
) -> None:
    """Counting arrow keys, the model marked the wrong span."""
    monkeypatch.setattr(actions, "SELECT_TEXT", True)

    async def nothing(page: Page) -> None:
        pass

    (found, text), message = execute_on(
        EDITOR, nothing, actions.parse_action(line), SELECTED
    )
    assert found == selected
    assert "Bring the plan" in text
    assert message is None if error is None else error in message


# A page that makes each line an editor of its own.
BLOCKS = (
    STYLE
    + """<div class=note><p contenteditable>Meet Monday at 10</p><p contenteditable>Bring the plan</p>
<p contenteditable>Thanks</p></div>"""
)


@pytest.mark.parametrize(
    "focused,text,selected",
    [
        (True, "plan", "plan"),
        (False, "plan", "plan"),
        (True, "n", "n"),
        (True, "an", "an"),
    ],
)
def test_select_text_finds_the_text_in_another_line_editor(
    monkeypatch: pytest.MonkeyPatch, focused: bool, text: str, selected: str
) -> None:
    """The focus stayed on the line just typed into, and the text of the next line was not found."""
    monkeypatch.setattr(actions, "SELECT_TEXT", True)

    async def focus(page: Page) -> None:
        if focused:
            await page.focus("p >> nth=2")

    action = actions.parse_action(f'select "{text}"')
    (found, _), message = execute_on(BLOCKS, focus, action, SELECTED)
    assert (found, message) == (selected, None)


def test_select_text_never_finds_text_in_a_private_editor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answers of select would tell what a private field holds, one guess at a time."""
    monkeypatch.setattr(actions, "SELECT_TEXT", True)
    content = STYLE + (
        "<div class=note><p contenteditable aria-label=Password>hunter2</p>"
        "<p contenteditable>Thanks</p></div>"
    )

    async def focus(page: Page) -> None:
        await page.focus("[aria-label=Password]")

    action = actions.parse_action('select "hunter"')
    (found, _), message = execute_on(content, focus, action, SELECTED)
    assert found == ""
    assert "not in the editor" in message


def test_select_text_is_offered_only_with_its_option() -> None:
    probe = """
import sys
from gateway import config
config.settings = config.from_command_line(sys.argv[1:])
from gateway.executor import actions, prompts
try:
    actions.parse_action('select "a"')
except ValueError:
    print("refused")
print(prompts.SYSTEM_PROMPT)
"""

    def run(*flags: str) -> str:
        return subprocess.check_output(
            [sys.executable, "-c", probe, *flags],
            cwd=Path(__file__).resolve().parent.parent,
            text=True,
        )

    off, on = run(), run("--executor-select-text")
    assert off.startswith("refused\n")
    assert 'select "TEXT"' not in off
    added = [row for row in on.splitlines() if row not in off.splitlines()]
    assert len(added) == 1 and added[0].startswith('select "TEXT"')
    assert on.replace(f"{added[0]}\n", "") == off.removeprefix("refused\n")
