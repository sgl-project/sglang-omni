"""Takes screenshots, and clicks and types in the page."""

from __future__ import annotations

import asyncio
import base64
import datetime
import json
import math
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, contextmanager, suppress
from decimal import Decimal
from os.path import commonprefix
from typing import Literal, Protocol

import httpx
from gateway import config
from gateway.executor.options import (
    ANNOTATE,
    CLIENT,
    DESKTOP,
    MACOS,
    SELECTION_READBACK,
    STYLE,
)
from gateway.executor.page_scripts import (
    ANNOTATE_JS,
    ANY_OPEN_SELECT_JS,
    AREA_PLACES_JS,
    CLICKED_CONTROL_JS,
    FRAME_POINT_JS,
    INNERMOST_JS,
    MARK_JS,
    NON_TEXT_CONTROLS,
    ON_AREA_JS,
    OWN_NAMES_JS,
    PAGE_LINES_JS,
    SAME_ICON_JS,
    STROKES_JS,
)
from gateway.executor.prefill import (
    ADMISSION_RECHECK_MARGIN_S,
    DRAFT_STEPS,
    PREFILL_AT_S,
    FramePrefill,
    HostedDraft,
)
from gateway.executor.prompts import MAX_HOLD_MS, MAX_MOUSE_HOLD_MS
from gateway.executor.requests import is_own_server, request_key
from gateway.executor.screen import (
    CONTROL_NOTES,
    EDITOR_NOTE,
    NO_EFFECT_NOTE,
    OPEN_NOTE,
    OPENING_NOTE,
    REPEATED_BATCHES,
    SAME_SCREEN_NOTE,
    STOPPED_NOTE,
    WAITED_NOTE,
    NormalizedRegion,
    ScreenSample,
    changed_blocks,
    comparable_previous,
    history_parts,
    left_line,
    looks_same,
    no_effect,
    ordinary_settle_ready,
    sequence_feedback,
)
from gateway.executor.tabs import DOWNLOAD_STARTED, Tabs
from playwright.async_api import ElementHandle
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

NUMBER_KEYS = str.maketrans("０１２３４５６７８９．－＋−", "0123456789.-+-")
NUMBER_VALUE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
FIELD_LIMITS = (
    "field=>!field||field.matches('body,html')?[]:"
    "field.matches('input[type=number]:read-write')?['input','number']:"
    "field.matches('input,textarea')&&field.maxLength>=0&&"
    "['text','search','url','tel','email','password','textarea'].includes(field.type)"
    "?[field.localName,field.maxLength,field.value.length,"
    "field.selectionStart===null?field.ownerDocument.getSelection().toString().length:field.selectionEnd-field.selectionStart]"
    ":[field.localName]"
)
READ_NUMBER = (
    "field=>field.isConnected&&field.ownerDocument.hasFocus()&&field.getRootNode().activeElement===field"
    "&&field.matches('input[type=number]:read-write')?[field.value,field.ownerDocument.getSelection().toString()]:null"
)
HOLDS_CODE = """(field, code) => {
    const root = field.getRootNode();
    const boxes = [...(field.form || root).querySelectorAll('input[type=number]')];
    const values = boxes.slice(boxes.indexOf(field)).map(box => box.value);
    return boxes.length > 1 && values.some((_, i) => values.slice(0, i + 1).join('') === code);
}"""

# Playwright knows these names only in this case, and the model writes them in lower case too.
BROWSER_KEYS: dict[str, str] = {
    key_name.lower(): key_name
    for key_name in (
        *"Alt Control Meta Shift Backspace Delete Enter Escape Space Tab".split(),
        *"ArrowDown ArrowLeft ArrowRight ArrowUp End Home PageDown PageUp".split(),
        *(f"F{number}" for number in range(1, 13)),
    )
} | {
    "cmd": "ControlOrMeta",
    "command": "ControlOrMeta",
    "ctrl": "Control",
    "down": "ArrowDown",
    "esc": "Escape",
    "left": "ArrowLeft",
    "return": "Enter",
    "right": "ArrowRight",
    "up": "ArrowUp",
}
# Select all, copy, paste, cut and undo. A model writes them with Control, which does none of them in a page on a Mac.
MAC_EDIT_KEYS = frozenset("acvxz")
# What Shift makes of each key of the US keyboard that Playwright presses.
SHIFTED_KEYS = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz`1234567890-=[]\\;',./",
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ~!@#$%^&*()_+{}|:"<>?',
)
# The keys of the browser's own Back, Forward and Reload. The page does not see them, so a press alone does nothing.
PAGE_KEYS = {
    **dict.fromkeys(("alt+arrowleft", "meta+[", "browserback"), "go_back"),
    **dict.fromkeys(("alt+arrowright", "meta+]", "browserforward"), "go_forward"),
    **dict.fromkeys(("f5", "meta+r", "control+r", "browserrefresh"), "reload"),
}
# Note (Jiaxin Deng): in a real browser the typing after these goes to its find bar, address bar or new tab, not the page.
BROWSER_FIELD_KEYS = frozenset(
    ("f3", "f6", "alt+d")
    + tuple(f"meta+{key}" for key in "fgklnt")
    # On a Mac, Control+k, Control+n and Control+t edit the text or move the caret.
    + tuple(
        f"control+{key}" for key in ("fgl" if sys.platform == "darwin" else "fgklnt")
    )
)
WATCH_KEYS_JS = (
    "()=>{let last;const see=e=>{if(!/^(Control|Meta|Alt|Shift)$/.test(e.key))last=e};addEventListener('keydown',see,true);"
    "return ()=>{removeEventListener('keydown',see,true);return last?last.defaultPrevented:null}}"
)
# Whether the page asks before it is left, as one with unsaved text does.
LEAVE_ASKS = "(()=>{const e=document.createEvent('BeforeUnloadEvent');e.initEvent('beforeunload',false,true);dispatchEvent(e);return e.defaultPrevented||!!e.returnValue})()"
EDITS_TEXT_OR_FRAME = (
    "(e=>e?.matches('iframe,frame')?e:"
    "!!e&&(e.isContentEditable||e.matches('textarea,input:not([type=checkbox],[type=radio],[type=button],[type=submit],[type=range])')))"
    f"(({INNERMOST_JS})([]))"
)
# The order of day and month in the dates the browser shows.
DATE_ORDER = (
    "new Intl.DateTimeFormat(navigator.language).formatToParts(new Date(2006,0,2))"
    ".map(p=>p.type).filter(t=>t=='day'||t=='month')"
)
TIME_FIELD_FORMS = {
    "date": "2026-03-05",
    "time": "14:30",
    "datetime-local": "2026-03-05 14:30",
    "month": "2026-03",
    "week": "2026-W10",
}
# Whether the element with the focus takes text ("text"), is pressed instead ("press"), or only the page can show it ("").
# Note (Jiaxin Deng): a closed shadow root or a frame hides its field, and a canvas may draw the keys late.
FOCUS_JS = (
    "e=>{const press='[role=button],[role=link],[role=tab],[role=switch],[role=checkbox],[role=radio],[role^=menuitem],a,summary';"
    f"if(e.isContentEditable||e.ownerDocument.designMode==='on')return 'text';if(e.matches('{NON_TEXT_CONTROLS}'))return 'press';"
    "if(e.matches('[role=combobox],[aria-haspopup=listbox],[role=listbox],[role=option],[role=textbox],[role=searchbox]'))return 'text';"
    "if(e.matches(press))return 'press';if(e.matches('input,textarea'))return e.readOnly?'':'text';"
    "return e.matches('canvas,iframe,frame,embed,object')||e.localName.includes('-')&&!e.shadowRoot"
    "||e.querySelector('canvas:hover')?'text':''}"
)
NOT_TYPED = "nothing was typed"
# Note (Jiaxin Deng): a dialog often moves the focus to its field only when it has faded in, 0.3 s after the click.
REACTION_S = 0.6
# How long a number field stays read-only for a scroll when the page does not hear the wheel.
WHEEL_WAIT_MS = 300
# Note (Jiaxin Deng): macOS springs a page back after a scroll past its end, for about 0.3 s, and scrollY does not show it.
EDGE_BOUNCE_S = 0.35 if sys.platform == "darwin" else 0
# A snapping list can keep moving after the first painted frame. A two-card carousel took up to 351 ms more.
SNAP_WAIT_MS = 400
SCROLL_FRAME_JS = """()=>{
  const watch=new AbortController(), options={capture:true,signal:watch.signal};
  let moving, edge, wheel, path, scroller, resolve;
  const finish=()=>{clearTimeout(timer);watch.abort();resolve?.(edge)};
  let timer=setTimeout(finish,1000);
  document.addEventListener("wheel",e=>{wheel=e;path=e.composedPath()},{...options,once:true,passive:true});
  document.addEventListener("scroll",({target})=>{
    if(!path?.includes(target))return;
    if(scroller!==document)scroller=target;
    if(moving)return;
    const element=target===document?document.scrollingElement:target;
    if(element&&getComputedStyle(element).scrollSnapType!=="none")moving=target;
  },options);
  document.addEventListener("scrollend",({target})=>{
    if(target!==moving)return;
    moving=null;
    if(edge!==undefined)finish();
  },options);
  const wait=([bounce,limit])=>new Promise(done=>{
    resolve=done;
    requestAnimationFrame(()=>requestAnimationFrame(()=>{
      const last=document.documentElement.scrollHeight-innerHeight;
      // At a vertical limit a passive carousel can still move sideways while the page bounces.
      const inner=scroller&&scroller!==document&&(wheel.defaultPrevented||
        (["auto","scroll"].includes(getComputedStyle(scroller).overflowY)&&
          (wheel.deltaY<0?scroller.scrollTop>0:scroller.scrollTop+scroller.clientHeight<scroller.scrollHeight)));
      edge=!inner&&last>1&&(scrollY<=0||scrollY>=last-1);
      if(!moving||(edge&&bounce))return finish();
      clearTimeout(timer);
      timer=setTimeout(finish,limit);
    }));
  });
  return {wait,finish};
}"""
# Whether the wheel would step the focused field: Chromium does that to a number field under the pointer and leaves the page where it is.
TAKES_WHEEL_JS = "e=>e.matches('input[type=number]:hover:read-write')"
# Makes it read-only, which the wheel leaves alone, and listens for the wheel in its window.
HOLD_NUMBER_JS = """e=>{
  e.readOnly=true;
  return {heard:new Promise(done=>addEventListener('wheel',()=>setTimeout(done,0),{capture:true,once:true,passive:true}))};
}"""
# Writable again once the page has had the wheel: made writable at once, the field was still stepped.
RELEASE_NUMBER_JS = """async(e,[wheel,ms])=>{
  await Promise.race([wheel.heard,new Promise(done=>setTimeout(done,ms))]);
  e.readOnly=false;
}"""
# Browser mode: CLICK_MARK=1 leaves a ring where the last click landed, for the user and the next screenshot.
CLICK_MARK = os.environ.get("CLICK_MARK") == "1" and not DESKTOP
SETTLE_S = 0.4
DRAG_START_PX = 4
# How long the first, second and later waits that bring nothing watch the screen for a change.
WATCH_S = (0, 5, 10)
WATCH_POLL_S = 0.5
# What changed and then rests this long is news; a clock never does.
WATCH_REST_S = 1.5
WATCH_LEARN_S = 2.5
PEN_SHOWN_EVERY_S = 1 / 30
# note (Songyi Li): Allow a frame or a short timer to advance focus without a long pause on a standalone field.
AUTO_ADVANCE_TIMEOUT_MS = 60
# A page that has changed, waits for no answer and looks the same here as at the last early frame gets no more time. Of 245 clicks on 24 public sites, 73 ended here, and one of them showed something else at 0.4 s.
ANSWERED_AT_S = 0.25

# The key a page expects for "add this one": on a Mac, Playwright's Control would be a right click.
CLICK_KEYS = {
    **dict.fromkeys(("control", "ctrl", "command", "cmd", "meta"), "ControlOrMeta"),
    **dict.fromkeys(("alt", "option"), "Alt"),
    "shift": "Shift",
}


def shortcut_key_names(shortcut: str) -> list[str]:
    """Trim key names but keep a literal space as the final key in "Shift+ "."""
    *prefix, key = shortcut.split("+")
    names = [part.strip() for part in prefix]
    names.append(key.strip() or key)
    return names


def is_another_view(before: list[str], gone: list[str]) -> bool:
    return len(gone) * 2 > len(before)


def page_change(before: list[str] | None, now: list[str] | None) -> str:
    """The note on which text the last actions brought up and took away, or an empty string."""
    if before is None or now is None:
        return ""
    else:
        old, new = set(before), set(now)
        appeared = [line for line in now if line not in old]
        gone = [line for line in before if line not in new]
    if is_another_view(before, gone):
        # Another page or view: that all of the old one is gone says nothing.
        gone = []
    else:
        pass
    return "   ".join(
        f"{title}: {text[:PAGE_CHANGE_CHARS]}{'...' * (len(text) > PAGE_CHANGE_CHARS)}"
        for title, text in (
            ("NEW ON THE PAGE", " | ".join(appeared)),
            ("GONE FROM THE PAGE", " | ".join(gone)),
        )
        if text
    )


PAGE_CHANGE_CHARS = 300


def repeat_key(line: str) -> str:
    """Ignore page updates, intermittent caret loss and how a download ended when counting identical clicks."""
    line = re.split(r"   (?:NEW ON|GONE FROM) THE PAGE: ", line, maxsplit=1)[0]
    action, feedback = history_parts(line)
    if feedback.startswith(EDITOR_NOTE):
        return f"{action}   {NO_EFFECT_NOTE}{feedback[len(EDITOR_NOTE):]}"
    elif feedback.startswith(DOWNLOAD_STARTED):
        return f"{action}   {feedback.partition('   ')[0]}"
    else:
        return line


def changed_line(history: list[str]) -> int:
    """Which line of the history the page change belongs to: the last action, not a done that waits for confirmation or a progress message."""
    # Note (Wilson Zheng): with the change on the line of the done, the model clicked again for a request that one click had finished.
    index = -1
    while -index < len(history) and history[index].startswith(("done   ", "progress ")):
        index -= 1
    return index


def normalize_shortcut(shortcut: str, *, desktop: bool) -> str:
    if desktop:
        return shortcut
    else:
        *held, key = (
            BROWSER_KEYS.get(name.lower(), name)
            for name in shortcut_key_names(shortcut)
        )
        if (
            sys.platform == "darwin"
            and key.lower() in MAC_EDIT_KEYS
            and "Control" in held
            and set(held) <= {"Control", "Shift"}
        ):
            held = ["ControlOrMeta" if name == "Control" else name for name in held]
        else:
            pass
        return "+".join((*held, key))


async def page_move(page: Page, shortcut: str) -> str | None:
    """Which of go_back, go_forward and reload the browser does on shortcut, or None: on the desktop, for any other key, and for Alt with an arrow key in a field, which moves the caret by a word on a Mac."""
    if DESKTOP:
        return None
    else:
        name = normalize_shortcut(shortcut, desktop=False).lower()
    move = PAGE_KEYS.get(name.replace("controlormeta", "meta"))
    if not move or "arrow" not in name:
        return move
    else:
        frame = page.main_frame
    try:
        async with asyncio.timeout(1):
            while frame is not None:
                handle = await frame.evaluate_handle(EDITS_TEXT_OR_FRAME)
                try:
                    element = handle.as_element()
                    if element is None:
                        return None if await handle.json_value() else move
                    else:
                        frame = await element.content_frame()
                finally:
                    await handle.dispose()
    except TimeoutError:
        raise PlaywrightError("The frame did not answer") from None
    raise PlaywrightError("The focused frame is no longer available")


async def has_page(page: Page, move: str) -> bool:
    """Whether the history of the tab has a page for go_back or go_forward. Playwright returns nothing both for none and for a step inside a page."""
    session = await page.context.new_cdp_session(page)
    try:
        history = await session.send("Page.getNavigationHistory")
    finally:
        await session.detach()
    entries, index = history["entries"], history["currentIndex"]
    if move == "go_back":
        # The empty page a tab starts with is not one the user was on.
        return index > 0 and entries[index - 1]["url"] != "about:blank"
    else:
        return index < len(entries) - 1


def time_field_value(kind: str, text: str, order: list[str]) -> str | None:
    """text as the value of a date, time, datetime-local, month or week field, or None when it cannot be read as one. order is that of day and month in the dates the browser shows, for a date that does not start with the year."""
    text = text.strip()
    try:
        if kind == "date":
            if found := re.fullmatch(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})\D*", text):
                year, month, day = map(int, found.groups())
            elif found := re.fullmatch(r"(\d{1,2})\D+(\d{1,2})\D+(\d{4})", text):
                first, second, year = map(int, found.groups())
                month, day = (first, second) if order[0] == "month" else (second, first)
            else:
                return None
            return datetime.date(year, month, day).isoformat()
        elif kind == "time":
            found = re.fullmatch(
                r"(\d{1,2})[:.：](\d{2})(?::(\d{2}))?\s*(?:([ap])\.?m\.?)?",
                text,
                re.IGNORECASE,
            )
            if not found:
                return None
            else:
                hour, minute, second = (int(part or 0) for part in found.groups()[:3])
            half = (found.group(4) or "").lower()
            if half and not 1 <= hour <= 12:
                return None
            elif half:
                hour = hour % 12 + (12 if half == "p" else 0)
            else:
                pass
            clock = datetime.time(hour, minute, second)
            return clock.isoformat("seconds" if second else "minutes")
        elif kind == "datetime-local":
            found = re.fullmatch(
                r"(.*?\d)(?:[T\s]+|[,，]\s*)(\d{1,2}[:.：]\d{2}.*)", text
            )
            day = found and time_field_value("date", found.group(1), order)
            clock = found and time_field_value("time", found.group(2), order)
            return f"{day}T{clock}" if day and clock else None
        elif kind == "month":
            found = re.fullmatch(r"(\d{4})\D+(\d{1,2})\D*", text)
            if not found:
                return None
            else:
                year, month = map(int, found.groups())
            return datetime.date(year, month, 1).isoformat()[:7]
        else:
            # A week the year does not have, as 2025-W53, would empty the field.
            found = re.fullmatch(r"(\d{4})-W(\d{2})", text)
            if not found:
                return None
            else:
                datetime.date.fromisocalendar(
                    int(found.group(1)), int(found.group(2)), 1
                )
            return text
    except ValueError:
        return None


async def fill_time_field(
    page: Page,
    text: str,
    focused: ElementHandle | None = None,
    *,
    routed_by: BrowserActions | None = None,
    press: asyncio.Event | None = None,
) -> bool:
    """Sets a focused date or time field to text and reports whether the focus is in one. Typed keys go to its parts in the order the browser shows them, so 2026-03-05 became the year 60305 and 2:30 PM became 23:00."""
    if DESKTOP:
        return False
    owned_handle = None
    if routed_by is not None:
        generation = routed_by.may_act.generation
        target = routed_by.tabs.typing_target
        focused = await routed_by.answered(routed_by.innermost())
    elif focused is None:
        owned_handle = await page.evaluate_handle("document.activeElement")
        focused = owned_handle.as_element()
    else:
        pass
    try:
        if focused is None:
            return False
        kind = await focused.evaluate("e=>e.matches('input:read-write')?e.type:''")
        if kind not in tuple(TIME_FIELD_FORMS):
            return False
        value = time_field_value(kind, text, await page.evaluate(DATE_ORDER))
        if value is None:
            # As a failed step the model sees it and rewrites the line.
            raise PlaywrightError(
                f"this is a {kind} field; type it as {TIME_FIELD_FORMS[kind]}"
            )
        if routed_by is not None:
            # note (shichangs): A fill would move focus back to a field the user left while its date format was being read.
            active = await routed_by.answered(
                focused.evaluate(
                    "(e,kind)=>e.type===kind&&e.matches(':focus:read-write')&&e.ownerDocument.hasFocus()",
                    kind,
                )
            )
            routed_by.check_typing(page, generation)
            if not active or routed_by.tabs.typing_target != target:
                raise PlaywrightError(
                    "The field changed before typing the date or time"
                )
            else:
                pass
        else:
            check_dispatch(press)
        await focused.fill(value, timeout=5000)
        # The picker would stay over the controls below it.
        if await focused.evaluate(
            "e=>CSS.supports('selector(:open)')&&e.matches(':open')"
        ):
            await focused.press("Escape")
        else:
            pass
        return True
    finally:
        if owned_handle is not None:
            with suppress(PlaywrightError):
                await owned_handle.dispose()


async def find_open_select(page: Page) -> ElementHandle | None:
    """Return an open native select in any frame or open shadow root, if any."""
    try:
        async with asyncio.timeout(1):
            for frame in page.frames:
                try:
                    handle = await frame.evaluate_handle(ANY_OPEN_SELECT_JS)
                except PlaywrightError:
                    continue
                element = handle.as_element()
                if element is not None:
                    return element
                else:
                    with suppress(PlaywrightError):
                        await handle.dispose()
    except TimeoutError:
        return None
    return None


async def page_handles(
    page: Page, shortcut: str, press: asyncio.Event | None = None
) -> bool:
    """Press shortcut and tell whether the page or one of its frames kept it from the browser.

    A key that no frame saw was taken by a listener of the page before ours, or its frame is gone.
    """
    watches = await asyncio.gather(
        *(
            asyncio.wait_for(frame.evaluate_handle(WATCH_KEYS_JS), 1)
            for frame in page.frames
        ),
        return_exceptions=True,
    )
    try:
        check_dispatch(press)
        await page.keyboard.press(shortcut)
    finally:
        handled = await asyncio.gather(
            *(
                asyncio.wait_for(watch.evaluate("read=>read()"), 1)
                for watch in watches
                if not isinstance(watch, BaseException)
            ),
            return_exceptions=True,
        )
    return False not in handled


def check_dispatch(press: asyncio.Event | None) -> None:
    if press is not None and not press.is_set():
        raise PlaywrightError("Action interrupted by user input")
    else:
        pass


async def press_shortcut(
    page: Page, shortcut: str, press: asyncio.Event | None = None
) -> str | None:
    """Release keys Playwright pressed before it rejected an unknown key. Returns go_back, go_forward or reload when the key did that."""
    shortcut = normalize_shortcut(shortcut, desktop=DESKTOP)
    move = await page_move(page, shortcut)
    check_dispatch(press)
    if move:
        if move != "reload" and not await has_page(page, move):
            # As a failed step the model sees that the page stayed.
            raise PlaywrightError(
                f"there is no page to go {move.removeprefix('go_')} to"
            )
        else:
            check_dispatch(press)
            await getattr(page, move)(wait_until="domcontentloaded", timeout=15000)
            return move
    else:
        pass
    *held, key = shortcut.split("+")
    if not DESKTOP and "Shift" in held and len(key) == 1:
        # Playwright presses one character as it is written, so Shift+g reached the page as g with Shift held, which no keyboard sends: a shortcut on G did not run and a field got g.
        shortcut = "+".join((*held, key.translate(SHIFTED_KEYS)))
    else:
        pass
    handled = True
    try:
        if not DESKTOP and not held and key == "Escape":
            field = await find_open_select(page)
            if field is not None:
                try:
                    # On macOS Escape leaves a native picker open; Tab dismisses it without
                    # firing the editor's Escape keyup handler. Focus the select again so
                    # Enter cannot activate the control after it.
                    check_dispatch(press)
                    await field.press("Tab")
                    with suppress(PlaywrightError):
                        await field.focus()
                finally:
                    with suppress(PlaywrightError):
                        await field.dispose()
            else:
                check_dispatch(press)
                await page.keyboard.press(shortcut)
        elif (
            not DESKTOP
            and shortcut.lower().replace("controlormeta", "meta").replace("shift+", "")
            in BROWSER_FIELD_KEYS
        ):
            handled = await page_handles(page, shortcut, press)
        else:
            await page.keyboard.press(shortcut)
    except PlaywrightError:
        # Note (BreezyB1n): a leading + is a literal key. Key-up rejects the same unknown name, so stop there.
        while not DESKTOP and (separator_index := shortcut.find("+", 1)) != -1:
            try:
                await page.keyboard.up(shortcut[:separator_index])
            except PlaywrightError:
                break
            shortcut = shortcut[separator_index + 1 :]
        raise
    if not handled:
        # Note (Jiaxin Deng): the focus stays in the page, so the search text and Enter after this would submit its form.
        raise PlaywrightError(
            "there is no find bar, address bar or new tab to type in here; "
            "scroll to look for something, or use goto URL"
        )
    else:
        pass


@asynccontextmanager
async def released_on_cancel(page: Page | Tabs) -> AsyncIterator[None]:
    """Playwright drops a cancelled press("Control+a") between its key events, so Control stays down for the next input."""
    try:
        yield
    except asyncio.CancelledError:
        if not DESKTOP:
            if isinstance(page, Tabs):
                page = page.page
            keys = ("Control", "Shift", "Alt", "Meta")
            releases = asyncio.gather(
                *(page.keyboard.up(key) for key in keys), return_exceptions=True
            )
            # A page busy in a script must not hold up the stop; the keys are released when it answers.
            await asyncio.wait([releases], timeout=0.25)
        raise


def check_hold_time(milliseconds: int) -> None:
    if not 0 < milliseconds <= MAX_HOLD_MS:
        raise PlaywrightError(f"hold takes 1 to {MAX_HOLD_MS} milliseconds")


class ObservationCapture(Protocol):
    async def capture(self, deadline: float) -> ScreenSample | None: ...


class NativeObservationInvalidated(PlaywrightError):
    """The observed native target changed before capture completed."""


class UserActed(PlaywrightError):
    """The user clicked, typed or scrolled, so the screen may not be the one that the action was planned on."""

    def __init__(self) -> None:
        super().__init__(
            "The user clicked, typed or scrolled at the same time, so this was cut short; look again"
        )


class OwnedNativeObservation:
    """Record the stream generation before attempting an observation."""

    def __init__(self, capture, owner, generation: int):
        self.capture_source = capture
        self.owner = owner
        self.generation = generation

    def __getattr__(self, name):
        return getattr(self.capture_source, name)

    async def capture(
        self, deadline: float, *, required: bool = False
    ) -> ScreenSample | None:
        if self.owner.page.screen_stream.generation == self.generation:
            self.owner.capture_generation = self.generation
        return await self.capture_source.capture(deadline, required=required)


async def capture_viewport(
    page: Page, timeout_ms: float | None = None
) -> tuple[bytes, float]:
    """Return the visible JPEG and the number of image pixels per CSS pixel."""
    if config.settings.browser_profile and STYLE != "tick":
        timeout_s = timeout_ms / 1000 if timeout_ms is not None else 30
        deadline = time.monotonic() + timeout_s
        try:
            async with asyncio.timeout(timeout_s):
                # The gateway's desktop browser context uses device scale 1.
                zoom, scrolled = await page.evaluate(
                    "[window.devicePixelRatio, window.scrollX || window.scrollY]"
                )
                if zoom != 1 and scrolled:
                    # Playwright clips at the CSS scroll offset. Chromium expects image pixels.
                    session = await page.context.new_cdp_session(page)
                    try:
                        frame = await session.send(
                            "Page.captureScreenshot",
                            {"format": "jpeg", "quality": 70},
                        )
                        return base64.b64decode(frame["data"]), zoom
                    finally:
                        await session.detach()
                else:
                    timeout_ms = (
                        None
                        if timeout_ms is None
                        else (deadline - time.monotonic()) * 1000
                    )
        except TimeoutError:
            raise PlaywrightError("Viewport capture timed out") from None
    else:
        zoom = 1.0
    if timeout_ms is None:
        return await page.screenshot(type="jpeg", quality=70), zoom
    elif timeout_ms <= 0:
        raise PlaywrightError("Viewport capture timed out")
    else:
        return await page.screenshot(type="jpeg", quality=70, timeout=timeout_ms), zoom


class WaitCapture:
    """A single-attempt capture, with navigation tracked until handoff."""

    def __init__(self, page: Page, tab_generation: int, permission: int):
        self.page = page
        self.tab_generation = tab_generation
        self.permission = permission
        self.revision = 0
        self.capture_revision = -1
        self.started_at = 0.0
        self.browser_zoom = 1.0

    @contextmanager
    def track(self):
        def navigated(frame):
            if frame == self.page.main_frame:
                self.revision += 1

        self.page.on("framenavigated", navigated)
        try:
            yield
        finally:
            self.page.remove_listener("framenavigated", navigated)

    async def capture(self, deadline: float) -> ScreenSample | None:
        revision = self.revision
        remaining_ms = (deadline - time.monotonic()) * 1000
        if remaining_ms <= 0:
            return None
        try:
            await self.page.wait_for_load_state(
                "domcontentloaded", timeout=remaining_ms
            )
            started_at = time.monotonic()
            remaining_ms = (deadline - started_at) * 1000
            if remaining_ms <= 0 or self.revision != revision:
                return None
            jpeg, self.browser_zoom = await capture_viewport(self.page, remaining_ms)
        except PlaywrightError:
            return None
        if self.revision != revision:
            return None
        self.started_at, self.capture_revision = started_at, revision
        return ScreenSample(jpeg)

    def reusable(self, page: Page, tab_generation: int, permission: int) -> bool:
        return (
            page is self.page
            and not page.is_closed()
            and self.tab_generation == tab_generation
            and self.permission == permission
            and self.revision == self.capture_revision
            and 0 <= time.monotonic() - self.started_at <= 0.1
        )


class GridCellLocked(PlaywrightError):
    """The focused grid input is read-only or disabled."""


class TextTooLong(PlaywrightError):
    """The focused field cannot take this text without truncating it."""


class SecondClickSkipped(PlaywrightError):
    """The first click went through and may already have had an effect."""


async def height_above_page(page: Page) -> float | None:
    """The height of the browser's own bars. None when the page does not tell it."""
    # Note (Jiaxin Deng): outerHeight - innerHeight is wrong, as Playwright keeps the size of the page whatever the window's is.
    for _ in range(2):
        try:
            async with asyncio.timeout(2):
                await page.evaluate(
                    "addEventListener('mousemove',e=>window.sgliveAbove=e.screenY-e.clientY-screenY,{capture:true,once:true})"
                )
                await page.mouse.move(1, 1)
                return await page.evaluate("window.sgliveAbove")
        except PlaywrightError:
            # A start page can send the browser on to another one.
            with suppress(PlaywrightError, TimeoutError):
                async with asyncio.timeout(2):
                    await page.wait_for_load_state()
        except TimeoutError:
            return None
    return None


EMPTY_DRAFT = (
    "!!e?.matches(':is(input:not([type]),input[type=text],textarea):read-write"
    ":not([maxlength],[inputmode],[pattern],[autocomplete])')&&!e.value"
)

# Whether a part of a multi-line text is selected, and not all of it. A range also reads the line breaks of the HTML
# around the paragraphs, which a selection of everything leaves out. A double click beside a line of a textarea selects
# only its line break. Pictures and the like are no text, so they are counted.
PART_SELECTED_JS = (
    "(e=>{let part='',all='',chosen=0,held=0,s;"
    "if(e?.matches('textarea'))[part,all]=[e.value.slice(e.selectionStart,e.selectionEnd),e.value];"
    "else if(e?.isContentEditable){s=e.getRootNode().getSelection?.()||e.ownerDocument.getSelection();"
    "if(e.contains(s.anchorNode)&&e.contains(s.focusNode)){"
    "const r=e.ownerDocument.createRange();r.selectNodeContents(e);[part,all]=[`${s.getRangeAt(0)}`,`${r}`];"
    "const things=[...e.querySelectorAll('img,svg,video,audio,canvas,iframe,object,embed,hr,input')];"
    "held=things.length;chosen=things.filter(n=>s.getRangeAt(0).intersectsNode(n)).length}}"
    "if(!part.trim()&&!chosen)return false;"
    "if(part.trim()!==all.trim()||chosen!==held)return true;"
    # A full selection can omit a trailing line break in innerText, but includes visible indentation.
    "return !!s&&part!==all&&s.toString().replaceAll('\\n','')!==e.innerText.replaceAll('\\n','')})"
)

SELECTION_KEY = re.compile(
    r"shift\+(.+\+)?(arrow\w+|home|end|page\w+)|(control|meta|controlormeta)\+a",
    re.IGNORECASE,
)
# The selected text and whether only part of the field is selected. None outside a textarea or an editor.
SELECTION_JS = (
    "(e=>{let text;"
    "if(e.matches('textarea'))text=e.value.slice(e.selectionStart,e.selectionEnd);"
    "else if(e.isContentEditable){const s=e.getRootNode().getSelection?.()||e.ownerDocument.getSelection();"
    "if(!e.contains(s.anchorNode)||!e.contains(s.focusNode))return null;text=`${s}`}"
    "else return null;"
    f"return [text,{PART_SELECTED_JS}(e)]}})"
)
# Both ends of a long selection are kept, as a wrong range shows at an end.
SELECTION_END_CHARACTERS = 100


class BrowserActions:
    """The part of the executor that sees and acts."""

    dispatch_permission: asyncio.Event | None = None

    def native_observation(self, target, permission, is_current):
        generation = self.page.screen_stream.generation
        return OwnedNativeObservation(
            self.page.observation(target, permission, is_current), self, generation
        )

    async def observe_settle(
        self,
        capture: ObservationCapture,
        origin: ScreenSample,
        region: NormalizedRegion | None,
        probe_at: float,
        deadline: float,
        *,
        preview_sample: ScreenSample | None = None,
    ) -> ScreenSample | None:
        await asyncio.sleep(max(0, probe_at - time.monotonic()))
        remaining = deadline - time.monotonic()
        if remaining > 0:
            try:
                async with asyncio.timeout(remaining):
                    sample = await capture.capture(deadline)
            except TimeoutError:
                sample = None
            if sample is not None:
                sample.inherit_features_from(preview_sample)
            if (
                sample is not None
                and ordinary_settle_ready(origin, sample, region)
                and time.monotonic() < deadline
            ):
                return sample
            else:
                pass
        else:
            pass
        await asyncio.sleep(max(0, deadline - time.monotonic()))
        return None

    async def native_settle(
        self,
        capture,
        origin,
        region,
        started,
        deadline,
        task,
        history,
        previous_shot,
        clicked_at,
        last_batch,
        repetitions,
        trailing_history,
        previous_controls=None,
        last_fence=None,
        observed_wait=False,
        held_proposal=False,
    ) -> ScreenSample | None:
        """Share each native observation between release detection and draft admission."""
        probe = started + ANSWERED_AT_S
        if deadline <= probe + 0.05:
            await self.emit({"type": "observation_timing", "outcome": "no_release"})
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            return None
        times = {probe} if origin is not None else set()
        if self.prefill:
            offsets = self.prefill.frames_at_s
            if not self.prefill.waits_for_still_page:
                offsets = () if origin is not None else offsets[:1]
            times.update(
                started + offset
                for offset in offsets
                if started + offset < deadline - 0.05
            )
        previous_preview = None
        hosted_sent = False
        stop_preview_captures = False
        for at in sorted(times):
            if (hosted_sent or stop_preview_captures) and (
                origin is None or at != probe
            ):
                continue
            await asyncio.sleep(max(0, at - time.monotonic()))
            if time.monotonic() >= deadline - 0.05:
                break
            sample = await capture.capture(deadline)
            if sample is None:
                await self.emit(
                    {"type": "observation_timing", "outcome": capture.last_outcome}
                )
                break
            sample.inherit_features_from(previous_preview)
            if getattr(sample, "timestamp_kind", None) == "capture_started":
                stop_preview_captures = True
            if (
                origin is not None
                and at >= probe
                and ordinary_settle_ready(origin, sample, region)
            ):
                await self.emit(
                    {
                        "type": "observation_timing",
                        "outcome": "released",
                        "acquired_ns": int(capture.started_at * 1e9),
                        "published_ns": int(capture.published_at * 1e9),
                    }
                )
                return sample
            if self.prefill and not hosted_sent and deadline - time.monotonic() >= 0.05:
                stable = (
                    previous_shot is not None
                    and previous_shot.data != sample.data
                    and previous_preview is not None
                    and previous_preview.data == sample.data
                )
                if not self.prefill.waits_for_still_page or stable:
                    comparison, _ = comparable_previous(
                        previous_shot,
                        ScreenSample(sample.data),
                        previous_controls,
                        capture.controls,
                        capture.target == last_fence,
                    )
                    note = await self.screen_note(
                        sample,
                        comparison,
                        history,
                        clicked_at,
                        last_batch,
                        0 if held_proposal else repetitions,
                        observed_wait=observed_wait,
                    )
                    seen = history.copy()
                    if seen and note:
                        seen[-1] += f"   {note}"
                    seen.extend(trailing_history)
                    body = await self.step_request(
                        task, seen, sample.data, controls=capture.controls
                    )
                    if capture.reusable(capture.target, capture.permission):
                        self.prefill.warm(body)
                        hosted_sent = self.prefill.waits_for_still_page
            previous_preview = sample
        await asyncio.sleep(max(0, deadline - time.monotonic()))
        await self.emit({"type": "observation_timing", "outcome": "no_release"})
        return None

    async def stop_loading(self) -> bool:
        """The browser's own stop button; whether it was pressed. While a site does not answer, screenshots and page.evaluate wait for it."""
        page = self.page
        try:
            await asyncio.wait_for(page.evaluate("1"), timeout=0.25)
            # The page can be used, and stopping would cancel its own requests, such as a save.
            return False
        except asyncio.TimeoutError:
            pass
        except PlaywrightError:
            return False

        late = sent = False

        async def send() -> None:
            nonlocal sent
            session = await page.context.new_cdp_session(page)
            try:
                # By now the next request may be opening a page, and the stop would cancel that.
                if not late and not self.is_superseded:
                    # The reply may come after the wait below has ended.
                    sent = True
                    await session.send("Page.stopLoading")
                else:
                    pass
            finally:
                await session.detach()

        sending = asyncio.ensure_future(send())
        sending.add_done_callback(lambda done: done.cancelled() or done.exception())
        await asyncio.wait([sending], timeout=0.25)
        late = True
        return sent

    async def capture(self) -> bytes:
        if MACOS:
            target = self.page.foreground()
            generation = self.page.screen_stream.generation
            self.page.check(target)
            if self.page.screen_stream.generation == generation:
                self.capture_generation = generation
            shot = await self.page.screenshot(target=target)
            self.page.check(target)
            return shot
        else:
            pass
        await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        jpeg, self.browser_zoom = await capture_viewport(self.page, 2000)
        return jpeg

    async def screenshot(self, may_stop_loading: bool = True) -> bytes:
        if MACOS:
            generation = self.page.screen_stream.generation
            if self.page.screen_stream.generation == generation:
                self.capture_generation = generation
            return await self.page.screenshot()
        if DESKTOP or MACOS:
            return await self.page.screenshot()
        # A capture that lands in the middle of a navigation fails; the page is capturable again shortly after.
        for _ in range(10):
            try:
                return await self.capture()
            except PlaywrightError:
                if self.page.is_closed():
                    self.tabs.follow()
                elif self.page in self.tabs.crashed:
                    await self.tabs.reopen()
                else:
                    await asyncio.sleep(0.2)
        if (
            may_stop_loading
            and self.accept_request is None
            and await self.stop_loading()
        ):
            self.load_stopped = True
        else:
            pass
        jpeg, self.browser_zoom = await capture_viewport(self.page)
        return jpeg

    def typing_paused_since(self, generation: int) -> bool:
        return not self.may_act.is_set() or generation != self.may_act.generation

    def check_typing(self, page: Page, generation: int) -> None:
        check_dispatch(self.dispatch_permission)
        if (
            self.stopped.is_set()
            or generation != self.may_act.generation
            or page is not self.page
        ):
            raise PlaywrightError("Typing interrupted while checking the field")
        else:
            pass

    async def focused_field_limits(self) -> list[str | int]:
        """An empty list while waiting for autofocus, otherwise the tag and any native limit."""
        return await self.read_pressed(FIELD_LIMITS)

    async def check_text_length(
        self,
        text: str,
        *,
        mode: Literal["type", "append", "dictate"],
        limits: list[str | int] | None = None,
    ) -> ElementHandle | None:
        """Check native limits and keep a number field for verification after the keystrokes."""
        if limits is None:
            generation = self.may_act.generation
            page = self.page
            limits = await self.answered(self.focused_field_limits())
            self.check_typing(page, generation)
        else:
            pass
        # note (Songyi Li): Chromium turns line breaks in an input into spaces and drops trailing ones.
        match limits:
            case ["input", "number"]:
                field = await self.answered(self.innermost())
                if field is None:
                    raise PlaywrightError(
                        "Keyboard focus changed before typing the amount"
                    )
                else:
                    return field
            case ["input", int(maximum), int(used), int(selected)]:
                # A grid distributes the rest to other fields with their own limits.
                if "\t" in text.partition("\n")[0] and await self.grid_cell():
                    text = text.partition("\t")[0]
                else:
                    text = text.rstrip("\r\n")
            case ["textarea", int(maximum), int(used), int(selected)]:
                pass
            case _:
                return
        normalized = text.replace("\r\n", "\n")
        required = len(normalized.encode("utf-16-le", errors="surrogatepass")) // 2
        if mode == "dictate":
            used -= selected
        elif mode == "type":
            used = 0
        else:
            pass
        available = max(0, maximum - used)
        if required > available:
            raise TextTooLong(
                f"Field maxlength={maximum}. This text needs {required} UTF-16 units "
                f"but only {available} are available. It was not entered."
            )
        else:
            pass

    async def type_across_fields(self, text: str, *, append: bool) -> bool:
        """Follow page-driven focus changes. False leaves the original length error intact."""
        page = self.page
        permission = self.may_act.generation
        tab = self.tabs.generation
        first = await self.answered(self.innermost())
        if (
            first is None
            or not text.isprintable()
            or await self.left_field(self.focus_read)
        ):
            return False
        else:
            # note (Songyi Li): A page can capitalize a code or move focus before a box fills. Check length and focus before each key.
            check = await self.answered(
                first.evaluate_handle(
                    """(first, [append, timeoutMs]) => {
                        const form = first.form, root = first.getRootNode();
                        const textTypes = ['text', 'tel'];
                        const plain = textTypes.includes(first.type);
                        if (!first.matches('input') || first.maxLength < 1 ||
                            (!plain && first.maxLength !== 1)) return () => 'stop';
                        const types = plain ? textTypes : [first.type];
                        let field = first, used = 0;
                        return async (character, retry) => {
                            if (retry) used = 0;
                            const replace = !used && !append && first.maxLength === 1 && first.value;
                            if (!replace && field.value.length !== used) return 'changed';
                            if (!character) return 'done';
                            if (used && used === field.maxLength && field.matches(':focus')) {
                                await new Promise(resolve => {
                                    const finish = () => {
                                        clearTimeout(timer);
                                        field.removeEventListener('blur', finish);
                                        resolve();
                                    };
                                    const timer = setTimeout(finish, timeoutMs);
                                    field.addEventListener('blur', finish);
                                });
                                if (field.value.length !== used) return 'changed';
                                if (field.matches(':focus')) return 'stop';
                            }
                            if (!field.matches(':focus')) {
                                if (!used || used !== field.maxLength) return 'stop';
                                field = root.activeElement;
                                if (field?.value) return 'stop';
                                used = 0;
                            }
                            if (!field?.matches('input:enabled:focus') || field.readOnly ||
                                !types.includes(field.type) || field.form !== form) return 'stop';
                            used += character.length;
                            if (field.maxLength >= 0 && used > field.maxLength) return 'stop';
                            if (replace) field.select();
                            return 'type';
                        };
                    }""",
                    [append, AUTO_ADVANCE_TIMEOUT_MS],
                )
            )
            self.handles.append(check)
        for index in range(len(text) + 1):
            character = text[index : index + 1]
            pending = self.untyped_dictation
            try:
                result = await self.answered(
                    check.evaluate("(check, character) => check(character)", character)
                )
                # note (0oSigma): A pause can leave the first key counted but not typed. Recheck the same box.
                while (
                    pending
                    and not self.stopped.is_set()
                    and self.typing_paused_since(permission)
                ):
                    await self.may_act.wait()
                    permission = self.may_act.generation
                    result = await self.answered(
                        check.evaluate("(check, key) => check(key, true)", character)
                    )
            except PlaywrightError:
                # note (Songyi Li): The last key can submit the form and replace the page.
                result = "changed"
            if (
                page is not self.page
                or self.tabs.generation != tab
                or (pending and pending[0] != self.tabs.typing_target)
                or self.stopped.is_set()
                or self.typing_paused_since(permission)
            ):
                break
            elif result == "done":
                return True
            elif result == "type":
                self.untyped_dictation = None
                await page.keyboard.type(character)
            elif not index:
                return False
            else:
                break
        if result == "changed":
            progress = f"Confirmed {max(0, index - 1)} of {len(text)} characters before the field changed."
        else:
            progress = f"Entered {index} of {len(text)} characters."
        raise TextTooLong(f"{progress} Check the fields and focus before continuing.")

    async def enter_text(
        self,
        text: str,
        inserted: bool = False,
        *,
        number: ElementHandle | None = None,
        mode: Literal["type", "append", "dictate"] = "dictate",
    ) -> bool:
        """Return whether the text was entered across grid cells.
        inserted: the text may be one line of several, which key presses would let an editor turn into a list.
        """
        if number is not None:
            page, pending = self.page, self.untyped_dictation
            reread = True
            while reread:
                while pending and not self.may_act.is_set():
                    await self.may_act.wait()
                generation = self.may_act.generation
                before = await self.answered(number.evaluate(READ_NUMBER))
                reread = pending is not None and self.typing_paused_since(generation)
            self.check_typing(page, generation)
            if pending and pending[0] != self.tabs.typing_target:
                raise PlaywrightError("The page changed before typing the amount")
            elif before is None:
                raise PlaywrightError("Keyboard focus changed before typing the amount")
            else:
                previous, selected = before
            text = text.translate(NUMBER_KEYS)
            if mode == "type":
                candidates = [text]
            elif mode == "append":
                candidates = [previous + text]
            else:
                # note (shichangs): Units and punctuation are only at the edges when no old digits remain.
                if previous == selected and not any(
                    char.isnumeric() and not char.isascii() for char in text
                ):
                    text = re.sub(r"^[^\d.+-]*(?:([+-])[^\d.+-]*)?", r"\1", text)
                    text = re.sub(r"(?<=\d)(?![eE.]\Z)[^\d+-]+\Z", "", text)
                else:
                    pass
                # note (shichangs): Number inputs expose the selected text but no selection offsets.
                candidates = (
                    previous[:index] + text + previous[index + len(selected) :]
                    for index in range(len(previous) - len(selected), -1, -1)
                    if previous.startswith(selected, index)
                )
            amounts = (
                Decimal(value)
                for value in candidates
                if NUMBER_VALUE.fullmatch(value) and math.isfinite(float(value))
            )
            expected = next(amounts, None)
            if expected is None:
                raise PlaywrightError(
                    f"{NOT_TYPED}, the amount is not a valid number. "
                    "Use a decimal point and no thousands separators."
                )
            else:
                pass
        else:
            pass
        # Rows written with tabs into a grid: inserted at once they would all land in the focused cell.
        text_rows = text.replace("\r\n", "\n").rstrip("\n").split("\n")
        cell = None
        if not DESKTOP and "\t" in text_rows[0]:
            grid_page, grid_generation = self.page, self.may_act.generation
            cell = await self.grid_cell(value=text_rows[0].partition("\t")[0])
        check_dispatch(self.dispatch_permission)
        self.untyped_dictation = None
        if cell:
            await self.type_cells(
                text_rows, cell, text.endswith("\n"), grid_page, grid_generation
            )
        elif DESKTOP or not (inserted or any(char in text for char in ("\n", "\r"))):
            await self.page.keyboard.type(text)
        else:
            # Note (Jiaxin Deng): typing a line break presses Enter, which sends a chat message without a confirmation.
            await self.page.keyboard.insert_text(text)
        if number is not None:
            after = await self.answered(number.evaluate(READ_NUMBER))
            self.check_typing(page, generation)
            actual = Decimal(after[0]) if after and after[0] else None
            if after is None and text.isdecimal():
                # Note (Jiaxin Deng): the boxes of a one-time code pass the focus on after each digit.
                is_entered = await self.answered(number.evaluate(HOLDS_CODE, text))
                self.check_typing(page, generation)
            else:
                is_entered = actual is not None and (
                    actual == expected or actual in amounts
                )
            if not is_entered:
                raise PlaywrightError(
                    "Could not verify the amount after typing. Check the field before continuing."
                )
            else:
                pass
        else:
            pass
        return cell is not None

    async def grid_cell(
        self,
        expected: tuple[ElementHandle, int, int] | None = None,
        *,
        value: str = "",
    ) -> tuple[ElementHandle, int, int] | None:
        """Check the focused cell's position before checking whether its value will fit."""
        grid = expected[0] if expected else None
        try:
            target = grid or await self.answered(self.innermost())
            if target is None:
                return None
            position = await self.answered(
                target.evaluate(
                    f"(target, [knownGrid, writing]) => {{const e = knownGrid ? ({INNERMOST_JS})([]) : target;"
                    f"const limits = {FIELD_LIMITS};"
                    """
                        if (!e?.matches(":focus")) return null;
                        const cell = e.matches("input,[role=gridcell]") && !e.closest("form") && e.closest("td,[role=gridcell]");
                        const grid = cell && cell.closest("table,[role=grid]"), row = cell && cell.closest("tr,[role=row]");
                        if (!grid || !row || (knownGrid && grid !== target)) return null;
                        const rows = [...grid.querySelectorAll("tr,[role=row]")];
                        if (!grid.matches("[role=grid]") && (rows.length < 3 || row.children.length < 3)) return null;
                        const position = column => [rows.indexOf(row), column, writing && e.matches("input[readonly],input:disabled"),
                            writing && e.maxLength >= 0 && e.type !== "number" ? limits(e) : null];
                        const section = row.parentElement;
                        if (cell instanceof HTMLTableCellElement && section?.rows && section.querySelector("[rowspan],[colspan]")) {
                            const coveredUntil = [];
                            for (const [index, line] of [...section.rows].entries()) {
                                let column = 0;
                                for (const entry of line.cells) {
                                    while (coveredUntil[column] > index) column++;
                                    if (entry === cell) return position(column);
                                    if (entry.rowSpan !== 1) {
                                        const end = index + (entry.rowSpan || Infinity);
                                        for (let i = 0; i < entry.colSpan; i++) coveredUntil[column + i] = end;
                                    }
                                    column += entry.colSpan;
                                }
                            }
                        }
                        return position([...row.children].indexOf(cell));
                    }""",
                    [grid is not None, bool(value)],
                )
            )
            if not position:
                return None
            elif grid is None:
                handle = await self.answered(
                    target.evaluate_handle(
                        'e => e.closest("td,[role=gridcell]")?.closest("table,[role=grid]")'
                    )
                )
                self.handles.append(handle)
                if not isinstance(handle, ElementHandle):
                    return None
                else:
                    grid = handle
            else:
                pass
        except PlaywrightError:
            return None
        row, column, locked, limits = position
        if expected and (grid, row, column) != expected:
            return None
        elif locked:
            raise GridCellLocked("The grid cell is read-only or disabled")
        elif limits:
            await self.check_text_length(value, mode="dictate", limits=limits)
        else:
            pass
        return grid, row, column

    async def type_cells(
        self,
        text_rows: list[str],
        start: tuple[ElementHandle, int, int],
        commit: bool,
        page: Page,
        generation: int,
    ) -> None:
        """Presses Tab and Enter between cells, and stops as soon as the focus is not where the key should have led.
        The first Tab comes before any Enter, so a page that does not move between cells gets no Enter.
        """
        grid, row, column = start
        for down, line in enumerate(text_rows):
            values = line.split("\t")
            for right, value in enumerate(values):
                expected = (grid, row + down, column + right)
                if down or right:
                    self.check_typing(page, generation)
                    await page.keyboard.press("Tab" if right else "Enter")
                    if await self.grid_cell(expected, value=value) is None:
                        raise PlaywrightError(
                            f"The focus did not move as expected for input row {down + 1}, column {right + 1}. "
                            "Check the cells and type any missing values one at a time."
                        )
                self.check_typing(page, generation)
                await page.keyboard.type(value)
                if (
                    value
                    and (commit or right + 1 < len(values) or down + 1 < len(text_rows))
                    and await self.grid_cell(expected) is None
                ):
                    raise PlaywrightError(
                        "Focus moved while typing. Check the cells before continuing."
                    )
                else:
                    pass
        if commit:
            self.check_typing(page, generation)
            await page.keyboard.press("Enter")

    async def focused_kind(self) -> str:
        """Read the selection with the focus, before a rich editor can redraw the selected text."""
        try:
            focused = await self.answered(self.innermost())
            if not focused:
                return "text"
            else:
                return await self.answered(
                    focused.evaluate(
                        f"e=>e.isContentEditable&&{PART_SELECTED_JS}(e)?'part':({FOCUS_JS})(e)"
                    )
                )
        except PlaywrightError:
            return "text"

    async def glimpse(self) -> bytes | None:
        """A screenshot, or None while the page cannot be drawn."""
        # Note (Jiaxin Deng): the first key after a click draws a focus ring, which is no reaction of the page.
        style = ":focus{outline:none!important;box-shadow:none!important}"
        try:
            return await self.answered(
                self.page.screenshot(type="jpeg", quality=70, style=style)
            )
        except PlaywrightError:
            return None

    def words_wait(self) -> bool:
        """Whether words that began after checking a send, deletion, payment or POST still need a verdict.

        The check reads the page after it has heard the words out, so words can begin before the press. Asking
        costs nothing when nobody speaks.
        """
        return bool(
            self.heard_out_at is not None
            and self.hears_words
            and self.hears_words(self.heard_out_at)
        )

    def check_uninterrupted(self) -> None:
        if self.stopped.is_set() or not self.may_act.is_set():
            raise PlaywrightError("Action interrupted by user input")
        else:
            pass

    async def type_on_page(
        self, text: str, target: tuple[int, int]
    ) -> Literal["failed", "uncertain", "succeeded"]:
        """Send the full text once when the page itself can take keys without choosing a field."""
        focused = await self.answered(self.innermost())
        if focused is None:
            return "failed"
        before = await self.answered(
            focused.evaluate(
                """e=>{
                  if(!e.matches('body,html,canvas'))return null;
                  const body=e.ownerDocument.body;
                  if(!e.matches('canvas')&&body.querySelector(
                    'input:not([type=hidden]),textarea,select,[contenteditable]:read-write,[role=textbox],[role=searchbox],iframe,frame'
                  ))return null;
                  return [body.innerText, e.matches('canvas')];
                }"""
            )
        )
        if before is None:
            return "failed"
        old, on_canvas = before
        if on_canvas:
            canvas = focused
        else:
            canvases = await self.answered(focused.query_selector_all("canvas:visible"))
            self.handles.extend(canvases)
            canvas = canvases[0] if len(canvases) == 1 else None
        # Note (XXXXRT666): A space can move the screenshot before the page reports the scroll. Compare the canvas itself.
        changed = None
        if canvas is not None:
            with suppress(PlaywrightError):
                changed = await self.answered(
                    canvas.evaluate_handle(
                        """c=>{
                          const {width,height}=c, before=c.toDataURL();
                          return ()=>c.isConnected&&c.width===width&&c.height===height&&c.toDataURL()!==before;
                        }"""
                    )
                )
                self.handles.append(changed)
        else:
            pass
        if (
            not await self.answered(
                focused.evaluate("e=>e.isConnected&&e.getRootNode().activeElement===e")
            )
            or self.tabs.typing_target != target
        ):
            return "failed"
        self.check_uninterrupted()
        await self.enter_text(text)
        deadline = time.perf_counter() + REACTION_S
        with suppress(PlaywrightError):
            while time.perf_counter() < deadline and self.tabs.typing_target == target:
                new = await self.answered(
                    focused.evaluate("e=>e.ownerDocument.body.innerText")
                )
                start = len(commonprefix((old, new)))
                end = start + len(new) - len(old)
                if (
                    end > start
                    and new[end:] == old[start:]
                    and new[start:end].strip() == text.strip()
                ):
                    return "succeeded"
                elif (
                    changed is not None
                    and await self.answered(changed.evaluate("read=>read()"))
                    and self.tabs.typing_target == target
                ):
                    return "succeeded"
                else:
                    pass
                await asyncio.sleep(0.05)
        return "uncertain"

    async def type_into_page(self, text: str) -> None:
        """Types where no text field has the focus, as into a game; fails if neither the screen nor the focus changes."""
        # A read-only first cell may need a leading Tab to skip it.
        if "\t" in text.partition("\n")[0] and await self.grid_cell():
            first = text
        else:
            text = text.lstrip()
            # Note (Jiaxin Deng): a space scrolls the page, which would look like a reaction.
            first = text if "\n" in text.rstrip() else text.split(" ")[0]
        before = await self.glimpse()
        self.check_uninterrupted()
        number = await self.check_text_length(first, mode="dictate")
        await self.enter_text(first, number=number)
        deadline = time.perf_counter() + REACTION_S
        changed = before is None
        while not changed and time.perf_counter() < deadline:
            await asyncio.sleep(0.05)
            changed = await self.glimpse() != before or await self.focused_kind() != ""
        if not changed:
            raise PlaywrightError(
                f"{NOT_TYPED}, no text field has the focus and the screen did not change; click the text field first"
            )
        else:
            self.check_uninterrupted()
            rest = text[len(first) :]
            if rest:
                number = await self.check_text_length(rest, mode="dictate")
                await self.enter_text(rest, number=number)
            else:
                pass

    async def enter_part(self, action: dict, kept: bool) -> bool:
        """Enters more of a long text after action["typed"]. kept: the editor has had all of it so far; returns that again."""
        text = action["typed"] + action["text"]
        kept = kept and await self.holds(action["typed"])
        if kept and action["text"]:
            number = await self.check_text_length(action["text"], mode="append")
            filled_grid = await self.enter_text(
                action["text"], action["inserted"], number=number, mode="append"
            )
            kept = filled_grid or not action["final"] or await self.holds(text)
        else:
            pass
        if action["final"] and not kept:
            # note (Haoling Pu): Lexical drops lines that are entered after others, but takes the whole text at once.
            await self.execute({"action": "type", "text": text})
        else:
            pass
        return kept

    async def mark(self, point: tuple[float, float] | None) -> None:
        try:
            await self.page.evaluate(MARK_JS, list(point) if point else [None, None])
        except PlaywrightError:
            # The click may have started a navigation; the new page has no mark to clear or place.
            pass

    @asynccontextmanager
    async def first_click(self, action: dict) -> AsyncIterator[None]:
        """Run the first press of a double click or tap and check again just before the second."""
        page = self.page
        tab_generation = self.tabs.generation
        permission = self.may_act.generation

        def interrupted() -> bool:
            return (
                page is not self.page
                or tab_generation != self.tabs.generation
                or self.stopped.is_set()
                or not self.may_act.is_set()
                or permission != self.may_act.generation
            )

        first_icon = None
        with suppress(PlaywrightError):
            first_icon = await self.answered(self.read_icon(action))
        if interrupted():
            raise PlaywrightError("Interrupted before the click. Nothing was clicked.")
        yield
        # note (Songyi Li): Review order can put Pay under the pointer before the second press.
        second = {"action": "click", "x": action["x"], "y": action["y"]}
        try:
            risky = await self.dropdown_blocks(second) or await self.answered(
                self.risky_press(second, first_click=action)
            )
            if not risky and not second.get("target"):
                icon = await self.answered(self.read_icon(second))
                risky = icon is not None and not await self.answered(
                    icon.evaluate(SAME_ICON_JS, first_icon)
                )
        except PlaywrightError:
            risky = True
        if risky or interrupted():
            raise SecondClickSkipped(
                "Clicked once. Skipped the second click. Check the screen before acting again."
            )

    @asynccontextmanager
    async def button_down(self, *, click_count: int = 1) -> AsyncIterator[None]:
        """Keeps the mouse button down where the mouse is, and releases it however the block ends."""
        mouse = self.page.mouse
        options = {} if click_count == 1 else {"click_count": click_count}
        check_dispatch(self.dispatch_permission)
        try:
            await mouse.down(**options)
            yield
        except asyncio.CancelledError:
            # Sent but not waited for, as a page busy in a script must not hold up the stop.
            asyncio.gather(mouse.up(**options), return_exceptions=True)
            raise
        except PlaywrightError:
            await mouse.up(**options)
            raise
        await mouse.up(**options)

    async def draw(self, path: str) -> None:
        """Draws the first strokes, and the later ones while the model still writes."""
        self.drawing_place = None
        try:
            drawn = await self.draw_strokes(path, "nothing was drawn")
            if self.later_strokes is not None:
                async for part in self.later_strokes:
                    missing = "the rest is missing" if drawn else "nothing was drawn"
                    # The user may have begun to speak since the last part.
                    await self.may_act.wait()
                    if self.stopped.is_set():
                        raise PlaywrightError(f"the task was stopped, so {missing}")
                    else:
                        drawn = await self.draw_strokes(part, missing) or drawn
            else:
                pass
        finally:
            await self.drop_drawing()
        if not drawn:
            raise PlaywrightError(
                "the path has no line to draw or was too long, so nothing was drawn; draw fewer things at a time"
            )
        elif self.cut_off:
            raise PlaywrightError(
                "the path was cut off, so the rest is missing; draw only what is missing"
            )

    async def draw_strokes(self, path: str, missing: str) -> bool:
        """Draws a part of the path if it may be drawn there; whether it had any line."""
        image_strokes = await self.page.evaluate(STROKES_JS, path)
        width, height = self.image_size
        if not all(
            0 <= x <= width and 0 <= y <= height
            for stroke in image_strokes
            for x, y in stroke
        ):
            raise PlaywrightError(
                f"the path leaves the screenshot, which is {width} wide and {height} high, so {missing}"
            )
        zoom = self.browser_zoom
        strokes = (
            image_strokes
            if zoom == 1
            else [[(x / zoom, y / zoom) for x, y in stroke] for stroke in image_strokes]
        )
        # Note (Jiaxin Deng): a small closed stroke on a button is a click on it, so no stroke may start on one.
        if not await self.page.evaluate(ON_AREA_JS, [stroke[0] for stroke in strokes]):
            raise PlaywrightError(
                f"a line starts on a button or outside the drawing area, so {missing}"
            )
        is_first = self.drawing_place is None and bool(strokes)
        corner = await self.on_screen((0, 0))
        shown_at = 0.0
        for start, *points in strokes:
            if self.drawing_place is None:
                page, places = await self.page.evaluate(AREA_PLACES_JS, start)
                if not places:
                    raise PlaywrightError(f"the page moved, so {missing}")
                else:
                    self.drawing_place = start, page, places[0]
            else:
                first_start, page, place = self.drawing_place
                page_now, places = await self.page.evaluate(AREA_PLACES_JS, first_start)
                if page_now != page or place not in places:
                    raise PlaywrightError("the page moved, so the rest is missing")
                else:
                    pass
            await self.page.mouse.move(*start)
            async with self.button_down():
                for x, y in points:
                    await self.page.mouse.move(x, y)
                    now = time.monotonic()
                    if corner is not None and now - shown_at >= PEN_SHOWN_EVERY_S:
                        shown_at = now
                        self.show_pen((corner[0] + x * zoom, corner[1] + y * zoom))
        if corner is not None and strokes:
            x, y = image_strokes[-1][-1]
            self.show_pen((corner[0] + x, corner[1] + y))
        if is_first and not await self.shows_line(image_strokes):
            raise PlaywrightError(
                "there is no line where the pen went, so the drawing was stopped; "
                "look at the screenshot, and choose the pen tool if it is not chosen"
            )
        else:
            return bool(strokes)

    async def shows_line(self, strokes: list) -> bool:
        if left_line(self.before_drawing, await self.screenshot(), strokes):
            return True
        else:
            # Some pages show a stroke only a moment after the button is released.
            await asyncio.sleep(0.3)
            return left_line(self.before_drawing, await self.screenshot(), strokes)

    async def on_screen(self, pixel: tuple[int, int]) -> tuple[float, float] | None:
        """Where a point of the page is on the screen, only for the pointer that the floating bar shows."""
        if self.show_pen is None:
            return None
        else:
            try:
                left, top = await self.answered(
                    self.page.evaluate("[screenX, screenY]")
                )
            except PlaywrightError:
                return None
            else:
                return left + pixel[0], top + self.page_top + pixel[1]

    async def selection_note(self, action: dict) -> str:
        """What the receipt of a drag or a selection key says is now selected."""
        if not SELECTION_READBACK or not (
            action["action"] == "drag"
            or action["action"] == "key"
            and SELECTION_KEY.fullmatch(
                normalize_shortcut(action["key"], desktop=False)
            )
        ):
            return ""
        else:
            pass
        try:
            focused = await self.answered(self.innermost())
            selection = focused and await self.answered(focused.evaluate(SELECTION_JS))
        except PlaywrightError:
            # The action went through; a page that cannot be read must not turn it into a failure.
            return ""
        if not selection:
            return ""
        else:
            text, is_part = selection
        if not text:
            return "   (no text is selected)"
        elif len(text) > 2 * SELECTION_END_CHARACTERS:
            start, end = (
                json.dumps(piece, ensure_ascii=False)
                for piece in (
                    text[:SELECTION_END_CHARACTERS],
                    text[-SELECTION_END_CHARACTERS:],
                )
            )
            quoted = f"{len(text)} characters, starting {start} and ending {end}"
        else:
            quoted = json.dumps(text, ensure_ascii=False)
        whole = "" if is_part or not text.strip() else ", all of the field"
        return f"   (selected text{whole}: {quoted})"

    async def execute(self, action: dict) -> None:
        press = self.dispatch_permission
        kind = action["action"]
        if CLICK_MARK:
            await self.mark(None)
        check_dispatch(press)
        if kind == "goto":
            before = self.page.url
            try:
                await self.page.goto(
                    action["url"], wait_until="domcontentloaded", timeout=15000
                )
            except PlaywrightError as error:
                if "Download is starting" in str(error):
                    # The address is a file: the page stays, and the next look tells of the download.
                    return
                elif self.page.url == before:
                    await self.stop_loading()
                else:
                    pass
                raise
        elif kind == "click":
            async with self.keys_down(
                [CLICK_KEYS[key.lower()] for key in action["modifiers"].split("+")]
                if "modifiers" in action
                else []
            ):
                check_dispatch(press)
                await self.page.mouse.click(*self.pixel(action))
            if CLICK_MARK:
                await self.mark(self.pixel(action))
        elif kind == "double_click":
            point = self.pixel(action)
            if DESKTOP:
                await self.page.mouse.dblclick(*point)
            else:
                async with self.first_click(action):
                    check_dispatch(press)
                    await self.page.mouse.click(*point)
                # note (Songyi Li): A click with count two would send both presses again.
                async with self.button_down(click_count=2):
                    pass
            if CLICK_MARK:
                await self.mark(point)
        elif kind == "drag":
            start_x, start_y = self.pixel(action)
            end_x, end_y = self.pixel({"x": action["to_x"], "y": action["to_y"]})
            if DESKTOP:
                await self.page.mouse.drag(start_x, start_y, end_x, end_y)
            else:
                # A short native drag must still cross the browser's drag threshold.
                delta_x, delta_y = end_x - start_x, end_y - start_y
                distance = max(abs(delta_x), abs(delta_y))
                scale = DRAG_START_PX / distance if distance else 0
                await self.page.mouse.move(start_x, start_y)
                async with self.button_down():
                    await self.page.mouse.move(
                        start_x + delta_x * scale, start_y + delta_y * scale, steps=2
                    )
                    await self.page.mouse.move(end_x, end_y, steps=16)
        elif kind == "annotate" and not DESKTOP:
            await self.page.evaluate(ANNOTATE_JS, action)
        elif kind == "annotate" and ANNOTATE:
            if action["kind"] == "clear":
                self.annotated_in_run = False
                await self.emit({"type": "clear_annotations"})
            else:
                item: dict[str, object] = {
                    "kind": action["kind"],
                    "label": action.get("note", ""),
                }
                if action["kind"] == "arrow":
                    if "to_x" in action and "to_y" in action:
                        item["from"] = [action["x"], action["y"]]
                        item["to"] = [action["to_x"], action["to_y"]]
                    else:
                        item["to"] = [action["x"], action["y"]]
                else:
                    item["bbox"] = [
                        action["x"],
                        action["y"],
                        action["to_x"],
                        action["to_y"],
                    ]
                append = getattr(self, "annotated_in_run", False)
                self.annotated_in_run = True
                await self.emit(
                    {
                        "type": "annotate",
                        "items": [item],
                        "seconds": 12.0,
                        "append": append,
                    }
                )
            return
        elif kind == "draw":
            await self.draw(action["path"])
        elif kind == "long_press":
            if not 0 < action["ms"] <= MAX_MOUSE_HOLD_MS:
                raise PlaywrightError(f"hold takes 1 to {MAX_MOUSE_HOLD_MS} ms")
            await self.page.mouse.move(*self.pixel(action))
            async with self.button_down():
                await asyncio.sleep(action["ms"] / 1000)
        elif kind == "type" and not DESKTOP and not action["text"]:
            raise PlaywrightError(
                f"{NOT_TYPED}, empty text does not clear the field. "
                "To clear it, select its contents and press Backspace."
            )
        elif kind in ("type", "append"):
            if DESKTOP:
                focused = None
                draft = False
            else:
                page = self.page
                permission = self.may_act
                generation = permission.generation
                draft = press is not None and not permission.is_careful
            focus = "text" if DESKTOP else await self.focused_kind()
            if focus not in ("text", "part"):
                while (
                    focus not in ("text", "part")
                    and time.perf_counter() < self.acted_at_s + REACTION_S
                ):
                    await asyncio.sleep(0.05)
                    focus = await self.focused_kind()
                self.check_uninterrupted()
            else:
                pass
            if draft and focus not in ("text", "part"):
                raise PlaywrightError("The empty field lost focus")
            elif focus == "press":
                raise PlaywrightError(
                    f"{NOT_TYPED}, the focused control is not a text field; click a text field first"
                )
            elif not focus:
                action.pop("inserted", None)
                return await self.type_into_page(action["text"])
            else:
                pass
            inserted = action.pop("inserted", False)
            number = None
            if not DESKTOP:
                # Note (shichangs): a dialog may have moved focus from its opener to the editor during the wait.
                answered = self.answered
                focused = await answered(self.innermost())
                if draft and (
                    focused is None
                    or not await answered(focused.evaluate(f"e=>{EMPTY_DRAFT}"))
                ):
                    raise PlaywrightError("The draft field changed")
                else:
                    self.check_typing(page, generation)
                if await fill_time_field(page, action["text"], focused, press=press):
                    return
                over_part = (
                    kind == "type"
                    and focused is not None
                    and await answered(focused.evaluate(PART_SELECTED_JS))
                )
                number = await self.check_text_length(
                    action["text"], mode="dictate" if over_part else kind
                )
                self.check_typing(page, generation)
                if kind == "type" and focus == "part" and not over_part:
                    raise PlaywrightError("The selection was lost before typing")
                elif not over_part:
                    await page.keyboard.press("ControlOrMeta+a")
                else:
                    pass
                if focused is not None and not await answered(
                    focused.evaluate(
                        "(e,[replace,draft,part])=>{if(!e.isConnected||!e.ownerDocument.hasFocus()||e.getRootNode().activeElement!==e)return false;"
                        f"if(draft)return {EMPTY_DRAFT};"
                        f"if(part&&!{PART_SELECTED_JS}(e))return false;"
                        "if(replace&&e.matches('input:read-write,textarea:read-write')&&"
                        "(e.selectionStart!==0||e.selectionEnd!==e.value.length))e.select();return true}",
                        [kind == "type" and not over_part, draft, over_part],
                    )
                ):
                    raise PlaywrightError("Keyboard focus changed while selecting text")
                else:
                    self.check_typing(page, generation)
            else:
                pass
            if kind == "append" and DESKTOP:
                if hasattr(self.page.keyboard, "check_focus"):
                    await self.page.keyboard.check_focus()
                else:
                    pass
                check_dispatch(press)
                await self.page.keyboard.press("Control+End")
            elif kind == "append":
                # note (XinhhD): ArrowRight collapses a selection to the start of right-to-left text.
                if focused is None:
                    positioned = False
                else:
                    positioned = await self.answered(
                        focused.evaluate(
                            "e=>{if(e.isContentEditable){"
                            "const selection=e.getRootNode().getSelection?.();"
                            "if(!selection||selection.isCollapsed)return false;"
                            "selection.collapseToEnd();return true;}"
                            "if(!e.matches('input,textarea')||e.selectionStart===null)return false;"
                            "e.setSelectionRange(e.value.length,e.value.length);return true}"
                        )
                    )
                if not positioned:
                    check_dispatch(press)
                    await self.page.keyboard.press("ArrowRight")
                else:
                    pass
            else:
                pass
            await self.enter_text(action["text"], inserted, number=number, mode=kind)
        elif kind == "enter":
            await self.page.keyboard.press("Enter")
        elif kind == "select" and DESKTOP:
            # The desktop has no page to read a dropdown's options from; as a failed step the model sees it and rewrites the line.
            raise PlaywrightError(
                "there is no select on the desktop; click the dropdown and choose with the keyboard"
            )
        elif kind == "select":
            x, y = self.pixel(action)
            element = await self.innermost(x, y)
            select = (
                element
                and (
                    await element.evaluate_handle("e=>e.closest('select')")
                ).as_element()
            )
            if select is None:
                shown_x, shown_y = (
                    map(round, self.image_pixel(action))
                    if self.pixel_coordinates
                    else (action["x"], action["y"])
                )
                raise PlaywrightError(
                    f"no dropdown at ({shown_x}, {shown_y}); use the position of the dropdown itself"
                )
            # Note (Yuanfan Chen): Chromium can leave the native picker over the next controls even after select_option.
            labels, greyed, picker_open, option_focused = await select.evaluate(
                "e=>[[...e.options].map(o=>o.label),"
                # As Playwright judges it, which waits for a greyed dropdown or option until its timeout.
                "[e,...e.options].map(n=>n.matches(':disabled')"
                "||n.closest('[aria-disabled]')?.ariaDisabled.toLowerCase()==='true'),"
                "e.matches(':is(:open)'),!!e.querySelector('option:focus')]"
            )

            async def dismiss_picker():
                # Tab closes a native picker on macOS; focusing the select again
                # keeps Enter from activating the control that follows it.
                await select.press("Tab")
                await select.focus()

            check_dispatch(press)
            if picker_open:
                # Escape on keyup can cancel the editor. Close first so a highlighted option cannot override the choice.
                await self.page.keyboard.press(
                    "Tab" if option_focused else "Alt+ArrowUp"
                )
            else:
                pass
            if greyed[0]:
                if picker_open:
                    await dismiss_picker()
                else:
                    pass
                raise PlaywrightError(
                    "the dropdown is greyed out; something else may have to be turned on or chosen first"
                )
            else:
                pass
            # A label can hold a space that the model cannot write: with two no-break spaces before "Laptops" in a
            # tree of options, select Laptops failed, and the listed '\xa0\xa0Laptops' could not be copied either.
            plain = [" ".join(label.split()) for label in labels]
            written = " ".join(action["option"].split())
            # The label as it is written comes first: with the options Mb and MB, select MB chose Mb.
            match = next(
                (label for label, shown in zip(labels, plain) if shown == written), None
            )
            wanted = written.lower()
            if match is None:
                match = next(
                    (
                        label
                        for label, shown in zip(labels, plain)
                        if shown.lower() == wanted
                    ),
                    None,
                )
            else:
                pass
            if match is None:
                # Note (Jiaxin Deng): the transcript "赛道选Training。" made Qwen write "Training.", and it repeated
                # that failed select until the run timed out.
                bare = wanted.rstrip(".。")
                # Note (Jiaxin Deng): Qwen also wrote the dropdown's label before the option ("Track Training") and repeated that failed select nine times.
                names = await select.evaluate(OWN_NAMES_JS)
                # Note (Wilson Zheng): the name must end where a word or number ends: after a row number 1, "12" chose option 2, and after "1.", "1.5" chose 5.
                named = [
                    re.sub(
                        rf"^{re.escape(name.lower())}(?:(?<![a-z0-9])|(?![a-z0-9]))(?!(?<=[-+.,/])[0-9])[ :：]*",
                        "",
                        bare,
                    )
                    for name in names
                ]
                match = next(
                    (
                        label
                        for option in [bare, *filter(None, named)]
                        for label, shown in zip(labels, plain)
                        if shown.lower().rstrip(".。") == option
                    ),
                    None,
                )
            if match is None:
                if picker_open:
                    await dismiss_picker()
                else:
                    pass
                raise PlaywrightError(
                    f"no option {action['option']!r}; the options are {plain}"
                )
            if greyed[1 + labels.index(match)]:
                if picker_open:
                    await dismiss_picker()
                else:
                    pass
                raise PlaywrightError(
                    f"the option {match!r} is greyed out; something else may have to be turned on or chosen first"
                )
            else:
                pass
            check_dispatch(press)
            await select.select_option(label=match, timeout=5000)
            if picker_open:
                # The option can open another page, and then there is no picker left to close.
                with suppress(PlaywrightError):
                    await dismiss_picker()
            else:
                pass
        elif kind == "scroll":
            if "x" in action:
                # The grid includes its far edge, but a pixel at the viewport width or height is outside it.
                limit = 1000 if DESKTOP or not self.pixel_coordinates else 999
                if not all(0 <= action[axis] <= limit for axis in ("x", "y")):
                    raise PlaywrightError("Scroll outside the captured display")
                elif DESKTOP:
                    self.page.mouse.move(*self.pixel(action))
                else:
                    await self.page.mouse.move(*self.pixel(action))
            else:
                pass
            await self.scroll_and_wait_for_frame(action["dy"])
        elif kind == "key":
            self.page_step = await press_shortcut(self.page, action["key"], press)
        elif kind == "hold":
            shortcut = normalize_shortcut(action["key"], desktop=DESKTOP)
            await self.hold(shortcut_key_names(shortcut), action["ms"])
        elif kind == "wait":
            await self.wait_still()
        elif kind == "open_app" and not DESKTOP:
            # A browser page has nothing to open but URLs; as a failed step the model sees it and rewrites the line.
            raise PlaywrightError(
                "there is no open in the browser; use goto URL or tab N"
            )
        elif kind == "open_app":
            await self.page.open_app(action["name"])
        elif kind == "tab":
            if not 1 <= action["index"] <= len(self.tabs.pages):
                raise PlaywrightError(
                    f"no tab {action['index']}; {await self.tabs.describe()}"
                )
            self.tabs.select(action["index"] - 1)
            await self.page.bring_to_front()
        else:
            raise ValueError(f"unknown action {kind}")
        self.acted_at_s = time.perf_counter()

    async def scroll_and_wait_for_frame(self, dy: int) -> None:
        frame = None
        try:
            async with self.number_field_held():
                # Chromium can deliver the wheel before mouse.wheel returns.
                frame = None if DESKTOP else await self.held(SCROLL_FRAME_JS)
                check_dispatch(self.dispatch_permission)
                await self.page.mouse.wheel(0, dy)
            if frame is None:
                return
            else:
                pass
            # Note (Jiaxin Deng): Chromium returns from a scroll before it draws the page there, and a screenshot taken then
            # is shifted or blank. The second callback comes after a drawn frame.
            try:
                at_edge = await self.answered(
                    frame.evaluate(
                        "(frame, options) => frame.wait(options)",
                        [bool(EDGE_BOUNCE_S), SNAP_WAIT_MS],
                    )
                )
            except PlaywrightError:
                return
        except (asyncio.CancelledError, PlaywrightError):
            if frame is not None:
                asyncio.gather(
                    frame.evaluate("frame => frame.finish()"), return_exceptions=True
                )
            else:
                pass
            raise
        if at_edge:
            await asyncio.sleep(EDGE_BOUNCE_S)
        else:
            pass

    async def hold(self, keys: list[str], ms: int) -> None:
        check_hold_time(ms)
        if DESKTOP and hasattr(self.page.keyboard, "hold"):
            await self.page.keyboard.hold(keys, ms)
            return
        async with self.keys_down(keys):
            await asyncio.sleep(ms / 1000)

    @asynccontextmanager
    async def number_field_held(self) -> AsyncIterator[None]:
        """Keeps a scroll from changing a number: after click, type 3 and scroll 500 the field held 2 and the page had not moved.

        The field keeps the focus, so the page hears nothing and a type or Enter after the scroll still reaches it.
        """
        field = wheel = None
        if not DESKTOP:
            # A page that cannot be read is scrolled as before.
            with suppress(PlaywrightError):
                focused = await self.answered(self.innermost())
                if focused is not None and await self.answered(
                    focused.evaluate(TAKES_WHEEL_JS)
                ):
                    wheel = await self.answered(focused.evaluate_handle(HOLD_NUMBER_JS))
                    self.handles.append(wheel)
                    field = focused
                else:
                    pass
        else:
            pass
        try:
            yield
        finally:
            if field is not None:
                # A page busy in a script makes it writable when it answers.
                with suppress(PlaywrightError):
                    await self.answered(
                        field.evaluate(RELEASE_NUMBER_JS, [wheel, WHEEL_WAIT_MS])
                    )
            else:
                pass

    @asynccontextmanager
    async def keys_down(self, keys: list[str]) -> AsyncIterator[None]:
        if not keys:
            yield
            return
        keyboard, down = self.page.keyboard, []
        if DESKTOP and not hasattr(keyboard, "down"):
            raise PlaywrightError("Holding a key is not supported here")
        try:
            for key in keys:
                check_dispatch(self.dispatch_permission)
                if DESKTOP:
                    await keyboard.down(key)
                    down.append(key)
                else:
                    down.append(key)
                    await keyboard.down(key)
            yield
        finally:
            if DESKTOP:
                for key in reversed(down):
                    try:
                        await keyboard.up(key)
                    except Exception:
                        pass
            else:
                # Sent but not waited for on a stop, as a page busy in a script must not hold it up.
                releases = asyncio.gather(
                    *(keyboard.up(key) for key in down), return_exceptions=True
                )
        if not DESKTOP:
            await asyncio.shield(releases)

    async def wait_still(self) -> None:
        """Waits until the screen stops moving; when waits before it brought nothing, first for something to happen."""
        if CLIENT or not DESKTOP:
            await asyncio.sleep(1.5)
            return
        # Note (Jiaxin Deng): from the screen the model saw, as it may have changed while the model was writing wait. Decoded
        # like the looks that follow, or on a Mac the JPEG encoding alone would count as a change.
        seen = ScreenSample(self.seen.data if self.seen else await self.screenshot())
        limit_s = WATCH_S[min(self.quiet_waits, len(WATCH_S) - 1)]
        if limit_s:
            happened = await self.something_happens(seen, limit_s)
        else:
            happened = not looks_same(await self.until_still(), seen)
        if happened or not self.may_act.is_set():
            self.quiet_waits = 0
        else:
            self.quiet_waits += 1

    async def something_happens(self, last: ScreenSample, limit_s: float) -> bool:
        """Watches the screen without the model until it changes, other than by a clock or another part that keeps moving."""
        began_s = time.monotonic()
        end_s = began_s + limit_s
        told = len(self.clarifications)
        changed_s: dict[tuple[int, int], float] = {}
        while (
            time.monotonic() < end_s
            and self.may_act.is_set()
            and not self.stopped.is_set()
        ):
            await asyncio.sleep(WATCH_POLL_S)
            now = ScreenSample(await self.screenshot())
            speech = self.may_act.speech
            if len(self.clarifications) > told or (
                speech is not None and speech.pending and speech.revised
            ):
                return True
            elif not looks_same(now, last, 1.5):
                await self.until_still()
                return True
            else:
                now_s = time.monotonic()
                changed = changed_blocks(last, now)
                last = now
            # A clock has shown itself by then, so what changes away from it is news at once.
            if now_s - began_s >= WATCH_LEARN_S and any(
                all(
                    (column + x, row + y) not in changed_s
                    for x in range(-2, 3)
                    for y in range(-2, 3)
                )
                for column, row in changed
            ):
                return True
            else:
                changed_s.update(dict.fromkeys(changed, now_s))
            for column, row in changed_s:
                # With the blocks beside it, as a clock's next digit changes only now and then.
                around = [(column + x, row + y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
                if now_s - max(changed_s.get(at, 0) for at in around) >= WATCH_REST_S:
                    return True
                else:
                    pass
        return False

    async def until_still(self) -> ScreenSample:
        """The screen once it rests, after 0.5 s to 3 s."""
        await asyncio.sleep(0.5)
        last = ScreenSample(await self.screenshot())
        for _ in range(10):
            await asyncio.sleep(0.25)
            shot = last.next_sample(await self.screenshot())
            # Note (Jiaxin Deng): a fight's particles alone move 0.4-0.5 between two shots; an attack moves 2 or more.
            if looks_same(shot, last, 1.5):
                return shot
            last = shot
        return last

    @asynccontextmanager
    async def prefilling(self, client: httpx.AsyncClient):
        self.capture_generation = None
        if self.prefill is not None:
            pass
        elif (
            DRAFT_STEPS
            and STYLE == "line"
            and (not DESKTOP or MACOS)
            and not self.claude
        ):
            kind = FramePrefill if is_own_server(self.base_url) else HostedDraft
            self.prefill = kind(self.base_url, client, self.emit, self.key_variable)
        else:
            pass
        try:
            yield
        finally:
            if self.first_prefill:
                self.first_prefill.close()
                self.first_prefill = None
            if self.prefill:
                self.prefill.close()
            else:
                pass
            if MACOS and self.capture_generation is not None:
                await self.page.stop_capture(self.capture_generation)
                self.capture_generation = None

    async def read_page_lines(self) -> list[str] | None:
        """The text the page shows, or None on the desktop and while the page cannot be read."""
        if DESKTOP:
            return None
        else:
            try:
                return await self.answered(self.page.evaluate(PAGE_LINES_JS))
            except PlaywrightError:
                return None

    async def clicked_control(self, point: tuple[int, int]) -> list[str] | None:
        """Identify the focused control at point, descending into shadow roots and frames."""
        frame = self.page
        x, y = float(point[0]), float(point[1])
        try:
            async with asyncio.timeout(1):
                if len(self.page.frames) <= 1:
                    return await frame.evaluate(CLICKED_CONTROL_JS, [x, y])
                while True:
                    handle = await frame.evaluate_handle(
                        f"([x,y])=>{{const e=({INNERMOST_JS})([]),hit=({INNERMOST_JS})([x,y]);"
                        "return e&&e===hit&&e.matches('iframe,frame')?e:null}",
                        [x, y],
                    )
                    element = handle.as_element()
                    if element is None:
                        with suppress(PlaywrightError):
                            await handle.dispose()
                        return await frame.evaluate(CLICKED_CONTROL_JS, [x, y])
                    try:
                        inner = await element.content_frame()
                        if inner is None:
                            return None
                        coords = await element.evaluate(FRAME_POINT_JS, [x, y])
                        if coords is None:
                            return None
                        x, y = coords
                    finally:
                        with suppress(PlaywrightError):
                            await handle.dispose()
                    frame = inner
        except (PlaywrightError, TimeoutError):
            return None

    async def screen_note(
        self,
        sample: ScreenSample,
        previous: ScreenSample | None,
        history: list[str],
        clicked_at: tuple[int, int] | None,
        last_batch: Sequence[tuple[int, int]],
        repetitions: int,
        *,
        observed_wait: bool = False,
        has_changed: bool = False,
    ) -> str:
        """no_effect's note, with what the click landed on where the screenshot does not tell. has_changed is for another tab or a noted page change."""
        if self.load_stopped and history:
            return STOPPED_NOTE
        note = no_effect(sample, previous, history, pixels=self.pixel_coordinates)
        if note and self.tabs.has_new_download(or_ended=note == WAITED_NOTE):
            # A download shows nothing on the page, and dialog_note tells of it.
            return ""
        elif note and not DESKTOP and self.tabs.opening:
            return note.split(":")[0] + OPENING_NOTE
        if (observed_wait and note == WAITED_NOTE) or (
            has_changed and note == SAME_SCREEN_NOTE
        ):
            note = ""
        clicked_control = (
            await self.clicked_control(clicked_at) if note and clicked_at else None
        )
        if clicked_control:
            control, position = clicked_control
            if control == "editor":
                note = EDITOR_NOTE if note == NO_EFFECT_NOTE else note
            else:
                note += CONTROL_NOTES[control].format(position)
        elif (
            note
            and DESKTOP
            and not CLIENT
            and self.takes_notes
            and self.metrics
            and self.metrics[-1].action["action"] == "click"
        ):
            note += OPEN_NOTE
        if history and repetitions >= REPEATED_BATCHES:
            count = sequence_feedback(previous, sample, last_batch, repetitions)
            return f"{note} {count}" if note else count
        return note

    async def prefill_previews(
        self,
        task: str,
        history: list[str],
        previous_shot: ScreenSample | None,
        clicked_at: tuple[int, int] | None,
        last_batch: Sequence[tuple[int, int]],
        repetitions: int,
        started: float,
        trailing_history: Sequence[str] = (),
        *,
        capture: ObservationCapture | None = None,
        deadline: float | None = None,
    ) -> ScreenSample | None:
        """Send native previews on the settle schedule and return the last image."""
        shot = None
        last_sample = None
        previous_key = None
        for at_s in self.prefill.frames_at_s if self.prefill else ():
            if at_s > SETTLE_S:
                break
            else:
                pass
            await asyncio.sleep(max(0, started + at_s - time.monotonic()))
            if deadline is not None and time.monotonic() >= deadline:
                break
            if capture is not None:
                observed = await capture.capture(deadline or started + SETTLE_S)
                if observed is None:
                    break
                image = observed.data
            else:
                image = await self.screenshot()
            earlier, shot = shot, image
            has_answered = (
                previous_shot is not None
                and previous_shot.data != earlier == shot
                and not self.tabs.is_loading()
            )
            sample = (
                previous_shot.next_sample(shot)
                if previous_shot is not None
                else ScreenSample(shot)
            )
            sample.inherit_features_from(last_sample)
            last_sample = sample
            if self.prefill.waits_for_still_page and not has_answered:
                continue
            else:
                pass
            change = page_change(self.page_lines, await self.read_page_lines())
            note = await self.screen_note(
                sample,
                previous_shot,
                history,
                clicked_at,
                last_batch,
                repetitions,
                has_changed=bool(change),
            )
            seen = history.copy()
            if seen and note:
                seen[-1] += f"   {note}"
            else:
                pass
            if seen and change:
                seen[changed_line(seen)] += f"   {change}"
            else:
                pass
            # Feedback belongs to the screen action, but the next step also sees later progress and skips.
            seen.extend(trailing_history)
            controls = self.table
            try:
                if capture is not None:
                    self.table = capture.controls
                body = await self.step_request(task, seen, shot)
            finally:
                self.table = controls
            if capture is not None and not capture.reusable(
                capture.target, capture.permission
            ):
                break
            if self.prefill.drafts:
                key = request_key(body)
                if previous_key is None or key == previous_key:
                    if type(self.prefill) is FramePrefill and at_s == PREFILL_AT_S[0]:
                        self.prefill.warm(
                            body,
                            retry_until=started
                            + PREFILL_AT_S[1]
                            - ADMISSION_RECHECK_MARGIN_S,
                        )
                    else:
                        self.prefill.warm(body)
                else:
                    self.prefill.close()
                previous_key = key
            else:
                self.prefill.warm(body)
            if self.prefill.waits_for_still_page:
                # Its reply takes longer than the rest of the wait, so the page gets all of it.
                break
            else:
                pass
        return last_sample

    async def settle(
        self,
        task: str,
        history: list[str],
        previous_shot: ScreenSample | None,
        clicked_at: tuple[int, int] | None,
        last_batch: Sequence[tuple[int, int]] = (),
        repetitions: int = 0,
        trailing_history: Sequence[str] = (),
    ) -> bytes | None:
        """Waits SETTLE_S after an action, or less if the page has already answered."""
        started = time.monotonic()
        sample = await self.prefill_previews(
            task,
            history,
            previous_shot,
            clicked_at,
            last_batch,
            repetitions,
            started,
            trailing_history,
        )
        if (
            self.prefill
            and not self.prefill.waits_for_still_page
            and sample is not None
            and previous_shot is not None
            and SETTLE_S > ANSWERED_AT_S
        ):
            page, was_loading = self.page, self.tabs.is_loading()
            await asyncio.sleep(max(0, started + ANSWERED_AT_S - time.monotonic()))
            last = await self.screenshot()
            if (
                previous_shot.data != last == sample.data
                and self.page is page
                and not was_loading
                and not self.tabs.is_loading()
            ):
                return last
            else:
                pass
        else:
            pass
        await asyncio.sleep(max(0, started + SETTLE_S - time.monotonic()))
        return None
