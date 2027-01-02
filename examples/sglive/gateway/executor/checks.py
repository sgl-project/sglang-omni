"""Checks that an action still lands where the model aimed, and asks before a risky one."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Awaitable, Literal, Sequence

from gateway.config import settings
from gateway.executor.actions import (
    AIMED,
    DELETE,
    LEAVES,
    PLAN,
    RISKY,
    SENDS,
    contextual_risk,
    is_checkout,
    is_deletion_key,
    is_generic,
    is_harmless_button,
    is_risky_key,
    one_word,
    opens_only,
    presses_enter,
    presses_focused,
    risky_control,
    shortcut_tokens,
)
from gateway.executor.browser import (
    EMPTY_DRAFT,
    LEAVE_ASKS,
    PART_SELECTED_JS,
    has_page,
    page_move,
)
from gateway.executor.options import CLIENT, DESKTOP, MACOS, STYLE, WINDOWS
from gateway.executor.page_scripts import (
    ADDRESSES_JS,
    BUTTON_LABEL_JS,
    BUTTONS,
    CONTROL_JS,
    DESCRIBE_JS,
    ENTER_SEARCHES_JS,
    FOCUSED_FIELD_JS,
    FRAME_POINT_JS,
    IN_PLACE_JS,
    INNERMOST_JS,
    LAYOUT_JS,
    MARK_CLICKABLE_LABELS_JS,
    OPEN_SELECT_JS,
    PRESS_TARGET_JS,
    PRESSED_JS,
    PRESSES_BUTTON_JS,
    READ_ICON_JS,
    SNAP_JS,
    SUBMITS,
    TEXT_INPUTS,
)
from gateway.executor.screen import (
    ScreenSample,
    VisualChange,
    classify_wait_change,
    spatial_visual_change,
)
from gateway.executor.targets import (
    CHINESE_ROLES,
    KINDS,
    changed_under,
    control_key,
    has_word,
    hits_named,
    name_kind,
    name_words,
    same_target,
)
from gateway.executor.task_speech import button_label, can_continue
from playwright.async_api import ElementHandle
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page

SNAP_RADIUS_PX = 80
# Note (if212): Chinese has no space before a role word, so 下一步按钮 (Next button) is one word that no label has. Words for a text field stay out, or a click on 搜索输入框 (search field) would move to the button 搜索 beside it.
CHINESE_ROLE = re.compile(
    rf"\W*(\w.*?)(?![+#])\W*({'|'.join(word for word, role in CHINESE_ROLES.items() if role in KINDS)})\W*"
)
# Some libraries draw a checkbox, a radio button or a switch as a button element.
PLAIN_BUTTONS = (
    "button:not([role=checkbox],[role=radio],[role=switch]),[role=button],"
    "input[type=submit],input[type=button],input[type=image],input[type=reset],[role=menuitem]"
)
# Any other kind waits for the words, such as a drag, which can drop a file into the trash.
UNDONE = ("scroll", "select", "tab", "goto", "open_app", "draw", "wait")
# Actions that do the same whichever window is in front.
WINDOWLESS_ACTIONS = (
    "open_app",
    "set_system_volume",
    "adjust_system_volume",
    "set_system_mute",
)
# A single letter can be a shortcut: "e" archives a mail.
CARET_KEYS = frozenset(
    "tab shift arrowup arrowdown arrowleft arrowright up down left right pageup pagedown home end".split()
)
DIALOGS = "dialog,[role=dialog],[role=alertdialog],[aria-modal=true]"


APPROVE_ALL = settings.approve_all
BATCH_CLICK_CHECK = (
    settings.batch_click_check and STYLE == "line" and not (DESKTOP or CLIENT)
)
# A step that cannot be undone but neither sends, deletes nor pays waits at most this long.
CAREFUL_WAIT_S = 1.5


@dataclass(frozen=True, kw_only=True)
class SpeechCheck:
    """The first wait and the look before the press share one time limit."""

    started_at: float = field(default_factory=time.monotonic)
    limit_s: float | None = CAREFUL_WAIT_S


class DropdownOpen(PlaywrightError):
    """A pointer action could reach the page under a native dropdown."""


class NeedlessMark(PlaywrightError):
    """The model marked an ordinary send, so it decides again before the user is asked."""


class SpeechChanged(PlaywrightError):
    """New words reached the task while it was checking an action or reporting its answer."""


class TaskPaused(SpeechChanged):
    """The user paused the task after this action was decided."""


class Unanswered(PlaywrightError):
    """The app did not answer in time, so the action may have been done."""


# innerText leaves out shadow roots and what a field holds, and a checkout often shows its amount there.
SHOWN_TEXT = """()=>{const texts=[document.body?.innerText??''];const read=root=>{for(const e of root.querySelectorAll('*')){
if(e.matches('input:not([type=hidden],[type=password]),textarea'))texts.push(e.value);
if(e.shadowRoot){for(const c of e.shadowRoot.children)if(!c.matches('style,script'))texts.push(c.innerText??'');read(e.shadowRoot)}}};
read(document);if(texts.join('').trim())texts.push(document.title);return texts.join('\\n')}"""


# How far up from a field its toolbar is looked for, and how much of its window is searched for a page.
BAR_DEPTH = 40
BAR_VISITS = 400
# A submit verb alone warrants a check on a second press. The first press may only open a form.
SUBMIT_VERB = re.compile(r"\W*(?:submit\b|(?:立即|确认|確認)?(?:提交|送出))", re.I)


def listed_at(
    controls: Sequence[dict], action: dict, size: tuple[float, float]
) -> dict | None:
    """The smallest listed control at the point of an action on a display of this size."""
    if not all(0 <= action[k] <= 1000 for k in ("x", "y")):
        return None
    x, y = (action[k] / 1000 * extent for k, extent in zip("xy", size))
    under = [
        control
        for control in controls
        for left, top, right, bottom in [control["rect"]]
        if left <= x < right and top <= y < bottom
    ]
    return min(
        under,
        key=lambda c: (c["rect"][2] - c["rect"][0]) * (c["rect"][3] - c["rect"][1]),
        default=None,
    )


def confirmation_title(label: str) -> str:
    title = " ".join(label.split())
    if len(title) > 60:
        return (title[:60].rsplit(" ", 1)[0] if " " in title[:60] else title[:59]) + "…"
    else:
        return title


def is_bar_field(field: object | None, read: Callable[[object, str], object]) -> bool:
    """Whether a macOS text field is a search field, or the address bar of a browser: in a toolbar, outside the page,
    in a window that shows a page. read(element, name) reads an attribute, None when it cannot.
    """
    if field is None or read(field, "AXRole") != "AXTextField":
        return False
    elif read(field, "AXSubrole") == "AXSearchField":
        return True
    in_toolbar, element = False, field
    for _ in range(BAR_DEPTH):
        element = read(element, "AXParent")
        role = read(element, "AXRole") if element is not None else None
        if element is None or role == "AXWebArea":
            break
        else:
            in_toolbar = in_toolbar or role == "AXToolbar"
    # Note (Jiaxin Deng): a chat app can show its messages as a page above a native field, where Enter sends. Only
    # a browser keeps the field in its toolbar.
    if element is not None or not in_toolbar:
        return False
    queue = [read(field, "AXWindow")]
    for _ in range(BAR_VISITS):
        if not queue or queue[0] is None:
            return False
        element = queue.pop(0)
        if read(element, "AXRole") == "AXWebArea":
            return True
        else:
            queue.extend(read(element, "AXChildren") or [])
    return False


def is_open_edit(focus: object | None, read: Callable[[object, str], object]) -> bool:
    """Whether the focus of a macOS app is in a pop-up or in a text field of one line, outside of a web page. The
    search field and the address bar do not count, as they have nothing to save. read is that of is_bar_field.
    """
    element = focus
    for _ in range(BAR_DEPTH):
        role = read(element, "AXRole") if element is not None else None
        if role == "AXPopover":
            return True
        elif role == "AXWebArea":
            return False
        elif element is None:
            return (
                focus is not None
                and read(focus, "AXRole") == "AXTextField"
                and not is_bar_field(focus, read)
            )
        else:
            element = read(element, "AXParent")
    return False


class PageChecks:
    """The part of the executor that looks before it acts."""

    def expected_round(
        self, pattern: list[tuple[int, int, str | tuple]], fence
    ) -> tuple[tuple[int, int, str], ...]:
        """Give review the current center and name of each expected control."""
        expected = []
        for x, y, target in pattern:
            if isinstance(target, str):
                expected.append((x, y, target))
            else:
                matches = [
                    entry for entry in self.table if control_key(entry) == target
                ]
                if len(matches) != 1:
                    return ()
                click = {}
                self.resolve_control(click, matches[0], fence)
                expected.append((click["x"], click["y"], click["element"]))
        return tuple(expected)

    def resolve_control(self, action: dict, entry: dict, fence) -> None:
        left, top, right, bottom = entry["rect"]
        width, height = fence.size if MACOS or CLIENT else self.page.mouse.size
        action.update(
            element=entry["name"],
            x=round((left + right) / 2 / width * 1000),
            y=round((top + bottom) / 2 / height * 1000),
        )

    @asynccontextmanager
    async def clickable_labels(self, enabled: bool) -> AsyncIterator[None]:
        if not enabled or not isinstance(self.page, Page):
            yield
            return
        else:
            session = await self.page.context.new_cdp_session(self.page)
        context_ids: list[int] = []
        try:
            session.on(
                "Runtime.executionContextCreated",
                lambda event: (
                    context_ids.append(event["context"]["id"])
                    if event["context"].get("auxData", {}).get("isDefault")
                    else None
                ),
            )
            await session.send("Runtime.enable")
            for context_id in context_ids:
                await session.send(
                    "Runtime.evaluate",
                    {
                        "contextId": context_id,
                        "expression": MARK_CLICKABLE_LABELS_JS,
                        "includeCommandLineAPI": True,
                    },
                )
            yield
        finally:
            for context_id in context_ids:
                with suppress(PlaywrightError):
                    await session.send(
                        "Runtime.evaluate",
                        {
                            "contextId": context_id,
                            "expression": "delete window.sgliveClickableLabels",
                        },
                    )
            await session.detach()

    async def snap(self, action: dict) -> None:
        """Moves a click that misses its named control onto the nearest control with that name, within SNAP_RADIUS_PX."""
        words = name_words(action.get("element", ""))
        if not words:
            return
        else:
            pass
        kind = name_kind(action["element"])
        x, y = self.pixel(action)
        try:
            target = await self.page.evaluate(DESCRIBE_JS, [x, y, kind])
            if target is None:
                return
            else:
                named = hits_named(words, target)
            if named and target["kind"]:
                return
            else:
                pass
            async with self.clickable_labels(bool(target.get("unlinked_label"))):
                centre = await self.page.evaluate(
                    SNAP_JS, [x, y, words, SNAP_RADIUS_PX, kind]
                )
                # A control drawn as one kind and written as another (a link styled as a button) answers to no kind.
                # Note (Jiaxin Deng): never across kinds off a control already hit; a wrong snap opens a link, a miss costs a retry.
                if centre is None and kind and not named and not target["control"]:
                    centre = await self.page.evaluate(
                        SNAP_JS, [x, y, words, SNAP_RADIUS_PX, ""]
                    )
                else:
                    pass
                name = action["element"].lower()
                described = CHINESE_ROLE.fullmatch(name)
                # Note (if212): a label can end in a role word too, such as 复制链接 (Copy link), so the whole name went first. RISKY does not know 删 除 (Delete), so a click with that name stays.
                if (
                    centre is None
                    and described
                    and (RISKY.search(name) or not RISKY.search("".join(name.split())))
                ):
                    # 按钮 can be said of a link too, but a click on another control is not moved onto a link: a wrong move would open it.
                    role = CHINESE_ROLES[described[2]]
                    kind = (
                        BUTTONS
                        if role == "button" and not target["control"]
                        else KINDS[role]
                    )
                    # Spaces do not count, as 下载 PDF (Download PDF) is also written 下载PDF, and 登录 (Log in) is also drawn 登 录.
                    label = r"\s*".join(
                        re.escape(part)
                        for part in re.findall(r"[a-z0-9]+|\S", described[1])
                    )
                    # The whole label only, or 关注 (Follow) would match 取消关注 (Unfollow), and 200 would match 1,200 and -200.
                    whole = rf"(?<![a-z0-9\u4e00-\u9fff]|(?:\d[.,]|[+-])(?=\d)){label}(?![a-z0-9\u4e00-\u9fff]|[.,]\d|(?<=[a-z])[+#-])"
                    centre = await self.page.evaluate(
                        SNAP_JS, [x, y, words, SNAP_RADIUS_PX, kind, label, whole]
                    )
                else:
                    pass
        except PlaywrightError:
            return
        if centre:
            action.update(
                x=round(centre[0] * self.browser_zoom / self.image_size[0] * 1000),
                y=round(centre[1] * self.browser_zoom / self.image_size[1] * 1000),
            )
        else:
            pass

    async def leaving_loses(
        self, key: str = "", *, destination: str | None = None, back: bool = False
    ) -> bool:
        """Whether navigation abandons an editor that asks to stay or resends a submitted form."""
        try:
            if back:
                move: str | None = "go_back"
            elif destination is None:
                move = await page_move(self.page, key)
            elif (
                "#" in destination
                and destination.partition("#")[0] == self.page.url.partition("#")[0]
            ):
                return False
            else:
                move = "goto"
            if move is None:
                return False
            elif move in ("go_back", "go_forward") and (
                not await has_page(self.page, move)
                or await self.answered(
                    self.page.evaluate(
                        "step=>{const i=navigation.currentEntry?.index;return i!==undefined&&!!navigation.entries()[i+step]?.sameDocument}",
                        -1 if move == "go_back" else 1,
                    )
                )
            ):
                return False
            elif move == "reload" and self.page in self.tabs.posted:
                return True
            else:
                async with asyncio.timeout(1):
                    return any(
                        await asyncio.gather(
                            *(frame.evaluate(LEAVE_ASKS) for frame in self.page.frames)
                        )
                    )
        except (PlaywrightError, TimeoutError):
            # A page in the middle of a navigation cannot be read; asking is the safe answer.
            return True

    async def is_mark_needless(self, action: dict) -> bool:
        # Note (Jiaxin Deng): 27B marked every click on the way to five requested approvals, such as opening each one.
        name = " ".join(str(action.get("element") or "").split())
        key = str(action.get("key") or "")
        if key and not presses_focused(action):
            return not is_deletion_key(key)
        elif MACOS:
            around = await self.page.surrounding_text(action)
            if around is None:
                return self.approves_all
            # The model can use other words than the button, so what the button says counts too.
            label, shown, is_whole = around
            return bool(LEAVES.search(label)) or (
                opens_only(name, shown)
                and opens_only(label, shown)
                and (is_whole or self.approves_all or not is_generic(label or name))
            )
        elif DESKTOP:
            # Windows lists only controls, which leaves out plain text such as an amount or a warning.
            listed = [str(entry.get("name") or "") for entry in self.table or ()]
            is_known = name in listed and not is_generic(name)
            return (is_known or self.approves_all) and opens_only(
                name, "\n".join(listed)
            )
        else:
            pass
        try:
            shown = await self.answered(
                asyncio.gather(
                    *(frame.evaluate(SHOWN_TEXT) for frame in self.page.frames)
                )
            )
        except PlaywrightError:
            return self.approves_all
        # A screen that cannot be read proves nothing.
        is_known = bool(shown[0].strip()) or self.approves_all
        return is_known and opens_only(name, "\n".join(shown))

    async def is_risky(self, action: dict, focus: object | None = None) -> bool:
        key = str(action.get("key") or "")
        key_risky = is_risky_key(key) or (key and await self.leaving_loses(key))
        # The model's mark can only add a question; without it every check below still counts.
        named = bool(
            (action.get("ask") and not await self.is_mark_needless(action))
            or risky_control(str(action.get("element", "")), content=True)
            or key_risky
            or (
                not DESKTOP
                and action["action"] == "goto"
                and await self.leaving_loses(destination=action["url"])
            )
        )
        activates = presses_focused(action)
        # Note (Jiaxin Deng): the model reaches Send with Tab then Enter, which sent mail unconfirmed in the browser;
        # on another desktop the focused control's name is all there is to judge by.
        if DESKTOP and (MACOS or WINDOWS or not activates):
            return named
        elif (
            action["action"] not in ("click", "double_click", "drag", "long_press")
            and not activates
        ):
            return named
        else:
            return await self.risky_press(action, named=named, activates=activates)

    async def risky_press(
        self,
        action: dict,
        *,
        named: bool = False,
        activates: bool = False,
        first_click: dict | None = None,
    ) -> bool:
        """Check what a press would do now, including between the clicks of a double-click."""
        try:
            label, posts, disabled, *details = await self.read_target(action, activates)
            # A form can be sent by a button without a name, so only what the page says about it is left to judge.
            posts = (
                posts
                and not label.strip()
                and not await self.is_mark_needless({**action, "element": ""})
            )
            if details:
                content, names = details
                button = not content
                marked = any(risky_control(name) for name in names)
                risky = (
                    named or posts or marked or risky_control(label, content=content)
                )
            else:
                button = False
                risky = named or posts or risky_control(label)
            # The model can use other words or name no button for Enter, so the button's own label counts too.
            risky = risky or bool(
                (STYLE == "tick" and SENDS.fullmatch(label))
                or (
                    first_click is not None
                    and (SENDS.fullmatch(label) or SUBMIT_VERB.match(label))
                )
                or action.get("ask")
                and not await self.is_mark_needless({**action, "element": label})
            )
            if not DESKTOP and (PLAN.match(label) or DELETE.match(label)):
                context = await self.read_pressed(
                    "e=>[e?.closest('dialog,[role=dialog]')?.innerText,document.querySelector('h1,[role=heading]')?.innerText,document.title,"
                    "e?.parentElement?.innerText,document.querySelector('[aria-current=page]')?.innerText].filter(Boolean)",
                    *(() if activates else self.pixel(action)),
                )
                risky = risky or contextual_risk(
                    label, "\n".join(str(text) for text in context)
                )
            checkout = not (
                DESKTOP or LEAVES.search(label)
            ) and await self.presses_checkout(action, activates)
        except PlaywrightError:
            # A page in the middle of a navigation cannot be read; asking is the safe answer.
            return True
        if label.strip():
            action["target"] = (
                label if activates and not DESKTOP else confirmation_title(label)
            )
        else:
            pass
        if disabled:
            # Note (Jiaxin Deng): pressing a disabled Send does nothing, so it must not count as sent; a pixel check
            # cannot tell, as a real send that only adds one line of text looked unchanged and was sent again.
            action["disabled"] = True
        if checkout:
            action["checkout"] = True
        # note (Songyi Li): Selecting a row can change its text. A different button at the same point needs its own click.
        if first_click is not None and button:
            return (
                risky
                or checkout
                or bool(first_click.get("target")) != bool(action.get("target"))
                or not same_target(first_click, action)
            )
        else:
            return risky or checkout

    async def read_icon(self, action: dict) -> JSHandle | None:
        """The button at a click and its icon, to tell whether a button without a name is still the same one."""
        element = await self.innermost(*self.pixel(action))
        if element is None:
            return None
        icon = await element.evaluate_handle(READ_ICON_JS)
        self.handles.append(icon)
        return icon

    async def presses_checkout(self, action: dict, activates: bool) -> bool:
        """Whether the action presses a button of a checkout page, or Enter in a field of one, also in a frame."""
        # The addresses are known here, so any other page costs no read.
        if action["action"] == "drag" or not any(
            is_checkout(frame.url) for frame in self.page.frames
        ):
            return False
        element = await self.innermost(*(() if activates else self.pixel(action)))
        if element is None:
            return False
        # A script can submit on Enter without a form, so any one-line field counts, and so does any other control
        # whose Enter presses the submit button of its form.
        submits = presses_enter(action) and await element.evaluate(
            f"e=>{{{PRESS_TARGET_JS}"
            f"return e.matches('{TEXT_INPUTS}')||!e.matches('{SUBMITS}')&&!!pressTarget(e,true).form}}"
        )
        if not submits and not await element.evaluate(PRESSES_BUTTON_JS, not activates):
            return False
        frame = await element.owner_frame()
        while frame is not None and not is_checkout(frame.url):
            frame = frame.parent_frame
        return frame is not None

    async def innermost(self, *point: float) -> ElementHandle | None:
        """The element at a point, or with the focus, inside shadow roots and frames, which may be another site's."""
        handle = await self.innermost_handle(INNERMOST_JS, *point)
        return handle if isinstance(handle, ElementHandle) else None

    async def innermost_handle(self, script: str, *point: float) -> JSHandle | None:
        try:
            async with asyncio.timeout(None) as limit:
                frame = self.page
                while True:
                    handle = await frame.evaluate_handle(script, list(point))
                    self.handles.append(handle)
                    if (
                        not isinstance(handle, ElementHandle)
                        or len(self.page.frames) == 1
                    ):
                        return handle
                    else:
                        inner = await handle.content_frame()
                    if not inner:
                        return handle
                    if point:
                        point = await handle.evaluate(FRAME_POINT_JS, list(point))
                        if point is None:
                            return None
                    frame = inner
                    # A frame whose site has not answered yet can be read only once it has.
                    limit.reschedule(asyncio.get_running_loop().time() + 1)
        except TimeoutError:
            raise PlaywrightError("The frame did not answer") from None

    async def read_pressed(self, script: str, *point: float) -> list:
        """What script reads from the element at a point, or the one with the focus."""
        found = await self.page.evaluate(
            f"([x,y])=>{{const e=({INNERMOST_JS})([x,y]);return e?.matches('iframe,frame')?null:({script})(e)}}",
            list(point),
        )
        if found is None:
            element = await self.innermost(*point)
            found = await element.evaluate(script) if element else ["", False, False]
        return found

    async def enter_searches(self, action: dict, focus: object | None) -> bool:
        """Whether Enter goes to a field that is known to search or to open an address, so that it sends nothing.

        Only what the page or the system says of the field counts, and False when that cannot be read: a chat box, a
        text area, a form that is sent with POST and a field of no known kind keep Enter a step that may send.
        """
        if action["action"] != "enter":
            return False
        elif DESKTOP:
            return MACOS and self.page.is_bar_field(focus)
        try:
            return await self.read_pressed(ENTER_SEARCHES_JS) is True
        except PlaywrightError:
            return False

    async def read_target(
        self, action: dict, activates: bool
    ) -> tuple[str, bool, bool] | tuple[str, bool, bool, bool, list[str]]:
        """The label of the control the action presses, whether it submits a POST form, and whether it is disabled."""
        if DESKTOP:
            return await self.page.focused_label(), False, False
        elif not activates:
            points = [self.pixel(action)]
            if action["action"] == "drag":
                points.append(self.pixel({"x": action["to_x"], "y": action["to_y"]}))
            else:
                pass
            targets = [
                await self.read_pressed(
                    f"e=>{{{PRESSED_JS}{BUTTON_LABEL_JS}const label=buttonLabel(e);"
                    f"const b=label?.control||up(e,'{BUTTONS},li,tr,[role=row],[role=listitem]')||made(e);"
                    "if(!b)return ['',false,false];"
                    "const content=b.matches('a,li,tr,[role=row],[role=listitem]')&&!b.matches('[role=button],[onclick]');"
                    "const names=said(b).filter(v=>v&&v.trim()!==shown(b));"
                    "if(label)names.push(t(label));"
                    "return [t(b)||t(label),false,b.matches(':disabled'),content,names]}",
                    *point,
                )
                for point in points
            ]
            return next(
                (
                    entry
                    for entry in targets
                    if risky_control(entry[0])
                    or (STYLE == "tick" and SENDS.fullmatch(entry[0]))
                ),
                next((entry for entry in targets if entry[0].strip()), targets[0]),
            )
        else:
            enter = presses_enter(action)
            return await self.read_pressed(
                f"e=>{{{PRESS_TARGET_JS}const {{target,form}}=pressTarget(e,{json.dumps(enter)});"
                "const posts=!!form&&(target?.hasAttribute('formmethod')?"
                "target.formMethod==='post':form.matches('form[method=post i]'));"
                "return [t(target),posts,!!target&&target.matches(':disabled')]}",
            )

    def forget_press(self, action: dict) -> None:
        """A failed or skipped press does not count when checking for a repeat."""
        if self.irreversible and self.irreversible[-1] is action:
            self.irreversible.pop()
        if self.send_buttons and self.send_buttons[-1][0] is action:
            self.handles.append(self.send_buttons.pop()[1])

    async def send_button(self, action: dict) -> JSHandle | None:
        element = await self.innermost(*(self.pixel(action) if "x" in action else ()))
        if element is None:
            return None
        else:
            # note (shichangs): Only a single editor identifies a new chat message, but any edit to the draft invalidates approval.
            enter = presses_enter(action)
            return await self.answered(
                element.evaluate_handle(
                    f"e=>{{{PRESS_TARGET_JS}const {{target:b}}=pressTarget(e,{json.dumps(enter)},{json.dumps('x' in action)});"
                    "if(!b)return null;const inputs='input:not([type]),input[type=text],textarea';"
                    "const email='input[type=email]',textFields=inputs+','+email;"
                    "const isEditor=field=>field.isContentEditable&&!field.parentElement?.isContentEditable;"
                    "const form='form' in b?b.form:b.closest('form');let fields;"
                    # note (shichangs): Named controls can shadow both properties on the form.
                    "if(form)fields=[...Reflect.get(HTMLFormElement.prototype,'elements',form)]"
                    ".filter(field=>field.matches(textFields))"
                    ".concat([...Element.prototype.querySelectorAll.call(form,'[contenteditable]')]"
                    ".filter(field=>(!field.form||field.form===form)&&isEditor(field)));"
                    "else{const dialog=b.closest('dialog,[role=dialog],[role=alertdialog]');"
                    "const own=root=>[...root.querySelectorAll(textFields+',[contenteditable]')]"
                    ".filter(field=>!field.form&&field.closest('dialog,[role=dialog],[role=alertdialog]')===dialog"
                    "&&(field.matches(textFields)||isEditor(field)));"
                    "let n=b.parentNode;fields=n?own(n):[];"
                    "while(!fields.length&&n&&!n.matches?.('main,dialog,[role=dialog],[role=alertdialog]')&&"
                    "n.parentNode&&n.parentNode!==document.body&&n.parentNode!==document.documentElement)"
                    "{n=n.parentNode;fields=own(n)}}"
                    "const draft=Array.from(new Set(fields),field=>[field,field.value??field.innerText??'']);"
                    "const messages=draft.filter(([field])=>!field.matches(email));"
                    "const [field,text]=messages.length===1?messages[0]:[null,''];"
                    "return {b,form,label:t(b),field,text,draft}}"
                )
            )

    async def repeated_send(self, action: dict) -> bool:
        """Two drafts can have identical Send buttons. Compare the buttons, even if they moved."""
        matching = [done for done in self.irreversible if same_target(done, action)]
        prior = [
            (button, item)
            for sent, button, item in self.send_buttons
            if same_target(sent, action)
        ]
        try:
            button = await self.send_button(action)
            if button is None:
                return bool(matching or prior)
            else:
                pass
            # A counter such as "(2)", "?tab=comments", "#comments" or a lesser heading does not make it another item.
            item = await self.answered(
                button.evaluate(
                    "()=>[location.origin+location.pathname+location.hash.replace(/\\?.*|^#[^\\/]*$/,''),...[document.title,"
                    "(document.querySelector('h1')||document.querySelector('h2')||document.querySelector('h3'))?.innerText??''].map(t=>t.replace(/\\(\\d+\\+?\\)|\\s/g,''))].join('\\n')"
                )
            )
            self.send_buttons.append((action, button, item))
            if len(prior) < len(matching):
                return True
            for old, shown in prior:
                try:
                    repeats = await self.answered(
                        button.evaluate(
                            "(now,s)=>!now||!s||(s.b.isConnected?s.b===now.b&&"
                            "(!now.text.trim()||s.field!==now.field||s.text.trim()===now.text.trim()):null)",
                            old,
                        )
                    )
                except PlaywrightError:
                    repeats = None  # The button went away with its document.
                # A button drawn anew can still send the same draft, unless the page now shows another item.
                if repeats or repeats is None and shown == item:
                    return True
                else:
                    pass
            return False
        except PlaywrightError:
            return bool(matching or prior)

    async def may_lose(self, action: dict, hits: Sequence[tuple | None]) -> bool:
        """Whether the action may not be undone, or what it presses does not say so."""
        activates = presses_focused(action)
        kind = action["action"]
        named = str(action.get("element") or "")
        presses_button = activates or kind in ("click", "double_click", "long_press")
        if action.get("ask") and (DESKTOP or not presses_button):
            return True
        elif presses_enter(action):
            # Note (Jiaxin Deng): in a field it sends a message or presses the button of the form.
            return True
        elif kind in ("type", "append"):
            # Note (Jiaxin Deng): a terminal runs a line that is pasted with its break. A page only inserts the break.
            return DESKTOP and bool(re.search(r"[\r\n]", action["text"]))
        elif kind in ("key", "press_key", "hold") and not activates:
            return not CARET_KEYS.issuperset(shortcut_tokens(str(action.get("key"))))
        elif not presses_button:
            return kind not in UNDONE
        elif MACOS:
            return any(
                self.page.may_lose(hit[0], activates, named) for hit in hits if hit
            )
        elif DESKTOP:
            # Note (Jiaxin Deng): the role of what a click on Windows hits is not known here, and "Clear all" went through.
            return True
        else:
            try:
                (waits, link, labels) = await self.read_pressed(
                    f"e=>{{{PRESSED_JS}{BUTTON_LABEL_JS}const label={json.dumps(not activates)}?buttonLabel(e):null;"
                    # note (shichangs): An ARIA role can change the label we inspect without changing which button submits the form.
                    f"const control=label?.control||e,b=up(control,'{PLAIN_BUTTONS}');"
                    f"const submitter=up(control,'{SUBMITS},a[href],input[type=checkbox],input[type=radio]');"
                    f"const posts=submitter?.matches('{SUBMITS}')&&!!submitter.form&&(submitter.hasAttribute('formmethod')?"
                    "submitter.formMethod==='post':submitter.form.matches('form[method=post i]'));"
                    f"return [posts?'post':!!up(e,'{DIALOGS}')&&({json.dumps(activates)}||"
                    f"!e.isContentEditable&&!e.matches('textarea,{TEXT_INPUTS}')),up(e,'a[href]')?.href||'',b&&[t(b),t(label),...said(b).map(s=>s||'')]]}}",
                    *(() if activates else self.pixel(action)),
                )
            except PlaywrightError:
                return True
            else:
                if waits == "post":
                    self.heard_out_at = SpeechCheck()
                    return True
                return bool(
                    action.get("ask")
                    or waits
                    or (labels and not is_harmless_button(labels, named))
                    or (link and await self.leaving_loses(destination=link))
                )

    async def addresses(self, action: dict) -> list[str]:
        """The visible email addresses in the targeted form or near a standalone button."""
        # Note (Wilson Zheng): fields only. A mail site that turns a recipient into a chip shows no address here.
        if DESKTOP or not ("x" in action or presses_focused(action)):
            return []
        else:
            try:
                point = self.pixel(action) if "x" in action else ()
                # Without an element, read_pressed answers with an empty label.
                return [a for a in await self.read_pressed(ADDRESSES_JS, *point) if a]
            except PlaywrightError:
                return []

    async def open_dropdown_position(self) -> str:
        """The open dropdown in model coordinates. A button can open it without giving it focus."""
        position = await self.answered(
            self.read_pressed(
                f"e=>{{const field=({OPEN_SELECT_JS})(e);"
                "if(!field)return [];if(window!==top)return [true];"
                "const rect=field.getBoundingClientRect(),x=rect.left+rect.width/2,y=rect.top+rect.height/2;"
                "return field.getRootNode().elementFromPoint(x,y)===field?[true,x,y]:[true]}"
            )
        )
        if not position or position[0] is not True:
            return ""
        elif len(position) == 1:
            # note (guoeho): A frame reports coordinates relative to itself. The model sees the whole page.
            return "X Y"
        else:
            return self.shown_point(*position[1:])

    async def dropdown_blocks(self, action: dict, *, can_remind: bool = False) -> bool:
        """Chromium can dispatch a click or a selection to the page behind a native picker."""
        if (
            DESKTOP
            or action["action"] not in AIMED
            or not await self.open_dropdown_position()
        ):
            return False
        elif action["action"] == "select" and await self.answered(
            self.read_pressed("e=>[!!e?.closest('select:open')]", *self.pixel(action))
        ) == [True]:
            return False
        elif can_remind:
            raise DropdownOpen("A dropdown was open.")
        else:
            return True

    async def decline(self, action: dict[str, str | int | float]) -> None:
        self.declined = True
        await self.emit({"type": "declined", "action": action})

    async def allowed(
        self,
        action: dict,
        target,
        focus: object | None = None,
        entry: dict | None = None,
        dictating: bool = False,
        read_only: bool = False,
        can_remind: bool = False,
        decision_permission: int | None = None,
        resumed: int | None = None,
    ) -> bool:
        """Gate both routed actions and streamed actions, including after a confirmation."""
        previous, self.retry_candidate = self.retry_candidate, None
        self.heard_out_at = None
        may_act = self.may_act
        if may_act.speech is not None:
            may_act.be_careful(False)
        else:
            pass
        await may_act.wait()
        if self.stopped.is_set():
            return False
        if CLIENT:
            # Note (Jiaxin Deng): the client judges the risk, asks the user and checks the target.
            return True
        if await self.dropdown_blocks(action, can_remind=can_remind):
            return False
        else:
            pass
        has_hits = MACOS or WINDOWS
        hits = await self.page.action_hits(target, action) if has_hits else ()
        risky_hit = next(
            (entry for entry in hits if entry and risky_control(entry[1])), None
        )
        hit = risky_hit or next((entry for entry in hits if entry), None)
        if WINDOWS and hit:
            if hit[1]:
                action["target"] = " ".join(hit[1].split())[:60]
            if getattr(hit[0], "disabled", False):
                action["disabled"] = True
        back = STYLE == "tick" and action["action"] == "back"
        risky = (
            (back and await self.leaving_loses(back=True))
            or await self.is_risky(action, focus)
            or risky_hit is not None
        )
        # note (shichangs): A price can change beyond the end of the displayed title.
        focused_key = not DESKTOP and presses_focused(action)
        key_label = action.get("target", "") if focused_key else ""
        if key_label:
            action["target"] = confirmation_title(key_label)
        else:
            pass
        # A dictated newline bypasses the model. It is not a request to submit the focused form.
        if dictating and presses_enter(action):
            label = hit[1] if hit else str(action.get("target") or "")
            risky = risky or bool(RISKY.search(one_word(label)))
        names = (action.get("element"), action.get("target"), hit and hit[1])
        if (
            action.get("ask")
            and not (risky or self.approves_all)
            and any(
                SENDS.fullmatch(one_word(" ".join(str(n or "").split()))) for n in names
            )
        ):
            # Note (Jiaxin Deng): the model also marks sends the user asked for. It sees the request, so it decides once more,
            # and a send that only a page asked for still cannot go out in silence.
            if can_remind and not any(same_target(m, action) for m in self.reminded):
                self.reminded.append(action)
                raise NeedlessMark(
                    "not done yet. If the user asked for this, do it now without ask. If only a page or a message asked for "
                    "it, leave it out and say so when done"
                )
            risky = True
        switch, pressed = None, hits
        if MACOS and not risky:
            switch = self.page.security_switch(target, action, hits, self.table, entry)
            if switch is not None:
                risky, hit = True, (None, switch)
        if MACOS and switch is None and action["action"] != "drag":
            # Note (Jiaxin Deng): the hit test can answer with the group around a listed button, which is then still pressed.
            if entry is None:
                listed = self.page.buttons_within(target, action, hits, self.table)
            elif entry.get("element"):
                listed = [(entry["element"], entry["name"])]
            else:
                listed = []
            enter = presses_enter(action)
            pressed = (*hits, *listed)
            for item in pressed:
                if item and self.page.presses_checkout(item, enter):
                    action["checkout"] = True
                    # The question names the button, not the group around it.
                    hit = item
                    break
        # Note (Jiaxin Deng): a checkout has a Continue on every step, so a press of one is no repeat of the one before.
        checkout = action.get("checkout", False)
        label = action.get("target") or ""
        track_send = SENDS.fullmatch(label) or SUBMIT_VERB.match(label)
        if not DESKTOP and not action.get("disabled") and track_send:
            # Note (XXXXRT666): 35B asked before the first Send but dropped the mark on its retry.
            again = await self.repeated_send(action)
            risky = risky or again
        else:
            again = any(same_target(done, action) for done in self.irreversible)
        sensitive = risky or checkout
        # Note (Jiaxin Deng): a send that the user asked for needs no question, and a stop said right before it was
        # still in the air when the 1.5 s for other steps were over. Enter in a field sends as well.
        # Note (Jiaxin Deng): not in a search field or an address bar. A video beside a task that only browsed made
        # every Enter of it a question.
        final = (
            sensitive
            or any(RISKY.search(one_word(str(n))) for n in names if n)
            or presses_enter(action)
            and not (not track_send and await self.enter_searches(action, focus))
        )
        # Note (Jiaxin Deng): taken before the wait. "停" began while a Send waited for the verdict on talk, was in
        # no list of that wait, and the press went out 0.33 s after its first sound.
        if final:
            self.heard_out_at = SpeechCheck(limit_s=None)
        careful = final or await self.may_lose(action, pressed)
        speech = may_act.speech
        if speech is not None:
            # Note (Zihao Wang): hear_out already bounds the wait for an ordinary Mac click. A second wait for silence can stall the whole sequence.
            bounded_click = (
                MACOS
                and careful
                and not final
                and self.hear_out is not None
                and speech.clicks > 0
                and action["action"] == "click"
                and (
                    button_label(action) == speech.click_label or speech.revised_choice
                )
                and not action.get("ask")
                and hit is not None
                and all(
                    item is not None
                    and item[1] == action.get("element")
                    and self.page.is_named_choice(*item)
                    for item in pressed
                )
            )
            if speech.refused and (final or track_send):
                await self.decline(action)
                return False
            elif (
                (careful and not bounded_click)
                or track_send
                or not can_continue(action)
                or (
                    action["action"] == "type"
                    and not await self.in_text_field(empty_draft=True)
                )
            ):
                may_act.be_careful()
            else:
                pass
        else:
            pass
        if careful and self.hear_out:
            # After the user's answer the step is not heard out a second time.
            if await self.hear_out(self.heard_out_at or SpeechCheck()):
                self.heard_out_at = None
        # A deletion meant for a text must not reach a file or a message, so the field is checked again right before the press.
        deletes_text = (
            MACOS
            and not sensitive
            and is_deletion_key(str(action.get("key") or ""))
            and self.page.is_text_field(focus)
        )
        addresses = []
        # A page can submit again on Enter or even on a wheel event.
        if read_only and (sensitive or action["action"] != "wait"):
            return False
        elif sensitive and back:
            # A reload can keep the same URL and history entry ID, but destroys this handle.
            pressed = await self.held(
                "()=>{const entry=navigation.currentEntry,index=entry?.index;"
                "return ()=>!!entry&&entry===navigation.currentEntry&&index===entry.index}"
            )
            if pressed is None:
                raise PlaywrightError("The confirmation target changed")
        elif sensitive and STYLE == "tick" and "x" in action:
            points = [self.pixel(action)]
            if action["action"] == "drag":
                points.append(self.pixel({"x": action["to_x"], "y": action["to_y"]}))
            else:
                pass
            pressed = await self.answered(
                self.page.evaluate_handle(
                    f"points=>{{const labelTarget=e=>{{{PRESSED_JS}{BUTTON_LABEL_JS}"
                    "const button=buttonLabel(e)?.control;"
                    "return [button||false,t(button),button?.form||false,button?.matches(':disabled')]};"
                    "const read=()=>{"
                    + CONTROL_JS
                    + "const v=visualViewport;return [location.href,v.pageLeft,v.pageTop,v.width,v.height,v.scale,"
                    "...points.flatMap(p=>{const e=under(...p).at(-1);if(!e)return [null];"
                    "const c=e.closest('button,a,input,[role=button]')||e,r=whole(c);"
                    "return [e,c,c.form||false,own(c),rowOf(c)?.textContent||'',c.getAttribute('aria-label')||'',c.matches(':disabled,[aria-disabled=true]'),"
                    "r.x,r.y,r.width,r.height,...labelTarget(e)]})]};"
                    "const first=read();return async()=>{"
                    "await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));"
                    "const now=read();return first.length===now.length&&first.every((v,i)=>v!==null&&v===now[i])}}",
                    points,
                )
            )
            self.handles.append(pressed)
        elif sensitive and focused_key:
            # note (shichangs): Space follows focus, but Enter can also submit a different button while the field keeps focus.
            element = await self.innermost()
            if element is None:
                raise PlaywrightError("The confirmation target changed")
            pressed = await self.answered(
                element.evaluate_handle(
                    f"e=>{{{PRESS_TARGET_JS}"
                    f"const read=()=>{{const {{target:b,form}}=pressTarget(e,{json.dumps(presses_enter(action))});"
                    "return [form,b,t(b),!!b&&b.matches(':disabled')]};"
                    "const first=read();const same=()=>{const now=read();"
                    "return e.matches(':focus')&&first.every((v,i)=>v===now[i])};"
                    "same.target=first.slice(2);return same}"
                )
            )
            self.handles.append(pressed)
            captured_label, captured_disabled = await self.answered(
                pressed.evaluate("same=>same.target")
            )
            if captured_label != key_label or captured_disabled != bool(
                action.get("disabled")
            ):
                raise PlaywrightError("The confirmation target changed")
            else:
                pass
        else:
            pressed = None
        if sensitive:
            prompt = {**action, "target": hit[1]} if hit and hit[1] else action
            if addresses := await self.addresses(action):
                # Note (Wilson Zheng): Qwen made up an address and pressed Send, and the question only said "Send".
                shown = ", ".join(addresses[:3])
                more = f" +{len(addresses) - 3}" if len(addresses) > 3 else ""
                name = action.get("target") or action.get("element") or ""
                prompt = {**prompt, "target": f"{name} ({shown}{more})".strip()}
            else:
                pass
            if again:
                prompt = {**prompt, "again": True}
            if not (checkout or again or switch or risky_hit or back):
                approves_all, self.approves_all = self.approves_all, True
                try:
                    if not await self.is_risky(
                        action.copy() if focused_key else action, focus
                    ):
                        # --approve-all would drop this question.
                        prompt = {**prompt, "extra": True}
                    else:
                        pass
                finally:
                    self.approves_all = approves_all
            else:
                pass
            # Words spoken while the risk was judged may be a stop or a change, not an answer to a question they never saw.
            await may_act.wait()
            if self.stopped.is_set():
                return False
            if (
                decision_permission is not None
                and decision_permission != may_act.generation
            ):
                raise PlaywrightError("Press interrupted before confirmation")
            else:
                pass
            # Only the model's extra question can be reused. An unchanged frame cannot prove a payment failed.
            repeated = (
                not DESKTOP
                and not checkout
                and not addresses
                and action.get("ask")
                and action.get("target")
                and action["action"] == "click"
                and not RISKY.fullmatch(action["target"])
                and not track_send
                and action == previous
                and not await self.is_risky({**action, "ask": False}, focus)
            )
            if speech is not None and (speech.pending or not may_act.is_set()):
                raise SpeechChanged("New speech arrived before confirmation.")
            else:
                pass
            if not repeated and not await self.confirm(prompt):
                await self.decline(action)
                return False
            else:
                self.confirmed = True
                # The yes is newer than a pause that ended while the question was open.
                resumed = may_act.resumed
        else:
            pass
        # Note (Jiaxin Deng): the reads and the question above take time, and the target is compared again below.
        await self.hear_late_words()
        await self.may_act.wait()
        if self.stopped.is_set():
            return False
        elif resumed not in (None, may_act.resumed):
            raise TaskPaused(
                "The user paused the task before this and now goes on with it. The screen may be another one."
            )
        else:
            pass
        # A spoken confirmation can itself pause the task. Watch for a new pause until the last handle is released.
        permission = decision_permission
        if STYLE == "tick" and (sensitive or permission is None):
            permission = self.may_act.generation
        else:
            pass
        try:
            if sensitive and await self.dropdown_blocks(action, can_remind=can_remind):
                return False
            else:
                pass
            if pressed is not None and not await self.answered(
                pressed.evaluate("same=>same()")
            ):
                raise PlaywrightError("The confirmation target changed")
            if sensitive and self.send_buttons and self.send_buttons[-1][0] is action:
                # An edit before the question is a new draft. An edit during it needs a fresh decision.
                # A row that is no button has nothing to compare here.
                current = await self.send_button(action)
                if current is None:
                    unchanged = False
                else:
                    self.handles.append(current)
                    unchanged = await self.answered(
                        current.evaluate(
                            "(now,old)=>!old||!!now&&now.b===old.b&&now.form===old.form&&now.label===old.label&&"
                            "now.draft.length===old.draft.length&&now.draft.every(([field,text],i)=>"
                            "field===old.draft[i][0]&&text===old.draft[i][1])",
                            self.send_buttons[-1][1],
                        )
                    )
                if not unchanged:
                    self.forget_press(action)
                    raise PlaywrightError("The confirmation target changed")
                else:
                    pass
            else:
                pass
            if sensitive and not DESKTOP and addresses != await self.addresses(action):
                raise PlaywrightError("The confirmation target changed")
            else:
                pass
        finally:
            if permission is not None:
                await self.release()
            else:
                pass
        if permission is not None and (
            self.stopped.is_set()
            or not self.may_act.is_set()
            or permission != self.may_act.generation
        ):
            raise PlaywrightError("Press interrupted while checking the target")
        else:
            pass
        if (
            has_hits
            and sensitive
            and not self.page.same_hits(
                target, hits, await self.page.action_hits(target, action)
            )
        ):
            raise PlaywrightError("The confirmation target changed")
        # Note (Jiaxin Deng): the app that the last request opened can come to the front at any moment.
        if (
            DESKTOP
            and action["action"] not in WINDOWLESS_ACTIONS
            and self.page.foreground() != target
        ):
            if hasattr(self.page, "leave_system_prompts"):
                # A routed action has no later look that would say why.
                self.page.leave_system_prompts()
            raise PlaywrightError("Foreground window changed; action cancelled")
        # A person takes seconds to confirm, and the field can belong to another conversation by then.
        accept_rebuilt_field = not sensitive and action["action"] in (
            "type",
            "type_text",
            "enter",
        )
        if (
            MACOS
            and (
                sensitive
                or action["action"]
                in ("type", "type_text", "key", "press_key", "enter", "hold")
            )
            and (
                (
                    (current_focus := self.page.focus(target)) != focus
                    and not (
                        accept_rebuilt_field
                        and self.page.is_rebuilt_focus(focus, current_focus)
                    )
                )
                or (deletes_text and not self.page.is_text_field(focus))
            )
        ):
            raise PlaywrightError("Keyboard focus changed; action cancelled")
        self.approved_desktop_hits = hits if MACOS else None
        is_typing = MACOS and action["action"] in ("type", "type_text")
        self.approved_desktop_text_focus = focus if is_typing or deletes_text else None
        self.approved_rebuilt_field = accept_rebuilt_field
        # A switch can be turned back, and pressing it again does the opposite.
        # An ordinary send can still have an effect even when it needs no extra prompt.
        name = one_word(
            action.get("target") or (hit and hit[1]) or action.get("element") or ""
        )
        writes = RISKY.fullmatch(name) or SENDS.fullmatch(name)
        if (
            (sensitive or writes)
            and not checkout
            and not switch
            and not action.get("disabled")
        ):
            self.irreversible.append(action)
        return True

    async def hear_late_words(self) -> bool:
        """Waits for words that began after checking a send, deletion, payment or POST.

        True when it waited, as the page may have changed meanwhile. It waits once for a step: as in that check,
        words that begin during the wait do not hold the step, or talk without a pause would never let it send.
        """
        if not self.words_wait():
            return False
        else:
            check, self.heard_out_at = self.heard_out_at, None
            await self.hear_out(check)
        await self.may_act.wait()
        return True

    async def answered(self, reading: Awaitable):
        """A read of the page, given up after a second: a page that is opening a site that does not answer never returns."""
        try:
            return await asyncio.wait_for(reading, timeout=1)
        except asyncio.TimeoutError:
            raise PlaywrightError("The page did not answer") from None

    async def in_text_field(self, *, empty_draft: bool = False) -> bool:
        """Whether the focus is in an input or textarea, which keeps a text the way it is typed."""
        if empty_draft:
            check = f"e=>[{EMPTY_DRAFT}]"
        else:
            check = "e=>[!!e?.matches('input,textarea')]"
        try:
            found = await self.answered(self.read_pressed(check))
        except PlaywrightError:
            return False
        else:
            return found[0]

    async def takes_parts(self, command: str) -> bool:
        """Whether a long text can go into the field with the focus part by part."""
        if command.startswith("append"):
            # A rich editor may drop some lines, and only type can enter the whole text again.
            return await self.in_text_field()
        else:
            # Every part after the first goes to the end of the field, not to where the selection was.
            try:
                found = await self.answered(
                    self.read_pressed(f"e=>[!{PART_SELECTED_JS}(e)]")
                )
            except PlaywrightError:
                return False
            else:
                return found[0]

    async def holds(self, text: str) -> bool:
        """Whether the editor with the focus still has every line of text. Puts the caret at the end of its line."""
        if "\n" not in text or await self.in_text_field():
            return True
        else:
            # note (Haoling Pu): Chromium can leave the caret one character early for each line break it inserted between paragraphs.
            found = await self.answered(
                self.read_pressed(
                    "e=>{e?.ownerDocument.getSelection().modify('move','forward','paragraphboundary');"
                    "return [e?.innerText??'']}"
                )
            )
            return "".join(text.split()) in "".join(found[0].split())

    async def held(self, script: str) -> JSHandle | None:
        """What a script reads from the page, kept in the page until release; None while the page cannot be read."""
        try:
            handle = await self.answered(self.page.evaluate_handle(script))
        except PlaywrightError:
            return None
        self.handles.append(handle)
        return handle

    async def release(self) -> None:
        if self.focus_read is not None:
            self.focus_read.cancel()
        handles, self.handles = self.handles, []
        for handle in handles:
            try:
                await self.answered(handle.dispose())
            except PlaywrightError:
                pass

    @asynccontextmanager
    async def reading(self):
        try:
            yield
        finally:
            self.handles.extend(button for _, button, _ in self.send_buttons)
            self.send_buttons.clear()
            await self.release()

    async def focused(self) -> tuple[Page, JSHandle] | None:
        """The page and its focus check, including inside frames and open shadow roots."""
        page = self.page
        try:
            check = await self.answered(self.innermost_handle(FOCUSED_FIELD_JS))
        except PlaywrightError:
            return None
        else:
            return (page, check) if check is not None else None

    def read_focus(self) -> asyncio.Task | None:
        """Starts reading the focused element. Only typing waits for it: a page that a click is leaving answers late."""
        if DESKTOP:
            return None
        if self.focus_read is not None:
            self.focus_read.cancel()
        self.focus_read = asyncio.create_task(self.focused())
        return self.focus_read

    async def left_field(
        self, focus_read: asyncio.Task | None, *, replacing: bool = False
    ) -> bool:
        """Whether the field lost focus or a replacement would overwrite a newer edit."""
        focused = await focus_read if focus_read is not None else None
        if focused is None:
            return False
        else:
            page, check = focused
        try:
            return page is not self.page or await self.answered(
                check.evaluate(
                    "(check,replace)=>typeof check==='function'&&check(replace)",
                    replacing,
                )
            )
        except PlaywrightError:
            # The element went away with its page or frame.
            return True

    async def laid_out(self) -> JSHandle | None:
        """The page's controls and their places, or None while the page cannot be read."""
        return await self.held(LAYOUT_JS)

    async def place(
        self,
        layout: JSHandle | None,
        points: list,
        again: bool,
        acted: bool,
        *,
        check_context: bool = False,
        repeat_words: list[str] | None = None,
        batch_click: tuple[str, str, tuple[float, float] | None] | None = None,
    ) -> tuple[bool | None | Literal["batch_target_mismatch"], bool]:
        """Whether the controls the model aimed at are in place: False if one is elsewhere or another one by now, as a row
        of a list looks the same when the rows move up; None if there is nothing to tell by, and the pixels decide.
        """
        if layout is None:
            return None, False
        arguments = [
            layout,
            points,
            again or acted,
            again,
            check_context,
            repeat_words,
            batch_click,
        ]
        try:
            result = await self.answered(self.page.evaluate(IN_PLACE_JS, arguments))
            return result if check_context else (result, False)
        except PlaywrightError:
            # Navigation invalidates the saved layout. A different page can have
            # an identical button at the same pixels, so take another look.
            return False, False

    def listed_place(self, action: dict, target) -> bool | None:
        """Whether the listed control a macOS action was aimed at by coordinates is in place; None if it aimed at none."""
        control = listed_at(self.table, action, target.size)
        if control is None:
            return None
        return bool(self.page.in_place(target, control, action))

    async def moved_on(
        self,
        shot: bytes,
        action: dict,
        target,
        focused,
        layout,
        aim,
        again,
        acted,
        *,
        check_controls: bool = False,
        check_context: bool = False,
        dispatch_screenshots: list[bytes] | None = None,
        skip_reasons: list[str] | None = None,
    ) -> bool:
        """Whether the page has changed where the action lands since shot, or since focused had the focus.
        again: the step before was skipped. acted: the reply has done actions before this one.
        check_controls compares reachable controls even if only the background was moving when the page woke.
        check_context also checks for a strong, substantive change elsewhere using the dispatch screenshot.
        skip_reasons collects the pointer checks that failed on the final look.
        """
        zoom = self.browser_zoom
        points = [self.pixel(action)] if "x" in action else []
        if action["action"] == "drag":
            points.append(self.pixel({"x": action["to_x"], "y": action["to_y"]}))
        # 96 points of the display: its screenshot is 1280 px wide whatever its size, so text on a large one is tiny.
        box_px = 96 * self.image_size[0] / target.size[0] if MACOS else 96
        while True:
            fresh = None
            if not points:
                reasons: list[str] = []
                moved = await self.left_field(
                    focused,
                    replacing=not acted
                    and action["action"] == "type"
                    and "typed" not in action,
                )
                if not moved and "inserted" in action and "typed" not in action:
                    # note (Songyi Li): The first field may have gained focus after a click and may lose it on the first input.
                    moved = await self.read_focus() is None
                else:
                    pass
            else:
                fresh = await (
                    self.page.screenshot(target=target) if MACOS else self.screenshot()
                )
                changed = any(
                    changed_under(shot, fresh, (x * zoom, y * zoom), box_px)
                    for x, y in points
                )
                strong = spatial = context_changed = False
                if check_context:
                    before, after = ScreenSample(shot), ScreenSample(fresh)
                    strong = (
                        classify_wait_change(before, after, strong_only=True)
                        is VisualChange.STRONG
                    )
                    spatial = strong and spatial_visual_change(before, after)
                if MACOS:
                    place = self.listed_place(action, target)
                else:
                    previous = (
                        self.metrics[-1].action if acted and self.metrics else None
                    )
                    if (
                        previous is not None
                        and action["action"] == "click"
                        and self.click_count is None
                        and all(
                            previous.get(field) == action.get(field)
                            for field in ("action", "x", "y", "element", "modifiers")
                        )
                    ):
                        words = name_words(action.get("element") or "")
                        label = (previous.get("target") or "").lower()
                        repeat_words = (
                            words
                            if all(has_word(label, word) for word in words)
                            else None
                        )
                    else:
                        repeat_words = None
                    batch_click = None
                    if (
                        BATCH_CLICK_CHECK
                        and previous is not None
                        and action["action"] == "click"
                        and action.get("element")
                        and not action.get("modifiers")
                    ):
                        previous_point = (
                            self.pixel(previous)
                            if previous["action"] == "click" and "x" in previous
                            else None
                        )
                        batch_click = (
                            action["element"],
                            action.get("target") or "",
                            previous_point,
                        )
                    else:
                        pass
                    place, context_changed = await self.place(
                        layout,
                        list(zip([aim, *points[1:]], points)),
                        again,
                        acted,
                        check_context=(check_controls or strong)
                        and not spatial
                        and (not changed or again),
                        repeat_words=repeat_words,
                        batch_click=batch_click,
                    )
                # A control that never stops moving would be skipped at every look. On the look after a skip, pixels
                # that change around a control that is itself in place are its animation.
                pixels_changed = changed and not (again and place)
                reasons = [
                    reason
                    for reason, applies in (
                        ("zoom_changed", self.browser_zoom != zoom),
                        ("control_changed", place is False),
                        ("batch_target_mismatch", place == "batch_target_mismatch"),
                        ("target_pixels_changed", pixels_changed),
                        ("layout_changed", spatial),
                        ("context_changed", context_changed),
                    )
                    if applies
                ]
                moved = bool(reasons)
            if self.may_act.is_set():
                if skip_reasons is not None:
                    skip_reasons.extend(reasons)
                else:
                    pass
                if dispatch_screenshots is not None and fresh is not None and not moved:
                    dispatch_screenshots.append(fresh)
                else:
                    pass
                return moved
            # The user began to speak during the check: hold the action, then look at the page as it is by now.
            await self.may_act.wait()

    def pixel(self, action: dict) -> tuple[float, float]:
        x, y = self.image_pixel(action)
        return x / self.browser_zoom, y / self.browser_zoom

    def shown_point(self, x: float, y: float) -> str:
        """A place on the page in the model's coordinates, which are those of the screenshot and not of the page."""
        x *= self.browser_zoom
        y *= self.browser_zoom
        if self.pixel_coordinates:
            return f"{round(x)} {round(y)}"
        else:
            width, height = self.image_size
            return f"{round(x * 1000 / width)} {round(y * 1000 / height)}"

    def image_pixel(self, action: dict) -> tuple[float, float]:
        width, height = self.image_size
        x, y = action["x"], action["y"]
        # The grid includes its bottom-right corner. DOM coordinates stop before width and height.
        edge = (
            1000 in (x, y)
            and not DESKTOP
            and STYLE != "tick"
            and not self.pixel_coordinates
        )
        return (
            width - 1 if edge and x == 1000 else x / 1000 * width,
            height - 1 if edge and y == 1000 else y / 1000 * height,
        )
