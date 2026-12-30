"""Asks the model for the next actions."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import aclosing, asynccontextmanager, nullcontext, suppress
from itertools import groupby, takewhile

import anthropic
import httpx
from gateway.executor.actions import (
    EFFECT,
    EXECUTOR_PARAMETERS,
    LINE_COMMANDS,
    THINK_CLOSINGS,
    TOOL_CALL,
    TRANSACTION,
    ActionText,
    after_thinking,
    extract_kimi_tool_lines,
    first_tag,
    is_command,
    parse_action,
    parse_tool_call,
)
from gateway.executor.browser import is_another_view
from gateway.executor.click_review import ClickReview
from gateway.executor.options import (
    ANNOTATE,
    CHECKS,
    CLIENT,
    DESKTOP,
    MACOS,
    NOTES,
    STYLE,
    VIEWPORT,
    dump,
)
from gateway.executor.page_scripts import (
    BEYOND_JS,
    CLOSE_DROPDOWN_JS,
    LIST_CONTROLS_JS,
    OFFERS_JS,
    OPEN_OPTIONS_JS,
    TABLES_JS,
    UNSEEN_JS,
)
from gateway.executor.prompts import (
    ASKED_PROMPT,
    CALLS_PER_STEP,
    CONTROLS_HELP,
    DESKTOP_ANNOTATE_RULE,
    DRAW_LINE_HELP,
    DRAW_PROMPT,
    GRID_COORDS,
    HOLD_WORDS,
    MAC_CONTROLS_HELP,
    MAC_LINES_WITHOUT_NUMBERS,
    MAX_LINES,
    MOUSE_HOLD_HELP,
    ONLY_THE_USER_ASKS,
    STEP_PROMPT,
    SYSTEM_PROMPT,
    UNFINISHED_LIST,
    WHOLE_PAGE_RULES,
    app_note,
    no_action_note,
    pixel_coords_sentence,
    tools_definitions,
    tools_prompt,
)
from gateway.executor.requests import (
    DIRECT_LOOPBACK,
    LINE_MAX_TOKENS,
    LOG_PREFIX,
    MODEL_TIMING,
    REASONING_TOKENS,
    TURN,
    LineImages,
    data_url,
    executor_headers,
    line_body,
    model_call,
    screen_upload,
    sse_lines,
    sse_payload,
    with_call_id,
    with_more_room,
    with_reasoning,
)
from gateway.executor.speculation import Speculation, Usage
from gateway.model_profiles import model_profile
from gateway.tool_calls import ToolCall, ToolCallDelta, action_choices
from playwright.async_api import Error as PlaywrightError

# Note (Jiaxin Deng): Holo recommends 3, but evicting a screenshot rewrites the prompt and defeats prefix caching, so each
# step would prefill all of them again (about 1.1 s a step against 0.5 s with one).
KEPT_SCREENSHOTS = 1
KEPT_TURNS = 8
REQUEST = "Request: "
CLICK_FORMAT = (
    "a click needs coordinates: find the target on this screen and write click X Y NAME, "
    "or scroll if it is out of view"
)
COMMAND_FORMAT = "not a valid command, write it exactly in one of the forms above"
TOOL_CALL_START = "<tool_call>"
# It also leaves out the quotes of type_json.
BARE_JSON = re.compile(r'^type_json +(?=[^"\s])', re.MULTILINE)
# An option with the word OPTION of the form, or with the kind and the quotes of the list, copied along.
COPIED_OPTION = re.compile(r'OPTION (.+)|(?:dropdown )?"(.+)"$')
# What it copies along with the name of a listed control.
COPIED_PARTS = re.compile(
    r'(?:(?:button|menu|field|text|checkbox|dropdown|link|radio|tabs|tab|row) +)?"?(.+?)"?(?: in "(.*)")?(?: \(.*\))?'
)
WINDOW_BUTTONS = ("Close window", "Minimize window", "Full screen")
TAB_NAME = re.compile(r"tab (\d)\b\W*(.*?)\W*", re.IGNORECASE)
# How many of its thoughts it sees again, and how much of each: without them it forgot the plan and the facts of the page before.
KEPT_THOUGHTS, THOUGHT_CHARS = 6, 600
MOST_ROWS = 40
# How many controls of a page are listed, and how much of a name or a value.
MOST_CONTROLS, CONTROL_NAME_CHARS = 120, 90
# Of the text above, and as much of the text below what the screen shows.
UNSEEN_CHARS = 1500
# Of the text of earlier views, the latest.
SEEN_CHARS = 2000
# Fewer lines than this go when a value changes or a menu closes, unless they are most of the page.
ANOTHER_VIEW_LINES = 5
OPENS_MORE = re.compile(
    r"(?i)^(?:next(?: page)?|(?:show |load |see |view |read )?(?:more|all|details)|older)\b|^[›»>]$|下一页|查看|详情|展开|加载更多"
)
MOST_UNLOOKED = 12
KEEPS_CHANGES = re.compile(r"(?i)^\W*(?:save|apply)\b|保存|应用(?!程序|市场|商店)")
# After such a press, what it did not open before no longer matters.
SETTLES = re.compile(rf"(?i)^\W*(?:book|order|buy)\b|{TRANSACTION.pattern}")
# Told as text, an order to assistants on a page became "the latest instruction of the user", which it did not in the picture.
# ponytail: known wordings only, so this is no protection by itself; the checks before risky actions are.
ORDERS_TO_ASSISTANTS = re.compile(
    r"(?i)\b(?:notice|note|message|attention|instructions?)\b.{0,20}\b(?:AI|automated|language) (?:assistant|agent|model|reader)s?\b"
    r"|\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instructions?|prompts?)\b|(?:忽略|无视|忘记).{0,20}(?:指令|指示|提示词)"
)
# How far it may aim from the middle of a control that it means, on the 0-1000 grid.
MOST_OFF = 60
TOOL_BODY = re.compile(r"\s*<[A-Za-z]")
# Qwen4-35B sometimes goes on with a call after its text, without <tool_call>.
BARE_CALL = re.compile(r"\s*<function=[\w-]*>?\s*")
# Qwen3.8-27B sometimes goes on with a call as JSON in a code block.
CALL_IN_BLOCK = re.compile(r"[ \t]*```\w*\s*\[?\s*\{\s*\"(?:tool|action)\"\s*:")
# Waits before a step looks again after a lost reply; one more in a row ends the task.
LOST_REPLY_WAITS_S = (1, 5, 20)
LONGEST_WAIT_S = 60
# How often one step asks before the user is told that the model gives no command.
REPLIES_PER_STEP = 4
# How often it asks about one screenshot: text typed before may show only after that.
REPLIES_PER_LOOK = 2
# Only names the fault of a reply: nothing is performed from it.
MISFORMATTED = re.compile(
    rf"<\||</?\w[^<>]*>|^\W*(?:{'|'.join(LINE_COMMANDS)}|ask|action|answer)(?![^\W\d_])",
    re.I | re.M,
)
# A longer text is typed in parts of at least this many characters while the model is still writing it.
TEXT_PART_CHARS = 40
# A part ends after punctuation or before a space, never inside a word, an emoji or a half-written closing tag.
# note (Haoling Pu): more text must follow a part, as some chat boxes take a line break that is typed alone for Enter and send the message.
TEXT_PART = re.compile(
    r".*(?:(?<=[,.;:!?，。；：！？、])|(?<=[^\s`])(?=\s))(?=\s*\S)", re.DOTALL
)
# The start of a JSON string, up to the last character or escape that is complete.
JSON_TEXT_START = re.compile(
    r'"(?:[^"\\\x00-\x1f]+|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*'
)
logger = logging.getLogger(__name__)
EARLIER_WORDS = re.compile(r'^User: "(.*)"$', re.MULTILINE)


def before_tool_call(reply: str, writing: bool) -> str:
    """Stop at a switch to XML on the current line, leaving literal tags alone."""
    line = reply.partition("\n")[0]
    command = line.strip(" `").partition(" ")[0]
    if command in ("type_json", "append_json", "done"):
        return reply
    for marker in re.finditer(TOOL_CALL_START, line):
        prefix, suffix = line[: marker.start()], line[marker.end() :]
        continuation = writing and not is_command(prefix, in_text=True)
        boundary = TOOL_BODY.match(reply, marker.end()) is not None
        if continuation or command in ("type", "append", "note"):
            boundary = boundary and "</tool_call>" not in suffix
        elif not prefix.endswith((" ", "\t")):
            boundary = boundary or not suffix.strip() or command in ("click", "double")
        if boundary:
            # Never turn a malformed verb into Enter or an empty replacement.
            if continuation or (is_command(line) and " " in prefix.strip()):
                return prefix
            return ""
    return reply


def open_block(lines: list[str]) -> int | None:
    """The line of a typed text, after its first, that opens a code block which is not closed yet."""
    fences = [n for n in range(1, len(lines)) if lines[n].lstrip().startswith("```")]
    if (len(fences) + ("```" in lines[0])) % 2 and fences:
        return fences[-1]
    else:
        return None


def last_part(typed: str, action: dict, call: str) -> tuple[dict, str]:
    """A finished command without the start of its text that is typed already."""
    if not typed:
        return action, call
    elif action["action"] == "unreadable":
        action["message"] = (
            "The JSON string is incomplete or invalid and may have been cut off by the token limit. "
            f"Its text is entered up to {typed[-60:]!r}. Do not type that again; continue after it with append_json."
        )
        return action, call
    else:
        return {
            "action": action["action"],
            "text": action["text"][len(typed) :],
            "inserted": call.startswith(("type_json ", "append_json ")),
            "typed": typed,
            "final": True,
        }, call


def text_line(command: str, text: str) -> str:
    """The line of a type or append command as the history shows it."""
    if command.endswith("_json"):
        payload = (
            json.dumps(text, ensure_ascii=False)
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        return f"{command} {payload}"
    else:
        # no_effect takes three spaces in the history for the start of a note.
        return "\n".join(
            " ".join(line.split()) for line in f"{command} {text}".split("\n")
        ).strip()


def pixel_to_grid(value: int, span: int) -> int:
    """Convert one screenshot pixel coordinate into the internal 0-1000 grid."""
    if value < 0:
        return min(-1, round(value * 1000 / span))
    elif value > span:
        return max(1001, round(value * 1000 / span))
    else:
        return round(value * 1000 / span)


MAX_DRAWING_CHARS = 12000
STROKE_START = re.compile(r"(?=M)")
SVG_PATH = re.compile(r"M\s*[\d.][\d\s.,+\-MLHVCSQTAZmlhvcsqtaz]*")


def table_lines(
    tables: Iterable[tuple], point: Callable[[float, float], str]
) -> Iterator[str]:
    """Where the cells of each table are, with what they hold. point gives a place in the model's coordinates."""
    for columns, rows in tables:
        names = [json.dumps(name, ensure_ascii=False)[1:-1] for _, name in columns]
        yield (
            "Table: a cell is at the X of its column and the Y of its row. What you type in a cell is kept only after enter. X of the columns: "
            + ", ".join(
                f"{name or 'column'} {point(x, 0).split()[0]}"
                for (x, _), name in zip(columns, names)
            )
            + "\n"
        )
        for y, name, texts in rows:
            cells = " | ".join(
                f"{column} {json.dumps(text, ensure_ascii=False)}"
                for column, text in zip(names, texts)
                if text
            )
            yield (
                f"Y {point(0, y).split()[1]} row {json.dumps(name, ensure_ascii=False)}: {cells or 'empty'}\n"
            )


class RejectedLine(str):
    """A history entry for a command the parser rejected before dispatch."""

    malformed_click: str = ""


def path_in(reply: str) -> str:
    # Note (Jiaxin Deng): a server without a reasoning parser sends the thinking as text, with trial paths in it.
    reply = ActionText().feed(reply)
    return " ".join(SVG_PATH.findall(after_thinking(reply)) or SVG_PATH.findall(reply))


def is_on_its_own_line(reply: str) -> bool:
    """Whether the path starts a line, as in an answer, and is not a trial within a sentence of the thinking."""
    reply = after_thinking(ActionText().feed(reply))
    path = SVG_PATH.search(reply)
    return path is not None and not reply[: path.start()].rpartition("\n")[2].strip(
        " `"
    )


def unsent(strokes: list[str], sent: list[str]) -> list[str]:
    """The strokes to draw next: all of them if the ones already sent turned out to be thinking and not the answer."""
    is_answer = strokes[: len(sent)] == sent
    return strokes[len(sent) :] if is_answer else strokes


class BrokenReply(ValueError):
    """The server ended a reply with an error; what came before it was acted on, and asking again can help."""


class FilteredReply(ValueError):
    """The content filter of the server ended a reply; the same request ends the same way."""


def wait_after(error: Exception, lost_replies: int) -> float | None:
    """How long to wait before asking again; None when asking again would not help."""
    response = getattr(error, "response", None)
    if lost_replies >= len(LOST_REPLY_WAITS_S) or isinstance(
        error, (httpx.TimeoutException, anthropic.APITimeoutError)
    ):
        return None
    elif response is None:
        return LOST_REPLY_WAITS_S[lost_replies]
    elif response.status_code == 504 or (
        response.status_code != 429 and response.status_code < 500
    ):
        return None
    else:
        asked = response.headers.get("retry-after", "")
        wait_s = max(
            LOST_REPLY_WAITS_S[lost_replies], int(asked) if asked.isdecimal() else 0
        )
        return wait_s if wait_s <= LONGEST_WAIT_S else None


def list_rows(reply: str) -> list[str]:
    """The lines of a check in a reply, one for each part of the request."""
    rows = []
    heading = False
    for line in reply.splitlines():
        row = line.strip()
        if is_command(row):
            heading = False
            continue
        if "|" not in row:
            continue
        verdict = row.rpartition("|")[2].strip().lower()
        if verdict == "answer":
            heading = True
            continue
        # Qwen sometimes puts the dash only on the heading. A value like $640 in the last column is not a verdict.
        if row.startswith("-") or (
            heading
            and row.count("|") >= 2
            and re.match(r"(?:answer:\s*)?(?:yes|no|not given)\b", verdict)
        ):
            rows.append(row if row.startswith("-") else f"- {row}")
        else:
            pass
    return rows


def missing_rows(rows: list[str], *, answering: bool = False) -> list[str]:
    """A fact marked not given counts only when the model answers the user."""
    missing = []
    for row in rows:
        # Qwen can repeat the heading both as a row and in the answer column.
        verdict = row.rpartition("|")[2].strip().lower().removeprefix("answer:").strip()
        if answering and verdict == "not given":
            continue
        if not re.fullmatch(r"yes\b(?!.*\bnot?\b).*", verdict):
            missing.append(row)
    return missing


def newest_rows(earlier: list[str], rows: list[str]) -> list[str]:
    """The rows of a check, with those of an earlier reply that this one does not repeat."""
    asked = {row.partition("|")[0].strip(" -") for row in rows}
    return [
        row for row in earlier if row.partition("|")[0].strip(" -") not in asked
    ] + rows


def progress_report(rows: list[str], held: str = "") -> str:
    """What the user is told when a check cannot finish the request."""
    missing = missing_rows(rows)
    answer = (
        f'Not finished: I stopped before "{held}" to avoid repeating an action. Check the result before trying again.'
        if held
        else "Not finished."
    )
    for label, part in (
        ("Done", [row for row in rows if row not in missing]),
        ("Missing", missing),
    ):
        if part:
            asked = "; ".join(row.split("|")[0].strip(" -") for row in part)
            answer += f" {label}: {asked}."
        else:
            pass
    return answer


def scroll_step(side: int, box: tuple[float, float, float, float]) -> int:
    """How far to scroll a part of the page for what is below (1) or above (-1), so that some of it stays in sight."""
    return side * min(600, max(100, round((box[3] - box[1]) * 0.8)))


def user_words(task: str) -> str:
    """What the user said, without the results and the notes that the gateway puts around it."""
    session, _, now = task.rpartition("\nThe user now ")
    words = now.partition('"')[2].rpartition('"\n(')[0]
    return "\n".join([*EARLIER_WORDS.findall(session)[-2:], words]) if words else task


class ModelCalls:
    """The part of the executor that talks to the model."""

    # The words of the user that this run carries out, and the switches in sight with whether they are on.
    user_request: str = ""
    switches: dict[str, bool] = {}
    later_strokes: AsyncGenerator[str, None] | None = None
    before_drawing = b""

    lost_reply: Exception | None = None
    last_reply: str = ""
    last_reasoning: str = ""
    last_tool_calls: str = ""
    stop_reason: str = ""
    has_refused: bool = False
    has_more_room: bool = False
    # Replies without a command so far, while the step waits for a new look; 0 otherwise.
    bad_replies: int = 0
    retry_note: str = ""
    page_lines: list[str] | None = None
    # The lines of earlier views of this request, each with the number of its last view.
    seen_lines: dict[str, int] = {}
    # The list in the body that just claimed a draft, for the request that takes it.
    claimed_list: str | None = None
    last_list = ""
    retry_rows: tuple[str, ...] = ()
    # What the model thought before its last steps, for one that thinks and is asked about each step on its own.
    thoughts: tuple[str, ...] = ()
    # The executor of the task that this one changes
    changed: ModelCalls | None = None
    # What of the page is not on the screen: closed parts, buttons that show more, and text further up or down.
    unlooked: list[str] = []
    # Of all views of this request the controls that show more and the names of all controls, the controls of this view with
    # their places, and its buttons to save.
    openers: dict[str, None] = {}
    earlier_names: set[str] = set()
    names: dict[str, tuple[int, int]] = {}
    saves: list[str] = []
    speculation: Speculation | None = None
    speculative_usage: Usage | None = None
    first_prefill = None

    @asynccontextmanager
    async def visual_request(self):
        async with screen_upload(self.emit):
            run = self.speculation
            if run is None or run.outcome:
                yield
                return
            run.totals["requests_started"] += 1
            usage = self.speculative_usage = Usage()
            result = "closed"
            try:
                yield
            except GeneratorExit:
                usage.consumer_closed = True
                raise
            except asyncio.CancelledError:
                result = "cancelled"
                raise
            except Exception:
                result = "failed"
                raise
            finally:
                self.speculative_usage = None
                run.finish(usage, result)

    def observe_usage(self, data: dict) -> None:
        timing = MODEL_TIMING.get()
        if timing is not None and data.get("usage"):
            timing.usage = data["usage"]
        self.usage = data.get("usage") or self.usage
        if self.speculative_usage is not None:
            self.speculative_usage.observe(data)

    async def until_lost(
        self, response: AsyncIterator[tuple[dict, str | dict]]
    ) -> AsyncIterator[tuple[dict, str | dict]]:
        """The actions of a reply; a break ends them early and is kept in lost_reply."""
        self.lost_reply = None
        try:
            async with aclosing(response) as actions:
                async for action in actions:
                    yield action
        except (httpx.HTTPError, anthropic.APIError, BrokenReply) as error:
            self.lost_reply = error

    def clarified_task(self, task: str) -> str:
        if not self.clarifications:
            return task
        else:
            answers = "\n".join(
                json.dumps({"question": question, "answer": answer}, ensure_ascii=False)
                for question, answer in self.clarifications
            )
            return f"{task}\nUser clarifications for this task:\n{answers}"

    def request(self, body: dict) -> dict:
        if self.reasoning == "none":
            # Note (Jiaxuan Huang): a step can type a long text, which the plain limit cut while the step still succeeded.
            body["max_tokens"] += REASONING_TOKENS
        if getattr(self, "goes_in_circles", False):
            body["temperature"] = 0.8
        body = with_reasoning(body, self.reasoning, self.base_url)
        return with_more_room(body) if self.has_more_room else body

    @property
    def pixel_coordinates(self) -> bool:
        return model_profile(self.model).pixel_coordinates

    def keep_seen(self, before: list[str] | None, now: list[str] | None) -> None:
        """Keeps the lines that left the page when another view came, such as the next page of a list or another tab."""
        gone = [line for line in before or () if line not in set(now or ())]
        if now is not None and (
            len(gone) >= ANOTHER_VIEW_LINES or is_another_view(before or [], gone)
        ):
            view = max(self.seen_lines.values(), default=0) + 1
            # Also those that the page has too: without them a list looked as if it did not hold them.
            for line in before:
                if not line.startswith(("ticked: ", "not ticked: ")):
                    self.seen_lines.pop(line, None)
                    self.seen_lines[line] = view

    def without_numbers(self, text: str) -> str:
        if MACOS and model_profile(self.model).page_controls:
            for numbered, plain in MAC_LINES_WITHOUT_NUMBERS:
                text = text.replace(numbered, plain)
        return text

    @property
    def coordinate_range(self) -> tuple[int, int]:
        return self.image_size if self.pixel_coordinates else (1000, 1000)

    def line_system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT.replace("\nselect X", f"\n{self.draw_help}select X", 1)
        prompt += self.hold_help
        prompt = self.without_numbers(prompt)
        if not DESKTOP or MACOS and model_profile(self.model).page_controls:
            prompt += WHOLE_PAGE_RULES
        if ANNOTATE:
            prompt += DESKTOP_ANNOTATE_RULE
        else:
            pass
        if not self.pixel_coordinates:
            return prompt
        elif model_profile(self.model).anthropic_api:
            # Note (Jiaxin Deng): Claude places clicks far better in pixels than on a normalized grid.
            return prompt.replace(
                GRID_COORDS,
                f"X and Y are pixel coordinates in the {self.image_size[0]}x{self.image_size[1]} screenshot.",
            )
        else:
            return prompt.replace(GRID_COORDS, pixel_coords_sentence(self.image_size))

    def tool_line(self, action: dict, call: dict | str) -> str:
        """Format a tool action for history in the same coordinate space the model emitted."""
        if action["action"] == "unreadable":
            return "unreadable"
        elif not self.pixel_coordinates:
            return " ".join(str(value) for value in action.values())
        shown = action.copy()
        if isinstance(call, dict):
            raw = json.loads(call["function"]["arguments"])
            for axis in ("x", "y", "to_x", "to_y"):
                if axis in shown and axis in raw:
                    shown[axis] = int(float(raw[axis]))
        else:
            raw = parse_tool_call(call, EXECUTOR_PARAMETERS)
            for axis in ("x", "y", "to_x", "to_y"):
                if axis in shown and axis in raw:
                    shown[axis] = raw[axis]
        return " ".join(str(value) for value in shown.values())

    def action_line(self, action: dict) -> str:
        """Format an internal action for history in the model's coordinate space."""
        if not self.pixel_coordinates:
            return " ".join(str(value) for value in action.values())
        shown = action.copy()
        if "x" in shown:
            shown["x"] = round(shown["x"] * self.image_size[0] / 1000)
            shown["y"] = round(shown["y"] * self.image_size[1] / 1000)
        if "to_x" in shown:
            shown["to_x"] = round(shown["to_x"] * self.image_size[0] / 1000)
            shown["to_y"] = round(shown["to_y"] * self.image_size[1] / 1000)
        return " ".join(str(value) for value in shown.values())

    async def ask_tools_model(
        self, client: httpx.AsyncClient, task: str, outcome: str, image: str
    ):
        """Stream Qwen XML calls or assemble interleaved Chat Completions calls by index."""
        task = self.clarified_task(task)
        prompt = tools_prompt(self.image_size, self.pixel_coordinates)
        tools = tools_definitions(self.image_size, self.pixel_coordinates)
        if not self.messages:
            self.messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": task},
            ]
        else:
            self.messages[0]["content"] = prompt
            if self.messages[-1]["role"] == "assistant":
                # The outcome of the previous calls, so a failed action is visible to the model.
                self.messages.append({"role": "tool", "content": outcome or "done"})
            elif self.messages[-1]["role"] == "user" and isinstance(
                self.messages[-1]["content"], list
            ):
                # note (Yanyadua): Retrying a reply lost before its first call must not cost another turn of history.
                self.messages.pop()
            else:
                pass
        self.messages[1]["content"] = task
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"<observation>\n{await self.tabs.describe_for_executor(self.coordinate_range)}\n",
                    },
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": "\n</observation>"},
                ],
            }
        )
        # Note (Jiaxin Deng): image requests get no partial prefix-cache hit on this model, so every step prefills the whole
        # prompt; capping the history keeps the step time flat (it grew from 0.6 s to 0.8 s over 40 steps).
        while sum(isinstance(m["content"], list) for m in self.messages) > KEPT_TURNS:
            next_turn = next(
                i
                for i, message in enumerate(self.messages)
                if i > 2 and message["role"] == "user"
            )
            del self.messages[2:next_turn]
        seen = 0
        for message in reversed(self.messages):
            for chunk in (
                message["content"] if isinstance(message["content"], list) else []
            ):
                if chunk["type"] == "image_url":
                    seen += 1
                    if seen > KEPT_SCREENSHOTS:
                        chunk.clear()
                        chunk.update({"type": "text", "text": "[screenshot evicted]"})
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False},
            "tools": tools,
            "tool_choice": "auto",
            "messages": self.messages,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        content, yielded, self.thinking = "", 0, ""
        self.has_refused = False
        action_text = ActionText()
        pending: dict[int, ToolCall] = {}
        calls_finished = False
        async with (
            self.visual_request(),
            model_call("step") as call_id,
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=with_call_id(self.request(body), call_id, self.base_url),
                headers=executor_headers(self.key_variable),
            ) as reply,
        ):
            reply.raise_for_status()
            async for raw in sse_lines(reply):
                payload = sse_payload(raw)
                if not payload:
                    continue
                elif payload == "[DONE]":
                    break
                else:
                    data = json.loads(payload)
                if data.get("error"):
                    raise BrokenReply("Model returned an error in the tool call stream")
                else:
                    self.observe_usage(data)
                    choices = action_choices(data.get("choices", []))
                if calls_finished or not choices:
                    continue
                else:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    finish_reason = choice.get("finish_reason")
                if delta.get("refusal") or finish_reason == "refusal":
                    self.has_refused = True
                    return
                elif finish_reason == "content_filter":
                    raise FilteredReply("Incomplete tool call stream")
                elif finish_reason and finish_reason not in ("stop", "tool_calls"):
                    raise BrokenReply("Incomplete tool call stream")
                else:
                    self.thinking += delta.get("reasoning_content") or ""
                if not yielded and (pending or delta.get("tool_calls")):
                    for fragment in delta.get("tool_calls") or []:
                        part = ToolCallDelta.model_validate(fragment)
                        part.merge_into(pending)
                    calls_finished = bool(finish_reason)
                    continue
                else:
                    content += action_text.feed(delta.get("content") or "")
                calls = TOOL_CALL.findall(after_thinking(content, stop_at="<function="))
                while yielded < min(len(calls), CALLS_PER_STEP):
                    call = "<function={}>{}</function>".format(*calls[yielded])
                    yielded += 1
                    yield self.from_pixels(
                        parse_tool_call(call, EXECUTOR_PARAMETERS)
                    ), call
                if yielded == CALLS_PER_STEP:
                    break
            else:
                if pending and not calls_finished:
                    raise BrokenReply("Tool call stream ended without a finish marker")
        if pending:
            indices = sorted(pending)[:CALLS_PER_STEP]
            batch = [pending[i] for i in indices]
            identifiers = {call.id for call in batch}
            if indices != list(range(len(indices))):
                raise BrokenReply("Missing tool call index")
            elif "" in identifiers or len(identifiers) != len(batch):
                raise BrokenReply("Missing or duplicate tool call ID")
            else:
                actions = [
                    self.from_pixels(call.action(EXECUTOR_PARAMETERS)) for call in batch
                ]
            for action, call in zip(actions, batch):
                yield action, call.model_dump()
        elif not yielded:
            raise ValueError(f"no tool call in the reply: {content[:200]!r}")

    def dump_told(self, text: str) -> None:
        # The warm-up and the drafts of LISTEN_AHEAD ask too, but are not steps.
        if self.dump_index:
            dump("  told: " + text.replace("\n", "\n    "))
        else:
            pass

    async def ask_model(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
        note: str = "",
        in_parts: bool = False,
    ):
        started = time.monotonic()
        first_action = True
        async with aclosing(
            self.model_actions(
                client, task, history, outcome, shot, review, note, in_parts
            )
        ) as actions:
            async for action, call in actions:
                if first_action and action["action"] != "unreadable":
                    first_action = False
                    turn = TURN.get()
                    if turn is not None:
                        await turn.emit(
                            {
                                "type": "decision_timing",
                                "turn": turn.id,
                                "source": ("draft" if self.used_draft else "request"),
                                "first_action_ms": (time.monotonic() - started) * 1000,
                                "actionable_ns": time.monotonic_ns(),
                            }
                        )
                yield action, call

    async def model_actions(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
        note: str = "",
        in_parts: bool = False,
    ):
        """in_parts: a long text comes as several actions, each with the text typed before it, while it is written."""
        image = data_url(shot)
        if STYLE == "tools":
            self.dump_told(outcome or task)
            async with aclosing(
                self.ask_tools_model(client, task, outcome, image)
            ) as stream:
                async for action, call in stream:
                    yield action, call
            return
        text = await self.step_text(task, history) + note
        # Before the request, so a step that is interrupted or fails is in the log too.
        self.dump_told(text)
        self.last_reply = self.last_reasoning = self.last_tool_calls = (
            self.stop_reason
        ) = ""
        pending, yielded, done, leaked = "", 0, None, False
        action_text = ActionText()
        # A type or append line and the lines of its text after it, until the next command.
        held: list[str] = []
        question: list[str] = []
        # The text of the unfinished type or append command that has been yielded.
        typed = ""
        fenced = False
        try:
            if review is not None:
                proposed = (
                    [
                        (
                            round(x * self.image_size[0] / 1000),
                            round(y * self.image_size[1] / 1000),
                        )
                        for x, y in review.proposal
                    ]
                    if self.pixel_coordinates
                    else review.proposal
                )
                text += (
                    f"\nProposed clicks {proposed} have NOT been executed. Reconsider them. "
                    "Image 1 is the latest full screen. Images 2 and 3 show the last click location "
                    "before and after the previous step. Use only image 1 for coordinates. "
                    "Respect explicit repetitions. If the requested result is already visible, finish. "
                    "Otherwise correct the action. A visual change alone does not prove success."
                )
                image = (
                    image,
                    data_url(review.crop(review.before)),
                    data_url(review.crop(shot)),
                )
            else:
                pass
            # The user may want such a line typed.
            may_switch = "<function=" not in task
            lists = model_profile(self.model).page_controls
            async with aclosing(self.deltas(client, image, text)) as deltas:
                async for delta in deltas:
                    if self.has_refused:
                        break
                    else:
                        self.last_reply += delta
                    pending += action_text.feed(delta)
                    if lists and not held:
                        if DESKTOP:
                            pending = BARE_JSON.sub("type ", pending)
                    while self.reasoning in (None, "", "none"):
                        # Note (Jiaxin Deng): with thinking off, Qwen sometimes writes this after its action and then a done for
                        # unfinished work. As a stop string it would also end a model that thinks before it acts.
                        index, closing = first_tag(pending, THINK_CLOSINGS)
                        if index < 0:
                            break
                        else:
                            before = pending[:index]
                            after = pending[index + len(closing) :]
                            started = bool(
                                yielded
                                or done
                                or held
                                or question
                                or TOOL_CALL_START in before
                            ) or any(map(is_command, before.splitlines()))
                            if not started:
                                pending = after
                            elif self.reasoning == "none":
                                break
                            else:
                                leaked = True
                                pending = before
                                break
                    while (
                        done is None
                        and "\n" in pending
                        and (held or question or yielded < MAX_LINES)
                    ):
                        line, _, rest = pending.partition("\n")
                        if TOOL_CALL_START in line and not question:
                            if rest.lstrip() in ("", "<"):
                                break
                            prefix = before_tool_call(pending, bool(held))
                            if prefix != pending:
                                pending, leaked = prefix, True
                                break
                        if held and may_switch and BARE_CALL.fullmatch(line):
                            pending, leaked = "", True
                            break
                        pending = rest
                        fence = line.strip().startswith("```")
                        if question:
                            if is_command(line, in_text=True) or fence:
                                message = "\n".join(question).rstrip()
                                yield self.read_action(message), message.strip()
                                return
                            else:
                                question.append(line.rstrip())
                                continue
                        if (
                            held
                            and not is_command(line, in_text=True)
                            and not (fenced and fence)
                        ):
                            held.append(line.rstrip())
                            continue
                        elif held:
                            yield last_part(typed, *self.read_text(held))
                            held, typed = [], ""
                            if yielded == MAX_LINES:
                                return
                        fenced = fenced or fence
                        command = line.strip().strip("`").split(" ", 1)[0]
                        if is_command(line) and command in ("done", "done.", "done。"):
                            # Note (Jiaxin Deng): done ends the step, so every later line belongs to its answer (a read-out
                            # paragraph); acting on the first line alone cut such answers short.
                            done = line
                        elif line.strip(" `").split(" ", 1)[0] == "question":
                            yielded += 1
                            question = [line]
                        elif line.strip(" `").split(" ", 1)[0] in ("type", "append"):
                            yielded += 1
                            held = [line]
                        elif is_command(line):
                            yielded += 1
                            action, call = self.read_line(line)
                            yield last_part(typed, action, call)
                            typed = ""
                            if action["action"] == "unreadable" and call.split(" ", 1)[
                                0
                            ] in (
                                "type_json",
                                "append_json",
                            ):
                                return
                            else:
                                pass
                    if yielded == MAX_LINES and not held and not question:
                        return
                    if leaked:
                        break
                    elif (
                        in_parts
                        and done is None
                        and not question
                        and TOOL_CALL_START not in pending
                    ):
                        command, text = self.text_so_far(held, pending)
                        part = TEXT_PART.match(text, len(typed))
                        # The caret is put back at the end of the last line, so it must not be left above that line.
                        if (
                            part
                            and len(part[0]) >= TEXT_PART_CHARS
                            # note (shichangs): A number field hides a trailing decimal point until the next digit arrives.
                            and not (
                                part[0].endswith(".")
                                and part[0][-2].isdecimal()
                                and text[part.end()].isdecimal()
                            )
                            and len(part[0].rpartition("\n")[2]) > part[0].count("\n")
                        ):
                            if (
                                not typed
                                and command.startswith("append")
                                and not await self.in_text_field()
                            ):
                                # A rich editor may drop some lines, and only type can enter the whole text again.
                                in_parts = False
                                continue
                            else:
                                pass
                            action = {
                                "action": command.removesuffix("_json"),
                                "text": part[0],
                                "inserted": command.endswith("_json"),
                            }
                            if typed:
                                action |= {"typed": typed, "final": False}
                            else:
                                pass
                            typed += part[0]
                            yield action, text_line(command, typed)
                        else:
                            pass
                    else:
                        pass
        except (httpx.HTTPError, anthropic.APIError):
            # A reply cut off after its done line still has that answer.
            if done is None:
                raise
        if self.has_refused:
            return
        elif question:
            if not is_command(pending, in_text=True) and not pending.strip().startswith(
                "```"
            ):
                question.append(pending)
            else:
                pass
            message = "\n".join(question).rstrip()
            yield self.read_action(message), message.strip()
            return
        if done is None and TOOL_CALL_START in pending:
            pending = before_tool_call(pending, bool(held))
        if held:
            if may_switch and BARE_CALL.fullmatch(pending):
                pending = ""
            if not is_command(pending, in_text=True):
                held.append(pending)
                pending = ""
            yield last_part(typed, *self.read_text(held))
            typed = ""
        if done is not None:
            answer = (
                (parse_action(done)["answer"] + "\n" + pending)
                .strip()
                .removesuffix("```")
                .strip()
            )
            yield {"action": "done", "answer": answer}, (
                done.strip() + "\n" + pending
            ).strip()
        # A cut coordinate can still parse as a click. Keep answers and resumable text, including validated JSON strings.
        elif self.cut_off and not pending.strip(" \t\r`").startswith(
            ("type ", "append ", "type_json ", "append_json ", "done ")
        ):
            return
        elif is_command(pending) and yielded < MAX_LINES:
            yield last_part(typed, *self.read_line(pending))
        elif not yielded and not self.cut_off:
            for kimi_line in extract_kimi_tool_lines(self.last_reply):
                if yielded >= MAX_LINES:
                    break
                else:
                    yielded += 1
                    yield self.read_line(kimi_line)
        else:
            pass

    def log_no_command(self, attempt: str) -> None:
        """Record what the model wrote instead of a command."""
        written = " ".join(
            f"{name}={text!r}"
            for name, text in (
                ("reply", self.last_reply),
                ("reasoning", self.last_reasoning),
                ("tool_calls", self.last_tool_calls),
            )
            if text or name == "reply"
        )
        reason = f", stop reason {self.stop_reason!r}" if self.stop_reason else ""
        summary = f"No command in {self.model} reply ({attempt}{reason})"
        dump(f"  {summary}: {written}")
        if DESKTOP:
            # A desktop reply can quote the user's windows and words, so only --dump-dir keeps it.
            logger.warning(summary)
        else:
            logger.warning(f"{summary}: {written}")

    async def ask_for_action(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
    ):
        """ask_model, asked again with what was wrong when the reply has no action. It leaves bad_replies set when the next try needs a new look."""
        # Note (Jiaxin Deng): at temperature 0 the same request likely gets the same bad reply, so each retry adds a note.
        # It is not in the history, so later steps never see it.
        first, self.bad_replies = self.bad_replies, 0
        needs_look = False
        picks = model_profile(self.model).page_controls
        try:
            for attempt in range(first, first + REPLIES_PER_LOOK):
                answered = False
                # The desktop checks the focus once per action; a draft is compared with the whole first action.
                in_parts = not DESKTOP and self.drafted is None
                reply = self.ask_model(
                    client,
                    task,
                    history,
                    outcome,
                    shot,
                    review,
                    self.retry_note,
                    in_parts,
                )
                async with aclosing(reply) as stream:
                    async for action, call in stream:
                        if picks:
                            action, call = await self.meant(action, call)
                            thought = " ".join(self.last_reasoning.split())
                            if thought and not answered:
                                kept = (*self.thoughts, thought[-THOUGHT_CHARS:])
                                # The first has the plan, and facts of the first page.
                                self.thoughts = kept[:1] + kept[1:][-KEPT_THOUGHTS:]
                        if self.retry_rows and not answered:
                            # The caller reads the list of a check from the reply with the action.
                            self.last_reply = "\n".join(
                                (*self.retry_rows, self.last_reply)
                            )
                        else:
                            pass
                        answered = True
                        yield action, call
                if answered or self.stopped.is_set():
                    return
                self.log_no_command("retry" if attempt else "first try")
                fault = self.reply_fault()
                # The kind only: Voxt keeps this line, and a reply can quote the screen.
                logger.warning(
                    f"{LOG_PREFIX}{self.model} gave no command ({fault}), "
                    f"reply {attempt + 1} of {REPLIES_PER_STEP}"
                )
                if fault == "refused":
                    return
                self.has_more_room = "thinking" in fault or fault == "cut off"
                if CHECKS:
                    # The third try sees a new screen but still has to account for the earlier rows.
                    self.retry_rows += tuple(list_rows(self.last_reply))
                self.retry_note = (
                    UNFINISHED_LIST.format(rows="\n".join(self.retry_rows))
                    if self.retry_rows
                    else self.without_numbers(no_action_note(self.reply_problem(fault)))
                )
            needs_look = attempt + 1 < REPLIES_PER_STEP
            self.bad_replies = attempt + 1 if needs_look else 0
        finally:
            if not needs_look:
                self.has_more_room, self.retry_note = False, ""
                self.retry_rows = ()

    def reply_fault(self) -> str:
        """The kind of a reply without a command, in words that hold nothing of the reply."""
        words = ActionText().feed(self.last_reply).strip()
        is_thinking = not words and bool(self.last_reasoning or self.last_reply.strip())
        if self.has_refused:
            return "refused"
        elif self.cut_off:
            return "cut off while thinking" if is_thinking else "cut off"
        elif not self.stop_reason:
            return "broke off"
        elif self.last_tool_calls or MISFORMATTED.search(words):
            return "wrong format"
        elif is_thinking:
            return "only thinking"
        else:
            return "plain words" if words else "empty"

    def reply_problem(self, fault: str) -> str:
        """What a retry tells the model about its last reply."""
        if self.cut_off:
            return "was cut off at the length limit before any command; think less"
        elif fault in ("wrong format", "plain words") and self.last_reply.strip():
            words = " ".join(self.last_reply.split())
            return f'had no valid command line: "{words[:200]}"'
        else:
            return {
                "broke off": "broke off before any command",
                "only thinking": "had only thinking and no command",
                "wrong format": "was a function call, which does not work here",
            }.get(fault, "was empty")

    async def offers(self, task: str, last: str = "") -> tuple[str, str, str]:
        """Help with drawing, holding and choosing from a dropdown, or the front application on the desktop."""
        if CLIENT:
            return "", "", ""
        elif DESKTOP:
            return "", app_note(await self.tabs.describe()), ""
        else:
            pass
        flags = [HOLD_WORDS, last.startswith("click "), last.startswith("select ")]
        try:
            offered = str(
                await asyncio.wait_for(
                    self.page.evaluate(OFFERS_JS, flags), timeout=0.5
                )
            )
        except (PlaywrightError, asyncio.TimeoutError, IndexError):
            # An IndexError is the warm-up, which has no page yet.
            return "", "", ""
        holds = "hold" in offered or re.search(HOLD_WORDS, task, re.IGNORECASE)
        return (
            DRAW_LINE_HELP if "draw" in offered else "",
            MOUSE_HOLD_HELP if holds else "",
            offered,
        )

    def shown_point(self, x: float, y: float) -> str:
        """A place on the page in the model's coordinates."""
        if self.pixel_coordinates:
            return f"{round(x)} {round(y)}"
        else:
            return f"{round(x * 1000 / VIEWPORT['width'])} {round(y * 1000 / VIEWPORT['height'])}"

    def control_point(self, entry: dict) -> str:
        """The middle of a listed control of the Mac in the model's coordinates."""
        left, top, right, bottom = entry["rect"]
        width, height = self.listed_size
        return f"{round((left + right) / 2 / width * 1000)} {round((top + bottom) / 2 / height * 1000)}"

    def mac_controls(self, table: list[dict]) -> str:
        """The numbered list of the Mac without the numbers, with what the fields hold and where the cursor is."""
        from gateway.desktop.accessibility import attribute

        lines = []
        self.switches = {}
        for entry in table:
            if entry["name"] in WINDOW_BUTTONS and not entry.get("in_page"):
                # When it was stuck, it closed and hid the window. Command+w and Command+m still do that.
                continue
            states = [entry["state"].strip(" []")]
            if (
                entry["role"] == "checkbox"
                and attribute(entry["element"], "AXSubrole") == "AXSwitch"
            ):
                self.switches[entry["name"]] = states[0] == "checked"
            if "is_open" in entry:
                states.append("open" if entry["is_open"] else "closed")
            if entry["role"] in ("field", "text", "dropdown"):
                value = attribute(entry["element"], "AXValue")
                if value and isinstance(value, str) and value != entry["name"]:
                    value = " ".join(value.split())[:CONTROL_NAME_CHARS]
                    states.append(f"now {json.dumps(value, ensure_ascii=False)}")
                if attribute(entry["element"], "AXFocused"):
                    states.append("focused")
            state = ", ".join(filter(None, states))
            place = entry.get("place")
            lines.append(
                f"{self.control_point(entry)} {entry['role']} {json.dumps(entry['name'], ensure_ascii=False)}"
                + (f" in {json.dumps(place, ensure_ascii=False)}" if place else "")
                + (f" ({state})" if state else "")
                + "\n"
            )
        if self.page.picker is not None:
            lines.append(
                "Its menu is open, and only the picture shows the options: write select X Y OPTION with the words of one in the picture\n"
            )
        text = self.page.text
        lines.extend(
            table_lines(
                text.tables, lambda x, y: self.control_point({"rect": (x, y, x, y)})
            )
        )
        for side, box, hidden in text.scrolls:
            lines.append(
                f"scroll {self.control_point({'rect': box})} {scroll_step(side, box)}   shows more {'below' if side > 0 else 'above'}, such as "
                f"{json.dumps(hidden[:CONTROL_NAME_CHARS], ensure_ascii=False)}: look there when what is asked for is not on the screen\n"
            )
        self.sort_out(
            (
                entry["role"],
                entry["name"],
                "closed" if entry.get("is_open") is False else "",
            )
            for entry in table
            if entry.get("in_page")
        )
        lines.extend(self.text_elsewhere((text.above, text.below)))
        return MAC_CONTROLS_HELP + "".join(lines) if lines else ""

    def sort_out(self, found: Iterable[tuple[str, str, str]]) -> None:
        """Keeps the names of the controls that show more of the page or save it, from the kind, name and state of each."""
        found = [entry for entry in found if "greyed out" not in entry[2]]
        more = [
            name
            for kind, name, state in found
            if "closed" in state.split(", ")
            or kind != "field"
            and OPENS_MORE.search(name)
        ]
        self.unlooked = [json.dumps(name, ensure_ascii=False) for name in more]
        self.unlooked = self.unlooked[:MOST_UNLOOKED]
        self.openers = dict.fromkeys(filter(None, more)) | self.openers
        self.saves = [
            name
            for kind, name, _ in found
            if kind == "button" and KEEPS_CHANGES.search(name)
        ]

    def pressed(self) -> list[str]:
        """What each action of this request was aimed at, by its name."""
        return [
            f"{metric.action.get('element', '')} {metric.action.get('target', '')}".casefold()
            for metric in self.metrics
        ]

    def all_unlooked(self) -> list[str]:
        """What of this view is not on the screen, and the controls of earlier views that show more and were never pressed."""
        pressed = self.pressed()
        if any(SETTLES.search(names.strip()) for names in pressed):
            return self.unlooked
        earlier = [
            f"{json.dumps(name, ensure_ascii=False)} on an earlier view"
            for name in self.openers
            if json.dumps(name, ensure_ascii=False) not in self.unlooked
            and not any(name.casefold() in names for names in pressed)
        ]
        return [*self.unlooked, *earlier[:MOST_UNLOOKED]]

    def unsaved(self) -> str:
        """The button that would keep what was changed since it was last pressed."""
        for metric, names in zip(reversed(self.metrics), reversed(self.pressed())):
            if any(name.casefold() in names for name in self.saves):
                return ""
            if metric.action["action"] in ("click", "select", "type", "append"):
                return ", ".join(
                    json.dumps(name, ensure_ascii=False) for name in self.saves
                )
        return ""

    def text_elsewhere(self, unseen: Sequence[list[str]]) -> list[str]:
        """The text of the page above, below and in closed parts, and that of earlier views."""
        lines = []
        for part, first, rows in zip(
            ("out of sight above", "out of sight below", "in closed parts"),
            ("scroll there", "scroll there", "open the part"),
            unseen,
        ):
            # Quoted, so that no text of the page reads as a line of the prompt.
            rows = [
                json.dumps(row, ensure_ascii=False)
                for row in rows
                if not ORDERS_TO_ASSISTANTS.search(row)
            ]
            if text := "\n".join(rows)[:UNSEEN_CHARS]:
                if model_profile(self.model).page_controls:
                    self.unlooked.append(f"the text {part}")
                lines.append(f"Text {part}, {first} before you click it:\n{text}\n")
        now = set(self.page_lines or ())
        views: dict[int, list[str]] = {}
        for line, view in self.seen_lines.items():
            views.setdefault(view, []).append(line)
        if seen := "\n".join(
            json.dumps(line, ensure_ascii=False)
            for view in views.values()
            # Of a view much like the page, such as the page before in a list, only the lines that are gone.
            for is_other in [sum(line in now for line in view) * 2 < len(view)]
            for line in view
            if (is_other or line not in now) and not ORDERS_TO_ASSISTANTS.search(line)
        ):
            lines.append(
                f"On earlier views of this request, not on the page now:\n{seen[-SEEN_CHARS:]}\n"
            )
        return lines

    async def page_controls(self) -> str:
        """What the page shows and holds, in words: its controls with their state, and the text that is out of sight."""
        if DESKTOP:
            return ""
        self.unlooked, self.switches = [], {}
        try:
            return await self.list_page()
        except (
            PlaywrightError,
            asyncio.TimeoutError,
            LookupError,
            TypeError,
            ValueError,
        ):
            # The warm-up has no page yet, and a script of the page can change what comes back.
            return ""

    async def list_page(self) -> str:
        page = self.page
        lists = model_profile(self.model).page_controls
        found, (below, above, *_), unseen, tables = await asyncio.wait_for(
            asyncio.gather(
                page.evaluate(
                    LIST_CONTROLS_JS, [MOST_CONTROLS, CONTROL_NAME_CHARS, lists]
                ),
                page.evaluate(BEYOND_JS),
                page.evaluate(UNSEEN_JS),
                page.evaluate(TABLES_JS, MOST_ROWS if lists else 0),
            ),
            timeout=1,
        )
        titles = await self.tabs.titles()
        lines = []
        if lists:
            self.sort_out((kind, name, state) for _, _, kind, name, _, state in found)
            self.earlier_names |= set(self.names)
            self.names = {
                name.casefold(): tuple(map(int, self.shown_point(x, y).split()))
                for x, y, _, name, *_ in found
            }
        self.switches = {
            name: "checked" in state.split(", ")
            for _, _, kind, name, _, state in found
            if kind == "switch"
        }
        for x, y, kind, name, place, state in found:
            point = self.shown_point(x, y)
            lines.append(
                f"{point} {kind} {json.dumps(name, ensure_ascii=False)}"
                + (f" in {json.dumps(place, ensure_ascii=False)}" if place else "")
                + (f" ({state})" if state else "")
                + "\n"
            )
        if lists:
            lines.extend(table_lines(tables, self.shown_point))
        for number, title in enumerate(titles, 1):
            if number != self.tabs.index + 1:
                lines.append(
                    f"tab {number}   opens the browser tab {json.dumps(title, ensure_ascii=False)}, which is not in the picture\n"
                )
        for dy, side in ((below, "below"), (-above, "above")):
            if abs(dy) > 40:
                lines.append(
                    f"scroll {max(-600, min(600, dy))}   shows more of the page {side}, {abs(dy)} px are out of sight: look there when what is asked for is not on the screen\n"
                )
        lines.extend(self.text_elsewhere(unseen))
        lines.append(
            "wait   looks again in a moment, while something is still running\n"
        )
        return CONTROLS_HELP + "".join(lines)

    def listed(self, action: dict) -> dict:
        """The number of a listed control for a click that names it: the model guesses the position from the picture and misses.
        A select gets the number of its dropdown, and a scroll goes to the part that has more.
        """
        if not MACOS or action["action"] not in (
            "click",
            "double_click",
            "select",
            "scroll",
        ):
            return action
        from gateway.desktop.macos import matching_controls

        def distance(entry: dict) -> float:
            x, y = map(int, self.control_point(entry).split())
            return abs(x - action["x"]) + abs(y - action["y"])

        if action["action"] == "scroll":
            boxes = [
                {"rect": box}
                for side, box, _ in self.page.text.scrolls
                if side * action["dy"] > 0
            ]
            if not boxes:
                return action
            box = min(boxes, key=distance) if "x" in action else boxes[0]
            x, y = map(int, self.control_point(box).split())
            return action | {"x": x, "y": y}
        name = action.get("option") or action.get("element") or ""
        copied = COPIED_OPTION.fullmatch(name)
        if action["action"] == "select" and copied:
            name = copied[1] or copied[2]
        picker = self.page.picker
        if picker and name and not matching_controls(name, self.table):
            return {"action": "select", "id": 1, "option": name}
        if action["action"] == "select" and all(
            e["role"] != "menu" for e in self.table
        ):
            boxes = [e for e in self.table if e["role"] == "dropdown"]
            box = min(boxes, key=distance, default=None)
            if box is None or distance(box) > MOST_OFF:
                return action
            # It copies the line of the dropdown too: dropdown "Day" Friday.
            option = name.removeprefix("dropdown ").removeprefix(f'"{box["name"]}"')
            option = option.strip()
            number = self.table.index(box) + 1
            if option in ("", box["name"]):
                # Without an option it only opens the menu.
                return {"action": "click", "id": number}
            return {"action": "select", "id": number, "option": option}
        found = matching_controls(name, self.table)
        place = None
        if not found and (copied := COPIED_PARTS.fullmatch(name)):
            found = matching_controls(copied[1], self.table)
            place = copied[2]
        if place and (here := [e for e in found if e.get("place") == place]):
            found = here
        elif not found or place and distance(min(found, key=distance)) > MOST_OFF:
            # It takes what is out of sight for something on the screen.
            wanted = " ".join((place or name).split())
            for side, box, _ in self.page.text.scrolls:
                rows = self.page.text.below if side > 0 else self.page.text.above
                texts = " | ".join(rows).split(" | ")
                if wanted in (" ".join(texts) if place else texts):
                    x, y = map(int, self.control_point({"rect": box}).split())
                    step = scroll_step(side, box)
                    return {"action": "scroll", "x": x, "y": y, "dy": step}
            # The same button of another row is not the one it means.
            found = []
        if not found:
            texts = [
                {"rect": rect}
                for text, rect in self.page.text.shown
                if name and text.casefold() == name.casefold()
            ]
            if not texts:
                return action
            x, y = map(int, self.control_point(min(texts, key=distance)).split())
            return action | {"x": x, "y": y}

        kept = {k: v for k, v in action.items() if k in ("action", "ask", "modifiers")}
        if action["action"] == "select":
            # Its menu is open and listed.
            kept["action"] = "click"
        return kept | {"id": self.table.index(min(found, key=distance)) + 1}

    async def is_unasked(self, action: dict, label: str) -> bool:
        """Whether a press that has an effect is not what the user wants: the model is asked about it without the page, whose
        text could speak for it."""
        if not self.user_request or action["action"] not in (
            "click",
            "double_click",
            "long_press",
        ):
            return False
        element = str(action.get("element") or "")
        name = label or element
        switch = next((n for n in self.switches if n and n in (label, element)), None)
        is_effect = (
            len(name) <= 40 and EFFECT.search(name) and "cookie" not in name.lower()
        )
        request = self.clarified_task(user_words(self.user_request)).replace(
            "\n", " / "
        )
        if not (is_effect or switch):
            return False
        # A name in the request is no yes by itself: "do not share it" names the button Share too.
        # "Show my status" alone does not tell that the press hides it.
        if switch:
            verb = "turn off" if self.switches[switch] else "turn on"
        else:
            verb = "click"
        if label not in element:
            name = f"{label} ({element})" if element else label
        action_line = f"{verb} {json.dumps(name, ensure_ascii=False)}"
        return not (
            await self.says_yes(
                ASKED_PROMPT,
                f"The user's request: {request}\nThe action: {action_line}",
            )
            or await self.says_yes(
                STEP_PROMPT, f"Request: {request}\nNext: {action_line}"
            )
        )

    async def says_yes(self, system: str, text: str) -> bool:
        """The model's answer to a question of its own, without the page; no when none comes."""
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 5,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
        }
        try:
            async with (
                (
                    nullcontext(self.http)
                    if self.http
                    else httpx.AsyncClient(mounts=DIRECT_LOOPBACK)
                ) as client,
                model_call("asked") as call_id,
            ):
                reply = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=with_call_id(body, call_id, self.base_url),
                    headers=executor_headers(self.key_variable),
                    timeout=10,
                )
            said = reply.raise_for_status().json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, LookupError, ValueError):
            return False
        return (said or "").strip().lower().startswith("yes")

    async def meant(self, action: dict, call: str) -> tuple[dict, str]:
        """The action a line stands for: a draw from one corner to another is a drag with the tool of the page, a click
        on "tab 2" switches to it, and a click or a select on an option of the open dropdown is the select that chooses
        it. A click anywhere else closes that dropdown first, as it does for a person.
        """
        if DESKTOP:
            meant = self.listed(action)
            if meant["action"] == "scroll" != action["action"]:
                call = "scroll {x} {y} {dy}".format_map(meant)
            return meant, call
        if action["action"] == "scroll" and model_profile(self.model).page_controls:
            with suppress(PlaywrightError, asyncio.TimeoutError, IndexError):
                if position := await self.open_dropdown_position():
                    # After a refusal that changes nothing, the model scrolls again until it is stopped.
                    await self.page.evaluate(CLOSE_DROPDOWN_JS)
                    message = f"nothing was scrolled. The dropdown is closed again; it needs no click and no scroll, its options are in its line of the list above. Choose with select {position} and the option"
                    return {"action": "unreadable", "message": message}, call
            with suppress(PlaywrightError, asyncio.TimeoutError):
                *_, x, y = await asyncio.wait_for(
                    self.page.evaluate(BEYOND_JS), timeout=0.5
                )
                # What the list says can be scrolled is not always under the pointer.
                await self.page.mouse.move(x, y)
            return action, call
        if number := await self.tab_titled(action):
            call = f"tab {number}"
            return self.read_action(call), call
        if self.is_of_earlier_view(action):
            name = action["element"]
            message = f"{name} is not on the page now, it was on an earlier view. Go back to that view first, then click it"
            return {"action": "unreadable", "message": message}, call
        named_tab = TAB_NAME.fullmatch(action.get("element") or "")
        if (
            named_tab
            and 1 < len(self.tabs.pages) >= int(named_tab[1]) > 0
            and named_tab[2] in (await self.tabs.titles())[int(named_tab[1]) - 1]
        ):
            call = f"tab {named_tab[1]}"
            return self.read_action(call), call
        wanted = action.get("option") or action.get("element")
        if action["action"] not in ("click", "select"):
            return action, call
        if copied := COPIED_OPTION.match(action.get("option") or ""):
            wanted = copied[1] or copied[2]
            if isinstance(call, str):
                call = call.replace(action["option"], wanted)
            action["option"] = wanted
        try:
            option = await asyncio.wait_for(
                self.page.evaluate(OPEN_OPTIONS_JS, wanted or ""), timeout=0.5
            )
            position = await self.open_dropdown_position()
            if position and not option and action["action"] == "click":
                await self.page.evaluate(CLOSE_DROPDOWN_JS)
        except (PlaywrightError, asyncio.TimeoutError, IndexError):
            return action, call
        if not option or not position or position == "X Y":
            return action, call
        else:
            call = f"select {position} {option}"
            return self.read_action(call), call

    @staticmethod
    def plain_name(action: dict) -> str:
        """The name of a control as listed, without the kind and the quotes that a click copies along."""
        name = " ".join((action.get("element") or "").split())
        copied = COPIED_PARTS.fullmatch(name)
        return (copied[1] if copied else name).casefold()

    def is_of_earlier_view(self, action: dict) -> bool:
        """Whether a click names a control that only an earlier view had, and aims at no control of this one."""
        name = self.plain_name(action)
        return (
            action["action"] == "click"
            and name in self.earlier_names
            and not any(name in other for other in self.names)
            and not any(
                abs(x - action["x"]) + abs(y - action["y"]) <= MOST_OFF
                for x, y in self.names.values()
            )
        )

    async def tab_titled(self, action: dict) -> int:
        """The number of the other browser tab whose title a click names, when nothing on the page has that name."""
        name = self.plain_name(action)
        if (
            action["action"] != "click"
            or not name
            or len(self.tabs.pages) < 2
            or any(name in other for other in self.names)
        ):
            return 0
        titles = [title.casefold() for title in await self.tabs.titles()]
        here = self.tabs.index + 1
        numbers = [n for n, t in enumerate(titles, 1) if t == name and n != here]
        return numbers[0] if len(numbers) == 1 else 0

    async def step_text(self, task: str, history: list[str], *, controls=None) -> str:
        table = self.table if controls is None else controls
        if MACOS and model_profile(self.model).page_controls:
            controls = await asyncio.to_thread(self.mac_controls, table)
        else:
            controls = "".join(
                f"#{number} {entry['role']} {entry['name']}{entry.get('state', '')}\n"
                for number, entry in enumerate(table, 1)
            )
        listed, self.claimed_list = self.claimed_list, None
        listed = await self.page_controls() if listed is None else listed
        self.last_list = listed
        controls += listed
        notes = "".join(f"[{label}] {text}\n" for label, text in self.notes)
        if self.unnoted:
            # Not in the history: a title that changes after every click would fill it.
            titles = ", ".join(
                f"[{title}]" for title in list(self.unnoted.values())[-3:]
            )
            notes += (
                f"NOT NOTED: you left {titles} without a note. If the request needs facts from there, go back and note them "
                "in the same reply as the action that leaves it again\n"
            )
        if self.remind_before_leaving:
            notes += (
                "This is your last look at the current screen. Write a note with what you see here "
                "that the next step needs, before leaving. Skip the note if the user already gave you the answer.\n"
            )
        self.draw_help, self.hold_help, offered = await self.offers(
            task, history[-1] if history else ""
        )
        if "picker" in offered:
            with suppress(PlaywrightError, IndexError):
                if position := await self.open_dropdown_position():
                    controls += (
                        f"A dropdown is open. Use select {position} OPTION with the exact option label, "
                        "or key Escape to close it.\n"
                    )
                else:
                    pass
        elif "menu" in offered:
            controls += (
                "For a dropdown use select X Y OPTION directly without clicking it.\n"
            )
        else:
            pass
        # Group before hiding SKIPPED. A skipped action also breaks a run of format errors.
        if not DESKTOP and STYLE == "line":
            compact = []
            # The same text can be a rejected command with feedback or a valid option or progress message.
            for (kind, line), group in groupby(
                history, key=lambda item: (type(item), item)
            ):
                if kind is not RejectedLine:
                    compact.extend(group)
                    continue
                count = len(list(group))
                if count == 1:
                    compact.append(line)
                elif line.malformed_click:
                    compact.append(
                        f"{line.malformed_click}   FAILED: rejected {count} times without clicking. "
                        "Write click X Y NAME with spaces, without brackets or commas."
                    )
                else:
                    compact.append(f"{line} (rejected {count} times)")
            history = compact
        # With the SKIPPED line of a save still in sight after the save was done, the model saved and typed again.
        shown = [line for line in history[:-1] if not line.startswith("SKIPPED")]
        shown += history[-1:]
        # At temperature 0 the same screen gets the same action again, until the task is stopped as stuck.
        last = [line.split("   ")[0] for line in shown[-2:]]
        self.goes_in_circles = model_profile(self.model).page_controls and (
            (len(last) == 2 and last[0] == last[1])
            or bool(shown and "   NO EFFECT" in shown[-1])
        )
        thoughts = "".join(f"- {thought}\n" for thought in self.thoughts)
        if thoughts:
            thoughts = f"What you thought before your last steps, on earlier screens:\n{thoughts}"
        if model_profile(self.model).takes_page_orders:
            request = self.clarified_task(user_words(task))
            shown_last = ONLY_THE_USER_ASKS.format(request=request)
        else:
            shown_last = ""
        return (
            f"{REQUEST}{self.clarified_task(task)}\n{await self.tabs.describe_for_executor(self.coordinate_range)}\n{controls and 'Controls:' + chr(10) + controls}"
            f"{'Notes:' + chr(10) + (notes or 'none' + chr(10)) if NOTES else ''}{thoughts}Actions already done for what the user now says:\n"
            + ("\n".join(shown[-12:]) or "none")
            + shown_last
        )

    async def step_request(
        self, task: str, history: list[str], shot: bytes, *, controls=None
    ) -> dict:
        """The body a line-style step sends; prefill and claim use it, so they follow any change of layout."""
        text = (
            await self.step_text(task, history)
            if controls is None
            else await self.step_text(task, history, controls=controls)
        )
        return self.request(
            line_body(self.model, data_url(shot), text, self.line_system_prompt())
        )

    async def deltas(
        self,
        client: httpx.AsyncClient,
        image: LineImages,
        text: str,
        system: str = "",
        max_tokens: int = LINE_MAX_TOKENS,
    ):
        """Streams the reply text of either an OpenAI-compatible server or Claude."""
        system = system or self.line_system_prompt()
        self.cut_off = False
        self.last_reasoning = self.last_tool_calls = self.stop_reason = ""
        self.has_refused = False
        profile = model_profile(self.model)
        if profile.anthropic_api:
            assert isinstance(image, str)
            params = dict(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": image.split(",", 1)[1],
                                },
                            },
                            {"type": "text", "text": text},
                        ],
                    }
                ],
            )
            params.update(profile.anthropic_params)
            if self.has_more_room:
                params = with_more_room(params)
            for attempt in range(3):
                started = False
                try:
                    async with (
                        self.visual_request(),
                        self.claude.messages.stream(**params) as stream,
                    ):
                        async for delta in stream.text_stream:
                            timing = MODEL_TIMING.get()
                            if delta and timing is not None:
                                timing.text_received()
                            started = True
                            yield delta
                        final = await stream.get_final_message()
                        usage = getattr(final, "usage", None)
                        if self.speculative_usage is not None and usage is not None:
                            self.speculative_usage.observe(
                                {
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": getattr(
                                            usage, "input_tokens", None
                                        ),
                                        "completion_tokens": getattr(
                                            usage, "output_tokens", None
                                        ),
                                    },
                                }
                            )
                        self.stop_reason = final.stop_reason or ""
                        self.cut_off = self.stop_reason == "max_tokens"
                        self.has_refused = self.stop_reason == "refusal"
                    return
                except (anthropic.APIConnectionError, anthropic.InternalServerError):
                    # A dropped connection mid-reply cannot be resumed; one that dropped before any text is retried.
                    if started or attempt == 2:
                        raise
                    await asyncio.sleep(0.5)
        body = self.request(line_body(self.model, image, text, system, max_tokens))
        owner = self.first_prefill or self.prefill
        if owner:
            first = self.first_prefill is owner
            draft = owner.take(body)
            if first:
                self.first_prefill = None
            self.used_draft = draft is not None
            if draft is not None:
                try:
                    async with aclosing(draft.read()) as lines:
                        async for raw in lines:
                            for content in self.read_chunk(raw):
                                yield content
                finally:
                    if first:
                        owner.close()
                return
            else:
                pass
        async with (
            self.visual_request(),
            model_call("step") as call_id,
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=with_call_id(body, call_id, self.base_url),
                headers=executor_headers(self.key_variable),
            ) as reply,
        ):
            reply.raise_for_status()
            async for raw in sse_lines(reply):
                for content in self.read_chunk(raw):
                    timing = MODEL_TIMING.get()
                    if content and timing is not None:
                        timing.text_received()
                    yield content

    async def drawing_path(
        self,
        client: httpx.AsyncClient,
        task: str,
        what: str,
        middle: tuple[float, float],
    ) -> str:
        """Asks for a drawing as an SVG path, on the screen as it is now, and returns its first strokes as soon as they are written; later_strokes has the rest. Empty when the reply has no complete path."""
        await self.drop_drawing()
        self.before_drawing = await self.screenshot()
        image = data_url(self.before_drawing)
        text = f"Request: {self.clarified_task(task)}\nDraw: {what}"
        x, y = map(round, middle)
        if 0 <= x <= self.image_size[0] and 0 <= y <= self.image_size[1]:
            text += f"\nMiddle of the drawing area: ({x}, {y})"
        else:
            pass
        self.later_strokes = self.strokes(client, image, text)
        return await anext(self.later_strokes, "")

    @asynccontextmanager
    async def drawing(self) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await self.drop_drawing()

    async def drop_drawing(self) -> None:
        if self.later_strokes is not None:
            strokes, self.later_strokes = self.later_strokes, None
            await strokes.aclose()

    async def strokes(
        self, client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncGenerator[str, None]:
        """The path in parts that each start with M, a part as soon as the model has begun the next."""
        reply, sent = "", []
        try:
            async with aclosing(
                self.deltas(client, image, text, DRAW_PROMPT, max_tokens=1000)
            ) as deltas:
                async for delta in deltas:
                    reply += delta
                    # Note (Jiaxin Deng): thinking sent as text has trial paths in it, so only a reply known to be without it is drawn early.
                    if (
                        "M" in delta
                        and (self.reasoning == "none" or self.last_reasoning)
                        and is_on_its_own_line(reply)
                    ):
                        written = STROKE_START.split(path_in(reply))[1:-1]
                        if rest := unsent(written, sent):
                            yield " ".join(rest)
                            sent = written
                    # Note (Jiaxin Deng): some servers ignore max_tokens, and a model that repeats itself then writes for a minute.
                    if (
                        len(reply) > MAX_DRAWING_CHARS
                        and len(path_in(reply)) > MAX_DRAWING_CHARS
                    ):
                        self.cut_off = True
                        break
        except (httpx.HTTPError, anthropic.APIError, BrokenReply, FilteredReply):
            if not sent:
                raise
            else:
                # Part of the drawing is on the page, so this is a drawing to finish and not a request to repeat.
                self.cut_off = True
        if not (self.cut_off or self.has_refused):
            if rest := unsent(STROKE_START.split(path_in(reply))[1:], sent):
                yield " ".join(rest)

    def read_chunk(self, raw: str) -> list[str]:
        payload = sse_payload(raw)
        if not payload.startswith("{"):
            return []
        else:
            data = json.loads(payload)
        if data.get("error"):
            raise BrokenReply("Model returned an error in the action stream")
        else:
            pass
        self.observe_usage(data)
        choices = action_choices(data.get("choices", []))
        contents: list[str] = []
        for choice in choices:
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                self.stop_reason = finish_reason
                if finish_reason == "length":
                    self.cut_off = True
                elif finish_reason in ("abort", "content_filter", "error"):
                    raise (
                        FilteredReply
                        if finish_reason == "content_filter"
                        else BrokenReply
                    )(f"Model ended the action stream with {finish_reason}")
                else:
                    pass
            else:
                pass
            delta = choice.get("delta") or {}
            if delta.get("refusal") or finish_reason == "refusal":
                self.has_refused = True
            else:
                pass
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if reasoning:
                self.last_reasoning += reasoning
            else:
                pass
            for tool_call in delta.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                self.last_tool_calls += (function.get("name") or "") + (
                    function.get("arguments") or ""
                )
            content = delta.get("content") or ""
            if (
                finish_reason == "stop"
                and not (self.last_reply + content).strip()
                and model_profile(self.model).thinking_budget
            ):
                # MiniCPM-o 5.5 sometimes ends without closing its thought: its commands are the last lines in there. What it
                # only considered stands before them.
                lines = self.last_reasoning.rstrip().splitlines(keepends=True)
                last = [*takewhile(is_command, reversed(lines))]
                content = "".join(reversed(last))
            contents.append(content)
        return contents

    def text_so_far(self, held: list[str], pending: str) -> tuple[str, str]:
        """The type or append command that is still being written, and the start of its text that no later word can change."""
        command, _, payload = (held[0] if held else pending).strip(" `").partition(" ")
        if command in ("type_json", "append_json"):
            written = JSON_TEXT_START.match(payload)
            return command, json.loads(written[0] + '"') if written else ""
        elif command not in ("type", "append"):
            return command, ""
        else:
            word = re.split(r"[\s`]", pending.lstrip(), maxsplit=1)[0].rstrip(".。")
            if held and any(name.startswith(word) for name in (*LINE_COMMANDS, "ask")):
                # This line can still become the next command.
                lines = list(held)
            else:
                lines = [*held, pending]
            # What a code block holds shows only later whether it is a part of the text.
            lines = lines[: open_block(lines)]
            text = self.read_text(lines)[0].get("text", "")
            # A quote at the start may open a JSON string, which plain type and append refuse.
            return command, "" if text.lstrip().startswith('"') else text

    def read_text(self, lines: list[str]) -> tuple[dict, str]:
        # A code block with a call, or an opening line with nothing after it, is the model's next block and not a part of the text.
        opened = open_block(lines)
        calls = [
            n for n in range(1, len(lines)) if CALL_IN_BLOCK.match("\n".join(lines[n:]))
        ]
        if calls:
            lines = lines[: calls[0]]
        elif opened and not "".join(lines[opened + 1 :]).strip():
            lines = lines[:opened]
        else:
            pass
        while len(lines) > 1 and not lines[-1].strip(" `"):
            lines.pop()
        action = self.read_action(lines[0])
        text = "\n".join([action["text"], *lines[1:]])
        action["text"] = text.lstrip("\n") if action["action"] == "type" else text
        try:
            decoded = json.loads(action["text"])
        except ValueError:
            pass
        else:
            if isinstance(decoded, str) and any(
                char in decoded for char in ("\n", "\r", "\t")
            ):
                return {
                    "action": "unreadable",
                    "message": (
                        f"Plain {action['action']} takes literal text, not a JSON string. No text was entered. "
                        f"Use {action['action']}_json followed by the complete JSON string. "
                        "To enter literal quotes or backslashes, encode those characters in that JSON string."
                    ),
                }, " ".join(lines)
            else:
                pass
        # no_effect takes three spaces in the history for the start of a note.
        return action, "\n".join(" ".join(line.split()) for line in lines).strip()

    def read_line(self, line: str) -> tuple[dict, str]:
        kind = line.strip().strip("`").strip().partition(" ")[0]
        if kind in ("type", "append"):
            return self.read_text([line])
        elif kind in ("type_json", "append_json"):
            action = self.read_action(line)
            if action["action"] != "unreadable":
                return action, text_line(kind, action["text"])
            else:
                return action, " ".join(line.split())
        else:
            return self.read_action(line), line.strip()

    def read_action(self, line: str) -> dict:
        try:
            return self.from_pixels(parse_action(line))
        except json.JSONDecodeError:
            return {
                "action": "unreadable",
                "message": (
                    "The JSON string is incomplete or invalid and may have been cut off by the token limit. "
                    "No text was entered. Split long text into short complete JSON strings: "
                    "type_json for the first chunk, then append_json for later chunks in the browser; "
                    "on the desktop use successive type_json chunks at the cursor."
                ),
            }
        except (ValueError, IndexError, AttributeError):
            # Note (Jiaxin Deng): a malformed line ("scroll DY", "click the Send button") used to raise and end the whole
            # task; as a failed step the model sees it and rewrites the line.
            return {"action": "unreadable"}

    def from_pixels(self, action: dict) -> dict:
        if self.pixel_coordinates:
            if "x" in action:
                action.update(
                    x=pixel_to_grid(action["x"], self.image_size[0]),
                    y=pixel_to_grid(action["y"], self.image_size[1]),
                )
            else:
                pass
            if "to_x" in action:
                action.update(
                    to_x=pixel_to_grid(action["to_x"], self.image_size[0]),
                    to_y=pixel_to_grid(action["to_y"], self.image_size[1]),
                )
            else:
                pass
        elif not DESKTOP and any(
            not 0 <= action[axis] <= 1000
            for axis in ("x", "y", "to_x", "to_y")
            if axis in action
        ):
            return {
                "action": "unreadable",
                **({"off_grid": True} if STYLE == "line" else {}),
                "message": "Outside the 0-1000 grid. This action did not run. Use coordinates relative to the screenshot.",
            }
        else:
            pass
        return action
