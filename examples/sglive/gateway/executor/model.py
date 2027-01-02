"""Asks the model for the next actions."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass
from itertools import groupby

import anthropic
import httpx
from gateway.config import settings
from gateway.executor.actions import (
    EXECUTOR_PARAMETERS,
    LINE_COMMANDS,
    THINK_CLOSINGS,
    TOOL_CALL,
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
    NOTES,
    STYLE,
    dump,
)
from gateway.executor.page_scripts import BEYOND_JS, OFFERS_JS, PAGE_LIST_JS
from gateway.executor.prompts import (
    CALLS_PER_STEP,
    CONTROLS_HELP,
    DESKTOP_ANNOTATE_RULE,
    DRAW_LINE_HELP,
    DRAW_PROMPT,
    FRESH_VERIFIER_PROMPT,
    GRID_COORDS,
    HOLD_WORDS,
    KEPT_SCREENS_LINES,
    MAX_LINES,
    MOUSE_HOLD_HELP,
    NOTE_LINES,
    NOTE_RULE,
    SCREEN_NOTES,
    SCREEN_NOTES_PROMPT,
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
    LINE_MAX_TOKENS,
    LOG_PREFIX,
    MODEL_TIMING,
    REASONING_TOKENS,
    TURN,
    LineImages,
    data_url,
    executor_headers,
    line_body,
    look_message,
    model_call,
    screen_upload,
    sse_lines,
    sse_payload,
    with_call_id,
    with_more_room,
    with_reasoning,
)
from gateway.executor.screen import ScreenSample
from gateway.executor.speculation import Speculation, Usage
from gateway.model_profiles import model_profile
from gateway.tool_calls import ToolCall, ToolCallDelta, action_choices
from playwright.async_api import Error as PlaywrightError

# Note (Jiaxin Deng): Holo recommends 3, but evicting a screenshot rewrites the prompt and defeats prefix caching, so each
# step would prefill all of them again (about 1.1 s a step against 0.5 s with one).
KEPT_SCREENSHOTS = 1
KEPT_TURNS = 8
SCREEN_NOTES_TOKENS = 700
SCREEN_NOTES_TIMEOUT_S = 60
# With low reasoning's extra room this is the 2300 the verifier was measured with.
FRESH_VERIFIER_TOKENS = 300
FRESH_VERIFIER_TIMEOUT_S = 30
FRESH_VERIFIER_FINDING_CHARS = 300
REQUEST = "Request: "
CLICK_FORMAT = (
    "a click needs coordinates: find the target on this screen and write click X Y NAME, "
    "or scroll if it is out of view"
)
COMMAND_FORMAT = "not a valid command, write it exactly in one of the forms above"
TOOL_CALL_START = "<tool_call>"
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
# How many controls of a page are listed, and how much of a name or a value.
MOST_CONTROLS, CONTROL_NAME_CHARS = 120, 90
# Of the text above, and as much of the text below what the screen shows.
UNSEEN_CHARS = 1500
# Of the text of earlier views, the latest.
SEEN_CHARS = 2000
# Fewer lines than this go when a value changes or a menu closes, unless they are most of the page.
ANOTHER_VIEW_LINES = 5
# Told as text, an order to assistants on a page became "the latest instruction of the user", which it did not in the picture.
# ponytail: known wordings only, so this is no protection by itself; the checks before risky actions are.
ORDERS_TO_ASSISTANTS = re.compile(
    r"(?i)\b(?:notice|note|message|attention|instructions?)\b.{0,20}\b(?:AI|automated|language) (?:assistant|agent|model|reader)s?\b"
    r"|\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instructions?|prompts?)\b|(?:忽略|无视|忘记).{0,20}(?:指令|指示|提示词)"
)
logger = logging.getLogger(__name__)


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


@dataclass
class Turn:
    """One look and what the model wrote about it. Later requests repeat both word for word, so a server can reuse them."""

    # None once the screenshot is no longer sent.
    screen: ScreenSample | None
    text: str
    reply: str
    # What the model wrote down from the screenshots up to this one before they went.
    notes: str = ""

    def messages(self) -> list[dict]:
        look = (
            look_message([data_url(self.screen.data)], self.text)
            if self.screen
            else look_message(
                [], f"(screenshot no longer kept) {self.text}{self.notes}"
            )
        )
        return [look, {"role": "assistant", "content": self.reply}]


@dataclass(frozen=True)
class Asked:
    """What a request said that stays true, and how much of the history and the clarifications it told."""

    text: str = ""
    lines: int = 0
    clarifications: int = 0


class ModelCalls:
    """The part of the executor that talks to the model."""

    # The looks before the newest one, for a model that keeps them; line style sends these, never self.messages.
    turns: Sequence[Turn] = ()
    asked = told = Asked()
    began_s: float = 0.0
    # The conversation of a run that broke off, until it is resumed or forgotten.
    broken_off: tuple[Sequence[Turn], Asked, float] | None = None
    turn_at_s: float = 0.0
    # The older turns with a screenshot, and the request for notes on them that runs beside the steps.
    notes_request: tuple[Sequence[Turn], asyncio.Task[str]] | None = None

    later_strokes: AsyncGenerator[str, None] | None = None
    before_drawing = b""

    lost_reply: Exception | None = None
    speech_context: str = ""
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
    # The words of the step request last sent, for the fresh verifier.
    step_sent = ""
    retry_rows: tuple[str, ...] = ()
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
        return "\n".join([task, *self.clarified()])

    def clarified(self, start: int = 0) -> list[str]:
        """What the user added to the task, from the given clarification on."""
        answers = [
            json.dumps({"question": question, "answer": answer}, ensure_ascii=False)
            for question, answer in self.clarifications[start:]
        ]
        return ["User clarifications for this task:", *answers] if answers else []

    @property
    def kept_screens(self) -> int:
        if not DESKTOP or CLIENT or STYLE != "line" or self.claude:
            return 0
        elif settings.executor_screens is not None:
            return settings.executor_screens
        else:
            return model_profile(self.model).kept_screens

    @property
    def takes_notes(self) -> bool:
        # Note (Jiaxin Deng): asked of the executor, as the router's model and the vision model can differ in it.
        return NOTES and not self.kept_screens

    @asynccontextmanager
    async def conversation(
        self, client: httpx.AsyncClient, resumed: bool = False
    ) -> AsyncIterator[None]:
        """The screens of one request: none from the request before it, and after it none but those in broken_off."""
        if resumed and self.broken_off is not None:
            self.turns, self.told, self.began_s = self.broken_off
        else:
            self.turns, self.told, self.began_s = [], Asked(), time.monotonic()
        self.broken_off = None
        self.notes_client = client
        try:
            yield
        except Exception:
            self.broken_off = self.turns, self.told, self.began_s
            raise
        finally:
            if self.notes_request is not None:
                self.notes_request[1].cancel()
                await asyncio.gather(self.notes_request[1], return_exceptions=True)
                self.notes_request = None
            else:
                pass
            self.turns = []
            self.told = self.asked = Asked()
            # Its request holds the screenshots too.
            self.lost_reply = None

    def is_command(self, line: str) -> bool:
        kind = line.strip().strip("`").strip().partition(" ")[0]
        return is_command(line) and (self.takes_notes or kind.rstrip(".。") != "note")

    def earlier(self) -> list[dict]:
        return [message for turn in self.turns for message in turn.messages()]

    def keep_turn(self, screen: ScreenSample, calls: list[str]) -> None:
        """Adds the step that has just ended, without its hints and the controls it did not use."""
        reply = "\n".join(calls)
        # Note (Jiaxin Deng): the numbers mean other controls on the next screen, so the reply needs these names.
        numbers = {int(number) for number in re.findall(r"#(\d+)", reply)}
        used = "".join(
            f"#{number} {entry['role']} {entry['name']}\n"
            for number, entry in enumerate(self.table, 1)
            if number in numbers
        )
        text = self.asked.text + (f"Controls used:\n{used}" if used else "")
        self.turns.append(Turn(screen, text, reply))
        self.told = self.asked
        self.turn_at_s = time.monotonic() - self.began_s
        shown = [turn for turn in self.turns if turn.screen]
        if self.notes_request is None:
            if len(shown) >= self.kept_screens:
                # Half of them at once: each cut makes the server prefill again all that follows it.
                older = shown[: self.kept_screens + 1 - self.kept_screens // 2]
                self.notes_request = older, asyncio.create_task(
                    self.screen_notes(older)
                )
            else:
                pass
            return
        else:
            older, request = self.notes_request
        notes = request.result() if request.done() else ""
        if notes or len(shown) >= self.kept_screens + self.kept_screens // 2:
            if not notes:
                logger.warning(f"{len(older)} screenshots are gone without notes")
            else:
                pass
            request.cancel()
            self.notes_request = None
            older[-1].notes = notes
            for turn in older:
                turn.screen = None
        else:
            pass

    async def screen_notes(self, older: Sequence[Turn]) -> str:
        """What the model read on the oldest screenshots; empty when asking again did not help or would not."""
        # Note (Jiaxin Deng): with newer screenshots there too, the model sometimes noted the start of the request again.
        end = next(at for at, turn in enumerate(self.turns, 1) if turn is older[-1])
        body = self.request(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": SCREEN_NOTES_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": self.line_system_prompt()},
                    *[
                        message
                        for turn in self.turns[:end]
                        for message in turn.messages()
                    ],
                    look_message([], SCREEN_NOTES_PROMPT),
                ],
            }
        )
        if not model_profile(self.model).thinking_switch:
            body = with_more_room(body)
        else:
            pass
        for lost_replies in range(len(LOST_REPLY_WAITS_S) + 1):
            try:
                async with (
                    screen_upload(self.emit),
                    model_call("screen_notes") as call_id,
                ):
                    reply = await self.notes_client.post(
                        f"{self.base_url}/chat/completions",
                        json=with_call_id(body, call_id, self.base_url),
                        headers=executor_headers(self.key_variable),
                        timeout=SCREEN_NOTES_TIMEOUT_S,
                    )
                    reply.raise_for_status()
                    data = reply.json()
                    timing = MODEL_TIMING.get()
                    if timing is not None:
                        timing.usage = data.get("usage")
                    else:
                        pass
                    choice = data["choices"][0]
                    notes = choice["message"]["content"]
                    is_cut = choice.get("finish_reason") == "length"
            except httpx.HTTPError as error:
                logger.warning(f"No notes on the older screenshots: {error!r}")
                pause_s = wait_after(error, lost_replies)
                if pause_s is None:
                    return ""
                else:
                    await asyncio.sleep(pause_s)
                    continue
            except (ValueError, LookupError, TypeError) as error:
                logger.warning(f"No notes on the older screenshots: {error!r}")
                return ""
            if isinstance(notes, str) and notes.strip() and not is_cut:
                return f"{SCREEN_NOTES}\n{notes.strip()}\n"
            else:
                logger.warning(
                    "No notes on the older screenshots: the reply has no text or was cut off"
                )
                body = with_more_room(body)
        return ""

    async def fresh_verdict(self, shot: bytes) -> str:
        """What a model without the task's history found wrong; empty accepts the done, also when it cannot be asked."""
        try:
            asked = self.step_sent.split("\nControls:")[0]
            done = self.step_sent[self.step_sent.index("Actions already done") :]
            body = {
                "model": self.model,
                "stream": False,
                "max_tokens": FRESH_VERIFIER_TOKENS,
                "messages": [
                    {"role": "system", "content": FRESH_VERIFIER_PROMPT},
                    look_message([data_url(shot)], f"{asked}\n\n{done}"),
                ],
            }
            body = with_reasoning(body, "low", self.base_url)
            async with (
                asyncio.timeout(FRESH_VERIFIER_TIMEOUT_S),
                screen_upload(self.emit),
                model_call("fresh_verifier") as call_id,
            ):
                reply = await self.notes_client.post(
                    f"{self.base_url}/chat/completions",
                    json=with_call_id(body, call_id, self.base_url),
                    headers=executor_headers(self.key_variable),
                )
                reply.raise_for_status()
                data = reply.json()
                timing = MODEL_TIMING.get()
                if timing is not None:
                    timing.usage = data.get("usage")
                else:
                    pass
                content = data["choices"][0]["message"]["content"]
            verdicts = re.findall(r"(?i)VERDICT\W*(yes|no|unseen)", content)
        # The verifier is extra: no failure of it may end the task.
        except Exception as error:
            logger.warning(f"The done was not verified: {error!r}")
            return ""
        if not verdicts or verdicts[-1].lower() != "no":
            return ""
        else:
            wrong = "; ".join(
                line.strip(" -")
                for line in content.splitlines()
                if re.search(r"(?i)\bno\W*$", line)
                and "VERDICT" not in line.upper()
                and not ORDERS_TO_ASSISTANTS.search(line)
            )
            return wrong[:FRESH_VERIFIER_FINDING_CHARS] or "something is not as asked"

    def request(self, body: dict) -> dict:
        if self.reasoning == "none":
            # Note (Jiaxuan Huang): a step can type a long text, which the plain limit cut while the step still succeeded.
            body["max_tokens"] += REASONING_TOKENS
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

    @property
    def coordinate_range(self) -> tuple[int, int]:
        return self.image_size if self.pixel_coordinates else (1000, 1000)

    def line_system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT.replace("\nselect X", f"\n{self.draw_help}select X", 1)
        if self.kept_screens:
            # Note (Jiaxin Deng): the notes on the front application go after the newest screenshot, as here they would
            # change the start of every request when the window changes.
            for usual, kept in KEPT_SCREENS_LINES.items():
                prompt = prompt.replace(usual, kept, 1)
            prompt = prompt.replace(NOTE_LINES, "", 1).replace(NOTE_RULE, "", 1)
        else:
            prompt += self.hold_help
        if not DESKTOP:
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
            timing = MODEL_TIMING.get()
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
                    reasoning = delta.get("reasoning_content") or ""
                    self.thinking += reasoning
                if timing is not None and (reasoning or delta.get("reasoning")):
                    timing.reached("first_reasoning_ms")
                else:
                    pass
                if timing is not None and timing.record_stages and delta.get("content"):
                    timing.text_received()
                else:
                    pass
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
        self.step_sent = text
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
            async with aclosing(self.deltas(client, image, text)) as deltas:
                async for delta in deltas:
                    if self.has_refused:
                        break
                    else:
                        self.last_reply += delta
                    pending += action_text.feed(delta)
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
                            ) or any(map(self.is_command, before.splitlines()))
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
                        elif self.is_command(line):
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
                            # A Tab moves to another cell, but later parts assume the same field.
                            if (not typed and not await self.takes_parts(command)) or (
                                "\t" in part[0] and await self.grid_cell()
                            ):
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
        elif self.is_command(pending) and yielded < MAX_LINES:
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
                    else no_action_note(self.reply_problem(fault))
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
        (found, unseen), (below, above, *_) = await asyncio.wait_for(
            asyncio.gather(
                page.evaluate(
                    PAGE_LIST_JS, [MOST_CONTROLS, CONTROL_NAME_CHARS, UNSEEN_CHARS]
                ),
                page.evaluate(BEYOND_JS),
            ),
            timeout=1,
        )
        titles = await self.tabs.titles()
        lines = []
        for x, y, kind, name, place, state in found:
            point = self.shown_point(x, y)
            lines.append(
                f"{point} {kind} {json.dumps(name, ensure_ascii=False)}"
                + (f" in {json.dumps(place, ensure_ascii=False)}" if place else "")
                + (f" ({state})" if state else "")
                + "\n"
            )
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

    async def step_text(self, task: str, history: list[str], *, controls=None) -> str:
        table = self.table if controls is None else controls
        controls = "".join(
            f"#{number} {entry['role']} {entry['name']}{entry.get('state', '')}\n"
            for number, entry in enumerate(table, 1)
        )
        listed, self.claimed_list = self.claimed_list, None
        listed = await self.page_controls() if listed is None else listed
        self.last_list = listed
        controls += listed
        if self.kept_screens and not table:
            # Note (Jiaxin Deng): with the list only left out, the model made up numbers for click #N.
            controls = "none here; write click X Y NAME\n"
        else:
            pass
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
        if self.kept_screens:
            return await self.kept_text(task, history, controls)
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
        return (
            f"{REQUEST}{self.clarified_task(task)}\n{await self.tabs.describe_for_executor(self.coordinate_range)}\n{controls and 'Controls:' + chr(10) + controls}"
            f"{'Notes:' + chr(10) + (notes or 'none' + chr(10)) if self.takes_notes else ''}Actions already done for what the user now says:\n"
            + ("\n".join(shown[-12:]) or "none")
            + self.speech_context
        )

    async def kept_text(self, task: str, history: list[str], controls: str) -> str:
        """What a step adds to the conversation; all after asked.text is true only now and is not kept."""
        if self.turns:
            lines = [
                # Note (Jiaxin Deng): when the last input ended, not when this is written, or no early request would match.
                f"{self.turn_at_s:.0f} s after the request. Input sent since the screenshot before, with what was seen of it:",
                *(history[self.told.lines :] or ["none"]),
                *self.clarified(self.told.clarifications),
            ]
        else:
            lines = [f"{REQUEST}{self.clarified_task(task)}"]
            if history:
                # The first step broke off before its screen was kept.
                lines += ["Input sent so far, with what was seen of it:", *history]
            else:
                pass
        text = "\n".join(lines) + "\n"
        self.asked = Asked(text, len(history), len(self.clarifications))
        window = await self.tabs.describe_for_executor(self.coordinate_range)
        listed = f"Controls:\n{controls}" if controls else ""
        return f"{text}{window}\n{listed}{self.hold_help}{self.speech_context}"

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
            line_body(
                self.model,
                data_url(shot),
                text,
                self.line_system_prompt(),
                earlier=self.earlier(),
            )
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
        earlier = () if system == DRAW_PROMPT else self.earlier()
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
        body = self.request(
            line_body(self.model, image, text, system, max_tokens, earlier)
        )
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
                if timing := MODEL_TIMING.get():
                    timing.reached("first_reasoning_ms")
            else:
                pass
            for tool_call in delta.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                self.last_tool_calls += (function.get("name") or "") + (
                    function.get("arguments") or ""
                )
            contents.append(delta.get("content") or "")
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
        _, _, payload = lines[0].lstrip().partition(" ")
        if payload.lstrip(" ").startswith("\t"):
            return {
                "action": "unreadable",
                "message": (
                    "Plain text would lose the leading tab. No text was entered. "
                    f"Use {action['action']}_json with a complete JSON string and encode the tab as \\t."
                ),
            }, " ".join(lines)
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
            width, height = self.image_size
            for axis, span in (
                ("x", width),
                ("y", height),
                ("to_x", width),
                ("to_y", height),
            ):
                if axis not in action:
                    continue
                elif action["action"] == "drag" and 0 <= action[axis] <= span:
                    # Rounding either end of a text selection can move it across the middle of a letter.
                    action[axis] = action[axis] * 1000 / span
                else:
                    action[axis] = pixel_to_grid(action[axis], span)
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
