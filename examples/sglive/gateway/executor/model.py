"""Asks the model for the next actions."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import aclosing
from typing import Literal

import anthropic
import httpx
from gateway.executor.actions import (
    EXECUTOR_PARAMETERS,
    KIMI_TOOLS_CLOSE,
    KIMI_TOOLS_PREFIX,
    TOOL_CALL,
    ActionText,
    extract_kimi_action_lines,
    is_command,
    parse_action,
    parse_tool_call,
)
from gateway.executor.click_review import ClickReview
from gateway.executor.options import DESKTOP, NOTES, STYLE, dump
from gateway.executor.page_scripts import OFFERS_JS
from gateway.executor.prompts import (
    CALLS_PER_STEP,
    DRAW_LINE_HELP,
    DRAW_PROMPT,
    GRID_COORDS,
    HOLD_WORDS,
    MAX_LINES,
    MOUSE_HOLD_HELP,
    NO_ACTION_NOTE,
    SYSTEM_PROMPT,
    pixel_coords_sentence,
    tools_definitions,
    tools_prompt,
    uses_pixel_coordinates,
)
from gateway.executor.requests import (
    LINE_MAX_TOKENS,
    REASONING_TOKENS,
    LineImages,
    data_url,
    executor_headers,
    line_body,
    screen_upload,
    sse_payload,
    with_reasoning,
)
from gateway.tool_calls import ToolCall, ToolCallDelta
from playwright.async_api import Error as PlaywrightError

# Note (Jiaxin Deng): Holo recommends 3, but evicting a screenshot rewrites the prompt and defeats prefix caching, so each
# step would prefill all of them again (about 1.1 s a step against 0.5 s with one).
KEPT_SCREENSHOTS = 1
KEPT_TURNS = 8
REQUEST = "Request: "


def pixel_to_grid(value: int, span: int) -> int:
    """Convert one screenshot pixel coordinate into the internal 0-1000 grid."""
    if value < 0:
        return min(-1, round(value * 1000 / span))
    elif value > span:
        return max(1001, round(value * 1000 / span))
    else:
        return round(value * 1000 / span)


SVG_PATH = re.compile(r"M\s*[\d.][\d\s.,+\-MLHVCSQTAZmlhvcsqtaz]*")


class ModelCalls:
    """The part of the executor that talks to the model."""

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
        return with_reasoning(body, self.reasoning)

    @property
    def pixel_coordinates(self) -> bool:
        return uses_pixel_coordinates(self.model)

    def line_system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT.replace("\nselect X", f"\n{self.draw_help}select X", 1)
        prompt += self.hold_help
        if not self.pixel_coordinates:
            return prompt
        elif self.model.startswith("claude-"):
            # Note (Jiaxin Deng): Claude places clicks far better in pixels than on a normalized grid.
            return prompt.replace(
                GRID_COORDS,
                f"X and Y are pixel coordinates in the {self.image_size[0]}x{self.image_size[1]} screenshot.",
            )
        else:
            return prompt.replace(GRID_COORDS, pixel_coords_sentence(self.image_size))

    def tool_line(self, action: dict, call: dict | str) -> str:
        """Format a tool action for history in the same coordinate space the model emitted."""
        if not self.pixel_coordinates:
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
        self.messages[1]["content"] = task
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"<observation>\n{await self.tabs.describe_for_executor()}\n",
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
        action_text = ActionText()
        pending: dict[int, ToolCall] = {}
        calls_finished = False
        async with (
            screen_upload(self.emit),
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=self.request(body),
                headers=executor_headers(self.key_variable),
            ) as reply,
        ):
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                payload = sse_payload(raw)
                if not payload:
                    continue
                elif payload == "[DONE]":
                    break
                else:
                    data = json.loads(payload)
                if data.get("error"):
                    raise ValueError("Model returned an error in the tool call stream")
                else:
                    self.usage = data.get("usage") or self.usage
                    choices = data.get("choices", [])
                if calls_finished or not choices or choices[0].get("index", 0) != 0:
                    continue
                else:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    self.thinking += delta.get("reasoning_content") or ""
                if not yielded and (pending or delta.get("tool_calls")):
                    for fragment in delta.get("tool_calls") or []:
                        part = ToolCallDelta.model_validate(fragment)
                        part.merge_into(pending)
                    finish = choice.get("finish_reason")
                    if finish and finish not in ("stop", "tool_calls"):
                        raise ValueError("Incomplete tool call stream")
                    else:
                        calls_finished = bool(finish)
                        continue
                else:
                    content += action_text.feed(delta.get("content") or "")
                calls = TOOL_CALL.findall(content.split("</think>")[-1])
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
                    raise ValueError("Tool call stream ended without a finish marker")
        if pending:
            indices = sorted(pending)[:CALLS_PER_STEP]
            batch = [pending[i] for i in indices]
            identifiers = {call.id for call in batch}
            if indices != list(range(len(indices))):
                raise ValueError("Missing tool call index")
            elif "" in identifiers or len(identifiers) != len(batch):
                raise ValueError("Missing or duplicate tool call ID")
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
    ):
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
        pending, yielded, done, leaked = "", 0, None, False
        action_text = ActionText()
        # A type or append line and the lines of its text after it, until the next command.
        held: list[str] = []
        question: list[str] = []
        fenced = False
        kimi_state: Literal["none", "open", "closed"] = "none"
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
            async with aclosing(self.deltas(client, image, text)) as deltas:
                async for delta in deltas:
                    pending += action_text.feed(delta)
                    while True:
                        if kimi_state == "open":
                            if KIMI_TOOLS_CLOSE in pending:
                                kimi_state = "closed"
                                continue
                            else:
                                break
                        elif kimi_state == "closed":
                            close_end = pending.find(KIMI_TOOLS_CLOSE) + len(
                                KIMI_TOOLS_CLOSE
                            )
                            think_index = (
                                pending.find("</think>", close_end)
                                if not self.reasoning
                                else -1
                            )
                            if think_index == -1:
                                break
                            elif yielded or done is not None:
                                leaked = True
                                pending = pending[:think_index]
                                break
                            else:
                                kimi_state = "none"
                                pending = pending[think_index + len("</think>") :]
                                continue
                        else:
                            pass
                        think_index = (
                            pending.find("</think>") if not self.reasoning else -1
                        )
                        newline_index = (
                            pending.find("\n")
                            if done is None
                            and (held or question or yielded < MAX_LINES)
                            else -1
                        )
                        kimi_index = (
                            pending.find(KIMI_TOOLS_PREFIX)
                            if done is None and not held and not question
                            else -1
                        )
                        if (
                            kimi_index != -1
                            and (newline_index == -1 or kimi_index < newline_index)
                            and (think_index == -1 or kimi_index < think_index)
                            and not is_command(pending[:kimi_index] + KIMI_TOOLS_PREFIX)
                        ):
                            pending = pending[kimi_index:]
                            kimi_state = "open"
                            continue
                        elif think_index != -1 and (
                            newline_index == -1 or think_index < newline_index
                        ):
                            # Note (Jiaxin Deng): with thinking off, Qwen sometimes writes this after its action and then a done for
                            # unfinished work. As a stop string it would also end a model that thinks before it acts.
                            before = pending[:think_index]
                            after = pending[think_index + len("</think>") :]
                            leaked = bool(yielded or done) or any(
                                map(is_command, before.splitlines())
                            )
                            pending = before if leaked else after
                            if leaked:
                                break
                            else:
                                continue
                        elif newline_index == -1:
                            break
                        else:
                            pass
                        line, _, pending = pending.partition("\n")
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
                            yield self.read_text(held)
                            held = []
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
                            yield action, call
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
        except (httpx.HTTPError, anthropic.APIError):
            # A reply cut off after its done line still has that answer.
            if done is None:
                raise
        if kimi_state != "none":
            if not yielded:
                for action, call in self.read_kimi_actions(pending):
                    yield action, call
            else:
                pass
            return
        else:
            pass
        if question:
            if not is_command(pending, in_text=True) and not pending.strip().startswith(
                "```"
            ):
                question.append(pending)
            else:
                pass
            message = "\n".join(question).rstrip()
            yield self.read_action(message), message.strip()
            return
        if held:
            if not is_command(pending, in_text=True):
                held.append(pending)
                pending = ""
            yield self.read_text(held)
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
        elif is_command(pending) and yielded < MAX_LINES:
            yield self.read_line(pending)

    async def ask_for_action(
        self,
        client: httpx.AsyncClient,
        task: str,
        history: list[str],
        outcome: str,
        shot: bytes,
        review: ClickReview | None = None,
    ):
        """ask_model, asked once more when the reply has no action."""
        # Note (Jiaxin Deng): at temperature 0 the same request likely gets the same empty reply, so the second one
        # adds a note. It is not in the history, so later steps never see it.
        for note in ("", NO_ACTION_NOTE):
            answered = False
            reply = self.ask_model(client, task, history, outcome, shot, review, note)
            async with aclosing(reply) as stream:
                async for action, call in stream:
                    answered = True
                    yield action, call
            if answered or self.stopped.is_set():
                return

    async def offers(self, task: str) -> tuple[str, str]:
        """The help on draw and on holding the mouse button, each only where the page or the request calls for it."""
        if DESKTOP:
            return "", ""
        try:
            offered = str(
                await asyncio.wait_for(
                    self.page.evaluate(OFFERS_JS, HOLD_WORDS), timeout=0.5
                )
            )
        except (PlaywrightError, asyncio.TimeoutError, IndexError):
            # An IndexError is the warm-up, which has no page yet.
            return "", ""
        holds = "hold" in offered or re.search(HOLD_WORDS, task, re.IGNORECASE)
        return (
            DRAW_LINE_HELP if "draw" in offered else "",
            MOUSE_HOLD_HELP if holds else "",
        )

    async def step_text(self, task: str, history: list[str]) -> str:
        controls = "".join(
            f"#{number} {entry['role']} {entry['name']}{entry.get('state', '')}\n"
            for number, entry in enumerate(self.table, 1)
        )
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
        self.draw_help, self.hold_help = await self.offers(task)
        # With the SKIPPED line of a save still in sight after the save was done, the model saved and typed again.
        shown = [line for line in history[:-1] if not line.startswith("SKIPPED")]
        shown += history[-1:]
        return (
            f"{REQUEST}{self.clarified_task(task)}\n{await self.tabs.describe_for_executor()}\n{controls and 'Controls:' + chr(10) + controls}"
            f"{'Notes:' + chr(10) + (notes or 'none' + chr(10)) if NOTES else ''}Actions already done for what the user now says:\n"
            + ("\n".join(shown[-12:]) or "none")
        )

    async def step_request(self, task: str, history: list[str], shot: bytes) -> dict:
        """The body a line-style step sends; prefill and claim use it, so they follow any change of layout."""
        text = await self.step_text(task, history)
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
        if self.model.startswith("claude-"):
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
            if self.model.startswith("claude-sonnet"):
                params.update(
                    thinking={"type": "between_tools"}, output_config={"effort": "low"}
                )
            elif self.model.startswith("claude-haiku"):
                params["thinking"] = {"type": "disabled"}
            else:
                params.update(max_tokens=4000, output_config={"effort": "low"})
            for attempt in range(3):
                started = False
                try:
                    async with (
                        screen_upload(self.emit),
                        self.claude.messages.stream(**params) as stream,
                    ):
                        async for delta in stream.text_stream:
                            started = True
                            yield delta
                        final = await stream.get_final_message()
                        self.cut_off = final.stop_reason == "max_tokens"
                    return
                except (anthropic.APIConnectionError, anthropic.InternalServerError):
                    # A dropped connection mid-reply cannot be resumed; one that dropped before any text is retried.
                    if started or attempt == 2:
                        raise
                    await asyncio.sleep(0.5)
        body = self.request(line_body(self.model, image, text, system, max_tokens))
        if self.prefill:
            draft = self.prefill.take(body)
            self.used_draft = bool(draft)
            for raw in draft:
                for content in self.read_chunk(raw):
                    yield content
            if draft:
                return
        async with (
            screen_upload(self.emit),
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=body,
                headers=executor_headers(self.key_variable),
            ) as reply,
        ):
            reply.raise_for_status()
            async for raw in reply.aiter_lines():
                for content in self.read_chunk(raw):
                    yield content

    async def drawing_path(
        self, client: httpx.AsyncClient, task: str, what: str
    ) -> str:
        """Asks for a drawing as an SVG path, on the screen as it is now; empty when the reply has no complete one."""
        image = data_url(await self.screenshot())
        text = f"Request: {self.clarified_task(task)}\nDraw: {what}"
        reply = ""
        async with aclosing(
            self.deltas(client, image, text, DRAW_PROMPT, max_tokens=1000)
        ) as deltas:
            async for delta in deltas:
                reply += delta
        if self.cut_off:
            return ""
        # Note (Jiaxin Deng): a server without a reasoning parser sends the thinking as text, with trial paths in it.
        answer = reply.split("</think>")[-1]
        return " ".join(SVG_PATH.findall(answer) or SVG_PATH.findall(reply))

    def read_chunk(self, raw: str) -> list[str]:
        payload = sse_payload(raw)
        if not payload.startswith("{"):
            return []
        else:
            data = json.loads(payload)
        if data.get("error"):
            raise ValueError("Model returned an error in the action stream")
        self.usage = data.get("usage") or self.usage
        choices = data.get("choices", [])
        if any(choice.get("finish_reason") == "length" for choice in choices):
            self.cut_off = True
        return [choice["delta"].get("content") or "" for choice in choices]

    def read_text(self, lines: list[str]) -> tuple[dict, str]:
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

    def read_kimi_actions(self, tools_text: str) -> list[tuple[dict, str]]:
        """Validate a closed Kimi tools block atomically; return nothing if any call is invalid."""
        lines = extract_kimi_action_lines(tools_text)
        if lines is None:
            return []
        else:
            parsed_actions: list[tuple[dict, str]] = []
        for line in lines:
            if not is_command(line):
                return []
            else:
                cleaned = line.strip().strip("`").strip()
                kind, _, rest = cleaned.partition(" ")
                if kind in ("type", "append"):
                    action, call = self.read_text([line])
                else:
                    action, call = self.read_line(line)
            if action["action"] == "unreadable":
                return []
            elif len(action) == 1 and rest.strip():
                return []
            elif kind not in (
                "done",
                "done.",
                "done。",
                "type_json",
                "append_json",
            ) and any(
                value == "" for field, value in action.items() if field != "element"
            ):
                return []
            else:
                parsed_actions.append((action, call))
        trimmed: list[tuple[dict, str]] = []
        for action, call in parsed_actions[:MAX_LINES]:
            trimmed.append((action, call))
            if action["action"] in ("done", "question"):
                break
            else:
                pass
        return trimmed

    def read_line(self, line: str) -> tuple[dict, str]:
        action = self.read_action(line)
        kind = line.strip().strip("`").strip().partition(" ")[0]
        if kind in ("type_json", "append_json"):
            if action["action"] != "unreadable":
                payload = (
                    json.dumps(action["text"], ensure_ascii=False)
                    .replace("\u2028", "\\u2028")
                    .replace("\u2029", "\\u2029")
                )
                return action, f"{kind} {payload}"
            else:
                return action, " ".join(line.split())
        else:
            return action, line.strip()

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
        else:
            pass
        return action
