"""Decides what an utterance means and starts it."""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import suppress
from copy import deepcopy

import anthropic
import httpx
from gateway.config import settings
from gateway.executor.browser import press_shortcut, released_on_cancel
from gateway.executor.checks import Unanswered
from gateway.executor.executor import IGNORED, Confirm, Emit, Executor
from gateway.executor.options import CLIENT, DESKTOP, MACOS
from gateway.executor.page_scripts import INNERMOST_JS
from gateway.executor.requests import executor_headers
from gateway.remote import client_result
from gateway.router import (
    ENGLISH_NEWLINE,
    ENGLISH_SELECT_ALL,
    ENGLISH_UNDO,
    KEYS,
    instant,
    route_request,
    shortcut_key,
)
from gateway.session.front import REQUEST_ID, valid_request_id
from gateway.session.memory import EventKind
from gateway.session.options import (
    EXECUTOR_MODEL,
    EXECUTOR_REASONING,
    EXECUTOR_URL,
    VISION_MODEL,
    VISION_REASONING,
    VISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import (
    DICTATION_OFF,
    QUESTION_FILLER,
    YES_WORDS,
    is_stop,
    match_dictation_start,
    needs_dictation_space,
)
from gateway.session.questions import question_replacement
from gateway.warmup import is_own_server
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

# note (Ivan Wang): Match the actual field and caret across pauses. Keep its value in the page.
DICTATION_CARET_JS = (
    f"()=>{{const field=({INNERMOST_JS})([]);"
    "if(!field?.matches('textarea,input:not([type]),input[type=text],input[type=search]'))return null;"
    "const start=field.selectionStart;"
    "if(start!==field.selectionEnd||start!==field.value.length)return null;"
    "return text=>{const end=start+text.length;"
    "return field.isConnected&&field.matches(':focus')&&field.selectionStart===end"
    "&&field.selectionEnd===end&&field.value.length===end&&field.value.endsWith(text)}}"
)
CONNECT_TIMEOUT_S = 5
# Start the first screenshot step while the router decides; it acts only if the route is "look".
SPECULATE = settings.speculate
# The words of Playwright and of the two desktop backends for a key they do not have.
UNKNOWN_KEY = re.compile(r"unknown (key|macos (shortcut|keys))", re.IGNORECASE)


def error_code(error: Exception) -> str:
    """What failed, for a client that shows its own words instead of the message."""
    if isinstance(error, (httpx.HTTPError, anthropic.APIError)):
        return "model"
    elif isinstance(error, PlaywrightError) and not UNKNOWN_KEY.search(str(error)):
        return "screen"
    else:
        return "internal"


class Routing:
    """The part of the gateway that turns words into a task, a key press or dictation."""

    def start_text(self, text: str, received: float, request_id: object = None) -> None:
        request_id = valid_request_id(request_id)
        self.cancel_pending = False
        self.hold()
        self.carried = self.pending_audio = b""
        self.close_screen()
        self.drop_speech()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        final = asyncio.Event()
        final.set()
        self.pending_text, self.pending_request = text, request_id
        self.pending = asyncio.create_task(
            self.handle_utterance(
                text,
                received,
                final,
                question_id=self.current_question_id(),
                request_id=request_id,
            )
        )
        if request_id is not None:
            # Note (Jiaxin Deng): a request cancelled before its first step never runs a finally of its own.
            self.pending.add_done_callback(
                lambda _: asyncio.create_task(
                    self.broadcast({"type": "ended", "request": request_id})
                )
            )

    def make_executor(
        self, vision: bool, emit: Emit, confirm: Confirm | None = None
    ) -> Executor:
        separate = vision and VISION_URL != EXECUTOR_URL

        async def owned_emit(event: dict) -> None:
            if event["type"] == "assistant_message":
                if executor.stopped.is_set() or not self.clients:
                    return
                await executor.may_act.wait()
                if (
                    self.executor is not executor
                    or executor.stopped.is_set()
                    or not self.clients
                    or self.task is None
                    or self.task.done()
                ):
                    return
            await emit(event)

        async def ask(question: str) -> str:
            return await self.ask_user(question, executor)

        executor = Executor(
            VISION_URL if vision else EXECUTOR_URL,
            VISION_MODEL if vision else EXECUTOR_MODEL,
            self.tabs,
            owned_emit,
            confirm or self.ask_confirm,
            ask=ask if confirm is None else None,
            http=self.http,
            key_variable="VISION_API_KEY" if separate else "EXECUTOR_API_KEY",
            reasoning=VISION_REASONING if vision else EXECUTOR_REASONING,
            screen=self.screen if vision else None,
        )
        return executor

    async def connect_early(self) -> None:
        """Opens the connections of the router and the first step while the user is still talking; listing the models costs no tokens."""
        separate = VISION_URL != EXECUTOR_URL
        servers = (
            (EXECUTOR_URL, EXECUTOR_MODEL, "EXECUTOR_API_KEY"),
            (
                VISION_URL,
                VISION_MODEL,
                "VISION_API_KEY" if separate else "EXECUTOR_API_KEY",
            ),
        )
        # note (Wilson Zheng): a server that is down fails the request itself, which reports it.
        await asyncio.gather(
            *(
                self.http.get(
                    f"{url}/models",
                    headers=executor_headers(key_variable),
                    timeout=CONNECT_TIMEOUT_S,
                )
                for url, model, key_variable in servers
                if not is_own_server(url) and not model.startswith("claude-")
            ),
            return_exceptions=True,
        )

    async def begin_task(
        self,
        text: str,
        since: float | None,
        *,
        vision: bool,
        executor: Executor | None = None,
        draft=None,
        click_count: tuple[int, int] | None = None,
    ) -> None:
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        self.cancel_question()
        if self.task and not self.task.done():
            await self.stop("superseded", since)
            if self.pending is not asyncio.current_task():
                raise asyncio.CancelledError
        if self.listen_ahead:
            self.listen_ahead.reset(keep=draft)
        self.task, self.task_text = asyncio.current_task(), text
        self.task_target = self.input_target, self.input_focus
        self.pending = None
        self.pending_text = None
        self.speech_end, self.last_action_t = since, None
        self.executor = executor or self.make_executor(vision, self.on_executor_event)
        self.executor.click_count = click_count
        if self.composing:
            self.executor.may_act.clear()
        else:
            self.executor.may_act.set()

    async def handle_utterance(
        self,
        utterance: str | bytes,
        since: float | None,
        final: asyncio.Event,
        carried_bytes: int = 0,
        *,
        question_id: int | None = None,
        request_id: str | None = None,
    ) -> None:
        REQUEST_ID.set(request_id)
        try:
            if CLIENT and not self.tabs.page.ready:
                raise PlaywrightError("The connected client does not answer calls")
            if isinstance(utterance, bytes):
                await self.broadcast({"type": "phase", "phase": "recognizing"})
            if carried_bytes:
                text = await self.transcribe_carried(utterance, carried_bytes)
            elif isinstance(utterance, bytes):
                text = await self.transcribe(utterance)
            else:
                text = utterance
            if text and self.pending is asyncio.current_task():
                await self.route_utterance(
                    text,
                    since,
                    final,
                    question_id=question_id,
                    spoken=isinstance(utterance, bytes),
                )
            elif self.pending is asyncio.current_task():
                await final.wait()
                await self.broadcast(
                    {"type": "ignored", "text": "", "reason": "no_speech"}
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(utterance, str) and asyncio.current_task() not in (
                self.pending,
                self.task,
            ):
                return
            # Note (Sh-Gao): a discarded partial will never get a final signal, even if its transport raises during cancellation.
            if not final.is_set():
                if self.pending is not asyncio.current_task():
                    return
                await final.wait()
            await self.broadcast(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "code": error_code(exc),
                    "terminal": (
                        self.task is asyncio.current_task()
                        or self.task is None
                        or self.task.done()
                    ),
                }
            )
        finally:
            if self.pending is asyncio.current_task() and final.is_set():
                self.pending = None
                self.pending_text = None
                self.release()

    async def commit_transcript(self, text: str, partial: bool) -> None:
        if partial:
            await self.broadcast({"type": "user_text", "text": text, "partial": False})

    async def route_utterance(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        question_id: int | None = None,
        spoken: bool = False,
    ) -> None:
        stopping = is_stop(text)
        partial = not final.is_set() and not stopping
        await self.broadcast({"type": "user_text", "text": text, "partial": partial})
        if stopping:
            # Stopping early is the safe direction, so it does not wait for the end of the utterance.
            await self.stop("voice", since)
            return
        if self.pending_confirm and not self.pending_confirm.done():
            if question_id is not None:
                return
            pending = self.pending_confirm
            await final.wait()
            if pending.done() or pending is not self.pending_confirm:
                return
            await self.commit_transcript(text, partial)
            if pending.done() or pending is not self.pending_confirm:
                return
            if REQUEST_ID.get() is None:
                # Note (Jiaxin Deng): routing an unclear reply such as "不可以" as a new request could submit anyway, so
                # anything but a plain yes only declines.
                pending.set_result(bool(YES_WORDS.fullmatch(text)))
                return
            # Note (Jiaxin Deng): a client that names its requests answers with confirm. The open action may belong to
            # another client, so its words only decline and then run as a request.
            pending.set_result(False)
        if question_id is not None or self.pending_question is not None:
            pending = self.pending_question
            if pending is None or not self.owns_question(question_id, pending):
                return
            await final.wait()
            if not self.owns_question(question_id, pending):
                return
            await self.commit_transcript(text, partial)
            if not self.owns_question(question_id, pending):
                return
            if QUESTION_FILLER.fullmatch(text):
                await self.broadcast(
                    {"type": "ignored", "text": text, "reason": "filler"}
                )
                return
            replacement = question_replacement(text)
            if replacement is None:
                await self.answer_question(question_id, text, publish_text=False)
                return
            elif self.question_replying is pending:
                return
            else:
                text = replacement
            owner = self.executor
            # Note (Jinyan): only an explicit replacement leaves the suspended task; ordinary answers need no router.
            await self.stop("superseded" if text else "voice", since)
            if (
                not text
                or self.pending is not asyncio.current_task()
                or self.executor is not owner
                or self.task is not None
                or self.question_id != question_id
                or self.pending_confirm is not None
                or not self.clients
                or self.desktop_ending
            ):
                return
            partial = False
        if not await self.dictate(text, since, final, partial=partial, spoken=spoken):
            await self.broadcast({"type": "phase", "phase": "routing"})
            started = time.perf_counter()
            page = self.tabs.page
            self.request_target = self.input_target if DESKTOP else (page, page.url)
            is_same_window = self.is_typed_window()
            executor = run = None
            # Note (Jiaxin Deng): a request spoken mid-task would be planned on the old task's screen; m_correction_en
            # failed 3/7 that way.
            if (
                SPECULATE
                and not CLIENT
                and instant(text) is None
                and not (self.task and not self.task.done())
            ):
                # Note (Jiaxin Deng): the speculative run may act only after begin_task, and its events wait for
                # adoption too, so a discarded run leaves no trace in the memory or the client.
                adopted = asyncio.Event()

                async def emit(event: dict) -> None:
                    # The screenshot of a run that is discarded later has been sent all the same.
                    if event["type"] != "screen_upload":
                        await adopted.wait()
                    await self.on_executor_event(event)

                executor = self.make_executor(True, emit)
                # Read first: if the front window cannot be read, no run has been started that nothing would end.
                planned_on = self.tabs.page.foreground() if DESKTOP else None
                if self.listen_ahead:
                    executor.drafted = asyncio.get_running_loop().create_future()
                run = asyncio.create_task(executor.run(self.look_task(text)))
            try:
                routing = route_request(
                    self.http,
                    EXECUTOR_URL,
                    EXECUTOR_MODEL,
                    text,
                    self.memory.recent_lines(),
                    await self.tabs.describe(),
                    VOCABULARY,
                    EXECUTOR_REASONING,
                    is_same_window,
                )
                draft = None
                if self.listen_ahead:
                    draft, route = await self.listen_ahead.route(text, routing)
                else:
                    route = await routing
                # A late reply after cancellation must not wait for a discarded utterance.
                if self.pending is not asyncio.current_task():
                    return
                route_ms = (time.perf_counter() - started) * 1000
                self.record("route_ms", route_ms)
                # Nothing takes effect on a partial utterance: the user may still be talking.
                await final.wait()
                if self.pending is not asyncio.current_task():
                    return
                await self.commit_transcript(text, partial)
                if self.pending is not asyncio.current_task():
                    return
                if route["action"] == "ignore":
                    self.pending_text = None
                    await self.broadcast({"type": "ignored", "text": text})
                    return
                look = route["action"] == "look"
                # A step planned on a window that is no longer in front would be cancelled; plan again instead.
                if run and DESKTOP and self.tabs.page.foreground() != planned_on:
                    executor.stopped.set()
                    run.cancel()
                    await asyncio.gather(run, return_exceptions=True)
                    executor = run = None
                await self.begin_task(
                    text,
                    since,
                    vision=look,
                    executor=executor if look else None,
                    draft=draft,
                    click_count=route.get("click_count") if look else None,
                )
                if not run or draft is not None:
                    task = self.look_task(text)
                # note (XinhhD): The instruction must be visible to corrections, but recording it can evict older requests.
                previous_memory = deepcopy(self.memory) if look else None
                self.memory.record(EventKind.INSTRUCTION, text)
                request_number = self.memory.request_number
                if route["action"] == "type_text":
                    self.typed_target = self.request_target
                else:
                    pass
                await self.broadcast(
                    {"type": "task", "text": text, "route": route["action"]}
                )
                if look:
                    await self.broadcast({"type": "phase", "phase": "observing"})
                    if draft is not None:
                        note = await self.listen_ahead.perform(
                            self.executor, draft, settle=not run
                        )
                        task += note
                    if run:
                        adopted.set()
                        if executor.drafted:
                            executor.drafted.set_result(
                                draft.action if draft and draft.used else None
                            )
                    try:
                        outcome = await (run or self.executor.run(task))
                    except (httpx.HTTPError, anthropic.APIError, ValueError):
                        if not (run and draft and draft.used) or executor.metrics:
                            raise
                        # Note (Jiaxin Deng): the speculative request failed after the draft had acted, so the rest
                        # of the request is planned again instead of being lost.
                        executor.drafted = executor.prefill = None
                        executor.messages.clear()
                        await executor.settle("", [], None, None)
                        outcome = await executor.run(task)
                    if outcome is IGNORED:
                        if (
                            self.task is asyncio.current_task()
                            and previous_memory is not None
                            and self.memory.request_number == request_number
                            and (draft is None or not draft.used)
                        ):
                            self.memory = previous_memory
                        else:
                            pass
                        await self.broadcast(
                            {"type": "ignored", "text": text, "terminal": True}
                        )
                else:
                    await self.fast(route, route_ms)
            finally:
                if run:
                    if not run.done():
                        executor.stopped.set()
                        run.cancel()
                    await asyncio.gather(run, return_exceptions=True)

    def look_task(self, text: str) -> str:
        # note (XinhhD): A memory entry can span several lines, including quoted speakers in an answer.
        entries = self.memory.lines()
        self.record("context_characters", len("\n".join(entries)))
        names = [name.strip() for name in VOCABULARY.split(",") if name.strip()]
        # The session also holds what the executor typed, and a name it got wrong must not count as heard.
        said = [entry for entry in entries if entry.startswith("User")]
        heard = [name for name in names if name in "\n".join([*said, text])]
        examples = VOCABULARY
        if heard:
            # Note (Jiaxin Deng): with only the list, Qwen typed SGLang for every SGLive that was heard right (30/30).
            others = [name for name in names if name not in heard]
            examples = f"{', '.join(heard + others)}; already spelled right: {', '.join(heard)}"
        return f'{self.look_head()}{text}"\n(Speech transcript; fix misheard names, for example {examples}. {self.revision_note(entries)})'

    def look_head(self) -> str:
        """The part of look_task that is known before the user has said anything."""
        return f'Session so far:\n{self.session_text()}\nThe user now says: "'

    def session_text(self) -> str:
        return "\n".join(self.memory.lines()) or "(nothing yet)"

    @staticmethod
    def revision_note(entries: list[str]) -> str:
        # Note (Jiaxin Deng): a first request keeps main's wording; with the new one Qwen clicked a dropdown's option
        # instead of selecting it (s_track 0/3, from 3/3).
        if not entries:
            return "If the new words revise or continue an earlier request, carry on from the current state of the screen."
        # Note (Jiaxin Deng): stopped before its first search ran, the request was still dropped to "search vLLM" (0/6 with
        # LISTEN_AHEAD) until the note named the request it revises.
        earlier = [entry for entry in entries if entry.startswith('User: "')]
        request = (
            f"an earlier request ({earlier[-1][6:]})"
            if earlier
            else "an earlier request"
        )
        return (
            f"If the new words revise {request}, do the revised request: keep every part of it the new words "
            "do not change. If they continue one, carry on. Either way start from the current state of the screen."
        )

    async def clear_dictation_caret(self) -> None:
        previous, self.dictation_caret = self.dictation_caret, None
        if previous:
            with suppress(PlaywrightError):
                await previous[1].dispose()
        else:
            pass

    async def type_spoken(self, page: Page, text: str) -> str:
        """Join only consecutive speech in the same browser field at the expected insertion point."""
        previous, self.dictation_caret = self.dictation_caret, None
        caret = None
        try:
            # note (Ivan Wang): A page can move focus during typing. Remember the field before the first key.
            with suppress(PlaywrightError):
                caret = await self.executor.answered(
                    page.evaluate_handle(DICTATION_CARET_JS)
                )
                if previous:
                    last_page, check, last = previous
                    if (
                        last_page is page
                        and needs_dictation_space(last, text)
                        and await self.executor.answered(
                            check.evaluate("(check,last)=>check?.(last)", last)
                        )
                    ):
                        text = " " + text
                    else:
                        pass
                else:
                    pass
            await page.keyboard.type(text)
            if caret and self.dictating:
                self.dictation_caret = page, caret, text
                caret = None
            else:
                pass
            return text
        finally:
            for handle in (caret, previous[1] if previous else None):
                if handle:
                    with suppress(PlaywrightError):
                        await handle.dispose()
                else:
                    pass

    async def dictate(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        partial: bool = False,
        spoken: bool = False,
    ) -> bool:
        """Handles an utterance that starts, continues or ends dictation mode; False when it is none of these."""
        # Note (Jiaxin Deng): each task of the client begins with the phrase, also while the mode is still on.
        entering = match_dictation_start(text) if CLIENT or not self.dictating else None
        if not self.dictating and not entering:
            return False
        await final.wait()
        await self.commit_transcript(text, partial)
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        if entering:
            await self.begin_task(text, since, vision=False)
            self.dictating = True
            text = text[entering.start(1) : entering.end(1)]
        leaving = DICTATION_OFF.search(text.replace("\u00a0", " "))
        text = (text[: leaving.start()] if leaving else text).strip()
        if entering:
            await self.broadcast(
                {"type": "dictation", "on": True, "typing": bool(text)}
            )
        try:
            if not text:
                return True
            elif not entering:
                await self.begin_task(text, since, vision=False)
            else:
                pass
            # The few editing words that stay commands inside the mode; everything else is text.
            phrase = text.strip().rstrip("。.!！ ")
            editing_key: str | None
            if phrase in ("撤销", "撤销一下") or ENGLISH_UNDO.match(phrase):
                editing_key = shortcut_key("z")
            elif phrase == "全选" or ENGLISH_SELECT_ALL.match(phrase):
                editing_key = shortcut_key("a")
            elif ENGLISH_NEWLINE.match(phrase):
                editing_key = "Enter"
            else:
                editing_key = KEYS.get(phrase)
            self.memory.record(
                (
                    EventKind.INSTRUCTION
                    if editing_key and editing_key != "Enter"
                    else EventKind.DICTATION
                ),
                text,
            )
            if editing_key:
                await self.clear_dictation_caret()
                await self.fast({"action": "press_key", "key": editing_key}, 0.0)
            elif spoken and not DESKTOP:
                await self.fast({"action": "type_text", "text": text}, 0.0, spoken=True)
            else:
                await self.clear_dictation_caret()
                await self.fast({"action": "type_text", "text": text}, 0.0)
        finally:
            if leaving and self.dictating:
                self.dictating, self.typed_target = False, None
                await self.clear_dictation_caret()
                await self.broadcast({"type": "dictation", "on": False})
            else:
                pass
        return True

    def is_typed_window(self) -> bool:
        """Whether this request is about the window or web page that the last dictated sentence was typed into."""
        typed, current = self.typed_target, self.request_target
        if MACOS and typed:
            # Every input changes the rest of a macOS target.
            return (typed.pid, typed.window) == (current.pid, current.window)
        else:
            # The window is unknown when a client types the words.
            return typed is not None and typed == current

    async def fast(
        self, action: dict, route_ms: float, *, spoken: bool = False
    ) -> None:
        """A request the router resolved by itself: one deterministic action, no screenshot loop."""
        page, kind = self.tabs.page, action["action"]
        target, focus = self.task_target
        self.fast_action_id += 1
        action_details = {
            "action_id": self.fast_action_id,
            "step": 0,
            "px": None,
            "action": action.copy(),
        }
        await self.on_executor_event({"type": "action_started", **action_details})
        if MACOS and focus is None and await page.page_ready(target):
            # The browser had no focus to read when the user began to speak. Input since then changes the target.
            focus = page.focus(target)
        if not await self.executor.allowed(action, target, focus):
            return
        started = time.perf_counter()
        result = {"status": "succeeded"}
        try:
            if CLIENT:
                outcome, message = await self.act_on_client(action)
                if outcome == "declined":
                    await self.on_executor_event({"type": "declined", "action": action})
                    return
                elif outcome in ("stopped", "user_input"):
                    return
                elif outcome == "unchanged":
                    result = {"status": "uncertain", "message": message}
                elif outcome == "unsure":
                    raise Unanswered(message)
                elif outcome != "done":
                    raise PlaywrightError(message)
            elif MACOS:
                if self.executor.stopped.is_set() or not self.executor.may_act.is_set():
                    return
                await page.act(
                    target,
                    action,
                    may_act=self.executor.may_act,
                    stopped=self.executor.stopped,
                    expected_hits=self.executor.approved_desktop_hits,
                    expected_text_focus=self.executor.approved_desktop_text_focus,
                )
            elif spoken:
                action["text"] = await self.type_spoken(page, action["text"])
            elif kind == "type_text":
                await page.keyboard.type(action["text"])
            elif kind == "press_key":
                async with released_on_cancel(page):
                    await press_shortcut(page, action["key"])
            elif kind == "open_app":
                await page.open_app(action["name"])
            elif kind == "switch_tab":
                if not 1 <= action["index"] <= len(self.tabs.pages):
                    raise ValueError(
                        f"no tab {action['index']}; {await self.tabs.describe()}"
                    )
                self.tabs.select(action["index"] - 1)
                await self.tabs.page.bring_to_front()
            else:
                raise ValueError(f"unknown route {kind}")
        except Exception as exc:
            # Report the attempt without changing the latency sample count or error handling.
            await self.broadcast(
                {
                    "type": "action",
                    **action_details,
                    "action": action,
                    "t": time.time(),
                    "model_ms": route_ms,
                    "exec_ms": (time.perf_counter() - started) * 1000,
                    "prompt_tokens": None,
                    "status": (
                        "uncertain"
                        if CLIENT and isinstance(exc, Unanswered)
                        else "failed"
                    ),
                    "message": str(exc)[:200],
                    "summary": self.summary(),
                }
            )
            raise
        await self.on_executor_event(
            {
                "type": "action",
                **action_details,
                "action": action,
                "t": time.time(),
                "model_ms": route_ms,
                "exec_ms": (time.perf_counter() - started) * 1000,
                "prompt_tokens": None,
                **result,
            }
        )
        # Fast actions already record their result in memory as an action.
        await self.broadcast(
            {
                "type": "done",
                "status": "completed",
                "answer": "",
                "dictation": self.dictating,
            }
        )

    async def act_on_client(self, action: dict) -> tuple[str, str]:
        outcome, message = client_result(await self.tabs.page.act(action))
        if outcome == "user_spoke" and await self.executor.allowed(action, None):
            # Note (Jiaxin Deng): nothing was done and nothing was planned from the screen, so once more is safe.
            outcome, message = client_result(await self.tabs.page.act(action))
        return outcome, message
