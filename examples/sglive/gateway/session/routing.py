"""Decides what an utterance means and starts it."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable
from copy import deepcopy
from dataclasses import dataclass, field

import anthropic
import httpx
import numpy as np
from gateway.bar.state import BarProcess, join_sentences
from gateway.config import settings
from gateway.executor.browser import (
    TIME_FIELD_FORMS,
    TextTooLong,
    fill_time_field,
    press_shortcut,
    released_on_cancel,
)
from gateway.executor.checks import SpeechChanged, SpeechCheck, Unanswered
from gateway.executor.executor import IGNORED, Confirm, Emit, Executor, Ignored
from gateway.executor.options import CLIENT, DESKTOP, MACOS, STYLE, VOICE_STOPS
from gateway.executor.requests import (
    executor_headers,
    model_call,
    request_options_kwargs,
    start_turn,
)
from gateway.executor.task_speech import TaskSpeech
from gateway.executor.tick_executor import TickExecutor
from gateway.model_profiles import model_profile
from gateway.remote import client_result
from gateway.router import (
    DIRECT_QUESTION,
    ENGLISH_NEWLINE,
    ENGLISH_SELECT_ALL,
    ENGLISH_UNDO,
    KEYS,
    PENDING,
    answer_side_question,
    answer_when_spoken_to,
    first_decided,
    instant,
    is_dictating,
    is_separate_request,
    judge_for_task,
    route_request,
    shortcut_key,
)
from gateway.session.failures import (
    error_code,
    failure_log_line,
    failure_sentence,
    may_pass,
    paused_sentence,
    paused_task_instruction,
)
from gateway.session.first_step import FirstStep
from gateway.session.first_words import FirstWords, record_transcript
from gateway.session.front import CONVERSATION_GENERATION, REQUEST_ID, valid_request_id
from gateway.session.listen_ahead import ListenAhead, norm
from gateway.session.memory import EventKind, SessionMemory, action_words
from gateway.session.options import (
    ASR_URL,
    DECISION_MODEL,
    DECISION_REASONING,
    DECISION_REQUEST_OPTIONS,
    DECISION_URL,
    EXECUTOR_MODEL,
    EXECUTOR_REASONING,
    EXECUTOR_URL,
    VISION_MODEL,
    VISION_REASONING,
    VISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import (
    APPROVES_ALL,
    CALLED_FIRST,
    DICTATION_MENTION,
    DICTATION_OFF,
    MIC_CHECK,
    QUESTION_FILLER,
    RESUME_PREVIOUS_TASK,
    YES_WORDS,
    ends_task,
    in_simplified,
    is_called_first,
    is_stop,
    match_dictation_start,
    names_sglive,
    resume_answer,
    split_last_sentence,
    without_stop,
)
from gateway.session.progress import CurrentProgress, TaskProgress
from gateway.session.questions import question_replacement
from gateway.session.speaker import VOICE
from gateway.session.speech import HEARD_LIMIT_S, VAD_EARLY_S, Heard, TaskChange
from gateway.session.tts import CJK_CHARACTER, EventBroadcaster
from gateway.warmup import is_own_server
from playwright.async_api import Error as PlaywrightError

logger = logging.getLogger(__name__)
# What the router is told that the task waits for, where the words of the question are not kept.
CONFIRM_ASKED = "May I do this step? It cannot be undone."
ASKED = "a question about the task"

CONNECT_TIMEOUT_S = 5
TYPED_STOP_WAIT_SECONDS = 2
# After this long, words said in dictation mode are typed without the router's answer.
DICTATION_ROUTE_TIMEOUT_S = 3
# A request that is not polished by then is done as it was heard.
POLISH_TIMEOUT_S = 5
# The page chooses its title, and a very long one would slow every routing call.
MAX_TITLE_LENGTH = 200
# A yes long after the question was probably said to somebody else.
OFFER_S = 60
# Words that begin within this time after the verdict on ignored talk are read as going on from it.
TALK_BEFORE_S = 5.0
# How long a task that an internal error broke off waits before each time it goes on.
TASK_RETRY_PAUSES_S = (0.5, 2)
# Start the first screenshot step while the router decides; it acts only if the route is "look".
SPECULATE = settings.speculate and STYLE != "tick"
POLISH = settings.polish_requests
# The executor's events that only a reply of its model brings; warm-up shows the start of an action too.
REPLY_EVENTS = ("action", "declined", "assistant_message", "done")


# In tick style the policy types, presses keys and opens things itself, so a router's answer counts only if it says that words during a task are no request, or one that waits until the task is over.
NO_REQUEST = ("ignore", "stop", "progress", "other", "resume")
# The reasons of a stop by the user: a word, a Stop button, or Escape.
USER_STOPS = ("voice", "button", "bar", "key")


@dataclass(frozen=True)
class WaitingRequest:
    text: str
    from_text: bool
    said: float = field(default_factory=time.monotonic, compare=False)


def editing_key(text: str) -> str | None:
    """The key for one of the few editing words that stay commands in dictation mode."""
    phrase = in_simplified(text.strip().rstrip("。.!！ "))
    if phrase in ("撤销", "撤销一下") or ENGLISH_UNDO.match(phrase):
        return shortcut_key("z")
    elif phrase == "全选" or ENGLISH_SELECT_ALL.match(phrase):
        return shortcut_key("a")
    elif ENGLISH_NEWLINE.match(phrase):
        return "Enter"
    else:
        return KEYS.get(phrase)


async def known_route(action: str) -> dict[str, str]:
    """A route that needs no router."""
    return {"action": action}


def agreed(verdicts: list[str | None]) -> str | None:
    """What the joined reading of a part that goes on and the reading of its new words decide together, if they do."""
    joined, new = verdicts
    if new == "stop":
        return "stop"
    elif PENDING in verdicts or None in verdicts:
        return None
    elif joined == new:
        return joined
    elif {joined, new} == {"stop", "change"}:
        return "stop"
    elif new == "change" or "unsure" in verdicts:
        return "unsure"
    else:
        return "ignore"


class Routing:
    """The part of the gateway that turns words into a task, a key press or dictation."""

    broadcast: EventBroadcaster
    listen_ahead: ListenAhead | None
    first_words: FirstWords
    speech: list[bytes]
    pending_audio: bytes
    pending: asyncio.Task | None
    checking_stop: bool
    pending_asr: asyncio.Task[None] | None
    pending_text: str | None
    utterance_final: asyncio.Event | None
    bar: BarProcess | None
    bar_progress: TaskProgress | None
    held_progress: TaskProgress | None
    task_progress: TaskProgress | None
    reported: asyncio.Task | None
    finding_requests: set[asyncio.Task]
    keeping: asyncio.Task[None] | None
    current_progress: CurrentProgress
    track_progress: bool
    conversation_generation: int

    def is_same_conversation(self) -> bool:
        generation = CONVERSATION_GENERATION.get()
        return generation is None or generation == self.conversation_generation

    def start_text(
        self,
        text: str,
        received: float,
        request_id: object = None,
        *,
        answer_only: bool = False,
    ) -> None:
        request_id = valid_request_id(request_id)
        keep_transcript = (
            not answer_only
            and request_id is None
            and self.checking_stop
            and self.pending is not None
            and self.current_progress() is not None
            and not is_stop(text)
        )
        self.cancel_pending = False
        self.hold(keep_transcript=keep_transcript, source="text")
        self.speech_offer = self.offer
        self.held_progress = self.bar_progress or self.held_progress
        self.pending_audio = b""
        self.drop_heard()
        self.close_screen()
        if self.speech and self.bar is not None:
            # Note (Zihao Wang): typing cuts off the utterance before silence can tell the bar it ended.
            self.bar.send({"type": "speech_stopped"})
        else:
            pass
        self.drop_speech()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        self.pending_text, self.pending_request = text, request_id
        if keep_transcript:
            # Note (Zihao Wang): check the pending transcript for a spoken stop before routing the typed replacement.
            assert self.utterance_final is not None and self.pending is not None
            self.pending_text_received = received
            self.utterance_final.set()
            asyncio.get_running_loop().call_later(
                TYPED_STOP_WAIT_SECONDS, self.expire_stop_check, self.pending
            )
            return
        else:
            pass
        final = asyncio.Event()
        final.set()
        self.pending = asyncio.create_task(
            self.handle_utterance(
                text,
                received,
                final,
                question_id=self.current_question_id(),
                request_id=request_id,
                answer_only=answer_only,
                conversation_generation=self.conversation_generation,
            )
        )
        if request_id is not None:
            # Note (Jiaxin Deng): a request cancelled before its first step never runs a finally of its own.
            self.pending.add_done_callback(
                lambda _: asyncio.create_task(
                    self.broadcast({"type": "ended", "request": request_id})
                )
            )

    def expire_stop_check(self, pending: asyncio.Task[None]) -> None:
        if (
            self.pending is not pending
            or self.pending_asr is not pending
            or not self.checking_stop
            or self.pending_text is None
        ):
            return
        else:
            # Note (Zihao Wang): starting the input over would capture a different window or a new confirmation.
            self.checking_stop = False
            self.pending_asr = None
            pending.cancel()
            assert self.utterance_final is not None
            self.pending = asyncio.create_task(
                self.handle_utterance(
                    self.pending_text,
                    self.pending_text_received,
                    self.utterance_final,
                    conversation_generation=self.conversation_generation,
                )
            )

    def clear_consumed_speech(self) -> None:
        self.consumed_speech_reason = None

    def mark_speech_consumed(self, reason: str) -> None:
        self.consumed_speech_reason = reason

    def start_delegated_task(
        self, call_id: str, task_text: str, received: float
    ) -> None:
        if self.dictating:
            asyncio.create_task(
                self.send_delegate_output(
                    call_id, "Dictation mode is active; ignored delegated task."
                )
            )
            return
        if self.speech and self.silence_s > 0.0:
            speech_end: float | None = received - self.silence_s
        else:
            speech_end = self.last_speech_end
        self.last_speech_end = None
        # Let an in-flight local speech transcription (or buffered speech before ASR starts)
        # finish checking for a spoken stop, confirmation answer, or whether new audio has words
        # (vs. a cough/noise after a consumed utterance) before starting a delegated task.
        pending_stop_check = (
            self.pending
            if (
                self.pending is not None
                and not self.pending.done()
                and bool(self.pending_audio)
                and self.pending_text is None
            )
            else None
        )
        has_active_local_target = (
            bool(self.task and not self.task.done())
            or bool(self.pending_confirm and not self.pending_confirm.done())
            or self.pending_question is not None
            or self.consumed_speech_reason is not None
        )
        wait_for_speech = pending_stop_check is not None or (
            bool(self.speech) and has_active_local_target
        )
        stop_gen = self.stop_generation
        if wait_for_speech:
            if self.deferred_delegate is not None and not self.deferred_delegate.done():
                self.deferred_delegate.cancel()
            self.deferred_delegate = asyncio.create_task(
                self.run_delegated_task(
                    call_id,
                    task_text,
                    received,
                    speech_end,
                    pending_stop_check=pending_stop_check,
                    wait_for_speech=True,
                    stop_gen=stop_gen,
                )
            )
            return
        if self.consumed_speech_reason is not None:
            asyncio.create_task(
                self.send_delegate_output(call_id, self.consumed_speech_reason)
            )
            return
        self.cancel_pending = False
        self.hold()
        self.pending_audio = b""
        self.drop_heard()
        self.close_screen()
        self.drop_speech()
        self.preroll.clear()
        self.silence_s = 0.0
        if self.listen_ahead:
            self.listen_ahead.reset()
        self.pending = asyncio.create_task(
            self.run_delegated_task(call_id, task_text, received, speech_end)
        )

    async def wait_for_speech_stop_check(
        self,
        pending_stop_check: asyncio.Task | None,
        stop_gen: int,
        received: float,
    ) -> bool:
        """Preserve buffered speech and finish checking it locally before starting a delegate.

        Returns True when a stop, dictation transition, or consumed local utterance aborted the delegate.
        """
        while True:
            if self.stop_generation != stop_gen or self.dictating:
                return True
            task = pending_stop_check
            pending_stop_check = None
            if (
                task is None
                and self.pending is not None
                and not self.pending.done()
                and bool(self.pending_audio)
                and self.pending_text is None
            ):
                task = self.pending
            if task is not None:
                audio_gen = self.speech_generation
                await asyncio.gather(asyncio.shield(task), return_exceptions=True)
                if self.stop_generation != stop_gen or self.dictating:
                    return True
                if not task.cancelled() and self.speech_generation == audio_gen:
                    return self.consumed_speech_reason is not None
                continue
            if not self.speech:
                return self.consumed_speech_reason is not None
            event = self.speech_event
            try:
                await asyncio.wait_for(event.wait(), timeout=VAD_EARLY_S)
            except asyncio.TimeoutError:
                if self.stop_generation != stop_gen or self.dictating:
                    return True
                if self.pending is not None and not self.pending.done():
                    continue
                if not self.speech:
                    return self.consumed_speech_reason is not None
                # No more mic frames arrived within VAD_EARLY_S; run the local ASR check on buffered speech now.
                self.utterance_final = asyncio.Event()
                self.utterance_final.set()
                self.pending_audio = b"".join(self.speech)
                self.pending = asyncio.create_task(
                    self.handle_utterance(
                        self.pending_audio,
                        received - self.silence_s,
                        self.utterance_final,
                        self.hearing.lead,
                        question_id=self.speech_question_id,
                        conversation_generation=self.conversation_generation,
                    )
                )
                self.early = self.pending

    async def run_delegated_task(
        self,
        call_id: str,
        task_text: str,
        received: float,
        speech_end: float | None = None,
        *,
        pending_stop_check: asyncio.Task | None = None,
        wait_for_speech: bool = False,
        stop_gen: int | None = None,
    ) -> None:
        task_started = False
        try:
            if wait_for_speech or pending_stop_check is not None:
                check_stop_gen = self.stop_generation if stop_gen is None else stop_gen
                aborted = await self.wait_for_speech_stop_check(
                    pending_stop_check, check_stop_gen, received
                )
                if aborted:
                    if self.dictating:
                        outcome = "Dictation mode is active; ignored delegated task."
                    elif self.consumed_speech_reason is not None:
                        outcome = self.consumed_speech_reason
                    else:
                        outcome = "Task stopped (voice)."
                    await self.send_delegate_output(call_id, outcome)
                    return
                self.cancel_pending = False
                self.hold()
                self.pending_audio = b""
                self.drop_heard()
                self.close_screen()
                self.drop_speech()
                self.preroll.clear()
                self.silence_s = 0.0
                if self.listen_ahead:
                    self.listen_ahead.reset()
                self.pending = asyncio.current_task()
                if self.deferred_delegate is asyncio.current_task():
                    self.deferred_delegate = None
            await self.begin_task(task_text, speech_end, vision=True)
            self.delegate_call_id = call_id
            self.delegate_received_at = received
            self.confirm_declined = False
            task_started = True
            session = "\n".join(self.memory.lines())
            self.record("context_characters", len(session))
            session = session or "(nothing yet)"
            previous_memory = deepcopy(self.memory)
            self.memory.record(EventKind.INSTRUCTION, task_text)
            request_number = self.memory.request_number
            await self.broadcast(
                {
                    "type": "task",
                    "text": task_text,
                    "route": "look",
                    "call_id": call_id,
                }
            )
            if STYLE == "tick":
                prompt = task_text
            else:
                prompt = (
                    f"Session so far:\n{session}\n"
                    f'The user now asks: "{task_text}"\n'
                    f"(Delegated task; fix misheard names, for example {VOCABULARY}. "
                    "If the new words revise or continue an earlier request, carry on from the current state of the screen.)"
                )
            result = await self.run_task(self.executor, self.executor.run(prompt))
            if result is IGNORED:
                if (
                    self.task is asyncio.current_task()
                    and self.memory.request_number == request_number
                ):
                    self.memory = previous_memory
                else:
                    pass
                await self.broadcast(
                    {"type": "ignored", "text": task_text, "terminal": True}
                )
                await self.report_delegate_output(
                    call_id, "No screen action was needed."
                )
            elif self.delegate_call_id == call_id:
                outcome = (
                    "Action was declined by the user."
                    if self.confirm_declined
                    else "Task ended without completing."
                )
                await self.report_delegate_output(call_id, outcome)
        except asyncio.CancelledError:
            if self.delegate_call_id == call_id:
                await self.report_delegate_output(call_id, "Task was cancelled.")
            elif not task_started:
                outcome = (
                    "Task stopped (voice)."
                    if stop_gen is not None and self.stop_generation != stop_gen
                    else "Task was cancelled before starting."
                )
                await self.send_delegate_output(call_id, outcome)
            raise
        except Exception as exc:
            await self.broadcast(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "terminal": (
                        self.task is asyncio.current_task()
                        or self.task is None
                        or self.task.done()
                    ),
                }
            )
            failure = f"Task failed: {type(exc).__name__}: {exc}"
            if self.delegate_call_id == call_id:
                await self.report_delegate_output(call_id, failure)
            elif not task_started:
                await self.send_delegate_output(call_id, failure)
        finally:
            if self.deferred_delegate is asyncio.current_task():
                self.deferred_delegate = None
            if self.delegate_call_id == call_id:
                self.delegate_call_id = None
            if self.task is asyncio.current_task() and self.resume_question:
                self.cancel_question()
                self.paused_change = False
            else:
                pass
            if self.pending is asyncio.current_task():
                self.pending = None
                self.release()

    def make_executor(
        self, vision: bool, emit: Emit, confirm: Confirm | None = None
    ) -> Executor:
        separate = vision and VISION_URL != EXECUTOR_URL

        async def owned_emit(event: dict) -> None:
            # A reply can end the task, be declined or only say something, without an action.
            if vision and event["type"] in REPLY_EVENTS:
                await self.model_answered("executor")
            else:
                pass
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
            elif (
                event["type"] == "speech_verdict"
                and speech is not None
                and self.executor is executor
                and not executor.stopped.is_set()
            ):
                # Note (XXXXRT666): a newer typed request may be waiting for the next step when this verdict arrives.
                end = len(self.task_words) - len(speech.pending_typed_requests)
                start = end - sum(typed for _, typed in speech.shown_requests)
                accepted = set(event["accepted"])
                for words in event["accepted"]:
                    self.memory.add_instruction(words)
                self.task_words[start:end] = [
                    words
                    for words, typed in speech.shown_requests
                    if typed or words in accepted
                ]
                speech.shown_requests.clear()
            elif event["type"] == "done":
                # Note (Jiaxin Deng): a correction said over the last step came after the end and was taken for a new task.
                await self.may_end(executor)
            else:
                pass
            if (
                speech is not None
                and event.get("status") == "completed"
                and (
                    speech.pending
                    or speech.revised
                    or not executor.may_act.understood.is_set()
                )
            ):
                raise SpeechChanged("New speech arrived before the answer.")
            else:
                await emit(event)

        async def ask(question: str) -> str:
            if vision:
                await self.model_answered("executor")
            else:
                pass
            return await self.ask_user(question, executor)

        kind = TickExecutor if vision and STYLE == "tick" else Executor
        executor = kind(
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
        if (
            vision
            and STYLE == "line"
            and not CLIENT
            and settings.speech_in_steps
            # Note (Zihao Wang): an explicit request for progress needs the router unless the user also chose speech in steps.
            and (
                not settings.task_progress
                or "speech_in_steps" in settings.model_fields_set
            )
            and not settings.front_ws
        ):
            # Taken before this request is recorded, so these are the ones before it.
            speech = executor.may_act.speech = TaskSpeech(
                pause_seconds=VAD_EARLY_S, earlier=list(self.memory.instructions)
            )
        else:
            speech = None

        executor.hear_out, executor.hears_words = self.hear_out, self.hears_words
        if self.native_controls_active and self.page_top is not None:
            executor.show_pen, executor.page_top = self.show_pen, self.page_top
        else:
            pass
        return executor

    def start_connecting(self) -> None:
        if self.connecting is None or self.connecting.done():
            self.connecting = asyncio.create_task(self.connect_early())
        else:
            pass

    async def connect_early(self) -> None:
        """Opens the connections of the router and the first step while the user is still talking or typing; listing the models costs no tokens."""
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
                if not is_own_server(url) and not model_profile(model).anthropic_api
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
        stays_paused = self.stays_paused()
        self.cancel_held_change()
        self.cancel_question()
        self.speakers.begin_task(
            VOICE.get([]), is_change=self.locked_task() is not None
        )
        if self.task and not self.task.done():
            old = self.executor
            await self.stop("superseded", since)
            if self.pending is not asyncio.current_task():
                raise asyncio.CancelledError
            else:
                self.record_cut_off(self.memory, old)
        if self.listen_ahead:
            self.listen_ahead.reset(keep=draft)
        if self.is_same_conversation():
            if self.offer is not None and self.offer is not self.speech_offer:
                # The task ended while the user spoke, so they had not been asked yet.
                self.waiting.appendleft(self.offer[0])
            else:
                pass
            self.offer = None
        else:
            pass
        self.task_words, self.task_actions, self.task_steps = [], [], []
        self.task, self.task_text = asyncio.current_task(), text
        self.task_request = REQUEST_ID.get()
        self.paused_change, self.user_paused = False, stays_paused
        self.hooks.on_task(text, since)
        self.task_target = self.input_target, self.input_focus
        self.pending = None
        self.pending_text = None
        self.speech_end, self.last_action_t = since, None
        self.delegate_received_at = None
        previous_executor = self.executor
        self.executor = executor or self.make_executor(vision, self.on_executor_event)
        if previous_executor is not None and previous_executor is not self.executor:
            previous_executor.is_superseded = True
        else:
            pass
        self.executor.click_count = click_count
        self.executor.chinese = self.speaks_chinese()
        if self.composing or self.user_paused:
            self.executor.may_act.clear()
        else:
            self.executor.may_act.set()
        self.hear_next()
        await self.front_inject(f"Current task: {text}")

    async def run_task(
        self, executor: Executor, run: Awaitable[str | Ignored | None]
    ) -> str | Ignored | None:
        """Waits for the run of a screen task and goes on with it after an error that may pass."""
        try:
            for pause_s in TASK_RETRY_PAUSES_S:
                try:
                    return await run
                except Exception as exc:
                    if (
                        self.task is not asyncio.current_task()
                        or not may_pass(exc)
                        or not executor.can_resume()
                    ):
                        raise
                    logger.warning(
                        f"Going on with the task after {failure_log_line(exc)}"
                    )
                await asyncio.sleep(pause_s)
                run = executor.resume()
            return await run
        finally:
            # Its screenshots.
            executor.broken_off = None

    async def answer_when_spoken_to(self, text: str, log: list[str]) -> str | None:
        return await answer_when_spoken_to(
            self.http,
            EXECUTOR_URL,
            EXECUTOR_MODEL,
            text,
            log,
            EXECUTOR_REASONING,
            **self.requests_said(),
        )

    async def may_end(self, executor: Executor) -> None:
        """The end of a task cannot be undone, so it waits like such a step, and while a verdict or typing holds the task."""
        await self.hear_out(SpeechCheck())
        # Note (Jiaxin Deng): only while something can still let it go on. After a change that failed the end is the
        # answer, but a reply that is being judged may still change the task.
        while not executor.may_act.is_set() and (
            (
                self.pending is not None
                and not self.pending.done()
                and self.pending is not asyncio.current_task()
            )
            or self.is_held_by_words()
            or self.user_paused
            or (
                not self.paused_change
                and (
                    self.composing
                    or bool(self.speech)
                    or self.held_change is not None
                    or not self.hooks.may_release()
                )
            )
        ):
            await asyncio.sleep(0.01)

    async def finish_with(self, answer: str) -> None:
        await self.may_end(self.executor)
        await self.on_executor_event(
            {"type": "done", "status": "completed", "answer": answer}
        )

    async def handle_utterance(
        self,
        utterance: str | bytes,
        since: float | None,
        final: asyncio.Event,
        carried_bytes: int = 0,
        *,
        question_id: int | None = None,
        request_id: str | None = None,
        answer_only: bool = False,
        conversation_generation: int | None = None,
        heard: Heard | None = None,
    ) -> None:
        REQUEST_ID.set(request_id)
        CONVERSATION_GENERATION.set(
            self.conversation_generation
            if conversation_generation is None
            else conversation_generation
        )
        if isinstance(utterance, str):
            # A spoken utterance keeps the turn its speech started; typed words start their own.
            start_turn(self.broadcast, request_id)
        else:
            pass
        VOICE.set([])
        is_recognizing = isinstance(utterance, bytes)
        # Beside the recognizer, which takes longer. A sound that leads with an earlier one can hold two voices.
        # Speech checked before a delegated task has no part to mark, so everybody is heard there.
        voice = (
            asyncio.create_task(self.speakers.voice_in(utterance))
            if self.speakers.model is not None and heard and not carried_bytes
            else None
        )
        heard_text = (heard.partial if heard else "") or self.first_words.heard_text
        try:
            from_text = isinstance(utterance, str)
            if not from_text and self.checking_stop:
                self.pending_asr = asyncio.current_task()
            else:
                pass
            if CLIENT and not self.tabs.page.ready:
                raise PlaywrightError("The connected client does not answer calls")
            # Note (Zihao Wang): do not replace a result that arrived during speech with a recognition indicator.
            if isinstance(utterance, bytes) and (
                self.held_progress is None
                or self.held_progress is self.current_progress()
            ):
                await self.broadcast({"type": "phase", "phase": "recognizing"})
            else:
                pass
            if isinstance(utterance, bytes):
                try:
                    if carried_bytes:
                        text = await self.transcribe_carried(utterance, carried_bytes)
                    elif heard and heard.ahead and (text := await heard.ahead):
                        # Note (Jiaxin Deng): it heard all of the part, or speech going on would have dropped it. It
                        # has its own time limit, and the check of its words for a stop is not waited for.
                        pass
                    else:
                        async with asyncio.timeout(
                            HEARD_LIMIT_S if self.locked_task() is not None else None
                        ):
                            text = await self.transcribe(utterance)
                except Exception as exc:
                    if self.pending is not asyncio.current_task():
                        return
                    elif is_stop(heard_text) or (
                        heard_text and self.locked_task() is not None
                    ):
                        # Note (Jiaxin Deng): a slow recognizer is no verdict, so what it did read of the part is judged.
                        text = heard_text
                    elif self.pending_text is None:
                        raise
                    else:
                        self.pending_asr = None
                        logging.warning(
                            "Routing typed input after ASR failed (%s)",
                            type(exc).__name__,
                        )
                        text = ""
                else:
                    if self.pending is not asyncio.current_task():
                        return
                    else:
                        self.pending_asr = None
                    if not text and is_stop(heard_text):
                        # Note (Jiaxin Deng): a stop said over typing was heard at once, but the whole sound came back empty.
                        text = heard_text
                    else:
                        pass
                    await self.model_answered("asr")
                    if heard is not None:
                        # Note (Jiaxin Deng): a request longer than a part must not be judged as two halves.
                        said_before = heard.before.text if heard.before else ""
                        heard.text = text
                        if (
                            text
                            and said_before
                            and not is_stop(text)
                            and self.first_words.task_speech() is None
                        ):
                            text = f"{said_before} {text}"
                        else:
                            pass
                    else:
                        pass
                if voice is not None:
                    VOICE.set(await voice)
                    if self.is_other_voice(VOICE.get(), heard.text or text):
                        heard.is_other_voice = True
                        heard.text = text = ""
                    else:
                        pass
                else:
                    pass
                if self.pending is not asyncio.current_task():
                    return
                else:
                    self.checking_stop = self.checking_stop and ends_task(text)
                if self.pending_text is not None and not self.checking_stop:
                    text, since = self.pending_text, self.pending_text_received
                    from_text = True
                    VOICE.set([])
                else:
                    pass
            else:
                text = utterance
            is_recognizing = False
            if text and self.pending is asyncio.current_task():
                await self.route_utterance(
                    text,
                    since,
                    final,
                    question_id=question_id,
                    from_text=from_text,
                    answer_only=answer_only,
                )
            elif self.pending is asyncio.current_task():
                await final.wait()
                reason = (
                    "other_voice" if heard and heard.is_other_voice else "no_speech"
                )
                await self.broadcast({"type": "ignored", "text": "", "reason": reason})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.pending is asyncio.current_task():
                self.checking_stop = False
            else:
                pass
            if asyncio.current_task() not in (self.pending, self.task):
                return
            else:
                pass
            # Note (Sh-Gao): a discarded partial will never get a final signal, even if its transport raises during cancellation.
            if not final.is_set():
                if self.pending is not asyncio.current_task():
                    return
                await final.wait()
            if (
                self.pending is asyncio.current_task()
                and isinstance(utterance, bytes)
                and self.locked_task() not in (None, asyncio.current_task())
                and (is_recognizing or self.judging is asyncio.current_task())
            ):
                # Note (Jiaxin Deng): words that no model could read or judge used to pause the task, which then
                # stayed paused while people went on talking beside it. Only a verdict of the router may hold it.
                logger.warning(
                    f"Words during a task were not {'heard' if is_recognizing else 'judged'} ({type(exc).__name__})"
                )
                if heard is not None:
                    heard.is_lost = True
                    self.doubt(heard)
                else:
                    pass
                await self.broadcast(self.ignored_speech("not_heard"))
                return
            elif self.pending is asyncio.current_task():
                self.cancel_held_change()
            else:
                pass
            if settings.supervised and settings.native_client:
                logger.warning(failure_log_line(exc))
                if self.task is asyncio.current_task() and self.task_text:
                    message = self.with_place(
                        failure_sentence(exc, False, self.speaks_chinese())
                    )
                else:
                    # Words that fail beside a task pause it, and that note is in the language of its request.
                    chinese = (
                        self.speaks_chinese() if self.locked_task() else self.chinese
                    )
                    message = failure_sentence(exc, is_recognizing, chinese)
            else:
                message = f"{type(exc).__name__}: {exc}"
            if self.task is asyncio.current_task() and self.executor:
                # Note (Jiaxin Deng): a stop or a change cancels this wait, and then the failure is no news.
                await self.may_end(self.executor)
            else:
                pass
            is_over = (
                self.task is asyncio.current_task()
                or self.task is None
                or self.task.done()
            )
            if (
                is_recognizing
                and is_over
                and self.pending is asyncio.current_task()
                and self.front_delegate_ready
                and self.front is not None
                and not self.dictating
                and not (self.pending_confirm and not self.pending_confirm.done())
                and self.pending_question is None
                and self.consumed_speech_reason is not None
            ):
                # Local ASR only ran to clear the post-stop/post-confirm guard; a transient ASR error must not lock out future delegates.
                self.clear_consumed_speech()
            else:
                pass
            if self.task is asyncio.current_task():
                await self.hooks.on_task_error(message)
            else:
                pass
            if (
                not is_over
                and self.pending is asyncio.current_task()
                and self.locked_task() is not None
            ):
                # Note (Jiaxin Deng): the task used to go on after a failed request, also when the lost words were a stop.
                self.paused_change = True
                self.executor.may_act.clear()
                message = paused_sentence(message, self.speaks_chinese())
            elif self.task is asyncio.current_task():
                self.reported = self.task
                message = self.with_offer(message)
            else:
                pass
            await self.broadcast(
                {
                    "type": "error",
                    "message": message,
                    "code": error_code(exc),
                    "terminal": is_over,
                }
            )
        finally:
            if voice is not None:
                voice.cancel()
            else:
                pass
            if self.judging is asyncio.current_task():
                self.judging = None
            else:
                pass
            if self.pending_asr is asyncio.current_task():
                self.pending_asr = None
            else:
                pass
            if self.task is asyncio.current_task():
                self.task_progress = None
                self.doubted.clear()
                if self.resume_question:
                    self.cancel_question()
                    self.paused_change = False
                else:
                    pass
            else:
                pass
            if heard is not None and final.is_set():
                if not heard.is_lost:
                    heard.audio, heard.before = b"", None
                else:
                    pass
                self.first_words.holding.discard(heard)
                if any(doubted is heard for doubted, since in self.doubted):
                    self.doubt(heard)
                else:
                    pass
            else:
                pass
            if self.pending is asyncio.current_task() and final.is_set():
                if self.held_change is None:
                    await self.ask_resume_previous_task()
                else:
                    pass
                if self.pending is asyncio.current_task():
                    self.pending = None
                    self.pending_text = None
                    self.hear_next()
                    self.release()
                else:
                    pass

    def locked_task(self) -> asyncio.Task | None:
        """The screen task that new words are judged against."""
        if self.task_words and self.task is not None and not self.task.done():
            return self.task
        else:
            return None

    def is_ending(self, state: TaskProgress | None) -> bool:
        """Whether the task that made this progress has given its result. A client that leaves also clears the progress."""
        locked = self.locked_task()
        return (locked is not None and locked is self.reported) or (
            state is not None and self.task_progress is not state
        )

    def with_offer(self, answer: str) -> str:
        """The answer of a task that is over, with a question about the request that waited for it."""
        if not self.waiting:
            return answer
        request = self.waiting.popleft()
        self.offer = request, time.monotonic() + OFFER_S
        if CJK_CHARACTER.search(request.text):
            question = f"还有一条指令“{request.text}”，是否现在执行？说“确认”即可开始。"
        else:
            question = f'You also said "{request.text}". Do it now? Say yes to start.'
        return f"{answer}\n{question}".strip()

    async def ask_about_waiting(self) -> None:
        """Asks on its own when no answer of the task could carry the question, such as after a declined action."""
        if self.waiting:
            await self.broadcast(
                {
                    "type": "assistant_message",
                    "kind": "progress",
                    "offer": True,
                    "text": self.with_offer(""),
                }
            )
        else:
            pass

    def accepted_offer(self, text: str) -> WaitingRequest | None:
        """The request that waited, if the words are a plain yes to the question about it. Other words close the question."""
        if self.offer is None or self.offer is not self.speech_offer:
            return None
        request, until = self.offer
        if time.monotonic() < until and YES_WORDS.fullmatch(in_simplified(text)):
            # The question stays open until the request starts, so a yes that a new sound cut off can be routed again.
            return request
        else:
            self.offer = None
            return None

    def drop_cleaning(self) -> None:
        """Newer words go into the input box than those that are still being cleaned up."""
        if self.cleaning is not None:
            self.cleaning.cancel()
            self.cleaning = None
        else:
            pass

    def show_request(self, text: str, *, as_heard: bool = False) -> None:
        """The input box under the bar always has the last thing that the user said to SGLive. Of a task and of a reply to
        a question or a confirmation the bar knows that by itself. Words as they were heard are cleaned up first.
        """
        self.drop_cleaning()
        if self.bar is None:
            pass
        elif as_heard and POLISH:
            # Nothing waits for it: the task has the words already.
            self.cleaning = asyncio.create_task(self.show_cleaned_up(text))
        else:
            self.bar.send({"type": "request", "text": text})

    async def show_cleaned_up(self, text: str) -> None:
        text = await self.polish(text)
        if self.bar is not None:
            self.bar.send({"type": "request", "text": text})
        else:
            pass

    async def pass_over_stop(self, text: str, *, from_text: bool) -> None:
        """Inside Voxt no word stops a task, but a stop can still be the last thing that the user said to SGLive."""
        is_for_sglive = from_text or (
            self.locked_task() is not None
            and await self.verdict_while_waiting(text) not in ("ignore", "unsure")
        )
        event = {"type": "ignored", "text": text}
        if is_for_sglive:
            await self.broadcast(event | {"reason": "stop_word"})
            self.show_request(text)
        else:
            await self.broadcast(event)

    def show_verdict(self, event: dict) -> dict:
        """What a running task made of the words during it. It dismisses all that changes no step, and some of that was for SGLive."""
        accepted = [
            words
            for words in (*event["accepted"], *event["dismissed"])
            if words in event["accepted"]
            or is_called_first(words)
            or question_replacement(words) == ""
        ]
        skipped = [words for words in event["dismissed"] if words not in accepted]
        if accepted and POLISH:
            self.show_request(join_sentences(accepted), as_heard=True)
            event = event | {"is_cleaning": True}
        elif accepted:
            # The bar shows them with this event.
            self.drop_cleaning()
        else:
            pass
        if event["dismissed"]:
            # Nothing waits for these: the task goes on, and newer words do not cancel them.
            reading = asyncio.create_task(self.separate_requests(event["dismissed"]))
            self.keeping = asyncio.create_task(
                self.keep_requests(
                    reading,
                    time.monotonic(),
                    self.locked_task(),
                    self.task_progress,
                    self.keeping,
                )
            )
            for finding in (reading, self.keeping):
                self.finding_requests.add(finding)
                finding.add_done_callback(self.finding_requests.discard)
            if skipped and self.bar is not None:
                self.cleaning = asyncio.create_task(
                    self.show_skipped(accepted, skipped, reading, self.cleaning)
                )
            else:
                pass
        else:
            pass
        return event | {"accepted": accepted}

    async def separate_requests(self, dismissed: list[str]) -> dict[str, str]:
        """Note (Jiaxin Deng): the model of the steps drops a request that has nothing to do with the task like side talk.
        Each part is read alone, or the talk beside a request would be kept with it. Returns what was heard and what to do.
        """
        found = await asyncio.gather(*map(self.is_separate, dismissed))
        heard = [
            words for words, is_new in zip(dismissed, found, strict=True) if is_new
        ]
        if POLISH:
            requests = await asyncio.gather(*map(self.polish, heard))
        else:
            requests = heard
        return dict(zip(heard, requests, strict=True))

    async def is_separate(self, words: str) -> bool:
        try:
            async with asyncio.timeout(HEARD_LIMIT_S):
                return await is_separate_request(
                    self.http,
                    DECISION_URL,
                    DECISION_MODEL,
                    words,
                    self.task_words,
                    self.task_actions,
                    await self.tabs.describe(),
                    VOCABULARY,
                    DECISION_REASONING,
                    **request_options_kwargs(DECISION_REQUEST_OPTIONS),
                )
        except Exception as exc:
            logger.warning(
                f"Skipped words are not read for a request ({type(exc).__name__})"
            )
            return False

    async def keep_requests(
        self,
        reading: asyncio.Task[dict[str, str]],
        said: float,
        task: asyncio.Task | None,
        state: TaskProgress | None,
        earlier: asyncio.Task[None] | None,
    ) -> None:
        """Keeps what was found in the order it was said in, and asks about it only after the task has given its result."""
        if earlier is not None:
            await asyncio.wait([earlier])
        else:
            pass
        for words in (await reading).values():
            # Each time anew, because telling the user of the request before takes a while.
            if (
                task is not None
                and self.locked_task() is task
                and self.is_ending(state)
            ):
                await asyncio.wait([task])
            else:
                pass
            if self.is_same_conversation():
                await self.keep_for_later(
                    WaitingRequest(words, from_text=False, said=said),
                    is_over=self.locked_task() is None,
                )
            else:
                pass

    async def keep_for_later(self, request: WaitingRequest, *, is_over: bool) -> None:
        """Keeps a request that has nothing to do with the running task, and tells the user. is_over: the task has ended."""
        text = request.text
        # One that took longer to read still goes before those that were said later.
        waiting = sorted([*self.waiting, request], key=lambda kept: kept.said)
        self.waiting.clear()
        self.waiting.extend(waiting)
        # A question or a completion can arrive while the model is deciding whether it can answer.
        if self.pending_confirm is not None or self.pending_question is not None:
            return
        elif is_over:
            if self.offer is None:
                await self.ask_about_waiting()
            else:
                pass
            return
        else:
            pass
        chinese = bool(CJK_CHARACTER.search(text))
        message = (
            f"当前任务完成后，再询问是否执行“{text}”。"
            if chinese
            else f'This task comes first. Then I will ask about "{text}".'
        )
        if self.paused_change and self.locked_task() is not None:
            message = f"{message} {paused_task_instruction(chinese)}"
        else:
            pass
        await self.broadcast(
            {
                "type": "assistant_message",
                "kind": "progress",
                "requested": True,
                "text": message,
            }
        )

    async def show_skipped(
        self,
        accepted: list[str],
        skipped: list[str],
        reading: asyncio.Task[dict[str, str]],
        earlier: asyncio.Task[None] | None,
    ) -> None:
        """Note (Jiaxin Deng): the model of the steps skipped "算了，不用了" and "取消吧" as side talk every time, and the
        router says stop to 50 of 55. So the router reads what was skipped, for the input box only, and each part alone,
        or a stop beside a request is no stop to it.
        """
        # Words that are still being cleaned up go first. Newer words cancel all of this together, but not the reading.
        verdicts, *_ = await asyncio.gather(
            asyncio.gather(*map(self.verdict_while_waiting, skipped)),
            *([earlier] if earlier else []),
        )
        stops = {
            words
            for words, verdict in zip(skipped, verdicts, strict=True)
            if verdict == "stop"
        }
        if stops.issuperset(skipped):
            # A stop is shown without waiting for the reading.
            separate = {}
        else:
            separate = await asyncio.shield(reading)
        shown = [words for words in skipped if words in stops or words in separate]
        if shown:

            async def cleaned(words: str) -> str:
                # The box has a request in the words in which it waits.
                if words in separate:
                    return separate[words]
                elif POLISH:
                    return await self.polish(words)
                else:
                    return words

            parts = [join_sentences(accepted)] * bool(accepted) + shown
            text = join_sentences(await asyncio.gather(*map(cleaned, parts)))
            if self.bar is None:
                pass
            else:
                self.bar.send({"type": "request", "text": text})
        else:
            pass

    async def verdict_while_waiting(
        self, text: str, asked: str | None = None, to_agent: bool = False
    ) -> str | None:
        """The router's verdict on spoken words that used to act on the task unjudged. None when it gives none."""
        try:
            async with asyncio.timeout(HEARD_LIMIT_S):
                return await judge_for_task(
                    self.http,
                    DECISION_URL,
                    DECISION_MODEL,
                    text,
                    self.task_words,
                    self.task_actions,
                    await self.tabs.describe(),
                    VOCABULARY,
                    DECISION_REASONING,
                    **request_options_kwargs(DECISION_REQUEST_OPTIONS),
                    **({"asked": asked} if asked else {}),
                    **({"to_agent": True} if to_agent else {}),
                    **self.requests_said(),
                )
        except Exception as exc:
            # Note (Jiaxin Deng): whatever went wrong, the caller gets no verdict and then stops or keeps its question
            # open. An error that escaped here was a spoken stop that stopped nothing.
            logger.warning(f"No verdict on words during a task ({type(exc).__name__})")
            return None

    def is_other_voice(self, voice: list[np.ndarray], words: str) -> bool:
        """Whether words during a task are of someone who did not ask for it. They still count when they name SGLive or are a stop."""
        return (
            self.locked_task() is not None
            and self.speakers.is_someone_else(voice)
            and not names_sglive(words)
            # The voice of the user is taken for someone else's in 1% of their sentences, and a lost stop can send.
            and not is_stop(words)
        )

    async def read_ahead(self, audio: bytes) -> str:
        try:
            async with asyncio.timeout(HEARD_LIMIT_S):
                return await self.transcribe(audio)
        except (httpx.HTTPError, ValueError, TimeoutError):
            return ""

    async def stop_ahead(self, part: Heard, words: asyncio.Task[str]) -> None:
        """A stop in a part that has to wait for its turn holds the task at once and ends it with the part."""
        task = self.locked_task()
        try:
            await self.stop_on_words_ahead(part, await words, task)
        except asyncio.CancelledError:
            self.first_words.let_go(part)
            raise

    async def stop_on_words_ahead(
        self, part: Heard, text: str, task: asyncio.Task | None
    ) -> None:
        def is_over() -> bool:
            # Note (Jiaxin Deng): a stop read for a task that had ended paused the next one, 4 times of 4.
            return self.locked_task() is not task and not self.awaits_verdict(part)

        voice = await self.speakers.voice_in(part.audio)
        if not text or is_over() or self.is_other_voice(voice, text):
            return
        elif ends_task(text):
            self.first_words.hold(part, text)
        else:
            pass
        if self.first_words.task_speech() is not None:
            verdict = None
        else:
            verdict = without_stop(await self.verdict_while_waiting(text))
        if is_over():
            self.first_words.let_go(part)
            return
        else:
            self.read_early(part, verdict, text)
        if verdict == "stop":
            self.first_words.hold(part, text)
        elif verdict is None and ends_task(text):
            pass
        else:
            self.first_words.let_go(part)
            return
        while part is self.hearing and self.speech:
            await asyncio.sleep(0.01)
        # Once its own job has begun, that job decides.
        if part in self.heard:
            self.mark_speech_consumed("Task stopped (voice).")
            self.show_request(text)
            await self.stop("voice", part.since)
        else:
            pass

    async def route_during_task(
        self,
        text: str,
        locked: asyncio.Task,
        final: asyncio.Event,
        *,
        resume_question: bool = False,
        limit_s: float | None = None,
    ) -> dict:
        """Only a change or a stop may touch the task that is running."""
        part = self.routed
        # Note (Jiaxin Deng): a part cut out of its sentence read as an order, and joined to words that had got an
        # ignore it made those decide again. So both readings must act, and a stop in the new words alone is enough.
        readings, talk_before = [text], None
        is_stop_word = False
        if (
            part is not None
            and part.job is asyncio.current_task()
            and part.before is not None
            and text == f"{part.before.text} {part.text}"
        ):
            # Note (Jiaxin Deng): a pause inside "收件人是 Bob。" left "件人是 Bob。" as the new words, an ignore. So they
            # are read from the start of their sentence, if the part before holds a whole sentence ahead of it.
            earlier, begun = split_last_sentence(part.before.text)
            if earlier and begun[-1] not in ".!?。！？":
                readings.append(f"{begun} {part.text}")
            else:
                readings.append(part.text)
        else:
            pass
        if (
            part is not None
            and part.job is asyncio.current_task()
            and self.talk_before is not None
            # Note (Jiaxin Deng): a part that went on after a pause was read as going on from all of itself, so
            # "等等，不对" at its end was ignored and the form was sent, 6 times of 16.
            and self.talk_before[0] is not part
            and (
                part.before is self.talk_before[0]
                or part.begun - self.talk_before[1] <= TALK_BEFORE_S
            )
            and not is_stop(part.text)
        ):
            # Note (Jiaxin Deng): a sentence of a conversation read without the one before it was an order, so the
            # reading of the new words gets it. Not for a stop phrase: Qwen3.8 ignored "停" after talk.
            talk_before = self.talk_before[0].text
        else:
            pass
        async with asyncio.timeout(limit_s):
            screen = await self.tabs.describe()
            judging = [
                judge_for_task(
                    self.http,
                    DECISION_URL,
                    DECISION_MODEL,
                    words,
                    (
                        self.task_words + self.held_change.words
                        if self.held_change
                        else self.task_words
                    ),
                    self.task_actions,
                    screen,
                    VOCABULARY,
                    DECISION_REASONING,
                    **request_options_kwargs(DECISION_REQUEST_OPTIONS),
                    **({"resume_question": True} if resume_question else {}),
                    **self.requests_said(),
                    **(
                        {"talk_before": talk_before}
                        if talk_before and words is readings[-1]
                        else {}
                    ),
                )
                for words in readings
            ]
            if len(judging) == 1:
                # Without a task in between, so the verdict holds the old task as early as it did.
                verdict = await judging[0]
            else:
                verdict = await first_decided(judging, agreed)
            if verdict is None:
                raise ValueError("The router gave no verdict on words during a task")
            elif resume_question:
                pass
            else:
                is_stop_word = verdict == "stop" and not VOICE_STOPS
                verdict = without_stop(verdict)
        if part is None or part.job is not asyncio.current_task():
            pass
        elif verdict == "stop":
            # Kept if more words cut this job off before the stop acts.
            self.read_early(part, verdict, text)
        else:
            pass
        if part is None or part.job is not asyncio.current_task():
            pass
        elif (
            verdict == "ignore"
            and part.early is not None
            and (
                part.has_early_stop
                or (
                    part.early[0] == "change" and norm(part.early[1]) == norm(part.text)
                )
            )
        ):
            # Note (Jiaxin Deng): "等等，不对。" was a change as first words and an ignore as the whole part, and the form
            # was sent; a stop may be lost, as in "停，G。". A change in the beginning of a longer sentence is no
            # reading of it: "你要是想让它改成发" of "…给别人，直接跟它说就行。" kept a task waiting 130 s for an answer.
            verdict, self.talk_before = "unsure", None
            self.doubt(part)
        elif verdict == "ignore":
            part.is_talk = True
            self.talk_before = part, time.monotonic()
            if part.before is not None:
                # Note (Jiaxin Deng): read on with what followed, the words before were talk. Kept, their hold made
                # a task wait 130 s for an answer in a meeting.
                self.doubted = [
                    doubted
                    for doubted in self.doubted
                    if doubted[0] is not part.before
                    or part.before.is_lost
                    or part.before.has_early_stop
                ]
            else:
                pass
        elif verdict == "unsure":
            self.talk_before = None
            # The task goes on, and Speech.hear_out keeps back a step that sends, deletes or pays.
            self.doubt(part)
        else:
            self.talk_before = None
        if verdict == "unsure":
            verdict = "ignore"
        else:
            pass
        if (
            verdict in ("change", "stop")
            and self.executor
            and self.pending is asyncio.current_task()
        ):
            # The old task takes no further step while the user finishes the sentence.
            self.executor.may_act.clear()
        else:
            pass
        if verdict in ("change", "other") and not resume_question:
            await final.wait()
            if (
                locked.done()
                and self.pending is asyncio.current_task()
                and self.is_same_conversation()
            ):
                # The task ended while the user spoke, so the words are a request of their own.
                route = await route_request(
                    self.http,
                    EXECUTOR_URL,
                    EXECUTOR_MODEL,
                    text,
                    self.memory.recent_lines(),
                    screen,
                    VOCABULARY,
                    EXECUTOR_REASONING,
                    self.is_typed_window(),
                    **self.requests_said(),
                )
                if not self.is_same_conversation():
                    return {"action": "other"}
                else:
                    return route
            else:
                pass
        else:
            pass
        if is_stop_word:
            return {"action": verdict, "reason": "stop_word"}
        else:
            return {"action": "look" if verdict == "change" else verdict}

    def transcript(self, text: str, partial: bool) -> dict:
        event = {"type": "user_text", "text": text, "partial": partial}
        # A stop heard on its own does not include the carried audio.
        if (
            not partial
            and self.pending is asyncio.current_task()
            and self.pending_text is None
            and self.routed is not None
            and self.routed.job is asyncio.current_task()
            and self.routed.caption is not None
            and not is_stop(text)
        ):
            # Note (Jiaxin Deng): the line of the part being judged. The line of the newest speech made two
            # sentences share one when the first was judged after the second had begun.
            event["caption_id"] = self.routed.caption
        return event

    async def commit_transcript(self, text: str, partial: bool) -> None:
        if partial:
            event = self.transcript(text, False)
            if self.routed is None or self.routed.transcript != event:
                await self.broadcast(event)
            else:
                pass
        else:
            pass

    async def route_utterance(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        question_id: int | None = None,
        from_text: bool = False,
        answer_only: bool = False,
    ) -> None:
        recovery = self.pending_question if self.resume_question else None
        stopping = is_stop(text)
        is_confirming = (
            self.pending_confirm is not None and not self.pending_confirm.done()
        )
        if not stopping or VOICE_STOPS or recovery is not None:
            pass
        elif is_confirming:
            # It answers the confirmation with no.
            stopping = False
        else:
            await final.wait()
            if self.pending is asyncio.current_task():
                await self.pass_over_stop(text, from_text=from_text)
            else:
                pass
            return
        if (
            question_id is not None
            and not from_text
            and self.current_question_id() is None
            and self.locked_task() is not None
        ):
            # Note (Jiaxin Deng): "蓝色", then "改成只点绿色" 640 ms later began under a question that the first had
            # answered when it was read, and was dropped. Nothing is asked now, so it is words during the task.
            question_id = None
        else:
            pass
        if DESKTOP and stopping and from_text:
            self.show_request(text)
            await self.stop("voice", since, typed_stop=text)
            return
        partial = not final.is_set() and not stopping
        progress = (
            self.held_progress
            if not stopping and question_id is None and REQUEST_ID.get() is None
            else None
        )
        transcript = self.transcript(text, partial)
        if progress is None or match_dictation_start(text):
            if (
                not DESKTOP
                and not from_text
                and not stopping
                and self.routed
                and self.routed.job is asyncio.current_task()
            ):
                self.routed.transcript = transcript
            else:
                pass
            await self.broadcast(transcript)
        else:
            pass
        if stopping:
            if (
                not from_text
                and self.locked_task() is not None
                and self.first_words.task_speech() is None
            ):
                # Note (Jiaxin Deng): "stop" said to someone else beside the microphone used to end the task. The task
                # takes no step while the router decides, and no verdict is a stop.
                self.executor.may_act.pause()
                if await self.verdict_while_waiting(text) == "ignore":
                    await final.wait()
                    if self.pending is asyncio.current_task():
                        await self.broadcast({"type": "ignored", "text": text})
                    else:
                        pass
                    return
                else:
                    pass
            else:
                pass
            if not from_text:
                self.mark_speech_consumed("Task stopped (voice).")
            self.show_request(text)
            # Stopping early is the safe direction, so it does not wait for the end of the utterance.
            await self.stop("voice", since)
            return
        if self.asks_to_go_on(text):
            # Before the confirmation: it is no answer to that, and its question stays open.
            await final.wait()
            if self.pending is asyncio.current_task():
                await self.commit_transcript(text, partial)
                self.show_request(text)
                await self.resume_task(text=text)
            else:
                pass
            return
        else:
            pass
        if self.pending_confirm and not self.pending_confirm.done():
            if (
                question_id is not None
                or progress is not None
                or (
                    REQUEST_ID.get() is None
                    and self.held_confirmation_id != self.confirmation_id
                )
            ):
                return
            else:
                pass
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
                # Note (Jiaxin Deng): "SGLive, yes." went to the router as more than a yes and came back as a change, which
                # declined. What follows the name must still be nothing but the yes.
                answer = CALLED_FIRST.sub("", in_simplified(text), count=1)
                answer = answer.strip().rstrip("。.!！")
                # Only an answer that says nothing else, or "我都确认，但是先别发" would approve.
                # Note (Jiaxin Deng): ASR can drop the question mark of "我都确认？", so it never answers for money or a loss.
                is_for_all = self.confirm_is_extra and bool(
                    APPROVES_ALL.fullmatch(answer)
                )
                if is_for_all and self.executor is not None:
                    self.executor.approves_all = True
                else:
                    pass
                approves = (
                    is_for_all
                    or bool(YES_WORDS.fullmatch(answer))
                    or answer in ("你自己确认", "全部批准", "全部同意")
                )
                if not (approves or from_text):
                    # Note (Jiaxin Deng): talk beside the microphone used to decline. Without a verdict the question
                    # stays open, and a change only declines, as before.
                    verdict = (
                        "change"
                        if is_stop(text)
                        else await self.verdict_while_waiting(text, CONFIRM_ASKED)
                    )
                    if pending.done() or pending is not self.pending_confirm:
                        return
                    elif verdict == "stop" and not VOICE_STOPS:
                        pass
                    elif verdict == "stop":
                        self.mark_speech_consumed("Task stopped (voice).")
                        self.show_request(text)
                        await self.stop("voice", since)
                        return
                    elif verdict != "change":
                        await self.broadcast({"type": "ignored", "text": text})
                        return
                    else:
                        pass
                else:
                    pass
                if not from_text:
                    self.mark_speech_consumed(
                        "Confirmation was already handled by voice."
                    )
                else:
                    pass
                if approves and not from_text:
                    self.trust_answer(text)
                else:
                    pass
                self.show_request(text)
                pending.set_result(approves)
                return
            # Note (Jiaxin Deng): a client that names its requests answers with confirm. The open action may belong to
            # another client, so its words only decline and then run as a request.
            pending.set_result(False)
        if self.resume_question:
            pending = self.pending_question
            if pending is None or not self.owns_question(question_id, pending):
                return
            else:
                pass
            # Note (Jiaxin Deng): a spoken no stops the task, so unlike a plain yes it goes to the router below.
            if resume_answer(text) or (from_text and resume_answer(text) is not None):
                await final.wait()
                if not self.owns_question(question_id, pending):
                    return
                else:
                    pass
                await self.commit_transcript(text, partial)
                if not self.owns_question(question_id, pending):
                    return
                else:
                    pass
                if not from_text:
                    self.mark_speech_consumed(
                        "Recovery reply was already handled by voice."
                    )
                else:
                    pass
                await self.answer_question(question_id, text, publish_text=False)
                return
            elif QUESTION_FILLER.fullmatch(in_simplified(text)):
                await final.wait()
                if self.owns_question(question_id, pending):
                    await self.broadcast(
                        {"type": "ignored", "text": text, "reason": "filler"}
                    )
                else:
                    pass
                return
            else:
                # The user can retry or replace a failed change while the question remains open.
                pass
        elif question_id is not None or self.pending_question is not None:
            pending = self.pending_question
            if pending is None or not self.owns_question(question_id, pending):
                return
            await final.wait()
            if not self.owns_question(question_id, pending):
                return
            await self.commit_transcript(text, partial)
            if not self.owns_question(question_id, pending):
                return
            if QUESTION_FILLER.fullmatch(in_simplified(text)):
                await self.broadcast(
                    {"type": "ignored", "text": text, "reason": "filler"}
                )
                return
            replacement = question_replacement(text)
            if replacement == "" and not VOICE_STOPS:
                # "算了" leaves the question open.
                await self.pass_over_stop(text, from_text=from_text)
                return
            else:
                pass
            if replacement is None and not from_text:
                # Note (Jiaxin Deng): talk beside the microphone used to be taken for the answer.
                asked = next(
                    (
                        event.text
                        for event in reversed(self.memory.events)
                        if event.kind is EventKind.QUESTION
                    ),
                    ASKED,
                )
                verdict = without_stop(
                    await self.verdict_while_waiting(text, asked, to_agent=True)
                )
                if not self.owns_question(question_id, pending):
                    return
                elif verdict == "stop":
                    self.mark_speech_consumed("Task stopped (voice).")
                    self.show_request(text)
                    await self.stop("voice", since)
                    return
                elif verdict != "change":
                    if verdict == "unsure" and self.routed is not None:
                        # Note (Jiaxin Deng): "先别发" was read as said to someone else, and the mail went out after the
                        # real reply.
                        self.doubt(self.routed)
                    else:
                        pass
                    await self.broadcast({"type": "ignored", "text": text})
                    return
                else:
                    pass
            else:
                pass
            if replacement is None:
                if POLISH and not from_text:
                    text = await self.polish(text)
                    if not self.owns_question(question_id, pending):
                        return
                    await self.broadcast(self.transcript(text, False))
                if not from_text:
                    self.mark_speech_consumed(
                        "Clarification reply was already handled by voice."
                    )
                await self.answer_question(
                    question_id, text, publish_text=False, from_text=from_text
                )
                return
            elif self.question_replying is pending:
                return
            elif replacement:
                text = replacement
            else:
                self.show_request(text)
                text = ""
            owner = self.executor
            # Note (Jinyan): only an explicit replacement leaves the suspended task; ordinary answers need no router.
            if not text and not from_text:
                self.mark_speech_consumed("Task stopped (voice).")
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
        if self.user_paused and not answer_only:
            await final.wait()
            if self.pending is not asyncio.current_task():
                return
            elif await self.takes_request(text, from_text=from_text) is not None:
                return
            else:
                pass
        else:
            pass
        if self.paused_change and self.locked_task() is not None:
            resume = RESUME_PREVIOUS_TASK.fullmatch(in_simplified(text.strip()))
            if resume or YES_WORDS.fullmatch(in_simplified(text)):
                await final.wait()
                if self.pending is not asyncio.current_task():
                    return
                await self.commit_transcript(text, partial)
                if self.pending is not asyncio.current_task():
                    return
                if resume:
                    self.paused_change = False
                    message = (
                        "继续原任务。"
                        if CJK_CHARACTER.search(text)
                        else "Resuming the original task."
                    )
                else:
                    message = paused_task_instruction(bool(CJK_CHARACTER.search(text)))
                self.show_request(text)
                await self.broadcast(
                    {
                        "type": "assistant_message",
                        "kind": "progress",
                        "requested": True,
                        "text": message,
                    }
                )
                return
            else:
                pass
        else:
            pass
        is_offered = False
        from_offer, said_yes = False, ""
        task_from_text = from_text
        if self.offer is not None and self.is_same_conversation():
            await final.wait()
            if self.pending is not asyncio.current_task():
                return
            if self.is_same_conversation():
                is_offered = self.offer is self.speech_offer
                accepted = self.accepted_offer(text)
                if accepted is not None:
                    from_offer, said_yes = True, text
                    text = accepted.text
                    task_from_text = accepted.from_text
                else:
                    pass
            else:
                pass
        else:
            pass
        if answer_only or not await self.dictate(
            text, since, final, partial=partial, from_text=from_text
        ):
            if not from_text and self.front_delegate_ready and self.front is not None:
                self.clear_consumed_speech()
                await self.broadcast({"type": "ignored", "text": text})
                return
            if (
                not from_text
                and not is_offered
                and not from_offer
                and not self.paused_change
                and self.held_change is None
                and recovery is None
                and (check := MIC_CHECK.fullmatch(in_simplified(text)))
                # “听到了吗” can be a follow-up to someone else. It needs a name even while idle.
                and (
                    check["name"]
                    or (
                        not check["followup"]
                        and (self.task is None or self.task.done())
                    )
                )
            ):
                # Only acknowledge the final words. A longer utterance can still be a request.
                await final.wait()
                if self.pending is not asyncio.current_task():
                    return
                else:
                    self.pending_audio = b""
                await self.commit_transcript(text, partial or progress is not None)
                if (
                    self.pending is asyncio.current_task()
                    and self.is_same_conversation()
                    and self.pending_confirm is None
                    and self.pending_question is None
                ):
                    self.show_request(text)
                    await self.broadcast(
                        {
                            "type": "assistant_message",
                            "kind": "mic_check",
                            "requested": True,
                            "text": "听到了。" if check["chinese"] else "I heard you.",
                        }
                    )
                else:
                    pass
                return
            elif (
                not (from_text or is_offered or from_offer or answer_only)
                and (speech := self.first_words.task_speech()) is not None
            ):
                if (
                    partial
                    and self.pending is asyncio.current_task()
                    and self.is_same_conversation()
                ):
                    # Note (Zihao Wang): the first pause may supply a correction before the next screen request.
                    await self.first_words.hear(
                        text, is_final=False, voice_checked=True
                    )
                else:
                    pass
                await final.wait()
                if (
                    self.pending is not asyncio.current_task()
                    or not self.is_same_conversation()
                    or self.first_words.task_speech() is not speech
                ):
                    return
                else:
                    pass
                await self.commit_transcript(text, partial or progress is not None)
                if (
                    self.pending is asyncio.current_task()
                    and self.is_same_conversation()
                    and self.first_words.task_speech() is speech
                ):
                    self.pending_audio = b""
                    record_transcript(speech, text)
                else:
                    pass
                return
            elif progress is None:
                await self.broadcast({"type": "phase", "phase": "routing"})
            else:
                pass
            started = time.perf_counter()
            page = self.tabs.page
            self.request_target = self.input_target if DESKTOP else (page, page.url)
            typing_target = None if DESKTOP or CLIENT else self.tabs.typing_target
            is_same_window = self.is_typed_window()
            is_busy = self.task is not None and not self.task.done()
            if recovery is not None and not self.owns_question(question_id, recovery):
                return
            else:
                pass
            locked, state = self.locked_task(), self.task_progress
            if self.held_change is not None:
                locked = self.held_change.planning
                is_busy = True
            else:
                pass
            recent = self.memory.recent_lines()
            # note (XXXXRT666): The dictation prompt does not ask whether to leave out earlier requests.
            # The router reads the whole session when the task is over; with Listen Ahead the request still
            # has the earlier ones, as a draft may be planned before the router answers.
            reads_session = self.is_over() and not (
                is_same_window and is_dictating(recent)
            )
            may_stand_alone = reads_session and self.may_stand_alone()
            executor = run = None
            first_step = None
            # Note (Jiaxin Deng): a request spoken mid-task would be planned on the old task's screen; m_correction_en
            # failed 3/7 that way.
            if (
                SPECULATE
                and not CLIENT
                and not (MACOS and self.listen_ahead)
                and progress is None
                and instant(text) is None
                and not is_busy
            ):
                # Note (Jiaxin Deng): the speculative run may act only after begin_task, and its events wait for
                # adoption too, so a discarded run leaves no trace in the memory or the client.
                # The session is read now: once the request is adopted, it has the request too.
                memory = deepcopy(self.memory)
                planned = self.look_task(
                    text, alone=may_stand_alone, from_text=task_from_text
                )

                async def polished(heard: str = text) -> str:
                    if polishing:
                        words = await polishing
                        return self.look_task(
                            words,
                            alone=may_stand_alone,
                            memory=memory,
                            heard=heard,
                            from_text=task_from_text,
                        )
                    else:
                        return planned

                first_step = FirstStep(self, text, planned, polished)
                executor, run = first_step.executor, first_step.run
                if self.listen_ahead:
                    executor.drafted = asyncio.get_running_loop().create_future()
                else:
                    pass
            # Note (Jiaxin Deng): the router gets the words as heard, so a stop never waits for this.
            is_command = not (from_text or from_offer or answer_only)
            known = instant(text)
            polishing = (
                asyncio.create_task(self.polish(text))
                if POLISH
                and is_command
                and (known is None or known["action"] in ("type_text", "look"))
                else None
            )
            try:
                if STYLE == "tick" and QUESTION_FILLER.fullmatch(in_simplified(text)):
                    routing = known_route("ignore")
                elif STYLE == "tick" and not is_busy:
                    routing = known_route("look")
                elif locked is not None:
                    self.judging = asyncio.current_task()
                    routing = self.route_during_task(
                        text,
                        locked,
                        final,
                        resume_question=recovery is not None,
                        limit_s=None if from_text else HEARD_LIMIT_S,
                    )
                else:
                    routing = route_request(
                        self.http,
                        EXECUTOR_URL,
                        EXECUTOR_MODEL,
                        text,
                        self.memory.lines() if reads_session else recent,
                        await self.screen_for_router(),
                        VOCABULARY,
                        EXECUTOR_REASONING,
                        is_same_window,
                        **({"allow_stop": True} if is_busy else {}),
                        **self.requests_said(),
                    )
                draft = None
                try:
                    # Note (Zihao Wang): accepting a draft skips the router, which alone can choose progress.
                    if self.listen_ahead and locked is None:
                        draft, route = await self.listen_ahead.route(text, routing)
                    else:
                        route = await routing
                except httpx.HTTPError as exc:
                    if STYLE != "tick":
                        raise
                    else:
                        # note (XXXXRT666): the tick style also runs without a router; words during a task are then a new request.
                        logger.warning(
                            f"No router to judge words during a task: {exc!r}"
                        )
                        route = {"action": "look"}
                except ValueError:
                    # A reply that cannot be read is a reply too.
                    await self.model_answered("router")
                    raise
                if STYLE == "tick" and route["action"] not in NO_REQUEST:
                    route = {"action": "look"}
                else:
                    pass
                if route["action"] == "stop" and not VOICE_STOPS and recovery is None:
                    route = {"action": "ignore", "reason": "stop_word"}
                else:
                    pass
                if MACOS and route["action"] != "look":
                    self.close_screen()
                if (
                    route["action"] not in ("look", "stop")
                    and self.judging is asyncio.current_task()
                ):
                    self.judging = None
                else:
                    pass
                # Note (Zihao Wang): sending models_ready or a transcript may block until the next utterance starts.
                if (
                    route["action"] == "progress"
                    and self.pending is asyncio.current_task()
                ):
                    self.pending_audio = b""
                else:
                    pass
                # A request that came before warm-up ended is the first that the router answers.
                await self.model_answered("router")
                heard = text
                # Dictation mode polishes the words that it types itself.
                if polishing and route["action"] not in (
                    "stop",
                    "ignore",
                    "progress",
                    "resume",
                    "start_dictation_mode",
                ):
                    text = await polishing
                    partial = partial or text != heard
                    if route["action"] == "type_text" and text != heard:
                        # The router took the text to type out of the words as heard.
                        route = await route_request(
                            self.http,
                            EXECUTOR_URL,
                            EXECUTOR_MODEL,
                            text,
                            recent,
                            await self.screen_for_router(),
                            VOCABULARY,
                            EXECUTOR_REASONING,
                            is_same_window,
                            **self.requests_said(),
                        )
                        if route["action"] != "type_text":
                            route = {"action": "look"}
                # A late reply after cancellation must not wait for a discarded utterance.
                if self.pending is not asyncio.current_task():
                    return
                route_ready_ns = time.monotonic_ns()
                route_ms = (time.perf_counter() - started) * 1000
                self.record("route_ms", route_ms)
                await self.broadcast(
                    {
                        "type": "routing_timing",
                        "elapsed_ms": route_ms,
                        "started_ns": route_ready_ns - int(route_ms * 1e6),
                        "completed_ns": route_ready_ns,
                    }
                )
                if progress is not None:
                    await self.broadcast(transcript)
                    if self.pending is not asyncio.current_task():
                        return
                    else:
                        pass
                else:
                    pass
                # Nothing takes effect on a partial utterance: the user may still be talking.
                await final.wait()
                if self.pending is not asyncio.current_task():
                    return
                await self.commit_transcript(text, partial)
                if self.pending is not asyncio.current_task():
                    return
                if recovery is not None and not self.owns_question(
                    question_id, recovery
                ):
                    return
                elif recovery is not None and route["action"] in ("resume", "stop"):
                    if not from_text:
                        self.mark_speech_consumed(
                            "Recovery reply was already handled by voice."
                        )
                    else:
                        pass
                    await self.answer_question(
                        question_id,
                        text,
                        publish_text=False,
                        resume_decision=route["action"] == "resume",
                    )
                    return
                elif answer_only or route["action"] == "resume":
                    return
                else:
                    pass
                if (
                    (from_offer or locked is not None)
                    and route["action"] != "stop"
                    and not self.is_same_conversation()
                ):
                    return
                else:
                    pass
                if (
                    not from_text
                    and route["action"] in ("ignore", "other")
                    and locked is not None
                    and locked is self.locked_task()
                    and not self.paused_change
                    and self.held_change is None
                    and self.pending_confirm is None
                    and self.pending_question is None
                    and not is_offered
                    and (question := DIRECT_QUESTION.fullmatch(text))
                ):
                    # The words are final. Let the executor work while the next utterance can still cancel this answer.
                    self.pending_audio = b""
                    self.release(answering=True)
                    answer = await answer_side_question(
                        self.http,
                        EXECUTOR_URL,
                        EXECUTOR_MODEL,
                        question[1],
                        EXECUTOR_REASONING,
                    )
                    if (
                        self.pending is not asyncio.current_task()
                        or not self.is_same_conversation()
                    ):
                        return
                    elif (
                        answer
                        and self.pending_confirm is None
                        and self.pending_question is None
                    ):
                        self.show_request(text, as_heard=True)
                        await self.broadcast(
                            {
                                "type": "assistant_message",
                                "kind": "progress",
                                "requested": True,
                                "side_answer": True,
                                "text": answer,
                            }
                        )
                        return
                    elif answer:
                        self.show_request(text, as_heard=True)
                        await self.broadcast(
                            {
                                "type": "ignored",
                                "text": text,
                                "reason": "stale_progress",
                            }
                        )
                        return
                    else:
                        pass
                else:
                    pass
                if route["action"] == "progress":
                    self.show_request(text, as_heard=not from_text)
                    if self.paused_change and self.locked_task() is not None:
                        await self.broadcast(
                            {
                                "type": "assistant_message",
                                "kind": "progress",
                                "requested": True,
                                "text": paused_task_instruction(
                                    bool(CJK_CHARACTER.search(text))
                                ),
                            }
                        )
                    elif (
                        state is not None
                        and state is self.task_progress
                        and self.pending_confirm is None
                        and self.pending_question is None
                    ):
                        await self.broadcast(
                            {
                                "type": "assistant_message",
                                "kind": "progress",
                                "requested": True,
                                "snapshot": True,
                                "text": state.answer(
                                    chinese=bool(CJK_CHARACTER.search(text))
                                ),
                            }
                        )
                    else:
                        await self.broadcast(
                            {
                                "type": "ignored",
                                "text": text,
                                "reason": "stale_progress",
                            }
                        )
                    return
                elif route["action"] == "stop":
                    if (
                        not self.is_same_conversation()
                        and locked is not None
                        and self.task is not locked
                        and (
                            self.held_change is None
                            or self.held_change.planning is not locked
                        )
                    ):
                        return
                    else:
                        pass
                    if not from_text:
                        self.mark_speech_consumed("Task stopped (voice).")
                    else:
                        pass
                    self.show_request(text)
                    await self.stop("voice", since)
                    return
                elif route["action"] == "other":
                    if not self.is_same_conversation():
                        return
                    else:
                        pass
                    self.show_request(text)
                    await self.keep_for_later(
                        WaitingRequest(text, from_text=task_from_text),
                        is_over=self.is_ending(state),
                    )
                    return
                elif route["action"] == "ignore":
                    self.pending_text = None
                    # Note (Jiaxin Deng): never during a task, where answering words for someone else would disturb it.
                    if (
                        STYLE != "tick"
                        and not is_busy
                        and locked is None
                        and recovery is None
                        and not is_offered
                        and not from_offer
                        and not self.paused_change
                        and not (is_same_window and is_dictating(recent))
                        and self.pending_confirm is None
                        and self.pending_question is None
                    ):
                        if run:
                            first_step.end()
                        else:
                            pass
                        answer = await self.answer_when_spoken_to(text, recent)
                        if (
                            self.pending is not asyncio.current_task()
                            or not self.is_same_conversation()
                        ):
                            return
                        elif answer:
                            await self.begin_task(text, since, vision=False)
                            self.memory.record(EventKind.INSTRUCTION, text)
                            await self.broadcast(
                                {"type": "task", "text": text, "route": "reply"}
                            )
                            await self.finish_with(answer)
                            return
                        else:
                            pass
                    else:
                        pass
                    event = {"type": "ignored", "text": text, "from_text": from_text}
                    if "reason" in route:
                        await self.broadcast(event | {"reason": route["reason"]})
                        self.show_request(text)
                    else:
                        await self.broadcast(event)
                    if (
                        is_offered
                        and self.offer is None
                        and self.is_same_conversation()
                    ):
                        await self.ask_about_waiting()
                    else:
                        pass
                    return
                elif route["action"] == "start_dictation_mode":
                    await self.dictate(
                        text,
                        since,
                        final,
                        opening=route["text"],
                        from_text=from_text,
                    )
                    return
                if (
                    route["action"] == "switch_tab"
                    and known == route
                    and (self.task is None or self.task.done())
                    and self.held_change is None
                ):
                    # Note (XXXXRT666): Resolve the user's number after the utterance ends. A model's number belongs to the tabs it saw.
                    self.tabs.follow()
                else:
                    pass
                if route["action"] == "switch_tab" and not (
                    1 <= route["index"] <= len(self.tabs.pages)
                ):
                    # Note (Jiaxin Deng): an error would end the task; the model that sees the tabs can say that
                    # this one is missing.
                    route = {"action": "look"}
                else:
                    pass
                look = route["action"] == "look"
                corrections = self.held_change.words if self.held_change else []
                if locked is not None and not locked.done():
                    earlier = self.task_words + corrections
                else:
                    earlier = []
                alone = may_stand_alone and route.get("alone", False)
                # A step planned on a window that is no longer in front would be cancelled; plan again instead. So is a
                # step that was planned without the earlier requests and needs them.
                if run and (
                    (DESKTOP and first_step.place_now() != first_step.place)
                    or (look and may_stand_alone and not alone)
                ):
                    first_step.end()
                    await asyncio.gather(run, return_exceptions=True)
                    executor = run = None
                # Note (Runtong Zhong): only the router can ignore a correction in tick mode. The policy never calls accept_request.
                staged = look and bool(earlier) and run is None and STYLE != "tick"
                task_adopted = False
                # The part that these words are, which newer parts take the place of while the change is planned.
                part = (
                    self.routed
                    if self.routed and self.routed.job is asyncio.current_task()
                    else None
                )
                said = part.begun if part else time.monotonic()
                previous_memory, request_number = None, None
                task = ""

                async def activate() -> None:
                    nonlocal task_adopted, previous_memory, request_number, task
                    if staged:
                        while not executor.may_act.is_set():
                            await executor.may_act.wait()
                        if (
                            executor.stopped.is_set()
                            or self.pending is not asyncio.current_task()
                        ):
                            raise asyncio.CancelledError
                        else:
                            self.pending_change = None
                        if change.previous is not None:
                            change.previous.cancel()
                            change.previous = None
                        else:
                            pass
                    else:
                        pass
                    # Note (Jiaxin Deng): a clear order takes the place of what was in doubt before it, here where it
                    # acts. Words heard while it was planned stay: "先别发", unsure, was cleared and the Send went out.
                    later = [
                        doubted for doubted in self.doubted if doubted[0].begun > said
                    ]
                    await self.begin_task(
                        text,
                        since,
                        vision=look,
                        executor=executor if look else None,
                        draft=draft,
                        click_count=route.get("click_count") if look else None,
                    )
                    if look:
                        self.task_words = [*earlier, text]
                    else:
                        pass
                    if not staged and (not run or draft is not None):
                        task = self.look_task(
                            text,
                            earlier,
                            alone=alone,
                            heard=heard,
                            from_text=task_from_text,
                        )
                    else:
                        pass
                    previous_memory = deepcopy(self.memory) if look else None
                    self.memory.record(
                        EventKind.INSTRUCTION, "\n".join([*corrections, text])
                    )
                    request_number = self.memory.request_number
                    if look:
                        self.task_progress = TaskProgress(desktop=DESKTOP)
                    else:
                        pass
                    if route["action"] == "type_text":
                        self.typed_target = self.request_target
                    else:
                        pass
                    task_adopted = True
                    self.doubted = [
                        *later,
                        *(
                            doubted
                            for doubted in self.doubted
                            if doubted[0].begun > said
                            and all(doubted[0] is not kept for kept, since in later)
                        ),
                    ]
                    await self.broadcast(
                        {"type": "task", "text": text, "route": route["action"]}
                    )
                    if from_offer:
                        # The request has waited since it was said.
                        self.show_request(said_yes)
                    else:
                        pass
                    if look:
                        await self.broadcast({"type": "phase", "phase": "observing"})
                    else:
                        pass
                    if self.user_paused:
                        await self.broadcast({"type": "paused", "text": ""})
                    else:
                        pass

                if staged:
                    failure = None

                    async def emit_candidate(event: dict) -> None:
                        nonlocal failure
                        if task_adopted:
                            await self.on_executor_event(event)
                        elif event["type"] == "done":
                            failure = event.get("answer")
                        else:
                            pass

                    executor = self.make_executor(True, emit_candidate)
                    executor.chinese = bool(CJK_CHARACTER.search(text))
                    executor.accept_request = activate
                    executor.click_count = route.get("click_count")
                    executor.screen = None
                    task = self.look_task(
                        text,
                        earlier,
                        superseding=True,
                        heard=heard,
                        from_text=task_from_text,
                    )
                    # Note (rickymao-apple): the executor can still reject the new words as a remark.
                    self.judging = None
                    change = self.pending_change = TaskChange(
                        previous=self.held_change,
                        planning=asyncio.current_task(),
                        executor=executor,
                        words=[*corrections, text],
                        typed_text=self.pending_text,
                        request_id=REQUEST_ID.get(),
                    )
                    self.held_change = None
                    outcome = None
                    if not self.composing:
                        executor.may_act.set()
                    else:
                        pass
                    # Words heard beside the task, not typed and no answer to a question of SGLive.
                    is_aside = (
                        part is not None and not from_text and question_id is None
                    )
                    try:
                        try:
                            outcome = await self.run_task(executor, executor.run(task))
                        except (httpx.HTTPError, anthropic.APIError, ValueError) as exc:
                            if task_adopted or not is_aside:
                                raise
                            else:
                                logger.warning(
                                    f"A change heard during a task was not planned ({type(exc).__name__})"
                                )
                        finally:
                            # Ignore and failure also wait while newer words are being judged or planned.
                            while (
                                not task_adopted
                                and self.pending is not asyncio.current_task()
                            ):
                                if (
                                    executor.may_act.is_set()
                                    or executor.stopped.is_set()
                                    or asyncio.current_task().cancelling()
                                ):
                                    raise asyncio.CancelledError
                                else:
                                    await executor.may_act.wait()
                    finally:
                        if not task_adopted:
                            executor.stopped.set()
                            if change.previous is None:
                                pass
                            elif (
                                outcome is IGNORED
                                and self.pending is asyncio.current_task()
                            ):
                                self.held_change = change.previous
                            else:
                                change.previous.cancel()
                        else:
                            pass
                        if self.pending_executor is executor:
                            self.pending_change = None
                        else:
                            pass
                    if not task_adopted:
                        if self.pending is not asyncio.current_task():
                            raise asyncio.CancelledError
                        elif outcome is IGNORED or is_aside:
                            if part is not None:
                                # Note (Jiaxin Deng): the router read an order and the planner a remark, so nobody
                                # knows. "等等，不对。" ended here as ignored, and the Send went out, 2 rounds of 10.
                                # Note (Jiaxin Deng): nor when the plan fails. That paused the task at once, and a video
                                # beside a rate limited planner stopped a task that sends nothing again and again.
                                self.doubt(part)
                            else:
                                pass
                            await self.broadcast(
                                {
                                    "type": "ignored",
                                    "text": text,
                                    "from_text": from_text,
                                }
                            )
                        else:
                            raise ValueError(failure or "The change was not confirmed")
                        return
                    else:
                        pass
                else:
                    await activate()

                if look:
                    if not staged:
                        if draft is not None and self.listen_ahead is not None:
                            note = await self.listen_ahead.perform(
                                self.executor, draft, settle=not run
                            )
                            task += note
                        else:
                            pass
                        if run:
                            first_step.adopt()
                            if executor.drafted:
                                executor.drafted.set_result(
                                    draft.action if draft and draft.used else None
                                )
                        try:
                            outcome = await self.run_task(
                                self.executor, run or self.executor.run(task)
                            )
                        except (httpx.HTTPError, anthropic.APIError, ValueError):
                            if not (run and draft and draft.used) or executor.metrics:
                                raise
                            # Note (Jiaxin Deng): the speculative request failed after the draft had acted, so the rest of the request is planned again instead of being lost.
                            executor.drafted = executor.prefill = None
                            executor.messages.clear()
                            await executor.settle("", [], None, None)
                            outcome = await self.run_task(executor, executor.run(task))
                    else:
                        pass
                    # The router can take a question to SGLive for one about the screen, and the executor then ignores it.
                    answer = (
                        await self.answer_when_spoken_to(text, recent)
                        if outcome is IGNORED
                        and not staged
                        and not earlier
                        and not (draft and draft.used)
                        and not (is_same_window and is_dictating(recent))
                        and STYLE != "tick"
                        else None
                    )
                    if answer:
                        await self.finish_with(answer)
                    elif outcome is IGNORED:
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
                        pass
                    if self.offer is None:
                        await self.ask_about_waiting()
                    else:
                        pass
                else:
                    if route["action"] == "type_text" and typing_target is not None:
                        await self.fast(route, route_ms, key_target=typing_target)
                    else:
                        await self.fast(route, route_ms)
                    if (
                        is_offered
                        and self.offer is None
                        and self.is_same_conversation()
                    ):
                        await self.ask_about_waiting()
                    else:
                        pass
            finally:
                if polishing:
                    polishing.cancel()
                    await asyncio.gather(polishing, return_exceptions=True)
                if run:
                    first_step.end()
                    await asyncio.gather(run, return_exceptions=True)

    def may_stand_alone(self) -> bool:
        """Whether the router's word counts on whether the next request needs the earlier ones; otherwise it is given them."""
        return self.listen_ahead is None and self.is_over()

    def is_over(self) -> bool:
        """Whether no task or held change goes on, so that the session so far is settled."""
        is_busy = self.task is not None and not self.task.done()
        return self.memory.is_settled and not is_busy and self.held_change is None

    @staticmethod
    def record_cut_off(memory: SessionMemory, old: Executor | None) -> None:
        if old is not None and old.cut_off_action is not None:
            step = action_words(old.cut_off_action)
            memory.record(
                EventKind.ACTION, f"CUT OFF, may have been done: {step}"[:200]
            )
        else:
            pass

    def look_task(
        self,
        text: str,
        earlier: list[str] | None = None,
        *,
        alone: bool = False,
        from_text: bool = False,
        superseding: bool = False,
        memory: SessionMemory | None = None,
        heard: str | None = None,
    ) -> str:
        """alone: the words need no earlier request, so the prompt is that of a first request.
        heard: the words before they were polished.

        In a session of 36 unrelated tasks, Qwen3.8-27B finished 29% of them with the earlier requests in the prompt and
        47% without. Shorter or reworded earlier requests were not shown to help.
        """
        if STYLE == "tick":
            # note (luojiaxuan): the tick policy reads the request as its task, word for word.
            return text
        else:
            pass
        # Note (rickymao-apple): the planner must see the old task as interrupted, but ignore or failure can still leave it running.
        if superseding:
            memory = deepcopy(self.memory)
            self.record_cut_off(memory, self.executor)
            memory.record(EventKind.INTERRUPTION, "superseded")
        elif memory is None:
            memory = self.memory
        else:
            pass
        # note (XinhhD): A memory entry can span several lines, including quoted speakers in an answer.
        entries = memory.lines()
        context = [] if alone else entries
        self.record("context_characters", len("\n".join(context)))
        if earlier:
            note = self.change_note(earlier)
        elif (
            not alone
            and memory.events
            and memory.events[-1].kind == EventKind.INTERRUPTION
            and memory.events[-1].text in USER_STOPS
        ):
            note = (
                "The user stopped the previous task. You can still use its facts and the actions already taken. "
                "Do only what the user now asks. Do not carry out unfinished steps unless explicitly asked to resume."
            )
        else:
            note = self.revision_note(context)
        if from_text:
            return f'{self.look_head(context)}{text}"\n({note})'
        names = [name.strip() for name in VOCABULARY.split(",") if name.strip()]
        # The session also holds what the executor typed, and a name it got wrong must not count as heard.
        said = [entry for entry in entries if entry.startswith("User")]
        known = [name for name in names if name in "\n".join([*said, text])]
        examples = VOCABULARY
        if known:
            # Note (Jiaxin Deng): with only the list, Qwen typed SGLang for every SGLive that was heard right (30/30).
            others = [name for name in names if name not in known]
            examples = f"{', '.join(known + others)}; already spelled right: {', '.join(known)}"
        if heard is not None and heard != text:
            # Note (Jiaxin Deng): "send it, no, don't" was sometimes polished to "Send it.", so the words as heard say what
            # to do, and the polished ones how it is spelled.
            note = f'{note} The same words, cleaned up: "{text}". Take names and any text to type from there.'.strip()
            text = heard
        else:
            pass
        return f'{self.look_head(context)}{text}"\n(Speech transcript; fix misheard names, for example {examples}. {note})'

    async def polish(self, text: str) -> str:
        """The words as a dictation would have written them, or as they were heard."""
        started = time.perf_counter()
        try:
            async with (
                asyncio.timeout(POLISH_TIMEOUT_S),
                model_call("polish") as call_id,
            ):
                reply = await self.http.post(
                    f"{ASR_URL}/polish",
                    json={"text": text},
                    headers={"X-Request-Id": call_id},
                )
                cleaned = reply.raise_for_status().json()["text"]
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError) as error:
            # The address can hold a secret, so the log gets only the kind of error.
            logging.warning(
                f"A request is done as it was heard: polishing failed ({type(error).__name__})"
            )
            return text
        self.record("polish_ms", (time.perf_counter() - started) * 1000)
        return cleaned.strip() or text

    def look_head(self, entries: list[str] | None = None) -> str:
        """The part of look_task that is known before the user has said anything."""
        lines = self.memory.lines() if entries is None else entries
        context = "\n".join(lines) or "(nothing yet)"
        return f'Session so far:\n{context}\nThe user now says: "'

    @staticmethod
    def change_note(earlier: list[str]) -> str:
        words = "; ".join(f'"{request}"' for request in earlier)
        return (
            f"The new words belong to the task you were doing. The user asked for it in these words, oldest first: {words}. "
            "Do the whole task: where the words differ, the later ones win, and every other part still holds. If the new "
            "words give it up for something else, do only that. Start from the current state of the screen."
        )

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

    async def dictate(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        partial: bool = False,
        opening: str | None = None,
        from_text: bool = False,
    ) -> bool:
        """Handles an utterance that starts, continues or ends dictation mode; False when it is none of these.

        opening is the text to type after a start command that the router recognized.
        """
        # Note (Jiaxin Deng): each task of the client begins with the phrase, also while the mode is still on.
        if opening is None and (CLIENT or not self.dictating):
            match = match_dictation_start(text)
            opening = text[match.start(1) : match.end(1)] if match else None
        else:
            pass
        entering = opening is not None
        if not self.dictating and not entering:
            return False
        words = opening if entering else text
        before_end = await self.before_dictation_end(words)
        leaving = before_end is not None
        words = (before_end if leaving else words).strip()
        key = editing_key(words.rstrip(",， ") if leaving else words)
        if POLISH and not from_text and words and key is None:
            heard, said = text, words
            words = await self.polish(said)
            text = heard.replace(said, words)
            partial = partial or text != heard
        await final.wait()
        await self.commit_transcript(text, partial)
        if self.pending is not asyncio.current_task():
            raise asyncio.CancelledError
        if not from_text:
            self.mark_speech_consumed("Dictation was already handled by voice.")
        self.show_request(text)
        target = (
            self.tabs.typing_target if self.tabs and not (CLIENT or DESKTOP) else None
        )
        if entering:
            await self.begin_task(text, since, vision=False)
            self.dictating = True
        text = words
        if entering:
            await self.broadcast(
                {"type": "dictation", "on": True, "typing": bool(text)}
            )
        turn = self.dictation_turn
        if turn is not None and turn.job is not asyncio.current_task():
            turn = None
        try:
            untyped = None
            if not text:
                if turn is not None:
                    turn.completed = True
                return True
            elif not entering:
                if (
                    self.task
                    and not self.task.done()
                    and not self.task.cancelling()
                    and self.executor
                    and not self.executor.stopped.is_set()
                ):
                    untyped = self.executor.untyped_dictation
                await self.begin_task(text, since, vision=False)
            else:
                pass
            self.memory.record(
                (
                    EventKind.INSTRUCTION
                    if key and key != "Enter"
                    else EventKind.DICTATION
                ),
                text,
            )
            # Only words still waiting for focus can be transferred to the next utterance.
            actions = []
            if untyped and (key or untyped[0] == target):
                target, actions = untyped
            if key:
                actions.append({"action": "press_key", "key": key})
            else:
                if actions and actions[-1]["action"] == "type_text":
                    text = actions.pop()["text"] + text
                actions.append({"action": "type_text", "text": text})
            if target is None or not self.executor:
                await self.fast(actions[0], 0.0)
                return True
            while actions:
                action = actions[0]
                if action["action"] == "type_text":
                    self.executor.untyped_dictation = target, actions
                if not await self.fast(
                    action, 0.0, more=len(actions) > 1, key_target=target
                ):
                    break
                actions.pop(0)
            if turn is not None:
                turn.completed = not actions
        finally:
            if leaving and self.dictating:
                self.dictating, self.typed_target = False, None
                await self.broadcast({"type": "dictation", "on": False})
            else:
                pass
        return True

    async def screen_for_router(self) -> str:
        """The tabs, or the page of a single one: the router gets no screenshot and dropped requests that fit the page."""
        if tabs := await self.tabs.describe():
            return tabs
        page = self.tabs.page
        title = await self.tabs.title(page, for_router=True)
        if self.tabs.page is not page:
            return await self.tabs.describe()
        else:
            return f"Open page: {title[:MAX_TITLE_LENGTH]}" if title else ""

    async def before_dictation_end(self, text: str) -> str | None:
        """The words to type before a command that ends dictation mode; None when there is no such command."""
        simplified = in_simplified(text)
        if leaving := DICTATION_OFF.search(simplified.replace("\u00a0", " ")):
            return text[: leaving.start()]
        elif not DICTATION_MENTION.search(simplified):
            return None
        else:
            pass
        started = time.perf_counter()
        try:
            async with asyncio.timeout(DICTATION_ROUTE_TIMEOUT_S):
                route = await route_request(
                    self.http,
                    EXECUTOR_URL,
                    EXECUTOR_MODEL,
                    text,
                    self.memory.recent_lines(),
                    "",
                    VOCABULARY,
                    EXECUTOR_REASONING,
                    is_dictation_mode=True,
                )
        except (httpx.HTTPError, TimeoutError):
            # Without an answer the words are typed, as if they only mentioned dictation.
            return None
        except ValueError:
            # So are they after a reply that cannot be read, which is a reply too.
            await self.model_answered("router")
            return None
        await self.model_answered("router")
        self.record("route_ms", (time.perf_counter() - started) * 1000)
        return route["text"] if route["action"] == "stop_dictation_mode" else None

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
        self,
        action: dict,
        route_ms: float,
        *,
        more: bool = False,
        key_target: tuple[int, int] | None = None,
    ) -> bool | None:
        """Only continue a dictated edit after its preceding action succeeded."""
        if action["action"] == "press_key" and not DESKTOP:
            # note (shichangs): Routed keys bypass Executor.run. Keep confirmation handles until the key is sent or cancelled.
            async with self.executor.reading():
                return await self.run_fast(action, route_ms, more, key_target)
        else:
            return await self.run_fast(action, route_ms, more, key_target)

    async def run_fast(
        self,
        action: dict,
        route_ms: float,
        more: bool,
        key_target: tuple[int, int] | None,
    ) -> bool | None:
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
        if not await self.executor.allowed(action, target, focus, None, self.dictating):
            return
        started = time.perf_counter()
        result = {"status": "succeeded"}
        answer = ""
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
            elif kind in ("set_system_volume", "adjust_system_volume"):
                volume_percent = page.set_system_volume(
                    action["percent"], relative=kind == "adjust_system_volume"
                )
                result["volume_percent"] = volume_percent
                answer = (
                    f"当前系统音量为 {volume_percent}%。"
                    if CJK_CHARACTER.search(self.task_text or "")
                    else f"System volume is {volume_percent}%."
                )
            elif kind == "set_system_mute":
                muted = page.set_system_mute(action["state"] == "muted")
                result["muted"] = muted
                if CJK_CHARACTER.search(self.task_text or ""):
                    answer = "系统已静音。" if muted else "已取消系统静音。"
                else:
                    answer = (
                        "System audio is muted."
                        if muted
                        else "System audio is unmuted."
                    )
            elif MACOS:
                if self.executor.stopped.is_set() or not self.executor.may_act.is_set():
                    return
                try:
                    await page.act(
                        target,
                        action,
                        may_act=self.executor.may_act,
                        stopped=self.executor.stopped,
                        expected_hits=self.executor.approved_desktop_hits,
                        expected_text_focus=self.executor.approved_desktop_text_focus,
                        accept_rebuilt_field=self.executor.approved_rebuilt_field,
                    )
                except Unanswered as exc:
                    # Note (Jiaxin Deng): a slow app still comes to the front by itself; unanswered typing stays an error.
                    if kind != "open_app":
                        raise
                    result = {"status": "uncertain", "message": str(exc)}
            elif kind == "type_text":
                executor = self.executor
                try:
                    if not DESKTOP:
                        target = key_target or executor.tabs.typing_target
                        limits = []
                        generation = executor.may_act.generation
                        # Note (tyui99): give autofocus time to settle; some pages intentionally take keys on BODY.
                        try:
                            async with asyncio.timeout(0.6):
                                while executor.may_act.is_set():
                                    try:
                                        limits = await executor.focused_field_limits()
                                    except PlaywrightError:
                                        limits = []
                                    if limits and limits[0]:
                                        break
                                    else:
                                        await asyncio.sleep(0.02)
                        except TimeoutError:
                            pass
                        while executor.typing_paused_since(generation):
                            await executor.may_act.wait()
                            if executor.stopped.is_set():
                                break
                            elif not executor.may_act.is_set():
                                continue
                            else:
                                generation = executor.may_act.generation
                                limits = await executor.answered(
                                    executor.focused_field_limits()
                                )
                        if self.dictating:
                            use_field, time_field = True, False
                        else:
                            field = await executor.answered(
                                executor.read_pressed(
                                    "e=>[!!e&&(e.isContentEditable||e.matches('input:read-write,textarea:read-write')),"
                                    "e?.matches('input:read-write')?e.type:'']"
                                )
                            )
                            use_field = bool(field and field[0])
                            time_field = (
                                len(field) == 2 and field[1] in TIME_FIELD_FORMS
                            )
                        if executor.stopped.is_set():
                            return
                        pending = executor.untyped_dictation
                        if executor.tabs.typing_target != target or (
                            pending and pending[0] != target
                        ):
                            self.typed_target = None
                            answer = (
                                "页面已变化，这句话未输入。"
                                if CJK_CHARACTER.search(action["text"])
                                else "The page changed. This sentence was not typed."
                            )
                            result = {"status": "failed", "message": answer}
                        elif time_field:
                            if not await fill_time_field(
                                page, action["text"], routed_by=executor
                            ):
                                raise PlaywrightError(
                                    "The field changed before typing the date or time"
                                )
                            else:
                                pass
                        elif not use_field:
                            status = await executor.type_on_page(action["text"], target)
                            if status != "succeeded":
                                self.typed_target = None
                                chinese = self.speaks_chinese()
                                if status == "failed":
                                    answer = (
                                        "未输入文字，请先点击目标输入框。"
                                        if chinese
                                        else "Nothing was typed. Click the intended field to focus it, then try again."
                                    )
                                else:
                                    answer = (
                                        "未看到输入结果。请先检查页面，重试前点击目标输入框。"
                                        if chinese
                                        else "I couldn't verify the text. Check the page and click the intended field before retrying."
                                    )
                                result = {"status": status, "message": answer}
                            else:
                                pass
                        else:
                            try:
                                number = await executor.check_text_length(
                                    action["text"], mode="dictate", limits=limits
                                )
                            except TextTooLong:
                                if not await executor.type_across_fields(
                                    action["text"], append=True
                                ):
                                    raise
                                else:
                                    pass
                            else:
                                await executor.enter_text(action["text"], number=number)
                    else:
                        with executor.beside_user(target, action):
                            await executor.enter_text(action["text"])
                finally:
                    # note (0oSigma): A rejected phrase can outlive its field check. Only paused words may continue.
                    if executor.may_act.is_set():
                        executor.untyped_dictation = None
                    else:
                        pass
                    # note (Songyi Li): Stopping dictation can interrupt the disposal of iframe handles.
                    if executor.handles:
                        await asyncio.shield(executor.release())
                    else:
                        pass
            elif kind == "press_key":
                if key_target is not None and key_target != self.tabs.typing_target:
                    raise PlaywrightError("The page changed before the dictation key")
                async with released_on_cancel(page):
                    with self.executor.beside_user(target, action):
                        await press_shortcut(page, action["key"])
            elif kind == "open_app":
                with self.executor.beside_user(target, action):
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
            # Note (Zihao Wang): A timed-out input may have taken effect. Keep the attempt out of latency samples and its text out of the summary.
            status = "uncertain" if isinstance(exc, Unanswered) else "failed"
            if self.task is asyncio.current_task():
                self.task_steps.append(
                    {
                        "action": {"action": kind} if kind == "type_text" else action,
                        "status": status,
                        "step": action_details["step"],
                    }
                )
            else:
                pass
            await self.broadcast(
                {
                    "type": "action",
                    **action_details,
                    "action": action,
                    "t": time.time(),
                    "model_ms": route_ms,
                    "exec_ms": (time.perf_counter() - started) * 1000,
                    "prompt_tokens": None,
                    "status": status,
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
                **({"native_dispatch": page.dispatch_timing} if MACOS else {}),
                **result,
            }
        )
        if more and result["status"] == "succeeded":
            return True
        # Note (XXXXRT666): An unverified action alone reads like a successful dictation to the next request.
        unverified = (
            kind == "type_text" and not DESKTOP and result["status"] == "uncertain"
        )
        if unverified and self.task is asyncio.current_task():
            self.memory.record(EventKind.INTERRUPTION, answer)
        else:
            pass
        done = {
            "type": "done",
            "status": (
                "stuck" if result["status"] == "failed" or unverified else "completed"
            ),
            "answer": answer,
            "dictation": self.dictating,
        }
        await self.hooks.on_executor_event(done)
        await self.broadcast(done)
        return result["status"] == "succeeded"

    async def act_on_client(self, action: dict) -> tuple[str, str]:
        outcome, message = client_result(await self.tabs.page.act(action))
        if outcome == "user_spoke" and await self.executor.allowed(action, None):
            # Note (Jiaxin Deng): nothing was done and nothing was planned from the screen, so once more is safe.
            outcome, message = client_result(await self.tabs.page.act(action))
        return outcome, message
