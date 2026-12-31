"""Finds utterances in the microphone audio and transcribes them."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
import wave
from array import array
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import httpx
from gateway.config import settings
from gateway.executor.browser import NativeObservationInvalidated
from gateway.executor.checks import CAREFUL_WAIT_S, SpeechCheck
from gateway.executor.executor import (
    NATIVE_LISTEN_LOAD_ATTEMPTS,
    Executor,
    ScreenPrefill,
)
from gateway.executor.options import CLIENT, DESKTOP, MACOS, STYLE
from gateway.executor.requests import TURN, is_own_server, model_call, start_turn
from gateway.model_profiles import model_profile
from gateway.router import is_dictating
from gateway.session.failures import unheard_sentence
from gateway.session.options import (
    ASR_MODEL,
    ASR_URL,
    VISION_MODEL,
    VISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import in_simplified, is_stop, norm, only_vocabulary
from gateway.session.progress import CurrentProgress, TaskProgress
from gateway.session.speaker import Speakers
from playwright.async_api import Error as PlaywrightError

MIC_RATE = 16000
VAD_RMS = settings.vad_rms
TTS_BARGE_IN = settings.tts_barge_in
TTS_BARGE_IN_MIN_SECONDS = settings.tts_barge_in_min_seconds
# note (Haoling Pu): people talking nearby stay above VAD_RMS, so an utterance among them never ended. The window is 12 s of the page's 128 ms chunks, and its 6th quietest chunk falls between the user's own words. Both ratios were measured on recordings with 8 to 20 background talkers.
NOISE_WINDOW_CHUNKS = 94
NOISE_QUIETEST_CHUNKS = 6
SPEECH_START_TO_NOISE_RATIO = 8
SPEECH_CONTINUE_TO_NOISE_RATIO = 3
VAD_SILENCE_S = 0.6
VAD_TRACE = settings.vad_trace
# The trace and its utterances folder would otherwise be lost silently: their writers swallow OSError.
if VAD_TRACE:
    Path(VAD_TRACE).parent.mkdir(parents=True, exist_ok=True)
else:
    pass
# After this much silence the utterance is transcribed and its first step is computed speculatively; nothing is
# committed until VAD_SILENCE_S, and the work is thrown away if the user keeps talking.
VAD_EARLY_S = 0.25
# An utterance that already leads with more carried audio than this carries only that on, without its own sound, so
# steady noise cannot grow it without end and a long sentence is kept.
# Note (Jiaxin Deng): people pause inside long requests, and 12 s dropped what they said after that.
MAX_CARRIED_BYTES = 60 * 16000 * 2
# Note (Jiaxin Deng): people who talk on beside a task rarely pause, and one utterance of it all never got a verdict.
# A part cut out of its sentence read as an order, so it ends at the first short pause, and only without one at SEGMENT_S.
SEGMENT_FROM_S = 3.0
SEGMENT_S = 8.0
# Words shorter than this give the recognizer too little to hear a stop in.
CAREFUL_WORDS_S = 0.6
# During a task, a transcript or a verdict that takes longer is given up, so that it does not keep later words waiting.
HEARD_LIMIT_S = 5.0
# Note (Jiaxin Deng): how long words in doubt keep a send back. With 10 s a form went out 10.8 s after "等等，不对。".
# Without a limit the Send of 8 of 24 tasks beside talk with no word for SGLive asked, with 30 s of 2, with 20 s of none.
DOUBT_S = 20.0
# What follows a verdict, such as an answer about the progress, may keep later words waiting this long.
HEARD_JOB_LIMIT_S = 15.0
# Prefill the screen while the user speaks.
LISTEN_PREFILL = os.environ.get("LISTEN_PREFILL") == "1"
# Note (Jiaxin Deng): per utterance, so an animated page or a failing server cannot keep the GPU busy.
LISTEN_PREFILL_SENDS = 12
LISTEN_PREFILL_PERIOD_S = 0.125
LISTEN_STABLE_DWELL_S = 0.350
LISTEN_STREAM_FRESHNESS_S = 0.100


def trace(line: str) -> None:
    """VAD_TRACE is a debugging aid: a write that fails must not stop speech handling."""
    try:
        with open(VAD_TRACE, "a", encoding="utf-8") as file:
            file.write(f"{time.time():.3f} {line}\n")
    except OSError:
        pass


def level(pcm: bytes) -> float:
    samples = array("h", pcm)
    return (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5


@dataclass(kw_only=True)
class TaskChange:
    planning: asyncio.Task[None]
    executor: Executor
    words: list[str]
    typed_text: str | None
    request_id: str | None
    previous: TaskChange | None

    def cancel(self) -> list[asyncio.Task[None]]:
        # Note (rickymao-apple): stop the whole chain now, even when a planner is still waiting for its model.
        interrupted = []
        change: TaskChange | None = self
        while change is not None:
            change.executor.stopped.set()
            if change.planning is not asyncio.current_task():
                change.planning.cancel()
                interrupted.append(change.planning)
            else:
                pass
            change.previous, change = None, change.previous
        return interrupted


@dataclass(kw_only=True, eq=False)
class Heard:
    """A part of the speech, from its first sound until its words are routed."""

    # What was open when it began: its words answer nothing that came up later.
    progress: TaskProgress | None
    confirmation_id: int
    question_id: int | None
    conversation_generation: int
    # The bytes at its start that a job had already heard, before the user went on and cut that job off.
    lead: int
    # The line of the conversation that its final transcript writes or revises.
    caption: int | None
    # The part before it, when a long speech was cut between the two: these words go on from those.
    before: Heard | None
    transcript: dict | None = None
    audio: bytes = b""
    since: float = 0.0
    # When its first sound came, by time.monotonic().
    begun: float = field(default_factory=time.monotonic)
    text: str = ""
    job: asyncio.Task | None = None
    # The longest transcript of its beginning, which is judged when the transcript of all of it fails.
    partial: str = ""
    # The transcript of its words that began in a pause while older parts were still being judged, empty when it
    # failed, and the check of those words for a stop.
    ahead: asyncio.Task[str] | None = None
    ahead_check: asyncio.Task[None] | None = None
    # An order read in its words before all of it was judged, and those words, see Routing.route_during_task.
    early: tuple[str, str] | None = None
    # Every transcript of its beginning, also the ones that partial and early do not keep.
    readings: set[str] = field(default_factory=set)
    # All of its words so far were judged to be talk.
    is_talk: bool = False
    # Its words were not read or judged, so nobody knows whether they were a stop.
    is_lost: bool = False
    # Native prefill belongs to the whole utterance, including any carried parts.
    listen_mode: Literal["none", "prefill", "ahead"] = "none"
    listen_screen: ScreenPrefill | None = None
    listen_job: asyncio.Task | None = None
    listen_lease: tuple | None = None
    listen_cutoff: bool = False
    listen_started_at: float | None = None

    def cutoff_listen(self) -> None:
        self.listen_cutoff = True
        if self.listen_screen and self.listen_screen.sent:
            return
        self.cancel_listen()

    def cancel_listen(self) -> None:
        if self.listen_job:
            self.listen_job.cancel()
            self.listen_job = None
        if self.listen_screen:
            self.listen_screen.close()
            self.listen_screen = None

    def release_listen(self) -> None:
        self.listen_cutoff = True
        self.cancel_listen()
        lease, self.listen_lease = self.listen_lease, None
        if lease:
            page, generation = lease
            asyncio.create_task(page.stop_capture(generation))

    def take_listen_capture(self, page) -> int | None:
        lease = self.listen_lease
        if (
            not lease
            or lease[0] is not page
            or page.screen_stream.generation != lease[1]
        ):
            return None
        self.cutoff_listen()
        self.listen_lease = None
        return lease[1]

    def reclaim_listen_capture(self, executor, page) -> None:
        """Return a live capture to this utterance before replacing its executor."""
        generation = getattr(executor, "capture_generation", None)
        if (
            self.listen_mode == "prefill"
            and self.listen_lease is None
            and generation is not None
            and executor.page is page
            and page.screen_stream.generation == generation
        ):
            self.listen_lease = (page, generation)
            executor.capture_generation = None

    # Someone who did not ask for the task said it, so nothing in it counts.
    is_other_voice: bool = False

    @property
    def has_early_stop(self) -> bool:
        return self.early is not None and self.early[0] == "stop"

    def drop_ahead(self) -> None:
        """Its words went on or are dropped, so what was read of them ahead stands for nothing."""
        for task in (self.ahead, self.ahead_check):
            # The check that stops the task drops the parts itself, and has to finish the stop.
            if task is not None and task is not asyncio.current_task():
                task.cancel()
            else:
                pass
        self.ahead = self.ahead_check = None


class Speech:
    """The part of the gateway that listens."""

    held_audio: list[bytes]
    held_transcription: asyncio.Task[None] | None
    current_progress: CurrentProgress
    input_generation: int
    conversation_generation: int
    paused_change: bool
    speakers: Speakers

    def notify_speech_change(self) -> None:
        self.speech_event.set()
        self.speech_event = asyncio.Event()

    def has_undecided_words(self) -> bool:
        """Whether words that are over still wait for their transcript or verdict. They could be a stop."""
        return bool(self.heard) or bool(
            self.pending
            and (self.pending_text is None or self.checking_stop)
            and self.utterance_final is not None
            and self.utterance_final.is_set()
        )

    def drop_heard(self) -> None:
        """Forget the parts that wait for their turn. Nothing of them may act afterwards.

        The words of a task that was stopped, read ahead and back late, took the hold of the next task from its
        "stop" and let it go on their own ignore.
        """
        for part in self.heard:
            part.release_listen()
            part.drop_ahead()
        self.heard.clear()

    def drop_speech(self) -> None:
        """Forget an utterance that is cut off."""
        self.first_words.reset()
        if self.speech and self.hearing:
            self.hearing.release_listen()
        # Note (Jiaxin Deng): only of words still being said that no job reads. The job of a part awaits this
        # transcript, and without it would end with no verdict on words that may be a stop.
        if (
            self.hearing is not None
            and self.speech
            and (self.hearing.job is None or self.hearing.job.done())
        ):
            self.hearing.drop_ahead()
        else:
            pass
        if len(self.speech) > NOISE_WINDOW_CHUNKS - NOISE_QUIETEST_CHUNKS:
            self.chunk_rms_levels.clear()
        else:
            pass
        self.speech.clear()
        self.notify_speech_change()

    @property
    def pending_executor(self) -> Executor | None:
        return self.pending_change.executor if self.pending_change else None

    def cancel_held_change(self) -> None:
        if self.held_change is not None:
            self.held_change.cancel()
            self.held_change = None
        else:
            pass

    def note_input(self) -> None:
        self.input_generation += 1
        self.track_progress = (
            settings.task_progress
            and not settings.front_ws
            and (not DESKTOP or (MACOS and settings.native_client))
        )
        if DESKTOP and not CLIENT:
            self.input_target = self.tabs.page.foreground()
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )

    def hold_change(self) -> None:
        if self.pending_change is not None:
            # Note (rickymao-apple): neither executor can act while the judge decides whether the next words matter.
            self.pending_change.executor.may_act.clear()
            self.held_change, self.pending_change = self.pending_change, None
            self.pending = self.pending_text = None
            self.pending_audio = b""
        else:
            pass

    def cut_off_audio(self) -> bytes:
        """The audio of a request that new sound cuts off before it became a task: the speech that begins leads with it."""
        # Note (Jiaxin Deng): new sound used to drop an utterance still being transcribed or routed, so a sentence
        # followed by a cough or a game sound was never heard. Its audio now leads the next utterance.
        # Speech meant for one window must not be typed into another. Words to a running task belong to no window, and
        # the task itself changes the window in front.
        if not self.pending or self.pending_text is not None or self.heard:
            return b""
        else:
            pass
        moved = (
            DESKTOP
            and not CLIENT
            and (self.dictating or self.task is None or self.task.done())
            and self.tabs.page.foreground() != self.input_target
        )
        if moved or self.held_confirmation_id != self.confirmation_id:
            return b""
        elif self.hearing is None or self.hearing.lead <= MAX_CARRIED_BYTES:
            return self.pending_audio
        else:
            return self.pending_audio[: self.hearing.lead]

    def hold(
        self,
        *,
        keep_transcript: bool = False,
        source: Literal["text", "speech"] | None = None,
        preserve_listen: Heard | None = None,
    ) -> None:
        """Typing holds the task. Sound holds it only where no router judges the words against a task, see on_mic."""
        self.note_input()
        # Note (Zihao Wang): an utterance begun before a confirmation appeared must not answer it after recognition.
        self.held_progress = self.current_progress()
        if source is None:
            self.cancel_held_change()
        else:
            self.hold_change()
        # Note (Jiaxin Deng): a typed request that is being routed used to be dropped by any sound.
        if (
            self.pending
            and not keep_transcript
            and not (
                source == "speech" and (self.pending_text is not None or self.heard)
            )
        ):
            # Note (rickymao-apple): a cough carries the same words into the next verdict. Typing discards them.
            if self.judging is self.pending and (
                self.pending_text is not None
                or (self.utterance_final and self.utterance_final.is_set())
            ):
                self.cancel_held_change()
                self.paused_change = self.locked_task() is not None
            else:
                pass
            if (
                self.routed
                and self.routed.job is self.pending
                and self.routed is not preserve_listen
            ):
                self.routed.release_listen()
            self.pending.cancel()
            self.pending = None
            self.pending_text = None
            self.pending_change = None
        else:
            pass
        self.held_confirmation_id = self.confirmation_id
        self.checking_stop = keep_transcript
        if self.executor is None:
            pass
        else:
            self.executor.may_act.clear()
            if MACOS and not (
                preserve_listen
                and preserve_listen.listen_lease
                and preserve_listen.listen_lease[0] is self.tabs.page
                and preserve_listen.listen_lease[1]
                == self.tabs.page.screen_stream.generation
            ):
                asyncio.create_task(self.tabs.page.stop_capture())
            else:
                pass

    def hear(self, heard: Heard, final: asyncio.Event) -> None:
        """Starts the job that transcribes and routes a part of the speech. Nothing of it takes effect before final."""
        self.hold_change()
        self.held_progress = heard.progress
        self.held_confirmation_id = heard.confirmation_id
        self.checking_stop = heard.progress is not None
        self.utterance_final, self.pending_audio = final, heard.audio
        self.pending = asyncio.create_task(
            self.handle_utterance(
                heard.audio,
                heard.since,
                final,
                heard.lead,
                question_id=heard.question_id,
                conversation_generation=heard.conversation_generation,
                heard=heard,
            )
        )
        heard.job, heard.is_talk, heard.is_lost = self.pending, False, False

        def release_finished(job: asyncio.Task) -> None:
            if heard.job is job and not (
                job.cancelled()
                and self.hearing is heard
                and self.speech
                and not final.is_set()
            ):
                heard.release_listen()

        self.pending.add_done_callback(release_finished)
        heard.transcript = None
        self.routed = heard
        asyncio.get_running_loop().call_later(
            HEARD_JOB_LIMIT_S, self.give_up, self.pending
        )

    def give_up(self, job: asyncio.Task) -> None:
        """A job that is stuck during a task must not keep the words after it from being judged."""
        if (
            self.pending is job
            and self.pending_change is None
            and self.locked_task() not in (None, job)
        ):
            logging.warning("Words during a task were given up after a verdict")
            job.cancel()
            self.pending = None
            self.hear_next()
            self.release()
        else:
            pass

    def hear_next(self) -> None:
        """Parts that had to wait are judged one at a time, oldest first: self.pending is also the right to touch the task."""
        if self.heard and (self.pending is None or self.pending_change is not None):
            final = asyncio.Event()
            final.set()
            self.hear(self.heard.popleft(), final)
        else:
            pass

    def end_part(self, since: float, is_heard: bool, *, is_cut: bool = False) -> None:
        """The speech so far is over. The job begun in its last pause may take effect; without one it waits for its turn."""
        part, speech, self.speech = self.hearing, self.speech, []
        if part:
            part.cutoff_listen()
            if not is_heard and not (
                self.early is not None and self.early is self.pending and not is_cut
            ):
                part.release_listen()
        self.preroll.clear()
        has_job = self.early is not None and self.early is self.pending
        if has_job and is_cut:
            # The job heard the part only up to its last pause.
            self.pending.cancel()
            self.pending = None
            has_job = False
        elif has_job:
            self.utterance_final.set()
        else:
            pass
        if self.pending and self.pending.done():
            self.pending = None
        else:
            pass
        self.early = None
        if is_heard and not has_job:
            part.since = since
            # What was read ahead in its last pause stands for it, so it holds the audio up to there.
            part.audio = part.audio if part.ahead else b"".join(speech)
            self.heard.append(part)
        else:
            pass
        if is_heard and self.locked_task() is not None:
            # Note (Jiaxin Deng): the quiet chunks after the pause in which its job began were in no part, and a
            # softly said "Stop" right after them lost its first 54 to 182 ms. They lead the next part.
            unheard = sum(map(len, speech)) - len(part.audio)
            tail = []
            while len(tail) < self.preroll.maxlen and 0 < len(speech[-1]) <= unheard:
                tail.append(speech.pop())
                unheard -= len(tail[-1])
            self.preroll.extend(reversed(tail))
        else:
            pass
        self.hear_next()

    def awaits_verdict(self, part: Heard) -> bool:
        """Whether a part is still being spoken, waits for its turn or is being judged."""
        return (
            (part is self.hearing and bool(self.speech))
            or part in self.heard
            # Note (Jiaxin Deng): a change that was taken runs as its job, which has the verdict then. Its own Send
            # waited for that job, so for itself, and never went out when nobody spoke after it.
            or (
                part.job is not None
                and not part.job.done()
                and part.job is not self.task
            )
        )

    def read_early(self, part: Heard, verdict: str | None, words: str) -> None:
        part.readings.add(words)
        # Note (Jiaxin Deng): a later ignore of the growing words clears no order and nothing replaces a stop.
        # Stop, then ignore, then an ignore of all of it sent a form without asking.
        if verdict in ("stop", "change") and not part.has_early_stop:
            part.early = verdict, words
        else:
            pass
        if verdict == "stop":
            # Note (Jiaxin Deng): from here on, not from the verdict on all of it. That one never came for a part
            # read as empty, and the stop of a job cut off by more words was kept nowhere.
            self.doubt(part)
        elif verdict == "change" and part.is_talk and norm(words) == norm(part.text):
            # Note (Jiaxin Deng): the same words were talk a moment before. With the change first the form was held,
            # with the talk first it was sent, 4 times of 4.
            self.doubt(part)
            self.talk_before = None
        else:
            pass

    def doubt(self, part: Heard) -> None:
        """Its words keep a send back from now on, for DOUBT_S after they have been said and judged."""
        self.doubted = [
            *(doubted for doubted in self.doubted if doubted[0] is not part),
            (part, time.monotonic()),
        ]

    def trust_answer(self, answer: str) -> None:
        """All of the part is a plain yes: an early order in its first words holds the step only if they were no yes."""
        part = self.routed
        answer = norm(in_simplified(answer))
        if part is None or part.job is not asyncio.current_task() or part.early is None:
            return
        elif not all(
            answer.startswith(norm(in_simplified(words))) for words in part.readings
        ):
            # note (Buffett Liu): "先别" or "No" that became a yes later may be what was said, so the user is still asked.
            # An early change of them held nothing, and the step was sent.
            self.doubt(part)
        elif part.has_early_stop:
            self.doubted = [
                doubted for doubted in self.doubted if doubted[0] is not part
            ]
        else:
            pass

    def in_doubt(self, due: float) -> list[Heard]:
        """The parts that keep back a step due at a time. Words that nobody read do so without a limit."""
        return [
            part
            for part, since in self.doubted
            if not part.is_other_voice
            and (part.is_lost or self.awaits_verdict(part) or due - since < DOUBT_S)
        ]

    def hears_words(self, check: SpeechCheck) -> bool:
        """Whether words that began after a time, by time.monotonic(), are being said or wait for their verdict."""
        since = check.started_at
        if check.limit_s is not None and time.monotonic() >= since + check.limit_s:
            return False
        parts = (self.hearing, self.routed, *self.heard)
        # Note (Jiaxin Deng): "等等，不对。" said while a Send waited for talk was judged right after it, unsure, and
        # was in no list of that wait: sent 2 of 3.
        return self.locked_task() is not None and (
            (check.limit_s is None and bool(self.in_doubt(since)))
            or any(
                part is not None and part.begun > since and self.awaits_verdict(part)
                for part in parts
            )
        )

    def is_held_by_words(self) -> bool:
        """Whether first words hold the task, which they do until all of their part is judged or dropped."""
        return any(map(self.awaits_verdict, self.first_words.holding))

    async def hear_out(self, check: SpeechCheck) -> bool:
        """Waits once for the verdict on what has been said up to now, before a step that cannot be undone.

        A step that sends, deletes or pays waits for every part begun before it, however long its verdict takes: the
        bounds are SEGMENT_S, HEARD_LIMIT_S and HEARD_JOB_LIMIT_S. Any other waits CAREFUL_WAIT_S at most. True when
        the user was asked and has answered: the step is theirs then, and only a stop or a change holds it.
        """
        sensitive = check.limit_s is None
        if self.locked_task() is None:
            return False
        elif sensitive:
            # Note (Jiaxin Deng): words that begin later do not make it longer, or talk beside a task would never let it send.
            parts = [part for part in (self.routed, *self.heard) if part]
            due = time.monotonic()
            # The part that was judged last stays the one being heard until the next sound.
            if self.hearing and all(self.hearing is not part for part in parts):
                parts.append(self.hearing)
            else:
                pass
            for is_again in (False, True):
                while self.pending_change is None and any(
                    map(self.awaits_verdict, parts)
                ):
                    await asyncio.sleep(0.01)
                # Note (Jiaxin Deng): of the whole task, not of the parts above. "等等，不对。" was unsure, "晚饭吃什么"
                # after it was talk, and the Send that looked at the last part only went out.
                doubted = self.in_doubt(due)
                lost = [part for part in doubted if part.is_lost]
                if not doubted or self.pending_change is not None:
                    return False
                elif is_again or not lost:
                    break
                else:
                    self.doubted = [
                        doubted for doubted in self.doubted if not doubted[0].is_lost
                    ]
                    parts = [*parts, *lost]
                    self.heard.extend(lost)
                    self.hear_next()
            # Note (Jiaxin Deng): a remote router took 8 s for a verdict that was a stop. Without one the step does not
            # go out: the task waits for the user as after a change that failed, and pause() keeps the step valid.
            # Note (Jiaxin Deng): words that are known are not read again. A second reading came back empty and let
            # the Send go, and the question takes the place of the mark.
            self.doubted.clear()
            self.paused_change = True
            executor = self.executor
            executor.may_act.pause()
            await self.ask_resume_previous_task(unheard_sentence(self.speaks_chinese()))
            await executor.may_act.wait()
            # Note (Jiaxin Deng): a video went on beside the task, the step was heard out again after the yes, waited
            # 72 s for words that were lost and asked again. The answer is for this step, so what came before it is void.
            answered = time.monotonic()
            self.doubted = [
                doubted for doubted in self.doubted if doubted[0].begun > answered
            ]
        else:
            pass
        # Note (Shichang Liao): only a user's explicit answer starts a fresh wait.
        until = (
            time.monotonic() + CAREFUL_WAIT_S
            if check.limit_s is None
            else check.started_at + check.limit_s
        )
        while (
            self.speech
            and sum(map(len, self.speech[self.preroll.maxlen :])) / 2 / MIC_RATE
            - self.silence_s
            < CAREFUL_WORDS_S
            and time.monotonic() < until
        ):
            await asyncio.sleep(0.01)
        first_words = (
            asyncio.create_task(self.first_words.hear_now(b"".join(self.speech)))
            if self.speech
            else None
        )
        while time.monotonic() < until and (
            (first_words is not None and not first_words.done())
            or self.heard
            or (
                self.pending
                and not self.pending.done()
                and self.pending_text is None
                and self.pending_change is None
            )
        ):
            await asyncio.sleep(0.01)
        return sensitive

    def release(self, *, answering: bool = False) -> None:
        if self.pending and not answering:
            return
        elif self.speech and self.locked_task() is None:
            return
        elif self.speech:
            pass
        else:
            if self.partials:
                # note (XinhhD): When speech ends without a route, a late partial "stop" could hold the task again.
                self.partials.reset()
            else:
                pass
            if not answering:
                self.held_progress = None
            else:
                pass
        if self.held_change is not None and self.hooks.may_release():
            self.pending = self.held_change.planning
            self.pending_text = self.held_change.typed_text
            self.pending_request = self.held_change.request_id
            self.pending_change, self.held_change = self.held_change, None
            self.pending_audio = b""
            if not self.composing:
                self.pending_executor.may_act.set()
            else:
                pass
            return
        else:
            pass
        if self.executor and not self.composing and not self.speech:
            # The words are judged or lost, also when the task still waits for something else.
            self.first_words.drop_verdict()
        else:
            pass
        if self.may_go_on() and not self.is_held_by_words():
            permission = self.executor.may_act
            # Note (Zihao Wang): finishing an older transcript cannot release a press held by newer speech.
            if self.speech and permission.speech is not None:
                return
            else:
                permission.set()
        else:
            pass

    def may_go_on(self) -> bool:
        """Whether only a verdict on words being spoken, if any, may hold the task."""
        return bool(
            self.executor
            and not self.composing
            and not self.paused_change
            and self.held_change is None
            and self.hooks.may_release()
        )

    def resume_paused(self) -> None:
        """The user has answered, so a task that was paused after a failed change goes on."""
        # A response to the pending confirmation or clarification is explicit.
        self.paused_change = False
        self.release()

    def native_listen_idle(self) -> bool:
        return bool(
            MACOS
            and self.listen_prefill
            and STYLE == "line"
            and not self.microphone_held
            and not self.dictating
            and not self.hooks.hears_user
            and not (self.front_delegate_ready and self.front is not None)
            and not (self.task and not self.task.done())
            and not (self.pending and not self.pending.done())
            and not self.heard
            and not self.waiting
            and not (self.offer and self.offer[1] > time.monotonic())
            and not (self.running_stop and not self.running_stop.finished.is_set())
            and not self.pending_change
            and not self.held_change
            and not self.judging
            and not self.composing
            and not (self.deferred_delegate and not self.deferred_delegate.done())
            and not (self.pending_confirm and not self.pending_confirm.done())
            and self.pending_question is None
            and self.consumed_speech_reason is None
        )

    def native_listen_eligible(self, part: Heard) -> bool:
        return not part.listen_cutoff and self.native_listen_idle()

    def open_native_listen(self, part: Heard) -> bool:
        if not self.native_listen_eligible(part):
            return False
        camera = self.make_executor(True, self.on_executor_event)
        screen = ScreenPrefill(
            camera.base_url,
            self.http,
            camera.emit,
            camera.key_variable,
            camera=camera,
            native_listen=True,
        )
        screen.listen_id = int((part.listen_started_at or part.begun) * 1e9)
        part.listen_mode = "prefill"
        part.listen_screen = screen
        part.listen_lease = (camera.page, camera.page.screen_stream.generation)
        return True

    def open_screen(self) -> None:
        if (
            not MACOS
            and LISTEN_PREFILL
            and self.listen_prefill
            and STYLE == "line"
            and not DESKTOP
            and not model_profile(VISION_MODEL).anthropic_api
            and is_own_server(VISION_URL)
            and not self.dictating
            and not self.pending_confirm
            and not self.pending_question
        ):
            camera = self.make_executor(True, self.on_executor_event)
            self.screen = ScreenPrefill(
                camera.base_url,
                self.http,
                camera.emit,
                camera.key_variable,
                camera=camera,
                warmed=deque(maxlen=LISTEN_PREFILL_SENDS),
            )

    def pause_screen(self) -> None:
        if self.screen_task:
            self.screen_task.cancel()
            self.screen_task = None

    def close_screen(self) -> None:
        self.pause_screen()
        if self.screen:
            self.screen.close()
            self.screen = None

    def listen_status(self, page, at: float) -> tuple[bool | None, bool | None]:
        """Report only evidence already confirmed at the requested instant."""
        if page is None or not hasattr(type(page), "listen_evidence"):
            return None, None
        evidence, known = page.listen_evidence(at)
        if not known:
            return None, None
        if evidence is None:
            return False, False
        valid = 0 <= at - evidence.confirmed_at <= LISTEN_STREAM_FRESHNESS_S
        stable = (
            valid
            and evidence.acquired_at is not None
            and evidence.confirmed_at - evidence.acquired_at >= LISTEN_STABLE_DWELL_S
        )
        return valid, stable

    async def prefill_native(self, part: Heard, screen: ScreenPrefill) -> None:
        previous = None
        previous_target = identity = None
        candidate_at = None
        body = None
        allow_existing = True
        observed = stable_reported = False
        try:
            while self.speech and self.clients and not part.listen_cutoff:
                if screen.sent or screen.failed:
                    return
                if self.silence_s != 0 or not self.native_listen_eligible(part):
                    await asyncio.sleep(LISTEN_PREFILL_PERIOD_S)
                    continue
                if not part.listen_lease:
                    return
                page, generation = part.listen_lease
                if page.screen_stream.generation != generation:
                    return
                try:
                    target = page.foreground()
                    sample = await page.capture_sample(target, time.monotonic() + 2)
                    if page.screen_stream.generation != generation:
                        return
                    page.check(target)
                except (NativeObservationInvalidated, PlaywrightError, TimeoutError):
                    previous = identity = candidate_at = body = None
                    allow_existing = False
                    await asyncio.sleep(LISTEN_PREFILL_PERIOD_S)
                    continue
                evidence = sample.stream_evidence
                now = time.monotonic()
                if sample.timestamp_kind == "screen_frame":
                    if (
                        evidence is None
                        or not 0
                        <= now - evidence.confirmed_at
                        <= LISTEN_STREAM_FRESHNESS_S
                    ):
                        previous = identity = candidate_at = body = None
                        allow_existing = False
                        await asyncio.sleep(LISTEN_PREFILL_PERIOD_S)
                        continue
                    source = ("stream", evidence.identity)
                    confirmed_at = evidence.confirmed_at
                else:
                    source = ("one_shot", sample.capture_identity)
                    confirmed_at = sample.acquired_at
                if (
                    previous is None
                    or target != previous_target
                    or source != identity
                    or not sample.same_image(previous)
                ):
                    candidate_at = sample.acquired_at if allow_existing else now
                    body = None
                allow_existing = False
                previous, previous_target, identity = sample, target, source
                started = getattr(part, "listen_started_at", None)
                if started is not None and not observed:
                    observed = True
                    await self.broadcast(
                        {
                            "type": "draft_timing",
                            "origin": "listen_prefill",
                            "state": "listen_observed",
                            "listen_id": int(started * 1e9),
                            "observation_ms": (now - started) * 1000,
                            "source": sample.timestamp_kind,
                            "evidence_before_onset": sample.acquired_at <= started,
                        }
                    )
                if (
                    started is not None
                    and not stable_reported
                    and confirmed_at - candidate_at >= LISTEN_STABLE_DWELL_S
                ):
                    stable_reported = True
                    await self.broadcast(
                        {
                            "type": "draft_timing",
                            "origin": "listen_prefill",
                            "state": "listen_stable",
                            "listen_id": int(started * 1e9),
                            "stability_ms": max(0, now - started) * 1000,
                            "candidate_before_onset": candidate_at <= started,
                        }
                    )
                if (
                    confirmed_at - candidate_at >= LISTEN_STABLE_DWELL_S
                    and self.silence_s == 0
                    and self.native_listen_eligible(part)
                ):
                    screen.camera.image_size = target.image_size
                    typed, current = self.typed_target, self.input_target
                    same_window = (
                        typed is not None
                        and current is not None
                        and (typed.pid, typed.window) == (current.pid, current.window)
                    )
                    alone = self.may_stand_alone(part.listen_mode) and not (
                        same_window and is_dictating(self.memory.recent_lines())
                    )
                    head = self.look_head([] if alone else None)
                    if screen.head != head:
                        body = None
                        screen.head = head
                    if body is None:
                        body = await screen.native_body(sample.data)
                    if body is None or not self.speech or part.listen_cutoff:
                        return
                    if self.silence_s != 0 or not self.native_listen_eligible(part):
                        continue
                    await screen.warm_native(
                        body,
                        lambda: bool(self.speech)
                        and self.silence_s == 0
                        and page.screen_stream.generation == generation
                        and self.native_listen_eligible(part),
                    )
                    if (
                        screen.sent
                        or screen.failed
                        or screen.load_attempts >= NATIVE_LISTEN_LOAD_ATTEMPTS
                    ):
                        return
                await asyncio.sleep(LISTEN_PREFILL_PERIOD_S)
        except (PlaywrightError, TimeoutError, httpx.HTTPError):
            return
        finally:
            if not screen.sent and getattr(screen, "listen_id", None) is not None:
                reason = (
                    "load_failed"
                    if screen.failed
                    else (
                        "load_budget"
                        if screen.load_attempts >= NATIVE_LISTEN_LOAD_ATTEMPTS
                        else "cutoff" if part.listen_cutoff else "no_submission"
                    )
                )
                await self.broadcast(
                    {
                        "type": "draft_timing",
                        "origin": "listen_prefill",
                        "state": "listen_skipped",
                        "listen_id": screen.listen_id,
                        "reason": reason,
                    }
                )

    async def prefill_screen(self, screen: ScreenPrefill) -> None:
        """Keeps the current screen prefilled until the utterance ends, one request at a time."""
        previous_sample = None
        while self.speech and self.clients and screen.sent < LISTEN_PREFILL_SENDS:
            if not screen.inflight:
                try:
                    if MACOS:
                        page = screen.camera.page
                        target = page.foreground()
                        sample = await page.capture_sample(target, time.monotonic() + 2)
                        page.check(target)
                        if previous_sample and sample.same_image(previous_sample):
                            shot = previous_sample.data
                        else:
                            shot = sample.data
                            previous_sample = sample
                    else:
                        shot = await screen.camera.capture()
                except (PlaywrightError, TimeoutError):
                    shot = None
                if shot and self.speech:
                    screen.head = self.look_head([] if self.may_stand_alone() else None)
                    for body in await screen.bodies(shot):
                        if self.speech and not screen.inflight:
                            screen.warm(body, origin="listen_prefill")
            await asyncio.sleep(LISTEN_PREFILL_PERIOD_S)

    async def transcribe_carried(self, pcm: bytes, carried_bytes: int) -> str:
        # Note (Jiaxin Deng): joined to the sentence before it, "停" comes back as "打开下一关，停", which is no stop phrase, so
        # the new speech is also heard on its own, and a stop does not wait for the longer transcript.
        joined = asyncio.create_task(self.transcribe(pcm))
        stopping = False
        try:
            text = await self.transcribe(pcm[carried_bytes:])
            stopping = is_stop(text)
            return text if stopping else await joined
        finally:
            joined.cancel()
            if stopping and self.checking_stop:
                # Note (Zihao Wang): cleanup of the longer request must not run out the typed input's stop check.
                joined.add_done_callback(
                    lambda task: task.cancelled() or task.exception()
                )
            else:
                await asyncio.gather(joined, return_exceptions=True)

    async def transcribe(self, pcm: bytes, sample: str = "asr_ms") -> str:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(MIC_RATE)
            wav.writeframes(pcm)
        if VAD_TRACE:
            # Each utterance as sent, so a transcript that lost words can be replayed.
            try:
                folder = Path(VAD_TRACE).with_name("utterances")
                folder.mkdir(exist_ok=True)
                folder.joinpath(f"{time.time():.3f}.wav").write_bytes(buffer.getvalue())
            except OSError:
                pass
        started = time.perf_counter()
        async with model_call(sample.removesuffix("_ms")) as call_id:
            reply = await self.http.post(
                f"{ASR_URL}/audio/transcriptions",
                files={"file": ("utterance.wav", buffer.getvalue(), "audio/wav")},
                data={"model": ASR_MODEL}
                | (
                    {"prompt": f"Keywords: {VOCABULARY}"}
                    if VOCABULARY.strip() and model_profile(ASR_MODEL).vocabulary_prompt
                    else {}
                ),
                headers={"X-Request-Id": call_id},
            )
        if settings.supervised and not reply.is_success:
            # The usual message has the address, and the supervisor's has a secret in its path.
            raise httpx.HTTPStatusError(
                f"Speech recognition answered HTTP {reply.status_code}",
                request=reply.request,
                response=reply,
            )
        else:
            text = reply.raise_for_status().json().get("text", "").strip()
        self.record(sample, (time.perf_counter() - started) * 1000)
        if sample != "warm_up_asr_ms":
            await self.broadcast(
                {
                    "type": "asr_timing",
                    "stage": "partial" if "partial" in sample else "final",
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "completed_ns": time.monotonic_ns(),
                }
            )
        if VAD_TRACE:
            trace(f"asr {text!r}")
        return "" if only_vocabulary(text) else text

    def drop_held_audio(self) -> None:
        self.held_audio = []
        self.is_held_audio_unheard = False
        transcription, self.held_transcription = self.held_transcription, None
        if transcription and transcription is not asyncio.current_task():
            transcription.cancel()
        else:
            pass

    async def hear_held_audio(self, held_audio: list[bytes], since: float) -> None:
        """Acts on a stop word in the held sound. Any other text is taken for the echo of the reply."""
        chunk_count = len(held_audio)
        try:
            text = await self.transcribe(b"".join(held_audio))
        except (httpx.HTTPError, ValueError) as error:
            logging.warning(
                f"Could not check a short sound for a stop word ({type(error).__name__})"
            )
            text = ""
        if is_stop(text):
            await self.broadcast({"type": "user_text", "text": text, "partial": False})
            self.mark_speech_consumed("Task stopped (voice).")
            await self.stop("voice", since)
        else:
            self.held_transcription = None
            # A chunk held meanwhile still has to be heard.
            if self.is_held_audio_unheard:
                held_audio[:chunk_count] = []
            else:
                held_audio.clear()

    def ignored_speech(self, reason: str) -> dict:
        event: dict = {"type": "ignored", "text": "", "reason": reason}
        part = self.routed
        if (
            part
            and part.job is self.pending
            and part.transcript
            and not part.transcript["partial"]
        ):
            event["discarded_caption_id"] = part.caption
        else:
            pass
        return event

    async def discard_speech(self, is_recognizing_discarded: bool) -> None:
        """Forgets what is being said, and, if asked, a finished utterance that has not become a request yet."""
        had_speech = bool(self.speech)
        if is_recognizing_discarded or self.held_transcription is None:
            self.drop_held_audio()
        else:
            pass
        self.drop_speech()
        self.preroll.clear()
        self.pending_audio = b""
        if is_recognizing_discarded:
            self.drop_heard()
        else:
            pass
        self.silence_s = 0.0
        if MACOS and had_speech:
            self.close_screen()
        if had_speech and self.listen_ahead:
            self.listen_ahead.reset()
        is_partial = (
            had_speech and self.utterance_final and not self.utterance_final.is_set()
        )
        # Typed words have pending_text; spoken ones do not.
        is_spoken = is_recognizing_discarded and self.pending_text is None
        if self.pending and (is_partial or is_spoken):
            # A submitted task goes on running.
            ignored = self.ignored_speech("no_speech") if is_spoken else None
            task, self.pending = self.pending, None
            self.utterance_final = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if ignored is not None:
                await self.broadcast(ignored)
            else:
                pass
        self.hear_next()
        self.release()
        if had_speech:
            await self.broadcast(
                {"type": "speech_stopped", "discarded": bool(is_partial)}
            )

    async def hold_microphone(self, held: bool) -> None:
        """While the supervisor records for itself, the microphone may stay open, but nothing of it is heard."""
        self.microphone_held = held
        if held:
            self.close_screen()
            for transcripts in (self.listen_ahead, self.partials):
                if transcripts:
                    transcripts.reset()
                else:
                    pass
            await self.discard_speech(is_recognizing_discarded=True)
        else:
            pass

    async def on_mic(self, pcm: bytes) -> None:
        # Note (guoeho): Give a scheduled stop a turn before a buffered microphone packet can replace it in hold.
        if self.pending_text and is_stop(self.pending_text):
            await asyncio.sleep(0)
        else:
            pass
        if self.microphone_held:
            return
        if (
            self.hooks.hears_user
            and self.hearing
            and self.hearing.listen_mode == "prefill"
        ):
            self.hearing.release_listen()
        seconds = len(pcm) / 2 / MIC_RATE
        rms = level(pcm)
        self.quiet_s = 0.0 if rms >= VAD_RMS else self.quiet_s + seconds
        if self.quiet_s >= VAD_SILENCE_S:
            self.chunk_rms_levels.clear()
        else:
            self.chunk_rms_levels.append(rms)
        if len(self.chunk_rms_levels) == NOISE_WINDOW_CHUNKS:
            noise_rms = sorted(self.chunk_rms_levels)[NOISE_QUIETEST_CHUNKS - 1]
            speech_to_noise_ratio = (
                SPEECH_CONTINUE_TO_NOISE_RATIO
                if self.speech
                else SPEECH_START_TO_NOISE_RATIO
            )
            is_speech = rms >= max(VAD_RMS, speech_to_noise_ratio * noise_rms)
        else:
            is_speech = rms >= VAD_RMS
        audible_speech_id = self.tts.audible_speech_id() if self.tts else None
        if self.is_first_reply_awaited and audible_speech_id is not None:
            self.is_first_reply_awaited = False
            self.first_reply_speech_id = audible_speech_id
        else:
            pass
        # Note (Zihao Wang): macOS echo cancellation adapts during the first reply, whose echo passed VAD_RMS for one chunk at a time. Such a chunk neither pauses the task nor cuts the reply, but it can be a spoken stop.
        self.is_loud_chunk_held = (
            is_speech
            and not self.speech
            and not self.is_loud_chunk_held
            and audible_speech_id is not None
            and audible_speech_id == self.first_reply_speech_id
        )
        if self.is_loud_chunk_held:
            is_speech = False
            self.held_audio = self.held_audio or list(self.preroll)
            self.held_audio.append(pcm)
            self.held_silence_seconds = 0.0
            self.is_held_audio_unheard = True
        elif self.held_audio and not is_speech:
            self.held_audio.append(pcm)
            self.held_silence_seconds += seconds
            if (
                self.is_held_audio_unheard
                and self.held_silence_seconds >= VAD_EARLY_S
                and self.held_transcription is None
            ):
                self.is_held_audio_unheard = False
                self.held_transcription = asyncio.create_task(
                    self.hear_held_audio(
                        self.held_audio,
                        time.perf_counter() - self.held_silence_seconds,
                    )
                )
            else:
                pass
        else:
            pass
        self.cancel_pending = self.cancel_pending and not is_speech
        if VAD_TRACE:
            trace(f"rms {rms:.0f}")
        if is_speech:
            is_judged = self.locked_task() is not None and not self.hooks.hears_user
            before, rest, begun = None, [], None
            spoken_s = len(self.speech) * seconds
            if not is_judged or spoken_s < SEGMENT_FROM_S:
                pass
            elif self.silence_s >= VAD_EARLY_S:
                # The job begun in this pause has heard all of the part, so it is not cut off.
                before = self.hearing
                self.end_part(time.perf_counter() - self.silence_s, True)
            elif spoken_s >= SEGMENT_S:
                # Note (Jiaxin Deng): sound that goes on without a pause began when the part cut off here began. As new
                # words it made a Send that waited for the talk before it wait for a whole part more, 14.8 s.
                before, begun = self.hearing, self.hearing.begun
                first = round(SEGMENT_FROM_S / seconds)
                levels = [level(chunk) for chunk in self.speech[first:]]
                # The last of the quietest places, so steady sound is cut at its end and nothing waits for the next cut.
                cut = first + max(range(len(levels)), key=lambda at: (-levels[at], at))
                self.speech, rest = self.speech[: cut + 1], self.speech[cut + 1 :]
                self.end_part(time.perf_counter(), True, is_cut=True)
            else:
                pass
            starting = not self.speech
            if starting:
                onset = time.monotonic()
                onset_status = (None, None)
                onset_target = None
                if MACOS and self.listen_prefill_requested() and not before:
                    page = self.tabs.page if self.tabs and self.tabs.pages else None
                    onset_status = self.listen_status(page, onset)
                    if (
                        page is not None
                        and hasattr(type(page), "listen_evidence")
                        and page.last_look
                    ):
                        onset_target = page.last_look[0]
                potential = None
                native_idle = self.native_listen_idle() if MACOS else False
                start_turn(self.broadcast, None)
                self.tts_barge_in_speech_seconds = 0.0
                self.is_tts_interrupted_by_voice = False
                # Note (Jiaxin Deng): during a screen task the router judges the words, and only its verdict may hold
                # the task. Elsewhere nothing judges them against a task, so there the sound still holds it.
                if is_judged:
                    lead = b""
                    self.note_input()
                else:
                    lead = self.cut_off_audio()
                    if (
                        MACOS
                        and lead
                        and self.routed
                        and self.routed.job is self.pending
                    ):
                        potential = self.routed
                    self.hold(
                        source=None if self.hooks.hears_user else "speech",
                        preserve_listen=potential,
                    )
                # note_input has now obtained the normal input target. Never use its
                # later frames to replace the snapshot taken before the hold.
                if onset_status[0] is True and onset_target != self.input_target:
                    onset_status = (None, None)
                self.hooks.on_speech_start()
                question_id = self.current_question_id()
                if self.speech_question_id != question_id:
                    lead = b""
                else:
                    pass
                self.speech_question_id = question_id
                # Only a transcript of the full previous audio can revise its conversation row.
                if not lead or len(lead) != len(self.pending_audio) or not self.hearing:
                    caption = self.input_generation
                else:
                    caption = self.hearing.caption
                if not lead:
                    self.speech_offer = self.offer
                else:
                    pass
                previous_heard = self.hearing
                self.hearing = Heard(
                    progress=self.current_progress(),
                    confirmation_id=self.confirmation_id,
                    question_id=question_id,
                    conversation_generation=self.conversation_generation,
                    lead=len(lead),
                    caption=caption,
                    before=before,
                    begun=begun or time.monotonic(),
                )
                self.early = None
                self.close_screen()
                if potential and not lead:
                    potential.release_listen()
                if MACOS:
                    continued = before or (
                        (potential or previous_heard) if lead else None
                    )
                    if continued:
                        self.hearing.listen_started_at = continued.listen_started_at
                        self.hearing.listen_mode = continued.listen_mode
                        self.hearing.listen_cutoff = continued.listen_cutoff
                        if continued is potential:
                            if continued.listen_screen and continued.listen_screen.sent:
                                self.hearing.listen_screen, continued.listen_screen = (
                                    continued.listen_screen,
                                    None,
                                )
                                self.hearing.listen_job, continued.listen_job = (
                                    continued.listen_job,
                                    None,
                                )
                            lease = continued.listen_lease
                            if lease and lease[0].screen_stream.generation == lease[1]:
                                self.hearing.listen_lease, continued.listen_lease = (
                                    lease,
                                    None,
                                )
                            continued.release_listen()
                        elif lead and not before:
                            continued.release_listen()
                    elif native_idle:
                        self.hearing.listen_started_at = onset
                        if self.listen_ahead:
                            self.listen_ahead.reset()
                        if self.partials:
                            self.partials.reset()
                        if not self.open_native_listen(self.hearing):
                            self.hearing.listen_mode = (
                                "ahead" if self.listen_ahead else "none"
                            )
                    else:
                        self.hearing.listen_mode = (
                            "ahead" if self.listen_ahead else "none"
                        )
                else:
                    self.open_screen()
                    self.hearing.listen_mode = "ahead" if self.listen_ahead else "none"
                if (
                    MACOS
                    and not continued
                    and (self.listen_prefill_requested() or settings.session_log_dir)
                ):
                    part = self.hearing
                    part.listen_started_at = onset
                    lease_page = part.listen_lease[0] if part.listen_lease else None
                    lease_status = (
                        self.listen_status(lease_page, time.monotonic())
                        if lease_page is not None
                        else (False, False)
                    )
                    await self.broadcast(
                        {
                            "type": "draft_timing",
                            "origin": "listen_prefill",
                            "state": "listen_started",
                            "listen_id": int(onset * 1e9),
                            "onset_monotonic_ns": int(onset * 1e9),
                            "turn": TURN.get().id if TURN.get() else None,
                            "eligible": part.listen_mode == "prefill",
                            "mode": part.listen_mode,
                            "valid_stream_at_onset": onset_status[0],
                            "stable_screen_at_onset": onset_status[1],
                            "valid_stream_at_lease": lease_status[0],
                            "stable_screen_at_lease": lease_status[1],
                        }
                    )
                if MACOS and self.hearing.listen_started_at is not None:
                    turn = TURN.get()
                    if turn is not None:
                        TURN.set(
                            replace(
                                turn,
                                listen_id=int(self.hearing.listen_started_at * 1e9),
                            )
                        )
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                leading_audio = self.held_audio or list(self.preroll)
                self.drop_held_audio()
                self.speech = [lead, *leading_audio] if lead else leading_audio
                self.speech.extend(rest)
                self.start_connecting()
            elif self.pending and (self.early is self.pending or self.hooks.hears_user):
                # The user kept talking: what was computed from the partial utterance is discarded.
                if (
                    self.routed
                    and self.routed.job is self.pending
                    and self.routed is not self.hearing
                ):
                    self.routed.release_listen()
                self.pending.cancel()
                self.pending = None
            else:
                pass
            # What was read ahead holds only the words up to the pause. A job that awaited it was cut off just above.
            if self.hearing is not None:
                self.hearing.drop_ahead()
            else:
                pass
            self.speech.append(pcm)
            self.speech_generation += 1
            if (
                self.hearing
                and self.hearing.listen_screen
                and not self.hearing.listen_job
            ):
                part = self.hearing
                if self.native_listen_eligible(part):
                    part.listen_job = asyncio.create_task(
                        self.prefill_native(part, part.listen_screen)
                    )
            if self.screen and not self.screen_task:
                self.screen_task = asyncio.create_task(self.prefill_screen(self.screen))
            self.silence_s = 0.0
            self.last_speech_end = None
            self.notify_speech_change()
            if self.partials and (not MACOS or self.hearing.listen_mode == "ahead"):
                if starting:
                    self.listen_ahead.start_utterance()
                self.partials.feed(self.speech, len(self.speech) * seconds)
            else:
                pass
            if starting:
                self.first_words.reset()
            else:
                pass
            if is_judged:
                self.first_words.feed(
                    self.speech, len(self.speech) * seconds, starting=starting
                )
            else:
                pass
            utterance = self.speech
            if (
                TTS_BARGE_IN
                and self.tts is not None
                and not self.is_tts_interrupted_by_voice
            ):
                was_below_minimum = (
                    self.tts_barge_in_speech_seconds < TTS_BARGE_IN_MIN_SECONDS
                )
                self.tts_barge_in_speech_seconds += seconds
                # Note (sglive): crossing the threshold must cancel a pending replacement even between streams.
                if self.tts_barge_in_speech_seconds >= TTS_BARGE_IN_MIN_SECONDS and (
                    starting or was_below_minimum or self.tts.active_state is not None
                ):
                    self.is_tts_interrupted_by_voice = True
                    interrupted = await self.tts.cancel(
                        "speech_started", stop_queued_audio=True
                    )
                    if not utterance or self.speech is not utterance:
                        return
                    elif interrupted is None and TTS_BARGE_IN_MIN_SECONDS > 0:
                        self.is_tts_interrupted_by_voice = False
                    else:
                        pass
                else:
                    pass
            else:
                pass
            if starting and before is None:
                await self.broadcast({"type": "speech_started"})
            else:
                pass
        elif not self.speech:
            self.preroll.append(pcm)
        else:
            self.tts_barge_in_speech_seconds = 0.0
            self.speech.append(pcm)
            self.silence_s += seconds
            spoken_s = len(self.speech) * seconds - self.silence_s
            needs_local_asr = (
                not (self.front_delegate_ready and self.front is not None)
                or self.dictating
                or bool(self.pending_confirm and not self.pending_confirm.done())
                or self.pending_question is not None
                or bool(self.task and not self.task.done())
                or self.consumed_speech_reason is not None
            )
            if self.silence_s >= VAD_EARLY_S and self.hearing.listen_mode == "prefill":
                self.hearing.cutoff_listen()
            # Note (Jiaxin Deng): a spoken "停" can be a single 128 ms chunk; a longer minimum dropped it unheard.
            if self.hooks.hears_user:
                # The front heard the words itself: no transcript and no routing.
                if self.silence_s >= VAD_EARLY_S and spoken_s >= 0.1:
                    self.hooks.on_utterance_end(time.perf_counter() - self.silence_s)
                else:
                    pass
            elif (
                needs_local_asr
                and self.silence_s >= VAD_EARLY_S
                and (self.pending is None or self.pending_change is not None)
                and not self.heard
                and spoken_s >= 0.1
            ):
                # Note (Jiaxin Deng): from here a capture or a new prefill would delay the router and step 0.
                self.pause_screen()
                self.first_words.pause()
                # Latencies are measured from the true end of speech, not from the end of the silence.
                self.hearing.audio = b"".join(self.speech)
                self.hearing.since = time.perf_counter() - self.silence_s
                self.hear(self.hearing, asyncio.Event())
                self.early = self.pending
            elif (
                self.early is None
                and self.hearing.ahead is None
                and self.silence_s >= VAD_EARLY_S
                and spoken_s >= 0.1
                and self.locked_task() is not None
            ):
                # Note (Jiaxin Deng): a stop said right after side talk waited 3 to 5 s for the verdict on that talk.
                self.hearing.audio = b"".join(self.speech)
                self.hearing.ahead = asyncio.create_task(
                    self.read_ahead(self.hearing.audio)
                )
                self.hearing.ahead_check = asyncio.create_task(
                    self.stop_ahead(self.hearing, self.hearing.ahead)
                )
            else:
                pass
            if self.silence_s >= VAD_SILENCE_S:
                self.last_speech_end = time.perf_counter() - self.silence_s
                self.hearing.cutoff_listen()
                part = self.hearing
                self.end_part(
                    self.last_speech_end,
                    needs_local_asr and spoken_s >= 0.1 and not self.hooks.hears_user,
                )
                self.hooks.on_speech_end()
                self.release()
                # Only silence ends the sentence. A cut for judging speech during a task does not.
                if (
                    part.job is self.pending
                    and part.text
                    and part.transcript
                    and part.transcript["partial"]
                ):
                    part.transcript = {
                        **part.transcript,
                        "partial": False,
                        "caption_id": part.caption,
                    }
                    await self.broadcast(part.transcript)
                else:
                    pass
                turn = TURN.get()
                token = (
                    TURN.set(replace(turn, listen_id=int(part.listen_started_at * 1e9)))
                    if turn is not None and part.listen_started_at is not None
                    else None
                )
                try:
                    await self.broadcast(
                        {
                            "type": "speech_stopped",
                            "speech_end_monotonic_ns": time.monotonic_ns()
                            - int(self.silence_s * 1e9),
                            "vad_endpoint_ns": time.monotonic_ns(),
                        }
                    )
                finally:
                    if token is not None:
                        TURN.reset(token)
            self.notify_speech_change()

        front = self.front
        if front is None:
            return
        else:
            await self.front_send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                    "sglang": {"seq": self.front_seq},
                }
            )
        if self.front is front:
            self.front_seq += 1
            # A frame's t_ms is on the front session's timeline: only the audio it was sent counts.
            self.mic_ms += seconds * 1000
        else:
            pass
