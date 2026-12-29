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
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from gateway.config import settings
from gateway.executor.executor import Executor, ScreenPrefill
from gateway.executor.options import CLIENT, DESKTOP, MACOS, STYLE
from gateway.executor.requests import is_own_server, model_call, start_turn
from gateway.model_profiles import model_profile
from gateway.session.options import (
    ASR_MODEL,
    ASR_URL,
    VISION_MODEL,
    VISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import is_stop, only_vocabulary
from gateway.session.progress import CurrentProgress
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
# Prefill the screen while the user speaks.
LISTEN_PREFILL = os.environ.get("LISTEN_PREFILL") == "1"
# Note (Jiaxin Deng): per utterance, so an animated page or a failing server cannot keep the GPU busy.
LISTEN_PREFILL_SENDS = 12
LISTEN_PREFILL_PERIOD_S = 0.125


def trace(line: str) -> None:
    """VAD_TRACE is a debugging aid: a write that fails must not stop speech handling."""
    try:
        with open(VAD_TRACE, "a", encoding="utf-8") as file:
            file.write(f"{time.time():.3f} {line}\n")
    except OSError:
        pass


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


class Speech:
    """The part of the gateway that listens."""

    held_audio: list[bytes]
    held_transcription: asyncio.Task[None] | None
    current_progress: CurrentProgress
    input_generation: int
    conversation_generation: int
    is_unheard: bool
    paused_change: bool

    def notify_speech_change(self) -> None:
        self.speech_event.set()
        self.speech_event = asyncio.Event()

    def drop_speech(self) -> None:
        """Forget an utterance that is cut off."""
        self.first_words.reset()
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

    def finished_caption(self) -> dict[str, object] | None:
        """Return the unsent transcript only if its own utterance reached silence."""
        if (
            self.utterance_final is not None
            and self.utterance_final.is_set()
            and self.pending_caption
            and self.pending_caption[0] is self.pending
        ):
            return self.pending_caption[1]
        else:
            return None

    async def report_interrupted_text(self, text: str) -> None:
        event = {"type": "ignored", "text": text, "reason": "interrupted_by_speech"}
        if self.pending_request is not None:
            event["request"] = self.pending_request
        else:
            pass
        await self.broadcast(event)

    def hold(
        self,
        *,
        keep_transcript: bool = False,
        source: Literal["text", "speech"] | None = None,
        is_sound: bool = False,
    ) -> None:
        self.input_generation += 1
        self.track_progress = (
            settings.task_progress
            and not settings.front_ws
            and (not DESKTOP or (MACOS and settings.native_client))
        )
        # Note (Zihao Wang): an utterance begun before a confirmation appeared must not answer it after recognition.
        self.held_progress = self.current_progress()
        if source is None:
            self.cancel_held_change()
        elif self.pending_change is not None:
            # Note (rickymao-apple): neither executor can act while the judge decides whether the next words matter.
            self.pending_change.executor.may_act.clear()
            self.held_change, self.pending_change = self.pending_change, None
            self.pending = self.pending_text = None
            self.pending_audio = b""
        else:
            pass
        if self.pending and not keep_transcript:
            # Note (Jiaxin Deng): new sound used to drop an utterance still being transcribed or routed, so a sentence
            # followed by a cough or a game sound was never heard. Its audio now leads the next utterance.
            # Speech meant for one window must not be typed into another. Words to a running task belong to no window, and
            # the task itself changes the window in front.
            moved = (
                DESKTOP
                and not CLIENT
                and (self.dictating or self.task is None or self.task.done())
                and self.tabs.page.foreground() != self.input_target
            )
            if moved or self.held_confirmation_id != self.confirmation_id:
                self.carried = b""
            elif self.carried_bytes <= MAX_CARRIED_BYTES:
                self.carried = self.pending_audio
            else:
                self.carried = self.pending_audio[: self.carried_bytes]
            # Note (rickymao-apple): a cough carries the same words into the next verdict. Typing discards them.
            if (
                self.judging is self.pending
                and (
                    self.pending_text is not None
                    or (self.utterance_final and self.utterance_final.is_set())
                )
                and not (
                    source == "speech" and self.carried and self.pending_text is None
                )
            ):
                self.cancel_held_change()
                self.paused_change = self.locked_task() is not None
            else:
                pass
            self.pending.cancel()
            self.pending = None
            self.pending_text = None
            self.pending_change = None
        else:
            pass
        self.held_confirmation_id = self.confirmation_id
        self.checking_stop = keep_transcript
        if DESKTOP and not CLIENT:
            self.input_target = self.tabs.page.foreground()
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )
        if self.executor is None:
            pass
        elif (
            source == "speech"
            and self.locked_task() is not None
            and self.held_change is None
            and not self.paused_change
            and not CLIENT
        ):
            # It may be a cough or talk to someone else, so steps that can be undone go on until the words are judged.
            # A front that hears the user by itself gives no such verdict, so there the task waits for its decision.
            self.executor.may_act.user_speaks()
        else:
            if is_sound:
                self.executor.may_act.clear()
            else:
                self.executor.may_act.user_types()
            if MACOS:
                asyncio.create_task(self.tabs.page.stop_capture())
            else:
                pass

    def release(self, *, answering: bool = False) -> None:
        if self.speech or (self.pending and not answering):
            return
        elif self.partials:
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
        if self.executor and not self.composing:
            # The words are judged or lost, also when the task still waits for something else.
            self.first_words.drop_verdict()
            self.executor.may_act.understood.set()
        else:
            pass
        if self.may_go_on():
            self.executor.may_act.set()
        else:
            pass

    def may_go_on(self) -> bool:
        """Whether only the words being spoken, if any, may hold the task."""
        return bool(
            self.executor
            and not self.composing
            and not self.is_unheard
            and not self.paused_change
            and self.held_change is None
            and self.hooks.may_release()
        )

    def resume_unheard(self) -> None:
        """The user has been understood again, so a task that waited for them goes on."""
        # A response to the pending confirmation or clarification is explicit.
        self.is_unheard = self.paused_change = False
        self.release()

    def open_screen(self) -> None:
        if (
            LISTEN_PREFILL
            and self.listen_prefill
            and STYLE == "line"
            and (not DESKTOP or MACOS)
            and not model_profile(VISION_MODEL).anthropic_api
            and is_own_server(VISION_URL)
            and not self.dictating
            and not self.pending_confirm
            and not self.pending_question
        ):
            # Note (Jiaxin Deng): the same capture as step 0's, since only a frame equal to the byte is reused.
            camera = self.make_executor(True, self.on_executor_event)
            self.screen = ScreenPrefill(
                camera.base_url,
                self.http,
                camera.emit,
                camera.key_variable,
                camera=camera,
                warmed=deque(maxlen=LISTEN_PREFILL_SENDS),
            )
            if MACOS:
                self.screen_capture_lease = (
                    camera.page,
                    camera.page.screen_stream.generation,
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
        if self.screen_capture_lease is not None:
            page, generation = self.screen_capture_lease
            self.screen_capture_lease = None
            if self.task is None or self.task.done():
                asyncio.create_task(page.stop_capture(generation))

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

    async def discard_speech(self, is_recognizing_discarded: bool) -> None:
        """Forgets what is being said, and, if asked, a finished utterance that has not become a request yet."""
        had_speech = bool(self.speech)
        if is_recognizing_discarded or self.held_transcription is None:
            self.drop_held_audio()
        else:
            pass
        self.drop_speech()
        self.preroll.clear()
        self.carried = self.pending_audio = b""
        self.carried_bytes = 0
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
            task, self.pending = self.pending, None
            self.utterance_final = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if is_spoken:
                await self.broadcast(
                    {"type": "ignored", "text": "", "reason": "no_speech"}
                )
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
        seconds = len(pcm) / 2 / MIC_RATE
        samples = array("h", pcm)
        rms = (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5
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
            starting = not self.speech
            if starting:
                start_turn(self.broadcast, None)
                self.tts_barge_in_speech_seconds = 0.0
                self.is_tts_interrupted_by_voice = False
                interrupted_text = self.pending_text
                carried_caption = self.finished_caption()
                self.hold(
                    source=None if self.hooks.hears_user else "speech", is_sound=True
                )
                self.hooks.on_speech_start()
                question_id = self.current_question_id()
                if self.carried and self.speech_question_id != question_id:
                    self.carried = b""
                self.speech_question_id = question_id
                # Only a transcript of the full previous audio can revise its conversation row.
                if not self.carried or len(self.carried) != len(self.pending_audio):
                    self.speech_caption = self.input_generation
                    carried_caption = None
                if not self.carried:
                    self.speech_offer = self.offer
                else:
                    pass
                self.close_screen()
                self.open_screen()
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                leading_audio = self.held_audio or list(self.preroll)
                self.drop_held_audio()
                self.speech = (
                    [self.carried, *leading_audio] if self.carried else leading_audio
                )
                self.carried_bytes = len(self.carried)
                self.carried = b""
                self.start_connecting()
            elif self.pending:
                # The user kept talking: what was computed from the partial utterance is discarded.
                self.pending.cancel()
                self.pending = None
            self.speech.append(pcm)
            self.speech_generation += 1
            if self.screen and not self.screen_task:
                self.screen_task = asyncio.create_task(self.prefill_screen(self.screen))
            self.silence_s = 0.0
            self.last_speech_end = None
            self.notify_speech_change()
            if self.partials:
                if starting:
                    self.listen_ahead.start_utterance()
                self.partials.feed(self.speech, len(self.speech) * seconds)
            else:
                pass
            if starting:
                self.first_words.reset()
            else:
                pass
            if (
                self.locked_task() is not None
                and not CLIENT
                and not self.hooks.hears_user
            ):
                self.first_words.feed(self.speech, len(self.speech) * seconds)
            else:
                pass
            utterance = self.speech
            if starting:
                if interrupted_text is not None and self.held_change is None:
                    await self.report_interrupted_text(interrupted_text)
                elif carried_caption is not None:
                    # The joined transcript revises this row only if the continuation finishes.
                    await self.broadcast(carried_caption)
                else:
                    pass
                if not utterance or self.speech is not utterance:
                    return
                else:
                    pass
            else:
                pass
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
            if starting:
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
                and not self.pending
                and spoken_s >= 0.1
            ):
                # Note (Jiaxin Deng): from here a capture or a new prefill would delay the router and step 0.
                self.pause_screen()
                self.first_words.pause()
                self.utterance_final = asyncio.Event()
                self.pending_audio = b"".join(self.speech)
                self.checking_stop = self.held_progress is not None
                # Latencies are measured from the true end of speech, not from the end of the silence.
                self.pending = asyncio.create_task(
                    self.handle_utterance(
                        self.pending_audio,
                        time.perf_counter() - self.silence_s,
                        self.utterance_final,
                        self.carried_bytes,
                        question_id=self.speech_question_id,
                        conversation_generation=self.conversation_generation,
                    )
                )
            if self.silence_s >= VAD_SILENCE_S:
                self.last_speech_end = time.perf_counter() - self.silence_s
                self.speech = []
                self.preroll.clear()
                if self.pending:
                    self.utterance_final.set()
                    if self.pending.done():
                        self.pending = None
                self.hooks.on_speech_end()
                self.release()
                await self.broadcast(
                    {
                        "type": "speech_stopped",
                        "speech_end_monotonic_ns": time.monotonic_ns()
                        - int(self.silence_s * 1e9),
                        "vad_endpoint_ns": time.monotonic_ns(),
                    }
                )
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
