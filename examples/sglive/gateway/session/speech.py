"""Finds utterances in the microphone audio and transcribes them."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import time
import wave
from array import array
from pathlib import Path

import httpx
from gateway.config import settings
from gateway.executor.executor import ScreenPrefill
from gateway.executor.options import CLIENT, DESKTOP, MACOS, STYLE
from gateway.executor.requests import is_own_server
from gateway.session.listen_ahead import LISTEN_AHEAD
from gateway.session.options import (
    ASR_MODEL,
    ASR_URL,
    VISION_MODEL,
    VISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import is_stop, only_vocabulary
from gateway.session.progress import CurrentProgress
from gateway.voice_hotkey import VoiceMode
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
MAX_CARRIED_BYTES = 12 * 16000 * 2
MIN_TOGGLE_RECORDING_SECONDS = 0.1
MIN_TOGGLE_RECORDING_BYTES = int(MIN_TOGGLE_RECORDING_SECONDS * MIC_RATE * 2)
MAX_TOGGLE_RECORDING_SECONDS = 120.0
MAX_TOGGLE_RECORDING_BYTES = int(MAX_TOGGLE_RECORDING_SECONDS * MIC_RATE * 2)
# Prefill the screen while the user speaks.
LISTEN_PREFILL = os.environ.get("LISTEN_PREFILL") == "1"
if LISTEN_PREFILL and LISTEN_AHEAD:
    raise RuntimeError("LISTEN_PREFILL=1 and LISTEN_AHEAD=1 cannot be used together")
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


class Speech:
    """The part of the gateway that listens."""

    current_progress: CurrentProgress
    input_generation: int
    is_unheard: bool

    def notify_speech_change(self) -> None:
        self.speech_event.set()
        self.speech_event = asyncio.Event()

    def sync_voice_hotkey(self) -> None:
        if self.hotkey_listener is not None:
            self.hotkey_listener.hotkey_enabled = self.voice_mode == "toggle"
        else:
            pass

    def voice_mode_event(self) -> dict[str, object]:
        return {
            "type": "voice_mode",
            "mode": self.voice_mode,
            "hotkey": self.voice_hotkey,
        }

    async def set_voice_mode(self, mode: VoiceMode) -> None:
        if mode not in ("vad", "toggle"):
            return
        else:
            pass
        changed = mode != self.voice_mode
        self.voice_mode = mode
        self.sync_voice_hotkey()
        if changed:
            self.start_toggle_on_mic_active = False
            if self.toggle_recording or self.speech:
                await self.discard_speech(is_recognizing_discarded=False)
            else:
                pass
        else:
            pass
        await self.broadcast(self.voice_mode_event())

    def schedule_voice_toggle(self) -> None:
        if self.voice_mode != "toggle":
            return
        else:
            asyncio.create_task(self.toggle_voice())

    async def toggle_voice(
        self, recording: bool | None = None, *, refresh_target: bool = True
    ) -> None:
        async with self.toggle_lock:
            if self.voice_mode != "toggle":
                return
            else:
                pass
            target = not self.toggle_recording if recording is None else recording
            if target == self.toggle_recording:
                return
            elif target:
                await self.start_toggle_utterance()
            else:
                await self.finish_toggle_utterance(refresh_target=refresh_target)

    def refresh_toggle_target(self, *, allow_own_fallback: bool = True) -> None:
        foreground = self.tabs.page.foreground()
        if not foreground:
            return
        else:
            pass
        own_process_ids = {
            process_id
            for process_id in (
                self.bar.process.pid if self.bar else None,
                self.client_process_id,
            )
            if process_id is not None
        }
        owner_process_id = (
            self.tabs.page.process_id(foreground) if own_process_ids else None
        )
        is_own = owner_process_id is not None and owner_process_id in own_process_ids
        if not is_own or (allow_own_fallback and self.input_target is None):
            self.input_target = foreground
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )
        else:
            pass

    async def start_toggle_utterance(self) -> None:
        now = time.perf_counter()
        generation = self.stop_generation
        has_pending_confirm = (
            self.pending_confirm is not None and not self.pending_confirm.done()
        )
        has_pending_question = self.pending_question is not None
        has_active_task = self.task is not None and not self.task.done()
        has_pending_route = self.pending is not None and not self.pending.done()
        preserve_context = (
            has_pending_confirm or has_pending_question or self.dictating
        )
        cancelled_task = False
        if not preserve_context and (has_active_task or has_pending_route):
            if has_pending_route:
                old_pending, self.pending = self.pending, None
                self.utterance_final = None
                self.pending_text = None
                self.checking_stop = False
                old_pending.cancel()
                await asyncio.gather(old_pending, return_exceptions=True)
            else:
                pass
            if has_active_task:
                cancelled_task = True
                await self.stop("superseded", now)
            else:
                pass
        else:
            pass
        if self.tts is not None and not cancelled_task:
            await self.tts.cancel("speech_started", stop_queued_audio=True)
        else:
            pass
        if self.voice_mode != "toggle" or self.stop_generation != generation:
            return
        else:
            pass
        self.tts_barge_in_speech_seconds = 0.0
        self.is_tts_interrupted_by_voice = False
        previous_target, previous_focus = self.input_target, self.input_focus
        self.hold()
        if DESKTOP and not CLIENT:
            self.input_target, self.input_focus = previous_target, previous_focus
            self.refresh_toggle_target(allow_own_fallback=False)
        else:
            pass
        carried = self.carried if preserve_context else b""
        if not preserve_context:
            self.pending_audio = b""
        else:
            pass
        self.carried = b""
        self.carried_bytes = len(carried)
        self.speech_question_id = self.current_question_id()
        self.close_screen()
        self.speech = [carried] if carried else []
        self.preroll.clear()
        self.silence_s = 0.0
        self.last_speech_end = None
        self.toggle_recording = True
        self.toggle_recorded_bytes = 0
        self.toggle_voiced_bytes = 0
        self.speech_generation += 1
        self.notify_speech_change()
        if self.connecting is None or self.connecting.done():
            self.connecting = asyncio.create_task(self.connect_early())
        else:
            pass
        await self.broadcast({"type": "speech_started"})

    async def finish_toggle_utterance(self, *, refresh_target: bool = True) -> None:
        if not self.toggle_recording:
            return
        else:
            pass
        now = time.perf_counter()
        pcm = b"".join(self.speech)
        recorded_bytes = self.toggle_recorded_bytes
        voiced_bytes = self.toggle_voiced_bytes
        carried_bytes = self.carried_bytes
        question_id = self.speech_question_id
        self.drop_speech()
        self.preroll.clear()
        self.carried = b""
        self.carried_bytes = 0
        self.silence_s = 0.0
        if carried_bytes == 0 and (
            recorded_bytes < MIN_TOGGLE_RECORDING_BYTES or not pcm or voiced_bytes == 0
        ):
            self.release()
            await self.broadcast({"type": "speech_stopped"})
            await self.broadcast({"type": "ignored", "text": "", "reason": "no_speech"})
            return
        else:
            pass
        has_pending_interaction = (
            self.pending_confirm is not None and not self.pending_confirm.done()
        ) or self.pending_question is not None
        if DESKTOP and not CLIENT and refresh_target and not has_pending_interaction:
            self.refresh_toggle_target(allow_own_fallback=False)
        else:
            pass
        self.pause_screen()
        self.last_speech_end = now
        final = asyncio.Event()
        final.set()
        self.utterance_final = final
        self.pending_audio = pcm
        self.checking_stop = self.held_progress is not None
        self.pending = asyncio.create_task(
            self.handle_utterance(
                pcm,
                now,
                final,
                carried_bytes,
                question_id=question_id,
            )
        )
        await self.broadcast({"type": "speech_stopped"})

    def drop_speech(self) -> None:
        """Forget an utterance that is cut off."""
        if len(self.speech) > NOISE_WINDOW_CHUNKS - NOISE_QUIETEST_CHUNKS:
            self.chunk_rms_levels.clear()
        else:
            pass
        self.toggle_recording = False
        self.toggle_recorded_bytes = 0
        self.toggle_voiced_bytes = 0
        self.speech.clear()
        self.notify_speech_change()

    def hold(self, *, keep_transcript: bool = False) -> None:
        self.input_generation += 1
        self.track_progress = (
            settings.task_progress
            and not settings.front_ws
            and (not DESKTOP or (MACOS and settings.native_client))
        )
        # Note (Zihao Wang): an utterance begun before a confirmation appeared must not answer it after recognition.
        self.held_progress = self.current_progress()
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
            self.pending.cancel()
            self.pending = None
            self.pending_text = None
        else:
            pass
        self.held_confirmation_id = self.confirmation_id
        self.checking_stop = keep_transcript
        if DESKTOP and not CLIENT:
            self.input_target = self.tabs.page.foreground()
            self.input_focus = (
                self.tabs.page.focus(self.input_target) if MACOS else None
            )
        if self.executor:
            self.executor.may_act.clear()

    def release(self) -> None:
        if self.speech or self.toggle_recording or self.pending:
            return
        elif self.partials:
            # note (XinhhD): When speech ends without a route, a late partial "stop" could hold the task again.
            self.partials.reset()
        else:
            pass
        self.held_progress = None
        if (
            self.executor
            and not self.composing
            and not self.is_unheard
            and self.hooks.may_release()
        ):
            self.executor.may_act.set()
        else:
            pass

    def resume_unheard(self) -> None:
        """The user has been understood again, so a task that waited for them goes on."""
        self.is_unheard = False
        self.release()

    def open_screen(self) -> None:
        if (
            LISTEN_PREFILL
            and STYLE == "line"
            and not DESKTOP
            and not VISION_MODEL.startswith("claude-")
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

    async def prefill_screen(self, screen: ScreenPrefill) -> None:
        """Keeps the current screen prefilled until the utterance ends, one request at a time."""
        while self.speech and self.clients and screen.sent < LISTEN_PREFILL_SENDS:
            if not screen.inflight:
                try:
                    # Note (Jiaxin Deng): one try. Executor.screenshot() ends by stopping a page that does not load.
                    shot = await screen.camera.capture()
                except PlaywrightError:
                    shot = None
                if shot and self.speech:
                    screen.head = self.look_head()
                    for body in await screen.bodies(shot):
                        if self.speech and not screen.inflight:
                            screen.warm(body)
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
        reply = await self.http.post(
            f"{ASR_URL}/audio/transcriptions",
            files={"file": ("utterance.wav", buffer.getvalue(), "audio/wav")},
            # Note (Jiaxin Deng): Qwen3-ASR takes the names as a prompt; without it "Slay the Spire 2" came out as "state despire".
            # Other ASR models reject a prompt or take it as the instruction.
            data={"model": ASR_MODEL}
            | (
                {"prompt": f"Keywords: {VOCABULARY}"}
                if VOCABULARY.strip() and "qwen3-asr" in ASR_MODEL.lower()
                else {}
            ),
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
        if VAD_TRACE:
            trace(f"asr {text!r}")
        return "" if only_vocabulary(text) else text

    async def discard_speech(self, is_recognizing_discarded: bool) -> None:
        """Forgets what is being said, and, if asked, a finished utterance that has not become a request yet."""
        had_speech = bool(self.speech) or self.toggle_recording
        self.drop_speech()
        self.preroll.clear()
        self.carried = self.pending_audio = b""
        self.carried_bytes = 0
        self.silence_s = 0.0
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
            await self.broadcast({"type": "speech_stopped"})

    async def hold_microphone(self, held: bool) -> None:
        """While the supervisor records for itself, the microphone may stay open, but nothing of it is heard."""
        self.microphone_held = held
        if held:
            self.start_toggle_on_mic_active = False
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
        if self.microphone_held:
            return
        seconds = len(pcm) / 2 / MIC_RATE
        samples = array("h", pcm)
        rms = (sum(sample * sample for sample in samples) / max(1, len(samples))) ** 0.5
        if self.voice_mode == "toggle":
            if not self.toggle_recording:
                self.mic_ms += seconds * 1000
                return
            else:
                pass
            if VAD_TRACE:
                trace(f"rms {rms:.0f}")
            else:
                pass
            remaining_bytes = MAX_TOGGLE_RECORDING_BYTES - self.toggle_recorded_bytes
            if remaining_bytes <= 0:
                await self.finish_toggle_utterance()
                self.mic_ms += seconds * 1000
                return
            else:
                chunk = pcm if len(pcm) <= remaining_bytes else pcm[:remaining_bytes]
            self.speech.append(chunk)
            self.toggle_recorded_bytes += len(chunk)
            if rms >= VAD_RMS:
                self.toggle_voiced_bytes += len(chunk)
            else:
                pass
            self.speech_generation += 1
            self.notify_speech_change()
            if self.front:
                await self.front_send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode(),
                        "sglang": {"seq": self.front_seq},
                    }
                )
                self.front_seq += 1
            else:
                pass
            self.mic_ms += seconds * 1000
            if self.toggle_recorded_bytes >= MAX_TOGGLE_RECORDING_BYTES:
                await self.finish_toggle_utterance()
            else:
                pass
            return
        else:
            pass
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
        self.cancel_pending = self.cancel_pending and not is_speech
        if VAD_TRACE:
            trace(f"rms {rms:.0f}")
        if is_speech:
            starting = not self.speech
            if starting:
                self.tts_barge_in_speech_seconds = 0.0
                self.is_tts_interrupted_by_voice = False
                interrupted_text = self.pending_text
                self.hold()
                self.hooks.on_speech_start()
                question_id = self.current_question_id()
                if self.carried and self.speech_question_id != question_id:
                    self.carried = b""
                self.speech_question_id = question_id
                if not self.carried:
                    self.speech_offer = self.offer
                else:
                    pass
                self.close_screen()
                self.open_screen()
                # Note (Jiaxin Deng): a word starts quieter than its loudest part; without the chunks just before it,
                # "停" lost its t and was heard as "赢".
                self.speech = (
                    [self.carried, *self.preroll]
                    if self.carried
                    else list(self.preroll)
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
                    self.listen_ahead.reset()
                self.partials.feed(self.speech, len(self.speech) * seconds)
            utterance = self.speech
            if starting:
                # Note (Sh-Gao): close only the unstarted text request, before the client starts tracking the new speech.
                if interrupted_text is not None:
                    event = {
                        "type": "ignored",
                        "text": interrupted_text,
                        "reason": "interrupted_by_speech",
                    }
                    if self.pending_request is not None:
                        event["request"] = self.pending_request
                    await self.broadcast(event)
                    if not utterance or self.speech is not utterance:
                        return
                    else:
                        pass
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
                await self.broadcast({"type": "speech_stopped"})
            self.notify_speech_change()

        if self.front:
            await self.front_send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                    "sglang": {"seq": self.front_seq},
                }
            )
            self.front_seq += 1
            # A frame's t_ms is on the front session's timeline: only the audio it was sent counts.
            self.mic_ms += seconds * 1000
