# SPDX-License-Identifier: Apache-2.0
"""Native full-duplex Sophon-Realtime on /v1/realtime: at every 200 ms unit the model judges whether the user has finished, and speaks when it has."""

from __future__ import annotations

import asyncio
import logging
import uuid

import numpy as np

from sglang_omni.models.sophon_realtime.duplex_backend import (
    ReplyRequest,
    SophonBackend,
)
from sglang_omni.models.sophon_realtime.duplex_config import (
    SophonDuplexOptions,
    TurnEvidence,
)
from sglang_omni.models.sophon_realtime.history import (
    History,
    OpenReply,
    conversation,
    resumes,
)
from sglang_omni.models.sophon_realtime.policy_config import SYSTEM_PROMPTS
from sglang_omni.models.sophon_realtime.session_audio import (
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    SPEECH_SAMPLE_RATE_HZ,
    EnergyVad,
)
from sglang_omni.models.sophon_realtime.speaker import ReplyLink, StreamedReply
from sglang_omni.models.sophon_realtime.turn_question import (
    IDLE,
    SPEAKING,
    STOP_AND_LISTEN,
    TAKE_TURN,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    PlaybackControl,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    SpeechStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    InteractionAdapter,
    OutputSink,
    PlaybackControlSink,
    Unit,
)

logger = logging.getLogger(__name__)

# The user's audio a reply hears at most
MAX_UTTERANCE_SECONDS = 15.0
LEAD_TRIM_SECONDS = 1.0
# Voiced input this long over a playing reply stops it
ONSET_MS = 100.0
# Audio before the next utterance that it keeps, as a reply ends
PRE_ROLL_SECONDS = 0.6
# The shortest audio the model judges
MIN_WINDOW_SECONDS = 0.4
# Speech this soon after a reply was asked for continues the user's utterance: the reply is dropped
MERGE_WINDOW_MS = 2000.0
FRAME_MS = FRAME_SAMPLES * 1000 / INPUT_SAMPLE_RATE_HZ
# While a reply plays, the model judges only units within this long of the user's voice
SPEAKING_LISTEN_MS = 1000.0
# The voice an utterance needs before the silence after it makes a fallback reply
FALLBACK_MIN_VOICE_MS = 300.0


class SophonDuplexAdapter(InteractionAdapter):
    """One full-duplex session: listens to every unit, speaks when the model judges the user finished, and stops when the user talks over it."""

    def __init__(self, backend: SophonBackend, options: SophonDuplexOptions) -> None:
        self.backend = backend
        self.options = options
        self.emit: OutputSink | None = None
        self.playback_control: PlaybackControlSink | None = None
        # The units, a client cancel and a truncate change the reply one at a time.
        self.lock = asyncio.Lock()
        # note (BKtensor): close does not wait for the lock, a turn question can hang until its timeout; once closed, nothing starts a reply.
        self.is_closed = False
        self.session_id = ""
        self.system_prompt = ""
        self.voice: str | None = None
        self.temperature = options.temperature
        self.top_p = options.top_p
        self.evidence = TurnEvidence(
            decay=options.evidence_decay, bound=options.evidence_bound
        )
        self.stop_evidence = TurnEvidence(
            decay=options.stop_decay, bound=options.stop_bound
        )
        self.vad = EnergyVad()
        # The user's audio since the last reply started, at 16 kHz
        self.listened = np.zeros(0, np.float32)
        self.voiced_ms = 0.0
        self.is_quiet_seen = False
        self.is_last_voiced = False
        # Input time of the last voiced frame, and whether the user spoke since the last reply started
        self.last_voice_ms = -1e9
        self.is_voice_heard = False
        self.heard_voice_ms = 0.0
        self.input_ms = 0.0
        self.history = History()
        self.link = ReplyLink()
        self.reply: OpenReply | None = None
        self.reply_task: asyncio.Task[None] | None = None
        self.request_id = ""
        # Input time at which the open reply's audio, played in real time, ends
        self.playback_end_ms = 0.0
        self.first_audio_ms: float | None = None
        self.turns = 0

    def set_playback_control_sink(self, sink: PlaybackControlSink | None) -> None:
        self.playback_control = sink

    @property
    def language(self) -> str:
        language = self.options.language[:2].lower()
        return language if language in SYSTEM_PROMPTS else "en"

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.emit = emit
        self.session_id = session_id
        extension = config.get("sglang", {})
        sampling = extension.get("sampling", {})
        self.system_prompt = (
            config.get("instructions")
            or self.options.system_prompt
            or SYSTEM_PROMPTS[self.language]
        )
        self.voice = extension.get("voice") or self.options.voice or None
        self.temperature = float(sampling.get("temperature", self.temperature))
        self.top_p = float(sampling.get("top_p", self.top_p))

    async def process(self, unit: Unit) -> int:
        async with self.lock:
            if self.is_closed:
                pass
            else:
                await self.listen(unit)
        return unit.real_samples

    async def listen(self, unit: Unit) -> None:
        pcm = np.frombuffer(unit.pcm, dtype="<i2")[: unit.real_samples]
        samples = pcm.astype(np.float32) / 32768.0
        self.listened = np.concatenate([self.listened, samples])[
            -int(MAX_UTTERANCE_SECONDS * INPUT_SAMPLE_RATE_HZ) :
        ]
        self.input_ms += unit.real_samples * 1000 / INPUT_SAMPLE_RATE_HZ
        reply = self.reply
        if reply is not None and self.is_playing():
            if await self.is_talked_over(samples) and self.reply is reply:
                logger.info(f"speech over the reply of turn {reply.turn} -> stop")
                await self.stop_reply("cancelled", "turn_detected")
            else:
                pass
        else:
            self.track_noise(samples)
            await self.judge()

    def is_playing(self) -> bool:
        is_generating = self.reply_task is not None and not self.reply_task.done()
        return is_generating or self.input_ms < self.playback_end_ms

    async def is_talked_over(self, samples: np.ndarray) -> bool:
        """While a reply plays: the model judges, on what the user's side sent since the reply started, whether to stop and listen."""
        if self.options.barge_in == "energy":
            return self.heard_onset(samples)
        elif not self.note_voice(samples, idle=False, within_ms=SPEAKING_LISTEN_MS):
            # No voice over the reply: nothing to judge, the evidence decays.
            self.stop_evidence.update(0.0)
            return False
        else:
            window = self.listened[-int(self.options.window_s * INPUT_SAMPLE_RATE_HZ) :]
            if window.size < MIN_WINDOW_SECONDS * INPUT_SAMPLE_RATE_HZ:
                return False
            else:
                probabilities = await self.ask(window, "", SPEAKING)
                return probabilities is not None and self.stop_evidence.update(
                    probabilities[STOP_AND_LISTEN]
                )

    async def ask(
        self, window: np.ndarray, assistant_said: str, state: str
    ) -> list[float] | None:
        """The action question; None when it failed, which the caller takes as "keep doing what you do", as the cascade policy does."""
        try:
            probabilities = await self.backend.turn_probabilities(
                window, self.language, assistant_said, state
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning(f"action question failed: {error!r}")
            return None
        if len(probabilities) < 2:
            logger.warning(f"action question gave {probabilities!r}")
            return None
        else:
            return probabilities

    def heard_onset(self, samples: np.ndarray) -> bool:
        """The energy onset of the user's voice after a quiet frame: the stop rule until the model judges talk over its own speech."""
        for start in range(0, samples.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            voiced, _ = self.vad.is_voiced(
                samples[start : start + FRAME_SAMPLES], idle=False
            )
            # Voice that was already going on when the reply started is not an onset.
            self.is_quiet_seen = self.is_quiet_seen or not voiced
            if voiced and self.is_quiet_seen:
                self.voiced_ms += FRAME_MS
            else:
                self.voiced_ms = 0.0
            if self.voiced_ms >= ONSET_MS:
                self.voiced_ms = 0.0
                return True
            else:
                pass
        return False

    def note_voice(self, samples: np.ndarray, idle: bool, within_ms: float) -> bool:
        """Note the voiced frames of a unit; whether the user's side had voice within the last within_ms."""
        for start in range(0, samples.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            voiced, _ = self.vad.is_voiced(
                samples[start : start + FRAME_SAMPLES], idle=idle
            )
            if voiced:
                end_ms = (
                    (start + FRAME_SAMPLES - samples.size) * 1000 / INPUT_SAMPLE_RATE_HZ
                )
                self.last_voice_ms = self.input_ms + end_ms
            else:
                pass
        return self.input_ms - self.last_voice_ms <= within_ms

    def track_noise(self, samples: np.ndarray) -> None:
        """The energy VAD learns the noise floor while no reply plays, and notes the user's voice."""
        for start in range(0, samples.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            self.is_last_voiced, _ = self.vad.is_voiced(
                samples[start : start + FRAME_SAMPLES], idle=True
            )
            if self.is_last_voiced:
                end_ms = (
                    (start + FRAME_SAMPLES - samples.size) * 1000 / INPUT_SAMPLE_RATE_HZ
                )
                if self.is_new_utterance(self.input_ms + end_ms):
                    # The voice before was a blip the silence after it already passed over.
                    self.heard_voice_ms = 0.0
                else:
                    pass
                self.last_voice_ms = self.input_ms + end_ms
                self.is_voice_heard = True
                self.heard_voice_ms += FRAME_MS
            else:
                pass
        self.voiced_ms = 0.0

    def is_new_utterance(self, voice_ms: float) -> bool:
        """Whether voice at voice_ms follows a silence long enough to have ended the user's turn: fallback_s, or listen_s without a fallback."""
        gap_s = (
            self.options.fallback_s
            if self.options.fallback_s > 0
            else self.options.listen_s
        )
        return voice_ms - self.last_voice_ms >= gap_s * 1000

    async def judge(self) -> None:
        """Ask the model whether the user has finished, on the last window of what it heard."""
        if self.reply is not None:
            # A reply that played to its end: what was heard meanwhile is its echo, not the next utterance.
            self.listened = self.listened[
                -int(PRE_ROLL_SECONDS * INPUT_SAMPLE_RATE_HZ) :
            ]
            self.end_reply()
        else:
            pass
        quiet_ms = self.input_ms - self.last_voice_ms
        if (
            self.is_voice_heard
            and self.options.fallback_s > 0
            and quiet_ms >= self.options.fallback_s * 1000
            and self.heard_voice_ms >= FALLBACK_MIN_VOICE_MS
        ):
            # The user spoke and has been quiet for fallback_s: the model answers even if it has not judged the turn finished.
            await self.start_reply(fallback=True)
            return
        else:
            pass
        if not self.is_voice_heard or quiet_ms > self.options.listen_s * 1000:
            # Silence and noise alone never make the model speak, and cost no question.
            self.evidence.reset()
            return
        else:
            pass
        window = self.listened[-int(self.options.window_s * INPUT_SAMPLE_RATE_HZ) :]
        probabilities = await self.ask(window, self.history.last_said, IDLE)
        if probabilities is None:
            # A failed question is a "wait": the silence goes on toward the fallback.
            pass
        elif self.evidence.update(probabilities[TAKE_TURN]):
            await self.start_reply()
        else:
            pass

    async def start_reply(self, fallback: bool = False) -> None:
        assert self.emit is not None
        if self.is_closed:
            # A question that was in flight when the session closed: its answer starts nothing.
            return
        else:
            pass
        self.turns += 1
        self.is_voice_heard = False
        self.heard_voice_ms = 0.0
        self.evidence.reset()
        self.stop_evidence.reset()
        user, self.listened = self.listened, np.zeros(0, np.float32)
        reply = OpenReply(
            turn=self.turns, kind="answer", user=user, started_ms=self.input_ms
        )
        self.reply = reply
        self.first_audio_ms = None
        self.voiced_ms = 0.0
        # A reply asked for in a pause stops at the next voice; one asked for while voice went on waits for a quiet frame.
        self.is_quiet_seen = not self.is_last_voiced
        self.playback_end_ms = self.input_ms
        self.request_id = f"{self.session_id}-r{reply.turn}-{uuid.uuid4().hex[:8]}"
        request = ReplyRequest(
            messages=conversation(
                self.system_prompt,
                [],
                self.history.exchanges,
                user,
                self.options.assistant_audio,
            ),
            language=self.language,
            voice=self.voice,
            max_tokens=self.options.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if fallback:
            logger.info(
                f"turn {reply.turn}: the user has been quiet for {self.options.fallback_s} s -> fallback"
            )
        else:
            logger.info(f"turn {reply.turn}: the model judged the user finished")
        await self.emit(ResponseStarted(self.response_id(reply)))
        self.reply_task = asyncio.create_task(self.stream(reply, request))

    def response_id(self, reply: OpenReply) -> str:
        return f"resp-{self.session_id}-{reply.turn}"

    async def stream(self, reply: OpenReply, request: ReplyRequest) -> None:
        assert self.emit is not None
        response_id = self.response_id(reply)
        item_id = response_id + "-item"
        streamed = StreamedReply(
            turn=reply.turn,
            link=self.link,
            lead_trim_samples=int(LEAD_TRIM_SECONDS * SPEECH_SAMPLE_RATE_HZ),
        )
        try:
            async for piece in self.backend.speak(request, self.request_id):
                if piece.text:
                    shown = streamed.add_text(piece.text)
                    reply.text = streamed.shown
                    if shown:
                        await self.emit(TextDelta(response_id, item_id, shown))
                    else:
                        pass
                elif piece.audio is not None:
                    samples = streamed.add_audio(piece.audio)
                    if samples.size == 0:
                        continue
                    else:
                        pass
                    if self.first_audio_ms is None:
                        self.first_audio_ms = self.input_ms
                    else:
                        pass
                    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
                    await self.emit(AudioDelta(response_id, item_id, pcm.tobytes()))
                    reply.progress = (len(reply.text), streamed.audio_ms)
                    self.playback_end_ms = self.first_audio_ms + streamed.audio_ms
                else:
                    pass
        except (RuntimeError, ValueError) as error:
            # A failed reply ends its response; the session goes on listening.
            logger.warning(f"reply of turn {reply.turn} failed: {error!r}")
            is_failed = True
        else:
            is_failed = False
        finally:
            streamed.end()
        if is_failed:
            await self.finish(reply, "failed", "error")
        else:
            await self.finish(reply, "completed", "stop")

    async def finish(
        self, reply: OpenReply, status: ResponseStatus, reason: str
    ) -> None:
        assert self.emit is not None
        response_id = self.response_id(reply)
        item_id = response_id + "-item"
        has_audio = reply.progress[1] > 0
        await self.emit(TextFinished(response_id, item_id, reply.text))
        if has_audio:
            await self.emit(AudioFinished(response_id, item_id))
        else:
            pass
        await self.emit(
            ResponseFinished(
                response_id, item_id, reply.text, has_audio, status, reason
            )
        )

    async def stop_reply(self, status: ResponseStatus, reason: str) -> None:
        """Stop the open reply where the listener is: the history keeps what was played by now."""
        reply = self.reply
        if reply is None:
            # Another stop got here first.
            return
        else:
            pass
        assert self.emit is not None
        task, self.reply_task = self.reply_task, None
        # Speech that stops a reply opens the user's next utterance.
        self.is_voice_heard = self.is_voice_heard or reason == "turn_detected"
        if reason == "turn_detected":
            # Audio goes out faster than it plays, so the client may still be playing a reply whose response has ended: speech_started tells it to stop.
            await self.emit(
                SpeechStarted(
                    f"item-{self.session_id}-user-{reply.turn + 1}",
                    max(0.0, self.input_ms - ONSET_MS),
                )
            )
        else:
            pass
        if self.playback_control is not None:
            self.playback_control(PlaybackControl(self.response_id(reply), "interrupt"))
        else:
            pass
        if task is not None and not task.done():
            task.cancel()
            await self.backend.abort(self.request_id)
            await asyncio.gather(task, return_exceptions=True)
            await self.finish(reply, status, reason)
        else:
            pass
        if self.reply is not reply:
            # A cancel that came in while this one waited for the task already ended the reply.
            return
        elif reason == "turn_detected" and resumes(
            reply, self.input_ms, MERGE_WINDOW_MS
        ):
            # The user went on talking: the reply leaves no history, and the next one hears both utterances.
            assert reply.user is not None
            logger.info(f"user resumed right after turn {reply.turn} -> merge")
            self.listened = np.concatenate([reply.user, self.listened])[
                -int(MAX_UTTERANCE_SECONDS * INPUT_SAMPLE_RATE_HZ) :
            ]
            self.reply = None
            self.link.forget(reply.turn)
            self.playback_end_ms = self.input_ms
            self.evidence.reset()
            return
        else:
            pass
        # The onset that stopped the reply opens the next utterance.
        self.listened = self.listened[
            -int((PRE_ROLL_SECONDS + ONSET_MS / 1000) * INPUT_SAMPLE_RATE_HZ) :
        ]
        reply.is_interrupted = True
        played_ms = (
            self.input_ms - self.first_audio_ms
            if self.first_audio_ms is not None
            else 0.0
        )
        if reply.heard_ms is not None:
            # note (shichangs): The client may have reported less playback than the input clock suggests.
            played_ms = min(played_ms, reply.heard_ms)
        else:
            pass
        reply.heard_ms = max(0.0, min(played_ms, reply.progress[1]))
        self.playback_end_ms = self.input_ms
        self.end_reply()

    def end_reply(self) -> None:
        """Write the ended reply into the history."""
        reply, self.reply = self.reply, None
        assert reply is not None
        self.history.remember(
            reply,
            self.link,
            assistant_audio=self.options.assistant_audio,
            max_turns=self.options.history_turns,
            max_seconds=self.options.history_seconds,
        )
        self.evidence.reset()

    async def cancel(self) -> None:
        async with self.lock:
            if self.reply is not None and self.is_playing():
                await self.stop_reply("cancelled", "client_cancelled")
            else:
                pass

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        """The client played only audio_end_ms of a reply: the history keeps that much of it, if it is still the latest."""
        async with self.lock:
            reply = self.reply
            if reply is not None and item_id == self.response_id(reply) + "-item":
                # Still open: applied when it ends.
                reply.heard_ms = (
                    audio_end_ms
                    if reply.heard_ms is None
                    else min(reply.heard_ms, audio_end_ms)
                )
                return
            else:
                pass
            latest = self.history.last_reply
            if latest is None or item_id != self.response_id(latest) + "-item":
                logger.info(f"truncate of {item_id} ignored: not the latest reply")
                return
            else:
                self.history.truncate(
                    latest.turn,
                    audio_end_ms,
                    assistant_audio=self.options.assistant_audio,
                )

    async def close(self) -> None:
        self.is_closed = True
        task, self.reply_task = self.reply_task, None
        if task is not None and not task.done():
            task.cancel()
            await self.backend.abort(self.request_id)
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass
