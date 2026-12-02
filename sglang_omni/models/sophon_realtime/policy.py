# SPDX-License-Identifier: Apache-2.0
"""The turn-taking policy of a Sophon-Realtime Session.

A 20 ms energy VAD finds the user's speech and keeps 0.6 s before the onset. At pause checkpoints the thinker answers the turn question over HTTP, and a reply starts when P(finished) reaches that checkpoint's threshold, or after fallback_s of silence. A draft of the reply starts spec_at_s into the pause and the speaker holds it until the turn is judged finished.

Each reply hears the whole conversation: the system prompt, earlier user speech, earlier replies as audio when they were heard whole and as text when cut, and the new speech. Speech over a reply stops it and the history keeps what was heard. Speech within merge_window_s of a reply's start means the turn had not ended, so that reply is dropped and both utterances are answered together. A back-channel right after a reply was cut makes the reply continue where it stopped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator

import httpx
import numpy as np

from sglang_omni.models.sophon_realtime.history import (
    CutReply,
    Exchange,
    OpenReply,
    ReplyKind,
    conversation,
    heard,
)
from sglang_omni.models.sophon_realtime.policy_config import (
    DEFAULT_LANGUAGE,
    SYSTEM_PROMPTS,
    SophonPolicyConfig,
    turn_question_body,
)
from sglang_omni.models.sophon_realtime.session_audio import (
    FRAME_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    EnergyVad,
    Utterance,
)
from sglang_omni.models.sophon_realtime.speaker import RELEASE, REPLY_LINKS, ReplyLink
from sglang_omni.models.sophon_realtime.turn_question import BACKCHANNEL, FINISHED
from sglang_omni.models.streaming_cascade.base import (
    StreamComponent,
    bearer_headers,
    control_chunk,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    INTERRUPT,
    MESSAGES,
    PCM16,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT,
    TEXT_DELTA,
    TRUNCATE,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

ONSET_MS = 100.0
MIN_SPEECH_MS = 120.0
# An utterance this short may be a back-channel
SHORT_SPEECH_MS = 1500.0
# Input time an interrupted reply waits for the graph's reply.delivered before its history is written without it
DELIVERY_WAIT_MS = 1500.0
PERIODIC_MIN_FRAMES = 25
PERIODIC_WINDOW_FRAMES = 150


class SophonPolicy(StreamComponent):
    """When the user has finished, what each reply hears, and what happens to a reply the user talks over."""

    def __init__(self, config: SophonPolicyConfig) -> None:
        self.config = config
        self.emit: ChunkEmitter | None = None
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
        )
        self.vad = EnergyVad(min_statistics=config.vad_min_statistics)
        self.utterance = Utterance()
        self.history: list[Exchange] = []
        self.reply: OpenReply | None = None
        # Interrupted, waiting for reply.delivered
        self.cut_reply: OpenReply | None = None
        self.cut_since_ms = 0.0
        # A speculative answer not released yet
        self.draft: OpenReply | None = None
        self.cut: CutReply | None = None
        # The latest answer, merged away if the user resumes right after it
        self.merge_from: OpenReply | None = None
        # The latest reply in the history, for a client truncate
        self.last_reply: OpenReply | None = None
        self.turns = 0
        self.input_ms = 0.0
        self.rest = np.zeros(0, np.float32)
        self.last_said = ""
        self.checks: set[asyncio.Task[None]] = set()
        self.link_id = uuid.uuid4().hex
        self.link: ReplyLink | None = None

    def adopt(self, previous: StreamComponent) -> None:
        """Keep the Session's state when a session.update replaces this node's options."""
        if isinstance(previous, SophonPolicy):
            for name in (
                "emit",
                "vad",
                "utterance",
                "history",
                "reply",
                "cut_reply",
                "cut_since_ms",
                "draft",
                "cut",
                "merge_from",
                "last_reply",
                "turns",
                "input_ms",
                "rest",
                "last_said",
                "checks",
                "link_id",
                "link",
            ):
                setattr(self, name, getattr(previous, name))
            self.vad.min_statistics = self.config.vad_min_statistics
        else:
            pass

    def state_bytes(self) -> int:
        samples = sum(
            exchange.user.size for exchange in self.history if exchange.user is not None
        )
        samples += sum(
            exchange.audio.size
            for exchange in self.history
            if exchange.audio is not None
        )
        samples += sum(frame.size for frame in self.utterance.frames)
        return 4 * samples

    @property
    def system_prompt(self) -> str:
        return self.config.system_prompt or SYSTEM_PROMPTS[self.language]

    @property
    def language(self) -> str:
        language = (self.config.language or DEFAULT_LANGUAGE)[:2].lower()
        return language if language in SYSTEM_PROMPTS else "en"

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        if self.link is None:
            self.link = ReplyLink()
            REPLY_LINKS[self.link_id] = self.link
        else:
            pass
        try:
            async for chunk in inputs:
                self.handle(chunk)
        finally:
            for task in list(self.checks):
                task.cancel()

    async def control(self, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT and self.reply is not None:
            self.interrupt_reply()
        elif control_type(event) == REPLY_PROGRESS:
            for reply in (self.reply, self.cut_reply):
                if reply is not None and event.turn == reply.turn:
                    reply.progress = (
                        int(event.payload["text_end"]),
                        float(event.payload["audio_ms"]),
                    )
                else:
                    pass
        else:
            pass

    async def close(self) -> None:
        REPLY_LINKS.pop(self.link_id, None)
        await self.client.aclose()

    def handle(self, chunk: TimedChunk) -> None:
        if chunk.format == PCM16 and isinstance(chunk.payload, bytes):
            self.input_ms = chunk.t_start_ms
            pcm = np.frombuffer(chunk.payload, dtype="<i2")
            self.listen(pcm.astype(np.float32) / 32768.0)
        elif (
            chunk.format == TEXT_DELTA
            and self.reply is not None
            and chunk.turn == self.reply.turn
        ):
            self.reply.text += str(chunk.payload.get("text") or "")
        elif control_type(chunk) == TURN_DONE:
            self.end_reply(chunk.turn)
        elif control_type(chunk) == REPLY_DELIVERED:
            self.cut_interrupted(chunk.turn, float(chunk.payload["audio_ms"]))
        elif control_type(chunk) == TRUNCATE:
            self.truncate_last(float(chunk.payload["t_ms"]))
        elif control_type(chunk) == SPEECH_STARTED and self.config.barge_in == "vad":
            # Only a VAD node sends speech boundaries to the policy; the client hears of speech from it.
            assert self.emit is not None
            t_ms = float(chunk.payload.get("t_ms", self.input_ms))
            self.emit(control_chunk(SPEECH_STARTED, t_ms=t_ms, turn=None))
            if self.reply is not None:
                logger.info(f"speech over the reply of turn {self.reply.turn} -> stop")
                self.interrupt_reply()
            else:
                pass
        elif control_type(chunk) == COMMIT and self.utterance.frames:
            self.utterance.is_finished = True
            self.maybe_reply()
        else:
            pass

    def listen(self, samples: np.ndarray) -> None:
        samples = np.concatenate([self.rest, samples]) if self.rest.size else samples
        frame_count = samples.size // FRAME_SAMPLES
        self.rest = samples[frame_count * FRAME_SAMPLES :].copy()
        utterance = self.utterance
        for i in range(frame_count):
            frame = samples[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            if utterance.speech_ms == 0:
                utterance.push_pre_roll(frame)
                voiced, _ = self.vad.is_voiced(frame, idle=True)
                if voiced:
                    utterance.voiced_ms += FRAME_MS
                    if utterance.voiced_ms >= ONSET_MS:
                        self.speech_onset(self.input_ms + i * FRAME_MS)
                    else:
                        pass
                else:
                    utterance.voiced_ms = 0.0
            else:
                utterance.frames.append(frame)
                voiced, rms = self.vad.is_voiced(frame, idle=False)
                if self.config.periodic_s > 0:
                    utterance.segment_rms.append(rms)
                else:
                    pass
                if voiced and utterance.silence_ms > 0:
                    utterance.generation += 1
                    utterance.is_check_running = False
                    utterance.is_finished = False
                    utterance.is_fallback = False
                    self.drop_draft()
                else:
                    pass
                if voiced:
                    utterance.speech_ms += FRAME_MS
                    utterance.silence_ms = 0.0
                    utterance.next_check = 0
                else:
                    utterance.silence_ms += FRAME_MS
        self.input_ms += frame_count * FRAME_MS
        if (
            self.cut_reply is not None
            and self.input_ms - self.cut_since_ms > DELIVERY_WAIT_MS
        ):
            logger.warning(
                f"no reply.delivered for turn {self.cut_reply.turn}, keeping none of it"
            )
            self.cut_interrupted(self.cut_reply.turn, 0.0)
        else:
            pass
        utterance_ms = utterance.speech_ms + utterance.silence_ms
        if (
            utterance.speech_ms > 0
            and utterance_ms > self.config.max_utterance_s * 1000
        ):
            utterance.is_finished = True
        else:
            pass
        self.pace()

    def speech_onset(self, t_ms: float) -> None:
        assert self.emit is not None
        utterance = self.utterance
        if self.config.barge_in == "energy":
            onset_ms = max(0.0, t_ms - utterance.voiced_ms)
            self.emit(control_chunk(SPEECH_STARTED, t_ms=onset_ms, turn=None))
        else:
            pass
        merged = self.take_merge(t_ms)
        if self.reply is not None and (
            merged is not None or self.config.barge_in == "energy"
        ):
            self.interrupt_reply()
        else:
            pass
        utterance.frames = ([merged] if merged is not None else []) + utterance.pre_roll
        utterance.pre_roll = []
        utterance.speech_ms = utterance.voiced_ms
        utterance.silence_ms = 0.0
        utterance.next_check = 0
        utterance.generation += 1
        utterance.max_finished = 0.0
        utterance.last_backchannel = 0.0
        utterance.segment_rms = []

    def take_merge(self, t_ms: float) -> np.ndarray | None:
        """The previous utterance, when the user went on talking right after its reply was asked for."""
        candidate, self.merge_from = self.merge_from, None
        if (
            candidate is None
            or t_ms - candidate.started_ms >= self.config.merge_window_s * 1000
        ):
            return None
        elif candidate is self.reply:
            candidate.is_voided = True
        elif self.history and self.history[-1].user is candidate.user:
            self.history.pop()
            self.last_said = self.history[-1].text if self.history else ""
        else:
            return None
        gap_seconds = (t_ms - candidate.started_ms) / 1000
        logger.info(
            f"user resumed {gap_seconds:.2f} s after the reply of turn {candidate.turn} -> merge"
        )
        return candidate.user

    def pace(self) -> None:
        """Ask the turn question at each checkpoint of the pause, and periodically in noise; fall back, then reply."""
        utterance, config = self.utterance, self.config
        if utterance.speech_ms < MIN_SPEECH_MS:
            return
        else:
            pass
        if (
            config.periodic_s > 0
            and not utterance.is_check_running
            and not utterance.is_finished
            and utterance.silence_ms < config.checks[0] * 1000
            and utterance.speech_ms >= config.periodic_min_speech_s * 1000
            and self.input_ms - utterance.periodic_at_ms >= config.periodic_s * 1000
            and len(utterance.segment_rms) >= PERIODIC_MIN_FRAMES
        ):
            levels = sorted(utterance.segment_rms[-PERIODIC_WINDOW_FRAMES:])
            low, peak = levels[len(levels) // 10], levels[int(len(levels) * 0.97)]
            utterance.periodic_at_ms = self.input_ms
            if low > 0 and peak / low >= config.periodic_dynamic_range:
                self.ask(config.periodic_threshold, 0)
            else:
                pass
        else:
            pass
        if (
            not utterance.is_check_running
            and not utterance.is_finished
            and utterance.next_check < len(config.checks)
            and utterance.silence_ms >= config.checks[utterance.next_check] * 1000
        ):
            utterance.next_check += 1
            self.ask(config.thresholds[utterance.next_check - 1], utterance.next_check)
        else:
            pass
        if (
            utterance.silence_ms >= config.fallback_s * 1000
            and not utterance.is_finished
            and not utterance.wants_resume
        ):
            if (
                config.ignore_short
                and utterance.speech_ms < SHORT_SPEECH_MS
                and (utterance.last_backchannel > 0.5 or utterance.max_finished < 0.05)
            ):
                logger.info(
                    f"short non-turn sound ignored (speech {utterance.speech_ms:.0f} ms)"
                )
                self.drop_draft()
                self.utterance = Utterance(generation=utterance.generation + 1)
                return
            elif self.is_backchannel_over_cut(at_fallback=True):
                utterance.wants_resume = True
            else:
                utterance.is_finished = True
                utterance.is_fallback = True
        else:
            pass
        if (
            config.spec_at_s > 0
            and self.draft is None
            and not utterance.is_finished
            and not utterance.wants_resume
            and self.reply is None
            and self.cut_reply is None
            and utterance.silence_ms >= config.spec_at_s * 1000
            and utterance.speech_ms >= config.spec_min_speech_s * 1000
        ):
            self.start_draft()
        else:
            pass
        self.maybe_reply()

    def ask(self, threshold: float, index: int) -> None:
        utterance = self.utterance
        utterance.is_check_running = True
        task = asyncio.ensure_future(
            self.check(utterance.samples(), utterance.generation, threshold, index)
        )
        self.checks.add(task)
        task.add_done_callback(self.checks.discard)

    def is_backchannel_over_cut(self, at_fallback: bool = False) -> bool:
        utterance, config = self.utterance, self.config
        window_s = config.bc_window_s + (config.fallback_s if at_fallback else 0.0)
        return (
            config.bc_resume
            and self.cut is not None
            and self.input_ms - self.cut.t_ms < window_s * 1000
            and utterance.speech_ms < SHORT_SPEECH_MS
            and utterance.last_backchannel >= config.bc_threshold
            and utterance.last_backchannel > utterance.max_finished
        )

    async def check(
        self, samples: np.ndarray, generation: int, threshold: float, index: int
    ) -> None:
        start_seconds = time.perf_counter()
        try:
            probabilities = await self.turn_probabilities(samples)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            logger.warning(f"turn question failed: {error!r}")
            probabilities = None
        utterance = self.utterance
        if utterance.generation != generation:
            # The user spoke again: this pause is over.
            return
        else:
            pass
        utterance.is_check_running = False
        if probabilities is not None:
            p_finished = probabilities[FINISHED]
            utterance.max_finished = max(utterance.max_finished, p_finished)
            utterance.last_backchannel = probabilities[BACKCHANNEL]
            if self.is_backchannel_over_cut():
                utterance.wants_resume = True
            elif p_finished >= threshold:
                utterance.is_finished = True
                utterance.is_periodic_hit = utterance.is_periodic_hit or index == 0
            else:
                pass
            finished_text = f"{p_finished:.2f}"
        else:
            finished_text = "na"
        if utterance.wants_resume:
            outcome = "resume"
        elif utterance.is_finished:
            outcome = "reply"
        else:
            outcome = "wait"
        elapsed_ms = (time.perf_counter() - start_seconds) * 1000
        logger.info(
            f"turn check #{index} P(finished)={finished_text} "
            f"P(backchannel)={utterance.last_backchannel:.2f} thr={threshold:.2f} "
            f"({elapsed_ms:.0f} ms) -> {outcome}"
        )
        self.maybe_reply()

    async def turn_probabilities(self, samples: np.ndarray) -> list[float] | None:
        response = await self.client.post(
            f"{self.config.base_url}/chat/completions",
            json=turn_question_body(
                self.config.model, samples, self.language, self.last_said
            ),
        )
        response.raise_for_status()
        answer = json.loads(response.json()["choices"][0]["message"]["content"])
        return answer.get("probs")

    def start_draft(self) -> None:
        """Start writing the answer early in the pause; the speaker holds it until the turn is judged finished."""
        assert self.emit is not None
        utterance = self.utterance
        self.turns += 1
        self.draft = OpenReply(
            turn=self.turns,
            kind="answer",
            user=utterance.samples(),
            started_ms=self.input_ms,
            generation=utterance.generation,
        )
        self.emit(self.request(self.draft, is_draft=True))

    def drop_draft(self) -> None:
        if self.draft is not None:
            assert self.emit is not None
            self.emit(control_chunk(INTERRUPT, turn=self.draft.turn))
            if self.link is not None:
                self.link.forget(self.draft.turn)
            else:
                pass
            self.draft = None
        else:
            pass

    def maybe_reply(self) -> None:
        """Answer or resume a finished utterance, once the history of an interrupted reply is known."""
        utterance, config = self.utterance, self.config
        if (
            not (utterance.is_finished or utterance.wants_resume)
            or not utterance.frames
            or self.cut_reply is not None
        ):
            return
        elif (
            utterance.is_finished
            and not utterance.is_periodic_hit
            and config.min_release_s > 0
            and utterance.speech_ms >= config.min_release_after_s * 1000
            and utterance.silence_ms < config.min_release_s * 1000
        ):
            # Judged finished, but the pause is still short.
            return
        elif self.reply is not None:
            # A reply still playing when the next one is due ends here.
            self.interrupt_reply()
            if self.cut_reply is not None:
                return
            else:
                pass
        else:
            pass
        assert self.emit is not None
        stopped_ms = self.input_ms - utterance.silence_ms
        self.emit(control_chunk(SPEECH_STOPPED, t_ms=stopped_ms, turn=None))
        fallback_note = " (fallback)" if utterance.is_fallback else ""
        if (
            utterance.wants_resume
            and self.cut is not None
            and self.history
            and self.history[-1] is self.cut.exchange
        ):
            self.drop_draft()
            cut, self.cut = self.cut, None
            self.utterance = Utterance(generation=utterance.generation + 1)
            self.open_reply(
                "resume", cut.exchange.user, exchange=cut.exchange, prefix=cut.said
            )
            return
        else:
            pass
        draft, self.draft = self.draft, None
        if draft is not None and draft.generation == utterance.generation:
            self.announce_turn(draft.turn)
            self.emit(control_chunk(RELEASE, turn=draft.turn))
            draft.started_ms = self.input_ms
            self.reply = draft
            logger.info(
                f"answer of turn {draft.turn} released (draft) "
                f"{utterance.silence_ms:.0f} ms into the pause{fallback_note}"
            )
        else:
            if draft is not None:
                self.emit(control_chunk(INTERRUPT, turn=draft.turn))
            else:
                pass
            self.open_reply("answer", utterance.samples())
            logger.info(
                f"answer of turn {self.turns} asked for "
                f"{utterance.silence_ms:.0f} ms into the pause{fallback_note}"
            )
        self.cut = None
        self.merge_from = self.reply
        self.utterance = Utterance(generation=utterance.generation + 1)

    def announce_turn(self, turn: int) -> None:
        assert self.emit is not None
        self.emit(control_chunk(TURN_QUEUED, turn=turn))
        self.emit(control_chunk(TURN_STARTED, turn=turn))

    def open_reply(
        self,
        kind: ReplyKind,
        user: np.ndarray | None,
        *,
        exchange: Exchange | None = None,
        prefix: str = "",
    ) -> None:
        assert self.emit is not None
        self.turns += 1
        reply = OpenReply(
            turn=self.turns,
            kind=kind,
            user=user,
            started_ms=self.input_ms,
            exchange=exchange,
            prefix=prefix,
        )
        self.announce_turn(reply.turn)
        self.emit(self.request(reply))
        self.reply = reply
        if kind == "resume":
            logger.info(
                f"resume of turn {reply.turn} asked for ({len(prefix)} characters)"
            )
        else:
            pass

    def request(self, reply: OpenReply, is_draft: bool = False) -> TimedChunk:
        thinker: dict[str, object] = {
            "language": self.language,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        if reply.kind == "resume":
            messages = conversation(
                self.system_prompt,
                self.config.history,
                self.history[:-1],
                reply.user,
                self.config.assistant_audio,
            )
            thinker["assistant_prefix"] = reply.prefix
        else:
            messages = conversation(
                self.system_prompt,
                self.config.history,
                self.history,
                reply.user,
                self.config.assistant_audio,
            )
        return TimedChunk(
            TEXT,
            0,
            0,
            0,
            {
                "messages": messages,
                "thinker": thinker,
                "language": self.language,
                "voice": self.config.voice,
                "max_tokens": self.config.max_tokens,
                "draft": is_draft,
                "link": self.link_id,
            },
            format=MESSAGES,
            turn=reply.turn,
        )

    def interrupt_reply(self) -> None:
        assert self.emit is not None and self.reply is not None
        reply, self.reply = self.reply, None
        reply.is_interrupted = True
        self.emit(control_chunk(INTERRUPT, turn=reply.turn))
        self.emit(control_chunk(TURN_INTERRUPTED, turn=reply.turn))
        if not reply.is_voided:
            # Its history entry waits for reply.delivered.
            self.cut_reply = reply
            self.cut_since_ms = self.input_ms
        elif self.link is not None:
            self.link.forget(reply.turn)
        else:
            pass
        voided_note = " and voided" if reply.is_voided else ""
        logger.info(f"{reply.kind} of turn {reply.turn} interrupted{voided_note}")

    def cut_interrupted(self, turn: int | None, delivered_ms: float) -> None:
        reply = self.cut_reply
        if reply is None or turn != reply.turn:
            return
        else:
            pass
        self.cut_reply = None
        if reply.heard_ms is None:
            reply.heard_ms = delivered_ms
        else:
            reply.heard_ms = min(reply.heard_ms, delivered_ms)
        said = self.remember(reply)
        if reply.kind in ("answer", "resume") and self.history:
            self.cut = CutReply(
                t_ms=self.input_ms,
                # remember() already moved the cut to a word boundary and put a resume's prefix first.
                said=said,
                exchange=self.history[-1],
            )
        else:
            pass
        logger.info(
            f"turn {turn} cut at {reply.heard_ms:.0f} of {reply.progress[1]:.0f} ms "
            f"-> history keeps {len(said)} characters"
        )
        self.maybe_reply()

    def end_reply(self, turn: int | None) -> None:
        reply = self.reply
        if reply is not None and turn == reply.turn:
            self.reply = None
            self.remember(reply)
        else:
            pass

    def truncate_last(self, heard_ms: float) -> None:
        """The client heard only heard_ms of the latest reply: the history keeps that much of it."""
        if self.cut_reply is not None:
            # Applied once reply.delivered bounds it.
            self.cut_reply.heard_ms = heard_ms
            return
        else:
            pass
        reply = self.last_reply
        if (
            reply is None
            or reply.kind != "answer"
            or not self.history
            or self.history[-1].user is not reply.user
        ):
            return
        else:
            pass
        if reply.heard_ms is None:
            reply.heard_ms = heard_ms
        else:
            reply.heard_ms = min(reply.heard_ms, heard_ms)
        kept, said, audio = heard(reply, self.link, self.config.assistant_audio)
        self.history[-1].text, self.history[-1].audio = kept, audio
        self.last_said = said

    def remember(self, reply: OpenReply) -> str:
        """Write an ended reply into the history; returns the words the listener heard."""
        kept, said, audio = heard(reply, self.link, self.config.assistant_audio)
        if reply.kind == "resume" and reply.exchange is not None:
            reply.exchange.text = reply.prefix + kept
            reply.exchange.audio = None
            said = reply.prefix + said
        else:
            self.history.append(Exchange(user=reply.user, text=kept, audio=audio))
        self.last_said = said
        self.last_reply = reply
        if self.link is not None:
            self.link.forget(reply.turn)
        else:
            pass
        while len(self.history) > self.config.history_turns or (
            len(self.history) > 1
            and self.history_user_seconds() > self.config.history_seconds
        ):
            self.history.pop(0)
        state = "cut" if reply.is_interrupted else "done"
        logger.info(
            f"reply text of turn {reply.turn} ({reply.kind}, {state}): "
            + kept[:200].replace("\n", " ")
        )
        return said

    def history_user_seconds(self) -> float:
        samples = sum(
            exchange.user.size for exchange in self.history if exchange.user is not None
        )
        return samples / INPUT_SAMPLE_RATE_HZ
