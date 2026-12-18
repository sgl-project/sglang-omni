# SPDX-License-Identifier: Apache-2.0
"""Synthesizer kinds: reply audio from the reply text."""

import asyncio
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sglang_omni.models.streaming_cascade.alignment import (
    AlignmentBoundary,
    request_alignment,
)
from sglang_omni.models.streaming_cascade.base import (
    SENTENCE_END,
    SPEECH_SAMPLE_RATE_HZ,
    ComponentConfig,
    Replier,
    Replies,
    StreamComponent,
    audio_chunk,
    bearer_headers,
    blank_screen_blocks,
    cascade_trace_enabled,
    cjk_opening_segmenter,
    control_chunk,
    emit_reply_trace,
    iterate,
    probe_models,
    probe_openai_service,
    replying,
    sentences,
    text_chunk,
    with_language,
)
from sglang_omni.models.streaming_cascade.incremental_alignment import (
    AlignedPCM,
    incremental_alignment,
)
from sglang_omni.models.streaming_cascade.numerals import spoken_text
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    PCM_F32,
    REPLY_PROGRESS,
    REPLY_SENTENCE,
    REPLY_SYNTHESIZED,
    REPLY_TRUNCATED,
    REPLY_WORD_TIMING,
    RESUME_OUTPUT,
    SPEECH_ERROR,
    SPEECH_TEXT_COMPLETE,
    SPOKEN_TEXT_END,
    TEXT_DELTA,
    TOOL_CALL,
    TURN_DONE,
    YIELD_OUTPUT,
    ReplyTraceStage,
    chunk_language,
    chunk_style,
    control_type,
)
from sglang_omni.proto.tools import is_partial_call, tool_calls_of
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

# The error of a speech that ended without audio, which a text with no words to speak leaves and so does a service that answers with none.
NOTHING_TO_SPEAK = "no audio was produced: the text may have no words to speak"

# Note (ruoyu): Qwen3-TTS reads an emoji as stray syllables or runs on for minutes and spells out a link target.
MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
UNSPOKEN_SYMBOLS = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b50\u2b55\ufe0e\ufe0f\u200d\u20e3*`]"
)
# note (Haoling Pu): Qwen3-TTS Base cloning with a reference transcript opens each request with about 0.4 s of room tone, so with drop_quiet_start a request's audio starts this pre-roll before its first sample above SPEECH_ONSET_AMPLITUDE, a fraction of full scale.
SPEECH_ONSET_AMPLITUDE = 0.01
SPEECH_PREROLL_S = 0.05
# note (Haoling Pu): Qwen3-TTS reads a heading, list or quote marker as a word, garbles a table row and can run on for 40 s or more after either, and reads a bare URL out symbol by symbol.
LINE_MARKER = re.compile(r"(?m)^[ \t]*(?:#{1,6}|[-+\u2022>])[ \t]+")
TABLE_EDGE_PIPE = re.compile(r"(?m)^[ \t]*\||\|[ \t]*$")
TABLE_PIPE = re.compile(r"[ \t]*\|[ \t]*")
# note (Haoling Pu): sentences() cuts after a title such as "Dr.", but the name after it belongs to the same sentence.
TITLE_BEFORE_NAME = re.compile(
    r"(?:^|\s)(?:Mr|Mrs|Ms|Mx|Dr|Prof|Rev|Capt|Col|Gen|Lt|Sgt)\.$"
)
BARE_URL = re.compile(
    r"(?<![A-Za-z0-9])(?:https?://|www\.)(?:www\.)?([A-Za-z0-9.-]+)(?::[0-9]+)?(?:[/?#][!-{}~]*?)??(?=[.,!?;:)\]]*(?:[^!-~]|[|]|$))"
)
MAX_TIMED_SPAN_SECONDS = 12
PCM_TRACE_INTERVAL_MS = 240


def speech_text(spoken: str) -> tuple[str, list[int]]:
    """TTS input and the source code-point index of each character."""
    source_indices = list(range(len(spoken)))
    for pattern, replacement, keep_group in (
        (MARKDOWN_LINK, "", True),
        (UNSPOKEN_SYMBOLS, "", False),
        (BARE_URL, "", True),
        (LINE_MARKER, "", False),
        (TABLE_EDGE_PIPE, "", False),
        (TABLE_PIPE, ", ", False),
    ):
        fragments: list[str] = []
        retained_indices: list[int] = []
        previous_end = 0
        for match in pattern.finditer(spoken):
            fragments.append(spoken[previous_end : match.start()])
            retained_indices.extend(source_indices[previous_end : match.start()])
            if keep_group:
                fragments.append(match[1])
                retained_indices.extend(source_indices[match.start(1) : match.end(1)])
            elif replacement:
                fragments.append(replacement)
                retained_indices.extend(
                    [source_indices[match.start()]] * len(replacement)
                )
            else:
                pass
            previous_end = match.end()
        fragments.append(spoken[previous_end:])
        spoken = "".join(fragments)
        source_indices = retained_indices + source_indices[previous_end:]

    words: list[str] = []
    indices: list[int] = []
    for word in re.finditer(r"\S+", spoken):
        if words:
            indices.append(source_indices[word.start() - 1])
        else:
            pass
        words.append(word[0])
        indices.extend(source_indices[word.start() : word.end()])
    return " ".join(words), indices


def has_chinese_characters(sentence: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in sentence)


CJK_LANGUAGES = frozenset({"Chinese", "Cantonese", "Japanese", "Korean"})
QWEN3_TTS_LANGUAGES = (
    "Chinese",
    "English",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
    "Spanish",
)
KANA = re.compile("[\u3040-\u30ff]")
HANGUL = re.compile("[\uac00-\ud7af]")
LATIN_WORD = re.compile(r"[A-Za-z]+")
CJK_CHARACTER = re.compile("[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
LATIN_VOWELS = re.compile("[aeiouy]+", re.IGNORECASE)


class SpeechReference(BaseModel):
    """A recording the speech service clones, with its transcript."""

    model_config = ConfigDict(extra="forbid")

    audio_path: str
    text: str


class OpenAISpeechSynthesizerConfig(ComponentConfig):
    """Sentence-chunked /v1/audio/speech streaming PCM, one request per sentence.

    language is the service's language tag: empty leaves it to the
    service, auto follows the language the recognizer heard from the
    user except in a sentence whose script contradicts it and carries most of
    it, which is tagged by its script, and any other name tags every sentence
    without Chinese characters. Without a known user language auto tags by
    script like English. A sentence tagged English reaches the service with
    its numbers read out as words. supported_languages are the tags the
    service takes, Qwen3-TTS's by default; under language="auto" a dialog's
    language must be one of them. sentence_pause_ms of silence goes before
    the audio of each sentence after the reply's first audio, but not inside a
    sentence cut by max_sentence_words, after a title such as Dr., or after
    a sentence end inside a screen block that skip_screen_blocks leaves out,
    and a sentence that plays nothing sends none.
    styles maps a style name to the recording a sentence of that style
    clones, and a sentence of a style it lacks clones reference_audio_path;
    the language model names a style with a tag such as [calm].
    skip_screen_blocks leaves out of every request what the reply writes
    between <screen> and </screen>, a block still open included, and a
    stray </screen>. prefetch_next prepares one upcoming span after
    the current span starts producing PCM.
    With timing_alignment_url, publish word intervals for each completed span before its PCM.
    timing_incremental_alignment uses repeated prefix alignments to emit committed words before audio EOF.
    """

    kind: Literal["openai_speech"] = "openai_speech"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str
    voice: str = "default"
    reference_audio_path: str = ""
    reference_text: str = ""
    styles: dict[str, SpeechReference] = Field(default_factory=dict)
    language: str = ""
    supported_languages: tuple[str, ...] = QWEN3_TTS_LANGUAGES
    max_sentence_words: int = Field(default=24, gt=0)
    min_clause_words: int = Field(default=0, ge=0)
    min_cjk_clause_chars: int = Field(default=0, ge=0)
    first_cjk_clause_chars: int | None = Field(default=None, ge=0)
    first_cjk_span_max_chars: int = Field(default=0, ge=0)
    max_cjk_span_chars: int = Field(default=0, ge=0)
    whole_sentences: bool = False
    prefetch_next: bool = False
    timing_alignment_url: str = Field(default="", pattern=r"^(https?://[^/]+.*)?$")
    timing_alignment_timeout_s: float = Field(default=2, gt=0)
    timing_incremental_alignment: bool = False
    timing_startup_reserve_ms: int = Field(default=0, ge=0)
    drop_quiet_start: bool = False
    sentence_pause_ms: float = Field(default=0, ge=0)
    skip_screen_blocks: bool = False
    api_key_env: str = "OPENAI_API_KEY"

    @model_validator(mode="after")
    def check_incremental_alignment(self) -> "OpenAISpeechSynthesizerConfig":
        if self.timing_incremental_alignment and not (
            self.whole_sentences and self.timing_alignment_url
        ):
            raise ValueError(
                "incremental timing requires whole sentences and an aligner"
            )
        else:
            return self


async def probe_speech_service(config: OpenAISpeechSynthesizerConfig) -> None:
    if not config.whole_sentences and (
        config.first_cjk_span_max_chars or config.max_cjk_span_chars
    ):
        await asyncio.to_thread(cjk_opening_segmenter(), "分词")
    else:
        pass
    await probe_openai_service(config)
    if config.timing_alignment_url:
        await probe_models(
            f"{config.timing_alignment_url.rstrip('/')}/health",
            config.timing_alignment_timeout_s,
            "",
        )
    else:
        pass


class TurnSpeaker(Replier):
    """Speaks each reply's text deltas as they stream and ends the turn after its audio.

    speak_reply turns one reply's deltas into emitted audio; an interrupt
    control of that turn cancels it and the rest of the reply's text is dropped.
    A tool_call chunk holds one speech of its own turn as a whole: its text is
    emitted as a text delta for the nodes that follow the spoken words, and a
    service failure ends the speech with the error and the end of its last
    spoken sentence on its turn.done, so the model is told instead of the
    Session failing. A reply or speech whose generation stopped at its token
    budget ends with REPLY_TRUNCATED on its turn.done.
    """

    async def speak_reply(
        self, deltas: AsyncIterator[TimedChunk], turn: int, emit: ChunkEmitter
    ) -> None:
        raise NotImplementedError

    def progress(
        self, emit: ChunkEmitter, turn: int, text_end: int, audio_ms: float
    ) -> None:
        """Tell the dialog that the reply's first text_end characters have audio ending at audio_ms, so a truncate can cut the history where the listener stopped."""
        emit(
            control_chunk(
                REPLY_PROGRESS, turn=turn, text_end=text_end, audio_ms=audio_ms
            )
        )

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        deltas: asyncio.Queue[TimedChunk | None] = asyncio.Queue()
        # Turns whose generation stopped at its token budget, until the turn.done that repeats it.
        truncated_turns: set[int] = set()

        def end_turn(turn: int, **fields: object) -> None:
            if turn in truncated_turns:
                truncated_turns.discard(turn)
                fields[REPLY_TRUNCATED] = True
            else:
                pass
            emit(control_chunk(REPLY_SYNTHESIZED, turn=turn))
            emit(control_chunk(TURN_DONE, turn=turn, **fields))

        async def speak_then_end(turn: int) -> None:
            await self.speak_reply(iterate(deltas), turn, emit)
            end_turn(turn)

        # The turn of the call whose text is arriving in pieces, until its complete chunk; a piece for it once its speech ended, cut or failed, is dropped.
        streamed_turn: int | None = None

        async def published(
            speech: asyncio.Queue[TimedChunk | None],
        ) -> AsyncIterator[TimedChunk]:
            async for text in iterate(speech):
                if text.payload["text"]:
                    emit(text)
                else:
                    pass
                yield text

        async def speak_call_then_end(
            turn: int, speech: asyncio.Queue[TimedChunk | None]
        ) -> None:
            audio_count = 0
            spoken_text_end = 0

            def emit_counting(chunk: TimedChunk) -> None:
                nonlocal audio_count, spoken_text_end
                if chunk.format == PCM_F32:
                    audio_count += 1
                elif control_type(chunk) == REPLY_PROGRESS:
                    spoken_text_end = int(chunk.payload["text_end"])
                else:
                    pass
                emit(chunk)

            try:
                await self.speak_reply(published(speech), turn, emit_counting)
            except httpx.HTTPError as error:
                logger.error(f"speech of turn {turn} failed: {error!r}")
                # note (Jingwen): the dialog reads reply.progress through the aligner, which can deliver it after this turn.done and out of order, so the failure carries where the speech stopped.
                end_turn(
                    turn,
                    **{SPEECH_ERROR: repr(error), SPOKEN_TEXT_END: spoken_text_end},
                )
            else:
                if audio_count == 0:
                    # note (Jinyan Su): a text of only symbols, such as "..." or an emoji, leaves nothing to speak, and the model must not be told it was heard.
                    logger.warning(f"speech of turn {turn} had nothing to speak")
                    end_turn(turn, **{SPEECH_ERROR: NOTHING_TO_SPEAK})
                else:
                    end_turn(turn)

        async def handle(chunk: TimedChunk, replies: Replies) -> None:
            nonlocal deltas, streamed_turn
            if chunk.format == TOOL_CALL and chunk.turn in replies.interrupted:
                # note (Jingwen): an interrupt can overtake a piece of its turn on the way here, and a speech started from that piece would wait for text that never arrives and hold every later speech.
                pass
            elif chunk.format == TOOL_CALL:
                [call] = tool_calls_of(chunk)
                text = text_chunk(
                    call.arguments["text"], chunk.turn, chunk_language(chunk)
                )
                if chunk.payload.get(SPEECH_TEXT_COMPLETE):
                    text.payload[SPEECH_TEXT_COMPLETE] = True
                else:
                    pass
                is_streamed = chunk.turn == streamed_turn
                if not is_streamed:
                    await replies.finish()
                    deltas = asyncio.Queue()
                    replies.start(chunk.turn, speak_call_then_end(chunk.turn, deltas))
                    deltas.put_nowait(text)
                elif is_partial_call(chunk) and replies.is_running(chunk.turn):
                    deltas.put_nowait(text)
                else:
                    pass
                if is_partial_call(chunk):
                    streamed_turn = chunk.turn
                else:
                    streamed_turn = None
                    if is_streamed and not replies.is_running(chunk.turn):
                        pass
                    elif chunk.payload.get(REPLY_TRUNCATED) is True:
                        truncated_turns.add(chunk.turn)
                        deltas.put_nowait(None)
                    else:
                        deltas.put_nowait(None)
            elif chunk.format == TEXT_DELTA and chunk.turn in replies.interrupted:
                # Note (Junnan Li): The generator may emit a few deltas after the interrupt before it stops.
                pass
            elif chunk.format == TEXT_DELTA:
                if not replies.is_running(chunk.turn):
                    await replies.finish()
                    deltas = asyncio.Queue()
                    replies.start(chunk.turn, speak_then_end(chunk.turn))
                else:
                    pass
                deltas.put_nowait(chunk)
            elif control_type(chunk) == TURN_DONE and chunk.turn in replies.interrupted:
                replies.interrupted.discard(chunk.turn)
            elif control_type(chunk) == TURN_DONE:
                if chunk.payload.get(REPLY_TRUNCATED) is True:
                    truncated_turns.add(chunk.turn)
                else:
                    pass
                if replies.is_running(chunk.turn):
                    deltas.put_nowait(None)
                else:
                    end_turn(chunk.turn)
            else:
                pass

        await replying(inputs, handle, self.replies)


@dataclass(frozen=True, slots=True)
class SpeechSpanTrace:
    emit: ChunkEmitter
    turn: int
    span_text_end: int

    def mark(
        self,
        stage: ReplyTraceStage,
        audio_ms: float | None = None,
        *,
        audible_start_ms: float | None = None,
        audible_end_ms: float | None = None,
        leading_quiet_ms: float | None = None,
        trailing_quiet_ms: float | None = None,
        inserted_pause_ms: float | None = None,
    ) -> None:
        emit_reply_trace(
            self.emit,
            self.turn,
            stage,
            span_text_end=self.span_text_end,
            audio_ms=audio_ms,
            audible_start_ms=audible_start_ms,
            audible_end_ms=audible_end_ms,
            leading_quiet_ms=leading_quiet_ms,
            trailing_quiet_ms=trailing_quiet_ms,
            inserted_pause_ms=inserted_pause_ms,
        )


class WordTimingEmitter(Protocol):
    def __call__(self, boundaries: tuple[AlignmentBoundary, ...]) -> None: ...


@dataclass(slots=True)
class SpeechSpan:
    text_end: int
    language: str | None
    ends_sentence: bool
    audio: AsyncGenerator[np.ndarray, None] | None
    spoken_text: str
    source_indices: list[int]
    buffered: tuple[np.ndarray, ...] = ()
    boundaries: tuple[AlignmentBoundary, ...] = ()
    trace: SpeechSpanTrace | None = None
    timed_audio: AsyncGenerator[AlignedPCM, None] | None = None

    async def samples(
        self, emit_timing: WordTimingEmitter
    ) -> AsyncGenerator[np.ndarray, None]:
        emit_timing(self.boundaries)
        for samples in self.buffered:
            yield samples
        if self.timed_audio is not None:
            async for batch in self.timed_audio:
                emit_timing(batch.boundaries)
                yield batch.samples
        elif self.audio is not None:
            async for samples in self.audio:
                yield samples
        else:
            pass

    async def aclose(self) -> None:
        try:
            if self.timed_audio is not None:
                await self.timed_audio.aclose()
            else:
                pass
        finally:
            if self.audio is not None:
                await self.audio.aclose()
            else:
                pass

    def mark_emitted(
        self,
        audio_start_samples: int,
        sample_rate_hz: int,
        preceding_pause_samples: int,
    ) -> None:
        if self.trace is None:
            return
        else:
            pass
        first_word_start_samples = (
            self.boundaries[0].audio_start_samples if self.boundaries else None
        )
        samples_to_ms = 1000 / sample_rate_hz
        self.trace.mark(
            "tts.emit",
            audio_start_samples * samples_to_ms,
            audible_start_ms=(
                (audio_start_samples + first_word_start_samples) * samples_to_ms
                if first_word_start_samples is not None
                else None
            ),
            audible_end_ms=(
                (audio_start_samples + self.boundaries[-1].audio_end_samples)
                * samples_to_ms
                if self.boundaries and self.timed_audio is None
                else None
            ),
            inserted_pause_ms=preceding_pause_samples * samples_to_ms,
        )


@dataclass
class SpeechPrefetch:
    task: asyncio.Task[SpeechSpan | None]
    started: asyncio.Event

    async def close(self) -> None:
        self.task.cancel()
        (result,) = await asyncio.gather(self.task, return_exceptions=True)
        if isinstance(result, SpeechSpan):
            await result.aclose()
        else:
            pass


class OpenAISpeechSynthesizer(TurnSpeaker):
    """Speaks each reply sentence by sentence; turn.done follows the reply's audio."""

    sample_rate_hz = SPEECH_SAMPLE_RATE_HZ

    def __init__(self, config: OpenAISpeechSynthesizerConfig) -> None:
        super().__init__()
        self.config = config
        self.trace_enabled = cascade_trace_enabled()
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
        )
        self.alignment_client = (
            httpx.AsyncClient(timeout=config.timing_alignment_timeout_s)
            if config.timing_alignment_url
            else None
        )
        self.session_language: str | None = None
        self.reply_admission_enabled = False
        self.held_reply_turn: int | None = None
        self.fenced_reply_through = -1
        self.reply_admission_changed = asyncio.Event()

    def adopt(self, previous: StreamComponent) -> None:
        if isinstance(previous, OpenAISpeechSynthesizer):
            self.session_language = previous.session_language
            self.reply_admission_enabled = previous.reply_admission_enabled
            self.held_reply_turn = previous.held_reply_turn
            self.fenced_reply_through = previous.fenced_reply_through
        else:
            pass

    def enable_reply_admission(self) -> None:
        self.reply_admission_enabled = True

    def reply_admission_blocked(self, turn: int) -> bool:
        return turn <= self.fenced_reply_through or self.held_reply_turn == turn

    async def wait_for_reply_admission(self, turn: int) -> None:
        while self.reply_admission_enabled and self.reply_admission_blocked(turn):
            self.reply_admission_changed.clear()
            await self.reply_admission_changed.wait()

    async def apply_reply_admission(self, event: TimedChunk) -> None:
        command = control_type(event)
        if event.turn is None or command not in (
            YIELD_OUTPUT,
            RESUME_OUTPUT,
            INTERRUPT,
        ):
            raise ValueError("reply admission requires a named output control")
        elif not self.reply_admission_enabled:
            raise RuntimeError("reply admission is not enabled for this component")
        else:
            pass
        if command == YIELD_OUTPUT:
            if event.turn > self.fenced_reply_through:
                self.held_reply_turn = event.turn
            else:
                pass
        elif command == RESUME_OUTPUT:
            if self.held_reply_turn == event.turn:
                self.held_reply_turn = None
            else:
                pass
        elif command == INTERRUPT:
            self.fenced_reply_through = max(self.fenced_reply_through, event.turn)
            if (
                self.held_reply_turn is not None
                and self.held_reply_turn <= self.fenced_reply_through
            ):
                self.held_reply_turn = None
            else:
                pass
        else:
            pass
        self.reply_admission_changed.set()

    async def control(self, event: TimedChunk) -> None:
        if (
            self.reply_admission_enabled
            and control_type(event) == INTERRUPT
            and event.turn is not None
        ):
            await self.apply_reply_admission(event)
        else:
            pass
        await super().control(event)

    def sentence_language(self, sentence: str) -> str:
        """The language tag of one sentence."""
        if KANA.search(sentence):
            script = "Japanese"
        elif HANGUL.search(sentence):
            script = "Korean"
        elif has_chinese_characters(sentence):
            script = "Chinese"
        elif any(char.isascii() and char.isalpha() for char in sentence):
            script = "English"
        else:
            script = ""
        # note (Haoling Pu): a sentence whose script contradicts the session language and carries most of it, as in a reply the user asked for in another language, is tagged by its script; a CJK character is about one syllable, so it is weighed against the vowel groups of the Latin words.
        latin_syllable_count = sum(
            max(len(LATIN_VOWELS.findall(word)), 1)
            for word in LATIN_WORD.findall(sentence)
        )
        is_mostly_cjk = len(CJK_CHARACTER.findall(sentence)) > latin_syllable_count
        is_switched = self.session_language is not None and (
            (
                script in ("Japanese", "Korean")
                and script != self.session_language
                and is_mostly_cjk
            )
            or (
                script == "Chinese"
                and self.session_language not in CJK_LANGUAGES
                and is_mostly_cjk
            )
            or (script == "English" and self.session_language in CJK_LANGUAGES)
        )
        if self.config.language == "auto" and is_switched:
            return script
        elif self.config.language == "auto" and self.session_language is not None:
            return self.session_language
        elif has_chinese_characters(sentence):
            # Note (Junnan Li): A sentence with CJK characters is spoken as Chinese whatever the configured language, so a reply in the user's language keeps the right tag.
            return "Chinese"
        elif self.config.language == "auto":
            return "English"
        else:
            return self.config.language

    async def follow_deltas(
        self,
        deltas: AsyncIterator[TimedChunk],
        delta_styles: list[tuple[int, str | None]],
    ) -> AsyncIterator[TimedChunk]:
        """The reply's deltas, recording the user language they carry (a delta without one means the dialog knows none for this reply, such as after its configured language is cleared) and, in delta_styles, the reply offset each delta starts at with its style."""
        text_start = 0
        async for chunk in deltas:
            self.session_language = chunk_language(chunk)
            delta_styles.append((text_start, chunk_style(chunk)))
            text_start += len(chunk.payload["text"])
            yield chunk

    async def speak(
        self,
        sentence: str,
        language: str | None,
        style: str | None,
        *,
        trace: SpeechSpanTrace | None = None,
    ) -> AsyncGenerator[np.ndarray, None]:
        body: dict[str, object] = {
            "model": self.config.model,
            "voice": self.config.voice,
            "input": sentence,
            "response_format": "pcm",
            "sample_rate": self.sample_rate_hz,
            "stream": True,
        }
        if language is not None:
            body["language"] = language
            if language == "English":
                # Note (ruoyu): A Base voice cloned from a Chinese reference read the digits of English sentences as Chinese numerals in 12 of 50 takes and the same numbers written as words in 0 of 50; the aligner reads the digits with the same words.
                body["input"] = spoken_text(sentence, language)[0]
            else:
                pass
        else:
            pass
        if style in self.config.styles:
            body["references"] = [self.config.styles[style].model_dump()]
        elif self.config.reference_audio_path:
            body["references"] = [
                {
                    "audio_path": self.config.reference_audio_path,
                    **(
                        {"text": self.config.reference_text}
                        if self.config.reference_text
                        else {}
                    ),
                }
            ]
        else:
            pass
        if trace is not None:
            trace.mark("tts.request")
        else:
            pass
        async with self.client.stream(
            "POST", f"{self.config.base_url.rstrip('/')}/audio/speech", json=body
        ) as response:
            response.raise_for_status()
            rate = response.headers.get("X-Sample-Rate")
            if rate is None:
                raise ValueError(
                    "speech service sent no X-Sample-Rate header, so its PCM rate is unknown"
                )
            elif int(rate) != self.sample_rate_hz:
                raise ValueError(
                    f"speech service streams {rate} Hz, expected {self.sample_rate_hz}"
                )
            else:
                pass
            preroll_samples = round(SPEECH_PREROLL_S * self.sample_rate_hz)
            carry = b""
            held_preroll = np.zeros(0, dtype="<f4")
            is_playing = not self.config.drop_quiet_start
            raw_samples = 0
            last_pcm_trace_samples = 0
            pcm_trace_interval_samples = (
                self.sample_rate_hz * PCM_TRACE_INTERVAL_MS // 1000
            )
            raw_onset_sample: int | None = None
            raw_last_loud_sample: int | None = None
            async for data in response.aiter_bytes():
                data = carry + data
                usable = len(data) - len(data) % 2
                carry = data[usable:]
                samples = (
                    np.frombuffer(data[:usable], dtype="<i2").astype("<f4") / 32768
                )
                if trace is not None and usable:
                    raw_loud_indices = np.flatnonzero(
                        np.abs(samples) > SPEECH_ONSET_AMPLITUDE
                    )
                    if raw_loud_indices.size:
                        if raw_onset_sample is None:
                            raw_onset_sample = raw_samples + int(raw_loud_indices[0])
                        else:
                            pass
                        raw_last_loud_sample = raw_samples + int(raw_loud_indices[-1])
                    else:
                        pass
                    raw_samples += samples.size
                    if last_pcm_trace_samples == 0:
                        trace.mark(
                            "tts.first_pcm", raw_samples * 1000 / self.sample_rate_hz
                        )
                        last_pcm_trace_samples = raw_samples
                    elif (
                        raw_samples - last_pcm_trace_samples
                        >= pcm_trace_interval_samples
                    ):
                        trace.mark(
                            "tts.pcm_progress", raw_samples * 1000 / self.sample_rate_hz
                        )
                        last_pcm_trace_samples = raw_samples
                    else:
                        pass
                else:
                    pass
                if not usable:
                    pass
                elif is_playing:
                    yield samples
                else:
                    audio = np.concatenate([held_preroll, samples])
                    loud_indices = np.flatnonzero(
                        np.abs(audio) > SPEECH_ONSET_AMPLITUDE
                    )
                    if loud_indices.size:
                        is_playing = True
                        yield audio[max(0, int(loud_indices[0]) - preroll_samples) :]
                    else:
                        held_preroll = audio[-preroll_samples:]
            if trace is not None:
                trace.mark(
                    "tts.done",
                    raw_samples * 1000 / self.sample_rate_hz,
                    leading_quiet_ms=(
                        raw_onset_sample * 1000 / self.sample_rate_hz
                        if raw_onset_sample is not None
                        else None
                    ),
                    trailing_quiet_ms=(
                        (raw_samples - raw_last_loud_sample - 1)
                        * 1000
                        / self.sample_rate_hz
                        if raw_last_loud_sample is not None
                        else None
                    ),
                )
            else:
                pass

    async def speech_spans(
        self,
        deltas: AsyncIterator[TimedChunk],
        turn: int,
        trace_emit: ChunkEmitter | None,
    ) -> AsyncGenerator[SpeechSpan, None]:
        reply_text = ""
        delta_styles: list[tuple[int, str | None]] = []
        async for span, ends_sentence in sentences(
            self.follow_deltas(deltas, delta_styles),
            self.config.max_sentence_words,
            self.config.min_clause_words,
            self.config.min_cjk_clause_chars,
            self.config.first_cjk_clause_chars,
            first_cjk_span_max_chars=self.config.first_cjk_span_max_chars,
            max_cjk_span_chars=self.config.max_cjk_span_chars,
            skip_screen_blocks=self.config.skip_screen_blocks,
            whole_sentences=self.config.whole_sentences,
        ):
            text_start = len(reply_text)
            reply_text += span
            # A span can start inside a screen block opened in an earlier span.
            spoken = (
                blank_screen_blocks(reply_text)[text_start:]
                if self.config.skip_screen_blocks
                else span
            )
            sentence, source_indices = speech_text(spoken)
            language = (
                self.sentence_language(sentence) if self.config.language else None
            )
            # Use the style at the first non-space character of the original span.
            spoken_start = text_start + len(span) - len(span.lstrip())
            style = next(
                delta_style
                for delta_start, delta_style in reversed(delta_styles)
                if delta_start <= spoken_start
            )
            heard = spoken.rstrip()
            if TITLE_BEFORE_NAME.search(heard):
                ends_heard_sentence = False
            elif len(heard) < len(span.rstrip()):
                ends_heard_sentence = bool(SENTENCE_END.search(heard))
            else:
                ends_heard_sentence = ends_sentence
            # Qwen3-TTS answers 500 to a sentence with no word in it.
            trace: SpeechSpanTrace | None = None
            if not re.search(r"\w", sentence):
                audio = None
            else:
                if trace_emit is not None:
                    trace = SpeechSpanTrace(trace_emit, turn, len(reply_text))
                    trace.mark("speech.span_ready")
                else:
                    pass

                async def admitted_speech(
                    sentence: str = sentence,
                    language: str | None = language,
                    style: str = style,
                    trace: SpeechSpanTrace | None = trace,
                ) -> AsyncGenerator[np.ndarray, None]:
                    await self.wait_for_reply_admission(turn)
                    if trace is None:
                        speech = self.speak(sentence, language, style)
                    else:
                        speech = self.speak(sentence, language, style, trace=trace)
                    async with aclosing(speech) as chunks:
                        async for samples in chunks:
                            yield samples

                audio = admitted_speech()
            yield SpeechSpan(
                len(reply_text),
                language,
                ends_heard_sentence,
                audio,
                sentence,
                [text_start + index for index in source_indices],
                trace=trace,
            )

    async def speak_reply(
        self, deltas: AsyncIterator[TimedChunk], turn: int, emit: ChunkEmitter
    ) -> None:
        reply_samples = 0
        pause_samples = round(
            self.config.sentence_pause_ms * self.sample_rate_hz / 1000
        )
        follows_sentence_end = True
        prefetch: SpeechPrefetch | None = None
        preparing: SpeechPrefetch | None = None
        trace_emit = emit if self.trace_enabled else None
        async with aclosing(self.speech_spans(deltas, turn, trace_emit)) as spans:

            async def prepare_next(started: asyncio.Event) -> SpeechSpan | None:
                try:
                    span = await anext(spans, None)
                    if span is not None:
                        await self.prepare_span(span, started.set)
                    else:
                        pass
                    return span
                finally:
                    started.set()

            def start_prefetch() -> None:
                nonlocal prefetch
                if (
                    self.config.prefetch_next
                    and prefetch is None
                    and not (
                        self.reply_admission_enabled
                        and self.reply_admission_blocked(turn)
                    )
                ):
                    started = asyncio.Event()
                    prefetch = SpeechPrefetch(
                        asyncio.create_task(prepare_next(started)), started
                    )
                else:
                    pass

            try:
                span = await anext(spans, None)
                while span is not None:
                    span_start_samples = reply_samples
                    preceding_pause_samples = (
                        pause_samples if reply_samples and follows_sentence_end else 0
                    )
                    async with aclosing(span):
                        emit(
                            control_chunk(
                                REPLY_SENTENCE,
                                turn=turn,
                                **with_language({}, span.language),
                            )
                        )
                        if not span.buffered and self.alignment_client is not None:
                            await self.prepare_span(span, start_prefetch)
                        else:
                            pass
                        reserve_ms = self.config.timing_startup_reserve_ms
                        if (
                            prefetch is not None
                            and not reply_samples
                            and span.buffered
                            and span.audio is None
                            and sum(len(samples) for samples in span.buffered) * 1000
                            < reserve_ms * self.sample_rate_hz
                        ):
                            # A short opening gives TTS very little time to
                            # finish the next span. Cap the extra startup wait.
                            await asyncio.wait(
                                (prefetch.task,), timeout=reserve_ms / 1000
                            )
                        else:
                            pass
                        audio_start_samples = reply_samples + preceding_pause_samples

                        def emit_timing(
                            boundaries: tuple[AlignmentBoundary, ...],
                        ) -> None:
                            self.emit_word_timing(
                                span, boundaries, turn, audio_start_samples, emit
                            )

                        async with aclosing(span.samples(emit_timing)) as chunks:
                            async for samples in chunks:
                                if (
                                    span.trace is not None
                                    and reply_samples == span_start_samples
                                ):
                                    span.mark_emitted(
                                        reply_samples + preceding_pause_samples,
                                        self.sample_rate_hz,
                                        preceding_pause_samples,
                                    )
                                else:
                                    pass
                                if preceding_pause_samples:
                                    emit(
                                        audio_chunk(
                                            np.zeros(
                                                preceding_pause_samples, dtype="<f4"
                                            ),
                                            self.sample_rate_hz,
                                            turn,
                                        )
                                    )
                                    reply_samples += preceding_pause_samples
                                    preceding_pause_samples = 0
                                else:
                                    pass
                                reply_samples += len(samples)
                                emit(audio_chunk(samples, self.sample_rate_hz, turn))
                                start_prefetch()
                    # A silent span retains a pause already due from a prior sentence.
                    follows_sentence_end = span.ends_sentence or (
                        reply_samples == span_start_samples and follows_sentence_end
                    )
                    self.progress(
                        emit,
                        turn,
                        span.text_end,
                        reply_samples * 1000 / self.sample_rate_hz,
                    )
                    if prefetch is None:
                        span = await anext(spans, None)
                    else:
                        preparing = prefetch
                        prefetch = None
                        if self.alignment_client is not None:
                            # The previous span has been emitted. Once this one
                            # starts receiving PCM, refill the single lookahead.
                            await preparing.started.wait()
                            if not preparing.task.done():
                                start_prefetch()
                            else:
                                pass
                        else:
                            pass
                        span = await preparing.task
                        preparing = None
            finally:
                if prefetch is not None:
                    await prefetch.close()
                else:
                    pass
                if preparing is not None:
                    await preparing.close()
                else:
                    pass

    async def prepare_span(
        self,
        span: SpeechSpan,
        on_first_pcm: Callable[[], None] | None = None,
    ) -> None:
        if span.audio is None:
            return
        else:
            pass
        audio = span.audio
        try:
            first = await anext(audio, None)
            if first is None:
                span.audio = None
                return
            else:
                pass
            if on_first_pcm is not None:
                on_first_pcm()
            else:
                pass
            if self.config.timing_incremental_alignment:

                async def align(
                    samples: np.ndarray, *, is_final: bool
                ) -> list[AlignmentBoundary]:
                    return await self.align_span(span, samples, is_final=is_final)

                span.timed_audio = incremental_alignment(
                    audio, first, align, MAX_TIMED_SPAN_SECONDS * self.sample_rate_hz
                )
                batch = await anext(span.timed_audio)
                span.buffered = (batch.samples,)
                span.boundaries = batch.boundaries
                if batch.is_final:
                    await span.timed_audio.aclose()
                    span.timed_audio = None
                    span.audio = None
                else:
                    pass
                return
            else:
                pass
            buffered = [first]
            if self.alignment_client is not None:
                limit = MAX_TIMED_SPAN_SECONDS * self.sample_rate_hz
                count = len(first)
                while count <= limit:
                    samples = await anext(audio, None)
                    if samples is None:
                        span.audio = None
                        if count:
                            span.boundaries = tuple(
                                await self.align_span(
                                    span, np.concatenate(buffered), is_final=True
                                )
                            )
                        else:
                            pass
                        break
                    else:
                        pass
                    buffered.append(samples)
                    count += len(samples)
                if count > limit:
                    logger.warning("speech span exceeds the word alignment buffer")
                else:
                    pass
            else:
                pass
            span.buffered = tuple(buffered)
        except BaseException:
            await audio.aclose()
            raise

    async def align_span(
        self, span: SpeechSpan, samples: np.ndarray, *, is_final: bool
    ) -> list[AlignmentBoundary]:
        assert self.alignment_client is not None
        if is_final and span.trace is not None:
            span.trace.mark("align.start")
        else:
            pass
        boundaries = await request_alignment(
            self.alignment_client,
            self.config.timing_alignment_url,
            span.spoken_text,
            samples,
            span.language,
        )
        if is_final and span.trace is not None:
            span.trace.mark("align.done")
        else:
            pass
        return boundaries

    def emit_word_timing(
        self,
        span: SpeechSpan,
        boundaries: tuple[AlignmentBoundary, ...],
        turn: int,
        audio_start_samples: int,
        emit: ChunkEmitter,
    ) -> None:
        for word in boundaries:
            if word.text_start_chars is None or word.audio_start_samples is None:
                continue
            else:
                pass
            emit(
                control_chunk(
                    REPLY_WORD_TIMING,
                    turn=turn,
                    text_start=span.source_indices[word.text_start_chars],
                    text_end=span.source_indices[word.text_end_chars - 1] + 1,
                    span_text_end=span.text_end,
                    audio_start_ms=(audio_start_samples + word.audio_start_samples)
                    * 1000
                    / self.sample_rate_hz,
                    audio_ms=(audio_start_samples + word.audio_end_samples)
                    * 1000
                    / self.sample_rate_hz,
                    aligned=True,
                )
            )

    async def close(self) -> None:
        await self.client.aclose()
        if self.alignment_client is not None:
            await self.alignment_client.aclose()
        else:
            pass
