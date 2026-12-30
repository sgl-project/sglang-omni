# SPDX-License-Identifier: Apache-2.0
"""Recognizer kinds: utterance transcripts from the session audio."""

import asyncio
import base64
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Annotated, ClassVar, Literal
from urllib.parse import urlencode

import httpx
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from sglang_omni.audio.segmentation import (
    EMPTY_UTTERANCE,
    FINISH_UTTERANCE,
    OPEN_UTTERANCE,
    UtteranceSegmenter,
)
from sglang_omni.audio.wav import pcm16_wav
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    StreamComponent,
    audio_bytes,
    bearer_headers,
    check_extra_body_fields,
    early_transcript_chunk,
    early_transcript_withdrawn_chunk,
    iterate,
    pause_complete_chunk,
    probe_models,
    stop_running,
    transcript_chunk,
    with_language,
)
from sglang_omni.models.streaming_cascade.generators import ChatEvent, ChatExtraBody
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    IMAGE_FRAME,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    SPEECH_ID,
    SPEECH_PAUSED,
    SPEECH_RESUMED,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TRANSCRIPT_FORMAT,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

# note (wenyao): The request Inkling-2-Mini answered in 35 ms p50 on an H100, in its first token, over 155 pauses of 29 zh and en clips; with the dialog's history it took 59 ms and said yes at fewer real turn ends.
TURN_END_JUDGE_PROMPT = "You decide whether a speaker has finished their turn in a voice conversation. You are given the conversation so far and the live transcript of what the user has said up to a short pause. The recognizer always ends the transcript with a punctuation mark, so the final mark tells you nothing. Answer yes if the transcript is a complete request or statement that can be answered now. Answer no if the user will probably keep talking: the transcript stops mid-sentence, ends with a filler or a connecting word (um, uh, and, so, but, because, 嗯, 呃, 那个, 就是, 然后, 还有), or leaves a thought unfinished."
TURN_END_QUESTION = (
    'Live transcript of the user so far: "{text}"\nHas the user finished their turn?'
)
TURN_STATE_TOOL = {
    "type": "function",
    "function": {
        "name": "turn_state",
        "description": "Report whether the user has finished their turn.",
        "parameters": {
            "type": "object",
            "properties": {"finished": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["finished"],
        },
    },
}
# note (wenyao): The verdict is the word the service sampled at temperature 0, not the answer token's log probabilities: the sampled word was the likelier of yes and no in all 699 requests that returned both, and with log probabilities requested the first judged turn after a service start did not end early in 2 of 2 starts, where it did in 3 of 3 with this request. Inkling-2-Mini's answer still changed between requests for 1 of 140 transcripts, with what else the service was running.
TURN_VERDICT = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
LATIN_FILLERS = frozenset({"um", "uh", "and", "so", "but", "because"})
CJK_FILLERS = ("嗯", "呃", "那个", "就是", "然后", "还有")
CLOSING_MARKS = re.compile(r"[\W_]+$")
LAST_LATIN_WORD = re.compile(r"[A-Za-z']+$")


def ends_in_filler(text: str) -> bool:
    """Whether the transcript's last word, before any punctuation, quotes and spaces that close it, is a filler or a conjunction."""
    stripped = CLOSING_MARKS.sub("", text)
    last_word = LAST_LATIN_WORD.search(stripped)
    if last_word is None:
        return stripped.endswith(CJK_FILLERS)
    else:
        return last_word.group(0).lower() in LATIN_FILLERS


class OpenUtterance:
    """One utterance's audio flowing through a recognizer's utterance()."""

    def __init__(
        self,
        transcribe: Callable[[AsyncIterator[TimedChunk]], AsyncIterator[TimedChunk]],
        emit: ChunkEmitter,
    ) -> None:
        self.audio: asyncio.Queue[TimedChunk | None] = asyncio.Queue()
        self.speech_start_ms: float | None = None
        self.frame: TimedChunk | None = None
        self.speech_ids: list[int] = []
        self.task = asyncio.ensure_future(self.pump(transcribe, emit))

    async def pump(
        self,
        transcribe: Callable[[AsyncIterator[TimedChunk]], AsyncIterator[TimedChunk]],
        emit: ChunkEmitter,
    ) -> None:
        received_final = False
        async for transcript in transcribe(iterate(self.audio)):
            if (
                transcript.format == TRANSCRIPT_FORMAT
                and transcript.payload["is_final"]
            ):
                received_final = True
                fields: dict[str, bytes | list[int]] = {}
                if self.speech_ids:
                    fields[TENTATIVE_BARGE_IN_SPEECH_IDS] = self.speech_ids.copy()
                else:
                    pass
                if self.frame is not None and "image" not in transcript.payload:
                    fields["image"] = self.frame.payload
                else:
                    pass
                if fields:
                    transcript = replace(
                        transcript,
                        payload={**transcript.payload, **fields},
                    )
                else:
                    pass
            else:
                pass
            emit(transcript)
        if received_final:
            pass
        else:
            raise RuntimeError("recognizer ended before the final transcript")

    def feed(self, chunk: TimedChunk) -> None:
        if self.task.done():
            self.task.result()
            raise RuntimeError("the recognizer ended before its utterance")
        else:
            self.speech_start_ms = (
                chunk.t_start_ms
                if self.speech_start_ms is None
                else self.speech_start_ms
            )
            self.audio.put_nowait(chunk)

    def shown(self, frame: TimedChunk | None) -> TimedChunk | None:
        """The frame if it was captured since the user's speech in this utterance began."""
        if (
            frame is not None
            and self.speech_start_ms is not None
            and frame.t_start_ms >= self.speech_start_ms
        ):
            return frame
        else:
            return None

    async def finish(self, frame: TimedChunk | None) -> None:
        self.frame = self.shown(frame)
        self.audio.put_nowait(None)
        await self.task

    async def cancel(self) -> None:
        self.task.cancel()
        await asyncio.wait({self.task})


class UtteranceRecognizer(StreamComponent):
    """Runs utterance() once per utterance of the session's audio.

    utterance() receives the audio of one utterance and yields transcripts,
    the last one final. A commit with no audio yields an empty final
    transcript, so the dialog answers it with turn.empty. The final transcript
    carries the newest camera frame captured since the user's speech in the
    utterance began, at its speech.started or else its first audio, as the
    encoded image under "image". A speech.paused passed to utterance()
    carries the frame the utterance would get if it ended at that pause, so a
    transcript taken at the pause can go out with the frame it was taken with.
    """

    hears_speech_events: ClassVar[bool] = False

    def __init__(self) -> None:
        self.segmenter = UtteranceSegmenter()
        self.frame: TimedChunk | None = None

    def utterance(self, audio: AsyncIterator[TimedChunk]) -> AsyncIterator[TimedChunk]:
        raise NotImplementedError

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        current: OpenUtterance | None = None
        try:
            async for chunk in inputs:
                if chunk.format == IMAGE_FRAME:
                    self.frame = chunk
                else:
                    for action in self.segmenter.step(chunk):
                        if (
                            action == FINISH_UTTERANCE
                            and control_type(chunk) == SPEECH_STOPPED
                        ):
                            current = await self.act(chunk, current, emit)
                        else:
                            pass
                        current = await self.act(action, current, emit)
                    if control_type(chunk) == SPEECH_STARTED and current is not None:
                        # Speech time bounds frames when audio opened the utterance first.
                        speech_ms = float(chunk.payload["t_ms"])
                        current.speech_start_ms = (
                            speech_ms
                            if current.speech_start_ms is None
                            else max(current.speech_start_ms, speech_ms)
                        )
                        if SPEECH_ID in chunk.payload:
                            current.speech_ids.append(chunk.payload[SPEECH_ID])
                        else:
                            pass
                    else:
                        pass
            for action in self.segmenter.finish():
                current = await self.act(action, current, emit)
        finally:
            if current is not None:
                await current.cancel()
            else:
                pass

    async def act(
        self,
        action: TimedChunk | str,
        current: OpenUtterance | None,
        emit: ChunkEmitter,
    ) -> OpenUtterance | None:
        if action == OPEN_UTTERANCE:
            return OpenUtterance(self.utterance, emit)
        elif action == EMPTY_UTTERANCE:
            emit(transcript_chunk("", True))
            return current
        elif current is None:
            raise RuntimeError(f"recognizer received {action!r} outside an utterance")
        elif action == FINISH_UTTERANCE:
            await current.finish(self.frame)
            self.frame = None
            return None
        elif (
            control_type(action) in (SPEECH_PAUSED, SPEECH_RESUMED, SPEECH_STOPPED)
            and not self.hears_speech_events
        ):
            return current
        elif control_type(action) == SPEECH_PAUSED:
            frame = current.shown(self.frame)
            current.feed(
                action
                if frame is None
                else replace(action, payload={**action.payload, "image": frame.payload})
            )
            return current
        else:
            current.feed(action)
            return current

    def adopt(self, previous: StreamComponent) -> None:
        if isinstance(previous, UtteranceRecognizer):
            self.segmenter = previous.segmenter
            self.frame = previous.frame
        else:
            pass


class TurnEndJudgeConfig(BaseModel):
    """One short greedy chat completion that answers whether a transcript is the user's whole turn.

    silence_duration_ms is the silence after which the VAD ends an utterance at a pause the judge calls finished, in place of its own longer silence_duration_ms. answer_opening is the assistant text the request continues, up to the yes or no: with Inkling a one-line thought and the start of a turn_state call, as required_call_opening does for the reply, so the model writes the answer as its first token. extra_body adds request fields other than the ones the request sets itself.
    """

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    silence_duration_ms: int = Field(gt=0)
    answer_opening: str = Field(min_length=1)
    extra_body: ChatExtraBody = Field(default_factory=dict)


# The form fields this kind sets itself; extra_body adds others.
TRANSCRIPTION_REQUEST_FIELDS = frozenset(
    {
        "file",
        "model",
        "language",
        "response_format",
        "stream",
    }
)
TranscriptionExtraBody = Annotated[
    dict[str, object],
    AfterValidator(
        partial(check_extra_body_fields, reserved_fields=TRANSCRIPTION_REQUEST_FIELDS)
    ),
]


class OpenAITranscriptionRecognizerConfig(ComponentConfig):
    """Whole-utterance /v1/audio/transcriptions; one final transcript per utterance.

    With verbose_json the transcript carries the language the service
    reports for the utterance; json suits a service without it.
    turn_end_judge asks a chat service at each speech.paused whether the
    transcript so far is the user's whole turn and marks the pause for the
    VAD when it is; None sends no mark, and a session that stops no later
    than the judge's silence is not judged.
    """

    session_fields: ClassVar[frozenset[str]] = frozenset({"language"})

    kind: Literal["openai_transcription"] = "openai_transcription"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str
    language: str = ""
    response_format: Literal["json", "verbose_json"] = "verbose_json"
    api_key_env: str = "OPENAI_API_KEY"
    extra_body: TranscriptionExtraBody = Field(default_factory=dict)
    turn_end_judge: TurnEndJudgeConfig | None = None


class TranscriptionResult(BaseModel):
    text: str
    language: str | None = None


@dataclass(kw_only=True)
class PauseWork:
    """What one speech.paused started: the transcript of the utterance so far, and the mark sent to the VAD if it reads as the user's whole turn."""

    transcript: asyncio.Task[TranscriptionResult | None]
    verdict: asyncio.Task[None] | None


async def discard(work: PauseWork | None) -> None:
    if work is not None:
        tasks = [task for task in (work.transcript, work.verdict) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)
    else:
        pass


def encode_multipart_form_scalar(field_value: object) -> str:
    if isinstance(field_value, bool):
        return "true" if field_value else "false"
    elif isinstance(field_value, str):
        return field_value
    elif isinstance(field_value, (int, float)):
        return str(field_value)
    elif isinstance(field_value, (list, dict)):
        return json.dumps(field_value)
    else:
        return str(field_value)


async def request_transcription(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    pcm16: bytes,
    sample_rate_hz: int,
    *,
    language: str | None,
    response_format: Literal["json", "verbose_json"],
    extra_body: Mapping[str, object] | None = None,
) -> httpx.Response:
    """POST signed 16-bit PCM as a WAV file to the /audio/transcriptions endpoint of the OpenAI-compatible service at base_url."""
    form_data: dict[str, str | list[str]] = dict(
        with_language({"model": model, "response_format": response_format}, language)
    )
    if extra_body:
        for field_name, field_value in extra_body.items():
            if field_value is None:
                pass
            elif field_name.endswith("[]") and isinstance(field_value, list):
                repeated = [
                    encode_multipart_form_scalar(element)
                    for element in field_value
                    if element is not None
                ]
                if repeated:
                    form_data[field_name] = repeated
                else:
                    pass
            else:
                form_data[field_name] = encode_multipart_form_scalar(field_value)
    else:
        pass
    return await client.post(
        f"{base_url.rstrip('/')}/audio/transcriptions",
        data=form_data,
        files={"file": ("audio.wav", pcm16_wav(pcm16, sample_rate_hz), "audio/wav")},
    )


class RealtimeTranscriptionRecognizerConfig(ComponentConfig):
    """Streaming transcription over an sglang-omni native /v1/realtime deployment."""

    kind: Literal["realtime_transcription"] = "realtime_transcription"
    base_url: str = Field(pattern=r"^wss?://[^/]+")
    model: str
    api_key_env: str = "OPENAI_API_KEY"


class StreamingTranscriptionRecognizerConfig(ComponentConfig):
    """Streaming transcription over an sglang-omni /v1/realtime?intent=transcription deployment.

    The node already cuts utterances, so each session runs without server VAD. decode_interval_ms is the audio between partial transcripts; None keeps the service default, and the service enforces its own minimum.
    """

    session_fields: ClassVar[frozenset[str]] = frozenset({"language"})

    kind: Literal["streaming_transcription"] = "streaming_transcription"
    base_url: str = Field(pattern=r"^wss?://[^/]+")
    model: str
    language: str = ""
    decode_interval_ms: int | None = Field(default=None, gt=0)
    api_key_env: str = "OPENAI_API_KEY"


async def probe_realtime_service(
    config: (
        RealtimeTranscriptionRecognizerConfig | StreamingTranscriptionRecognizerConfig
    ),
) -> None:
    http_url = re.sub(r"^ws", "http", config.base_url.rstrip("/"))
    await probe_models(f"{http_url}/v1/models", config.timeout_s, config.api_key_env)


class OpenAITranscriptionRecognizer(UtteranceRecognizer):
    """Buffers each utterance and transcribes it at its end; one that the VAD's stop ends with no speech after its last pause keeps the transcript taken at that pause, and speech after a pause withdraws the transcript that pause sent. With a turn_end_judge, a pause whose transcript reads as the user's whole turn is marked for the VAD, which may then stop sooner."""

    hears_speech_events: ClassVar[bool] = True

    def __init__(self, config: OpenAITranscriptionRecognizerConfig) -> None:
        super().__init__()
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
        )
        self.judge_client = (
            None
            if config.turn_end_judge is None
            else httpx.AsyncClient(
                timeout=config.timeout_s,
                headers=bearer_headers(config.turn_end_judge.api_key_env),
            )
        )
        self.emit: ChunkEmitter | None = None

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        await super().process(inputs, emit)

    async def utterance(
        self, audio: AsyncIterator[TimedChunk]
    ) -> AsyncIterator[TimedChunk]:
        pcm = bytearray()
        early: PauseWork | None = None
        early_image: bytes | None = None
        stopped_by_vad = False
        try:
            async for chunk in audio:
                if control_type(chunk) == SPEECH_PAUSED and pcm:
                    await discard(early)
                    early_image = chunk.payload.get("image")
                    transcript = asyncio.ensure_future(
                        self.send_early_transcript(bytes(pcm), early_image)
                    )
                    judge = self.config.turn_end_judge
                    early = PauseWork(
                        transcript=transcript,
                        # note (wenyao): A mark only shortens the VAD's stop, so a pause the VAD ends no later than the judge's silence gets no request.
                        verdict=(
                            None
                            if judge is None
                            or judge.silence_duration_ms
                            >= chunk.payload["silence_duration_ms"]
                            else asyncio.ensure_future(
                                self.send_pause_verdict(
                                    transcript, float(chunk.payload["t_ms"])
                                )
                            )
                        ),
                    )
                elif control_type(chunk) in (SPEECH_PAUSED, SPEECH_RESUMED):
                    if (
                        early is not None
                        and early.transcript.done()
                        and early.transcript.result() is not None
                    ):
                        assert self.emit is not None
                        self.emit(early_transcript_withdrawn_chunk())
                    else:
                        pass
                    await discard(early)
                    early = None
                elif control_type(chunk) == SPEECH_STOPPED:
                    stopped_by_vad = True
                else:
                    pcm.extend(audio_bytes(chunk))
            if not pcm:
                yield transcript_chunk("", True)
                return
            else:
                pass
            result = (
                await early.transcript if early is not None and stopped_by_vad else None
            )
            if result is None:
                image = None
                result = await self.transcribe(bytes(pcm))
            else:
                image = early_image
        finally:
            await discard(early)
        final = transcript_chunk(result.text.strip(), True, result.language or None)
        yield (
            final
            if image is None
            else replace(final, payload={**final.payload, "image": image})
        )

    async def transcribe(self, pcm: bytes) -> TranscriptionResult:
        response = await request_transcription(
            self.client,
            self.config.base_url,
            self.config.model,
            pcm,
            SESSION_INPUT_SAMPLE_RATE_HZ,
            language=self.config.language or None,
            response_format=self.config.response_format,
            extra_body=self.config.extra_body,
        )
        response.raise_for_status()
        return TranscriptionResult.model_validate(response.json())

    async def send_early_transcript(
        self, pcm: bytes, image: bytes | None
    ) -> TranscriptionResult | None:
        assert self.emit is not None
        try:
            result = await self.transcribe(pcm)
        except (httpx.HTTPError, ValueError) as error:
            logger.warning(f"early transcription failed: {error!r}")
            return None
        else:
            self.emit(
                early_transcript_chunk(
                    result.text.strip(), result.language or None, image
                )
            )
            return result

    async def send_pause_verdict(
        self, transcript: asyncio.Task[TranscriptionResult | None], pause_ms: float
    ) -> None:
        """Mark the pause reported at pause_ms for the VAD when its transcript reads as the user's whole turn; a failed or empty transcript, an unfinished one and a judge that fails send nothing, which leaves the VAD's own silence."""
        assert self.emit is not None and self.config.turn_end_judge is not None
        result = await transcript
        if (
            result is not None
            and result.text.strip()
            and await self.is_finished_turn(result.text.strip())
        ):
            self.emit(
                pause_complete_chunk(
                    pause_ms, self.config.turn_end_judge.silence_duration_ms
                )
            )
        else:
            pass

    async def is_finished_turn(self, text: str) -> bool:
        """Whether the transcript so far is the user's whole turn: it does not end in a filler and the judge answers yes."""
        judge = self.config.turn_end_judge
        assert judge is not None and self.judge_client is not None
        if ends_in_filler(text):
            return False
        else:
            pass
        body = {
            "model": judge.model,
            "messages": [
                {"role": "system", "content": TURN_END_JUDGE_PROMPT},
                {"role": "user", "content": TURN_END_QUESTION.format(text=text)},
                {"role": "assistant", "content": judge.answer_opening},
            ],
            "tools": [TURN_STATE_TOOL],
            "tool_choice": "auto",
            "continue_final_message": True,
            "max_tokens": 3,
            "temperature": 0,
            "stream": True,
            **judge.extra_body,
        }
        arguments = ""
        try:
            async with self.judge_client.stream(
                "POST", f"{judge.base_url.rstrip('/')}/chat/completions", json=body
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    else:
                        pass
                    for choice in ChatEvent.model_validate_json(line[5:]).choices:
                        arguments += "".join(
                            call.function.arguments or ""
                            for call in choice.delta.tool_calls or ()
                            if call.function is not None
                        )
                    verdict = TURN_VERDICT.search(arguments)
                    if verdict is None:
                        pass
                    else:
                        return verdict.group(1).lower() == "yes"
        except (httpx.HTTPError, ValueError) as error:
            logger.warning(f"turn end judge failed: {error!r}")
        return False

    async def close(self) -> None:
        await self.client.aclose()
        if self.judge_client is not None:
            await self.judge_client.aclose()
        else:
            pass


class RealtimeTextDelta(BaseModel):
    type: Literal["response.output_text.delta"]
    delta: str


class RealtimeTextDone(BaseModel):
    type: Literal["response.output_text.done"]
    text: str


class RealtimeErrorDetail(BaseModel):
    message: str


class RealtimeError(BaseModel):
    type: Literal["error"]
    error: RealtimeErrorDetail


class TranscriptionSegmentEvent(BaseModel):
    type: Literal["transcription.segment"]
    text: str
    is_final: bool


class TranscriptionCompletedEvent(BaseModel):
    type: Literal["transcription.completed"]
    text: str
    language: str | None = None


@dataclass
class RealtimeExchange:
    """One utterance's WebSocket: the pending receive, the audio sender once configured, and the transcript so far."""

    receive: asyncio.Task[bytes | str]
    sender: asyncio.Task[None] | None = None
    is_configured: bool = False
    text: str = ""
    final_text: str | None = None
    is_finished: bool = False


class RealtimeWebSocketRecognizer(UtteranceRecognizer):
    """Base class for recognizers"""

    intent_query: ClassVar[dict[str, str]]
    audio_end_event: ClassVar[str]

    def __init__(
        self,
        config: (
            RealtimeTranscriptionRecognizerConfig
            | StreamingTranscriptionRecognizerConfig
        ),
    ) -> None:
        super().__init__()
        self.config = config

    async def utterance(
        self, audio: AsyncIterator[TimedChunk]
    ) -> AsyncIterator[TimedChunk]:
        deadline = asyncio.get_running_loop().time() + self.config.timeout_s
        query = urlencode({**self.intent_query, "model": self.config.model})
        uri = f"{self.config.base_url.rstrip('/')}/v1/realtime?{query}"
        async with connect(
            uri,
            additional_headers=bearer_headers(self.config.api_key_env),
            open_timeout=self.config.timeout_s,
            close_timeout=2,
            max_size=4 * 1024 * 1024,
        ) as websocket:
            exchange = RealtimeExchange(asyncio.ensure_future(websocket.recv()))
            try:
                while not exchange.is_finished:
                    event = await self.next_event(websocket, exchange, deadline)
                    for transcript in await self.handle_event(
                        websocket, exchange, event, audio
                    ):
                        yield transcript
            finally:
                await stop_running((exchange.receive, exchange.sender))

    async def next_event(
        self, websocket: object, exchange: RealtimeExchange, deadline: float
    ) -> dict[str, object]:
        """The next server event while the audio sender runs; a close after the final transcript finishes the exchange."""
        loop = asyncio.get_running_loop()
        while not exchange.receive.done():
            waiting = {exchange.receive}
            if exchange.sender is not None:
                waiting.add(exchange.sender)
            else:
                pass
            await asyncio.wait(
                waiting,
                timeout=max(deadline - loop.time(), 0),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if exchange.sender is not None and exchange.sender.done():
                exchange.sender.result()
                exchange.sender = None
            elif not exchange.receive.done() and loop.time() >= deadline:
                raise TimeoutError("realtime transcription timed out")
            else:
                pass
        try:
            encoded = exchange.receive.result()
        except ConnectionClosed as exc:
            if exchange.final_text is None:
                raise RuntimeError("closed before the final transcript") from exc
            else:
                return {"type": "session.closed"}
        exchange.receive = asyncio.ensure_future(websocket.recv())
        event = json.loads(encoded)
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise ValueError("realtime events must be typed JSON objects")
        else:
            return event

    async def handle_event(
        self,
        websocket: object,
        exchange: RealtimeExchange,
        event: dict[str, object],
        audio: AsyncIterator[TimedChunk],
    ) -> list[TimedChunk]:
        """Act on one server event; the transcripts it carries."""
        raise NotImplementedError

    async def send_event(
        self, websocket: object, event_id: str, event_type: str, **fields: object
    ) -> None:
        await websocket.send(
            json.dumps({"event_id": event_id, "type": event_type, **fields})
        )

    async def send_audio(
        self, websocket: object, chunks: AsyncIterator[TimedChunk]
    ) -> None:
        seq = 0
        async for chunk in chunks:
            await self.send_event(
                websocket,
                f"audio-{seq}",
                "input_audio_buffer.append",
                audio=base64.b64encode(audio_bytes(chunk)).decode(),
                sglang={"seq": seq},
            )
            seq += 1
        await self.send_event(websocket, "audio-end", self.audio_end_event)


class RealtimeTranscriptionRecognizer(RealtimeWebSocketRecognizer):
    """Native /v1/realtime streaming transcription; one WebSocket per utterance."""

    intent_query = {}
    audio_end_event = "sglang.input_audio.end"

    async def handle_event(
        self,
        websocket: object,
        exchange: RealtimeExchange,
        event: dict[str, object],
        audio: AsyncIterator[TimedChunk],
    ) -> list[TimedChunk]:
        event_type = event["type"]
        if event_type == "error":
            message = RealtimeError.model_validate(event).error.message
            raise RuntimeError(f"transcription failed: {message}")
        elif event_type == "session.created":
            await self.send_event(
                websocket,
                "session-update",
                "session.update",
                session={"output_modalities": ["text"]},
            )
        elif event_type == "session.updated" and not exchange.is_configured:
            exchange.is_configured = True
            exchange.sender = asyncio.ensure_future(self.send_audio(websocket, audio))
        elif event_type == "response.output_text.delta":
            exchange.text += RealtimeTextDelta.model_validate(event).delta
            return [transcript_chunk(exchange.text, False)]
        elif event_type == "response.output_text.done":
            exchange.final_text = RealtimeTextDone.model_validate(event).text
            return [transcript_chunk(exchange.final_text, True)]
        elif event_type == "sglang.input_audio.drained" and exchange.final_text is None:
            raise RuntimeError("drained before the final transcript")
        elif event_type == "sglang.input_audio.drained":
            await self.send_event(websocket, "session-close", "session.close")
        elif event_type == "session.closed" and exchange.final_text is None:
            raise RuntimeError("closed before the final transcript")
        elif event_type == "session.closed":
            exchange.is_finished = True
        else:
            pass
        return []


class StreamingTranscriptionRecognizer(RealtimeWebSocketRecognizer):

    intent_query = {"intent": "transcription"}
    audio_end_event = "transcription.done"

    async def handle_event(
        self,
        websocket: object,
        exchange: RealtimeExchange,
        event: dict[str, object],
        audio: AsyncIterator[TimedChunk],
    ) -> list[TimedChunk]:
        event_type = event["type"]
        if event_type == "error":
            message = RealtimeError.model_validate(event).error.message
            raise RuntimeError(f"transcription failed: {message}")
        elif event_type == "session.created":
            session: dict[str, str | int | None] = {"turn_detection": None}
            if self.config.language:
                session["language"] = self.config.language
            else:
                pass
            if self.config.decode_interval_ms is not None:
                session["decode_interval_ms"] = self.config.decode_interval_ms
            else:
                pass
            await self.send_event(
                websocket, "session-update", "session.update", session=session
            )
        elif event_type == "session.updated" and not exchange.is_configured:
            exchange.is_configured = True
            exchange.sender = asyncio.ensure_future(self.send_audio(websocket, audio))
        elif event_type == "transcription.segment":
            segment = TranscriptionSegmentEvent.model_validate(event)
            if not segment.is_final:
                return [transcript_chunk(segment.text, False)]
            else:
                pass
        elif event_type == "transcription.completed":
            completed = TranscriptionCompletedEvent.model_validate(event)
            exchange.final_text = completed.text
            exchange.is_finished = True
            return [transcript_chunk(completed.text.strip(), True, completed.language)]
        else:
            pass
        return []
