"""Stream speech replies and estimate what the listener heard before an interruption."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import string
import time
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
from gateway.bar.state import describe
from gateway.config import settings

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE_HZ = 24000
DEFAULT_CHANNEL_COUNT = 1
PCM_BIT_DEPTH = 16
PCM_BYTES_PER_SAMPLE = 2
STREAM_CHUNK_BYTES = 4096
TTS_API_KEY_ENV_VAR = "TTS_API_KEY"
# The speaker holds about 0.2 s, so a reply is heard a little longer than the gateway estimates.
PLAYBACK_TAIL_SECONDS = 0.3
ESTIMATED_CJK_CHARS_PER_SECOND = 4.5  # conversational Mandarin speaking rate
ESTIMATED_LATIN_CHARS_PER_SECOND = 14.0  # conversational English speaking rate
CJK_CHARACTER = re.compile(r"[\u4e00-\u9fff]")
ASCII_ALPHANUMERIC = string.ascii_letters + string.digits
FAILURE_DONE_ANSWERS: frozenset[str] = frozenset(
    {
        "The model gave no usable step. Say it again, or choose another model.",
        "The action limit was reached before the task was completed.",
        "The model stopped without completing the task.",
    }
)

SpeechKind = Literal["done", "question", "progress", "confirm"]


@dataclass(kw_only=True, frozen=True)
class SpeechConfig:
    base_url: str
    model: str
    voice: str
    reference_audio: str | None = None
    reference_text: str | None = None
    api_key_variable: str = TTS_API_KEY_ENV_VAR


@dataclass(kw_only=True)
class SpeechPlaybackState:
    speech_id: int
    text: str
    kind: SpeechKind
    question: asyncio.Future[str] | None = None
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    channel_count: int = DEFAULT_CHANNEL_COUNT
    streamed_seconds: float = 0.0
    playback_origin_seconds: float | None = None
    is_stream_complete: bool = False
    is_interruption_recorded: bool = False


@dataclass(kw_only=True, frozen=True)
class InterruptedSpeech:
    speech_id: int
    text: str
    played_seconds: float
    heard_prefix: str
    reason: str


class EventBroadcaster(Protocol):
    async def __call__(self, event: dict[str, object]) -> None: ...


class MonotonicClock(Protocol):
    def __call__(self) -> float: ...


class InterruptionRecorder(Protocol):
    def __call__(self, interrupted: InterruptedSpeech) -> None: ...


def build_speech_request_body(config: SpeechConfig, text: str) -> dict[str, object]:
    body: dict[str, object] = {
        "model": config.model,
        "voice": config.voice,
        "input": text,
        "stream": True,
        "response_format": "pcm",
    }
    if config.reference_audio:
        reference = {"audio_path": config.reference_audio}
        if config.reference_text:
            reference["text"] = config.reference_text
        else:
            pass
        body["references"] = [reference]
    else:
        pass
    return body


def parse_pcm_headers(headers: httpx.Headers) -> tuple[int, int]:
    sample_rate_hz = int(headers.get("X-Sample-Rate", str(DEFAULT_SAMPLE_RATE_HZ)))
    channel_count = int(headers.get("X-Channels", str(DEFAULT_CHANNEL_COUNT)))
    bit_depth = int(headers.get("X-Bit-Depth", str(PCM_BIT_DEPTH)))
    if bit_depth != PCM_BIT_DEPTH:
        raise ValueError(f"Expected {PCM_BIT_DEPTH}-bit PCM, received {bit_depth} bits")
    elif sample_rate_hz <= 0 or channel_count <= 0:
        raise ValueError(
            f"Invalid PCM format: {sample_rate_hz} Hz, {channel_count} channels"
        )
    else:
        return sample_rate_hz, channel_count


def speech_text_for_event(event: dict[str, object]) -> tuple[SpeechKind, str] | None:
    event_type = event.get("type")
    if event_type == "done":
        answer = event.get("answer")
        text = answer.strip() if isinstance(answer, str) else ""
        if event.get("status") == "failed" and event.get("reason") == "cannot" and text:
            return "done", text
        if (
            event.get("status") in ("failed", "stuck")
            or not text
            or text.startswith("Stuck:")
            or text in FAILURE_DONE_ANSWERS
        ):
            return None
        else:
            return "done", text
    elif event_type == "assistant_message":
        kind, message = event.get("kind"), event.get("text")
        text = message.strip() if isinstance(message, str) else ""
        # The task can ask for confirmation next. A spoken side answer like "yes" could be heard as consent.
        if event.get("side_answer") or not text or kind not in ("question", "progress"):
            return None
        elif kind == "progress" and not (
            settings.tts_progress or event.get("requested") or event.get("offer")
        ):
            return None
        else:
            return kind, text
    elif event_type == "confirm_request":
        action = event.get("action")
        if not isinstance(action, dict) or not isinstance(action.get("action"), str):
            return None
        else:
            use_chinese = any(
                isinstance(value, str) and CJK_CHARACTER.search(value)
                for value in action.values()
            )
            again = action.get("again") is True
            # Note (sglive): strip again before describe() so the spoken repeat warning is not read twice.
            base_action = (
                {key: value for key, value in action.items() if key != "again"}
                if again
                else action
            )
            description = describe(base_action, chinese=use_chinese)
            if use_chinese:
                prefix = "这一步之前已经执行过。" if again else ""
                return "confirm", f"{prefix}请确认：{description}。请说确认或取消。"
            else:
                prefix = "This action already ran before. " if again else ""
                return (
                    "confirm",
                    f"{prefix}Please confirm: {description}. Say yes or cancel.",
                )
    else:
        return None


def estimate_heard_prefix(
    text: str, played_seconds: float, total_audio_seconds: float | None
) -> str:
    if played_seconds <= 0.0 or not text:
        return ""
    elif total_audio_seconds is not None and total_audio_seconds > 0.0:
        if played_seconds >= total_audio_seconds:
            return text
        else:
            character_limit = int(len(text) * (played_seconds / total_audio_seconds))
    else:
        cjk_characters = 0
        latin_characters = 0
        character_limit = 0
        for character in text[:-1]:
            if CJK_CHARACTER.match(character):
                cjk_characters += 1
            else:
                latin_characters += 1
            estimated_seconds = (
                cjk_characters / ESTIMATED_CJK_CHARS_PER_SECOND
                + latin_characters / ESTIMATED_LATIN_CHARS_PER_SECOND
            )
            if estimated_seconds > played_seconds:
                break
            else:
                character_limit += 1

    if 0 < character_limit < len(text) and text[character_limit] in ASCII_ALPHANUMERIC:
        boundary = character_limit
        while boundary > 0 and text[boundary - 1] in ASCII_ALPHANUMERIC:
            boundary -= 1
        character_limit = boundary or character_limit
    else:
        pass
    return text[:character_limit].rstrip()


def format_interrupted_memory_entry(interrupted: InterruptedSpeech) -> str:
    if interrupted.heard_prefix:
        return f'Assistant speech interrupted after {interrupted.played_seconds:.1f}s (heard: "{interrupted.heard_prefix}...")'
    else:
        return f"Assistant speech interrupted before playback ({interrupted.reason})"


class SpeechSynthesizer:
    """Keep the last reply interruptible while its audio is queued in the browser."""

    def __init__(
        self,
        *,
        config: SpeechConfig,
        http_client: httpx.AsyncClient,
        broadcast: EventBroadcaster,
        on_interrupted: InterruptionRecorder | None = None,
        clock: MonotonicClock = time.monotonic,
    ) -> None:
        self.config: SpeechConfig = config
        self.http_client: httpx.AsyncClient = http_client
        self.broadcast: EventBroadcaster = broadcast
        self.on_interrupted: InterruptionRecorder | None = on_interrupted
        self.clock: MonotonicClock = clock
        self.next_speech_id: int = 0
        self.active_state: SpeechPlaybackState | None = None
        self.active_task: asyncio.Task[None] | None = None
        self.speech_generation: int = 0
        self.speech_lock: asyncio.Lock = asyncio.Lock()

    def audible_speech_id(self) -> int | None:
        """The reply whose sound the microphone may be picking up now."""
        state = self.active_state
        if state is None or state.playback_origin_seconds is None:
            return None
        else:
            elapsed_seconds = self.clock() - state.playback_origin_seconds
            is_audible = (
                elapsed_seconds < state.streamed_seconds + PLAYBACK_TAIL_SECONDS
            )
            return state.speech_id if is_audible else None

    async def speak(
        self,
        text: str,
        kind: SpeechKind,
        *,
        confirmation: asyncio.Future[bool] | None = None,
        question: asyncio.Future[str] | None = None,
    ) -> int | None:
        text = text.strip()
        prompt = confirmation if confirmation is not None else question
        if not text or (prompt is not None and prompt.done()):
            return None
        else:
            self.speech_generation += 1
            started_generation = self.speech_generation
            async with self.speech_lock:
                await self.cancel_locked(
                    "superseded",
                    emit_stop=True,
                    record_interruption=False,
                    stop_queued_audio=True,
                )
                # Note (Zihao Wang): answering the prompt while the previous audio stops need not start a new reply.
                if self.speech_generation != started_generation or (
                    prompt is not None and prompt.done()
                ):
                    return None
                else:
                    self.next_speech_id += 1
                    state = SpeechPlaybackState(
                        speech_id=self.next_speech_id,
                        text=text,
                        kind=kind,
                        question=question,
                    )
                    self.active_state = state
                    self.active_task = asyncio.create_task(self.stream_speech(state))
                    return state.speech_id

    async def stream_speech(self, state: SpeechPlaybackState) -> None:
        token = os.environ.get(self.config.api_key_variable, "").strip()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            async with self.http_client.stream(
                "POST",
                f"{self.config.base_url.rstrip('/')}/audio/speech",
                json=build_speech_request_body(self.config, state.text),
                headers=headers,
            ) as response:
                response.raise_for_status()
                sample_rate_hz, channel_count = parse_pcm_headers(response.headers)
                state.sample_rate_hz = sample_rate_hz
                state.channel_count = channel_count
                frame_bytes = channel_count * PCM_BYTES_PER_SAMPLE
                chunk_bytes = max(1, STREAM_CHUNK_BYTES // frame_bytes) * frame_bytes
                streamed_frames = 0
                remainder = b""
                async for chunk in response.aiter_bytes():
                    pcm = remainder + chunk
                    aligned_bytes = len(pcm) - len(pcm) % frame_bytes
                    remainder = pcm[aligned_bytes:]
                    for offset in range(0, aligned_bytes, chunk_bytes):
                        now_seconds = self.clock()
                        if self.active_state is not state:
                            return
                        elif state.playback_origin_seconds is None:
                            state.playback_origin_seconds = now_seconds
                        else:
                            # Note (sglive): the browser cannot play through a gap after its queued audio runs out.
                            state.playback_origin_seconds = max(
                                state.playback_origin_seconds,
                                now_seconds - state.streamed_seconds,
                            )
                        payload = pcm[offset : min(offset + chunk_bytes, aligned_bytes)]
                        streamed_frames += len(payload) // frame_bytes
                        state.streamed_seconds = streamed_frames / sample_rate_hz
                        await self.broadcast(
                            {
                                "type": "tts_audio",
                                "speech_id": state.speech_id,
                                "pcm": base64.b64encode(payload).decode("ascii"),
                                "sample_rate": sample_rate_hz,
                                "channels": channel_count,
                            }
                        )
            if self.active_state is state:
                state.is_stream_complete = True
                await self.broadcast(
                    {
                        "type": "tts_done",
                        "speech_id": state.speech_id,
                        "duration_s": round(state.streamed_seconds, 3),
                    }
                )
            else:
                pass
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, ValueError) as error:
            logger.warning(
                f"TTS request failed for speech_id={state.speech_id}: {error}"
            )
            # The browser can still be playing audio queued before the failure.
            if self.active_state is state and not state.streamed_seconds:
                self.active_state = None
                self.active_task = None
            else:
                pass

    async def stop_answered_question(self, question: asyncio.Future[str]) -> None:
        async with self.speech_lock:
            if self.active_state is not None and self.active_state.question is question:
                await self.cancel_locked(
                    "superseded",
                    emit_stop=True,
                    record_interruption=False,
                    stop_queued_audio=True,
                )
            else:
                pass

    async def cancel(
        self,
        reason: str,
        *,
        emit_stop: bool = True,
        record_interruption: bool = True,
        stop_queued_audio: bool = False,
    ) -> InterruptedSpeech | None:
        """Serialize starts and stops so a barge-in during supersession also stops the replacement."""
        self.speech_generation += 1
        async with self.speech_lock:
            return await self.cancel_locked(
                reason,
                emit_stop=emit_stop,
                record_interruption=record_interruption,
                stop_queued_audio=stop_queued_audio,
            )

    async def cancel_locked(
        self,
        reason: str,
        *,
        emit_stop: bool,
        record_interruption: bool,
        stop_queued_audio: bool = False,
    ) -> InterruptedSpeech | None:
        state, task = self.active_state, self.active_task
        if state is None:
            return None
        else:
            was_streaming = task is not None and not task.done()
            elapsed_seconds = (
                0.0
                if state.playback_origin_seconds is None
                else max(0.0, self.clock() - state.playback_origin_seconds)
            )
            is_still_playing = was_streaming or (
                state.streamed_seconds > 0.0
                and elapsed_seconds < state.streamed_seconds
            )
            self.active_state = None
            self.active_task = None

        if was_streaming and task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass
        # Note (Zihao Wang): Browser delivery can lag the playback estimate, so a stop need not imply an interruption in memory.
        if emit_stop and (
            is_still_playing or (stop_queued_audio and state.streamed_seconds > 0.0)
        ):
            await self.broadcast(
                {"type": "tts_stop", "speech_id": state.speech_id, "reason": reason}
            )
        else:
            pass
        if not is_still_playing:
            return None
        else:
            pass

        played_seconds = min(elapsed_seconds, state.streamed_seconds)
        heard_prefix = estimate_heard_prefix(
            state.text,
            played_seconds,
            state.streamed_seconds if state.is_stream_complete else None,
        )
        interrupted = InterruptedSpeech(
            speech_id=state.speech_id,
            text=state.text,
            played_seconds=played_seconds,
            heard_prefix=heard_prefix,
            reason=reason,
        )
        if (
            record_interruption
            and not state.is_interruption_recorded
            and self.on_interrupted is not None
        ):
            state.is_interruption_recorded = True
            self.on_interrupted(interrupted)
        else:
            pass
        return interrupted
