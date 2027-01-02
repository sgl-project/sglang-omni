# SPDX-License-Identifier: Apache-2.0
"""Shared mechanics for OpenAI-compatible speech-to-text endpoints."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
from collections.abc import AsyncIterator, Collection, Coroutine
from contextlib import aclosing
from dataclasses import dataclass

import av
import soundfile as sf
from fastapi import File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from sglang_omni.client import (
    Client,
    ClientError,
    CompletionResult,
    GenerateChunk,
    GenerateRequest,
    SamplingParams,
)
from sglang_omni.scheduling.types import SpecTokensDetailsDict, TranscriptWord
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.protocol import (
    SglExt,
    TranscriptionResponse,
    TranscriptionTextDeltaEvent,
    TranscriptionTextDoneEvent,
    TranscriptionUsage,
    build_sglext,
)
from sglang_omni.serve.streaming import (
    STREAM_DONE_SENTINEL,
    ClosableStreamingResponse,
    close_async_iterator_if_supported,
)
from sglang_omni.serve.subtitles import segments_to_srt, segments_to_vtt
from sglang_omni.serve.transcription_adapters import resolve_adapter
from sglang_omni.serve.transcription_adapters.base import TranscriptionAdapter
from sglang_omni.utils.g711 import resolve_g711_encoding, wrap_g711_as_wav

logger = logging.getLogger(__name__)
HTTP_DISCONNECT_POLL_INTERVAL_S = 0.05
HTTP_DISCONNECT_CANCEL_TIMEOUT_S = 0.1
DEFAULT_RESPONSE_FORMATS = frozenset({"json", "text", "verbose_json"})
DEFAULT_STREAMING_RESPONSE_FORMATS = frozenset({"json", "text"})
SEGMENT_RESPONSE_FORMATS = frozenset({"srt", "vtt"})
# note (Wilson Zheng): the hotword cap Voxt/docs/asr-protocol-proposal.md sets for every backend.
MAX_KEYTERM_COUNT = 20
MAX_KEYTERM_CHARACTERS = 30


@dataclass(frozen=True, slots=True)
class SpeechToTextForm:
    """Separate shared form parsing from endpoint-specific policy."""

    file: UploadFile
    model: str | None
    language: str | None
    prompt: str | None
    keyterms: list[str] | None
    response_format: str
    temperature: float | None
    repetition_penalty: float | None
    max_new_tokens: int | None
    stream: bool
    return_spec_tokens_details: bool
    return_no_speech_prob: bool
    return_language_probability: bool
    beam_width: int | None
    beam_search_diversity_rate: float | None
    beam_search_diversity_mode: str | None = None
    beam_search_length_penalty: float | None = None
    beam_search_early_stopping: str | None = None
    return_word_timestamps: bool = False
    transcript_mode: str | None = None


async def parse_speech_to_text_form(
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    keyterms_json: str | None = Form(default=None, alias="keyterms"),
    # note (Wilson Zheng): the OpenAI SDK sends a list in extra_body as repeated keyterms[] fields.
    keyterm_fields: list[str] | None = Form(default=None, alias="keyterms[]"),
    response_format: str = Form(default="json"),
    temperature: float | None = Form(default=None, ge=0.0),
    repetition_penalty: float | None = Form(default=None, gt=0.0, le=2.0),
    max_new_tokens: int | None = Form(default=None, ge=1),
    stream: bool = Form(default=False),
    return_spec_tokens_details: bool = Form(default=False),
    return_no_speech_prob: bool = Form(default=False),
    return_language_probability: bool = Form(default=False),
    return_word_timestamps: bool = Form(default=False),
    # The upper bound is the endpoints' 400, not a form 422.
    beam_width: int | None = Form(default=None, ge=1),
    beam_search_diversity_rate: float | None = Form(default=None, allow_inf_nan=False),
    # parent or rank; the Whisper request builder validates it.
    beam_search_diversity_mode: str | None = Form(default=None),
    beam_search_length_penalty: float | None = Form(default=None, allow_inf_nan=False),
    # true, false or never; the Whisper request builder validates it.
    beam_search_early_stopping: str | None = Form(default=None),
    transcript_mode: str | None = Form(default=None),
) -> SpeechToTextForm:
    if keyterms_json is not None and keyterm_fields is not None:
        raise HTTPException(
            status_code=400,
            detail="Send keyterms as one JSON array or as keyterms[] fields, not both",
        )
    elif keyterms_json is not None:
        try:
            decoded_keyterms: object = json.loads(keyterms_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400, detail="keyterms must be a JSON array of strings"
            ) from exc
    else:
        decoded_keyterms = keyterm_fields
    keyterms: list[str] | None = None
    if decoded_keyterms is None:
        pass
    elif not isinstance(decoded_keyterms, list) or not all(
        isinstance(term, str) and term.strip() for term in decoded_keyterms
    ):
        raise HTTPException(
            status_code=400,
            detail="keyterms must be a JSON array of non-empty strings",
        )
    elif len(decoded_keyterms) > MAX_KEYTERM_COUNT:
        raise HTTPException(
            status_code=400,
            detail=(
                f"keyterms holds {len(decoded_keyterms)} terms; "
                f"the limit is {MAX_KEYTERM_COUNT}"
            ),
        )
    elif any(len(term.strip()) > MAX_KEYTERM_CHARACTERS for term in decoded_keyterms):
        raise HTTPException(
            status_code=400,
            detail=(
                f"keyterms holds a term longer than {MAX_KEYTERM_CHARACTERS} characters"
            ),
        )
    else:
        keyterms = [term.strip() for term in decoded_keyterms]
    if transcript_mode not in (None, "verbatim", "clean"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported transcript_mode: {transcript_mode!r}; use verbatim or clean",
        )
    else:
        pass
    return SpeechToTextForm(
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        keyterms=keyterms,
        response_format=response_format,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        stream=stream,
        return_spec_tokens_details=return_spec_tokens_details,
        return_no_speech_prob=return_no_speech_prob,
        return_language_probability=return_language_probability,
        return_word_timestamps=return_word_timestamps,
        transcript_mode=transcript_mode,
        beam_width=beam_width,
        beam_search_diversity_rate=beam_search_diversity_rate,
        beam_search_diversity_mode=beam_search_diversity_mode,
        beam_search_length_penalty=beam_search_length_penalty,
        beam_search_early_stopping=beam_search_early_stopping,
    )


async def read_and_validate_speech_to_text_audio(file: UploadFile) -> bytes:
    """Reject empty uploads, then give headerless uploads a container."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
    else:
        pass

    g711_encoding = resolve_g711_encoding(file.content_type, file.filename)
    if g711_encoding is not None:
        audio_bytes = wrap_g711_as_wav(audio_bytes, g711_encoding)
    else:
        pass
    return audio_bytes


def validate_speech_to_text_response_format(
    response_format: str,
    *,
    stream: bool,
    endpoint_path: str,
    response_formats: Collection[str] = DEFAULT_RESPONSE_FORMATS,
    streaming_response_formats: Collection[str] = DEFAULT_STREAMING_RESPONSE_FORMATS,
) -> str:
    """Keep format errors endpoint-specific without duplicating validation."""
    normalized_response_format = response_format.strip().lower()
    if stream and normalized_response_format not in streaming_response_formats:
        raise HTTPException(
            status_code=400,
            detail=(
                "stream=true supports only response_format 'json' or "
                f"'text', got {response_format!r}"
            ),
        )
    else:
        pass
    if not stream and normalized_response_format not in response_formats:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported response_format for {endpoint_path}: {response_format!r}"
            ),
        )
    else:
        pass
    return normalized_response_format


def build_speech_to_text_generate_request(
    *,
    audio_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    model: str,
    language: str | None,
    prompt: str | None,
    temperature: float | None,
    keyterms: list[str] | None = None,
    repetition_penalty: float | None = None,
    max_new_tokens: int | None = None,
    stream: bool = False,
    task: str = "transcribe",
    detect_language: bool = False,
    segment_timestamps: bool = False,
    return_word_timestamps: bool = False,
    transcript_mode: str | None = None,
    beam_width: int | None = None,
    beam_search_diversity_rate: float | None = None,
    beam_search_diversity_mode: str | None = None,
    beam_search_length_penalty: float | None = None,
    beam_search_early_stopping: str | bool | None = None,
) -> GenerateRequest:
    """Keep endpoint policy out of model-neutral request construction."""
    params: dict[str, str | bool | int | float | list[str]] = {"task": task}
    if detect_language:
        params["detect_language"] = True
    else:
        pass
    metadata: dict[str, object] = {"task": "asr"}
    if language is not None:
        params["language"] = language
    else:
        pass
    if prompt is not None:
        params["prompt"] = prompt
    else:
        pass
    if keyterms:
        params["keyterms"] = keyterms
    else:
        pass
    if segment_timestamps:
        params["segment_timestamps"] = True
    else:
        pass
    if return_word_timestamps:
        params["return_word_timestamps"] = True
    else:
        pass
    if transcript_mode is not None:
        params["transcript_mode"] = transcript_mode
    else:
        pass
    if beam_width is not None:
        params["beam_width"] = beam_width
    else:
        pass
    if beam_search_diversity_rate is not None:
        params["beam_search_diversity_rate"] = beam_search_diversity_rate
    else:
        pass
    if beam_search_diversity_mode is not None:
        params["beam_search_diversity_mode"] = beam_search_diversity_mode
    else:
        pass
    if beam_search_length_penalty is not None:
        params["beam_search_length_penalty"] = beam_search_length_penalty
    else:
        pass
    if beam_search_early_stopping is not None:
        params["beam_search_early_stopping"] = beam_search_early_stopping
    else:
        pass
    # note (ratish): 0.0 is the transcription API's own default temperature.
    sampling = SamplingParams(
        temperature=temperature if temperature is not None else 0.0,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
    )

    return GenerateRequest(
        model=model,
        prompt={
            "audio_bytes": audio_bytes,
            "filename": filename,
            "content_type": content_type,
        },
        sampling=sampling,
        extra_params=params,
        stream=stream,
        output_modalities=["text"],
        metadata=metadata,
    )


# note (Junnan Li): Keep the old name while stacked callers migrate to the
# endpoint-neutral shared API.
build_transcription_generate_request = build_speech_to_text_generate_request


def build_language_detection_request(
    *,
    audio_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    model: str,
) -> GenerateRequest:
    """One greedy decoder step whose output is the spoken language's code."""
    return build_speech_to_text_generate_request(
        audio_bytes=audio_bytes,
        filename=filename,
        content_type=content_type,
        model=model,
        language=None,
        prompt=None,
        temperature=None,
        max_new_tokens=1,
        detect_language=True,
    )


async def detect_speech_language(
    client: Client,
    *,
    audio_bytes: bytes,
    filename: str | None,
    content_type: str | None,
    model: str,
    request_id: str,
) -> str | None:
    """Identify the spoken language with one greedy decoder step."""
    gen_req = build_language_detection_request(
        audio_bytes=audio_bytes,
        filename=filename,
        content_type=content_type,
        model=model,
    )
    try:
        result = await client.completion(gen_req, request_id=f"{request_id}-lang")
    except Exception:
        logger.warning(
            "Language detection failed for %s; using the default language",
            request_id,
        )
        return None
    code = (result.text or "").strip()
    return code or None


async def complete_unless_disconnected(
    request: Request,
    client: Client,
    completion: Coroutine[None, None, CompletionResult],
    *,
    request_id: str,
) -> CompletionResult:
    """Await a buffered completion; if the HTTP client disconnects first, abort its
    pipeline request and raise ClientError, which the route maps to an error response.
    """
    completion_task = asyncio.create_task(completion)
    disconnect_task = asyncio.create_task(wait_for_request_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {completion_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if completion_task in done:
            return completion_task.result()
        else:
            pass
        await client.abort(request_id)
        raise ClientError(f"Client disconnected; aborted request {request_id}")
    except asyncio.CancelledError:
        await client.abort(request_id)
        raise
    finally:
        if not completion_task.done():
            await cancel_task_bounded(completion_task)
        else:
            pass
        if not disconnect_task.done():
            await cancel_task_bounded(disconnect_task)
        else:
            pass


async def complete_speech_to_text_request(
    request: Request,
    client: Client,
    gen_req: GenerateRequest,
    *,
    request_id: str,
    error_log_message: str,
) -> CompletionResult:
    """Keep sibling endpoints on the same backend-to-HTTP error mapping."""
    try:
        return await complete_unless_disconnected(
            request,
            client,
            client.completion(gen_req, request_id=request_id),
            request_id=request_id,
        )
    except ClientError as exc:
        raise HTTPException(
            status_code=generation_error_status_code(exc), detail=str(exc)
        ) from exc
    except Exception as exc:
        status_code = generation_error_status_code(exc)
        if status_code == 500:
            logger.exception(error_log_message, request_id)
        else:
            pass
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


def resolve_speech_to_text_adapter(
    architectures: list[str] | None,
) -> TranscriptionAdapter:
    return resolve_adapter(architectures)


# Codecs whose container header states the exact sample count, so
# soundfile's frame count is arithmetic, not an estimate. Notably absent:
# MPEG_LAYER_III, legal inside RIFF/WAVE, where libsndfile extrapolates
# from early-frame bitrate and mismeasures VBR streams severalfold.
_EXACT_LENGTH_SUBTYPES = frozenset(
    {
        "PCM_S8",
        "PCM_U8",
        "PCM_16",
        "PCM_24",
        "PCM_32",
        "FLOAT",
        "DOUBLE",
        "ULAW",
        "ALAW",
    }
)

# libsndfile reports this sentinel when the header omits the count, e.g. a
# FLAC streamed with STREAMINFO total_samples 0.
_UNKNOWN_LENGTH_FRAMES = 2**63 - 1


def looks_like_wav_or_flac(audio_bytes: bytes) -> bool:
    # Cheap prefilter so only the two formats the fast path serves are ever
    # handed to libsndfile; every other container goes straight to PyAV.
    header = audio_bytes[:12]
    if header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE":
        return True
    else:
        pass
    return header[:4] == b"fLaC"


def soundfile_duration(audio_bytes: bytes) -> float:
    if not looks_like_wav_or_flac(audio_bytes):
        return 0.0
    else:
        pass
    try:
        info = sf.info(io.BytesIO(audio_bytes))
        if (
            info.samplerate
            and info.subtype in _EXACT_LENGTH_SUBTYPES
            and 0 < info.frames < _UNKNOWN_LENGTH_FRAMES
        ):
            return info.frames / float(info.samplerate)
        else:
            pass
    except (RuntimeError, ValueError):
        pass
    return 0.0


def av_duration(audio_bytes: bytes) -> float:
    try:
        # note (cristianchiriac): PyAV 19 removed metadata_errors from av.open.
        open_kwargs = (
            {"metadata_errors": "ignore"}
            if int(av.__version__.split(".")[0]) < 19
            else {}
        )
        with av.open(io.BytesIO(audio_bytes), **open_kwargs) as container:
            # note (suninnn): the container's duration also covers a longer video track.
            audio_stream = next(iter(container.streams.audio), None)
            if (
                audio_stream is not None
                and audio_stream.duration
                and audio_stream.time_base
            ):
                return max(float(audio_stream.duration * audio_stream.time_base), 0.0)
            else:
                pass
            if container.duration:  # in av.time_base units (microseconds)
                return max(container.duration / 1_000_000, 0.0)
            else:
                pass
    except (av.error.FFmpegError, ValueError):
        logger.debug("Could not probe audio duration", exc_info=True)
    return 0.0


def probe_audio_duration(audio_bytes: bytes) -> float:
    """Best-effort audio duration (seconds) from raw upload bytes.

    Metadata-only: reads container headers, never decodes. soundfile answers
    WAV/FLAC in microseconds of CPU and only serves formats whose header
    states the exact sample count; every other format (MP3, M4A, WebM, ...)
    goes to PyAV, which reads the first audio track (the one load_audio
    decodes) and falls back to the container when the track states no
    duration. 0.0 means unknown; callers treat that as "duration not available".
    """
    duration_s = soundfile_duration(audio_bytes)
    if duration_s > 0:
        return duration_s
    else:
        pass
    return av_duration(audio_bytes)


def reported_truncation(finish_reason: str | None) -> str | None:
    """Expose a token-budget stop; a normal stop stays off the response."""
    if finish_reason == "length":
        return finish_reason
    else:
        return None


def truncation_headers(finish_reason: str | None) -> dict[str, str]:
    reported = reported_truncation(finish_reason)
    if reported is None:
        return {}
    else:
        return {"X-Finish-Reason": reported}


def assemble_speech_to_text_response(
    *,
    text: str,
    response_format: str,
    endpoint_path: str,
    task: str,
    language: str | None,
    audio_bytes: bytes,
    architectures: list[str] | None,
    duration_s: float | None = None,
    response_formats: Collection[str] = DEFAULT_RESPONSE_FORMATS,
    finish_reason: str | None = None,
    sglext: SglExt | None = None,
    applied_keyterms: int | None = None,
    words: list[TranscriptWord] | None = None,
) -> Response:
    """Keep response schemas consistent across sibling endpoints."""
    normalized_response_format = validate_speech_to_text_response_format(
        response_format,
        stream=False,
        endpoint_path=endpoint_path,
        response_formats=response_formats,
    )
    adapter = resolve_speech_to_text_adapter(architectures)
    raw_text = text
    headers = truncation_headers(finish_reason)
    visible_finish_reason = reported_truncation(finish_reason)
    text = adapter.postprocess_text(raw_text)
    if normalized_response_format == "text":
        return PlainTextResponse(text, headers=headers)
    else:
        pass

    if (
        normalized_response_format in SEGMENT_RESPONSE_FORMATS
        and not adapter.supports_segment_timestamps
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"response_format {normalized_response_format!r} requires a "
                "segment-timestamp capability"
            ),
        )
    else:
        pass
    if duration_s is None:
        duration_s = probe_audio_duration(audio_bytes)
    else:
        pass
    usage = (
        TranscriptionUsage(seconds=math.ceil(duration_s)) if duration_s > 0 else None
    )
    if normalized_response_format in {"verbose_json", *SEGMENT_RESPONSE_FORMATS}:
        if normalized_response_format in SEGMENT_RESPONSE_FORMATS:
            try:
                response = adapter.build_timestamped_response(
                    text=raw_text,
                    language=language,
                    audio_duration_s=duration_s,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            response = adapter.build_verbose_response(
                text=text,
                language=language,
                audio_duration_s=duration_s,
            )
        response.task = task
        response.usage = usage
        response.finish_reason = visible_finish_reason
        response.sglext = sglext
        response.applied_keyterms = applied_keyterms
        response.words = words
        if normalized_response_format == "srt":
            return PlainTextResponse(
                segments_to_srt(response.segments), headers=headers
            )
        else:
            pass
        if normalized_response_format == "vtt":
            return PlainTextResponse(
                segments_to_vtt(response.segments), headers=headers
            )
        else:
            pass
        return JSONResponse(
            content=response.model_dump(exclude_none=True), headers=headers
        )
    else:
        pass
    return JSONResponse(
        content=TranscriptionResponse(
            text=text,
            usage=usage,
            finish_reason=visible_finish_reason,
            sglext=sglext,
            applied_keyterms=applied_keyterms,
            words=words,
        ).model_dump(exclude_none=True),
        headers=headers,
    )


async def cancel_task_bounded(
    task: asyncio.Task[CompletionResult | GenerateChunk | list[str] | None],
) -> None:
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=HTTP_DISCONNECT_CANCEL_TIMEOUT_S)
    if done:
        await asyncio.gather(*done, return_exceptions=True)
    else:
        task.add_done_callback(discard_cancelled_task_result)


def discard_cancelled_task_result(
    task: asyncio.Task[CompletionResult | GenerateChunk | list[str] | None],
) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.debug("Cancelled request task finished with an error", exc_info=True)


async def wait_for_request_disconnect(request: Request) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(HTTP_DISCONNECT_POLL_INTERVAL_S)


async def abort_and_close_speech_to_text_stream(
    client: Client,
    request_id: str,
    stream: AsyncIterator[GenerateChunk],
) -> None:
    try:
        await client.abort(request_id)
    finally:
        await close_async_iterator_if_supported(stream)


async def first_speech_to_text_chunk(
    request: Request,
    client: Client,
    chunk_stream: AsyncIterator[GenerateChunk],
    request_id: str,
) -> GenerateChunk | None:
    # note (Junnan Li): Admit before headers so model validation remains an
    # HTTP error instead of becoming an SSE error event.
    disconnect_task = asyncio.create_task(wait_for_request_disconnect(request))
    first_chunk_task = asyncio.create_task(anext(chunk_stream))
    try:
        done, _ = await asyncio.wait(
            {first_chunk_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if disconnect_task in done:
            await cancel_task_bounded(first_chunk_task)
            await abort_and_close_speech_to_text_stream(
                client, request_id, chunk_stream
            )
            raise asyncio.CancelledError
        else:
            pass
        try:
            return first_chunk_task.result()
        except StopAsyncIteration:
            return None
    finally:
        if not disconnect_task.done():
            await cancel_task_bounded(disconnect_task)
        else:
            pass


async def speech_to_text_stream(
    chunk_stream: AsyncIterator[GenerateChunk],
    *,
    first_chunk: GenerateChunk | None,
    request_id: str,
    adapter: TranscriptionAdapter,
    duration_s: float,
    operation_name: str = "transcription",
    language: str | None = None,
    return_spec_tokens_details: bool = False,
    return_no_speech_prob: bool = False,
    return_language_probability: bool = False,
) -> AsyncIterator[str]:
    """Keep terminal event ordering stable for OpenAI-compatible clients."""
    final_text: str | None = None
    finish_reason: str | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    no_speech_prob: float | None = None
    language_probability: float | None = None
    chunk_language: str | None = None

    def _event_for(chunk: GenerateChunk) -> str | None:
        nonlocal final_text, finish_reason, spec_tokens_details
        nonlocal no_speech_prob, language_probability, chunk_language
        if chunk.spec_tokens_details is not None:
            spec_tokens_details = chunk.spec_tokens_details
        else:
            pass
        if chunk.no_speech_prob is not None:
            no_speech_prob = chunk.no_speech_prob
        else:
            pass
        if chunk.language_probability is not None:
            language_probability = chunk.language_probability
        else:
            pass
        if chunk.language is not None:
            chunk_language = chunk.language
        else:
            pass
        if chunk.finish_reason is not None:
            finish_reason = chunk.finish_reason
            if isinstance(chunk.text, str) and chunk.text:
                final_text = chunk.text
            else:
                pass
            return None
        else:
            pass
        if chunk.modality == "text" and chunk.text:
            event = TranscriptionTextDeltaEvent(delta=chunk.text)
            return f"data: {event.model_dump_json(exclude_none=True)}\n\n"
        else:
            pass
        return None

    try:
        async with aclosing(chunk_stream):
            if first_chunk is not None:
                line = _event_for(first_chunk)
                if line is not None:
                    yield line
                else:
                    pass
            else:
                pass
            async for chunk in chunk_stream:
                line = _event_for(chunk)
                if line is not None:
                    yield line
                else:
                    pass
    except Exception as exc:
        logger.exception(
            "Error streaming %s for request %s", operation_name, request_id
        )
        payload = {"type": "error", "error": {"message": str(exc)}}
        yield f"data: {json.dumps(payload)}\n\n"
        return

    text = adapter.postprocess_text(final_text or "")
    usage = (
        TranscriptionUsage(seconds=math.ceil(duration_s)) if duration_s > 0 else None
    )
    sglext = build_sglext(
        return_spec_tokens_details,
        spec_tokens_details,
        no_speech_prob=(no_speech_prob if return_no_speech_prob else None),
        language_probability=(
            language_probability if return_language_probability else None
        ),
        language=(
            adapter.reported_language(chunk_language or language)
            if return_language_probability
            else None
        ),
    )
    done_event = TranscriptionTextDoneEvent(
        text=text,
        usage=usage,
        finish_reason=reported_truncation(finish_reason),
        sglext=sglext,
    )
    yield f"data: {done_event.model_dump_json(exclude_none=True)}\n\n"
    yield f"data: {STREAM_DONE_SENTINEL}\n\n"


async def create_speech_to_text_streaming_response(
    *,
    request: Request,
    client: Client,
    gen_req: GenerateRequest,
    request_id: str,
    audio_bytes: bytes,
    architectures: list[str] | None,
    operation_name: str = "transcription",
    duration_s: float | None = None,
    language: str | None = None,
    return_spec_tokens_details: bool = False,
    return_no_speech_prob: bool = False,
    return_language_probability: bool = False,
) -> Response:
    """Delay headers until backend admission can still return an HTTP error."""
    adapter = resolve_speech_to_text_adapter(architectures)
    if duration_s is None:
        duration_s = await asyncio.to_thread(probe_audio_duration, audio_bytes)
    else:
        pass
    chunk_stream = client.generate(gen_req, request_id=request_id)
    try:
        first_chunk = await first_speech_to_text_chunk(
            request, client, chunk_stream, request_id
        )
    except ClientError as exc:
        await close_async_iterator_if_supported(chunk_stream)
        raise HTTPException(
            status_code=generation_error_status_code(exc), detail=str(exc)
        ) from exc
    except Exception as exc:
        await close_async_iterator_if_supported(chunk_stream)
        status_code = generation_error_status_code(exc)
        if status_code == 500:
            logger.exception(
                "Error starting %s stream for request %s",
                operation_name,
                request_id,
            )
        else:
            pass
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    return ClosableStreamingResponse(
        speech_to_text_stream(
            chunk_stream,
            first_chunk=first_chunk,
            request_id=request_id,
            adapter=adapter,
            duration_s=duration_s,
            operation_name=operation_name,
            language=language,
            return_spec_tokens_details=return_spec_tokens_details,
            return_no_speech_prob=return_no_speech_prob,
            return_language_probability=return_language_probability,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Request-Id": request_id},
    )
