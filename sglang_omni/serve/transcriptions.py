# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible audio transcription endpoint."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from sglang_omni.client import Client, ClientError, GenerateRequest
from sglang_omni.config import ResolvedAudioChunking
from sglang_omni.scheduling.types import (
    MAX_BEAM_WIDTH,
    SpecTokensDetailsDict,
    TranscriptWord,
    chunked_spec_tokens_details,
)
from sglang_omni.serve import speech_to_text
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.protocol import (
    SglExt,
    TranscriptionChunkProbabilities,
    TranscriptionHypothesis,
    TranscriptionResponse,
    TranscriptionUsage,
    build_sglext,
)
from sglang_omni.serve.transcription_adapters import TranscriptionAdapter
from sglang_omni.serve.transcription_chunking import (
    ChunkPlan,
    ChunkSpan,
    check_total_duration,
    join_transcript_parts,
    needs_chunking,
    plan_audio_chunks,
)

logger = logging.getLogger(__name__)

TRANSCRIPTIONS_ENDPOINT = "/v1/audio/transcriptions"
# The caller's X-Request-Id names the request in the server's logs and its answer; no ":" or "/", which some request builders and debug dumps give a meaning.
CALLER_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
TRANSCRIPTION_RESPONSE_FORMATS = (
    speech_to_text.DEFAULT_RESPONSE_FORMATS | speech_to_text.SEGMENT_RESPONSE_FORMATS
)
# note (zhaochenyang20): libsndfile reads every WAV chunk header, those after the data chunk too, and libFLAC every metadata block, so only headers it reads exactly as declared are read on the event loop.
EVENT_LOOP_WAV_CHUNK_IDS = frozenset(
    (b"fmt ", b"fact", b"data", b"JUNK", b"FLLR", b"PAD ", b"_PMX", b"iXML", b"bext")
)
# PCM, IEEE float, A-law and mu-law; libsndfile decodes audio to open any other WAV codec, and none of those states an exact sample count.
EXACT_LENGTH_WAV_FORMAT_TAGS = frozenset((1, 3, 6, 7))
WAVE_FORMAT_EXTENSIBLE = 0xFFFE
MIN_WAV_FMT_BYTES = 16
WAVE_FORMAT_EXTENSIBLE_FMT_BYTES = 40
WAV_FACT_FRAME_COUNT_BYTES = 4
MAX_EVENT_LOOP_FLAC_METADATA_BYTES = 16384
MAX_EVENT_LOOP_VORBIS_COMMENT_BYTES = 1024
FLAC_LAST_METADATA_BLOCK_FLAG = 0x80
FLAC_VORBIS_COMMENT_BLOCK_TYPE = 4

_first_transcription_chunk = speech_to_text.first_speech_to_text_chunk
_transcription_stream = speech_to_text.speech_to_text_stream
_cancel_task_bounded = speech_to_text.cancel_task_bounded
_wait_for_request_disconnect = speech_to_text.wait_for_request_disconnect
_probe_audio_duration = speech_to_text.probe_audio_duration
build_transcription_generate_request = (
    speech_to_text.build_speech_to_text_generate_request
)

__all__ = [
    "ChunkDecodeResult",
    "ChunkedTranscriptionResult",
    "LongAudioAdmission",
    "_first_transcription_chunk",
    "_transcription_stream",
    "build_transcription_generate_request",
    "register_transcriptions",
]


@dataclass(frozen=True, kw_only=True)
class ChunkDecodeResult:
    """Decoded text and per-chunk metadata returned for one audio chunk."""

    text: str
    finish_reason: str | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    no_speech_prob: float | None = None
    language_probability: float | None = None
    words: list[TranscriptWord] | None = None


@dataclass(frozen=True, kw_only=True)
class ChunkedTranscriptionResult:
    """Aggregated outputs of transcribing a chunked long-audio upload."""

    texts: list[str]
    finish_reason: str | None
    spec_tokens_details: SpecTokensDetailsDict | None
    chunk_probabilities: list[TranscriptionChunkProbabilities]
    words: list[TranscriptWord] | None = None


class LongAudioAdmission:
    """Process-wide cap on long uploads that hold a decoded waveform."""

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        else:
            pass
        self.limit = int(limit)
        self.active = 0

    def try_acquire(self) -> bool:
        if self.active >= self.limit:
            return False
        else:
            pass
        self.active += 1
        return True

    def release(self) -> None:
        if self.active <= 0:
            raise RuntimeError("release() without a matching acquire")
        else:
            pass
        self.active -= 1

    def acquire_or_reject(self) -> None:
        if self.try_acquire():
            return
        else:
            pass
        raise HTTPException(
            status_code=503,
            detail=(
                "Too many long-audio transcriptions in flight "
                f"(limit {self.limit}); retry later, or raise "
                "audio_chunking.max_concurrent_long_audio_requests"
            ),
        )


def has_bounded_cost_wav_or_flac_header(audio_bytes: bytes) -> bool:
    """Whether libsndfile reads this WAV or FLAC header in bounded time without decoding audio."""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        chunk_ids: set[bytes] = set()
        fmt_chunk = b""
        offset = 12
        while offset + 8 <= len(audio_bytes):
            chunk_id = audio_bytes[offset : offset + 4]
            chunk_size = int.from_bytes(audio_bytes[offset + 4 : offset + 8], "little")
            # note (zhaochenyang20): libsndfile does not consume a repeated fmt chunk and reads 4 bytes from a shorter fact chunk, so it would read its next chunk header where no declared chunk starts. The fmt chunk is copied below, so one longer than the 40 bytes of the extensible format stays off the loop.
            if (
                chunk_id not in EVENT_LOOP_WAV_CHUNK_IDS
                or chunk_id in chunk_ids
                or (chunk_id == b"fact" and chunk_size < WAV_FACT_FRAME_COUNT_BYTES)
                or (
                    chunk_id == b"fmt "
                    and chunk_size > WAVE_FORMAT_EXTENSIBLE_FMT_BYTES
                )
            ):
                return False
            elif chunk_id == b"fmt ":
                fmt_chunk = audio_bytes[offset + 8 : offset + 8 + chunk_size]
            else:
                pass
            chunk_ids.add(chunk_id)
            offset += 8 + chunk_size + chunk_size % 2
        format_tag = int.from_bytes(fmt_chunk[:2], "little")
        if (
            format_tag == WAVE_FORMAT_EXTENSIBLE
            and len(fmt_chunk) >= WAVE_FORMAT_EXTENSIBLE_FMT_BYTES
        ):
            # The SubFormat GUID after the extensible fields starts with the format tag.
            format_tag = int.from_bytes(fmt_chunk[24:26], "little")
        else:
            pass
        channels = int.from_bytes(fmt_chunk[2:4], "little")
        block_align = int.from_bytes(fmt_chunk[12:14], "little")
        bits_per_sample = int.from_bytes(fmt_chunk[14:16], "little")
        # note (zhaochenyang20): libsndfile takes 24-bit samples in 4-byte containers (a block align of 4 bytes per channel) for a broken header and scans the audio, up to the whole upload, to guess their format.
        return (
            len(fmt_chunk) >= MIN_WAV_FMT_BYTES
            and format_tag in EXACT_LENGTH_WAV_FORMAT_TAGS
            and not (bits_per_sample == 24 and block_align == 4 * channels)
        )
    elif audio_bytes[:4] == b"fLaC":
        block_types: set[int] = set()
        offset = 4
        while offset + 4 <= len(audio_bytes):
            block_header = audio_bytes[offset]
            block_type = block_header & ~FLAC_LAST_METADATA_BLOCK_FLAG
            block_size = int.from_bytes(audio_bytes[offset + 1 : offset + 4], "big")
            offset += 4 + block_size
            if (
                block_type in block_types
                or offset > min(len(audio_bytes), MAX_EVENT_LOOP_FLAC_METADATA_BYTES)
                or (
                    block_type == FLAC_VORBIS_COMMENT_BLOCK_TYPE
                    and block_size > MAX_EVENT_LOOP_VORBIS_COMMENT_BYTES
                )
            ):
                return False
            elif block_header & FLAC_LAST_METADATA_BLOCK_FLAG:
                return True
            else:
                block_types.add(block_type)
        return False
    else:
        return False


async def probe_upload_duration_s(
    audio_bytes: bytes, chunking: ResolvedAudioChunking
) -> float:
    """Seconds of audio in the upload, the value probe_audio_duration returns.

    A pipeline that opts in reads a WAV/FLAC header of bounded cost on the event loop, which costs less than a worker-thread hop; every other upload is probed on a worker thread.
    """
    if (
        chunking.probe_wav_flac_duration_on_event_loop
        and has_bounded_cost_wav_or_flac_header(audio_bytes)
    ):
        duration_s = speech_to_text.soundfile_duration(audio_bytes)
        if duration_s > 0:
            return duration_s
        else:
            return await asyncio.to_thread(speech_to_text.av_duration, audio_bytes)
    else:
        return await asyncio.to_thread(_probe_audio_duration, audio_bytes)


def register_transcriptions(app: FastAPI) -> None:
    if app.state.audio_chunking.probe_wav_flac_duration_on_event_loop:
        logger.info(
            "Transcription uploads read WAV/FLAC duration headers on the event loop"
        )
    else:
        pass

    @app.post(TRANSCRIPTIONS_ENDPOINT)
    async def create_transcription(
        request: Request,
        form: speech_to_text.SpeechToTextForm = Depends(
            speech_to_text.parse_speech_to_text_form
        ),
    ) -> Response:
        client: Client = app.state.client
        default_model: str = app.state.model_name
        caller_request_id = request.headers.get("X-Request-Id")
        if caller_request_id is None:
            request_id = f"transcription-{uuid.uuid4()}"
        elif CALLER_REQUEST_ID.fullmatch(caller_request_id) is None:
            raise HTTPException(
                status_code=400,
                detail="X-Request-Id must be 1 to 128 letters, digits, '.', '_' or '-'",
            )
        else:
            request_id = caller_request_id

        response_format = form.response_format.strip().lower()
        segment_timestamps = response_format in speech_to_text.SEGMENT_RESPONSE_FORMATS
        adapter = speech_to_text.resolve_speech_to_text_adapter(
            getattr(app.state, "architectures", None)
        )
        beam_width = form.beam_width or 1
        if segment_timestamps and not adapter.supports_segment_timestamps:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"response_format {response_format!r} "
                    "requires a segment-timestamp capability"
                ),
            )
        elif form.keyterms is not None and not adapter.supports_keyterms:
            raise HTTPException(
                status_code=400,
                detail="keyterms requires a model whose prompt takes hotwords",
            )
        elif beam_width > 1 and not adapter.supports_beam_search:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 requires a beam-search capability",
            )
        elif beam_width > MAX_BEAM_WIDTH:
            raise HTTPException(
                status_code=400,
                detail=f"beam_width must be at most {MAX_BEAM_WIDTH}, got {beam_width}",
            )
        elif form.return_word_timestamps and (
            (beam_width == 1 and not adapter.supports_word_timestamps)
            or response_format not in {"json", "verbose_json"}
        ):
            raise HTTPException(
                status_code=400,
                detail="return_word_timestamps requires beam_width > 1 and json or verbose_json",
            )
        elif beam_width > 1 and form.stream:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 returns final transcripts only; set stream=false",
            )
        elif beam_width > 1 and (form.temperature or 0.0) > 0.0:
            # note (zhumengzhiren): the request builder rejects this too, but only after the upload is decoded.
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 needs temperature 0; beam search is deterministic",
            )
        else:
            pass

        # TODO(Ratish): add the same pre-parser body limit used by voice uploads
        # once transcription upload limits are defined.
        audio_bytes = await speech_to_text.read_and_validate_speech_to_text_audio(
            form.file
        )

        chunking: ResolvedAudioChunking = app.state.audio_chunking

        if form.stream:
            speech_to_text.validate_speech_to_text_response_format(
                form.response_format,
                stream=True,
                endpoint_path=TRANSCRIPTIONS_ENDPOINT,
                response_formats=TRANSCRIPTION_RESPONSE_FORMATS,
            )
            duration_s = await probe_upload_duration_s(audio_bytes, chunking)
            if (
                chunking.allow_audio_chunking
                and duration_s > chunking.stream_clip_limit_s
            ):
                if (
                    chunking.max_total_audio_s is not None
                    and chunking.max_total_audio_s <= chunking.stream_clip_limit_s
                ):
                    recovery = "use a shorter audio file"
                else:
                    recovery = (
                        "use stream=false, which transcribes long audio in chunks"
                    )
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "stream=true does not support audio longer than "
                        f"{chunking.stream_clip_limit_s:g} seconds; {recovery}"
                    ),
                )
            else:
                pass
            language, replica_bindings = await resolve_transcription_language(
                request,
                app,
                form,
                plan=None,
                audio_bytes=audio_bytes,
                request_id=request_id,
            )
            gen_req = speech_to_text.build_speech_to_text_generate_request(
                audio_bytes=audio_bytes,
                filename=form.file.filename,
                content_type=form.file.content_type,
                model=form.model or default_model,
                language=language,
                prompt=form.prompt,
                temperature=form.temperature,
                keyterms=form.keyterms,
                repetition_penalty=form.repetition_penalty,
                max_new_tokens=form.max_new_tokens,
                transcript_mode=form.transcript_mode,
                stream=True,
            )
            gen_req.replica_bindings = replica_bindings
            return await speech_to_text.create_speech_to_text_streaming_response(
                request=request,
                client=client,
                gen_req=gen_req,
                request_id=request_id,
                audio_bytes=audio_bytes,
                architectures=getattr(app.state, "architectures", None),
                duration_s=duration_s,
                language=language,
                return_spec_tokens_details=form.return_spec_tokens_details,
                return_no_speech_prob=form.return_no_speech_prob,
                return_language_probability=form.return_language_probability,
            )
        else:
            pass

        duration_s = await probe_upload_duration_s(audio_bytes, chunking)
        admission: LongAudioAdmission = app.state.long_audio_admission
        admitted = False
        if needs_chunking(duration_s, chunking):
            if beam_width > 1:
                # Reject before the long-audio slot and the decode: a full slot would answer 503 to a request that can never succeed.
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "beam_width > 1 does not support audio long enough to be split into "
                        "chunks, because per-chunk N-best lists do not form an N-best for the file"
                    ),
                )
            else:
                pass
            try:
                # Check duration before decoding: a small compressed file can
                # hold hours of audio, and decoding that eats gigabytes.
                check_total_duration(duration_s, chunking)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            admission.acquire_or_reject()
            admitted = True
        else:
            pass
        try:
            plan: ChunkPlan | None = None
            if admitted:
                plan = await plan_admitted_upload(audio_bytes, chunking)
            else:
                pass
            if plan is None and admitted:
                admission.release()
                admitted = False
            else:
                pass
            response = await transcribe_planned_upload(
                request,
                app,
                form,
                plan=plan,
                audio_bytes=audio_bytes,
                duration_s=duration_s,
                request_id=request_id,
                segment_timestamps=segment_timestamps,
            )
            response.headers["X-Request-Id"] = request_id
            return response
        finally:
            if admitted:
                admission.release()
            else:
                pass


async def plan_admitted_upload(
    audio_bytes: bytes, chunking: ResolvedAudioChunking
) -> ChunkPlan | None:
    """Decode and split an admitted long upload; None when it fits one chunk."""
    # Note (Jeffro): Decode + split in a worker thread: decoding a long file
    # is pure CPU and would stall the event loop.
    plan = await asyncio.to_thread(plan_audio_chunks, audio_bytes, chunking)
    if plan is not None:
        try:
            # The probe admitted the decode on header metadata, which
            # can under-measure estimated containers; the plan knows
            # the decoded duration, so re-enforce the cap on truth.
            check_total_duration(plan.duration_s, chunking)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        pass
    return plan


async def resolve_transcription_language(
    request: Request,
    app: FastAPI,
    form: speech_to_text.SpeechToTextForm,
    *,
    plan: ChunkPlan | None,
    audio_bytes: bytes,
    request_id: str,
) -> tuple[str | None, dict[str, int] | None]:
    """The request's language, detected when unset, and the replicas its transcription shares with that detection."""
    adapter = speech_to_text.resolve_speech_to_text_adapter(
        getattr(app.state, "architectures", None)
    )
    if form.language or not adapter.supports_language_detection:
        return form.language, None
    elif plan is None:
        # note (zhumengzhiren): one replica takes both requests, so the transcription finds this audio in its encoder cache.
        replica_bindings = app.state.client.assign_replica_bindings(request_id)
        speech_bytes = audio_bytes
        content_type = form.file.content_type
    else:
        speech_spans = [span for span in plan.spans if span.has_speech]
        if not speech_spans:
            return None, None
        else:
            pass
        replica_bindings = None
        # note (zhumengzhiren): one detection on the first chunk with speech, as openai-whisper detects once on the opening window, keeps the chunks in one language.
        speech_bytes = await asyncio.to_thread(plan.encode, speech_spans[0])
        content_type = "audio/wav"
    detection_request = speech_to_text.build_language_detection_request(
        audio_bytes=speech_bytes,
        filename=form.file.filename,
        content_type=content_type,
        model=form.model or app.state.model_name,
    )
    detection_request.replica_bindings = replica_bindings
    result = await speech_to_text.complete_speech_to_text_request(
        request,
        app.state.client,
        detection_request,
        request_id=f"{request_id}-lang",
        error_log_message="Error detecting the language for request %s",
    )
    # An English-only checkpoint has no language tokens, so it detects none.
    return result.text.strip() or None, replica_bindings


async def transcribe_planned_upload(
    request: Request,
    app: FastAPI,
    form: speech_to_text.SpeechToTextForm,
    *,
    plan: ChunkPlan | None,
    audio_bytes: bytes,
    duration_s: float | None,
    request_id: str,
    segment_timestamps: bool,
) -> Response:
    """The non-stream path after planning: one request, or one per chunk."""
    client: Client = app.state.client
    default_model: str = app.state.model_name
    chunking: ResolvedAudioChunking = app.state.audio_chunking

    if (
        plan is not None
        and form.response_format.strip().lower()
        in speech_to_text.SEGMENT_RESPONSE_FORMATS
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"response_format {form.response_format.strip().lower()!r} "
                "does not support chunked transcription because chunk "
                "boundary timestamps are not model-derived"
            ),
        )
    else:
        pass
    language, replica_bindings = await resolve_transcription_language(
        request,
        app,
        form,
        plan=plan,
        audio_bytes=audio_bytes,
        request_id=request_id,
    )

    if plan is None:
        gen_req = speech_to_text.build_speech_to_text_generate_request(
            audio_bytes=audio_bytes,
            filename=form.file.filename,
            content_type=form.file.content_type,
            model=form.model or default_model,
            language=language,
            prompt=form.prompt,
            temperature=form.temperature,
            keyterms=form.keyterms,
            repetition_penalty=form.repetition_penalty,
            max_new_tokens=form.max_new_tokens,
            segment_timestamps=segment_timestamps,
            beam_width=form.beam_width,
            return_word_timestamps=form.return_word_timestamps,
            transcript_mode=form.transcript_mode,
            beam_search_diversity_rate=form.beam_search_diversity_rate,
            beam_search_diversity_mode=form.beam_search_diversity_mode,
            beam_search_length_penalty=form.beam_search_length_penalty,
            beam_search_early_stopping=form.beam_search_early_stopping,
        )
        gen_req.replica_bindings = replica_bindings
        result = await speech_to_text.complete_speech_to_text_request(
            request,
            client,
            gen_req,
            request_id=request_id,
            error_log_message="Error transcribing audio for request %s",
        )
        adapter = speech_to_text.resolve_speech_to_text_adapter(
            getattr(app.state, "architectures", None)
        )
        n_best = (
            None
            if result.n_best is None
            else [
                TranscriptionHypothesis(
                    text=adapter.postprocess_text(hypothesis.text),
                    cum_logprob=hypothesis.cum_logprob,
                    score=hypothesis.score,
                    finish_reason=hypothesis.finish_reason,
                    token_ids=list(hypothesis.token_ids),
                    token_logprobs=list(hypothesis.token_logprobs),
                    words=hypothesis.words,
                )
                for hypothesis in result.n_best
            ]
        )
        reported_language = adapter.reported_language(result.language or language)
        return speech_to_text.assemble_speech_to_text_response(
            text=result.text,
            response_format=form.response_format,
            endpoint_path=TRANSCRIPTIONS_ENDPOINT,
            task="transcribe",
            language=reported_language,
            audio_bytes=audio_bytes,
            architectures=getattr(app.state, "architectures", None),
            duration_s=duration_s,
            response_formats=TRANSCRIPTION_RESPONSE_FORMATS,
            finish_reason=result.finish_reason,
            sglext=build_sglext(
                form.return_spec_tokens_details,
                result.spec_tokens_details,
                n_best,
                no_speech_prob=(
                    result.no_speech_prob if form.return_no_speech_prob else None
                ),
                language_probability=(
                    result.language_probability
                    if form.return_language_probability
                    else None
                ),
                language=(
                    reported_language if form.return_language_probability else None
                ),
            ),
            applied_keyterms=None if form.keyterms is None else len(form.keyterms),
            words=result.words,
        )
    else:
        pass

    try:
        adapter = speech_to_text.resolve_speech_to_text_adapter(
            getattr(app.state, "architectures", None)
        )
        chunked_result = await await_transcription_with_disconnect_abort(
            request,
            transcribe_audio_chunks(
                client,
                plan,
                request_id=request_id,
                model=form.model or default_model,
                filename=form.file.filename,
                language=language,
                prompt=form.prompt,
                temperature=form.temperature,
                repetition_penalty=form.repetition_penalty,
                max_new_tokens=form.max_new_tokens,
                max_concurrent=chunking.max_concurrent_chunks,
                condition_on_previous_text=chunking.condition_on_previous_text,
                adapter=adapter,
                transcript_mode=form.transcript_mode,
                return_word_timestamps=form.return_word_timestamps,
            ),
        )
    except ClientError as exc:
        raise HTTPException(
            status_code=generation_error_status_code(exc), detail=str(exc)
        ) from exc
    except (HTTPException, asyncio.CancelledError):
        raise
    except Exception as exc:
        status_code = generation_error_status_code(exc)
        if status_code == 500:
            logger.exception("Error transcribing audio for request %s", request_id)
        else:
            pass
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    selected_chunk_probabilities: list[TranscriptionChunkProbabilities] = []
    if form.return_no_speech_prob or form.return_language_probability:
        for chunk_entry in chunked_result.chunk_probabilities:
            selected_no_speech_prob = (
                chunk_entry.no_speech_prob if form.return_no_speech_prob else None
            )
            selected_language_probability = (
                chunk_entry.language_probability
                if form.return_language_probability
                else None
            )
            if (
                selected_no_speech_prob is not None
                or selected_language_probability is not None
            ):
                selected_chunk_probabilities.append(
                    TranscriptionChunkProbabilities(
                        start=chunk_entry.start,
                        end=chunk_entry.end,
                        no_speech_prob=selected_no_speech_prob,
                        language_probability=selected_language_probability,
                    )
                )
            else:
                pass
    else:
        pass
    text = join_transcript_parts(chunked_result.texts)
    reported_language = adapter.reported_language(language)
    return assemble_chunked_response(
        text=text,
        response_format=form.response_format,
        language=reported_language,
        plan=plan,
        chunk_texts=chunked_result.texts,
        architectures=getattr(app.state, "architectures", None),
        finish_reason=chunked_result.finish_reason,
        words=chunked_result.words,
        sglext=build_sglext(
            form.return_spec_tokens_details,
            chunked_result.spec_tokens_details,
            language=(reported_language if form.return_language_probability else None),
            chunk_probabilities=selected_chunk_probabilities or None,
        ),
    )


def chunked_finish_reason(reasons: list[str | None]) -> str | None:
    """A chunked upload is truncated when any kept chunk stops on length."""
    if any(reason == "length" for reason in reasons):
        return "length"
    else:
        return None


def assemble_chunked_response(
    *,
    text: str,
    response_format: str,
    language: str | None,
    plan: ChunkPlan,
    chunk_texts: list[str],
    architectures: list[str] | None,
    finish_reason: str | None = None,
    words: list[TranscriptWord] | None = None,
    sglext: SglExt | None = None,
) -> Response:
    """Chunk-aware sibling of speech_to_text.assemble_speech_to_text_response.

    The shared assembler probes the upload for a duration and builds one
    verbose segment for the whole file; here the plan already knows the exact
    duration and where each chunk sits, so verbose_json gets one segment per
    chunk with real timestamps.
    """
    normalized_response_format = speech_to_text.validate_speech_to_text_response_format(
        response_format,
        stream=False,
        endpoint_path=TRANSCRIPTIONS_ENDPOINT,
    )
    adapter = speech_to_text.resolve_speech_to_text_adapter(architectures)
    headers = speech_to_text.truncation_headers(finish_reason)
    visible_finish_reason = speech_to_text.reported_truncation(finish_reason)
    text = adapter.postprocess_text(text)
    if normalized_response_format == "text":
        return PlainTextResponse(text, headers=headers)
    else:
        pass

    duration_s = plan.duration_s
    usage = (
        TranscriptionUsage(seconds=math.ceil(duration_s)) if duration_s > 0 else None
    )
    if normalized_response_format == "verbose_json":
        response = adapter.build_verbose_response_from_chunks(
            text=text,
            chunks=[
                (span.start_s, span.end_s, chunk_text)
                for span, chunk_text in zip(plan.spans, chunk_texts)
            ],
            language=language,
            audio_duration_s=duration_s,
        )
        response.task = "transcribe"
        response.usage = usage
        response.finish_reason = visible_finish_reason
        response.sglext = sglext
        response.words = words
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
            words=words,
        ).model_dump(exclude_none=True),
        headers=headers,
    )


def build_chunk_generate_request(
    chunk_bytes: bytes,
    *,
    model: str,
    filename: str | None,
    language: str | None,
    prompt: str | None,
    temperature: float | None,
    repetition_penalty: float | None,
    max_new_tokens: int | None,
    transcript_mode: str | None = None,
    return_word_timestamps: bool = False,
    stream: bool = False,
) -> GenerateRequest:
    return build_transcription_generate_request(
        audio_bytes=chunk_bytes,
        filename=filename,
        # Chunks are re-encoded WAV no matter what the upload was.
        # (Nothing downstream reads this field; just kept it anyway.)
        content_type="audio/wav",
        model=model,
        language=language,
        prompt=prompt,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        transcript_mode=transcript_mode,
        return_word_timestamps=return_word_timestamps,
        stream=stream,
    )


def chunked_probabilities(
    spans: list[ChunkSpan],
    chunk_results: list[ChunkDecodeResult],
) -> list[TranscriptionChunkProbabilities]:
    """Collect per-chunk start-of-transcript probabilities for every scored chunk."""
    probabilities: list[TranscriptionChunkProbabilities] = []
    for span, chunk_result in zip(spans, chunk_results, strict=True):
        if (
            chunk_result.no_speech_prob is None
            and chunk_result.language_probability is None
        ):
            continue
        else:
            pass
        probabilities.append(
            TranscriptionChunkProbabilities(
                start=round(span.start_s, 2),
                end=round(span.end_s, 2),
                no_speech_prob=chunk_result.no_speech_prob,
                language_probability=chunk_result.language_probability,
            )
        )
    return probabilities


async def transcribe_audio_chunks(
    client: Client,
    plan: ChunkPlan,
    *,
    request_id: str,
    model: str,
    filename: str | None,
    language: str | None,
    prompt: str | None,
    temperature: float | None,
    repetition_penalty: float | None,
    max_new_tokens: int | None,
    max_concurrent: int,
    condition_on_previous_text: bool,
    adapter: TranscriptionAdapter,
    transcript_mode: str | None = None,
    return_word_timestamps: bool = False,
) -> ChunkedTranscriptionResult:
    """Transcribe the chunks of a plan and aggregate their texts and metadata.

    finish_reason is length when any kept chunk stopped on the token budget,
    spec_tokens_details sums the kept chunks' speculative decoding statistics,
    and chunk_probabilities keeps every scored chunk's probabilities. A retried
    chunk keeps the retry's reason, statistics, and probabilities.

    Independent chunks run up to max_concurrent at once and return in span
    order. When previous-text conditioning is enabled, capable adapters instead
    run speech chunks in order and may retry once without context, while
    separate transcription requests remain concurrent.

    Any chunk failing fails the whole request. The error names the chunk and
    its time range to make sure the failure is diagnosable.
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    in_flight: set[str] = set()

    async def run_chunk(
        span: ChunkSpan,
        *,
        chunk_prompt: str | None,
        retry: bool = False,
    ) -> ChunkDecodeResult:
        if not span.has_speech:
            return ChunkDecodeResult(text="")
        else:
            pass
        async with semaphore:
            # Encode inside the semaphore so at most max_concurrent chunk
            # WAVs exist at a time.
            chunk_bytes = await asyncio.to_thread(plan.encode, span)
            gen_req = build_chunk_generate_request(
                chunk_bytes,
                model=model,
                filename=filename,
                language=language,
                prompt=chunk_prompt,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
                transcript_mode=transcript_mode,
                return_word_timestamps=return_word_timestamps,
            )
            retry_suffix = "-retry" if retry else ""
            chunk_request_id = f"{request_id}-chunk-{span.index}{retry_suffix}"
            in_flight.add(chunk_request_id)
            # in_flight lists engine requests that may still be running.
            # Cancelling our local task does NOT stop the engine -- the
            # request keeps computing over there. So an id is removed only
            # when the engine side truly ended (result returned, or the
            # request itself errored); a cancelled chunk stays listed, and
            # the cleanup below aborts it by id.
            try:
                result = await client.completion(gen_req, request_id=chunk_request_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                in_flight.discard(chunk_request_id)
                raise ClientError(
                    f"transcription failed for chunk {span.index} "
                    f"({span.start_s:.1f}s-{span.end_s:.1f}s): {exc}"
                ) from exc
            in_flight.discard(chunk_request_id)
            return ChunkDecodeResult(
                text=result.text,
                finish_reason=result.finish_reason,
                spec_tokens_details=result.spec_tokens_details,
                no_speech_prob=result.no_speech_prob,
                language_probability=result.language_probability,
                words=result.words,
            )

    tasks: list[asyncio.Task[ChunkDecodeResult]] = []
    try:
        if condition_on_previous_text and adapter.requires_ordered_chunk_decoding:
            chunk_results: list[ChunkDecodeResult] = []
            previous_text: str | None = None
            is_first_decoded_chunk = True
            for span in plan.spans:
                if not span.has_speech:
                    chunk_results.append(ChunkDecodeResult(text=""))
                    continue
                else:
                    pass
                chunk_prompt = adapter.chunk_prompt(
                    caller_prompt=prompt,
                    previous_text=previous_text,
                    is_first_decoded_chunk=is_first_decoded_chunk,
                )
                chunk_result = await run_chunk(span, chunk_prompt=chunk_prompt)
                should_retry = await asyncio.to_thread(
                    adapter.should_retry_chunk_without_context,
                    chunk_result.text,
                )
                if should_retry:
                    chunk_result = await run_chunk(
                        span,
                        chunk_prompt=None,
                        retry=True,
                    )
                else:
                    pass
                chunk_results.append(chunk_result)
                previous_text = chunk_result.text
                is_first_decoded_chunk = False
        else:
            tasks = [
                asyncio.create_task(run_chunk(span, chunk_prompt=prompt))
                for span in plan.spans
            ]
            chunk_results = list(await asyncio.gather(*tasks))
        aggregated_words = [
            {
                "word": word["word"],
                "start": word["start"] + span.start_s,
                "end": word["end"] + span.start_s,
            }
            for span, chunk_result in zip(plan.spans, chunk_results, strict=True)
            for word in chunk_result.words or []
        ]
        return ChunkedTranscriptionResult(
            texts=[chunk_result.text for chunk_result in chunk_results],
            finish_reason=chunked_finish_reason(
                [chunk_result.finish_reason for chunk_result in chunk_results]
            ),
            spec_tokens_details=chunked_spec_tokens_details(
                [chunk_result.spec_tokens_details for chunk_result in chunk_results]
            ),
            chunk_probabilities=chunked_probabilities(plan.spans, chunk_results),
            words=aggregated_words or None,
        )
    except BaseException:
        # One chunk failed (or we were cancelled by a client disconnect).
        # in_flight holds every chunk whose engine request has not finished,
        # including chunks whose local task got cancelled above us.
        pending_engine_requests = sorted(in_flight)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Cancelling the local task does not stop the engine; abort by id.
        for chunk_request_id in pending_engine_requests:
            try:
                await client.abort(chunk_request_id)
            except Exception:
                logger.warning("Failed to abort chunk request %s", chunk_request_id)
        raise


async def await_transcription_with_disconnect_abort(
    request: Request,
    work: Awaitable[ChunkedTranscriptionResult],
) -> ChunkedTranscriptionResult:
    """Run chunked transcription while watching for client disconnect.

    The non-stream handler has no response-owned disconnect watcher, so
    without this a disconnected client would leave every chunk running to
    completion. Cancelling the work task triggers its own cleanup path,
    which aborts the in-flight engine requests.
    """
    work_task = asyncio.create_task(work)
    disconnect_task = asyncio.create_task(_wait_for_request_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {work_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if work_task in done:  # transcription completed first
            return work_task.result()
        else:
            pass
        raise asyncio.CancelledError
    finally:
        # Clean up both tasks on every exit, otherwise the work task keeps
        # running and nobody aborts its engine requests.
        if not work_task.done():
            await _cancel_task_bounded(work_task)
        else:
            pass
        if not disconnect_task.done():
            await _cancel_task_bounded(disconnect_task)
        else:
            pass
