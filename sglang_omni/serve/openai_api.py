# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible API server for sglang-omni.

Provides the following endpoints:
- POST /v1/chat/completions  — Text (+ audio) chat completions
- POST /v1/audio/speech      — Text-to-speech synthesis
- POST /v1/audio/translations — Translate audio speech to English
- POST /v1/audio/speech/batch — Batch text-to-speech synthesis
- WS   /v1/audio/speech/stream — Stateful TTS WebSocket streaming
- POST /v1/audio/transcriptions — Speech-to-text transcription
- GET  /v1/audio/voices      — List preset and uploaded TTS voices
- POST /v1/audio/voices      — Upload a persistent TTS reference voice
- DELETE /v1/audio/voices/{name} — Delete an uploaded TTS voice
- GET  /v1/models            — List available models
- GET  /v1/fs/list           — Browse filesystem directories
- GET  /v1/fs/file           — Download a file
- GET  /health               — Health check
- WS   /v1/realtime          — OpenAI-compatible Realtime API (when enabled)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from collections.abc import Mapping
from contextlib import aclosing, suppress
from dataclasses import asdict, replace
from enum import Enum
from typing import AsyncGenerator, AsyncIterator, Literal
from urllib.parse import quote

import anyio
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.types import ASGIApp
from starlette.types import Message as ASGIMessage
from starlette.types import Receive, Scope, Send

from sglang_omni import __version__
from sglang_omni.client import (
    Client,
    ClientError,
    CompletionResult,
    GenerateChunk,
    GenerateRequest,
    Message,
    SamplingParams,
    SpeechResult,
)
from sglang_omni.client.types import (
    UNKNOWN_FINISH_REASON,
    UMMCompletionResult,
    UMMCompletionStreamChunk,
    UMMGenerateChunk,
)
from sglang_omni.config import (
    CustomVoiceConfig,
    RealtimeTranscriptionConfig,
    ResolvedAudioChunking,
)
from sglang_omni.config.schema import MAX_SPEECH_INPUT_CHARS
from sglang_omni.http.admin_auth import (
    make_admin_auth_dependency,
    resolve_admin_api_key,
)
from sglang_omni.http.favicon import register_favicon
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_FLUSH_CACHE,
    AdminErrorResponse,
    AdminResponse,
    AdminTimeoutError,
)
from sglang_omni.proto.session import SessionLimits
from sglang_omni.scheduling.types import SpecTokensDetailsDict
from sglang_omni.serve.audio_metrics import AudioMetrics
from sglang_omni.serve.diarizations import register_diarizations
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.serve.protocol import (
    DEFAULT_TTS_BATCH_MAX_ITEMS,
    AdminRequestBase,
    ChatCompletionAudio,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChoice,
    ChatCompletionStreamDelta,
    ChatCompletionStreamResponse,
    ContinueGenerationRequest,
    CreateSpeechBatchRequest,
    DestroyWeightsUpdateGroupRequest,
    GenerateAudio,
    GenerateFinishReason,
    GenerateMetaInfo,
    GenerateResponse,
    ImageGenerationParams,
    InitWeightsUpdateGroupRequest,
    ModelCard,
    ModelList,
    PauseGenerationRequest,
    RolloutGenerateRequest,
    RolloutSamplingParams,
    SpeechBatchResponse,
    SpeechStreamOutcome,
    UpdateWeightFromDiskRequest,
    UpdateWeightsFromDistributedRequest,
    UsageResponse,
    VoiceListResponse,
    WeightsCheckerRequest,
    build_sglext,
)
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.schema import CapabilityResponse
from sglang_omni.serve.session_wire import register_session_wire
from sglang_omni.serve.speech_errors import (
    SpeechAPIError,
    bad_request,
    openai_error_payload,
    speech_error_response,
    speech_generation_error,
)
from sglang_omni.serve.speech_limits import (
    MAX_SPEECH_STREAM_OUTCOMES,
    MAX_VOICE_UPLOAD_BODY_BYTES,
    MAX_VOICE_UPLOAD_BYTES,
)
from sglang_omni.serve.speech_metrics import SpeechMetricsMiddleware
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.serve.speech_stream_outcomes import SpeechStreamOutcomes
from sglang_omni.serve.speech_streaming import (
    SpeechAudioStream,
    create_speech_sse_response,
    create_streaming_wav_header,
)
from sglang_omni.serve.speech_to_text import complete_unless_disconnected
from sglang_omni.serve.speech_voices import SpeakerSampleStore
from sglang_omni.serve.speech_ws import SpeechWebSocketSession
from sglang_omni.serve.streaming import STREAM_DONE_SENTINEL
from sglang_omni.serve.streaming import (
    ClosableStreamingResponse as _ClosableStreamingResponse,
)
from sglang_omni.serve.streaming import (
    close_async_iterator_if_supported as _close_async_iterator_if_supported,
)
from sglang_omni.serve.transcriptions import LongAudioAdmission, register_transcriptions
from sglang_omni.serve.translations import register_translations

logger = logging.getLogger(__name__)
HTTP_DISCONNECT_POLL_INTERVAL_S = 0.05
HTTP_DISCONNECT_CANCEL_TIMEOUT_S = 0.1


class ServerStatus(Enum):
    """Readiness the launcher holds at STARTING until its warmup requests complete."""

    STARTING = "starting"
    UP = "up"


class RequestBodyTooLarge(Exception):
    pass


class VoiceUploadBodyLimitMiddleware:
    """Reject oversized voice uploads before Starlette parses multipart bodies."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if not is_voice_upload_scope(scope):
            await self.app(scope, receive, send)
            return
        else:
            pass

        request_content_length = content_length(scope)
        if (
            request_content_length is not None
            and request_content_length > self.max_bytes
        ):
            await send_voice_upload_too_large(send, self.max_bytes)
            return
        else:
            pass

        received_bytes = 0

        async def limited_receive() -> ASGIMessage:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_bytes:
                    raise RequestBodyTooLarge
                else:
                    pass
            else:
                pass
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            await send_voice_upload_too_large(send, self.max_bytes)


def create_app(
    client: Client,
    *,
    model_name: str | None = None,
    supports_image_api: bool = False,
    image_decode_mode: Literal["normal", "decoder-turbo"] = "normal",
    image_decode_steps: int = 50,
    requires_uploaded_voice_for_named_voice: bool = False,
    supports_uploaded_voice_references: bool = True,
    custom_voice_config: CustomVoiceConfig | None = None,
    supports_audio_translation: bool = False,
    required_speech_reference_count: int | None = None,
    speaker_embedding_size: int | None = None,
    speech_reference_text_required: bool = False,
    speech_reference_text_excludes_instructions: bool = False,
    speech_request_validator_cls: type[SpeechRequestValidator] | None = None,
    additional_speech_languages: frozenset[str] = frozenset(),
    max_speech_input_chars: int | None = MAX_SPEECH_INPUT_CHARS,
    supported_speech_fields: frozenset[str] | None = None,
    enable_realtime: bool = False,
    realtime_deployment: RealtimeDeployment | None = None,
    supports_realtime_audio_output: bool = False,
    realtime_transcription: RealtimeTranscriptionConfig | None = None,
    allowed_local_media_path: str | None = None,
    allowed_media_domains: list[str] | None = None,
    admin_api_key: str | None = None,
    tts_batch_max_items: int = DEFAULT_TTS_BATCH_MAX_ITEMS,
    enable_speech_sse_named_events: bool = False,
    architectures: list[str] | None = None,
    audio_chunking: ResolvedAudioChunking | None = None,
    interleaved_output: bool = False,
    audio_metrics: AudioMetrics | None = None,
    supports_beam_search: bool = False,
    supports_chat_logprobs: bool = False,
    audio_input_error: str | None = None,
) -> FastAPI:
    """Create a FastAPI application with OpenAI-compatible endpoints.

    Args:
        client: Client instance connected to the pipeline coordinator.
        model_name: Default model name to report in responses and /v1/models.
        supports_image_api: Mount image generation and editing routes for this pipeline.
        image_decode_mode: Decoder factory mode used to validate omitted request modes.
        image_decode_steps: Decoder factory step count used for omitted request steps.
        requires_uploaded_voice_for_named_voice: Whether non-default TTS voice
            names must resolve to uploaded voices before reaching the model.
        supports_uploaded_voice_references: Whether uploaded voice names can be
            lowered into backend reference-audio requests.
        custom_voice_config: Checkpoint speaker names and task type for CustomVoice.
            When present, reference inputs and uploaded-voice resolution are disabled.
        supports_audio_translation: Whether the configured pipeline supports
            /v1/audio/translations.
        supports_beam_search: Whether the configured pipeline decodes
            beam_width > 1 on /v1/chat/completions and /generate.
        supports_chat_logprobs: Whether the configured pipeline returns
            requested token logprobs on /v1/chat/completions.
        audio_input_error: Clear error returned when the configured pipeline
            cannot accept audio input, or None when it can.
        required_speech_reference_count: Exact reference count required before
            dispatching a speech request to the backend.
        speaker_embedding_size: Number of values a precomputed speaker
            embedding carries for Base cloning. None rejects requests carrying
            speaker_embedding.
        speech_reference_text_required: Whether each speech reference requires
            a transcript.
        speech_reference_text_excludes_instructions: Whether a reference
            transcript and style instructions are mutually exclusive.
        speech_request_validator_cls: Model-specific speech validation and encoding policy.
        additional_speech_languages: Pipeline-specific accepted languages.
        max_speech_input_chars: Maximum accepted input characters, or None
            to defer length validation to model-specific context checks.
        supported_speech_fields: Speech request fields the pipeline accepts;
            other and unknown fields are refused before parsing. None accepts
            every protocol field and ignores unknown ones.
        enable_realtime: If True, mount the WebSocket /v1/realtime
            endpoint (OpenAI Realtime API) and the Session protocol on
            /v1/session.
        supports_realtime_audio_output: Whether the mounted realtime endpoint
            can request streamed audio from the configured pipeline.
        realtime_transcription: Pipeline-owned live-ASR strategy declaration.
        allowed_local_media_path: Directory that local media references in TTS
            requests must resolve inside. file:// references are disabled
            when omitted; bare local paths remain allowed by default but are
            also restricted to this directory once it is configured.
        allowed_media_domains: Domains allowed for remote TTS reference audio.
        admin_api_key: Optional API key for admin-control endpoints.
        tts_batch_max_items: Maximum items accepted by
            /v1/audio/speech/batch.
        enable_speech_sse_named_events: Add event names to speech SSE frames
            and report stream failures as speech.audio.error.
        audio_chunking: Long-audio chunking policy for /v1/audio/transcriptions,
            declared by the pipeline config. None keeps chunking off.
        interleaved_output: Whether results are ordered interleaved (UMM)
            segments, which /generate streams. Other pipelines refuse
            stream=true on /generate.

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(title="sglang-omni", version=__version__)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        VoiceUploadBodyLimitMiddleware,
        max_bytes=MAX_VOICE_UPLOAD_BODY_BYTES,
    )
    if audio_metrics is not None:
        app.add_middleware(SpeechMetricsMiddleware, metrics=audio_metrics)
    else:
        pass

    # Store references in app state for access from route handlers
    app.state.client = client
    app.state.server_status = ServerStatus.UP
    app.state.model_name = model_name or "sglang-omni"
    app.state.architectures = [a for a in (architectures or []) if a]
    app.state.supports_audio_translation = supports_audio_translation
    app.state.supports_beam_search = supports_beam_search
    app.state.supports_chat_logprobs = supports_chat_logprobs
    app.state.audio_input_error = audio_input_error
    app.state.audio_chunking = audio_chunking or ResolvedAudioChunking.disabled()
    app.state.interleaved_output = interleaved_output
    app.state.long_audio_admission = LongAudioAdmission(
        app.state.audio_chunking.max_concurrent_long_audio_requests
    )
    app.state.realtime_deployment = realtime_deployment
    app.state.realtime_enabled = enable_realtime or realtime_deployment is not None
    app.state.supports_realtime_audio_output = supports_realtime_audio_output
    app.state.realtime_transcription = realtime_transcription
    app.state.speaker_sample_store = SpeakerSampleStore()
    app.state.speech_stream_outcomes = SpeechStreamOutcomes(
        max_entries=MAX_SPEECH_STREAM_OUTCOMES
    )
    app.state.enable_speech_sse_named_events = enable_speech_sse_named_events
    app.state.speech_service = (speech_request_validator_cls or SpeechRequestValidator)(
        default_model=app.state.model_name,
        custom_voice_config=custom_voice_config,
        requires_uploaded_voice_for_named_voice=(
            requires_uploaded_voice_for_named_voice
        ),
        supports_uploaded_voice_references=supports_uploaded_voice_references,
        required_speech_reference_count=required_speech_reference_count,
        speaker_embedding_size=speaker_embedding_size,
        speech_reference_text_required=speech_reference_text_required,
        speech_reference_text_excludes_instructions=(
            speech_reference_text_excludes_instructions
        ),
        additional_speech_languages=additional_speech_languages,
        max_speech_input_chars=max_speech_input_chars,
        supported_speech_fields=supported_speech_fields,
        allowed_local_media_path=allowed_local_media_path,
        allowed_media_domains=allowed_media_domains,
        voice_store=app.state.speaker_sample_store,
        tts_batch_max_items=tts_batch_max_items,
    )

    resolved_key = resolve_admin_api_key(admin_api_key)

    # Register all routes
    register_favicon(app)
    register_health(app)
    register_models(app)
    register_admin(app, resolved_key)
    register_chat_completions(app)
    if supports_image_api:
        register_images(app, image_decode_mode, image_decode_steps)
    else:
        pass
    register_voices(app)
    register_generate(app)
    register_speech(app)
    register_speech_batch(app)
    register_speech_ws(app)
    register_transcriptions(app)
    register_diarizations(app)
    register_translations(app)
    if enable_realtime or realtime_deployment is not None:
        register_realtime(app)
        register_session_wire(
            app,
            limits=(
                realtime_deployment.session_limits
                if realtime_deployment is not None
                else SessionLimits()
            ),
            readiness_denial=lambda: session_readiness_denial(app),
        )
    else:
        pass

    return app


def register_images(
    app: FastAPI,
    decode_mode: Literal["normal", "decoder-turbo"],
    decoder_steps: int,
) -> None:
    """Register native image-generation and single-image-edit routes."""
    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
        ImageGenerationsRequest,
        ImageResponse,
        ImageResponseData,
        ImageUsage,
    )

    def build_image_request(
        request: ImageGenerationsRequest, source: str | None = None
    ) -> GenerateRequest:
        """Translate diffusion sampling names without changing model defaults."""
        supplied = request.model_dump(exclude_unset=True, exclude_none=True)
        controls = ImageGenerationParams.model_fields.keys() - {
            "image_h",
            "image_w",
        }
        common_fields = {
            "prompt",
            "model",
            "n",
            "response_format",
            "output_format",
            "size",
            "width",
            "height",
            "num_inference_steps",
            "guidance_scale",
            "seed",
            "user",
        }
        unsupported = supplied.keys() - common_fields - controls
        if unsupported:
            raise ValueError(
                f"Unsupported image parameters: {', '.join(sorted(unsupported))}"
            )
        else:
            pass
        if request.n != 1:
            raise ValueError("This image pipeline supports n=1")
        else:
            pass
        if request.response_format not in (None, "url", "b64_json"):
            raise ValueError("response_format must be url or b64_json")
        else:
            pass
        if request.output_format not in (None, "png"):
            raise ValueError("This image pipeline supports PNG output")
        else:
            pass
        if isinstance(request.seed, list):
            raise ValueError("This image pipeline requires a single integer seed")
        else:
            pass

        options = {key: value for key, value in supplied.items() if key in controls}
        for native, target in (
            ("num_inference_steps", "decoder_steps"),
            ("guidance_scale", "cfg_scale"),
        ):
            if native in supplied:
                if target in options and options[target] != supplied[native]:
                    raise ValueError(f"{native} and {target} disagree")
                else:
                    pass
                options[target] = supplied[native]
            else:
                pass

        dimensions = {"size", "width", "height"} & supplied.keys()
        if source is not None:
            if not request.prompt.strip():
                raise ValueError("Image editing requires a non-empty instruction")
            else:
                pass
            if dimensions:
                raise ValueError(
                    "Edit output follows the source grid; omit size, width and height"
                )
            else:
                pass
        else:
            if (request.width is None) != (request.height is None):
                raise ValueError("width and height must be provided together")
            else:
                pass
            size = supplied.get("size")
            if size is not None:
                width, height = (int(value) for value in size.split("x"))
                if request.width is not None and (width, height) != (
                    request.width,
                    request.height,
                ):
                    raise ValueError("size and width/height disagree")
                else:
                    pass
            else:
                width = request.width if request.width is not None else 1024
                height = request.height if request.height is not None else 1024
            options.update(image_w=width, image_h=height)

        params = ImageGenerationParams.model_validate(
            {
                "decode_mode": decode_mode,
                "decoder_steps": (
                    8
                    if options.get("decode_mode") == "decoder-turbo"
                    else decoder_steps
                ),
                **options,
            }
        )
        if source is not None and params.mode == "thinking":
            raise ValueError("Thinking mode only supports text-to-image generation")
        else:
            pass
        return GenerateRequest(
            model=request.model,
            messages=[Message(role="user", content=request.prompt)],
            output_modalities=["image"],
            stream=False,
            sampling=SamplingParams(seed=request.seed),
            metadata={
                "image_generation": params.model_dump(
                    include=set(options), exclude_none=True
                ),
                **({"images": [source]} if source is not None else {}),
            },
        )

    async def generate(
        request: ImageGenerationsRequest,
        http_request: Request,
        source: str | None = None,
    ) -> ImageResponse:
        try:
            generation = build_image_request(request, source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        request_id = str(uuid.uuid4())
        try:
            result = await complete_unless_disconnected(
                http_request,
                app.state.client,
                app.state.client.completion(generation, request_id=request_id),
                request_id=request_id,
            )
        except Exception as exc:
            status_code = generation_error_status_code(exc)
            if status_code == 500:
                logger.exception(f"Error generating image for request {request_id}")
            else:
                pass
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        if result.image is None:
            raise HTTPException(status_code=500, detail="Pipeline returned no image")
        else:
            pass
        if request.response_format == "b64_json":
            image = ImageResponseData(b64_json=result.image)
        else:
            image = ImageResponseData(url=f"data:image/png;base64,{result.image}")
        if result.usage is None:
            usage = None
        else:
            # Thinking mode counts both passes as completion tokens.
            usage = ImageUsage(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
                reasoning_tokens=None,
            )
        return ImageResponse(id=request_id, data=[image], usage=usage)

    async def generations(
        request: ImageGenerationsRequest, http_request: Request
    ) -> ImageResponse:
        return await generate(request, http_request)

    # The diffusion protocol is an optional dependency imported in this
    # function. Resolve the local model type before FastAPI builds the route;
    # postponed annotations cannot resolve function-local names themselves.
    generations.__annotations__["request"] = ImageGenerationsRequest
    app.post("/v1/images/generations", response_model=ImageResponse)(generations)

    edit_schema = ImageGenerationsRequest.model_json_schema()
    edit_schema["properties"].update(
        image={"type": "string", "format": "binary"},
        url={"type": "string", "description": "Alternative to an image upload"},
    )
    edit_schema["properties"].pop("size")
    edit_schema["properties"].pop("width")
    edit_schema["properties"].pop("height")

    @app.post(
        "/v1/images/edits",
        response_model=ImageResponse,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"multipart/form-data": {"schema": edit_schema}},
            }
        },
    )
    async def edits(http_request: Request) -> ImageResponse:
        async with http_request.form() as form:
            sources = [
                value
                for key, value in form.multi_items()
                if key in ("image", "image[]", "url", "url[]")
            ]
            if len(sources) != 1:
                raise HTTPException(
                    status_code=400, detail="Edit requires exactly one source image"
                )
            else:
                pass
            fields = {
                key: value
                for key, value in form.items()
                if key not in ("image", "image[]", "url", "url[]")
            }
            try:
                params = ImageGenerationsRequest.model_validate(fields)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            source = sources[0]
            if isinstance(source, StarletteUploadFile):
                encoded = base64.b64encode(await source.read()).decode("ascii")
                source = f"data:{source.content_type or 'image/png'};base64,{encoded}"
            else:
                pass
        return await generate(params, http_request, source)


def register_voices(app: FastAPI) -> None:
    @app.get("/v1/audio/voices")
    async def list_voices(names_only: bool = False) -> JSONResponse:
        voice_store: SpeakerSampleStore = app.state.speaker_sample_store
        if names_only:
            return JSONResponse(
                content={"uploaded_voice_names": voice_store.uploaded_voice_names()}
            )
        else:
            pass
        voice_list = voice_store.list_response()
        custom_voice_config = app.state.speech_service.custom_voice_config
        if custom_voice_config is not None:
            voices = {name.casefold(): name for name in custom_voice_config.speakers}
            voices["default"] = "default"
            voice_list["voices"] = sorted(voices.values(), key=str.casefold)
        else:
            pass
        response = VoiceListResponse.model_validate(voice_list)
        return JSONResponse(content=response.model_dump(exclude_none=True))

    @app.post("/v1/audio/voices")
    async def upload_voice(
        audio_sample: UploadFile = File(...),
        consent: str = Form(...),
        name: str = Form(...),
        ref_text: str | None = Form(default=None),
        speaker_description: str | None = Form(default=None),
    ) -> JSONResponse:
        voice_store: SpeakerSampleStore = app.state.speaker_sample_store
        try:
            audio_bytes = await read_voice_upload(audio_sample)
            # note (Richard Wang): decoding and saving run off the event loop,
            # so one upload never stalls the server's other routes.
            response = await asyncio.to_thread(
                voice_store.upload,
                name=name,
                consent=consent,
                audio_bytes=audio_bytes,
                filename=audio_sample.filename,
                content_type=audio_sample.content_type,
                ref_text=ref_text,
                speaker_description=speaker_description,
            )
        except SpeechAPIError as exc:
            return speech_error_response(exc)
        return JSONResponse(content=response)

    @app.delete("/v1/audio/voices/{name}")
    async def delete_voice(name: str) -> JSONResponse:
        voice_store: SpeakerSampleStore = app.state.speaker_sample_store
        try:
            deleted = voice_store.delete(name)
        except SpeechAPIError as exc:
            return speech_error_response(exc)
        if not deleted:
            return JSONResponse(
                status_code=404,
                content={"success": False, "error": f"Voice '{name}' not found"},
            )
        else:
            pass
        return JSONResponse(
            content={
                "success": True,
                "message": f"Voice '{name}' deleted successfully",
            }
        )


async def read_voice_upload(audio_sample: UploadFile) -> bytes:
    audio_bytes = await audio_sample.read(MAX_VOICE_UPLOAD_BYTES + 1)
    if len(audio_bytes) > MAX_VOICE_UPLOAD_BYTES:
        raise bad_request(
            f"audio_sample must be at most {MAX_VOICE_UPLOAD_BYTES} bytes",
            param="audio_sample",
        )
    else:
        pass
    return audio_bytes


def is_voice_upload_scope(scope: Scope) -> bool:
    return (
        scope.get("type") == "http"
        and scope.get("method") == "POST"
        and scope.get("path") == "/v1/audio/voices"
    )


def content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", ()):
        if name.lower() != b"content-length":
            continue
        else:
            pass
        try:
            return int(value.decode("ascii"))
        except ValueError:
            return None
    return None


async def send_voice_upload_too_large(
    send: Send,
    max_bytes: int,
) -> None:
    body = json.dumps(
        openai_error_payload(
            f"request body must be at most {max_bytes} bytes",
            error_type="RequestTooLargeError",
            param="audio_sample",
            code=413,
        )
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def register_health(app: FastAPI) -> None:
    @app.get("/health")
    async def health() -> JSONResponse:
        """Health check endpoint (includes filesystem browse info)."""
        client: Client = app.state.client
        info = client.health()
        if app.state.server_status is ServerStatus.STARTING:
            status = "starting"
        elif info.get("running", False):
            status = "healthy"
        else:
            status = "unhealthy"
        return JSONResponse(
            content={"status": status, **info},
            status_code=200 if status == "healthy" else 503,
        )


def register_models(app: FastAPI) -> None:
    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        """List available models."""
        model_name: str = app.state.model_name
        model_list = ModelList(
            data=[
                ModelCard(
                    id=model_name,
                    root=model_name,
                    created=0,
                )
            ]
        )
        return JSONResponse(content=model_list.model_dump())


def register_admin(app: FastAPI, admin_api_key: str | None = None) -> None:
    _auth = make_admin_auth_dependency(admin_api_key)

    @app.exception_handler(AdminTimeoutError)
    async def handle_admin_timeout(
        request: Request, exc: AdminTimeoutError
    ) -> JSONResponse:
        return JSONResponse(status_code=504, content={"detail": exc.response})

    @app.post(
        "/flush_cache",
        dependencies=[Depends(_auth)],
        response_model=AdminResponse,
        responses={
            400: {"model": AdminErrorResponse},
            504: {"model": AdminErrorResponse},
        },
    )
    async def flush_cache() -> JSONResponse:
        """Flush the reusable caches of every stage and the API server process."""
        client: Client = app.state.client
        return admin_response(
            await client.admin(ADMIN_FLUSH_CACHE, include_api_process_caches=True)
        )

    @app.get(
        "/cache_stats",
        dependencies=[Depends(_auth)],
        response_model=AdminResponse,
        responses={
            400: {"model": AdminErrorResponse},
            504: {"model": AdminErrorResponse},
        },
    )
    async def cache_stats() -> JSONResponse:
        """Snapshot cache counters and sizes. Stages without a prefix cache report null."""
        client: Client = app.state.client
        return admin_response(
            await client.admin(ADMIN_CACHE_STATS, include_api_process_caches=True)
        )

    @app.get("/model_info", dependencies=[Depends(_auth)])
    async def model_info_get() -> JSONResponse:
        client: Client = app.state.client
        return model_info_response(await client.model_info())

    @app.post("/model_info", dependencies=[Depends(_auth)])
    async def model_info_post(req: AdminRequestBase) -> JSONResponse:
        client: Client = app.state.client
        return model_info_response(
            await client.model_info(
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 30.0),
            )
        )

    @app.post("/pause_generation", dependencies=[Depends(_auth)])
    async def pause_generation(req: PauseGenerationRequest) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.pause_generation(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 60.0),
            )
        )

    @app.post("/continue_generation", dependencies=[Depends(_auth)])
    async def continue_generation(req: ContinueGenerationRequest) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.continue_generation(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 60.0),
            )
        )

    @app.post("/update_weights_from_disk", dependencies=[Depends(_auth)])
    async def update_weights_from_disk(
        req: UpdateWeightFromDiskRequest,
    ) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.update_weights_from_disk(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 120.0),
            )
        )

    @app.post("/update_weights_from_tensor", dependencies=[Depends(_auth)])
    async def update_weights_from_tensor(
        request: Request,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=501,
            content={
                "error": {
                    "message": (
                        "update_weights_from_tensor is not yet implemented. "
                        "Use update_weights_from_disk for the disk-based weight update path."
                    ),
                    "code": "not_implemented",
                }
            },
        )

    @app.post("/init_weights_update_group", dependencies=[Depends(_auth)])
    async def init_weights_update_group(
        req: InitWeightsUpdateGroupRequest,
    ) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.init_weights_update_group(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 300.0),
            )
        )

    @app.post("/destroy_weights_update_group", dependencies=[Depends(_auth)])
    async def destroy_weights_update_group(
        req: DestroyWeightsUpdateGroupRequest,
    ) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.destroy_weights_update_group(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 300.0),
            )
        )

    @app.post("/update_weights_from_distributed", dependencies=[Depends(_auth)])
    async def update_weights_from_distributed(
        req: UpdateWeightsFromDistributedRequest,
    ) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.update_weights_from_distributed(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 300.0),
            )
        )

    @app.get("/weights_checker", dependencies=[Depends(_auth)])
    async def weights_checker_get(action: str = "checksum") -> JSONResponse:
        client: Client = app.state.client
        return admin_response(await client.weights_checker({"action": action}))

    @app.post("/weights_checker", dependencies=[Depends(_auth)])
    async def weights_checker_post(req: WeightsCheckerRequest) -> JSONResponse:
        client: Client = app.state.client
        payload = request_payload(req)
        return admin_response(
            await client.weights_checker(
                payload,
                stages=req.stages,
                timeout_s=timeout_or_default(req.timeout_s, 120.0),
            )
        )


def timeout_or_default(timeout_s: float | None, default: float) -> float:
    return default if timeout_s is None else timeout_s


def request_payload(req: AdminRequestBase) -> dict[str, object]:
    return req.model_dump(exclude={"stages", "timeout_s"}, exclude_none=True)


def admin_response(result: AdminResponse) -> JSONResponse:
    if not result.get("success", False):
        raise HTTPException(status_code=400, detail=result)
    else:
        pass
    return JSONResponse(content=result)


def model_info_response(result: AdminResponse) -> JSONResponse:
    if not result.get("success", False):
        raise HTTPException(status_code=400, detail=result)
    else:
        pass

    stage_infos = extract_model_info_stage_data(result)
    weight_version = common_model_info_value(
        result,
        stage_infos,
        "weight_version",
        mixed_status_code=409,
    )
    payload: dict[str, object] = dict(result)
    payload.update(
        {
            "weight_version": weight_version,
            "model_path": common_model_info_value(result, stage_infos, "model_path"),
            "load_format": common_model_info_value(result, stage_infos, "load_format"),
            "stages": result.get("results", []),
        }
    )
    return JSONResponse(content=payload)


def extract_model_info_stage_data(
    result: AdminResponse,
) -> list[dict[str, object]]:
    infos: list[dict[str, object]] = []
    for item in result.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        else:
            pass
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        else:
            pass
        if data.get("skipped") or data.get("unsupported"):
            continue
        else:
            pass
        stage_info = dict(data)
        stage_info.setdefault("stage", item.get("stage"))
        stage_info.setdefault("success", item.get("success"))
        infos.append(stage_info)
    return infos


def common_model_info_value(
    result: AdminResponse,
    stage_infos: list[dict[str, object]],
    key: str,
    *,
    mixed_status_code: int | None = None,
) -> object:
    values = [info[key] for info in stage_infos if info.get(key) is not None]
    if not values:
        return None
    else:
        pass

    unique: dict[str, object] = {}
    for value in values:
        unique.setdefault(json.dumps(value, sort_keys=True, default=str), value)
    if len(unique) == 1:
        return next(iter(unique.values()))
    else:
        pass
    if mixed_status_code is not None:
        raise HTTPException(
            status_code=mixed_status_code,
            detail={
                "success": False,
                "message": f"mixed stage {key}",
                "mixed_state": {key: list(unique.values())},
                "stages": stage_infos,
                "admin": result,
            },
        )
    else:
        pass
    return None


class ThoughtSplitter:
    """Tell a thinking reply's thought from its answer, whole or in pieces."""

    END = "</think>"

    def __init__(self, *, thinking: bool = False) -> None:
        self.in_thought = thinking
        self.at_answer_start = False
        self.held = ""

    def split(self, text: str) -> tuple[str, str]:
        """Return the thought and the answer in text."""
        thought = ""
        if self.in_thought:
            thought, mark, text = (self.held + text).partition(self.END)
            self.in_thought = not mark
            self.at_answer_start = bool(mark)
            # note (wilsonzheng0327): the end mark is one token, but a stop string that starts like its end can cut it in two.
            self.held = next(
                (
                    self.END[:size]
                    for size in range(len(self.END) - 1, 0, -1)
                    if not mark and thought.endswith(self.END[:size])
                ),
                "",
            )
            thought = thought.removesuffix(self.held)
        else:
            pass
        if self.at_answer_start:
            text = text.lstrip()
            self.at_answer_start = not text
        else:
            pass
        return thought, text

    def finish(self) -> str:
        """Return the end of a thought that only looked like the start of the mark."""
        held, self.held = self.held, ""
        return held


AUDIO_INPUT_CONTENT_PART_TYPES = frozenset({"audio_url", "input_audio"})


def modalities_request_audio(modalities: list[str] | None) -> bool:
    if not modalities:
        return False
    else:
        pass
    return any(modality.lower() == "audio" for modality in modalities)


def content_has_audio_input(content: object) -> bool:
    if not isinstance(content, list):
        return False
    else:
        pass
    return any(
        isinstance(part, Mapping) and part.get("type") in AUDIO_INPUT_CONTENT_PART_TYPES
        for part in content
    )


def chat_request_has_audio_input(req: ChatCompletionRequest) -> bool:
    if req.audios:
        return True
    else:
        pass
    return any(content_has_audio_input(message.content) for message in req.messages)


def generate_request_has_audio_input(req: RolloutGenerateRequest) -> bool:
    if req.metadata and req.metadata.get("audios"):
        return True
    else:
        pass
    if not req.messages:
        return False
    else:
        pass
    return any(content_has_audio_input(message.content) for message in req.messages)


def register_chat_completions(app: FastAPI) -> None:
    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest, request: Request
    ) -> Response:
        client: Client = app.state.client
        default_model: str = app.state.model_name

        request_id = req.request_id or str(uuid.uuid4())
        response_id = f"chatcmpl-{request_id}"
        created = int(time.time())
        model = req.model or default_model

        beam_width = req.effective_beam_width or 1
        if beam_width > 1 and req.stream:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 returns final text only; set stream to false",
            )
        elif beam_width > 1 and req.stop:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 does not support stop strings; use stop_token_ids",
            )
        elif beam_width > 1 and req.temperature is not None and req.temperature > 0.0:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 needs temperature 0; beam search is deterministic",
            )
        elif beam_width > 1 and req.logprobs:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 does not support logprobs",
            )
        elif beam_width > 1 and modalities_request_audio(req.modalities):
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 does not support audio output",
            )
        elif beam_width > 1 and not app.state.supports_beam_search:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 is not supported by the served model",
            )
        elif req.logprobs and req.stream:
            raise HTTPException(
                status_code=400,
                detail="logprobs is not supported with stream=true",
            )
        elif req.logprobs and not app.state.supports_chat_logprobs:
            raise HTTPException(
                status_code=400,
                detail="logprobs is not supported by the served model",
            )
        else:
            pass

        if app.state.audio_input_error is not None and chat_request_has_audio_input(
            req
        ):
            raise HTTPException(status_code=400, detail=app.state.audio_input_error)
        else:
            pass

        is_minicpm_o = "MiniCPMO" in app.state.architectures
        if not is_minicpm_o:
            # note (wilsonzheng0327): Sophon also reads enable_thinking, and keeps its own field for it.
            req.chat_template_kwargs = None
        else:
            pass
        gen_req = build_chat_generate_request(req)
        thoughts = ThoughtSplitter(thinking=bool(req.thinking) and is_minicpm_o)

        # Determine audio format from request
        audio_format = "wav"
        if req.audio and isinstance(req.audio, dict):
            audio_format = req.audio.get("format", "wav")
        else:
            pass

        if req.stream:
            return _ClosableStreamingResponse(
                chat_stream(
                    client,
                    gen_req,
                    request_id,
                    response_id,
                    created,
                    model,
                    req,
                    audio_format,
                    thoughts,
                ),
                media_type="text/event-stream",
            )
        else:
            pass

        return await chat_non_stream(
            request,
            client,
            gen_req,
            request_id,
            response_id,
            created,
            model,
            req,
            audio_format,
            thoughts,
        )


async def chat_non_stream(
    request: Request,
    client: Client,
    gen_req: GenerateRequest,
    request_id: str,
    response_id: str,
    created: int,
    model: str,
    req: ChatCompletionRequest,
    audio_format: str,
    thoughts: ThoughtSplitter | None = None,
) -> JSONResponse:
    """Handle non-streaming chat completions."""
    try:
        result = await complete_unless_disconnected(
            request,
            client,
            client.completion(
                gen_req, request_id=request_id, audio_format=audio_format
            ),
            request_id=request_id,
        )
    except ClientError as exc:
        raise HTTPException(
            status_code=generation_error_status_code(exc), detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Error generating response for request %s", request_id)
        raise HTTPException(
            status_code=generation_error_status_code(exc), detail=str(exc)
        ) from exc

    requested_modalities = req.modalities or ["text"]

    # Build message content
    message: dict[str, str | dict[str, str | None]] = {"role": "assistant"}

    thoughts = thoughts or ThoughtSplitter()
    thought, answer = thoughts.split(result.text or "")
    thought += thoughts.finish()
    if "text" in requested_modalities and thought:
        message["reasoning_content"] = thought
    else:
        pass

    if "text" in requested_modalities and answer:
        message["content"] = answer
    else:
        pass

    if "audio" in requested_modalities and result.audio is not None:
        message["audio"] = {
            "id": result.audio.id,
            "data": result.audio.data,
            "transcript": result.audio.transcript,
        }
    else:
        pass

    if isinstance(result, UMMCompletionResult):
        message["segments"] = [segment.to_dict() for segment in result.segments]
    else:
        pass

    if "content" not in message and "audio" not in message:
        message["content"] = answer
    else:
        pass

    # Build usage
    usage = None
    if result.usage is not None:
        usage = UsageResponse(
            prompt_tokens=result.usage.prompt_tokens or 0,
            completion_tokens=result.usage.completion_tokens or 0,
            total_tokens=result.usage.total_tokens or 0,
        )
    else:
        pass

    if req.logprobs and result.text_logprobs is None:
        raise HTTPException(
            status_code=501,
            detail="backend did not return requested logprobs",
        )
    else:
        pass

    response = ChatCompletionResponse(
        id=response_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=message,
                finish_reason=result.finish_reason,
                logprobs=(
                    None
                    if result.text_logprobs is None
                    else {"content": result.text_logprobs}
                ),
            )
        ],
        usage=usage,
        sglext=build_sglext(req.return_spec_tokens_details, result.spec_tokens_details),
    )

    return JSONResponse(content=response.model_dump())


async def chat_stream(
    client: Client,
    gen_req: GenerateRequest,
    request_id: str,
    response_id: str,
    created: int,
    model: str,
    req: ChatCompletionRequest,
    audio_format: str,
    thoughts: ThoughtSplitter | None = None,
) -> AsyncIterator[str]:
    """Report failures inside an already-started event stream."""
    try:
        async with aclosing(
            chat_stream_events(
                client=client,
                gen_req=gen_req,
                request_id=request_id,
                response_id=response_id,
                created=created,
                model=model,
                req=req,
                audio_format=audio_format,
                thoughts=thoughts,
            )
        ) as events:
            async for event in events:
                yield event
    except Exception as exc:
        status_code = generation_error_status_code(exc)
        if status_code == 500:
            logger.exception(f"Chat stream failed for request {request_id}")
        else:
            logger.warning(
                f"Chat stream for request {request_id} failed with "
                f"status {status_code}. {exc}"
            )
        error = {
            "error": {
                "message": str(exc),
                "type": (
                    "invalid_request_error" if status_code < 500 else "server_error"
                ),
                "code": status_code,
            }
        }
        yield f"data: {json.dumps(error)}\n\n"
        yield f"data: {STREAM_DONE_SENTINEL}\n\n"


async def chat_stream_events(
    client: Client,
    gen_req: GenerateRequest,
    request_id: str,
    response_id: str,
    created: int,
    model: str,
    req: ChatCompletionRequest,
    audio_format: str,
    thoughts: ThoughtSplitter | None = None,
) -> AsyncIterator[str]:
    """Streaming chat completion generator (yields SSE events)."""
    thoughts = thoughts or ThoughtSplitter()
    role_sent = False
    requested_modalities = req.modalities or ["text"]
    finish_reason: str | None = None
    final_usage: UsageResponse | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None

    chunk_stream = client.completion_stream(
        gen_req,
        request_id=request_id,
        audio_format=audio_format,
    )
    async with aclosing(chunk_stream):
        async for chunk in chunk_stream:
            # Capture finish info for the dedicated finish chunk after the loop.
            # Some pipelines only emit a final aggregate chunk; do not drop its
            # text/audio just because it already carries a finish reason.
            if chunk.spec_tokens_details is not None:
                spec_tokens_details = chunk.spec_tokens_details
            else:
                pass
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
                if chunk.usage is not None:
                    final_usage = UsageResponse(
                        prompt_tokens=chunk.usage.prompt_tokens or 0,
                        completion_tokens=chunk.usage.completion_tokens or 0,
                        total_tokens=chunk.usage.total_tokens or 0,
                    )
                else:
                    pass
                has_payload = (
                    chunk.modality == "text"
                    and bool(chunk.text)
                    and "text" in requested_modalities
                ) or (
                    chunk.modality == "audio"
                    and chunk.audio_b64 is not None
                    and "audio" in requested_modalities
                )
                if not has_payload:
                    continue
                else:
                    pass
            else:
                pass

            delta = ChatCompletionStreamDelta()
            segment = (
                chunk.segment if isinstance(chunk, UMMCompletionStreamChunk) else None
            )
            emit = segment is not None

            # Send role on first chunk
            if not role_sent:
                delta.role = "assistant"
                role_sent = True
                emit = True
            else:
                pass

            # Text chunk
            if (
                chunk.modality == "text"
                and chunk.text
                and "text" in requested_modalities
            ):
                thought, answer = thoughts.split(chunk.text)
                delta.reasoning_content = thought or None
                delta.content = answer or None
                emit = emit or bool(thought or answer)
            else:
                pass

            # Audio chunk
            if (
                chunk.modality == "audio"
                and chunk.audio_b64 is not None
                and "audio" in requested_modalities
            ):
                delta.audio = ChatCompletionAudio(
                    id=f"audio-{request_id}",
                    data=chunk.audio_b64,
                )
                emit = True
            else:
                pass

            if not emit:
                continue
            else:
                pass

            stream_resp = ChatCompletionStreamResponse(
                id=response_id,
                created=created,
                model=model,
                choices=[
                    ChatCompletionStreamChoice(
                        index=0,
                        delta=delta,
                        finish_reason=None,
                    )
                ],
            )

            data = stream_resp.model_dump(exclude_none=True)
            for choice in data.get("choices", []):
                choice.setdefault("finish_reason", None)
            if segment is not None:
                data["choices"][0]["delta"]["segment"] = segment.to_dict()
            else:
                pass
            yield f"data: {json.dumps(data)}\n\n"

    # Finish chunk: finish_reason, and an empty delta unless the thought broke off.
    finish_resp = ChatCompletionStreamResponse(
        id=response_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionStreamChoice(
                index=0,
                delta=ChatCompletionStreamDelta(
                    reasoning_content=thoughts.finish() or None
                ),
                finish_reason=finish_reason or "stop",
            )
        ],
        usage=final_usage,
    )
    data = finish_resp.model_dump(exclude_none=True)
    for choice in data.get("choices", []):
        choice.setdefault("finish_reason", None)
    yield f"data: {json.dumps(data)}\n\n"

    sglext = build_sglext(req.return_spec_tokens_details, spec_tokens_details)
    if sglext is not None:
        sglext_resp = ChatCompletionStreamResponse(
            id=response_id,
            created=created,
            model=model,
            choices=[],
            sglext=sglext,
        )
        yield f"data: {sglext_resp.model_dump_json(exclude_none=True)}\n\n"
    else:
        pass

    yield f"data: {STREAM_DONE_SENTINEL}\n\n"


def build_chat_generate_request(req: ChatCompletionRequest) -> GenerateRequest:
    """Convert a ChatCompletionRequest into a client GenerateRequest."""
    # Parse stop sequences
    stop: list[str] = []
    if isinstance(req.stop, str):
        stop = [req.stop]
    elif isinstance(req.stop, list):
        stop = list(req.stop)
    else:
        pass

    # Build sampling params
    sampling = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        repetition_penalty=req.repetition_penalty,
        presence_penalty=req.presence_penalty,
        stop=stop,
        seed=req.seed,
        max_new_tokens=req.effective_max_tokens,
        beam_width=req.effective_beam_width,
        beam_search_diversity_rate=req.beam_search_diversity_rate,
        beam_search_diversity_mode=req.beam_search_diversity_mode,
        beam_search_length_penalty=req.beam_search_length_penalty,
        beam_search_early_stopping=req.beam_search_early_stopping,
    )

    # Convert messages
    messages = [Message(role=m.role, content=m.content) for m in req.messages]

    # Determine output modalities
    output_modalities = req.modalities or ["text"]  # e.g. ["text", "audio"]

    # Build per-stage sampling overrides
    stage_sampling: dict[str, SamplingParams] | None = None
    if req.stage_sampling:
        stage_sampling = {}
        for stage_name, params_dict in req.stage_sampling.items():
            stage_sampling[stage_name] = SamplingParams(**params_dict)
    else:
        pass

    # Extract audios, images, and videos from request
    audios: list[str] | None = None
    if req.audios:
        audios = req.audios
    else:
        pass

    images: list[str] | None = None
    if req.images:
        images = req.images
    else:
        pass

    videos: list[str] | None = None
    if req.videos:
        videos = req.videos
    else:
        pass

    # Merge audio config, audios, images, and videos into metadata
    metadata: dict[str, object] = {}
    if req.audio:
        metadata["audio_config"] = req.audio
    else:
        pass
    if audios:
        metadata["audios"] = audios
    else:
        pass
    if images:
        metadata["images"] = images
    else:
        pass
    if videos:
        metadata["videos"] = videos
    else:
        pass
    if req.video_fps is not None:
        metadata["video_fps"] = req.video_fps
    else:
        pass
    if req.video_max_frames is not None:
        metadata["video_max_frames"] = req.video_max_frames
    else:
        pass
    if req.video_min_pixels is not None:
        metadata["video_min_pixels"] = req.video_min_pixels
    else:
        pass
    if req.video_max_pixels is not None:
        metadata["video_max_pixels"] = req.video_max_pixels
    else:
        pass
    if req.video_total_pixels is not None:
        metadata["video_total_pixels"] = req.video_total_pixels
    else:
        pass
    if req.use_audio_in_video is not None:
        metadata["use_audio_in_video"] = req.use_audio_in_video
    else:
        pass
    if req.mm_processor_kwargs is not None:
        metadata["mm_processor_kwargs"] = req.mm_processor_kwargs
    else:
        pass

    extra_params: dict[str, int | float | bool] = {}
    for field_name, value in (
        ("talker_temperature", req.talker_temperature),
        ("talker_top_p", req.talker_top_p),
        ("talker_top_k", req.talker_top_k),
        ("talker_repetition_penalty", req.talker_repetition_penalty),
        ("talker_max_new_tokens", req.talker_max_new_tokens),
        ("enable_thinking", req.thinking),
        (
            "thinking_budget",
            req.chat_template_kwargs and req.chat_template_kwargs.thinking_budget,
        ),
        ("logprobs", req.logprobs),
    ):
        if value is not None:
            extra_params[field_name] = value
        else:
            pass

    return GenerateRequest(
        model=req.model,
        messages=messages,
        sampling=sampling,
        stage_sampling=stage_sampling,
        stage_params=req.stage_params,
        extra_params=extra_params,
        stream=req.stream,
        max_tokens=req.effective_max_tokens,
        output_modalities=output_modalities,
        metadata=metadata,
    )


ROLLOUT_ARTIFACT_FIELDS = (
    "return_logprob",
    "return_omni_rollout",
    "return_routed_experts",
    "return_indexer_topk",
)


def register_generate(app: FastAPI) -> None:
    interleaved = app.state.interleaved_output

    @app.post("/generate")
    async def generate(req: RolloutGenerateRequest) -> Response:
        client: Client = app.state.client

        provided = [
            value is not None for value in (req.input_ids, req.prompt, req.messages)
        ]
        if sum(provided) != 1:
            raise HTTPException(
                status_code=400,
                detail="exactly one of input_ids, prompt, or messages is required",
            )
        else:
            pass
        if interleaved:
            # Interleaved results carry no rollout artifacts, so the default
            # return_logprob=true is dropped and an explicit request refused.
            requested = [
                name
                for name in ROLLOUT_ARTIFACT_FIELDS
                if name in req.model_fields_set and getattr(req, name)
            ]
            if requested:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Interleaved /generate returns no logprobs or rollout "
                        f"artifacts. Leave {', '.join(requested)} unset or false"
                    ),
                )
            else:
                req = req.model_copy(update={"return_logprob": False})
        elif req.stream:
            raise HTTPException(
                status_code=400,
                detail="stream=true is not supported by /generate yet",
            )
        else:
            pass
        beam_width = req.sampling_params.effective_beam_width or 1
        if beam_width > 1 and req.return_logprob:
            raise HTTPException(
                status_code=400,
                detail=(
                    "beam_width > 1 does not support logprobs; "
                    "set return_logprob=false"
                ),
            )
        elif beam_width > 1 and req.sampling_params.stop:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 does not support stop strings; use stop_token_ids",
            )
        elif (
            beam_width > 1
            and req.sampling_params.temperature is not None
            and req.sampling_params.temperature > 0.0
        ):
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 needs temperature 0; beam search is deterministic",
            )
        elif beam_width > 1 and modalities_request_audio(req.output_modalities):
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 does not support audio output",
            )
        elif beam_width > 1 and not app.state.supports_beam_search:
            raise HTTPException(
                status_code=400,
                detail="beam_width > 1 is not supported by the served model",
            )
        else:
            pass

        if (
            app.state.audio_input_error is not None
            and generate_request_has_audio_input(req)
        ):
            raise HTTPException(status_code=400, detail=app.state.audio_input_error)
        else:
            pass

        request_id = str(uuid.uuid4())
        audio_format = "wav"

        try:
            gen_req = build_rollout_generate_request(req)
            if req.stream:
                return _ClosableStreamingResponse(
                    generate_stream(client, gen_req, request_id),
                    media_type="text/event-stream",
                )
            else:
                pass
            result = await client.completion(
                gen_req,
                request_id=request_id,
                audio_format=audio_format,
            )
        except ClientError as exc:
            raise HTTPException(
                status_code=generation_error_status_code(exc), detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Error generating rollout for request %s", request_id)
            raise HTTPException(
                status_code=generation_error_status_code(exc), detail=str(exc)
            ) from exc

        content = build_generate_response(req, result, audio_format).model_dump()
        if isinstance(result, UMMCompletionResult):
            content["segments"] = [segment.to_dict() for segment in result.segments]
        else:
            pass
        return JSONResponse(content=content)


async def generate_stream(
    client: Client, request: GenerateRequest, request_id: str
) -> AsyncIterator[str]:
    """Stream an interleaved request as SSE.

    Each accepted segment is one segment event with its data. The complete
    event lists every segment by reference and carries the finish reason.
    """
    stream = client.generate(request, request_id=request_id)
    try:
        async with aclosing(stream):
            async for chunk in stream:
                if not isinstance(chunk, UMMGenerateChunk):
                    raise TypeError("Streaming /generate serves interleaved results")
                elif chunk.segment is not None:
                    event, data = "segment", chunk.segment.to_dict()
                elif chunk.finish_reason is not None:
                    # Segment events already carried each segment's data.
                    refs = [
                        replace(segment, data=None) for segment in chunk.segments or []
                    ]
                    event = "complete"
                    data = {
                        "finish_reason": chunk.finish_reason,
                        "segments": [segment.to_dict() for segment in refs],
                    }
                else:
                    continue
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
    except Exception as exc:
        status = generation_error_status_code(exc)
        # As in chat_stream, a traceback only for unexpected errors.
        if status == 500:
            logger.exception(f"Generate stream failed for request {request_id}")
        else:
            logger.warning(
                f"Generate stream for request {request_id} failed with "
                f"status {status}. {exc}"
            )
        data = {
            "error": {
                "message": str(exc),
                "type": "invalid_request_error" if status < 500 else "server_error",
                "code": status,
            }
        }
        yield f"event: error\ndata: {json.dumps(data)}\n\n"
        return
    yield f"data: {STREAM_DONE_SENTINEL}\n\n"


def rollout_sampling_to_client(params: RolloutSamplingParams) -> SamplingParams:
    kwargs: dict[str, int | float | list[int] | list[str] | bool | str] = {}
    for key, value in (
        ("temperature", params.temperature),
        ("top_p", params.top_p),
        ("top_k", params.top_k),
        ("min_p", params.min_p),
        ("repetition_penalty", params.repetition_penalty),
        ("stop_token_ids", params.stop_token_ids),
        ("seed", params.seed),
        ("max_new_tokens", params.max_new_tokens),
        ("beam_width", params.effective_beam_width),
        ("beam_search_diversity_rate", params.beam_search_diversity_rate),
        ("beam_search_diversity_mode", params.beam_search_diversity_mode),
        ("beam_search_length_penalty", params.beam_search_length_penalty),
        ("beam_search_early_stopping", params.beam_search_early_stopping),
    ):
        if value is not None:
            kwargs[key] = value
        else:
            pass
    if params.stop is not None:
        kwargs["stop"] = (
            [params.stop] if isinstance(params.stop, str) else list(params.stop)
        )
    else:
        pass
    if "max_new_tokens" not in kwargs and params.max_tokens is not None:
        kwargs["max_new_tokens"] = params.max_tokens
    else:
        pass
    return SamplingParams(**kwargs)


def build_rollout_generate_request(req: RolloutGenerateRequest) -> GenerateRequest:
    """Convert a rollout GenerateRequest into a client GenerateRequest."""
    sampling = rollout_sampling_to_client(req.sampling_params)

    messages: list[Message] | None = None
    if req.messages is not None:
        messages = [Message(role=m.role, content=m.content) for m in req.messages]
    else:
        pass

    stage_sampling: dict[str, SamplingParams] | None = None
    if req.stage_sampling:
        stage_sampling = {
            name: rollout_sampling_to_client(params)
            for name, params in req.stage_sampling.items()
        }
    else:
        pass

    extra_params: dict[str, bool] = {
        "return_logprob": req.return_logprob,
        "return_omni_rollout": req.return_omni_rollout,
        "return_routed_experts": req.return_routed_experts,
        "return_indexer_topk": req.return_indexer_topk,
    }
    metadata = dict(req.metadata) if req.metadata else {}

    return GenerateRequest(
        model=req.model,
        prompt=req.prompt,
        prompt_token_ids=req.input_ids,
        messages=messages,
        sampling=sampling,
        stage_sampling=stage_sampling,
        stage_params=req.stage_params,
        extra_params=extra_params,
        stream=req.stream,
        max_tokens=sampling.max_new_tokens,
        output_modalities=(
            req.output_modalities if req.output_modalities is not None else ["text"]
        ),
        multimodal_train_inputs=(
            req.multimodal_train_inputs.model_dump()
            if req.multimodal_train_inputs is not None
            else None
        ),
        metadata=metadata,
    )


def build_generate_response(
    req: RolloutGenerateRequest,
    result: CompletionResult,
    audio_format: str,
) -> GenerateResponse:
    usage = result.usage
    completion_tokens = (
        usage.completion_tokens
        if usage is not None and usage.completion_tokens is not None
        else 0
    )
    prompt_tokens = (
        usage.prompt_tokens
        if usage is not None and usage.prompt_tokens is not None
        else 0
    )

    finish_type = result.finish_reason or "stop"
    finish_reason = GenerateFinishReason(
        type=finish_type,
        length=completion_tokens if finish_type == "length" else None,
    )
    # (Jingwen): Validate that return_logprob has a backend carrier: text token
    # logprobs or omni_rollout action logprobs, depending on modality.
    if result.omni_rollout is None and (
        req.return_omni_rollout
        or (req.return_logprob and result.output_token_logprobs is None)
    ):
        raise HTTPException(
            status_code=501,
            detail=(
                "backend did not return requested logprobs; expected "
                "output_token_logprobs for text or meta_info.omni_rollout for "
                "audio (set return_omni_rollout=true for audio logprobs)"
            ),
        )
    else:
        pass
    if (
        req.return_logprob
        and result.output_token_logprobs is not None
        and len(result.output_token_logprobs) != completion_tokens
    ):
        raise HTTPException(
            status_code=500,
            detail=(
                "backend returned output_token_logprobs length "
                f"{len(result.output_token_logprobs)} for "
                f"completion_tokens={completion_tokens}"
            ),
        )
    else:
        pass
    audio: GenerateAudio | None = None
    if result.audio is not None:
        audio = GenerateAudio(data=result.audio.data, format=audio_format)
    else:
        pass

    meta_info = GenerateMetaInfo(
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        weight_version=result.weight_version,
        request_metadata=req.metadata,
        output_token_logprobs=(
            result.output_token_logprobs if req.return_logprob else None
        ),
        omni_rollout=result.omni_rollout if req.return_omni_rollout else None,
    )
    return GenerateResponse(text=result.text, audio=audio, meta_info=meta_info)


def realtime_unavailable_response(message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": "unavailable", "message": message}}, status_code=503
    )


def session_readiness_denial(app: FastAPI) -> JSONResponse | None:
    if app.state.server_status is ServerStatus.UP and app.state.client.health().get(
        "running", False
    ):
        return None
    else:
        return realtime_unavailable_response("instance is not ready")


def register_realtime(app: FastAPI) -> None:
    """Mount the OpenAI-compatible WebSocket Realtime endpoint."""
    from sglang_omni.audio.smart_turn import load_smart_turn
    from sglang_omni.serve.realtime import RealtimeSessionManager

    client: Client = app.state.client
    model_name: str = app.state.model_name
    deployment = app.state.realtime_deployment
    if deployment is None:
        try:
            smart_turn_model = load_smart_turn()
        except Exception:
            logger.warning(
                "Smart Turn model could not be loaded; semantic VAD will fall back "
                "to server VAD",
                exc_info=True,
            )
            smart_turn_model = None
    else:
        smart_turn_model = None
    manager = RealtimeSessionManager(
        deployment=deployment,
        client=client,
        model_name=model_name,
        supports_audio_output=app.state.supports_realtime_audio_output,
        transcription_config=app.state.realtime_transcription,
        smart_turn_model=smart_turn_model,
    )
    app.state.realtime_manager = manager

    if deployment is not None:

        @app.get("/v1/realtime/capabilities", response_model=None)
        async def realtime_capabilities() -> CapabilityResponse | JSONResponse:
            denial = session_readiness_denial(app)
            if denial is not None:
                return denial
            else:
                return {
                    "model": model_name,
                    **deployment.capabilities.to_granted_capabilities(),
                    "limits": asdict(deployment.limits),
                }

    else:
        pass

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        denial = session_readiness_denial(app)
        if denial is not None:
            await websocket.send_denial_response(denial)
        elif deployment is not None and len(manager.sessions) >= (
            deployment.max_connections
        ):
            await websocket.send_denial_response(
                realtime_unavailable_response("connection capacity exhausted")
            )
        elif deployment is not None and (
            "session_id" in websocket.query_params
            or websocket.query_params.get("model", model_name) != model_name
        ):
            await websocket.close(code=1008)
        else:
            # Note (Junnan Li): Open before accept; a shared deployment counts the connection before the upgrade yields.
            try:
                session = manager.open(
                    websocket,
                    intent=websocket.query_params.get("intent", "conversation"),
                )
            except ValueError as exc:
                await websocket.accept()
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "code": "unsupported_realtime_intent",
                            "message": str(exc),
                        },
                    }
                )
                await websocket.close(code=1008)
            else:
                try:
                    await websocket.accept()
                    await session.run()
                except WebSocketDisconnect:
                    logger.info(
                        f"Realtime client left during a send: {session.session_id}"
                    )
                finally:
                    await manager.close(session.session_id)


def speech_generation_failure_response(
    request_id: str,
    exc: BaseException,
    *,
    unexpected_message: str | None = None,
) -> JSONResponse:
    mapped = speech_generation_error(exc)
    if mapped.status_code not in (400, 503):
        logger.exception(
            unexpected_message or "Error generating speech for request %s",
            request_id,
        )
    else:
        logger.warning(
            "Rejecting speech request %s: %s",
            request_id,
            mapped.message,
        )
    return speech_error_response(mapped)


def register_speech(app: FastAPI) -> None:
    @app.post("/v1/audio/speech")
    async def create_speech(request: Request) -> Response:
        client: Client = app.state.client
        speech_service: SpeechRequestValidator = app.state.speech_service

        request_id = f"speech-{uuid.uuid4()}"
        try:
            payload = await request.json()
            prepared = await asyncio.to_thread(
                speech_service.parse_generation_request, payload
            )
            req = prepared.request
            gen_req = speech_service.build_generate_request(
                req,
                validate=False,
                reference_descriptors=prepared.reference_descriptors,
                uploaded_voice=prepared.uploaded_voice,
            )
        except json.JSONDecodeError:
            return speech_error_response(
                bad_request("speech request body must be valid JSON")
            )
        except SpeechAPIError as exc:
            return speech_error_response(exc)

        request.state.audio_streaming = req.stream
        if req.stream:
            try:
                return await speech_audio_response(
                    request=request,
                    client=client,
                    gen_req=gen_req,
                    request_id=request_id,
                    speed=speech_service.resolve_encode_speed(req),
                    output_sample_rate=req.sample_rate,
                    speech_stream_outcomes=app.state.speech_stream_outcomes,
                    stream_format=req.stream_format,
                    response_format="wav" if req.response_format == "wav" else "pcm",
                    enable_speech_sse_named_events=app.state.enable_speech_sse_named_events,
                    return_spec_tokens_details=req.return_spec_tokens_details,
                )
            except ClientError as exc:
                return speech_generation_failure_response(request_id, exc)
            except Exception as exc:
                return speech_generation_failure_response(
                    request_id,
                    exc,
                    unexpected_message="Error preparing speech stream for request %s",
                )
        else:
            pass

        try:
            result = await await_speech_response(
                request=request,
                client=client,
                gen_req=gen_req,
                request_id=request_id,
                response_format=req.response_format,
                speed=speech_service.resolve_encode_speed(req),
                output_sample_rate=req.sample_rate,
            )
        except ClientError as exc:
            return speech_generation_failure_response(request_id, exc)
        except Exception as exc:
            return speech_generation_failure_response(
                request_id,
                exc,
                unexpected_message="Error generating speech for request %s",
            )

        headers = {
            "Content-Disposition": f'attachment; filename="speech.{result.format}"',
            "X-Request-Id": request_id,
            # note (Junnan Li): the body is binary audio, so the terminal state
            # travels in the same X- header channel as usage.
            "X-Finish-Reason": result.finish_reason,
        }
        request.state.audio_duration_s = result.duration_seconds
        if result.sample_rate is not None:
            headers["X-Sample-Rate"] = str(result.sample_rate)
        else:
            pass
        if result.text:
            headers["X-Gen-Text"] = quote(result.text)
        else:
            pass
        if result.usage is not None:
            headers.update(
                {
                    name: str(tokens)
                    for name, tokens in (
                        ("X-Prompt-Tokens", result.usage.prompt_tokens),
                        ("X-Completion-Tokens", result.usage.completion_tokens),
                        (
                            "X-SGLang-Omni-Input-Tokens",
                            result.usage.prompt_tokens,
                        ),
                        (
                            "X-SGLang-Omni-Output-Tokens",
                            result.usage.completion_tokens,
                        ),
                        ("X-SGLang-Omni-Total-Tokens", result.usage.total_tokens),
                    )
                    if tokens is not None
                }
            )
            if result.usage.engine_time_s is not None:
                headers["X-Engine-Time"] = str(result.usage.engine_time_s)
            else:
                pass
        else:
            pass
        if req.return_spec_tokens_details and result.spec_tokens_details is not None:
            details = result.spec_tokens_details
            headers.update(
                {
                    "X-SGLang-Omni-Spec-Accept-Length": str(
                        details["spec_accept_length"]
                    ),
                    "X-SGLang-Omni-Spec-Num-Correct-Drafts": str(
                        details["spec_num_correct_drafts"]
                    ),
                    "X-SGLang-Omni-Spec-Verify-Ct": str(details["spec_verify_ct"]),
                }
            )
            if "spec_accept_rate" in details:
                headers["X-SGLang-Omni-Spec-Accept-Rate"] = str(
                    details["spec_accept_rate"]
                )
                headers["X-SGLang-Omni-Spec-Num-Proposed-Drafts"] = str(
                    details["spec_num_proposed_drafts"]
                )
            else:
                pass
        else:
            pass

        return Response(
            content=result.audio_bytes,
            media_type=result.mime_type,
            headers=headers,
        )

    @app.get("/v1/audio/speech/{request_id}")
    async def get_speech_stream_outcome(request_id: str) -> JSONResponse:
        stream_outcome = app.state.speech_stream_outcomes.get(request_id)
        if stream_outcome is None:
            raise HTTPException(
                status_code=404,
                detail=f"No finished speech stream with request id {request_id}",
            )
        else:
            return JSONResponse(stream_outcome.model_dump())


def register_speech_batch(app: FastAPI) -> None:
    @app.post("/v1/audio/speech/batch")
    async def create_speech_batch(request: Request) -> JSONResponse:
        client: Client = app.state.client
        speech_service: SpeechRequestValidator = app.state.speech_service
        request_id = f"speech-batch-{uuid.uuid4()}"
        try:
            payload = await request.json()
            batch = await asyncio.to_thread(speech_service.parse_batch_request, payload)
            response = await create_speech_batch_with_disconnect_watch(
                request,
                client=client,
                speech_service=speech_service,
                batch=batch,
                request_id=request_id,
            )
        except json.JSONDecodeError:
            return speech_error_response(
                bad_request("speech batch request body must be valid JSON")
            )
        except SpeechAPIError as exc:
            return speech_error_response(exc)
        except Exception as exc:
            mapped = speech_generation_error(exc)
            if mapped.status_code not in (400, 503):
                logger.exception(
                    "Error generating speech batch for request %s", request_id
                )
            else:
                logger.warning(
                    "Rejecting speech batch request %s: %s",
                    request_id,
                    mapped.message,
                )
            return speech_error_response(mapped)

        response = SpeechBatchResponse.model_validate(response)
        return JSONResponse(content=response.model_dump(exclude_none=True))


async def create_speech_batch_with_disconnect_watch(
    request: Request,
    *,
    client: Client,
    speech_service: SpeechRequestValidator,
    batch: CreateSpeechBatchRequest,
    request_id: str,
) -> SpeechBatchResponse:
    batch_task = asyncio.create_task(
        speech_service.create_speech_batch(
            client,
            batch,
            request_id=request_id,
        )
    )
    disconnect_task = asyncio.create_task(wait_for_request_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {batch_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if batch_task in done:
            return await batch_task
        else:
            pass

        batch_task.cancel()
        with suppress(asyncio.CancelledError):
            await batch_task
        raise asyncio.CancelledError
    finally:
        if not disconnect_task.done():
            await cancel_task_bounded(disconnect_task)
        else:
            pass


def register_speech_ws(app: FastAPI) -> None:
    @app.websocket("/v1/audio/speech/stream")
    async def speech_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        session = SpeechWebSocketSession(
            websocket,
            client=app.state.client,
            speech_service=app.state.speech_service,
        )
        await session.run()


async def speech_audio_response(
    request: Request,
    client: Client,
    gen_req: GenerateRequest,
    request_id: str,
    speed: float,
    stream_format: Literal["audio", "sse"] = "audio",
    response_format: Literal["pcm", "wav"] = "pcm",
    *,
    speech_stream_outcomes: SpeechStreamOutcomes,
    enable_speech_sse_named_events: bool,
    return_spec_tokens_details: bool,
    output_sample_rate: int | None = None,
) -> StreamingResponse:
    """Stream PCM/WAV bytes or SSE after the first audio sets the headers."""
    gen_req = replace(
        gen_req,
        metadata={
            **gen_req.metadata,
            "accept_pcm16": output_sample_rate is None and speed == 1.0,
        },
    )
    audio_stream = SpeechAudioStream(output_sample_rate=output_sample_rate, speed=speed)
    stream_outcome = SpeechStreamOutcome(
        request_id=request_id, finish_reason=UNKNOWN_FINISH_REASON
    )

    def record_terminal_chunk_state(chunk: GenerateChunk) -> None:
        # note (Yucheng Hu): the terminal chunk carries these; the last reported
        # value wins so the outcome can be served once the stream has ended.
        if chunk.reported_finish_reason:
            stream_outcome.finish_reason = chunk.reported_finish_reason
        else:
            pass
        if chunk.usage is not None:
            stream_outcome.usage = chunk.usage
        else:
            pass
        chunk_sglext = build_sglext(
            return_spec_tokens_details, chunk.spec_tokens_details
        )
        if chunk_sglext is not None:
            stream_outcome.sglext = chunk_sglext
        else:
            pass

    chunk_stream = client.generate(gen_req, request_id=request_id)
    first_audio_bytes: bytes | None = None
    stream_completed = False
    stream_closed = False
    disconnect_task = asyncio.create_task(wait_for_request_disconnect(request))
    next_chunk_task: asyncio.Task[GenerateChunk] | None = None

    try:
        while True:
            next_chunk_task = asyncio.create_task(anext(chunk_stream))
            done, _ = await asyncio.wait(
                {next_chunk_task, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done:
                if not next_chunk_task.done():
                    await cancel_task_bounded(next_chunk_task)
                else:
                    pass
                await abort_and_close_speech_stream(client, request_id, chunk_stream)
                stream_closed = True
                raise asyncio.CancelledError
            else:
                pass

            try:
                chunk = next_chunk_task.result()
            except StopAsyncIteration:
                stream_completed = True
                first_audio_bytes = audio_stream.finish()
                break
            record_terminal_chunk_state(chunk)
            if chunk.audio_data is None:
                continue
            else:
                pass

            first_audio_bytes = audio_stream.push(chunk)
            if first_audio_bytes is not None:
                break
            else:
                pass

        if first_audio_bytes is None:
            raise RuntimeError("No audio output generated from the pipeline.")
        else:
            pass
    except asyncio.CancelledError:
        if not stream_closed:
            await abort_and_close_speech_stream(client, request_id, chunk_stream)
        else:
            pass
        raise
    except Exception:
        if not stream_completed:
            await abort_and_close_speech_stream(client, request_id, chunk_stream)
        else:
            await _close_async_iterator_if_supported(chunk_stream)
        raise
    finally:
        if next_chunk_task is not None and not next_chunk_task.done():
            await cancel_task_bounded(next_chunk_task)
        else:
            pass
        if not disconnect_task.done():
            await cancel_task_bounded(disconnect_task)
        else:
            pass

    async def _body() -> AsyncGenerator[bytes, None]:
        active_request = True
        try:
            if stream_format == "audio" and response_format == "wav":
                yield create_streaming_wav_header(audio_stream.sample_rate)
            else:
                pass
            yield first_audio_bytes

            async for chunk in chunk_stream:
                record_terminal_chunk_state(chunk)
                if chunk.audio_data is None:
                    continue
                else:
                    pass

                audio_bytes = audio_stream.push(chunk)
                if audio_bytes is None:
                    continue
                else:
                    pass
                yield audio_bytes
            final_audio_bytes = audio_stream.finish()
            if final_audio_bytes:
                yield final_audio_bytes
            else:
                pass
            active_request = False
            if stream_format == "audio":
                speech_stream_outcomes.record(
                    request_id,
                    stream_outcome.finish_reason,
                    stream_outcome.usage,
                    stream_outcome.sglext,
                )
            else:
                pass
        finally:
            with anyio.CancelScope(shield=True):
                if active_request:
                    await abort_and_close_speech_stream(
                        client, request_id, chunk_stream
                    )
                else:
                    await _close_async_iterator_if_supported(chunk_stream)

    headers = {
        "X-Request-Id": request_id,
        "X-Sample-Rate": str(audio_stream.sample_rate),
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    if stream_format == "sse":
        return create_speech_sse_response(
            _body(),
            stream_outcome=stream_outcome,
            sample_rate=audio_stream.sample_rate,
            response_format=response_format,
            enable_speech_sse_named_events=enable_speech_sse_named_events,
            headers=headers,
        )
    else:
        headers["X-SGLang-Omni-Speech-Id"] = request_id
        return _ClosableStreamingResponse(
            _body(), media_type=f"audio/{response_format}", headers=headers
        )


async def await_speech_response(
    request: Request,
    client: Client,
    gen_req: GenerateRequest,
    *,
    request_id: str,
    response_format: str,
    speed: float,
    output_sample_rate: int | None,
) -> SpeechResult:
    speech_task = asyncio.create_task(
        client.speech(
            gen_req,
            request_id=request_id,
            response_format=response_format,
            speed=speed,
            allow_format_fallback=False,
            output_sample_rate=output_sample_rate,
        )
    )
    disconnect_task = asyncio.create_task(wait_for_request_disconnect(request))
    aborted = False
    try:
        done, _ = await asyncio.wait(
            {speech_task, disconnect_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if speech_task in done:
            return speech_task.result()
        else:
            pass

        await client.abort(request_id)
        aborted = True
        speech_task.cancel()
        raise asyncio.CancelledError
    except asyncio.CancelledError:
        if not aborted:
            await client.abort(request_id)
        else:
            pass
        raise
    finally:
        if not speech_task.done():
            await cancel_task_bounded(speech_task)
        else:
            pass
        if not disconnect_task.done():
            await cancel_task_bounded(disconnect_task)
        else:
            pass


async def cancel_task_bounded(
    task: asyncio.Task[GenerateChunk | SpeechResult | None],
) -> None:
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=HTTP_DISCONNECT_CANCEL_TIMEOUT_S)
    if done:
        await asyncio.gather(*done, return_exceptions=True)
    else:
        task.add_done_callback(discard_cancelled_task_result)


def discard_cancelled_task_result(
    task: asyncio.Task[GenerateChunk | SpeechResult | None],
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


async def abort_and_close_speech_stream(
    client: Client,
    request_id: str,
    stream: AsyncIterator[GenerateChunk],
) -> None:
    try:
        await client.abort(request_id)
    finally:
        await _close_async_iterator_if_supported(stream)
