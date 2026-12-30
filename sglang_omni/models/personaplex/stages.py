# SPDX-License-Identifier: Apache-2.0
"""Stage factories: preprocessing, Mimi encode, the LM engine, decode and code2wav,
for recordings and for full-duplex sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sentencepiece import SentencePieceProcessor

from sglang_omni.models.personaplex.architecture import (
    DEFAULT_AUDIO_TEMPERATURE,
    DEFAULT_AUDIO_TOP_K,
    MIMI_WEIGHTS_GLOB,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
)
from sglang_omni.models.personaplex.code2wav_stream import (
    PersonaPlexCode2WavScheduler,
    trim_to_caller,
)
from sglang_omni.models.personaplex.components.mimi import MimiCodec
from sglang_omni.models.personaplex.components.mimi_loader import (
    load_mimi_codec,
    resolve_mimi_weights,
)
from sglang_omni.models.personaplex.config import (
    DEFAULT_LM_MAX_RUNNING_REQUESTS,
    PREPROCESSING_STAGE,
)
from sglang_omni.models.personaplex.engine_builder import (
    PersonaPlexEngineBuilder,
    PersonaPlexSessionEngineBuilder,
)
from sglang_omni.models.personaplex.mimi_decode_graph import MimiDecodeSlots
from sglang_omni.models.personaplex.mimi_encode_graph import capture_mimi_encoders
from sglang_omni.models.personaplex.payload_types import PersonaPlexState
from sglang_omni.models.personaplex.prompts import (
    DEFAULT_TEXT_PROMPT,
    DEFAULT_VOICE,
    VoicePrompt,
    decode_text,
    is_moshi_checkpoint,
    load_text_tokenizer,
    load_voice_prompt,
    pad_to_whole_frames,
    resolve_voice_path,
    tokenize_text_prompt,
)
from sglang_omni.models.personaplex.request_builders import stage_request_params
from sglang_omni.models.personaplex.sampling import AudioSampling
from sglang_omni.models.personaplex.session_hooks import (
    FRAMES_PER_UNIT,
    Code2WavHooks,
    MimiEncodeHooks,
    PreprocessingHooks,
    PromptPreparer,
    encode_waveform,
)
from sglang_omni.models.personaplex.timeline import no_codes
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.preprocessing.cache_key import reference_path_cache_key
from sglang_omni.preprocessing.transcription import (
    police_request_audio,
    resolve_audio_source,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.stage_cache import StageOutputCache, value_size_bytes
from sglang_omni.utils.audio import load_audio
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.cpu import shorten_scheduler_slice
from sglang_omni.utils.device import resolve_concrete_device

# note (jli2786): Client-selected voice paths can otherwise grow the cache without bound.
VOICE_PROMPT_CACHE_MAX_BYTES = 512 * 1024**2


def load_channels(source: str | bytes, *, source_name: str) -> np.ndarray:
    """Any sample rate in, [channels, samples] float32 at 24 kHz out."""
    return load_audio(
        source, source_name=source_name, target_sample_rate=SAMPLE_RATE, mono=False
    )


def caller_audio_source(payload: StagePayload) -> str | bytes:
    """The caller recording: an audio_path-style input, or the one entry of
    audios that chat completions sends."""
    inputs = payload.request.inputs
    if isinstance(inputs, dict) and inputs.get("audios"):
        audios = inputs["audios"]
        if len(audios) != 1:
            raise ValueError(
                f"PersonaPlex takes one caller recording, got {len(audios)} audios"
            )
        else:
            pass
        return audios[0]
    else:
        pass
    return resolve_audio_source(payload)


def prompt_preparer(
    model_dir: Path,
    tokenizer: SentencePieceProcessor,
    *,
    voice_prompt_cache_bytes: int,
) -> PromptPreparer:
    """The role prompt and voice a request asks for, as the LM's prompt state;
    a Moshi checkpoint takes neither."""
    moshi = is_moshi_checkpoint(model_dir)

    def voice_prompt_size(prompt: VoicePrompt) -> int:
        return value_size_bytes((prompt.embeddings, prompt.tail_codes, prompt.waveform))

    def voice_prompt_key(path: Path) -> str | None:
        content_key = reference_path_cache_key(path)
        return f"{path}:{content_key}" if content_key is not None else None

    voice_prompt_cache = StageOutputCache(
        max_bytes=voice_prompt_cache_bytes,
        size_fn=voice_prompt_size,
        name="voice_prompt",
    )

    def prepare_prompt(request: OmniRequest) -> PersonaPlexState:
        params = stage_request_params(request.params, PREPROCESSING_STAGE)
        if moshi:
            for name in ("voice", "text_prompt", "instructions"):
                if params.get(name):
                    raise ValueError(
                        f"Moshi takes no {name}: its conversations start without a prompt"
                    )
                else:
                    pass
            return PersonaPlexState(moshi=True)
        else:
            pass
        state = PersonaPlexState()
        text_prompt = params.get(
            "text_prompt", params.get("instructions", DEFAULT_TEXT_PROMPT)
        )
        state.text_prompt_ids = tokenize_text_prompt(tokenizer, text_prompt)

        voice = params.get("voice", DEFAULT_VOICE)
        if voice:
            path = resolve_voice_path(model_dir, str(voice))
            key = voice_prompt_key(path) if voice_prompt_cache_bytes else None
            prompt = voice_prompt_cache.get(key)
            if prompt is None:
                prompt = load_voice_prompt(
                    path,
                    load_audio=lambda source: load_channels(
                        source, source_name="PersonaPlex voice"
                    ),
                )
                if key is not None and voice_prompt_key(path) == key:
                    voice_prompt_cache.put(key, prompt)
                else:
                    pass
            else:
                pass
            state.voice_frames = prompt.frames
            state.voice_embeddings = prompt.embeddings
            state.voice_tail_codes = prompt.tail_codes
            state.voice_waveform = prompt.waveform
        else:
            pass
        return state

    return prepare_prompt


def create_preprocessing_executor(
    model_path: str, **_
) -> SimpleScheduler[StagePayload, StagePayload]:
    model_dir = Path(resolve_model_path(model_path))
    prepare_prompt = prompt_preparer(
        model_dir,
        load_text_tokenizer(model_dir),
        voice_prompt_cache_bytes=VOICE_PROMPT_CACHE_MAX_BYTES,
    )

    def preprocess(payload: StagePayload) -> StagePayload:
        # Note (wilsonzheng0327): Channel 0, not a downmix: in a two-party recording the
        # agent is on channel 1.
        channels = load_channels(
            police_request_audio(caller_audio_source(payload)),
            source_name="PersonaPlex",
        )
        caller = torch.as_tensor(channels[0], dtype=torch.float32)

        state = prepare_prompt(payload.request)
        state.num_samples = int(caller.shape[-1])
        state.waveform = pad_to_whole_frames(caller)
        payload.data = state.to_dict()
        return payload

    return SimpleScheduler(preprocess)


def create_session_preprocessing_executor(
    model_path: str,
    *,
    max_open_sessions: int,
    voice_prompt_cache_bytes: int = VOICE_PROMPT_CACHE_MAX_BYTES,
) -> SessionScheduler:
    prepare_session_process()
    model_dir = Path(resolve_model_path(model_path))
    prepare_prompt = prompt_preparer(
        model_dir,
        load_text_tokenizer(model_dir),
        voice_prompt_cache_bytes=voice_prompt_cache_bytes,
    )
    return SessionScheduler(
        PreprocessingHooks(prepare_prompt), max_open_sessions=max_open_sessions
    )


def prepare_session_process() -> None:
    """Keep the stage's device waits short when other work shares its CPUs."""
    if current_platform.is_xpu():
        shorten_scheduler_slice()
    else:
        pass


def load_codec(
    model_path: str,
    *,
    device: str | None,
    gpu_id: int | None,
    mode: Literal["encode", "decode"],
) -> tuple[MimiCodec, torch.device]:
    device = resolve_concrete_device(device, gpu_id)
    weights = resolve_mimi_weights(resolve_model_path(model_path), MIMI_WEIGHTS_GLOB)
    return load_mimi_codec(weights, device=device, mode=mode), device


def create_mimi_encode_executor(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None, **_
) -> SimpleScheduler[StagePayload, StagePayload]:
    codec, device = load_codec(model_path, device=device, gpu_id=gpu_id, mode="encode")

    def encode(payload: StagePayload) -> StagePayload:
        state = PersonaPlexState.from_dict(payload.data)
        if state.waveform is not None:
            # note (Chen Cheng): Moshi never reads the first frame, so a
            # recording is encoded after it, as a session is.
            waveform = (
                state.waveform[SAMPLES_PER_FRAME:] if state.moshi else state.waveform
            )
            state.user_codes = (
                encode_waveform(codec, device, waveform)
                if waveform.numel()
                else no_codes()
            )
            state.waveform = None
        else:
            pass
        if state.voice_waveform is not None:
            state.voice_codes = encode_waveform(codec, device, state.voice_waveform)
            state.voice_waveform = None
        else:
            pass
        payload.data = state.to_dict()
        return payload

    return SimpleScheduler(encode)


def create_session_mimi_encode_executor(
    model_path: str,
    *,
    max_open_sessions: int,
    max_concurrency: int = 1,
    overlaps_units: bool = False,
    emits_caller_frames: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    """Each session encodes on its own streaming state; max_concurrency sessions'
    units encode at once."""
    prepare_session_process()
    codec, device = load_codec(model_path, device=device, gpu_id=gpu_id, mode="encode")
    return SessionScheduler(
        MimiEncodeHooks(
            codec,
            device,
            capture_mimi_encoders(codec, num_sessions=max_open_sessions),
            overlaps_units=overlaps_units,
            emits_caller_frames=emits_caller_frames,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=max_concurrency,
    )


def create_lm_executor(
    model_path: str,
    *,
    enable_async_decode: bool,
    dtype: str | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    context_length: int | None = None,
    depformer_cuda_graph_batch_sizes: list[int],
    server_args_overrides: dict[str, object] | None = None,
    **overrides: object,
) -> OmniScheduler[SGLangARRequestData]:
    server_args_overrides = {**overrides, **(server_args_overrides or {})}
    # Note (wilsonzheng0327): The shim config is written before the engine reads its
    # overrides, so an engine context_length must reach the builder too.
    context_length = server_args_overrides.get("context_length", context_length)
    builder = PersonaPlexEngineBuilder(
        max_running_requests=DEFAULT_LM_MAX_RUNNING_REQUESTS,
        context_length=context_length,
        enable_async_decode=enable_async_decode,
        depformer_cuda_graph_batch_sizes=depformer_cuda_graph_batch_sizes,
        depformer_cuda_graph_sampling=AudioSampling(
            DEFAULT_AUDIO_TEMPERATURE, DEFAULT_AUDIO_TOP_K
        ),
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype or "bfloat16",
        server_args_overrides=server_args_overrides or None,
    )


def create_session_lm_executor(
    model_path: str,
    *,
    depformer_cuda_graph_batch_sizes: list[int],
    audio_temperature: float,
    audio_top_k: int,
    dtype: str | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    context_length: int | None = None,
    server_args_overrides: dict[str, object] | None = None,
    **overrides: object,
) -> OmniScheduler[SGLangARRequestData]:
    prepare_session_process()
    server_args_overrides = {**overrides, **(server_args_overrides or {})}
    builder = PersonaPlexSessionEngineBuilder(
        tokenizer=load_text_tokenizer(resolve_model_path(model_path)),
        context_length=server_args_overrides.get("context_length", context_length),
        # Note (Junnan Li): A unit decodes one or two frames, so async
        # lookahead past it would only be discarded.
        enable_async_decode=False,
        depformer_cuda_graph_batch_sizes=depformer_cuda_graph_batch_sizes,
        depformer_cuda_graph_sampling=AudioSampling(audio_temperature, audio_top_k),
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype or "bfloat16",
        server_args_overrides=server_args_overrides or None,
    )


def create_decode_executor(
    model_path: str, **_
) -> SimpleScheduler[StagePayload, StagePayload]:
    """Turn the frame-locked text stream into the reply text."""
    tokenizer = load_text_tokenizer(resolve_model_path(model_path))

    def detokenize(payload: StagePayload) -> StagePayload:
        state = PersonaPlexState.from_dict(payload.data)
        payload.data = {"text": decode_text(tokenizer, state.text_ids)}
        return payload

    return SimpleScheduler(detokenize)


def create_code2wav_executor(
    model_path: str,
    *,
    num_decode_slots: int,
    max_batch_size: int,
    max_graph_frames: int,
    chunk_ramp_frames: list[int],
    device: str | None = None,
    gpu_id: int | None = None,
    **_,
) -> PersonaPlexCode2WavScheduler:
    """Whole-reply decode, plus streaming decode on num_decode_slots resident
    states, up to max_batch_size streams per step, with device graphs for
    chunks of up to max_graph_frames frames."""
    codec, device = load_codec(model_path, device=device, gpu_id=gpu_id, mode="decode")

    @torch.inference_mode()
    def decode(payload: StagePayload) -> StagePayload:
        """Render a whole reply at once, for a request that never streamed."""
        state = PersonaPlexState.from_dict(payload.data)
        codes = state.codes
        if codes is None or codes.shape[0] == 0:
            waveform = torch.zeros(0)
        else:
            waveform = codec.decode(codes.to(device=device, dtype=torch.long).T[None])[
                0, 0
            ].cpu()
        payload.data = audio_waveform_payload(
            trim_to_caller(waveform, state.num_samples),
            sample_rate=SAMPLE_RATE,
            modality="audio",
            source_hint="PersonaPlex",
        )
        return payload

    decode_slots = MimiDecodeSlots(
        codec,
        num_slots=num_decode_slots,
        max_batch_size=max_batch_size,
        max_graph_frames=max_graph_frames,
        max_chunk_frames=max(chunk_ramp_frames),
    )
    return PersonaPlexCode2WavScheduler(
        decode_slots, compute_fn=decode, chunk_ramp_frames=chunk_ramp_frames
    )


def create_session_code2wav_executor(
    model_path: str,
    *,
    max_open_sessions: int,
    max_graph_frames: int = max(FRAMES_PER_UNIT),
    relays_agent_frames: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    """Every open session holds a decode slot, and one step decodes every ready
    session whose unit has as many frames, with device graphs for units of up to
    max_graph_frames frames (0 turns the graphs off)."""
    prepare_session_process()
    codec, _ = load_codec(model_path, device=device, gpu_id=gpu_id, mode="decode")
    decode_slots = MimiDecodeSlots(
        codec,
        num_slots=max_open_sessions,
        max_batch_size=max_open_sessions,
        max_graph_frames=max_graph_frames,
        max_chunk_frames=max(FRAMES_PER_UNIT),
    )
    return SessionScheduler(
        Code2WavHooks(decode_slots, relays_agent_frames=relays_agent_frames),
        max_open_sessions=max_open_sessions,
    )


__all__ = [
    "create_code2wav_executor",
    "create_decode_executor",
    "create_lm_executor",
    "create_mimi_encode_executor",
    "create_preprocessing_executor",
    "create_session_code2wav_executor",
    "create_session_lm_executor",
    "create_session_mimi_encode_executor",
    "create_session_preprocessing_executor",
]
