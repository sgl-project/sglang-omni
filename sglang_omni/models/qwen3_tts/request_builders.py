# SPDX-License-Identifier: Apache-2.0
"""Request mapping helpers for Qwen3-TTS."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypedDict, overload

import numpy as np
import numpy.typing as npt
import torch

from sglang_omni.models.qwen3_tts.payload_types import Qwen3TTSState
from sglang_omni.models.qwen3_tts.reference_encoder_cuda_graph import (
    DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES,
    Qwen3TTSReferenceEncoderCudaGraphRunner,
    ReferenceEncoderGraphStats,
    exact_length_encode,
)
from sglang_omni.models.qwen3_tts.rollout_trace import build_qwen3_tts_rollout_trace
from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSPromptConstants
from sglang_omni.platforms import current_platform
from sglang_omni.preprocessing.cache_key import PromptRowCacheKeys
from sglang_omni.preprocessing.cache_key import hash_bytes as _hash_bytes
from sglang_omni.preprocessing.cache_key import (
    reference_path_cache_key as _reference_path_cache_key,
)
from sglang_omni.proto import StagePayload
from sglang_omni.sampling.seed import (
    SAMPLING_SEED_MASK,
    derive_sampling_seed,
    new_random_sampling_seed,
)
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.pending_text_queue import PendingTextTensorQueue
from sglang_omni.scheduling.reference_encoder import (
    KeyedReferenceEncodeHook,
    ReferenceEncodeService,
)
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.speaker_cache import (
    SpeakerCacheKey,
    get_speaker_artifact_cache,
)
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference
from sglang_omni.utils.device import has_device_streams, supports_device_streams

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
    from sglang.srt.sampling.sampling_params import SamplingParams

    from sglang_omni.models.qwen3_tts.prompt_frontend import Qwen3TTSPromptFrontend
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    PromptModel = Qwen3TTSTalker | Qwen3TTSPromptFrontend
else:
    pass


QWEN3_TTS_DEFAULT_MAX_NEW_TOKENS = 2048
# note (luojiaxuan): The 12Hz codec emits one frame per 80 ms of audio.
QWEN3_TTS_CODEC_FRAMES_PER_S = 12.5
# note (luojiaxuan): Over 4460 natural stops of Qwen3-TTS-12Hz-1.7B-Base, a target text of n tokens never ran longer than 1.38 s + 0.39 s per token; the default budget allows twice that, so speech at half the slowest observed rate still ends at its codec EOS while a runaway on a few words stops within seconds.
QWEN3_TTS_SLOWEST_STOP_S = 1.38
QWEN3_TTS_SLOWEST_STOP_S_PER_TOKEN = 0.39
QWEN3_TTS_BUDGET_MARGIN = 2.0
QWEN3_TTS_TASK_BASE = "Base"
QWEN3_TTS_TASK_CUSTOM_VOICE = "CustomVoice"
QWEN3_TTS_TASK_VOICE_DESIGN = "VoiceDesign"
QWEN3_TTS_DEFAULT_CUSTOM_VOICE = "Vivian"
_QWEN3_TTS_PREPARED_MARKER = "_qwen3_tts_prepared_request"
_QWEN3_TTS_REF_CODE_BATCH_STOP = object()

_GENERATION_FIELDS = (
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "subtalker_dosample",
    "subtalker_temperature",
    "subtalker_top_p",
    "subtalker_top_k",
    "max_new_tokens",
)

# note (luojiaxuan): rollouts sample the full vocabulary unshaped, the distribution their logprobs report.
QWEN3_TTS_ROLLOUT_SAMPLING_DEFAULTS: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "subtalker_temperature": 1.0,
    "subtalker_top_p": 1.0,
    "subtalker_top_k": -1,
}

_QWEN3_TTS_SAMPLING_SEED_MASK = SAMPLING_SEED_MASK


def new_qwen3_tts_sampling_seed() -> int:
    return new_random_sampling_seed()


def normalize_qwen3_tts_seed(seed: object) -> int:
    if isinstance(seed, bool):
        raise ValueError("Qwen3-TTS seed must be an integer")
    else:
        pass
    if isinstance(seed, float) and not seed.is_integer():
        raise ValueError("Qwen3-TTS seed must be an integer")
    else:
        pass
    try:
        normalized = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("Qwen3-TTS seed must be an integer") from exc
    return normalized & _QWEN3_TTS_SAMPLING_SEED_MASK


def derive_qwen3_tts_child_seed(seed: int, label: str) -> int:
    return derive_sampling_seed("qwen3-tts", seed, label)


def derive_qwen3_tts_sampling_seeds(seed: int) -> tuple[int, int]:
    """Split a public request seed into semantic and subtalker sampling seeds."""

    normalized = normalize_qwen3_tts_seed(seed)
    return (
        derive_qwen3_tts_child_seed(normalized, "semantic"),
        derive_qwen3_tts_child_seed(normalized, "subtalker"),
    )


@dataclass(frozen=True)
class SubtalkerSampling:
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int


def resolve_subtalker_sampling(gen_kwargs: Mapping[str, object]) -> SubtalkerSampling:
    """Subtalker sampling from merged generate kwargs, with the fallbacks used
    when the checkpoint ships no generation config."""
    return SubtalkerSampling(
        do_sample=bool(gen_kwargs.get("subtalker_dosample", True)),
        temperature=float(gen_kwargs.get("subtalker_temperature", 0.9)),
        top_p=float(gen_kwargs.get("subtalker_top_p", 1.0)),
        top_k=int(gen_kwargs.get("subtalker_top_k", 50)),
    )


@dataclass(frozen=True)
class Qwen3TTSSampling:
    params: SamplingParams
    temperature: float
    semantic_sampling_seed: int
    subtalker: SubtalkerSampling
    subtalker_sampling_seed: int


def build_qwen3_tts_sampling(
    gen_kwargs: Mapping[str, object],
    *,
    seed: int | None,
    request_generation_kwargs: Mapping[str, object],
    max_new_tokens: int,
    codec_eos_token_id: int,
    vocab_size: int,
) -> Qwen3TTSSampling:
    """The semantic and subtalker sampling of one request; a request seed seeds both, and a greedy request without subtalker options keeps the subtalker greedy too."""
    from sglang.srt.sampling.sampling_params import SamplingParams

    do_sample = bool(gen_kwargs.get("do_sample", True))
    temperature = float(gen_kwargs.get("temperature", 0.9)) if do_sample else 0.0
    if seed is None:
        semantic_sampling_seed = new_qwen3_tts_sampling_seed()
        subtalker_sampling_seed = new_qwen3_tts_sampling_seed()
        # note (ratish): only a request seed takes the seeded draw; the private seed
        # fills this row when it shares a batch with a seeded request.
        request_sampling_seed = None
    else:
        semantic_sampling_seed, subtalker_sampling_seed = (
            derive_qwen3_tts_sampling_seeds(seed)
        )
        request_sampling_seed = semantic_sampling_seed
    params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=float(gen_kwargs.get("top_p", 1.0)),
        top_k=int(gen_kwargs.get("top_k", 50)),
        repetition_penalty=float(gen_kwargs.get("repetition_penalty", 1.05)),
        stop_token_ids=[codec_eos_token_id],
        sampling_seed=request_sampling_seed,
    )
    params.normalize(None)
    params.verify(vocab_size)
    if (
        temperature == 0.0
        and "subtalker_dosample" not in request_generation_kwargs
        and "subtalker_temperature" not in request_generation_kwargs
    ):
        subtalker_kwargs = {**gen_kwargs, "subtalker_dosample": False}
    else:
        subtalker_kwargs = gen_kwargs
    return Qwen3TTSSampling(
        params=params,
        temperature=temperature,
        semantic_sampling_seed=semantic_sampling_seed,
        subtalker=resolve_subtalker_sampling(subtalker_kwargs),
        subtalker_sampling_seed=subtalker_sampling_seed,
    )


@dataclass
class Qwen3TTSSGLangRequestData(SGLangARRequestData):
    """Qwen3-TTS scheduler-owned request state."""

    enforce_request_limits: bool = True
    return_omni_rollout: bool = False
    output_codes: list[torch.Tensor] = field(default_factory=list)
    # note (luojiaxuan): one row [codebooks - 1] per frame of output_codes, filled only with return_logprob.
    subtalker_logprobs: list[torch.Tensor] = field(default_factory=list)
    latest_stream_code_chunk: torch.Tensor | None = None
    codes_ready_event: torch.Event | None = None
    is_first_frame_launched: bool = False
    launched_ref_code: torch.Tensor | None = None
    stream_ref_sent: bool = False
    stream_codec_output: bool = False
    suppress_bootstrap_silence: bool = False
    mask_leading_silence: bool = False
    ref_code: torch.Tensor | None = None
    ref_code_len: int = 0
    speech_input_tokens: int | None = None
    speech_output_tokens: int = 0
    prompt_input_embeds: torch.Tensor | None = None
    semantic_sampling_seed: int = field(default_factory=new_qwen3_tts_sampling_seed)
    subtalker_dosample: bool = True
    subtalker_temperature: float = 0.9
    subtalker_top_p: float = 1.0
    subtalker_top_k: int = 50
    subtalker_sampling_seed: int = field(default_factory=new_qwen3_tts_sampling_seed)
    engine_start_s: float = 0.0
    decode_prep_epoch: int | None = None


@dataclass
class Qwen3TTSPreparedRequest:
    """Heavy Qwen3-TTS preprocessing output consumed by the AR scheduler."""

    state: Qwen3TTSState
    input_ids_list: list[int]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    trailing_text_hidden: torch.Tensor
    ref_code: torch.Tensor | None
    prompt_input_embeds: torch.Tensor
    tts_pad_embed: torch.Tensor
    gen_kwargs: Mapping[str, object]
    ready_event: torch.Event | None = None


@dataclass(kw_only=True)
class Qwen3TTSPreprocessingContext:
    model: PromptModel
    wrapper: Qwen3TTSModel
    prompt_constants: Qwen3TTSPromptConstants
    prompt_row_cache_keys: PromptRowCacheKeys
    # Note (Jiaxin Deng): True when preprocessing runs outside the engine process,
    # so prepared tensors travel in the payload instead of the module registry.
    standalone: bool = False
    # note (luojiaxuan): in-process preprocessing runs its GPU work on this
    # stream so it never queues behind the talker's step on the default
    # stream; the scheduler waits on the per-request event before reading.
    stream: torch.Stream | None = None


_PREPROCESSING_CONTEXT: Qwen3TTSPreprocessingContext | None = None
_PREPARED_REQUESTS: dict[str, Qwen3TTSPreparedRequest] = {}
_ADHOC_REFERENCE_SERVICE_ENTRY: (
    tuple[
        tuple[int, int],
        ReferenceEncodeService[
            Qwen3TTSAdhocReferenceInput,
            tuple[VoicePrompt, str | None],
            CachedVoicePrompt,
        ],
        Qwen3TTSAdhocReferenceHook,
    ]
    | None
) = None
_PREPARED_REQUESTS_LOCK = threading.Lock()


def get_qwen3_tts_preprocessing_context() -> Qwen3TTSPreprocessingContext | None:
    """The engine's prompt model and prompt constants, for stages that build their own prompts."""
    with _PREPARED_REQUESTS_LOCK:
        return _PREPROCESSING_CONTEXT


def set_qwen3_tts_preprocessing_context(
    *,
    model: PromptModel,
    wrapper: Qwen3TTSModel,
    standalone: bool = False,
    device: torch.device | None = None,
    reference_encoder_graph_bucket_frames: Sequence[int] = (
        DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES
    ),
) -> None:
    """Register model objects used by the preprocessing stage."""

    global _PREPROCESSING_CONTEXT
    stream = (
        torch.get_device_module(device).Stream(device=device)
        if device is not None and supports_device_streams(device) and not standalone
        else None
    )
    codec_embedding_weight = model.model.codec_embedding.weight
    # note (ratish): built on the preprocessing stream, which every request's work
    # and ready event follow, so readers on other streams see them complete.
    with (
        (
            torch.get_device_module(stream.device).stream(stream)
            if stream is not None
            else contextlib.nullcontext()
        ),
        torch.no_grad(),
    ):
        prompt_constants = model.build_prompt_constants()
        prompt_row_cache_keys = PromptRowCacheKeys.for_rows(
            row_bytes=int(codec_embedding_weight.shape[-1])
            * codec_embedding_weight.element_size(),
            device=codec_embedding_weight.device,
        )
    with _PREPARED_REQUESTS_LOCK:
        get_qwen3_tts_adhoc_reference_service_locked(
            model,
            wrapper,
            # note (ratish): only Base checkpoints encode references, so the others capture no encoder graphs.
            graph_bucket_frames=(
                reference_encoder_graph_bucket_frames
                if model.tts_model_type == "base"
                else ()
            ),
        )
        _PREPROCESSING_CONTEXT = Qwen3TTSPreprocessingContext(
            model=model,
            wrapper=wrapper,
            prompt_constants=prompt_constants,
            prompt_row_cache_keys=prompt_row_cache_keys,
            standalone=standalone,
            stream=stream,
        )
        _PREPARED_REQUESTS.clear()


def clear_qwen3_tts_preprocessing_context() -> None:
    """Clear Qwen3-TTS preprocessing globals, mainly for tests and reloads."""

    global _ADHOC_REFERENCE_SERVICE_ENTRY
    global _PREPROCESSING_CONTEXT
    with _PREPARED_REQUESTS_LOCK:
        if _ADHOC_REFERENCE_SERVICE_ENTRY is not None:
            _ADHOC_REFERENCE_SERVICE_ENTRY[1].close()
        else:
            pass
        _PREPROCESSING_CONTEXT = None
        _ADHOC_REFERENCE_SERVICE_ENTRY = None
        _PREPARED_REQUESTS.clear()


class Qwen3TTSReferenceEncoderStats(TypedDict):
    codec: ReferenceEncoderGraphStats | None
    speaker: ReferenceEncoderGraphStats | None


def qwen3_tts_reference_encoder_stats() -> Qwen3TTSReferenceEncoderStats | None:
    """Graph stats of the reference encoders preprocessing runs in this process;
    None when nothing here encodes references (only Base checkpoints clone)."""
    with _PREPARED_REQUESTS_LOCK:
        context = _PREPROCESSING_CONTEXT
        entry = _ADHOC_REFERENCE_SERVICE_ENTRY
    if context is None or entry is None:
        return None
    elif context.model.tts_model_type != "base":
        return None
    else:
        pass
    codec_runner = entry[2].ref_code_batcher.graph_runner
    speaker_runner = context.model.speaker_encoder_graph_runner
    return {
        "codec": codec_runner.stats() if codec_runner is not None else None,
        "speaker": speaker_runner.stats() if speaker_runner is not None else None,
    }


def prepared_request_id(payload: StagePayload) -> str | None:
    data = payload.data
    if not isinstance(data, dict):
        return None
    else:
        pass
    marker = data.get(_QWEN3_TTS_PREPARED_MARKER)
    return str(marker) if marker is not None else None


def adopt_prepared_tensors(prepared: Qwen3TTSPreparedRequest) -> None:
    """Order the scheduler's stream after preprocessing and keep its tensors alive."""
    device = prepared.prompt_input_embeds.device
    stream = torch.get_device_module(device).current_stream(device)
    stream.wait_event(prepared.ready_event)
    for tensor in (
        prepared.attention_mask,
        prepared.trailing_text_hidden,
        prepared.ref_code,
        prepared.prompt_input_embeds,
        prepared.tts_pad_embed,
    ):
        if tensor is not None and supports_device_streams(tensor.device):
            tensor.record_stream(stream)
        else:
            pass


def hand_off_to_default_stream(codes: torch.Tensor) -> None:
    """Order the default stream after the talker's stream and keep codes the talker made alive there."""
    if not codes.is_cuda:
        return
    else:
        pass
    talker_stream = torch.cuda.current_stream(codes.device)
    default_stream = torch.cuda.default_stream(codes.device)
    if talker_stream != default_stream:
        default_stream.wait_stream(talker_stream)
        codes.record_stream(default_stream)
    else:
        pass


def is_streaming_codes(data: Qwen3TTSSGLangRequestData) -> bool:
    params = data.stage_payload.request.params
    return (
        data.stream_codec_output
        and isinstance(params, dict)
        and bool(params.get("stream"))
    )


def pop_prepared_qwen3_tts_request(
    payload: StagePayload,
) -> Qwen3TTSPreparedRequest | None:
    """Consume the prepared request referenced by a preprocessed payload."""

    marker_id = prepared_request_id(payload)
    if marker_id is None:
        return None
    else:
        pass
    with _PREPARED_REQUESTS_LOCK:
        prepared = _PREPARED_REQUESTS.pop(marker_id, None)
    if prepared is None:
        raise RuntimeError(
            "Qwen3-TTS preprocessing state is missing for prepared payload "
            f"{marker_id!r}; the AR scheduler must not rebuild it"
        )
    else:
        pass
    return prepared


def cleanup_prepared_qwen3_tts_request(request_id: str) -> None:
    """Drop any prepared Qwen3-TTS handoff state for an aborted request."""

    with _PREPARED_REQUESTS_LOCK:
        _PREPARED_REQUESTS.pop(str(request_id), None)


def build_qwen3_tts_state(
    payload: StagePayload, *, default_stream_codec_output: bool = True
) -> Qwen3TTSState:
    inputs = payload.request.inputs or {}
    params = payload.request.params or {}
    metadata = payload.request.metadata or {}
    tts_params = metadata.get("tts_params")
    if not isinstance(tts_params, dict):
        tts_params = {}
    else:
        pass
    stage_params = params.get("stage_params")
    tts_engine_params = {}
    if isinstance(stage_params, dict) and isinstance(
        stage_params.get("tts_engine"), dict
    ):
        tts_engine_params = stage_params["tts_engine"]
    else:
        pass

    text, references = normalize_qwen3_tts_inputs(inputs)
    speaker_embedding = references[0].get("speaker_embedding") if references else None
    has_reference = has_voice_clone_reference(references, tts_params)
    task_type_raw = tts_params.get("task_type") or params.get("task_type")
    task_type_explicit = task_type_raw is not None and str(task_type_raw).strip() != ""
    # note (Zhifu-Liu): a precomputed embedding replaces the reference audio, so it counts as Base-cloning intent for task inference.
    task_type = normalize_qwen3_tts_task_type(
        task_type_raw,
        has_reference=has_reference or speaker_embedding is not None,
    )
    language = normalize_language(tts_params.get("language") or params.get("language"))
    instructions = resolve_optional_text(
        tts_params.get("instructions")
        or tts_params.get("instruct")
        or params.get("instructions")
        or params.get("instruct")
    )
    ref_audio = None
    ref_text = None
    x_vector_only_mode = False
    non_streaming_mode = resolve_non_streaming_mode(
        params=params,
        tts_params=tts_params,
    )
    stream_codec_output = resolve_stream_codec_output(
        params=params,
        tts_params=tts_params,
        default=default_stream_codec_output,
    )
    voice = normalize_qwen3_tts_voice(
        tts_params.get("voice") or tts_params.get("speaker") or params.get("voice")
    )

    if task_type == QWEN3_TTS_TASK_BASE:
        ref_audio, ref_text = resolve_voice_clone_reference(
            references, tts_params, speaker_embedding=speaker_embedding
        )
        x_vector_only_mode = resolve_x_vector_only_mode(
            params=params,
            tts_params=tts_params,
            ref_text=ref_text,
            speaker_embedding=speaker_embedding,
        )
        if not x_vector_only_mode and not ref_text:
            raise ValueError(
                "Qwen3-TTS Base requires non-empty ref_text unless "
                "x_vector_only_mode is enabled"
            )
        else:
            pass
    elif task_type == QWEN3_TTS_TASK_CUSTOM_VOICE:
        if has_param(tts_params, params, "ref_audio") or references_contain_audio(
            references
        ):
            raise ValueError("Qwen3-TTS CustomVoice does not accept ref_audio")
        else:
            pass
        if has_param(tts_params, params, "ref_text") or references_contain_text(
            references
        ):
            raise ValueError("Qwen3-TTS CustomVoice does not accept ref_text")
        else:
            pass
        if has_param(tts_params, params, "x_vector_only_mode"):
            raise ValueError("Qwen3-TTS CustomVoice does not accept x_vector_only_mode")
        else:
            pass
        voice = voice or QWEN3_TTS_DEFAULT_CUSTOM_VOICE
        # Note (Jiaxin Deng): this is prompt-side text/codec interleaving, not output
        # transport; codec streaming is resolved independently above.
        non_streaming_mode = True
    elif task_type == QWEN3_TTS_TASK_VOICE_DESIGN:
        if has_param(tts_params, params, "ref_audio") or references_contain_audio(
            references
        ):
            raise ValueError("Qwen3-TTS VoiceDesign does not accept ref_audio")
        else:
            pass
        if has_param(tts_params, params, "ref_text") or references_contain_text(
            references
        ):
            raise ValueError("Qwen3-TTS VoiceDesign does not accept ref_text")
        else:
            pass
        if has_param(tts_params, params, "x_vector_only_mode"):
            raise ValueError("Qwen3-TTS VoiceDesign does not accept x_vector_only_mode")
        else:
            pass
        if not instructions:
            raise ValueError("Qwen3-TTS VoiceDesign requires instructions")
        else:
            pass
        voice = None
        non_streaming_mode = True
    else:
        raise AssertionError(f"unhandled Qwen3-TTS task type: {task_type}")

    seed = tts_params["seed"] if "seed" in tts_params else params.get("seed")
    normalized_seed = normalize_qwen3_tts_seed(seed) if seed is not None else None

    generation_kwargs = build_generation_kwargs(
        params,
        tts_engine_params=tts_engine_params,
    )
    suppress_bootstrap_silence = resolve_bootstrap_silence_suppression(
        task_type=task_type,
        voice=voice,
        language=language,
        instructions=instructions,
        stream_codec_output=stream_codec_output,
        params=params,
        tts_params=tts_params,
        generation_kwargs=generation_kwargs,
    )

    return Qwen3TTSState(
        text=text,
        task_type=task_type,
        task_type_explicit=task_type_explicit,
        language=language,
        voice=voice,
        instructions=instructions,
        ref_audio=ref_audio,
        ref_text=ref_text,
        speaker_embedding=speaker_embedding,
        uploaded_voice_name=resolve_optional_text(
            tts_params.get("uploaded_voice_name")
        ),
        uploaded_voice_created_at=(
            int(tts_params["uploaded_voice_created_at"])
            if tts_params.get("uploaded_voice_created_at") is not None
            else None
        ),
        x_vector_only_mode=x_vector_only_mode,
        non_streaming_mode=non_streaming_mode,
        stream_codec_output=stream_codec_output,
        suppress_bootstrap_silence=suppress_bootstrap_silence,
        generation_kwargs=generation_kwargs,
        seed=normalized_seed,
        return_logprob=bool(params.get("return_logprob", False)),
        return_omni_rollout=bool(params.get("return_omni_rollout", False)),
    )


def normalize_qwen3_tts_inputs(inputs: object) -> tuple[str, list[dict[str, object]]]:
    if isinstance(inputs, str):
        return inputs, []
    else:
        pass
    if isinstance(inputs, dict):
        text = inputs.get("text", inputs.get("input", ""))
        references = inputs.get("references") or []
        if not isinstance(references, list):
            raise ValueError("Qwen3-TTS references must be a list")
        else:
            pass
        normalized_references = [
            dict(reference) for reference in references if isinstance(reference, dict)
        ]
        return str(text), normalized_references
    else:
        pass
    return str(inputs) if inputs is not None else "", []


def resolve_voice_clone_reference(
    references: list[dict[str, object]],
    tts_params: dict[str, object],
    *,
    speaker_embedding: list[float] | None,
) -> tuple[object, str | None]:
    reference = references[0] if references else {}
    ref_audio = (
        reference.get("audio_path")
        or reference.get("ref_audio")
        or reference.get("audio")
        or audio_data_uri_from_reference(reference)
        or tts_params.get("ref_audio")
    )
    ref_text = reference.get("text") or tts_params.get("ref_text")
    if ref_audio is None and speaker_embedding is None:
        raise ValueError(
            "Qwen3-TTS Base requires reference audio via ref_audio or "
            "references[0].audio_path, or references[0].speaker_embedding"
        )
    else:
        pass
    return ref_audio, str(ref_text) if ref_text is not None else None


def has_voice_clone_reference(
    references: list[dict[str, object]],
    tts_params: dict[str, object],
) -> bool:
    if references_contain_audio(references) or references_contain_text(references):
        return True
    else:
        pass
    return (
        tts_params.get("ref_audio") is not None
        or tts_params.get("ref_text") is not None
    )


def references_contain_audio(references: list[dict[str, object]]) -> bool:
    return any(
        reference.get(key) is not None
        for reference in references
        for key in ("audio_path", "ref_audio", "audio", "data")
    )


def references_contain_text(references: list[dict[str, object]]) -> bool:
    return any(reference.get("text") is not None for reference in references)


def normalize_qwen3_tts_task_type(
    task_type: object,
    *,
    has_reference: bool,
) -> str:
    if task_type is None or str(task_type).strip() == "":
        return QWEN3_TTS_TASK_BASE if has_reference else QWEN3_TTS_TASK_CUSTOM_VOICE
    else:
        pass
    normalized = str(task_type).replace("_", "").replace("-", "").lower()
    if normalized == "base":
        return QWEN3_TTS_TASK_BASE
    else:
        pass
    if normalized == "customvoice":
        return QWEN3_TTS_TASK_CUSTOM_VOICE
    else:
        pass
    if normalized == "voicedesign":
        return QWEN3_TTS_TASK_VOICE_DESIGN
    else:
        pass
    raise ValueError(
        "Qwen3-TTS task_type must be one of Base, CustomVoice, or VoiceDesign"
    )


def resolve_optional_text(value: object) -> str | None:
    if value is None:
        return None
    else:
        pass
    text = str(value).strip()
    return text or None


def normalize_qwen3_tts_voice(value: object) -> str | None:
    voice = resolve_optional_text(value)
    if voice is None or voice.lower() == "default":
        return None
    else:
        pass
    return voice


def has_param(
    tts_params: dict[str, object],
    params: dict[str, object],
    name: str,
) -> bool:
    return name in tts_params or name in params


def resolve_non_streaming_mode(
    *,
    params: dict[str, object],
    tts_params: dict[str, object],
) -> bool:
    for source in (params, tts_params):
        if "non_streaming_mode" in source:
            return bool(source["non_streaming_mode"])
        else:
            pass
    # note (ratish): the other layout adds the text onto the reference clip's audio rows, where the talker lost its place in 45 of 6,144 short clones against 1 with the whole text first.
    return True


def resolve_stream_codec_output(
    *,
    params: dict[str, object],
    tts_params: dict[str, object],
    default: bool = True,
) -> bool:
    # Note (Jiaxin Deng): non_streaming_mode is still honoured as a fallback so the
    # pre-existing Base escape hatch keeps working; it is not consulted per task
    # type, which is what let CustomVoice/VoiceDesign lose streaming entirely.
    for source in (params, tts_params):
        if "stream_codec_output" in source:
            return bool(source["stream_codec_output"])
        else:
            pass
    for source in (params, tts_params):
        if "non_streaming_mode" in source:
            return not bool(source["non_streaming_mode"])
        else:
            pass
    return default


# note (luojiaxuan): the model deterministically emits one silent bootstrap
# codec frame for these voice/language pairs under shipped-default sampling
# (measured n=2229, Ryan/English 1.7B: first-80ms RMS never above -103 dBFS).
# Extending either set requires an equivalent corpus measurement first.
QWEN3_TTS_BOOTSTRAP_SILENCE_VOICES = frozenset({"ryan"})
QWEN3_TTS_BOOTSTRAP_SILENCE_LANGUAGES = frozenset({"english"})
# note (luojiaxuan): max_new_tokens caps length without touching the first
# frame's sampling distribution, so it stays out of the eligibility gate.
_BOOTSTRAP_SILENCE_SAMPLING_FIELDS = frozenset(
    name for name in _GENERATION_FIELDS if name != "max_new_tokens"
)


def resolve_bootstrap_silence_suppression(
    *,
    task_type: str,
    voice: str | None,
    language: str,
    instructions: str | None,
    stream_codec_output: bool,
    params: dict[str, object],
    tts_params: dict[str, object],
    generation_kwargs: Mapping[str, object],
) -> bool:
    for source in (params, tts_params):
        if "suppress_bootstrap_silence" in source:
            if not bool(source["suppress_bootstrap_silence"]):
                return False
            else:
                pass
            break
        else:
            pass
    if task_type != QWEN3_TTS_TASK_CUSTOM_VOICE:
        return False
    else:
        pass
    if not stream_codec_output:
        return False
    else:
        pass
    if instructions:
        return False
    else:
        pass
    if (voice or "").lower() not in QWEN3_TTS_BOOTSTRAP_SILENCE_VOICES:
        return False
    else:
        pass
    if language.lower() not in QWEN3_TTS_BOOTSTRAP_SILENCE_LANGUAGES:
        return False
    else:
        pass
    if _BOOTSTRAP_SILENCE_SAMPLING_FIELDS.intersection(generation_kwargs):
        return False
    else:
        pass
    return True


def normalize_language(language: object) -> str:
    if language is None or language == "":
        return "auto"
    else:
        pass
    return str(language)


def resolve_x_vector_only_mode(
    *,
    params: dict[str, object],
    tts_params: dict[str, object],
    ref_text: str | None,
    speaker_embedding: list[float] | None,
) -> bool:
    for source in (params, tts_params):
        if "x_vector_only_mode" in source:
            return bool(source["x_vector_only_mode"])
        else:
            pass
    if speaker_embedding is not None:
        return True
    else:
        pass
    return not bool(ref_text)


def text_length_budget(text_tokens: int) -> int:
    """The codec frames a target text of text_tokens tokens may take without an explicit max_new_tokens."""
    return min(
        QWEN3_TTS_DEFAULT_MAX_NEW_TOKENS,
        math.ceil(
            QWEN3_TTS_BUDGET_MARGIN
            * (
                QWEN3_TTS_SLOWEST_STOP_S
                + QWEN3_TTS_SLOWEST_STOP_S_PER_TOKEN * text_tokens
            )
            * QWEN3_TTS_CODEC_FRAMES_PER_S
        ),
    )


def build_generation_kwargs(
    params: Mapping[str, object],
    *,
    tts_engine_params: Mapping[str, object],
) -> dict[str, object]:
    selected_fields: dict[str, object] = {}
    for field in _GENERATION_FIELDS:
        stage_value = tts_engine_params.get(field)
        if stage_value is not None:
            selected_fields[field] = stage_value
            continue
        else:
            pass
        value = params.get(field)
        if value is None:
            continue
        else:
            pass
        selected_fields[field] = value

    generation_kwargs: dict[str, object] = {}
    for field in _GENERATION_FIELDS:
        if field == "max_new_tokens" and field in selected_fields:
            generation_kwargs[field] = int(selected_fields[field])
        elif field in selected_fields:
            generation_kwargs[field] = selected_fields[field]
        else:
            pass
    return generation_kwargs


def build_instruct_id(
    wrapper: "Qwen3TTSModel", instructions: str | None
) -> torch.Tensor | None:
    if not instructions:
        return None
    else:
        pass
    if hasattr(wrapper, "_build_instruct_text"):
        instruct_text = wrapper._build_instruct_text(
            instructions
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    else:
        instruct_text = f"<|im_start|>user\n{instructions}<|im_end|>\n"
    return wrapper._tokenize_texts([instruct_text])[
        0
    ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


def qwen3_tts_uploaded_voice_cache_key(state: Qwen3TTSState) -> SpeakerCacheKey | None:
    if state.uploaded_voice_name is None or state.uploaded_voice_created_at is None:
        return None
    else:
        pass
    mode = "xvec" if state.x_vector_only_mode else "icl"
    return SpeakerCacheKey(
        model_type=f"qwen3_tts_{mode}",
        voice_name=state.uploaded_voice_name,
        voice_version=int(state.uploaded_voice_created_at),
        artifact_kind="voice_clone_prompt",
    )


class OptionalVoicePrompt(TypedDict, total=False):
    ref_code: list[torch.Tensor | None]
    x_vector_only_mode: list[bool]
    reference_audio_frame_count: list[int]


class VoicePrompt(OptionalVoicePrompt):
    ref_spk_embedding: list[torch.Tensor]
    icl_mode: list[bool]


class OptionalCachedVoicePrompt(TypedDict, total=False):
    ref_code: tuple[torch.Tensor, ...]
    reference_audio_frame_count: int


class CachedVoicePrompt(OptionalCachedVoicePrompt):
    artifact_type: Literal["qwen3_tts_voice_clone_prompt"]
    ref_spk_embedding: tuple[torch.Tensor, ...]
    icl_mode: tuple[bool, ...]
    ref_text: str | None


def cacheable_qwen3_tts_voice_prompt(
    voice_clone_prompt: VoicePrompt,
    *,
    ref_text: str | None,
) -> CachedVoicePrompt:
    ref_codes = voice_clone_prompt.get("ref_code")
    artifact: CachedVoicePrompt = {
        "artifact_type": "qwen3_tts_voice_clone_prompt",
        "ref_spk_embedding": tuple(
            cacheable_qwen3_tts_tensor(embedding)
            for embedding in voice_clone_prompt["ref_spk_embedding"]
        ),
        "icl_mode": tuple(bool(value) for value in voice_clone_prompt["icl_mode"]),
        "ref_text": ref_text,
    }
    if ref_codes is not None and all(code is not None for code in ref_codes):
        artifact["ref_code"] = tuple(
            cacheable_qwen3_tts_tensor(code) for code in ref_codes
        )
    else:
        pass
    if "reference_audio_frame_count" in voice_clone_prompt:
        artifact["reference_audio_frame_count"] = voice_clone_prompt[
            "reference_audio_frame_count"
        ][0]
    else:
        pass
    return artifact


def cacheable_qwen3_tts_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu").clone()


@overload
def qwen3_tts_voice_prompt_from_cache(
    artifact: CachedVoicePrompt,
) -> tuple[VoicePrompt, str | None] | None: ...


@overload
def qwen3_tts_voice_prompt_from_cache(
    artifact: Mapping[str, object],
) -> tuple[dict[str, list[object]], str | None] | None: ...


def qwen3_tts_voice_prompt_from_cache(
    artifact: Mapping[str, object],
) -> tuple[VoicePrompt | dict[str, list[object]], str | None] | None:
    if artifact.get("artifact_type") != "qwen3_tts_voice_clone_prompt":
        return None
    else:
        pass
    prompt: dict[str, list[object]] = {
        "ref_spk_embedding": [
            embedding.detach().clone() for embedding in artifact["ref_spk_embedding"]
        ],
        "icl_mode": list(artifact["icl_mode"]),
    }
    if "ref_code" in artifact:
        prompt["ref_code"] = [code.detach().clone() for code in artifact["ref_code"]]
    else:
        pass
    if "reference_audio_frame_count" in artifact:
        prompt["reference_audio_frame_count"] = [
            artifact["reference_audio_frame_count"]
        ]
    else:
        pass
    ref_text = artifact.get("ref_text")
    return prompt, str(ref_text) if ref_text is not None else None


@dataclass(frozen=True)
class Qwen3TTSAdhocReferenceInput:
    ref_audio: object
    ref_text: str | None
    x_vector_only_mode: bool


def new_encode_stream(device: torch.device) -> torch.Stream | None:
    if not supports_device_streams(device):
        return None
    else:
        pass
    return torch.get_device_module(device).Stream(device=device)


def record_ref_code_consumer_stream(ref_code: torch.Tensor) -> torch.Tensor:
    # note (luojiaxuan): reference codes may be allocated on the batcher's
    # private stream; register the consumer stream with the caching allocator
    # so a later batch cannot recycle the block while reads are still queued.
    if isinstance(ref_code, torch.Tensor) and supports_device_streams(ref_code.device):
        ref_code.record_stream(
            torch.get_device_module(ref_code.device).current_stream(ref_code.device)
        )
    else:
        pass
    return ref_code


class Qwen3TTSRefCodeBatcher:
    def __init__(
        self,
        speech_tokenizer: Qwen3TTSTokenizer,
        *,
        max_batch_size: int = 8,
        max_batch_wait_ms: float = 2.0,
        graph_bucket_frames: Sequence[int] = (),
    ) -> None:
        self.speech_tokenizer = speech_tokenizer
        self.encoder = speech_tokenizer.model.encoder
        self.hop = int(speech_tokenizer.model.encode_downsample_rate)
        self.num_quantizers = int(speech_tokenizer.model.encoder_valid_num_quantizers)
        param = next(self.encoder.parameters())
        self.encoder_device = param.device
        self.encoder_dtype = param.dtype
        self.clip_samples = torch.zeros((), dtype=torch.long, device=param.device)
        self.max_batch_size = max(int(max_batch_size), 1)
        self.max_batch_wait_s = max(float(max_batch_wait_ms), 0.0) / 1000.0
        self.encode_stream = new_encode_stream(self.encoder_device)
        self.graph_runner: Qwen3TTSReferenceEncoderCudaGraphRunner | None = None
        if self.encode_stream is not None and graph_bucket_frames:
            if current_platform.supports_graph_captured_host_read():
                self.graph_runner = Qwen3TTSReferenceEncoderCudaGraphRunner(
                    self.encoder,
                    hop=self.hop,
                    num_quantizers=self.num_quantizers,
                    bucket_frames=graph_bucket_frames,
                    stream=self.encode_stream,
                )
                self.graph_runner.capture()
            else:
                logger.info(
                    f"qwen3_tts_reference_encoder_graph resolved=eager "
                    f"platform={current_platform.device_type}: the encoder reads a "
                    f"tensor on the host mid-capture"
                )
        else:
            pass
        self.queue: queue.Queue[object] = queue.Queue()
        self.thread = threading.Thread(
            target=self.run,
            name="qwen3-tts-ref-code",
            daemon=True,
        )
        self.thread.start()

    def close(self) -> None:
        self.queue.put(_QWEN3_TTS_REF_CODE_BATCH_STOP)
        self.thread.join(timeout=5.0)

    def encode(
        self, waveform: str | npt.NDArray[np.generic], sample_rate: int
    ) -> torch.Tensor:
        return record_ref_code_consumer_stream(
            self.submit(waveform, sample_rate).result(timeout=130.0)
        )

    def submit(
        self, waveform: str | npt.NDArray[np.generic], sample_rate: int
    ) -> concurrent.futures.Future[torch.Tensor]:
        future: concurrent.futures.Future[torch.Tensor] = concurrent.futures.Future()
        self.queue.put((waveform, int(sample_rate), future))
        return future

    def drain(self) -> tuple[list[object], bool]:
        first = self.queue.get()
        if first is _QWEN3_TTS_REF_CODE_BATCH_STOP:
            return [], True
        else:
            pass
        batch = [first]
        deadline = time.monotonic() + self.max_batch_wait_s
        shutdown = False
        while len(batch) < self.max_batch_size:
            try:
                remaining = deadline - time.monotonic()
                queued = (
                    self.queue.get(timeout=remaining)
                    if remaining > 0
                    else self.queue.get_nowait()
                )
            except queue.Empty:
                break
            if queued is _QWEN3_TTS_REF_CODE_BATCH_STOP:
                shutdown = True
                break
            else:
                pass
            batch.append(queued)
        return batch, shutdown

    def synchronize_outcomes(
        self, outcomes: dict[int, torch.Tensor | Exception]
    ) -> None:
        # note (luojiaxuan): resolve futures only after the encode kernels
        # finish so consumer threads may use the codes on any stream. Waiting
        # on the dedicated stream's event leaves the default stream, where
        # speaker-embedding kernels run concurrently, untouched.
        if self.encode_stream is not None:
            handoff = torch.get_device_module(self.encoder_device).Event()
            handoff.record(self.encode_stream)
            handoff.synchronize()
            return
        else:
            pass
        accelerator_devices = {
            outcome.device
            for outcome in outcomes.values()
            if not isinstance(outcome, Exception) and outcome.device.type != "cpu"
        }
        for device in accelerator_devices:
            torch.get_device_module(device).current_stream(device).synchronize()

    def encode_waveform(
        self, waveform: str | npt.NDArray[np.generic], sample_rate: int
    ) -> torch.Tensor:
        """Codes (frames, quantizers) of one reference, frames = ceil(samples / hop)."""
        audio = self.speech_tokenizer._normalize_audio_inputs(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            [waveform], sr=sample_rate
        )
        samples = torch.from_numpy(audio[0])
        if samples.numel() == 0:
            # note (ratish): the encoder's tail padding repeats a clip's last step, which an empty clip does not have.
            raise ValueError("Qwen3-TTS reference audio has no samples")
        elif self.graph_runner is not None:
            codes = self.graph_runner.encode(samples)
            if codes is not None:
                return codes
            else:
                pass
        else:
            pass
        frames = -(-samples.numel() // self.hop)
        # note (ratish): whole frames, so the eager encode has the shape the graphs capture; past the ladder a new length costs cuDNN a plan per conv, so lengths round up to the largest bucket.
        if (
            current_platform.is_cuda()
            and self.graph_runner is not None
            and frames > self.graph_runner.bucket_frames[-1]
        ):
            largest_frames = self.graph_runner.bucket_frames[-1]
            padded_frames = -(-frames // largest_frames) * largest_frames
        else:
            padded_frames = frames
        values = torch.zeros(
            (1, 1, padded_frames * self.hop),
            device=self.encoder_device,
            dtype=self.encoder_dtype,
        )
        values[0, 0, : samples.numel()].copy_(samples)
        self.clip_samples.fill_(samples.numel())
        with exact_length_encode(self.encoder, self.clip_samples):
            codes = self.encoder.encode(
                values, num_quantizers=self.num_quantizers, return_dict=True
            ).audio_codes
        return codes[0, :, :frames].transpose(0, 1)

    def run(self) -> None:
        if self.encode_stream is not None:
            # note (ratish): a new thread starts on device 0, and leaving the encode
            # stream switches it back there, which opens a context on that card.
            torch.get_device_module(self.encoder_device).set_device(self.encoder_device)
        else:
            pass
        while True:
            raw_batch, shutdown = self.drain()
            if not raw_batch:
                return
            else:
                pass
            batch = [
                item for item in raw_batch if isinstance(item, tuple) and len(item) == 3
            ]
            outcomes: dict[int, torch.Tensor | Exception] = {}
            encode_stream_ctx = (
                torch.get_device_module(self.encoder_device).stream(self.encode_stream)
                if self.encode_stream is not None
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), encode_stream_ctx:
                for index, (waveform, sample_rate, _) in enumerate(batch):
                    try:
                        outcomes[index] = self.encode_waveform(waveform, sample_rate)
                    except Exception as exc:
                        outcomes[index] = exc
            self.synchronize_outcomes(outcomes)
            for index, (_, _, future) in enumerate(batch):
                outcome = outcomes[index]
                if isinstance(outcome, Exception):
                    future.set_exception(outcome)
                else:
                    future.set_result(outcome)
            if shutdown:
                return
            else:
                pass


class Qwen3TTSAdhocReferenceHook(
    KeyedReferenceEncodeHook[
        Qwen3TTSAdhocReferenceInput,
        tuple[VoicePrompt, str | None],
        CachedVoicePrompt,
    ]
):
    model_id = "qwen3_tts"
    encoder_id = "qwen3_tts_voice_clone_prompt"
    artifact_kind = "qwen3_tts_voice_clone_prompt_adhoc"

    def __init__(
        self,
        *,
        model: PromptModel,
        wrapper: Qwen3TTSModel,
        graph_bucket_frames: Sequence[int] = (),
    ) -> None:
        self.model = model
        self.wrapper = wrapper
        self.ref_code_batcher = Qwen3TTSRefCodeBatcher(
            model.speech_tokenizer,
            graph_bucket_frames=graph_bucket_frames,
        )
        self.model_revision = qwen3_tts_model_revision(model, wrapper)
        self.encoder_config_hash = qwen3_tts_encoder_config_hash(model, wrapper)

    def normalize_input(self, raw_input: object) -> Qwen3TTSAdhocReferenceInput:
        if isinstance(raw_input, Qwen3TTSAdhocReferenceInput):
            return raw_input
        else:
            pass
        if not isinstance(raw_input, Qwen3TTSState):
            raise TypeError("Qwen3-TTS ad-hoc reference input must be a state")
        else:
            pass
        return Qwen3TTSAdhocReferenceInput(
            ref_audio=raw_input.ref_audio,
            ref_text=raw_input.ref_text,
            x_vector_only_mode=raw_input.x_vector_only_mode,
        )

    def close(self) -> None:
        self.ref_code_batcher.close()

    def input_key(self, item: Qwen3TTSAdhocReferenceInput) -> str | None:
        return qwen3_tts_ref_audio_input_key(item.ref_audio)

    def options_key(self, item: Qwen3TTSAdhocReferenceInput) -> str:
        return json.dumps(
            {
                "ref_text": item.ref_text,
                "x_vector_only_mode": bool(item.x_vector_only_mode),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def encode_one(
        self, item: Qwen3TTSAdhocReferenceInput
    ) -> tuple[VoicePrompt, str | None]:
        if not item.x_vector_only_mode and not item.ref_text:
            raise ValueError(
                "ref_text is required when x_vector_only_mode=False (ICL mode)"
            )
        else:
            pass
        with torch.no_grad():
            normalized = self.wrapper._normalize_audio_inputs(
                [item.ref_audio]
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            if len(normalized) != 1:
                raise ValueError("Qwen3-TTS expects exactly one reference audio")
            else:
                pass
            waveform, sample_rate = normalized[0]
            # note(ratish): the codes are only consumed in ICL mode, so x vector
            # mode runs the speaker encoder alone.
            ref_code_future = None
            if not item.x_vector_only_mode:
                ref_code_future = self.ref_code_batcher.submit(waveform, sample_rate)
            else:
                pass
            speaker_waveform = waveform
            speaker_sample_rate = self.model.speaker_encoder_sample_rate
            if sample_rate != speaker_sample_rate:
                import librosa

                speaker_waveform = librosa.resample(
                    y=speaker_waveform.astype("float32"),
                    orig_sr=int(sample_rate),
                    target_sr=speaker_sample_rate,
                )
            else:
                pass
            speaker_embedding = self.model.extract_speaker_embedding(
                audio=speaker_waveform,
                sr=speaker_sample_rate,
            )
            ref_code = (
                record_ref_code_consumer_stream(ref_code_future.result(timeout=130.0))
                if ref_code_future is not None
                else None
            )
        voice_clone_prompt: VoicePrompt = {
            "ref_code": [ref_code],
            "ref_spk_embedding": [speaker_embedding],
            "x_vector_only_mode": [item.x_vector_only_mode],
            "icl_mode": [not item.x_vector_only_mode],
            "reference_audio_frame_count": [
                (
                    math.ceil(
                        len(waveform) / sample_rate * QWEN3_TTS_CODEC_FRAMES_PER_S
                    )
                    if not item.x_vector_only_mode
                    else 0
                )
            ],
        }
        return voice_clone_prompt, item.ref_text

    def store_artifact(
        self, artifact: tuple[VoicePrompt, str | None]
    ) -> CachedVoicePrompt:
        voice_clone_prompt, ref_text = artifact
        return cacheable_qwen3_tts_voice_prompt(
            voice_clone_prompt,
            ref_text=ref_text,
        )

    def load_artifact(
        self, stored: CachedVoicePrompt
    ) -> tuple[VoicePrompt, str | None]:
        cached_prompt = qwen3_tts_voice_prompt_from_cache(stored)
        if cached_prompt is None:
            raise RuntimeError("Qwen3-TTS ad-hoc reference cache entry is invalid")
        else:
            pass
        return cached_prompt


def qwen3_tts_ref_audio_input_key(ref_audio: object) -> str | None:
    if isinstance(ref_audio, str):
        if ref_audio.startswith("data:"):
            return f"data:{_hash_bytes(ref_audio.encode('utf-8'))}"
        else:
            pass
        return _reference_path_cache_key(ref_audio, trust_stat=False)
    else:
        pass
    if isinstance(ref_audio, bytes | bytearray | memoryview):
        return f"bytes:{_hash_bytes(ref_audio)}"
    else:
        pass
    if isinstance(ref_audio, dict):
        data_uri = audio_data_uri_from_reference(ref_audio)
        if data_uri is not None:
            return f"data:{_hash_bytes(data_uri.encode('utf-8'))}"
        else:
            pass
    else:
        pass
    return None


def qwen3_tts_model_revision(model: PromptModel, wrapper: Qwen3TTSModel) -> str:
    processor = getattr(wrapper, "processor", None)
    candidates = (
        getattr(model, "name_or_path", None),
        getattr(
            getattr(model, "config", None), "_name_or_path", None
        ),  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        getattr(getattr(model, "config", None), "name_or_path", None),
        getattr(processor, "name_or_path", None),
        getattr(
            processor, "_name_or_path", None
        ),  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    )
    for candidate in candidates:
        if candidate:
            return str(candidate)
        else:
            pass
    return type(model).__module__ + "." + type(model).__qualname__


def qwen3_tts_encoder_config_hash(model: PromptModel, wrapper: Qwen3TTSModel) -> str:
    processor = getattr(wrapper, "processor", None)
    parts = [
        type(model).__module__ + "." + type(model).__qualname__,
        type(wrapper).__module__ + "." + type(wrapper).__qualname__,
        type(processor).__module__ + "." + type(processor).__qualname__,
        str(getattr(processor, "name_or_path", "")),
        str(
            getattr(processor, "_name_or_path", "")
        ),  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    ]
    return _hash_bytes("|".join(parts).encode("utf-8"))


def get_qwen3_tts_adhoc_reference_service_locked(
    model: PromptModel,
    wrapper: Qwen3TTSModel,
    *,
    graph_bucket_frames: Sequence[int] = (
        DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES
    ),
) -> ReferenceEncodeService[
    Qwen3TTSAdhocReferenceInput,
    tuple[VoicePrompt, str | None],
    CachedVoicePrompt,
]:
    global _ADHOC_REFERENCE_SERVICE_ENTRY
    owner = (id(model), id(wrapper))
    entry = _ADHOC_REFERENCE_SERVICE_ENTRY
    if entry is None or entry[0] != owner:
        if entry is not None:
            entry[1].close()
        else:
            pass
        hook = Qwen3TTSAdhocReferenceHook(
            model=model,
            wrapper=wrapper,
            graph_bucket_frames=graph_bucket_frames,
        )
        service = ReferenceEncodeService(
            hook,
            max_items=256,
            max_bytes=64 * 1024 * 1024,
            timeout_s=130.0,
            log_prefix="Qwen3-TTS ad-hoc reference",
        )
        entry = (owner, service, hook)
        _ADHOC_REFERENCE_SERVICE_ENTRY = entry
    else:
        pass
    return entry[1]


def get_qwen3_tts_adhoc_reference_service(
    model: PromptModel,
    wrapper: Qwen3TTSModel,
) -> ReferenceEncodeService[
    Qwen3TTSAdhocReferenceInput,
    tuple[VoicePrompt, str | None],
    CachedVoicePrompt,
]:
    with _PREPARED_REQUESTS_LOCK:
        return get_qwen3_tts_adhoc_reference_service_locked(model, wrapper)


def normalized_model_type(model: PromptModel) -> str:
    normalized = str(model.tts_model_type or "base").replace("-", "_").strip().lower()
    if normalized == "customvoice":
        return "custom_voice"
    else:
        pass
    if normalized == "voicedesign":
        return "voice_design"
    else:
        pass
    return normalized


def validate_qwen3_tts_model_task(model: PromptModel, state: Qwen3TTSState) -> None:
    model_type = normalized_model_type(model)
    if model_type == "base" and state.task_type != QWEN3_TTS_TASK_BASE:
        if not state.task_type_explicit:
            raise ValueError(
                "Qwen3-TTS Base requires ref_audio or references[0].speaker_embedding; "
                "text-only requests require a CustomVoice or VoiceDesign checkpoint"
            )
        else:
            pass
        raise ValueError(
            f"Qwen3-TTS Base checkpoint does not support {state.task_type}"
        )
    else:
        pass
    if model_type == "custom_voice" and state.task_type != QWEN3_TTS_TASK_CUSTOM_VOICE:
        raise ValueError(
            f"Qwen3-TTS CustomVoice checkpoint does not support {state.task_type}"
        )
    else:
        pass
    if model_type == "voice_design" and state.task_type != QWEN3_TTS_TASK_VOICE_DESIGN:
        raise ValueError(
            f"Qwen3-TTS VoiceDesign checkpoint does not support {state.task_type}"
        )
    else:
        pass


def prepare_qwen3_tts_base_request(
    *,
    state: Qwen3TTSState,
    model: PromptModel,
    wrapper: Qwen3TTSModel,
    prompt_constants: Qwen3TTSPromptConstants,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    speaker_cache = get_speaker_artifact_cache()
    cache_key = qwen3_tts_uploaded_voice_cache_key(state)
    cached_artifact = speaker_cache.get(cache_key) if cache_key is not None else None
    cached_prompt = (
        qwen3_tts_voice_prompt_from_cache(cached_artifact)
        if isinstance(cached_artifact, dict)
        else None
    )
    if state.speaker_embedding is not None:
        speaker_embedding = torch.tensor(state.speaker_embedding, dtype=torch.float32)
        if not bool(torch.isfinite(speaker_embedding.to(model.dtype)).all()):
            raise ValueError(
                "Qwen3-TTS Base does not accept a speaker_embedding with values that "
                f"are not finite in the talker's {model.dtype}"
            )
        else:
            pass
        voice_clone_prompt = {
            "ref_spk_embedding": [speaker_embedding],
            "ref_code": [None],
            "icl_mode": [False],
        }
        ref_text = state.ref_text
    elif cached_prompt is not None:
        voice_clone_prompt, ref_text = cached_prompt
    elif cache_key is None:
        reference_service = get_qwen3_tts_adhoc_reference_service(model, wrapper)
        voice_clone_prompt, ref_text = reference_service.get_or_encode(
            state,
            desc="Qwen3-TTS ad-hoc reference",
        )
    else:
        hook = get_qwen3_tts_adhoc_reference_service(model, wrapper).hook
        voice_clone_prompt, ref_text = hook.encode_one(hook.normalize_input(state))
        speaker_cache.put(
            cache_key,
            cacheable_qwen3_tts_voice_prompt(
                voice_clone_prompt,
                ref_text=ref_text,
            ),
        )

    if state.speech_input_tokens is not None and voice_clone_prompt["icl_mode"][0]:
        reference_frames = voice_clone_prompt.get("reference_audio_frame_count")
        if reference_frames is None:
            reference_codes = voice_clone_prompt["ref_code"][0]
            reference_frame_count = int(reference_codes.shape[0])
        else:
            reference_frame_count = reference_frames[0]
        state.speech_input_tokens += reference_frame_count
    else:
        pass

    input_id = wrapper._tokenize_texts([wrapper._build_assistant_text(state.text)])[
        0
    ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    ref_id = (
        wrapper._tokenize_texts([wrapper._build_ref_text(ref_text)])[
            0
        ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        if ref_text
        else None
    )
    instruct_id = build_instruct_id(wrapper, state.instructions)
    with torch.no_grad():
        return model.build_voice_clone_inputs(
            input_id=input_id,
            ref_id=ref_id,
            voice_clone_prompt=voice_clone_prompt,
            language=state.language,
            non_streaming_mode=state.non_streaming_mode,
            prompt_constants=prompt_constants,
            instruct_id=instruct_id,
        )


def prepare_qwen3_tts_custom_voice_request(
    *,
    state: Qwen3TTSState,
    model: "PromptModel",
    wrapper: "Qwen3TTSModel",
    prompt_constants: Qwen3TTSPromptConstants,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    input_id = wrapper._tokenize_texts([wrapper._build_assistant_text(state.text)])[
        0
    ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    # Note(yzxiao): QwenLM/Qwen3-TTS (qwen-tts 0.1.1) drops 0.6B instructions
    # in its wrapper. Preserve this path's existing prompt passthrough for both
    # sizes; accepting an instruction does not guarantee 0.6B style control.
    instruct_id = build_instruct_id(wrapper, state.instructions)
    with torch.no_grad():
        return model.build_custom_voice_inputs(
            input_id=input_id,
            voice=state.voice or QWEN3_TTS_DEFAULT_CUSTOM_VOICE,
            language=state.language,
            non_streaming_mode=state.non_streaming_mode,
            prompt_constants=prompt_constants,
            instruct_id=instruct_id,
        )


def prepare_qwen3_tts_voice_design_request(
    *,
    state: Qwen3TTSState,
    model: "PromptModel",
    wrapper: "Qwen3TTSModel",
    prompt_constants: Qwen3TTSPromptConstants,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    input_id = wrapper._tokenize_texts([wrapper._build_assistant_text(state.text)])[
        0
    ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    instruct_id = build_instruct_id(wrapper, state.instructions)
    with torch.no_grad():
        return model.build_voice_design_inputs(
            input_id=input_id,
            language=state.language,
            non_streaming_mode=state.non_streaming_mode,
            prompt_constants=prompt_constants,
            instruct_id=instruct_id,
        )


def prepare_qwen3_tts_request(
    payload: StagePayload,
    *,
    model: PromptModel,
    wrapper: Qwen3TTSModel,
    prompt_constants: Qwen3TTSPromptConstants,
    prompt_row_cache_keys: PromptRowCacheKeys,
    default_stream_codec_output: bool = True,
) -> Qwen3TTSPreparedRequest:
    state = build_qwen3_tts_state(
        payload, default_stream_codec_output=default_stream_codec_output
    )

    validate_qwen3_tts_model_task(model, state)
    target_ids = wrapper._tokenize_texts([state.text])[
        0
    ]  # noqa: leading-underscore  # The model wrapper owns text tokenization.
    state.speech_input_tokens = int(target_ids.numel()) if state.text else 0
    tts_params = payload.request.metadata.get("tts_params") or {}
    if not isinstance(tts_params, dict):
        tts_params = {}
    else:
        pass
    instructions = (
        tts_params.get("instructions")
        or tts_params.get("instruct")
        or payload.request.params.get("instructions")
        or payload.request.params.get("instruct")
    )
    if isinstance(instructions, str) and instructions.strip():
        instruction_ids = wrapper._tokenize_texts([instructions])[
            0
        ]  # noqa: leading-underscore  # The model wrapper owns text tokenization.
        state.speech_input_tokens += int(instruction_ids.numel())
    else:
        pass
    # note (ratish): the text budget fitted to Base clones cuts slow CustomVoice and VoiceDesign speech far more often than these tasks run away, so they take the checkpoint's generation_config limit, which the scheduler clamps to the context and the KV pool.
    if (
        "max_new_tokens" in state.generation_kwargs
        or state.task_type != QWEN3_TTS_TASK_BASE
    ):
        generation_kwargs = state.generation_kwargs
    else:
        # note (luojiaxuan): The default budget counts the target text only; reference text and instructions are prompt, not speech.
        generation_kwargs = {
            **state.generation_kwargs,
            "max_new_tokens": text_length_budget(target_ids.shape[-1]),
        }
    if state.return_omni_rollout:
        generation_kwargs = {**QWEN3_TTS_ROLLOUT_SAMPLING_DEFAULTS, **generation_kwargs}
    else:
        pass
    gen_kwargs = wrapper._merge_generate_kwargs(
        **generation_kwargs
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    if state.task_type == QWEN3_TTS_TASK_BASE:
        (
            input_embeds,
            attention_mask,
            trailing_text_hidden,
            ref_code,
        ) = prepare_qwen3_tts_base_request(
            state=state,
            model=model,
            wrapper=wrapper,
            prompt_constants=prompt_constants,
        )
    elif state.task_type == QWEN3_TTS_TASK_CUSTOM_VOICE:
        (
            input_embeds,
            attention_mask,
            trailing_text_hidden,
            ref_code,
        ) = prepare_qwen3_tts_custom_voice_request(
            state=state,
            model=model,
            wrapper=wrapper,
            prompt_constants=prompt_constants,
        )
    elif state.task_type == QWEN3_TTS_TASK_VOICE_DESIGN:
        (
            input_embeds,
            attention_mask,
            trailing_text_hidden,
            ref_code,
        ) = prepare_qwen3_tts_voice_design_request(
            state=state,
            model=model,
            wrapper=wrapper,
            prompt_constants=prompt_constants,
        )
    else:
        raise AssertionError(f"unhandled Qwen3-TTS task type: {state.task_type}")

    codec_embedding_weight = model.model.codec_embedding.weight
    prompt_input_embeds = (
        input_embeds.squeeze(0)
        .detach()
        .to(
            device=codec_embedding_weight.device,
            dtype=codec_embedding_weight.dtype,
        )
    )
    input_ids_list = prompt_row_cache_keys.key_ids(prompt_input_embeds)
    input_ids = torch.tensor(input_ids_list, dtype=torch.long)
    trailing_text_hidden = (
        trailing_text_hidden.squeeze(0)
        .detach()
        .to(
            device=codec_embedding_weight.device,
            dtype=codec_embedding_weight.dtype,
        )
    )
    if ref_code is not None:
        ref_code = ref_code.detach().to(device=codec_embedding_weight.device)
    else:
        pass

    return Qwen3TTSPreparedRequest(
        state=state,
        input_ids_list=input_ids_list,
        input_ids=input_ids,
        attention_mask=attention_mask.detach(),
        trailing_text_hidden=trailing_text_hidden,
        ref_code=ref_code,
        prompt_input_embeds=prompt_input_embeds,
        tts_pad_embed=prompt_constants.feedback_pad_embed,
        gen_kwargs=gen_kwargs,
    )


def bind_preprocessing_thread_device() -> None:
    """Pin a preprocessing pool thread to the device of the preprocessing stream."""
    with _PREPARED_REQUESTS_LOCK:
        context = _PREPROCESSING_CONTEXT
    if context is not None and context.stream is not None:
        # note (ratish): a pool thread starts on device 0, and leaving the stream
        # switches it back there, which opens a context on that card.
        torch.get_device_module(context.stream.device).set_device(context.stream.device)
    else:
        pass


def preprocess_qwen3_tts_payload(
    payload: StagePayload, *, default_stream_codec_output: bool = True
) -> StagePayload:
    """Run Qwen3-TTS prompt/audio preprocessing outside the AR scheduler."""

    with _PREPARED_REQUESTS_LOCK:
        context = _PREPROCESSING_CONTEXT
    if context is None:
        raise RuntimeError(
            "Qwen3-TTS preprocessing context is not initialized; "
            "create_sglang_tts_engine_executor must register it before requests run"
        )
    else:
        pass

    if context.stream is None:
        prepared = prepare_qwen3_tts_request(
            payload,
            model=context.model,
            wrapper=context.wrapper,
            prompt_constants=context.prompt_constants,
            prompt_row_cache_keys=context.prompt_row_cache_keys,
            default_stream_codec_output=default_stream_codec_output,
        )
    else:
        stream_device_module = torch.get_device_module(context.stream.device)
        with stream_device_module.stream(context.stream):
            prepared = prepare_qwen3_tts_request(
                payload,
                model=context.model,
                wrapper=context.wrapper,
                prompt_constants=context.prompt_constants,
                prompt_row_cache_keys=context.prompt_row_cache_keys,
                default_stream_codec_output=default_stream_codec_output,
            )
            prepared.ready_event = stream_device_module.Event()
            prepared.ready_event.record(context.stream)
    if context.standalone:
        return store_prepared_qwen3_tts_payload(payload, prepared)
    else:
        pass
    with _PREPARED_REQUESTS_LOCK:
        _PREPARED_REQUESTS[payload.request_id] = prepared

    data = prepared.state.to_dict()
    data[_QWEN3_TTS_PREPARED_MARKER] = payload.request_id
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=data,
    )


_PREPARED_PAYLOAD_FIELDS = (
    "prepared_prompt_embeds",
    "prepared_text_tail",
    "prepared_ref_code",
    "prepared_pad_embed",
    "prepared_input_ids",
    "prepared_gen_kwargs",
)


def store_prepared_qwen3_tts_payload(
    payload: StagePayload, prepared: Qwen3TTSPreparedRequest
) -> StagePayload:
    """Carry the prepared tensors in the payload for an engine in another process."""

    state = prepared.state
    state.prepared_prompt_embeds = prepared.prompt_input_embeds
    state.prepared_text_tail = prepared.trailing_text_hidden
    state.prepared_ref_code = prepared.ref_code
    state.prepared_pad_embed = prepared.tts_pad_embed
    state.prepared_input_ids = list(prepared.input_ids_list)
    state.prepared_gen_kwargs = dict(prepared.gen_kwargs)
    # Note (Jiaxin Deng): the reference clip is consumed here and read by nothing
    # downstream, so it would otherwise ride every later hop as raw media.
    state.ref_audio = None
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


def load_embedding_rows(
    embeddings: list[torch.Tensor], *, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, ...]:
    """Copy embeddings [rows, hidden] to the talker's device as slices of one tensor, without waiting for the steps its stream has queued."""
    row_counts = [embedding.shape[0] for embedding in embeddings]
    if device.type == "cuda" and all(
        embedding.device.type == "cpu" for embedding in embeddings
    ):
        host_rows = torch.empty(
            (sum(row_counts), embeddings[0].shape[1]), dtype=dtype, pin_memory=True
        )
        torch.cat(embeddings, out=host_rows)
        rows = host_rows.to(device=device, non_blocking=True)
    else:
        rows = torch.cat(
            [embedding.to(device=device, dtype=dtype) for embedding in embeddings]
        )
    return rows.split(row_counts)


def load_prepared_qwen3_tts_request(
    payload: StagePayload, *, model: PromptModel | None, keeps_codes_on_host: bool
) -> Qwen3TTSPreparedRequest | None:
    """Inverse of _store_prepared_qwen3_tts_payload; clears the fields it consumed."""

    data = payload.data
    if not isinstance(data, dict) or data.get("prepared_input_ids") is None:
        return None
    else:
        pass
    state = Qwen3TTSState.from_dict(data)
    codec_embedding_weight = model.model.codec_embedding.weight
    device, dtype = codec_embedding_weight.device, codec_embedding_weight.dtype
    pad_embed = state.prepared_pad_embed
    prompt_input_embeds, trailing_text_hidden, pad_rows = load_embedding_rows(
        [
            state.prepared_prompt_embeds,
            state.prepared_text_tail,
            pad_embed.reshape(1, -1),
        ],
        device=device,
        dtype=dtype,
    )
    tts_pad_embed = pad_rows.reshape(pad_embed.shape)
    if state.prepared_ref_code is None:
        ref_code = None
    else:
        ref_code = state.prepared_ref_code.to(
            device="cpu" if keeps_codes_on_host else device, dtype=torch.long
        )
    input_ids_list = [int(token) for token in state.prepared_input_ids]
    gen_kwargs = dict(state.prepared_gen_kwargs or {})
    for name in _PREPARED_PAYLOAD_FIELDS:
        setattr(state, name, None)
        data.pop(name, None)
    return Qwen3TTSPreparedRequest(
        state=state,
        input_ids_list=input_ids_list,
        input_ids=torch.tensor(input_ids_list, dtype=torch.long),
        attention_mask=torch.ones(
            (1, int(prompt_input_embeds.shape[0])), device=device, dtype=torch.long
        ),
        trailing_text_hidden=trailing_text_hidden,
        ref_code=ref_code,
        prompt_input_embeds=prompt_input_embeds,
        tts_pad_embed=tts_pad_embed,
        gen_kwargs=gen_kwargs,
    )


def build_sglang_qwen3_tts_request(
    payload: StagePayload,
    *,
    model: PromptModel,
    wrapper: object,
    samples_on_device: bool,
) -> Qwen3TTSSGLangRequestData:
    del wrapper

    from sglang.srt.managers.schedule_batch import Req

    prepared = pop_prepared_qwen3_tts_request(payload)
    if prepared is None:
        prepared = load_prepared_qwen3_tts_request(
            payload, model=model, keeps_codes_on_host=samples_on_device
        )
    else:
        pass
    if prepared is None:
        raise RuntimeError(
            "Qwen3-TTS AR request builder requires a payload prepared by "
            "preprocess_qwen3_tts_payload"
        )
    else:
        pass
    if prepared.ready_event is not None:
        adopt_prepared_tensors(prepared)
    else:
        pass

    gen_kwargs = prepared.gen_kwargs
    state = prepared.state
    if state.return_omni_rollout and samples_on_device:
        raise ValueError(
            "Qwen3-TTS rollouts need the host sampling path; launch the server "
            "with --tts_engine.factory.async_decode false"
        )
    else:
        pass
    sampling = build_qwen3_tts_sampling(
        gen_kwargs,
        seed=state.seed,
        request_generation_kwargs=state.generation_kwargs,
        max_new_tokens=int(
            gen_kwargs.get("max_new_tokens", QWEN3_TTS_DEFAULT_MAX_NEW_TOKENS)
        ),
        codec_eos_token_id=int(model.config.codec_eos_token_id),
        vocab_size=int(model.config.vocab_size),
    )
    temperature = sampling.temperature
    sampling_params = sampling.params
    repetition_penalty = sampling_params.repetition_penalty
    if samples_on_device:
        # note (XXXXRT666): the frame kernel applies the penalty; left here, SGLang would keep its own history of host tokens a step late.
        sampling_params.repetition_penalty = 1.0
    else:
        pass

    req = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=prepared.input_ids_list,
        sampling_params=sampling_params,
        eos_token_ids={int(model.config.codec_eos_token_id)},
        vocab_size=int(model.config.vocab_size),
        extra_key="qwen3_tts:prompt:v1",
    )
    req.tokenizer = None
    req._input_embeds_are_projected = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_prompt_only_radix = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_prompt_cache_key = (
        req.extra_key
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    ref_code_len = (
        int(prepared.ref_code.shape[0]) if prepared.ref_code is not None else 0
    )
    subtalker = sampling.subtalker
    data = Qwen3TTSSGLangRequestData(
        input_ids=prepared.input_ids,
        attention_mask=prepared.attention_mask,
        max_new_tokens=int(
            gen_kwargs.get("max_new_tokens", QWEN3_TTS_DEFAULT_MAX_NEW_TOKENS)
        ),
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        return_logprob=state.return_omni_rollout and state.return_logprob,
        return_omni_rollout=state.return_omni_rollout,
        output_ids=req.output_ids,
        req=req,
        ref_code=prepared.ref_code,
        ref_code_len=ref_code_len,
        speech_input_tokens=state.speech_input_tokens,
        prompt_input_embeds=prepared.prompt_input_embeds,
        prefill_input_embeds=prepared.prompt_input_embeds,
        semantic_sampling_seed=sampling.semantic_sampling_seed,
        subtalker_dosample=subtalker.do_sample,
        subtalker_temperature=subtalker.temperature,
        subtalker_top_p=subtalker.top_p,
        subtalker_top_k=subtalker.top_k,
        subtalker_sampling_seed=sampling.subtalker_sampling_seed,
        stream_codec_output=state.stream_codec_output,
        suppress_bootstrap_silence=state.suppress_bootstrap_silence,
        # note (luojiaxuan): only x-vector-only clones start cold; an ICL clone's
        # leading pause continues the reference's trailing pause. A rollout keeps
        # the silence ids so that its logprobs cover the unshaped distribution.
        mask_leading_silence=(
            state.x_vector_only_mode and not state.return_omni_rollout
        ),
        engine_start_s=time.perf_counter(),
    )
    data.pending_text_queue = PendingTextTensorQueue.from_tensor(
        prepared.trailing_text_hidden
    )
    data.tts_pad_embed = prepared.tts_pad_embed
    data.input_embeds_are_projected = True
    data.stage_payload = payload
    return data


def qwen3_tts_finish_reason(data: Qwen3TTSSGLangRequestData) -> str:
    """Normalize the scheduler's terminal state for the semantic decoder."""
    raw = data.finish_reason
    if raw is None and data.req is not None:
        try:
            finished_reason = data.req.finished_reason
        except AttributeError:
            finished_reason = None
        if finished_reason is not None:
            try:
                to_json = finished_reason.to_json
            except AttributeError:
                raw = finished_reason
            else:
                raw = to_json().get("type")
        else:
            pass
    else:
        pass

    if raw is not None:
        normalized = str(raw).lower()
        for known in ("length", "abort", "error"):
            if known in normalized:
                return known
            else:
                pass
        return str(raw)
    else:
        pass

    # note (Junnan Li): the scheduler reason is absent when a stage owns the
    # terminal step, and reaching the budget there is still a length stop.
    max_new_tokens = data.max_new_tokens
    if max_new_tokens is not None and len(data.output_codes) >= int(max_new_tokens):
        return "length"
    else:
        pass
    return "stop"


def apply_sglang_qwen3_tts_result(
    payload: StagePayload,
    data: Qwen3TTSSGLangRequestData,
) -> StagePayload:
    finish_reason = qwen3_tts_finish_reason(data)
    completion_frames = len(data.output_codes)
    if finish_reason == "length":
        logger.info(
            f"qwen3_tts_codec_budget_exhausted request_id={payload.request_id} "
            f"finish_reason={finish_reason} completion_frames={completion_frames}"
        )
    else:
        pass
    code_parts: list[torch.Tensor] = []
    if data.ref_code is not None and data.ref_code_len:
        code_parts.append(data.ref_code.to(dtype=torch.long))
    else:
        pass
    if data.output_codes:
        code_parts.append(torch.stack(data.output_codes, dim=0).to(dtype=torch.long))
    else:
        pass

    if code_parts:
        device = code_parts[0].device
        codes = torch.cat(
            [part.to(device=device, dtype=torch.long) for part in code_parts],
            dim=0,
        )
        # note (ratish): the vocoder's decode and a cross-process send read these on the default stream, which waits for them as when the talker ran there.
        hand_off_to_default_stream(codes)
    else:
        codes = torch.empty((0, 0), dtype=torch.long)

    result: dict[str, object] = {
        "audio_codes": codes,
        "ref_code_len": data.ref_code_len,
        "prompt_tokens": data.ref_code_len,
        "completion_tokens": completion_frames,
        "engine_time_s": time.perf_counter() - data.engine_start_s,
        "sample_rate": 24000,
        "finish_reason": finish_reason,
    }
    if data.speech_input_tokens is not None:
        result["speech_input_tokens"] = data.speech_input_tokens
        result["speech_output_tokens"] = data.speech_output_tokens
    else:
        pass
    if data.return_omni_rollout:
        result["omni_rollout"] = build_qwen3_tts_rollout_trace(
            data.output_ids,
            data.output_codes,
            semantic_logprobs=[logprob for logprob, _ in data.output_token_logprobs],
            subtalker_logprobs=data.subtalker_logprobs,
            should_return_logprobs=data.return_logprob,
            vocab_size=data.req.vocab_size,
        )
    else:
        pass
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=result,
    )


def make_qwen3_tts_scheduler_adapters(
    *, model: PromptModel | None, wrapper: object, samples_on_device: bool
) -> tuple[
    Callable[[StagePayload], Qwen3TTSSGLangRequestData],
    Callable[[Qwen3TTSSGLangRequestData], StagePayload],
    Callable[[str, Qwen3TTSSGLangRequestData, RequestOutput], list[OutgoingMessage]],
]:
    """Build StagePayload <-> SGLang request adapters for Qwen3-TTS."""

    def request_builder(payload: StagePayload) -> Qwen3TTSSGLangRequestData:
        return build_sglang_qwen3_tts_request(
            payload,
            model=model,
            wrapper=wrapper,
            samples_on_device=samples_on_device,
        )

    def result_adapter(data: Qwen3TTSSGLangRequestData) -> StagePayload:
        return apply_sglang_qwen3_tts_result(data.stage_payload, data)

    handed_off_event: torch.Event | None = None

    def stream_output_builder(
        request_id: str,
        data: Qwen3TTSSGLangRequestData,
        req_output: RequestOutput,
    ) -> list[OutgoingMessage]:
        nonlocal handed_off_event
        del req_output
        codes = data.latest_stream_code_chunk
        if codes is None or not is_streaming_codes(data):
            return []
        else:
            pass
        params = data.stage_payload.request.params
        data.latest_stream_code_chunk = None
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        elif codes.ndim != 2:
            raise ValueError(
                f"Qwen3-TTS stream codes must be [Q] or [T, Q], got {tuple(codes.shape)}"
            )
        else:
            pass

        metadata: dict[str, object] = {
            "modality": "audio_codes",
            "stream": True,
            "num_quantizers": int(codes.shape[-1]),
        }
        if not data.stream_ref_sent:
            ref_code = (
                data.ref_code
                if data.launched_ref_code is None
                else data.launched_ref_code
            )
            data.launched_ref_code = None
            ref_code_len = 0
            if ref_code is not None and ref_code.numel() > 0:
                ref_code = ref_code.to(device=codes.device, dtype=torch.long)
                if ref_code.ndim != 2 or ref_code.shape[-1] != codes.shape[-1]:
                    raise ValueError(
                        "Qwen3-TTS reference codes must have shape [T, Q] matching "
                        f"stream codes, got {tuple(ref_code.shape)} and "
                        f"{tuple(codes.shape)}"
                    )
                else:
                    pass
                ref_code_len = int(ref_code.shape[0])
                codes = torch.cat((ref_code, codes), dim=0)
                # note (luojiaxuan): the step's ready event was recorded before
                # this cat, so the prefixed chunk needs its own.
                if has_device_streams(codes.device):
                    data.codes_ready_event = torch.get_device_module(
                        codes.device
                    ).Event()
                    data.codes_ready_event.record()
                else:
                    pass
            else:
                pass
            metadata["ref_code_len"] = ref_code_len
            if INITIAL_CODEC_CHUNK_FRAMES_PARAM in params:
                metadata[INITIAL_CODEC_CHUNK_FRAMES_PARAM] = params[
                    INITIAL_CODEC_CHUNK_FRAMES_PARAM
                ]
            else:
                pass
            if data.suppress_bootstrap_silence:
                metadata["bootstrap_silence_suppression"] = True
            else:
                pass
            data.stream_ref_sent = True
        elif data.is_first_frame_launched and len(data.output_codes) == 2:
            # The vocoder joins a stream's frames on the host, where the first one has now arrived too.
            first_chunk = data.output_codes[0].unsqueeze(0)
            if data.ref_code is not None and data.ref_code.numel() > 0:
                first_chunk = torch.cat((data.ref_code, first_chunk))
            else:
                pass
            metadata["first_chunk_on_host"] = first_chunk.to(dtype=torch.long)
        else:
            pass

        codes = codes.detach().to(dtype=torch.long)
        if data.codes_ready_event is not None:
            # note (luojiaxuan): the vocoder shares this process and reads the
            # chunk on its own stream, so it waits on the event that marks the
            # chunk complete instead of on everything the talker has enqueued.
            metadata["codes_ready_event"] = data.codes_ready_event
            # note (ratish): a step's chunks share its event and snapshot, so a cross-process send's default stream waits once a step.
            if data.codes_ready_event is not handed_off_event:
                hand_off_to_default_stream(codes)
                handed_off_event = data.codes_ready_event
            else:
                pass
        else:
            pass

        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=codes,
                target="vocoder",
                metadata=metadata,
            )
        ]

    return request_builder, result_adapter, stream_output_builder
