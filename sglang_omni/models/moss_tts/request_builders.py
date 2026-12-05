# SPDX-License-Identifier: Apache-2.0
"""Request mapping helpers for MOSS-TTS Delay."""

from __future__ import annotations

import collections
import hashlib
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PretrainedConfig

from sglang_omni.models.moss_tts.hf_loading import (
    MossAudioReference,
    MossDelayReferences,
    MossRequestProcessor,
    MossUserMessage,
)
from sglang_omni.models.moss_tts.payload_types import (
    AUDIO_REPETITION_PENALTY,
    AUDIO_SAMPLING,
    TEXT_SAMPLING,
    MossTTSState,
    resolve_moss_audio_pad_code,
)
from sglang_omni.models.moss_tts.reference_encoder import MossReferenceEncoder
from sglang_omni.proto import StagePayload
from sglang_omni.sampling.seed import derive_sampling_seed, new_random_sampling_seed
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.prepared_request_queue import PreparedRequestQueue
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM
from sglang_omni.scheduling.types import ARRequestData, RequestOutput
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference

if TYPE_CHECKING:
    from sglang_omni.models.moss_tts.sglang_model import MossTTSDelaySGLangModel

else:
    pass


MOSS_TTS_DEFAULT_MAX_NEW_TOKENS = 4096
_MOSS_TTS_PREPARED_MARKER = "_moss_tts_prepared_request"
_TOKEN_PREFIX_RE = re.compile(r"^\$\{token:(\d+)\}")
_TOKEN_PREFIX_START_RE = re.compile(r"^\$\{token:")
_DATA_URI_RE = re.compile(r"^data:audio/[^;,]+;base64,(?P<data>.+)$", re.DOTALL)
_INF_DELAY = -1


def new_moss_tts_sampling_seed() -> int:
    return new_random_sampling_seed()


def derive_moss_tts_sampling_seed(public_seed: int) -> int:
    """Derive a stable per-request sampling seed from a public ``seed``.

    Mirrors the Qwen3-TTS pattern: ``multinomial_with_seed`` combines this
    per-request seed with a per-(step, channel) position, so a row's sampled
    token depends only on its own seed and position -- never on its batch
    neighbours. This makes ``seed`` reproducible at any batch size, not just 1.
    """
    return derive_sampling_seed("moss-tts", int(public_seed))


_GENERATION_FIELDS = (
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "text_temperature",
    "text_top_p",
    "text_top_k",
    "audio_temperature",
    "audio_top_p",
    "audio_top_k",
    "audio_repetition_penalty",
)


@dataclass
class MossTTSSGLangRequestData(ARRequestData):
    """Scheduler-owned request state for MOSS-TTS Delay."""

    enforce_request_limits: bool = True
    req: Req | None = None
    synced: bool = False
    generation_steps: int = 0
    suppress_tokens: list[int] | None = None
    input_embeds_are_projected: bool = False
    stage_payload: StagePayload | None = None
    state: MossTTSState = field(default_factory=MossTTSState)
    model_config: PretrainedConfig | None = None
    prompt_rows: torch.Tensor | None = None
    assistant_prefix_rows: torch.Tensor | None = None
    output_rows: list[torch.Tensor] = field(default_factory=list)
    stream_audio_active: bool = False
    stream_audio_ended: bool = False
    stream_prefix_scanned: bool = False
    stream_output_row_count: int = 0
    stream_row_count: int = 0
    stream_initial_rows: list[torch.Tensor] = field(default_factory=list)
    pending_feedback_queue: collections.deque[torch.Tensor] | list[torch.Tensor] = (
        field(default_factory=collections.deque)
    )
    text_temperature: float = TEXT_SAMPLING.temperature
    text_top_p: float = TEXT_SAMPLING.top_p
    text_top_k: int = TEXT_SAMPLING.top_k
    audio_temperature: float = AUDIO_SAMPLING.temperature
    audio_top_p: float = AUDIO_SAMPLING.top_p
    audio_top_k: int = AUDIO_SAMPLING.top_k
    audio_repetition_penalty: float = AUDIO_REPETITION_PENALTY
    seed: int | None = None
    sampling_seed: int = field(default_factory=new_moss_tts_sampling_seed)
    delay_state: torch.Tensor | None = None
    audio_length: int = 0
    delayed_length: int = _INF_DELAY
    is_audio: bool = False
    # note (rsi): launch-side step counter; under lookahead decode the committed
    # generation_steps lags the launched step by one.
    sampling_steps: int = 0
    # Step that emits audio_end, known once the delay countdown starts; the
    # step after it samples the full text vocabulary. Derived from output_rows.
    audio_end_step: int | None = None
    audio_end_scanned_rows: int = 0
    engine_start_s: float = 0.0


@dataclass
class MossTTSPreparedRequest:
    """Heavy MOSS-TTS preprocessing output consumed by the AR scheduler."""

    state: MossTTSState
    input_ids_list: list[int]
    input_ids: torch.Tensor
    prompt_rows: torch.Tensor
    gen_kwargs: Mapping[str, int | float]


@dataclass
class MossTTSPreprocessingContext:
    processor: MossRequestProcessor[MossDelayReferences]
    reference_encoder: MossReferenceEncoder | None = None


_QUEUE: PreparedRequestQueue[MossTTSPreprocessingContext, MossTTSPreparedRequest] = (
    PreparedRequestQueue()
)
_CONTEXT_LIFECYCLE_LOCK = threading.Lock()


def close_moss_tts_preprocessing_context(
    context: MossTTSPreprocessingContext | None,
) -> None:
    if context is None:
        return
    else:
        pass
    close = getattr(context.reference_encoder, "close", None)
    if callable(close):
        close()
    else:
        pass


def set_moss_tts_preprocessing_context(
    *,
    processor: MossRequestProcessor[MossDelayReferences],
    reference_encoder: MossReferenceEncoder | None = None,
) -> None:
    """Register the upstream MOSS processor used by preprocessing."""

    with _CONTEXT_LIFECYCLE_LOCK:
        previous = _QUEUE.snapshot().context
        _QUEUE.set_context(
            MossTTSPreprocessingContext(
                processor=processor,
                reference_encoder=reference_encoder,
            )
        )
        if previous is not None and previous.reference_encoder is reference_encoder:
            return
        else:
            pass
        close_moss_tts_preprocessing_context(previous)


def clear_moss_tts_preprocessing_context() -> None:
    """Clear MOSS-TTS preprocessing globals, mainly for tests and reloads."""

    with _CONTEXT_LIFECYCLE_LOCK:
        previous = _QUEUE.snapshot().context
        _QUEUE.clear_context()
        close_moss_tts_preprocessing_context(previous)


def cleanup_prepared_moss_tts_request(request_id: str) -> None:
    """Drop any prepared MOSS-TTS handoff for an aborted request.

    Only tombstone (so a pending insert is later dropped) when preprocessing is
    actually in flight; an abort for a request that is not being preprocessed
    leaves nothing behind.
    """

    _QUEUE.abort(str(request_id))


def pop_prepared_moss_tts_request(
    payload: StagePayload,
) -> MossTTSPreparedRequest | None:
    data = payload.data if isinstance(payload.data, dict) else {}
    marker = data.get(_MOSS_TTS_PREPARED_MARKER)
    if marker is None:
        return None
    else:
        pass
    prepared = _QUEUE.pop(str(marker))
    if prepared is None:
        raise RuntimeError(
            "MOSS-TTS preprocessing state is missing for prepared payload "
            f"{marker!r}; the AR scheduler must not rebuild it"
        )
    else:
        pass
    return prepared


def normalize_moss_tts_inputs(inputs: object) -> tuple[str, list[dict[str, object]]]:
    if isinstance(inputs, str):
        return inputs, []
    else:
        pass
    if isinstance(inputs, dict):
        references = inputs.get("references") or []
        if not isinstance(references, list):
            raise ValueError("MOSS-TTS references must be a list")
        else:
            pass
        return str(inputs.get("text", inputs.get("input", ""))), [
            dict(reference) for reference in references if isinstance(reference, dict)
        ]
    else:
        pass
    return str(inputs) if inputs is not None else "", []


def resolve_moss_reference(
    references: list[dict[str, object]],
    tts_params: Mapping[str, object],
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
    return ref_audio, str(ref_text) if ref_text is not None else None


def resolve_optional_text(value: object) -> str | None:
    if value is None:
        return None
    else:
        pass
    text = str(value).strip()
    return text or None


def resolve_token_count(
    text: str,
    params: Mapping[str, object],
    tts_params: Mapping[str, object],
) -> tuple[str, int | None]:
    """Resolve the duration token count and return ``(clean_text, count)``.

    The upstream v1.5 processor takes the duration via ``build_user_message(
    text=..., tokens=...)`` and writes it into the ``- Tokens:`` field, so the
    inline ``${token:N}`` prefix must be stripped out of ``text`` while its value
    becomes ``tokens``. Explicit ``token_count`` / ``duration_tokens`` / ``tokens``
    params and the ``${token:N}`` prefix are all validated as ``> 0``. Other
    markup ([pause Xs], pinyin, IPA, ...) is passed through unchanged.
    """
    for source in (tts_params, params):
        for key in ("token_count", "duration_tokens", "tokens"):
            if source.get(key) is not None:
                value = source[key]
                if isinstance(value, bool):
                    raise ValueError("MOSS-TTS token_count must be an integer")
                else:
                    pass
                count = int(value)
                if count <= 0:
                    raise ValueError("MOSS-TTS token_count must be > 0")
                else:
                    pass
                return text, count
            else:
                pass

    match = _TOKEN_PREFIX_RE.match(text)
    if match:
        count = int(match.group(1))
        if count <= 0:
            raise ValueError("MOSS-TTS ${token:N} count must be > 0")
        else:
            pass
        return text[match.end() :].lstrip(), count
    else:
        pass
    if _TOKEN_PREFIX_START_RE.match(text):
        raise ValueError("MOSS-TTS ${token:N} count must be a positive integer")
    else:
        pass
    return text, None


def build_moss_tts_state(payload: StagePayload) -> MossTTSState:
    inputs = payload.request.inputs or {}
    params = payload.request.params or {}
    metadata = payload.request.metadata or {}
    tts_params = metadata.get("tts_params")
    if not isinstance(tts_params, dict):
        tts_params = {}
    else:
        pass

    text, references = normalize_moss_tts_inputs(inputs)
    ref_audio, ref_text = resolve_moss_reference(references, tts_params)
    language = resolve_optional_text(
        tts_params.get("language") or params.get("language")
    )
    instructions = resolve_optional_text(
        tts_params.get("instructions")
        or tts_params.get("instruct")
        or params.get("instructions")
        or params.get("instruct")
    )
    text, token_count = resolve_token_count(text, params, tts_params)
    return MossTTSState(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        language=language,
        instructions=instructions,
        token_count=token_count,
        generation_kwargs=build_generation_kwargs(params, tts_params=tts_params),
    )


def build_generation_kwargs(
    params: Mapping[str, object],
    *,
    tts_params: Mapping[str, object],
) -> dict[str, int | float]:
    raw_max_new_tokens = params.get("max_new_tokens")
    if raw_max_new_tokens is None:
        max_new_tokens = MOSS_TTS_DEFAULT_MAX_NEW_TOKENS
    elif isinstance(raw_max_new_tokens, bool):
        raise ValueError(
            f"MOSS-TTS max_new_tokens must be an integer, got {raw_max_new_tokens!r}"
        )
    else:
        max_new_tokens = int(raw_max_new_tokens)

    generation_kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        # note (chenyang): the checkpoint's own generate() defaults; greedy
        # (temperature=0) collapses the codec LM into copying the reference
        # audio. Callers may override any field.
        "text_temperature": TEXT_SAMPLING.temperature,
        "audio_temperature": AUDIO_SAMPLING.temperature,
        "text_top_p": TEXT_SAMPLING.top_p,
        "audio_top_p": AUDIO_SAMPLING.top_p,
        "text_top_k": TEXT_SAMPLING.top_k,
        "audio_top_k": AUDIO_SAMPLING.top_k,
        "audio_repetition_penalty": AUDIO_REPETITION_PENALTY,
    }

    if params.get("temperature") is not None:
        generation_kwargs["text_temperature"] = float(params["temperature"])
        generation_kwargs["audio_temperature"] = float(params["temperature"])
    else:
        pass
    if params.get("top_p") is not None:
        generation_kwargs["text_top_p"] = float(params["top_p"])
        generation_kwargs["audio_top_p"] = float(params["top_p"])
    else:
        pass
    if params.get("top_k") is not None:
        generation_kwargs["text_top_k"] = int(params["top_k"])
        generation_kwargs["audio_top_k"] = int(params["top_k"])
    else:
        pass
    if params.get("repetition_penalty") is not None:
        generation_kwargs["audio_repetition_penalty"] = float(
            params["repetition_penalty"]
        )
    else:
        pass

    for source in (tts_params, params):
        for param_name in (
            "text_temperature",
            "text_top_p",
            "text_top_k",
            "audio_temperature",
            "audio_top_p",
            "audio_top_k",
            "audio_repetition_penalty",
        ):
            if source.get(param_name) is not None:
                value = source[param_name]
                generation_kwargs[param_name] = (
                    int(value) if param_name.endswith("top_k") else float(value)
                )
            else:
                pass

    seed = tts_params.get("seed")
    if seed is None:
        seed = params.get("seed")
    else:
        pass
    if seed is not None:
        generation_kwargs["seed"] = seed
    else:
        pass

    validate_moss_tts_generation_kwargs(generation_kwargs)
    return generation_kwargs


def validate_moss_tts_generation_kwargs(kwargs: Mapping[str, object]) -> None:
    """Validate public sampling fields (MOSS uses a custom sampler that bypasses
    SGLang's SamplingParams.verify), raising ValueError on out-of-range values."""
    if int(kwargs["max_new_tokens"]) <= 0:
        raise ValueError(
            f"MOSS-TTS max_new_tokens must be > 0, got {kwargs['max_new_tokens']!r}"
        )
    else:
        pass
    for param_name in ("text_temperature", "audio_temperature"):
        if float(kwargs[param_name]) < 0:
            raise ValueError(
                f"MOSS-TTS {param_name} must be >= 0, got {kwargs[param_name]!r}"
            )
        else:
            pass
    for param_name in ("text_top_p", "audio_top_p"):
        if not 0.0 < float(kwargs[param_name]) <= 1.0:
            raise ValueError(
                f"MOSS-TTS {param_name} must be in (0, 1], got {kwargs[param_name]!r}"
            )
        else:
            pass
    for param_name in ("text_top_k", "audio_top_k"):
        if int(kwargs[param_name]) < -1:
            raise ValueError(
                f"MOSS-TTS {param_name} must be >= -1, got {kwargs[param_name]!r}"
            )
        else:
            pass
    if float(kwargs["audio_repetition_penalty"]) <= 0:
        raise ValueError(
            "MOSS-TTS audio_repetition_penalty must be > 0, got "
            f"{kwargs['audio_repetition_penalty']!r}"
        )
    else:
        pass
    seed = kwargs.get("seed")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError(f"MOSS-TTS seed must be a non-negative integer, got {seed!r}")
    else:
        pass


def build_row_cache_key_ids(rows: torch.Tensor) -> list[int]:
    """Build stable radix-cache token ids for MOSS multi-channel prompt rows."""

    rows = rows.detach().to(dtype=torch.long, device="cpu")
    key_ids: list[int] = []
    for row in rows:
        digest = hashlib.blake2b(row.numpy().tobytes(), digest_size=8).digest()
        key_ids.append(int.from_bytes(digest, "little") & ((1 << 63) - 1))
    return key_ids


def reference_for_processor(
    processor: object,
    ref_audio: MossAudioReference | None,
    reference_encoder: MossReferenceEncoder | None = None,
) -> list[str | torch.Tensor] | None:
    if ref_audio is None:
        return None
    else:
        pass
    if isinstance(ref_audio, os.PathLike):
        ref_audio = os.fsdecode(ref_audio)
    else:
        pass
    if not isinstance(ref_audio, str):
        return [ref_audio]
    else:
        pass
    if reference_encoder is not None:
        return [reference_encoder.encode(ref_audio)]
    else:
        pass
    return [ref_audio]


def build_processor_message(
    processor: MossRequestProcessor[MossDelayReferences],
    state: MossTTSState,
    reference_encoder: MossReferenceEncoder | None = None,
) -> MossUserMessage:
    reference = reference_for_processor(
        processor,
        state.ref_audio,
        reference_encoder,
    )
    return processor.build_user_message(
        text=state.text,
        reference=reference,
        instruction=state.instructions,
        tokens=state.token_count,
        language=state.language,
    )


def prepare_moss_tts_request(
    payload: StagePayload,
    *,
    processor: MossRequestProcessor[MossDelayReferences],
    reference_encoder: MossReferenceEncoder | None = None,
) -> MossTTSPreparedRequest:
    state = build_moss_tts_state(payload)
    message = build_processor_message(processor, state, reference_encoder)
    batch = processor([[message]], mode="generation")
    input_rows = batch["input_ids"]
    if input_rows.ndim != 3 or int(input_rows.shape[0]) != 1:
        raise ValueError(
            "MOSS-TTS processor must return input_ids with shape [1, T, C]"
        )
    else:
        pass
    prompt_rows = input_rows[0].detach().to(dtype=torch.long, device="cpu")
    input_ids_list = build_row_cache_key_ids(prompt_rows)
    return MossTTSPreparedRequest(
        state=state,
        input_ids_list=input_ids_list,
        input_ids=torch.tensor(input_ids_list, dtype=torch.long),
        prompt_rows=prompt_rows,
        gen_kwargs=state.generation_kwargs,
    )


def preprocess_moss_tts_payload(payload: StagePayload) -> StagePayload:
    """Run MOSS-TTS prompt/reference preprocessing outside the AR scheduler."""

    rid = str(payload.request_id)
    context = _QUEUE.begin(rid)
    if context is None:
        raise RuntimeError(
            "MOSS-TTS preprocessing context is not initialized; "
            "create_preprocessing_executor must register it before requests run"
        )
    else:
        pass

    try:
        prepared = prepare_moss_tts_request(
            payload,
            processor=context.processor,
            reference_encoder=context.reference_encoder,
        )
    except BaseException:
        _QUEUE.fail_inflight(rid)
        raise
    # note (Yue Yin): publish fails closed; when it drops the handoff (aborted
    # mid-flight or context reset) skip the marker, so the AR stage never pops a
    # marker whose prepared state no longer exists.
    published = _QUEUE.publish(rid, prepared)

    data = prepared.state.to_dict()
    if published:
        data[_MOSS_TTS_PREPARED_MARKER] = payload.request_id
    else:
        pass
    return StagePayload(
        request_id=payload.request_id, request=payload.request, data=data
    )


def last_equal(rows: torch.Tensor, value: int) -> int:
    matches = (rows[:, 0] == int(value)).nonzero(as_tuple=False).flatten()
    if matches.numel() == 0:
        return -1
    else:
        pass
    return int(matches[-1].item())


def resolve_audio_payload_bounds(
    rows: torch.Tensor, cfg: PretrainedConfig
) -> tuple[int, int] | None:
    text = rows[:, 0].to(dtype=torch.long)
    bos_pos = (text == int(cfg.audio_start_token_id)).nonzero(as_tuple=False)
    if bos_pos.numel() == 0:
        gen_pos = (text == int(cfg.audio_assistant_gen_slot_token_id)).nonzero(
            as_tuple=False
        )
        if gen_pos.numel() == 0:
            return None
        else:
            pass
        start = int(gen_pos[0].item())
    else:
        start = int(bos_pos[0].item()) + 1

    eos_pos = (text[start:] == int(cfg.audio_end_token_id)).nonzero(as_tuple=False)
    if eos_pos.numel() > 0:
        end = start + int(eos_pos[0].item())
    else:
        end_candidates: list[int] = []
        for token_id in (
            int(cfg.audio_assistant_gen_slot_token_id),
            int(cfg.audio_assistant_delay_slot_token_id),
        ):
            matches = (text[start:] == token_id).nonzero(as_tuple=False)
            if matches.numel() > 0:
                end_candidates.append(start + int(matches[-1].item()) + 1)
            else:
                pass
        if not end_candidates:
            return None
        else:
            pass
        end = max(end_candidates)

    n_vq = int(rows.shape[1] - 1)
    if end <= start or end <= start + n_vq:
        return None
    else:
        pass
    return start, end


def moss_stream_metadata(
    data: MossTTSSGLangRequestData,
    *,
    n_vq: int,
) -> dict[str, object]:
    config = data.model_config
    metadata: dict[str, object] = {
        "modality": "audio_codes",
        "stream": True,
        "n_vq": int(n_vq),
        "audio_pad_code": resolve_moss_audio_pad_code(config),
        "sample_rate": int(
            data.state.sample_rate or getattr(config, "sampling_rate", 0) or 24000
        ),
    }
    params = getattr(getattr(data.stage_payload, "request", None), "params", None)
    if (
        isinstance(params, dict)
        and params.get(INITIAL_CODEC_CHUNK_FRAMES_PARAM) is not None
    ):
        metadata[INITIAL_CODEC_CHUNK_FRAMES_PARAM] = params[
            INITIAL_CODEC_CHUNK_FRAMES_PARAM
        ]
    else:
        pass
    return metadata


def collect_moss_stream_rows(
    data: MossTTSSGLangRequestData,
    req_output: RequestOutput | None,
) -> list[torch.Tensor]:
    config = data.model_config
    rows: list[torch.Tensor] = []

    if not data.stream_prefix_scanned:
        prefix = data.assistant_prefix_rows
        if isinstance(prefix, torch.Tensor) and prefix.ndim == 2:
            for row in prefix.unbind(0):
                token = int(row[0].item())
                if token == int(config.audio_start_token_id):
                    data.stream_audio_active = True
                    data.stream_audio_ended = False
                    continue
                else:
                    pass
                if token == int(config.audio_end_token_id):
                    data.stream_audio_active = False
                    data.stream_audio_ended = True
                    continue
                else:
                    pass
                if not data.stream_audio_active and token == int(
                    config.audio_assistant_gen_slot_token_id
                ):
                    data.stream_audio_active = True
                else:
                    pass
                if data.stream_audio_active and not data.stream_audio_ended:
                    rows.append(row[1:].detach().clone())
                else:
                    pass
        else:
            pass
        data.stream_prefix_scanned = True
    else:
        pass

    output_rows = data.output_rows
    start = min(int(data.stream_output_row_count), len(output_rows))
    for index in range(start, len(output_rows)):
        row = output_rows[index]
        token = (
            int(req_output.data)
            if index == len(output_rows) - 1 and req_output.data is not None
            else int(row[0].item())
        )
        if token == int(config.audio_start_token_id):
            data.stream_audio_active = True
            data.stream_audio_ended = False
            continue
        else:
            pass
        if token == int(config.audio_end_token_id):
            data.stream_audio_active = False
            data.stream_audio_ended = True
            continue
        else:
            pass
        if not data.stream_audio_active and token == int(
            config.audio_assistant_gen_slot_token_id
        ):
            data.stream_audio_active = True
        else:
            pass
        if data.stream_audio_active and not data.stream_audio_ended:
            rows.append(row[1:].detach().clone())
        else:
            pass
    data.stream_output_row_count = len(output_rows)
    return rows


class MossTTSStreamOutputBuilder:
    """Group the delayed rows needed before the vocoder can produce a frame."""

    def __call__(
        self,
        request_id: str,
        data: MossTTSSGLangRequestData,
        req_output: RequestOutput | None,
    ) -> list[OutgoingMessage]:
        params = getattr(getattr(data.stage_payload, "request", None), "params", None)
        if not isinstance(params, dict) or not bool(params.get("stream", False)):
            return []
        else:
            pass
        req = data.req
        if req is not None and int(getattr(req, "inflight_middle_chunks", 0) or 0):
            return []
        else:
            pass

        rows = collect_moss_stream_rows(data, req_output)
        if not rows:
            return []
        else:
            pass
        if data.stream_row_count > 0:
            return [self.build_chunk(request_id, data, rows)]
        else:
            pass

        data.stream_initial_rows.extend(rows)
        codebook_count = rows[0].shape[0]
        # note (BraveBeter): The first frame spans one delayed row per codebook.
        if len(data.stream_initial_rows) < codebook_count:
            return []
        else:
            return self.flush(request_id, data)

    def flush(
        self, request_id: str, data: MossTTSSGLangRequestData
    ) -> list[OutgoingMessage]:
        rows = data.stream_initial_rows
        if not rows:
            return []
        else:
            pass
        data.stream_initial_rows = []
        return [self.build_chunk(request_id, data, rows)]

    def build_chunk(
        self,
        request_id: str,
        data: MossTTSSGLangRequestData,
        rows: list[torch.Tensor],
    ) -> OutgoingMessage:
        n_vq = int(rows[0].shape[0])
        if n_vq <= 0 or any(int(row.shape[0]) != n_vq for row in rows):
            raise RuntimeError("MOSS-TTS stream rows have inconsistent codebook widths")
        else:
            pass

        row_index = int(data.stream_row_count)
        data.stream_row_count += len(rows)
        chunk = rows[0] if len(rows) == 1 else torch.stack(rows, dim=0)
        metadata = moss_stream_metadata(data, n_vq=n_vq)
        metadata["row_index"] = row_index
        return OutgoingMessage(
            request_id=request_id,
            type="stream",
            target="vocoder",
            data=chunk,
            metadata=metadata,
        )


def make_moss_tts_stream_output_builder() -> MossTTSStreamOutputBuilder:
    return MossTTSStreamOutputBuilder()


def initialize_generation_state(
    data: MossTTSSGLangRequestData,
    *,
    model: MossTTSDelaySGLangModel | None,
) -> None:
    prompt_rows = data.prompt_rows
    if prompt_rows is None or prompt_rows.numel() == 0:
        return
    else:
        pass
    cfg = model.config
    seq_len = int(prompt_rows.shape[0])
    last_text = int(prompt_rows[-1, 0].item())
    is_continuation = last_text in (
        int(cfg.audio_start_token_id),
        int(cfg.audio_assistant_gen_slot_token_id),
    )
    audio_start_idx = last_equal(prompt_rows, int(cfg.audio_start_token_id))
    data.is_audio = bool(is_continuation and audio_start_idx >= 0)
    data.audio_length = seq_len - audio_start_idx if data.is_audio else 0
    assistant_start_idx = last_equal(prompt_rows, int(cfg.im_start_token_id)) + 3
    assistant_start_idx = max(0, min(assistant_start_idx, seq_len))
    data.assistant_prefix_rows = prompt_rows[assistant_start_idx:].detach().clone()
    data.state.assistant_start_length = int(data.assistant_prefix_rows.shape[0])


def build_sglang_moss_tts_request(
    payload: StagePayload,
    *,
    model: MossTTSDelaySGLangModel,
) -> MossTTSSGLangRequestData:
    prepared = pop_prepared_moss_tts_request(payload)
    if prepared is None:
        raise RuntimeError(
            "MOSS-TTS AR request builder requires a payload prepared by "
            "preprocess_moss_tts_payload"
        )
    else:
        pass

    cfg = model.config
    gen_kwargs = prepared.gen_kwargs
    max_new_tokens = int(
        gen_kwargs.get("max_new_tokens", MOSS_TTS_DEFAULT_MAX_NEW_TOKENS)
    )
    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        stop_token_ids=[int(cfg.im_end_token_id)],
    )
    sampling_params.normalize(None)
    sampling_params.verify(int(cfg.vocab_size_list[0]))

    req = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=prepared.input_ids_list,
        sampling_params=sampling_params,
        eos_token_ids={int(cfg.im_end_token_id)},
        vocab_size=int(cfg.vocab_size_list[0]),
        extra_key="moss_tts:prompt:v1",
    )
    req.tokenizer = None
    req._input_embeds_are_projected = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_prompt_only_radix = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_prompt_cache_key = (
        req.extra_key
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    data = MossTTSSGLangRequestData(
        input_ids=prepared.input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        output_ids=req.output_ids,
        req=req,
        state=prepared.state,
        model_config=cfg,
        prompt_rows=prepared.prompt_rows,
        text_temperature=float(
            gen_kwargs.get("text_temperature", TEXT_SAMPLING.temperature)
        ),
        text_top_p=float(gen_kwargs.get("text_top_p", TEXT_SAMPLING.top_p)),
        text_top_k=int(gen_kwargs.get("text_top_k", TEXT_SAMPLING.top_k)),
        audio_temperature=float(
            gen_kwargs.get("audio_temperature", AUDIO_SAMPLING.temperature)
        ),
        audio_top_p=float(gen_kwargs.get("audio_top_p", AUDIO_SAMPLING.top_p)),
        audio_top_k=int(gen_kwargs.get("audio_top_k", AUDIO_SAMPLING.top_k)),
        audio_repetition_penalty=float(
            gen_kwargs.get(
                "audio_repetition_penalty",
                AUDIO_REPETITION_PENALTY,
            )
        ),
        seed=gen_kwargs.get("seed"),
        sampling_seed=(
            derive_moss_tts_sampling_seed(gen_kwargs["seed"])
            if gen_kwargs.get("seed") is not None
            else new_moss_tts_sampling_seed()
        ),
        engine_start_s=time.perf_counter(),
    )
    data.input_embeds_are_projected = True
    initialize_generation_state(data, model=model)
    data.stage_payload = payload
    return data


def apply_sglang_moss_tts_result(
    payload: StagePayload,
    data: MossTTSSGLangRequestData,
) -> StagePayload:
    state = data.state
    if data.assistant_prefix_rows is None:
        assistant_prefix_rows = torch.empty((0, 0), dtype=torch.long)
    else:
        assistant_prefix_rows = data.assistant_prefix_rows.to(dtype=torch.long)

    if data.output_rows:
        generated_rows = torch.stack(data.output_rows, dim=0).to(dtype=torch.long)
        if assistant_prefix_rows.numel() > 0:
            rows = torch.cat(
                [assistant_prefix_rows.to(generated_rows.device), generated_rows],
                dim=0,
            )
        else:
            rows = generated_rows
        bounds = resolve_audio_payload_bounds(rows, data.model_config)
        if bounds is None:
            payload_rows = rows
        else:
            start, end = bounds
            payload_rows = rows[start:end]
            state.assistant_start_length = 0
        state.delayed_audio_codes = payload_rows[:, 1:].detach().cpu()
    else:
        n_vq = (
            int(data.prompt_rows.shape[1] - 1)
            if data.prompt_rows is not None and data.prompt_rows.ndim == 2
            else 0
        )
        state.delayed_audio_codes = torch.empty((0, n_vq), dtype=torch.long)

    state.prompt_tokens = len(data.input_ids) if data.input_ids is not None else 0
    state.completion_tokens = len(data.output_rows)
    state.engine_time_s = time.perf_counter() - data.engine_start_s
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


def make_moss_tts_scheduler_adapters(*, model: MossTTSDelaySGLangModel | None) -> tuple[
    Callable[[StagePayload], MossTTSSGLangRequestData],
    Callable[[MossTTSSGLangRequestData], StagePayload],
]:
    """Build StagePayload <-> SGLang request adapters for MOSS-TTS."""

    def request_builder(payload: StagePayload) -> MossTTSSGLangRequestData:
        return build_sglang_moss_tts_request(payload, model=model)

    def result_adapter(data: MossTTSSGLangRequestData) -> StagePayload:
        return apply_sglang_moss_tts_result(data.stage_payload, data)

    return request_builder, result_adapter
