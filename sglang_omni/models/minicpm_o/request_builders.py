# SPDX-License-Identifier: Apache-2.0
"""Encoder and thinker request adapters for MiniCPM-o."""

from __future__ import annotations

import numbers
import uuid
from array import array
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import xxhash
from sglang.srt.managers.req_types import MultimodalInputs

from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
)
from sglang_omni.models.minicpm_o.payload_types import (
    MiniCPMOPipelineState,
    ThinkerOutput,
)
from sglang_omni.models.minicpm_o.routing import (
    DECODE_STAGE,
    THINKER_STAGE,
    payload_with_state,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.types import (
    BeamSearchSettings,
    RequestOutput,
    parse_beam_diversity_mode,
    parse_beam_early_stopping,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
else:
    pass


def resolve_sampling_seed(params: Mapping[str, object]) -> int | None:
    for key in ("seed", "sampling_seed"):
        value = params.get(key)
        if value is not None:
            return int(value)
        else:
            pass
    return None


@dataclass(kw_only=True)
class EncoderRequestData:
    """Prepared inputs for one encoder stage forward."""

    model_inputs: dict[str, object]
    cache_key: str | None = None
    skip_result: dict[str, torch.Tensor] | None = None


def build_encoder_request(
    state: MiniCPMOPipelineState, *, stage_name: str
) -> EncoderRequestData:
    inputs = state.encoder_inputs.get(stage_name)
    if not isinstance(inputs, dict) or not inputs:
        return EncoderRequestData(model_inputs={}, skip_result={})
    else:
        pass
    cache_key = inputs.get("cache_key")
    cached_result = inputs.get("cached_result")
    model_inputs = {
        k: v
        for k, v in inputs.items()
        if k not in ("cache_key", "_active", "cached_result")
    }
    return EncoderRequestData(
        model_inputs=model_inputs,
        cache_key=str(cache_key) if cache_key is not None else None,
        # A result resolved during preprocessing bypasses the forward the same way.
        skip_result=cached_result if isinstance(cached_result, dict) else None,
    )


def canvas_special_tokens(
    tokenizer: PreTrainedTokenizerBase | None,
) -> CanvasSpecialTokens | None:
    """Return the token ids canvas positions key on, or None when the tokenizer lacks them."""
    if tokenizer is None:
        return None
    else:
        pass
    ids: dict[str, int] = {}
    for field, token in (
        ("image_start", "<image>"),
        ("image_end", "</image>"),
        ("slice_start", "<slice>"),
        ("slice_end", "</slice>"),
    ):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == tokenizer.unk_token_id or token_id < 0:
            return None
        else:
            ids[field] = int(token_id)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    newline_id = (
        int(newline[0]) if isinstance(newline, (list, tuple)) and newline else None
    )
    return CanvasSpecialTokens(**ids, newline=newline_id)


def apply_mm_pad_values(
    input_ids: torch.Tensor,
    *,
    mm_inputs: Mapping[str, object],
    model_inputs: dict[str, object],
    vocab_size: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Replace shared placeholder ids with cache-key-derived modality ids."""
    pad_values: dict[str, int] = {}
    empty = torch.empty(0, dtype=torch.long)
    # note (MayDomine): the shared runner reads positions for all three modalities.
    mm_positions: dict[str, torch.Tensor] = {
        "image": empty,
        "video": empty,
        "audio": empty,
    }
    has_any = False
    input_ids = input_ids.clone()
    for modality in ("image", "audio"):
        info = mm_inputs.get(modality)
        if not isinstance(info, dict):
            continue
        else:
            pass
        bounds = info.get("bounds")
        if bounds is None or bounds.numel() == 0:
            continue
        else:
            pass
        positions = torch.cat(
            [torch.arange(int(start), int(end)) for start, end in bounds]
        )
        has_any = True
        cache_key = str(info.get("cache_key") or modality)
        h = xxhash.xxh3_64(cache_key.encode()).intdigest()
        pad_val = vocab_size + h % (1 << 62)
        pad_values[modality] = pad_val
        input_ids[positions] = pad_val
        mm_positions[modality] = positions
    if not has_any:
        return input_ids, None
    else:
        pass
    model_inputs["pad_values"] = pad_values
    return input_ids, mm_positions


def build_sglang_thinker_request(
    state: MiniCPMOPipelineState,
    *,
    params: Mapping[str, object],
    tokenizer: PreTrainedTokenizerBase,
    vocab_size: int,
    request_id: str | None = None,
    canvas_mrope: bool = False,
) -> SGLangARRequestData:
    """Build a thinker request with sampling parameters and media embeddings."""
    from sglang.srt.sampling.sampling_params import SamplingParams

    from sglang_omni.scheduling.sglang_backend.request_data import (
        SGLangARRequestData,
        ThinkerRequest,
        validate_prompt_token_ids,
    )

    prompt = state.prompt
    input_ids = prompt["input_ids"]
    validate_prompt_token_ids(input_ids, vocab_size)
    attention_mask = prompt.get("attention_mask")

    thinker_inputs = state.thinker_inputs or {}
    model_inputs = thinker_inputs.get("model_inputs")
    if model_inputs is None:
        model_inputs = {}
    elif not isinstance(model_inputs, dict):
        raise TypeError("MiniCPM-o thinker model_inputs must be a dict when provided")
    else:
        model_inputs = dict(model_inputs)

    known_tts_output_ids = prompt.get("known_tts_output_ids")
    max_new_tokens = (
        1 if known_tts_output_ids is not None else params.get("max_new_tokens", 2048)
    )
    raw_beam_width = params.get("beam_width")
    if raw_beam_width is None:
        raw_beam_width = params.get("num_beams")
    else:
        pass
    raw_diversity_rate = params.get("beam_search_diversity_rate")
    raw_beam_length_penalty = params.get("beam_search_length_penalty")
    if raw_beam_width is not None and (
        isinstance(raw_beam_width, bool)
        or not isinstance(raw_beam_width, numbers.Integral)
    ):
        raise ValueError(f"beam_width must be an integer, got {raw_beam_width!r}")
    elif raw_diversity_rate is not None and (
        isinstance(raw_diversity_rate, bool)
        or not isinstance(raw_diversity_rate, numbers.Real)
    ):
        raise ValueError(
            "beam_search_diversity_rate must be a number, "
            f"got {raw_diversity_rate!r}"
        )
    elif raw_beam_length_penalty is not None and (
        isinstance(raw_beam_length_penalty, bool)
        or not isinstance(raw_beam_length_penalty, numbers.Real)
    ):
        raise ValueError(
            "beam_search_length_penalty must be a number, "
            f"got {raw_beam_length_penalty!r}"
        )
    else:
        pass
    beam_width = 1 if raw_beam_width is None else int(raw_beam_width)
    beam_search_diversity_rate = (
        0.0 if raw_diversity_rate is None else float(raw_diversity_rate)
    )
    beam_search_diversity_mode = parse_beam_diversity_mode(
        params.get("beam_search_diversity_mode")
    )
    beam_search_length_penalty = (
        1.0 if raw_beam_length_penalty is None else float(raw_beam_length_penalty)
    )
    beam_search_early_stopping = parse_beam_early_stopping(
        params.get("beam_search_early_stopping")
    )
    if beam_width < 1:
        raise ValueError(f"beam_width must be at least 1, got {beam_width}")
    elif beam_width > 1 and bool(params.get("stream")):
        raise ValueError("beam_width > 1 returns final text only; set stream to false")
    elif beam_width > 1 and bool(params.get("stop")):
        raise ValueError(
            "beam_width > 1 does not support stop strings; use stop_token_ids"
        )
    elif beam_width > 1 and bool(params.get("return_logprob")):
        raise ValueError("beam_width > 1 does not support logprobs")
    elif (
        beam_width > 1
        and bool(params.get("enable_thinking"))
        and bool(params.get("thinking_budget"))
    ):
        raise ValueError("beam_width > 1 does not support thinking_budget")
    else:
        pass
    temperature = params.get("temperature", 0.0 if beam_width > 1 else 1.0)
    if beam_width > 1 and temperature > 0.0:
        raise ValueError(
            "beam_width > 1 needs temperature 0; beam search is deterministic"
        )
    else:
        pass
    thinker_params = (params.get("stage_params") or {}).get(THINKER_STAGE) or {}
    length_penalty = thinker_params.get("length_penalty", 1.0)
    if not 0.0 < length_penalty:
        raise ValueError(f"length_penalty must be positive, got {length_penalty}.")
    else:
        pass

    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=params.get("top_p", 1.0),
        top_k=params.get("top_k", -1),
        min_p=params.get("min_p", 0.0),
        repetition_penalty=params.get("repetition_penalty", 1.0),
        presence_penalty=params.get("presence_penalty", 0.0),
        stop=params.get("stop") or [],
        stop_token_ids=params.get("stop_token_ids") or [],
        sampling_seed=resolve_sampling_seed(params),
    )
    sampling_params.normalize(tokenizer)
    sampling_params.verify(vocab_size)

    input_ids = input_ids.to(dtype=torch.long)
    # note (MayDomine): canvas positions key on the structural tokens, so they are computed
    # before the shared placeholders become cache-key ids.
    canvas_mrope_positions: tuple[torch.Tensor, torch.Tensor] | None = None
    if canvas_mrope and "tgt_sizes" in model_inputs:
        image_info = (state.mm_inputs or {}).get("image")
        bounds = image_info.get("bounds") if isinstance(image_info, dict) else None
        special = canvas_special_tokens(tokenizer)
        if special is not None and bounds is not None and bounds.numel():
            positions = canvas_position_ids(
                input_ids,
                bounds.to(dtype=torch.long, device=input_ids.device),
                model_inputs["tgt_sizes"].to(dtype=torch.long, device=input_ids.device),
                special,
            )
            canvas_mrope_positions = (
                positions,
                positions.amax() + 1 - input_ids.shape[0],
            )
        else:
            pass
    else:
        pass
    mm_positions = None
    if model_inputs:
        input_ids, mm_positions = apply_mm_pad_values(
            input_ids,
            mm_inputs=state.mm_inputs,
            model_inputs=model_inputs,
            vocab_size=vocab_size,
        )
    else:
        pass
    req = ThinkerRequest(
        rid=request_id or "req-0",
        origin_input_text="",
        origin_input_ids=array("q", input_ids.tolist()),
        sampling_params=sampling_params,
        vocab_size=vocab_size,
    )
    if known_tts_output_ids is not None:
        # Avoid prefix hits: the talker needs the hidden state of every text row.
        req.extra_key = f"minicpmo-known-tts:{uuid.uuid4().hex}"
    else:
        pass
    req.tokenizer = tokenizer
    if canvas_mrope_positions is not None:
        # note (MayDomine): the scheduler keeps positions the request already carries and
        # only computes its own when the field is empty, so an empty media list is enough.
        mm_inputs = MultimodalInputs(mm_items=[])
        mm_inputs.mrope_positions = canvas_mrope_positions[0]
        mm_inputs.mrope_position_delta = canvas_mrope_positions[1]
        req.multimodal_inputs = mm_inputs
    else:
        pass

    req.omni_model_inputs = model_inputs if model_inputs else None
    req._omni_consumed = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._omni_mm_positions = mm_positions  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    # Beam groups own the repetition penalty; attach_group swaps in leader params without it.
    beam_repetition_penalty = (
        1.0
        if sampling_params.repetition_penalty is None
        else float(sampling_params.repetition_penalty)
    )
    beam_search = (
        None
        if beam_width == 1
        else BeamSearchSettings(
            beam_width=beam_width,
            repetition_penalty=beam_repetition_penalty,
            prompt_token_ids=tuple(input_ids.tolist()),
            diversity_rate=beam_search_diversity_rate,
            diversity_mode=beam_search_diversity_mode,
            length_penalty=beam_search_length_penalty,
            early_stopping=beam_search_early_stopping,
            logit_rules=None,
        )
    )
    data = SGLangARRequestData(
        input_ids=input_ids,
        attention_mask=(
            attention_mask if isinstance(attention_mask, torch.Tensor) else None
        ),
        model_inputs=model_inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        output_ids=req.output_ids,
        req=req,
        beam_search=beam_search,
    )
    data.return_logprob = bool(params.get("return_logprob"))
    return data


def apply_thinker_result(
    state: MiniCPMOPipelineState,
    *,
    stage_name: str,
    result: SGLangARRequestData,
) -> ThinkerOutput:
    prompt = state.prompt or {}
    known_tts_output_ids = prompt.get("known_tts_output_ids")
    output_ids = (
        list(known_tts_output_ids)
        if known_tts_output_ids is not None
        else list(result.output_ids)
    )
    thinker_out: ThinkerOutput = {
        "output_ids": output_ids,
        "step": len(output_ids),
        "is_final": True,
        "extra_model_outputs": dict(result.extra_model_outputs),
    }

    if result.finish_reason is not None:
        thinker_out["finish_reason"] = result.finish_reason
    else:
        pass
    if result.weight_version is not None:
        thinker_out["weight_version"] = result.weight_version
    else:
        pass
    if result.spec_tokens_details is not None:
        thinker_out["spec_tokens_details"] = result.spec_tokens_details
    else:
        pass
    if result.output_token_logprobs is not None:
        thinker_out["output_token_logprobs"] = result.output_token_logprobs
    else:
        pass

    state.thinker_out = thinker_out
    state.engine_outputs[stage_name] = thinker_out
    return thinker_out


def make_thinker_scheduler_adapters(
    *,
    tokenizer: PreTrainedTokenizerBase,
    vocab_size: int,
    stage_name: str = THINKER_STAGE,
    canvas_mrope: bool = False,
    has_draft: bool = False,
) -> tuple[
    Callable[[StagePayload], SGLangARRequestData],
    Callable[[SGLangARRequestData], StagePayload],
]:
    """Build model-specific StagePayload <-> scheduler adapters for thinker."""

    def request_builder(payload: StagePayload) -> SGLangARRequestData:
        params = payload.request.params or {}
        if (
            has_draft
            and params.get("enable_thinking")
            and params.get("thinking_budget")
        ):
            # note (wilsonzheng0327): a drafted step is sampled before the tokens of the step before it are counted.
            raise ValueError(
                "Speculative decoding does not support thinking_budget. Unset it for this request, or serve without a draft."
            )
        else:
            pass
        state = MiniCPMOPipelineState.from_dict(payload.data)
        req_data = build_sglang_thinker_request(
            state,
            params=payload.request.params or {},
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            request_id=payload.request_id,
            canvas_mrope=canvas_mrope,
        )
        req_data.stage_payload = payload
        return req_data

    def result_adapter(data: SGLangARRequestData) -> StagePayload:
        payload = data.stage_payload
        state = MiniCPMOPipelineState.from_dict(payload.data)
        apply_thinker_result(state, stage_name=stage_name, result=data)
        return payload_with_state(payload, state)

    return request_builder, result_adapter


def build_thinker_stream_output(
    request_id: str, req_data: SGLangARRequestData, req_output: RequestOutput
) -> list[OutgoingMessage]:
    """Emit one token for streaming requests after a complete prefill or decode."""
    if req_output.data is None:
        return []
    else:
        pass
    if not req_data.stage_payload.request.params.get("stream", False):
        return []
    else:
        pass

    token_id = int(req_output.data)
    # note (MayDomine): stream transport accepts tensors, not scalar ids.
    return [
        OutgoingMessage(
            request_id=request_id,
            type="stream",
            data=torch.tensor([token_id], dtype=torch.long),
            target=DECODE_STAGE,
            metadata={"token_id": token_id},
        )
    ]
