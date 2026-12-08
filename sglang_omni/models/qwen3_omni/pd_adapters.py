# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni Prefill-to-Decode handoff state builder and restorer."""

from __future__ import annotations

import math
from typing import TypedDict

import torch
from sglang.srt.managers.schedule_batch import MultimodalInputs, Req
from sglang.srt.tokenizer.tiktoken_tokenizer import TiktokenTokenizer
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.models.qwen3_omni.request_builders import output_modalities
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.pd_utils import PDStateRestorer
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

QWEN3_OMNI_MROPE_RESUME_SCHEMA = "qwen3_omni.thinker.v1"
QWEN3_OMNI_TEXT_PD_AUDIO_ERROR = (
    "Qwen3-Omni text-pd variant supports only text output modality; "
    "audio output is not enabled"
)


class Qwen3OmniMRoPEResumeState(TypedDict):
    schema: str
    mrope_position_delta: int


def validate_text_pd_output_modalities(request: OmniRequest | None) -> None:
    """Reject non-text output modalities on text-pd while allowing default None."""
    modalities = output_modalities(request)
    if modalities is not None and (modalities - {"text"}):
        raise ValueError(QWEN3_OMNI_TEXT_PD_AUDIO_ERROR)
    else:
        pass


def extract_clean_prompt_token_ids(
    request: Req,
    state: Qwen3OmniPipelineState,
) -> list[int]:
    """Return unsalted prompt token IDs so Decode stays within vocabulary bounds."""
    raw_prompt_ids = (
        state.prompt.get("input_ids") if isinstance(state.prompt, dict) else None
    )
    if isinstance(raw_prompt_ids, torch.Tensor):
        clean_input_ids = [
            int(token_id)
            for token_id in raw_prompt_ids.detach().cpu().reshape(-1).tolist()
        ]
    elif isinstance(raw_prompt_ids, (list, tuple)):
        clean_input_ids = [int(token_id) for token_id in raw_prompt_ids]
    else:
        raise ValueError(
            f"PD handoff for {request.rid!r} requires unsalted state.prompt input_ids"
        )

    expected_length = len(request.origin_input_ids)
    if len(clean_input_ids) != expected_length:
        raise ValueError(
            f"PD prompt token length mismatch for {request.rid!r}: "
            f"expected {expected_length}, got {len(clean_input_ids)}"
        )
    else:
        pass
    vocab_size = int(request.vocab_size)
    if any(token_id < 0 or token_id >= vocab_size for token_id in clean_input_ids):
        raise ValueError(
            f"PD clean prompt token id out of vocab range [0, {vocab_size}) "
            f"for {request.rid!r}"
        )
    else:
        pass
    return clean_input_ids


def extract_mrope_position_delta(request: Req) -> int | None:
    """Extract an integer M-RoPE decode delta, returning None when absent or zero."""
    multimodal_inputs = request.multimodal_inputs
    if multimodal_inputs is None or multimodal_inputs.mrope_position_delta is None:
        return None
    else:
        pass
    raw_delta = multimodal_inputs.mrope_position_delta.detach().cpu().reshape(-1)
    if raw_delta.numel() != 1:
        raise ValueError(
            f"Expected scalar mrope_position_delta for {request.rid!r}, "
            f"got shape {tuple(multimodal_inputs.mrope_position_delta.shape)}"
        )
    else:
        pass
    scalar = raw_delta[0].item()
    if isinstance(scalar, bool):
        raise ValueError(f"Invalid boolean mrope_position_delta for {request.rid!r}")
    elif isinstance(scalar, float):
        if not math.isfinite(scalar) or not scalar.is_integer():
            raise ValueError(
                f"Expected integer mrope_position_delta for {request.rid!r}, "
                f"got {scalar!r}"
            )
        else:
            pass
        delta_int = int(scalar)
    else:
        delta_int = int(scalar)
    return delta_int if delta_int != 0 else None


def build_qwen3_omni_pd_state(
    request: Req,
) -> tuple[dict[str, object], Qwen3OmniMRoPEResumeState | None, list[int]]:
    """Build tensor-free DecodeContinuation state for Qwen3-Omni text-pd."""
    request_data = request.omni_data
    if request_data is None or request_data.stage_payload is None:
        raise ValueError(
            f"Prefill request {request.rid!r} is missing stage_payload for PD handoff"
        )
    else:
        pass
    payload = request_data.stage_payload
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    clean_input_ids = extract_clean_prompt_token_ids(request, state)
    delta = extract_mrope_position_delta(request)

    # note (YzXiao): strip raw media inputs, tensors, and prompt ids here because
    # DecodeContinuation already transports clean origin_input_ids once.
    minimal_payload = StagePayload(
        request_id=payload.request_id,
        request=OmniRequest(
            inputs=None,
            params=dict(payload.request.params or {}),
            metadata={},
        ),
        data={},
    ).to_dict()
    multimodal_resume: Qwen3OmniMRoPEResumeState | None = (
        {
            "schema": QWEN3_OMNI_MROPE_RESUME_SCHEMA,
            "mrope_position_delta": delta,
        }
        if delta is not None
        else None
    )
    return minimal_payload, multimodal_resume, clean_input_ids


def make_qwen3_omni_pd_state_restorer(
    *,
    tokenizer: PreTrainedTokenizerBase | TiktokenTokenizer | None,
) -> PDStateRestorer:
    """Restore tokenizer, prompt token count state, and M-RoPE delta on Decode."""

    def restore_state(
        req: Req,
        data: SGLangARRequestData,
        multimodal_resume: dict[str, object] | None,
    ) -> None:
        req.tokenizer = tokenizer
        state = Qwen3OmniPipelineState.from_dict(data.stage_payload.data)
        state.prompt = {"input_ids": data.input_ids}
        data.stage_payload.data = state.to_dict()

        if multimodal_resume is None:
            return
        else:
            pass
        schema = multimodal_resume.get("schema")
        if schema != QWEN3_OMNI_MROPE_RESUME_SCHEMA:
            raise ValueError(f"Unsupported multimodal resume schema {schema!r}")
        else:
            pass
        delta = multimodal_resume.get("mrope_position_delta")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError(
                f"Invalid mrope_position_delta in multimodal_resume: {delta!r}"
            )
        else:
            pass
        mm_inputs = MultimodalInputs(mm_items=[])
        mm_inputs.mrope_positions = None
        mm_inputs.mrope_position_delta = torch.tensor([[delta]], dtype=torch.long)
        req.multimodal_inputs = mm_inputs

    return restore_state
