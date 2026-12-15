# SPDX-License-Identifier: Apache-2.0
"""Text detokenizer used by the terminal thinker result adapter."""

from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.index_translate.omni.payload_types import IndexOmniPipelineState
from sglang_omni.proto import StagePayload


class IndexOmniDetokenizer:
    """Decode the thinker's output token ids into the terminal result dict."""

    def __init__(self, *, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def prompt_token_count(self, state: IndexOmniPipelineState) -> int:
        if state.prompt is None:
            return 0
        else:
            pass
        input_ids = state.prompt.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            return int(input_ids.numel())
        elif isinstance(input_ids, list):
            return len(input_ids)
        else:
            return 0

    def __call__(self, payload: StagePayload) -> StagePayload:
        state = IndexOmniPipelineState.from_dict(payload.data)
        thinker_out = state.thinker_out if state.thinker_out is not None else {}
        output_ids = thinker_out.get("output_ids")
        token_ids = list(output_ids) if isinstance(output_ids, list) else []
        text = self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        response = state.response
        prompt_tokens = self.prompt_token_count(state)
        usage: dict[str, object] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(token_ids),
        }
        engine_time_s = response.get("engine_time_s")
        if isinstance(engine_time_s, (int, float)):
            usage["engine_time_s"] = engine_time_s
        else:
            pass
        result = {
            "text": text,
            "target_language": response.get("target_language", "en"),
            "duration_s": response.get("duration_s", 0.0),
            "finish_reason": thinker_out.get("finish_reason"),
            "modality": "text",
            "usage": usage,
        }
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=result,
        )


__all__ = ["IndexOmniDetokenizer"]
