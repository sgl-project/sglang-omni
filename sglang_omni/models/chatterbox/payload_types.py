# SPDX-License-Identifier: Apache-2.0
"""The state one Chatterbox request carries from preprocessing through the vocoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang_omni.models.chatterbox.hf_config import MAX_NEW_SPEECH_TOKENS
from sglang_omni.scheduling.pipeline_state import DeclarativeStateBase, wire


@dataclass
class ChatterboxState(DeclarativeStateBase):
    """T3 conditioning, the tokenized text, S3Gen reference conditions and the AR result.

    speaker_emb is [1, 256] float32; cond_prompt_speech_tokens is [1, <=150] int64.
    The four ref_* tensors form the S3Gen ref_dict (prompt_token, prompt_token_len,
    prompt_feat, embedding); when they are absent the vocoder falls back to conds.pt.
    """

    text_token_ids: list[int] = wire(default_factory=list, codec="list")
    language_id: str | None = wire(None)
    cfg_weight: float = wire(0.5, codec="float")
    exaggeration: float = wire(0.5, codec="float")
    temperature: float = wire(0.8, codec="float")
    repetition_penalty: float = wire(1.2, codec="float")
    min_p: float = wire(0.05, codec="float")
    top_p: float = wire(1.0, codec="float")
    seed: int | None = wire(None, codec="opt_int")
    max_new_tokens: int = wire(MAX_NEW_SPEECH_TOKENS, codec="int")
    watermark: bool = wire(True, codec="bool")

    speaker_emb: torch.Tensor | None = wire(None, codec="tensor_cpu")
    cond_prompt_speech_tokens: torch.Tensor | None = wire(None, codec="tensor_cpu")
    ref_prompt_token: torch.Tensor | None = wire(None, codec="tensor_cpu")
    ref_prompt_token_len: torch.Tensor | None = wire(None, codec="tensor_cpu")
    ref_prompt_feat: torch.Tensor | None = wire(None, codec="tensor_cpu")
    ref_embedding: torch.Tensor | None = wire(None, codec="tensor_cpu")

    speech_tokens: list[int] = wire(default_factory=list, codec="list")
