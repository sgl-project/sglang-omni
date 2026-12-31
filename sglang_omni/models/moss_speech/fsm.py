# SPDX-License-Identifier: Apache-2.0
"""Dual-channel generation state."""

from __future__ import annotations

from typing import Literal

import torch

from sglang_omni.models.moss_speech.hf_config import MossSpeechConfig

TEXT_ENDOFTEXT = 151643
IM_END = 151645
MODE_TEXT: Literal[0] = 0
MODE_AUDIO: Literal[1] = 1
Mode = Literal[0, 1]


def initial_mode(prompt_rows: torch.Tensor, config: MossSpeechConfig) -> Mode:
    """The audio padding check takes precedence over modality padding."""
    text_token, audio_token = prompt_rows[-1].tolist()
    if audio_token == config.audio_pad_token_id:
        return MODE_TEXT
    elif text_token == config.modality_pad_token_id:
        return MODE_AUDIO
    else:
        return MODE_TEXT


def next_mode(
    last_row: tuple[int, int] | torch.Tensor,
    current_mode: Mode,
    config: MossSpeechConfig,
) -> Mode:
    """Transition from the last committed row before sampling the next one."""
    if current_mode == MODE_TEXT and int(last_row[0]) == config.sosp_token_id:
        current_mode = MODE_AUDIO
    else:
        pass
    if current_mode == MODE_AUDIO and int(last_row[1]) == config.eosp_token_id:
        return MODE_TEXT
    else:
        return current_mode
