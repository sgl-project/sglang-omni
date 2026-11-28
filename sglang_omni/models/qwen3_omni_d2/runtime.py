# SPDX-License-Identifier: Apache-2.0
"""One resident Qwen3-Omni D2 model with private fixed-cache conversation slots."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.qwen3_omni_d2.components.mandarin import (
    MANDARIN_PROMPT,
    MandarinOpening,
)
from sglang_omni.models.qwen3_omni_d2.components.model import (
    load_release_model,
    resolve_release,
)
from sglang_omni.models.qwen3_omni_d2.components.thinker import THINKER_TOKENS_PER_FRAME
from sglang_omni.models.qwen3_omni_d2.config import (
    INPUT_BYTES_PER_FRAME,
    MAX_SESSIONS,
    NATIVE_FRAME_MS,
    Qwen3OmniD2Language,
)
from sglang_omni.models.qwen3_omni_d2.session import (
    Qwen3OmniD2Frame,
    Qwen3OmniD2Session,
)
from sglang_omni.utils.device import device_guard

logger = logging.getLogger(__name__)

CONVERSATION_PROMPT = (
    "You are a helpful spoken conversational assistant. "
    "Respond naturally when the user finishes speaking."
)
# note (cuzimi): cuDNN attention, chosen for masked decode queries, changed replays of identical sessions; these backends do not.
REPRODUCIBLE_ATTENTION_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


@contextmanager
def inference_scope(device: torch.device) -> Iterator[None]:
    """No autograd, the stage's device, and attention kernels that replay identically."""
    with (
        torch.no_grad(),
        device_guard(device),
        sdpa_kernel(REPRODUCIBLE_ATTENTION_BACKENDS),
    ):
        yield


class Qwen3OmniD2Runtime:
    """Share released weights; each slot owns its caches, graphs and audio history."""

    def __init__(
        self,
        model_path: str,
        device: str,
        kv_budget: int,
        seed: int,
        language: Qwen3OmniD2Language,
        *,
        max_sessions: int = MAX_SESSIONS,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("D2 needs at least one conversation slot")
        else:
            pass
        self.device = torch.device(device)
        with inference_scope(self.device):
            model = load_release_model(resolve_release(model_path), self.device)
            prompt = MANDARIN_PROMPT if language == "zh" else CONVERSATION_PROMPT
            prompt_token_ids = model.tokenizer.encode(
                f"<|im_start|>system\n{prompt}<|im_end|>\n", add_special_tokens=False
            )
            capacity_frames = kv_budget // THINKER_TOKENS_PER_FRAME
            self.max_frames = (
                THINKER_TOKENS_PER_FRAME * capacity_frames - len(prompt_token_ids)
            ) // THINKER_TOKENS_PER_FRAME
            if self.max_frames < 1:
                raise ValueError(
                    "D2 KV budget cannot hold the system prompt and one frame"
                )
            elif language == "zh":
                tokenizer = model.tokenizer
                opening = MandarinOpening(
                    tokenizer.backend_tokenizer,
                    model.special_token_ids,
                    model.response_token_id,
                    self.device,
                )
            else:
                opening = None
            torch.cuda.synchronize(self.device)
            self.sessions: tuple[Qwen3OmniD2Session, ...] = tuple(
                Qwen3OmniD2Session(
                    model, capacity_frames, prompt_token_ids, seed, opening
                )
                for _ in range(max_sessions)
            )
            torch.cuda.synchronize(self.device)
        logger.info(
            f"Qwen3-Omni D2 ready: {self.max_frames} frames of {NATIVE_FRAME_MS} ms "
            f"per conversation, language={language}, slots={max_sessions}"
        )

    def warm_up(self) -> None:
        """Replay silence until both audio streams reach their captured graphs.

        Each startup frame attends over a new history length, and the first
        use of every length is several times slower than later ones.
        """
        startup_frames = self.sessions[0].audio_encoders[0].past_token_limit + 2
        silence = bytes(INPUT_BYTES_PER_FRAME)
        for slot in range(len(self.sessions)):
            self.open_session(slot)
            for _ in range(min(startup_frames, self.max_frames)):
                self.step(silence, slot=slot)

    def open_session(self, slot: int = 0) -> None:
        session = self.sessions[slot]
        with inference_scope(self.device), torch.cuda.stream(session.stream):
            session.reset()

    def step(self, pcm16: bytes, *, slot: int = 0) -> Qwen3OmniD2Frame:
        """Advance one 80 ms frame; the fixed Thinker cache bounds the conversation length."""
        session = self.sessions[slot]
        if session.frames >= self.max_frames:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: D2 session reached its fixed context limit"
            )
        else:
            with inference_scope(self.device), torch.cuda.stream(session.stream):
                return session.step(pcm16)
