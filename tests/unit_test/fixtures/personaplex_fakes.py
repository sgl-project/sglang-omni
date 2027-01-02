# SPDX-License-Identifier: Apache-2.0
"""A PersonaPlex model whose outputs can be read back, and the runner and requests around it."""

from types import SimpleNamespace

import torch

from sglang_omni.models.personaplex.architecture import NUM_STREAMS
from sglang_omni.models.personaplex.model_runner import PersonaPlexModelRunner
from sglang_omni.models.personaplex.payload_types import PersonaPlexState
from sglang_omni.models.personaplex.request_builders import build_lm_request
from sglang_omni.proto import StagePayload
from sglang_omni.proto.request import OmniRequest
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor

VOICE_FRAMES = 4


class FakeDepformer:
    """Returns base + 100 * row + step codes, keeping forced ones; records calls."""

    spec = SimpleNamespace(steps=8)

    def __init__(self):
        self.calls = []

    def generate(self, text_token_B, transformer_out_BD, forced_BK, sample):
        base = 1000 * (1 + len(self.calls))
        rows = 100 * torch.arange(forced_BK.shape[0], device=forced_BK.device)[:, None]
        codes = torch.where(
            forced_BK >= 0,
            forced_BK,
            base + rows + torch.arange(8, device=forced_BK.device),
        )
        self.calls.append(
            SimpleNamespace(
                text=text_token_B.clone(),
                hidden=transformer_out_BD.clone(),
                forced=forced_BK.clone(),
                codes=codes.clone(),
                sample=sample,
            )
        )
        return codes


class FakeModel:
    """Embeds a row as its own token ids, so fused inputs can be read back."""

    def __init__(self, max_batch: int = 2):
        self.fusion_buffer = torch.zeros(max_batch, NUM_STREAMS)
        self.hidden_out = torch.arange(max_batch * NUM_STREAMS, dtype=torch.float32)
        self.hidden_out = self.hidden_out.view(max_batch, NUM_STREAMS)
        self.depformer = FakeDepformer()

    def embed_rows(self, rows_NK: torch.Tensor) -> torch.Tensor:
        return rows_NK.to(torch.float32)


def make_runner(model: FakeModel) -> PersonaPlexModelRunner:
    runner = PersonaPlexModelRunner.__new__(PersonaPlexModelRunner)
    runner.model = model
    runner.output_processor = SGLangOutputProcessor()
    runner.async_query_hit = runner.async_query_miss = 0
    return runner


def make_request(
    num_frames: int,
    *,
    voice: bool = False,
    params: dict[str, int | float] | None = None,
    request_id: str = "r",
) -> SimpleNamespace:
    state = PersonaPlexState(
        text_prompt_ids=[11, 12, 13],
        user_codes=torch.arange(num_frames * 8).view(num_frames, 8) + 500,
    )
    if voice:
        state.voice_frames = VOICE_FRAMES
        state.voice_embeddings = torch.randn(VOICE_FRAMES - 1, NUM_STREAMS)
        state.voice_tail_codes = torch.arange(16).view(2, 8) + 300
    payload = StagePayload(
        request_id,
        request=OmniRequest(inputs={}, params=params or {}),
        data=state.to_dict(),
    )
    return SimpleNamespace(
        request_id=request_id, data=build_lm_request(payload, vocab_size=32000)
    )
