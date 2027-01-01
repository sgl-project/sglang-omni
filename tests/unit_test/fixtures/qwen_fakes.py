# SPDX-License-Identifier: Apache-2.0
"""Small Qwen3-Omni fakes for model-specific unit tests."""

from __future__ import annotations

import threading
from queue import Queue
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from sglang_omni.models.qwen3_omni.components.code2wav_scheduler import (
    Code2WavScheduler,
)
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.models.qwen3_omni.session_input import QwenInputHooks
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.session import SessionContext


class RecordingOutbox(Queue[OutgoingMessage]):
    """A real scheduler outbox whose messages a test reads back in order."""

    @property
    def sent(self) -> list[OutgoingMessage]:
        return list(self.queue)


class FakeQwenTokenizer:
    def __init__(
        self,
        *,
        eos_token_id: int = 99,
        pieces: dict[int, str] | None = None,
        vocab_size: int = 32000,
    ) -> None:
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size
        self.pieces = pieces or {}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids
        return "".join(
            self.pieces.get(int(token_id), f"<{int(token_id)}>") for token_id in ids
        )


def make_qwen_state(**kwargs: Any) -> Qwen3OmniPipelineState:
    defaults: dict[str, Any] = {
        "raw_inputs": {"text": "hello"},
        "prompt": {
            "prompt_text": "hello",
            "input_ids": torch.tensor([11, 12, 13], dtype=torch.long),
            "attention_mask": torch.ones(3, dtype=torch.long),
        },
        "mm_inputs": {},
        "encoder_inputs": {},
        "stream_state": {},
    }
    defaults.update(kwargs)
    return Qwen3OmniPipelineState(**defaults)


def make_qwen_payload(
    state: Qwen3OmniPipelineState | None = None,
    *,
    request_id: str = "req-qwen",
    inputs: Any | None = None,
    params: dict[str, Any] | None = None,
) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(
            inputs={"text": "hello"} if inputs is None else inputs,
            params=params or {},
        ),
        data=(state or make_qwen_state()).to_dict(),
    )


def make_thinker_config(
    *,
    image_token_id: int,
    video_token_id: int,
    audio_token_id: int,
    vision_start_token_id: int,
    audio_start_token_id: int,
) -> SimpleNamespace:
    """The thinker config fields the Qwen3-Omni request builder and its M-RoPE read."""
    return SimpleNamespace(
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        audio_token_id=audio_token_id,
        vision_start_token_id=vision_start_token_id,
        audio_start_token_id=audio_start_token_id,
        position_id_per_seconds=25,
        vision_config=SimpleNamespace(spatial_merge_size=2, tokens_per_second=2),
    )


def make_dialog(
    session_identity: SessionIdentity,
) -> tuple[QwenInputHooks, list[TimedChunk], SessionContext]:
    """An open dialog stage whose emitted chunks a test reads back in order."""
    hooks = QwenInputHooks(
        max_utterance_seconds=1, max_queued_turns=2, max_utterance_frames=4
    )
    outputs: list[TimedChunk] = []
    hooks.open(session_identity, OmniRequest(None))
    hooks.attach_output_stream(session_identity, outputs.append)
    context = SessionContext(
        session_identity=session_identity,
        cancelled=threading.Event(),
        emit=outputs.append,
    )
    return hooks, outputs, context


class FakeCodecEmbedding(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        values = token_ids.to(dtype=torch.float32).unsqueeze(-1)
        return values.expand(token_ids.shape[0], self.hidden_size)


class FakeTalkerProjectionModel(nn.Module):
    def __init__(self, hidden_size: int = 2) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.config = SimpleNamespace(codec_eos_token_id=2150)
        self.codec_embedding = FakeCodecEmbedding(hidden_size)

    def text_projection(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + 100.0

    def hidden_projection(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + 200.0

    def get_input_embeddings(self) -> FakeCodecEmbedding:
        return self.codec_embedding


class FakeImageEncoderModel:
    spatial_merge_size = 1
    out_hidden_size = 2
    deepstack_layers = 1
    visual_dtype_bytes = 4

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        result: dict[str, Any] = {}
        if isinstance(kwargs.get("image_grid_thw"), torch.Tensor):
            grid = kwargs["image_grid_thw"].to(dtype=torch.long)
            counts = grid.prod(dim=-1).to(dtype=torch.long)
            total = int(counts.sum().item())
            embeds = torch.arange(total * 2, dtype=torch.float32).reshape(total, 2)
            result.update(
                {
                    "image_grid_thw": grid,
                    "image_token_counts": counts,
                    "image_embeds": embeds,
                    "deepstack_visual_embeds_image": [embeds + 1000.0],
                }
            )
        if isinstance(kwargs.get("video_grid_thw"), torch.Tensor):
            grid = kwargs["video_grid_thw"].to(dtype=torch.long)
            counts = grid.prod(dim=-1).to(dtype=torch.long)
            total = int(counts.sum().item())
            embeds = (
                torch.arange(total * 2, dtype=torch.float32).reshape(total, 2) + 500.0
            )
            result.update(
                {
                    "video_grid_thw": grid,
                    "video_token_counts": counts,
                    "video_embeds": embeds,
                    "deepstack_visual_embeds_video": [embeds + 1000.0],
                }
            )
        return result


class FakeAudioEncoderModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        lengths = kwargs["audio_feature_lengths"].to(dtype=torch.long)
        output_lengths = lengths.clone()
        total = int(output_lengths.sum().item())
        embeds = torch.arange(total * 2, dtype=torch.float32).reshape(total, 2)
        return {
            "audio_embeds": embeds,
            "audio_feature_lengths": lengths,
            "audio_output_lengths": output_lengths,
        }


class FakeCode2WavModel:
    def __init__(self, *, total_upsample: int = 2, output_deficit: int = 0) -> None:
        self.decoder = torch.nn.Module()
        self.total_upsample = total_upsample
        self.output_deficit = output_deficit
        self.calls: list[tuple[int, ...]] = []

    def parameters(self) -> list[torch.Tensor]:
        return []

    def buffers(self) -> list[torch.Tensor]:
        return []

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(codes.shape))
        samples = int(codes.shape[-1]) * self.total_upsample - self.output_deficit
        base = codes.to(dtype=torch.float32).flatten(1).sum(dim=1).view(-1, 1, 1)
        return torch.arange(samples, dtype=torch.float32).view(1, 1, samples) + base


class StandInVocoder(nn.Module):
    CODEBOOK_SIZE = 64
    EMBEDDING_WIDTH = 16
    CONVOLUTION_WIDTH = 8
    total_upsample = 4

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embedding = nn.Embedding(self.CODEBOOK_SIZE, self.EMBEDDING_WIDTH)
        self.convolution = nn.Conv1d(
            self.EMBEDDING_WIDTH, self.CONVOLUTION_WIDTH, kernel_size=3, padding=1
        )
        self.upsample = nn.ConvTranspose1d(
            self.CONVOLUTION_WIDTH,
            1,
            kernel_size=self.total_upsample,
            stride=self.total_upsample,
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        summed_quantizers = self.embedding(codes % self.CODEBOOK_SIZE).sum(dim=1)
        return self.upsample(
            nn.functional.silu(self.convolution(summed_quantizers.transpose(1, 2)))
        )


def deliver_code2wav_chunk(
    scheduler: Code2WavScheduler, request_id: str, item: StreamItem
) -> None:
    """One chunk in the serving loop's order: ingested, then every ready window decoded."""
    scheduler.handle_stream_chunk(request_id, item)
    while scheduler.has_ready_work():
        scheduler.run_ready_step()
