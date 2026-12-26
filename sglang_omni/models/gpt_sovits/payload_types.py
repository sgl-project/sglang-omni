# SPDX-License-Identifier: Apache-2.0
"""The state one GPT-SoVITS request carries from preprocessing through the vocoder."""

from __future__ import annotations

import queue
from dataclasses import dataclass, field

import torch

from sglang_omni.models.gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    V5_FEATURE_FRAME_STRIDE,
    V5_REFERENCE_FRAMES,
)
from sglang_omni.scheduling.message import IncomingMessage, StreamSentCallback

# note (XXXXRT666): far more than the requests one stage can hold between recording a handoff and its consumer waiting on it.
HANDOFF_EVENT_COUNT = 1024


class HandoffEvents:
    """Record stage handoffs on a fixed ring of CUDA events per stream, so no event is created or destroyed per request.

    A consumer that waits on a slot recorded again later on the same stream waits for more of that stream's work, never less.
    """

    def __init__(self) -> None:
        self.events: dict[int, list[torch.cuda.Event]] = {}
        self.next_slots: dict[int, int] = {}

    def record(self, stream: torch.cuda.Stream) -> torch.cuda.Event:
        events = self.events.setdefault(stream.cuda_stream, [])
        slot = self.next_slots.get(stream.cuda_stream, 0)
        if slot == len(events):
            events.append(torch.cuda.Event())
        else:
            pass
        self.next_slots[stream.cuda_stream] = (slot + 1) % HANDOFF_EVENT_COUNT
        event = events[slot]
        event.record(stream)
        return event


@dataclass(kw_only=True)
class TextToSemanticState:
    """One sentence of a speech request, with its own sampling history and stop condition.

    phone_ids [phones] are the prompt text's phones then the target text's. bert_features [bert_feature_size, phones] retain BERT's dtype. prompt_semantic_ids [codes] are the reference clip's semantic ids. The engine fills semantic_ids [codes] and finish_reason.
    """

    phone_ids: torch.Tensor
    bert_features: torch.Tensor
    prompt_semantic_ids: torch.Tensor
    top_k: int
    top_p: float
    temperature: float
    repetition_penalty: float
    seed: int | None
    semantic_ids: torch.Tensor | None = None
    finish_reason: str | None = None


class VocoderBacklog:
    """Requests handed to a vocoder in the same process that it has not started on yet."""

    def __init__(
        self, capacity: int, engine_inbox: queue.Queue[IncomingMessage]
    ) -> None:
        self.capacity = capacity
        self.engine_inbox = engine_inbox
        self.request_ids: set[str] = set()

    def add(self, request_id: str) -> None:
        self.request_ids.add(request_id)

    def discard(self, request_id: str) -> None:
        """Have an engine that rests behind a full backlog look at it again."""
        was_full = self.is_full()
        self.request_ids.discard(request_id)
        if was_full and not self.is_full():
            self.engine_inbox.put(IncomingMessage(request_id="", type="wakeup"))
        else:
            pass

    def is_full(self) -> bool:
        return len(self.request_ids) >= self.capacity


@dataclass
class SentenceStream:
    """The engine announces contiguous rows. Only the vocoder advances the output cursor."""

    notified_sentences: int = 0
    consumed_sentences: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    emit_chunks: bool = True
    has_emitted_audio: bool = False
    waveforms: list[torch.Tensor] = field(default_factory=list)


@dataclass(kw_only=True)
class GPTSoVITSState:
    """Ordered AR rows and one shared SoVITS reference.

    The first prompt_phone_count phone ids are the reference transcript's, the rest the text's. reference_spectrogram is [1, bins, frames] float32, speaker_embedding [1, 20480] float32 for v2Pro and v2ProPlus. The v2 family sets noise_scale. V5 sets reference_mel [1, 100, frames] float32 and guidance_rate, with optional flow_steps.
    """

    sentences: list[TextToSemanticState]
    split_sentences: bool
    max_new_tokens: int
    prompt_phone_count: int
    reference_spectrogram: torch.Tensor
    speaker_embedding: torch.Tensor | None
    speed: float
    noise_scale: float | None
    reference_mel: torch.Tensor | None
    flow_steps: int | None
    guidance_rate: float | None
    vocoder_reference_key: str | None = None
    resume_frontend: StreamSentCallback | None = None
    ready_sentences: int = 0
    stream: SentenceStream | None = None
    stream_event: torch.cuda.Event | None = None
    vocoder_backlog: VocoderBacklog | None = None

    @property
    def longest_sentence_tokens(self) -> int:
        return max(
            0 if sentence.semantic_ids is None else sentence.semantic_ids.numel()
            for sentence in self.sentences
        )

    @property
    def prompt_frames(self) -> int:
        """V5 has one prompt boundary per batch. V2 uses a fixed-size timbre vector."""
        if self.reference_mel is None:
            return 0
        else:
            codes = self.sentences[0].prompt_semantic_ids.numel()
            return min(
                codes * SEMANTIC_FRAME_STRIDE * V5_FEATURE_FRAME_STRIDE,
                self.reference_mel.shape[-1],
                V5_REFERENCE_FRAMES,
            )

    def can_decode_with(
        self, other: GPTSoVITSState, default_flow_steps: int | None
    ) -> bool:
        """Different CUDA voices may share a batch when their prompt boundaries and decode settings agree."""
        return (
            self.vocoder_reference_key is not None
            and other.vocoder_reference_key is not None
            and (
                self.vocoder_reference_key == other.vocoder_reference_key
                or (
                    self.reference_spectrogram.is_cuda
                    and self.prompt_frames == other.prompt_frames
                )
            )
            and self.speed == other.speed
            and self.noise_scale == other.noise_scale
            and (self.flow_steps or default_flow_steps)
            == (other.flow_steps or default_flow_steps)
            and self.guidance_rate == other.guidance_rate
        )
