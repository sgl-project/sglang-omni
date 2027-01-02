# SPDX-License-Identifier: Apache-2.0
"""Intel XPU unit tests for the Qwen3-Omni speech path."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from sglang.srt.layers.attention.vision import VisionTritonAttention

from sglang_omni.models.qwen3_omni.components.audio_layer_graph import (
    AudioLayerGraphRunner,
)
from sglang_omni.models.qwen3_omni.components.code2wav_cuda_graph import (
    Code2WavCudaGraphRunner,
    GraphKey,
)
from sglang_omni.models.qwen3_omni.components.code2wav_scheduler import (
    Code2WavScheduler,
)
from sglang_omni.models.qwen3_omni.components.packed_attention import (
    resolve_packed_attention,
)
from sglang_omni.models.qwen3_omni.components.talker import Qwen3OmniTalker
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from tests.unit_test.fixtures.accelerator import assert_replay_matches_eager
from tests.unit_test.fixtures.qwen_fakes import (
    StandInVocoder,
    deliver_code2wav_chunk,
    make_qwen_payload,
)

requires_xpu = pytest.mark.skipif(
    'not (hasattr(torch, "xpu") and torch.xpu.is_available())',
    reason="requires XPU",
)

CODE2WAV_QUANTIZER_COUNT = 2
STREAM_CHUNK_FRAMES = 10
LEFT_CONTEXT_FRAMES = 25
TALKER_CHUNK_COUNT = 21
MINIMUM_STREAMING_REPLAYS = 2
TALKER_HIDDEN_WIDTH = 8
STREAMING_GRAPH_KEYS = tuple(
    GraphKey(batch_size=1, frames=frames) for frames in (10, 20, 30, 35)
)


@dataclass(frozen=True, kw_only=True)
class StreamedSpeech:
    is_pipeline_active: bool
    graph_replays: int
    replay_failures: int
    message_types: list[str]
    audio_chunks: list[torch.Tensor]


def stream_speech(
    *, device: torch.device, enable_output_overlap: bool
) -> StreamedSpeech:
    model = StandInVocoder().to(device=device, dtype=torch.float32).eval()
    runner = Code2WavCudaGraphRunner.build(
        model,
        device=device,
        num_quantizers=CODE2WAV_QUANTIZER_COUNT,
        total_gpu_memory_fraction=1.0,
        graph_keys=STREAMING_GRAPH_KEYS,
        model_footprint_bytes=0,
        decode_stream=None,
    )
    scheduler = Code2WavScheduler(
        model,
        device=str(device),
        stream_chunk_size=STREAM_CHUNK_FRAMES,
        left_context_size=LEFT_CONTEXT_FRAMES,
        enable_output_overlap=enable_output_overlap,
        enable_cuda_graph=True,
        cuda_graph_runner=runner,
    )
    scheduler.stream_payloads["req-1"] = make_qwen_payload(request_id="req-1")
    scheduler.get_or_create_stream_state("req-1")
    for chunk_index in range(TALKER_CHUNK_COUNT):
        deliver_code2wav_chunk(
            scheduler,
            "req-1",
            StreamItem(
                chunk_index,
                torch.tensor([chunk_index % 7 + 1, 10]),
                "talker",
                metadata={"stream": True},
            ),
        )
    scheduler.handle_stream_done("req-1")

    message_types: list[str] = []
    audio_chunks: list[torch.Tensor] = []
    for _ in range(scheduler.outbox.qsize()):
        message = scheduler.outbox.get_nowait()
        message_types.append(message.type)
        if message.type == "stream":
            audio_chunks.append(
                torch.frombuffer(
                    bytearray(message.data["audio_waveform"]), dtype=torch.float32
                )
            )
        else:
            pass
    runtime = runner.stats()["runtime"]
    return StreamedSpeech(
        is_pipeline_active=scheduler.pipeline_active,
        graph_replays=runtime["graph_replays"],
        replay_failures=runtime["replay_failures"],
        message_types=message_types,
        audio_chunks=audio_chunks,
    )


@pytest.mark.accelerator
@requires_xpu
def test_output_overlap_stays_synchronous_on_xpu_and_streams_the_same_audio() -> None:
    device = torch.device("xpu", torch.xpu.current_device())

    overlapped = stream_speech(device=device, enable_output_overlap=True)
    synchronous = stream_speech(device=device, enable_output_overlap=False)

    for outcome in (overlapped, synchronous):
        assert outcome.is_pipeline_active is False
        assert outcome.graph_replays >= MINIMUM_STREAMING_REPLAYS
        assert outcome.replay_failures == 0
        assert outcome.message_types == ["stream", "stream", "stream", "result"]
        assert all(chunk.numel() for chunk in outcome.audio_chunks)

    for overlapped_chunk, synchronous_chunk in zip(
        overlapped.audio_chunks, synchronous.audio_chunks, strict=True
    ):
        assert_replay_matches_eager(overlapped_chunk, synchronous_chunk, device)


@pytest.mark.accelerator
@requires_xpu
def test_the_talker_predictor_decode_graph_declines_xpu_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device = torch.device("xpu", torch.xpu.current_device())
    talker = object.__new__(Qwen3OmniTalker)

    assert (
        talker.can_use_predictor_decode_graph(
            layer0_codes=torch.zeros((1, 1), dtype=torch.long, device=device),
            talker_hidden=torch.zeros(
                (1, TALKER_HIDDEN_WIDTH), dtype=torch.bfloat16, device=device
            ),
            seq_len=1,
        )
        is False
    )


def test_the_audio_encoder_keeps_xpu_eager_instead_of_capturing_layer_graphs() -> None:
    device = torch.device("xpu", 0)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert resolve_packed_attention(device, dtype) is None

    with pytest.raises(ValueError, match="require a CUDA device"):
        AudioLayerGraphRunner(
            torch.nn.Identity(),
            device=device,
            window=STREAM_CHUNK_FRAMES,
            packed_attention=VisionTritonAttention(),
        )
