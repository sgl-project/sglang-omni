# SPDX-License-Identifier: Apache-2.0
"""Intel XPU coverage for the Qwen3-Omni speech path: the Code2Wav vocoder's device graphs, the waveforms they stream, and the two speech components that stay CUDA-only.

Code2Wav had real-device graph coverage only under CUDA, so capture, replay and the streaming output they feed ran nowhere on XPU, and the CUDA gates that keep the talker's code predictor and the audio encoder's layer graphs off XPU were asserted only against fake tensors.
"""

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
from tests.unit_test.fixtures.qwen_fakes import (
    deliver_code2wav_chunk,
    make_qwen_payload,
)

requires_xpu = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires XPU",
)

CODE2WAV_QUANTIZER_COUNT = 2
STREAM_CHUNK_FRAMES = 10
LEFT_CONTEXT_FRAMES = 25
TALKER_CHUNK_COUNT = 21
MINIMUM_STREAMING_REPLAYS = 2
TALKER_HIDDEN_WIDTH = 8
# Every replay presents codes the capture never saw, so a graph that kept its captured input cannot match eager.
REPLAY_CODE_OFFSET = 13
# The streaming window frame counts Code2WavScheduler asks for, and the two batch sizes one mempool has to hold.
STREAMING_GRAPH_KEYS = tuple(
    GraphKey(batch_size=1, frames=frames) for frames in (10, 20, 30, 35)
)
BATCHED_GRAPH_KEYS = (
    GraphKey(batch_size=1, frames=STREAM_CHUNK_FRAMES),
    GraphKey(batch_size=2, frames=STREAM_CHUNK_FRAMES),
)


class StandInVocoder(torch.nn.Module):
    """Code2Wav's tensor contract in a few kernels: embed the quantizer rows, convolve, upsample to samples."""

    CODEBOOK_SIZE = 64
    EMBEDDING_WIDTH = 16
    CONVOLUTION_WIDTH = 8
    total_upsample = 4

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embedding = torch.nn.Embedding(self.CODEBOOK_SIZE, self.EMBEDDING_WIDTH)
        self.convolution = torch.nn.Conv1d(
            self.EMBEDDING_WIDTH, self.CONVOLUTION_WIDTH, kernel_size=3, padding=1
        )
        self.upsample = torch.nn.ConvTranspose1d(
            self.CONVOLUTION_WIDTH,
            1,
            kernel_size=self.total_upsample,
            stride=self.total_upsample,
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        summed_quantizers = self.embedding(codes % self.CODEBOOK_SIZE).sum(dim=1)
        return self.upsample(
            torch.nn.functional.silu(
                self.convolution(summed_quantizers.transpose(1, 2))
            )
        )


@dataclass(frozen=True, kw_only=True)
class StreamedSpeech:
    """What one streamed request produced, and how the graph runner behaved while producing it."""

    is_pipeline_active: bool
    graph_replays: int
    replay_failures: int
    message_types: list[str]
    audio_chunks: list[bytes]


def build_graph_runner(
    model: StandInVocoder,
    *,
    device: torch.device,
    graph_keys: tuple[GraphKey, ...],
) -> Code2WavCudaGraphRunner:
    return Code2WavCudaGraphRunner.build(
        model,
        device=device,
        num_quantizers=CODE2WAV_QUANTIZER_COUNT,
        total_gpu_memory_fraction=1.0,
        graph_keys=graph_keys,
        model_footprint_bytes=0,
        decode_stream=None,
    )


def stream_speech(
    *, device: torch.device, enable_output_overlap: bool
) -> StreamedSpeech:
    """Drive one streamed request through the scheduler on the device and collect its outbox."""
    model = StandInVocoder().to(device=device, dtype=torch.float32).eval()
    runner = build_graph_runner(model, device=device, graph_keys=STREAMING_GRAPH_KEYS)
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
    audio_chunks: list[bytes] = []
    for _ in range(scheduler.outbox.qsize()):
        message = scheduler.outbox.get_nowait()
        message_types.append(message.type)
        if message.type == "stream":
            audio_chunks.append(message.data["audio_waveform"])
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
def test_the_code2wav_graph_replays_every_batch_size_on_xpu_with_eager_parity() -> None:
    """One XPU mempool holds both batch sizes, and every replay reproduces the eager waveform bit for bit."""
    device = torch.device("xpu", torch.xpu.current_device())
    model = StandInVocoder().to(device=device, dtype=torch.float32).eval()
    runner = build_graph_runner(model, device=device, graph_keys=BATCHED_GRAPH_KEYS)

    build_statistics = runner.stats()
    assert build_statistics["enabled"] is True, runner.disable_reason
    assert build_statistics["build"]["published_graph_count"] == len(BATCHED_GRAPH_KEYS)

    for replay_index, graph_key in enumerate(
        (*BATCHED_GRAPH_KEYS, *BATCHED_GRAPH_KEYS)
    ):
        first_code = replay_index * REPLAY_CODE_OFFSET
        code_count = graph_key.batch_size * CODE2WAV_QUANTIZER_COUNT * graph_key.frames
        codes = torch.arange(
            first_code, first_code + code_count, dtype=torch.long, device=device
        ).reshape(graph_key.batch_size, CODE2WAV_QUANTIZER_COUNT, graph_key.frames)
        with torch.inference_mode():
            eager_waveform = model(codes).clone()

        replayed = runner.run(codes)
        replayed_waveform = replayed.output.clone()

        assert replayed.execution_mode == "cuda_graph"
        assert replayed.fallback_reason is None
        assert replayed.key == graph_key
        assert replayed_waveform.device == device
        assert torch.equal(replayed_waveform, eager_waveform)

    assert runner.stats()["runtime"]["replay_failures"] == 0


@pytest.mark.accelerator
@requires_xpu
def test_output_overlap_stays_synchronous_on_xpu_and_streams_the_same_audio() -> None:
    """The pinned device-to-host pipeline is CUDA-only, so XPU has to decline it and still stream the bytes the synchronous path would."""
    device = torch.device("xpu", torch.xpu.current_device())

    overlapped = stream_speech(device=device, enable_output_overlap=True)
    synchronous = stream_speech(device=device, enable_output_overlap=False)

    for outcome in (overlapped, synchronous):
        assert outcome.is_pipeline_active is False
        assert outcome.graph_replays >= MINIMUM_STREAMING_REPLAYS
        assert outcome.replay_failures == 0
        assert outcome.message_types == ["stream", "stream", "stream", "result"]
        assert all(chunk for chunk in outcome.audio_chunks)

    assert overlapped.audio_chunks == synchronous.audio_chunks


@pytest.mark.accelerator
@requires_xpu
def test_the_talker_predictor_decode_graph_declines_xpu_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The code predictor captures through torch.cuda, so XPU rows must stay eager even where CUDA is also installed."""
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


@pytest.mark.accelerator
@requires_xpu
def test_the_audio_encoder_keeps_xpu_eager_instead_of_capturing_layer_graphs() -> None:
    """Layer graphs capture through torch.cuda and the encoder reaches them only once packed attention resolves, so packed attention is what has to decline XPU."""
    device = torch.device("xpu", torch.xpu.current_device())

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert resolve_packed_attention(device, dtype) is None

    with pytest.raises(ValueError, match="require a CUDA device"):
        AudioLayerGraphRunner(
            torch.nn.Identity(),
            device=device,
            window=STREAM_CHUNK_FRAMES,
            packed_attention=VisionTritonAttention(),
        )
