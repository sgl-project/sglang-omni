# SPDX-License-Identifier: Apache-2.0
"""Zonos3 audio codec layout and decoder: 10 x 4096 codes at 15 frames per second to 44.1 kHz audio."""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.zonos3.components.codec_decoder_kernels import (
    convnext_stack,
    fused_transformer_forward,
    polyphase_resample,
)
from sglang_omni.models.zonos3.components.codec_layers import (
    ConvNeXtBlock,
    FactorizedVectorQuantizer,
    fold_weight_norm,
    patch_up,
    rename_state_dict,
)
from sglang_omni.models.zonos3.components.codec_transformer import (
    TRANSFORMER_INFIX_RENAMES,
    ProjectedTransformer,
    TransformerStageSpec,
    rotary_tables,
)
from sglang_omni.models.zonos3.components.istft_head import ISTFT_HOP_SAMPLES, IstftHead
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import (
    DeviceGraphBackend,
    DeviceGraphPool,
    ReplayableGraph,
)

SAMPLE_RATE_HZ = 44100
CODEBOOK_COUNT = 10
CODEBOOK_SIZE = 4096
# note (zhaochenyang20): One codec frame covers the iSTFT half-window, FIR mixer and resampler lookahead; only the final decode may emit it.
BOUNDARY_HOLDBACK_FRAMES = 1
# note (zhaochenyang20): Decoder lengths up to 256 frames (17 s) are captured as device graphs, 32 lengths per batch size. Off CUDA only the single-row ones are captured before serving, and the cap leaves 96 graphs for batched shapes.
MAX_DECODER_GRAPH_FRAMES = 256
# note (XXXXRT666): A batch pads to the next of these row counts. About three in four of the 4-row decodes at SeedTTS EN concurrency 64 held 3 rows, and on one H100 5.3 s clips decode in 9.9 ms for 3 rows, 11.5 for 4 and 19.8 for 8.
FULL_DECODE_BATCH_SIZES = (1, 2, 3, 4, 6, 8)
MAX_DECODER_GRAPHS = 128
# note (zhaochenyang20): The trunk input is right-padded to a multiple of this many frames so 32 graphs per batch size cover every length; the trunk is causal, so padding never changes the real frames.
DECODER_GRAPH_FRAME_MULTIPLE = 8
# note (zhaochenyang20): On CUDA the decoder's transformer stages and iSTFT-head ConvNeXt blocks hold bfloat16 weights while quantizers, waveform convolutions, iSTFT and resamplers stay float32; 5 s of audio decodes in 16 ms instead of 30 ms on SeedTTS EN, with unchanged reconstruction error and WER. Against a float32 decoder with cuDNN TF32 off (35 dB waveform SNR apart), three SeedTTS EN runs per arm on one H100 scored WER below 50 1.21% vs 1.21% and SIM 50.8 vs 50.4, and the float32 decoder served 30% fewer requests per second.
CUDA_COMPUTE_DTYPE = torch.bfloat16
# note (zhaochenyang20): the sm90 FA3 build runs the decoder's causal local window directly, without the 64-frame block mask and its zero-padded key copies; with the fused norms the trunk of a 5 s decode replays in 4.9 ms instead of 8.6 ms on one H100, and SeedTTS EN served 8% more requests per second non-streaming and 12% more streaming (5 ABBA pairs each) at unchanged WER and SIM.
FLASH_ATTENTION_DEVICE_MAJOR = 9

# The codec runs at 44160 Hz internally; boundary resamplers convert by 736 / 735.
EXTERNAL_RESAMPLE_RATIO = 735
INTERNAL_RESAMPLE_RATIO = 736
TO_EXTERNAL_KERNEL_TAPS = 770

GENERATOR_CHECKPOINT = "autoencoder/generator.pt"
ISTFT_HEAD_CHECKPOINT = "autoencoder/heads/full_mr/step_0050000.pt"
CODEC_REGISTRY = "registries/codec_registry.json"
SILENCE_FRAME_FILE = "registries/silence_frame_{codec}.json"
# Samples per 15 Hz frame at the external 44.1 kHz rate and at the internal 44.16 kHz rate.
EXTERNAL_SAMPLES_PER_FRAME = 2940
INTERNAL_SAMPLES_PER_FRAME = 2944

LATENT_DIMENSION = 1024
SEMANTIC_DIMENSION = 768
CONVNEXT_HIDDEN_DIMENSION = 2048
CONVNEXT_DEPTH = 4
RESIDUAL_CODEBOOK_COUNT = CODEBOOK_COUNT - 1

STAGE_PATCH_SIZE = 2
# The iSTFT head runs at 240 Hz, 16 head frames per codec frame.
HEAD_FRAMES_PER_CODE_FRAME = INTERNAL_SAMPLES_PER_FRAME // ISTFT_HOP_SAMPLES

SMALL_STAGE = TransformerStageSpec(
    input_dimension=768,
    model_dimension=768,
    output_dimension=384,
    head_count=12,
    layer_count=12,
    feedforward_dimension=3072,
    context_frames=480,
)
LARGE_STAGE = TransformerStageSpec(
    input_dimension=1280,
    model_dimension=1280,
    output_dimension=1024,
    head_count=20,
    layer_count=32,
    feedforward_dimension=5120,
    context_frames=150,
)
DECODER_TRANSFORMER_STAGES = (
    replace(LARGE_STAGE, input_dimension=1024, output_dimension=1280),
    replace(SMALL_STAGE, input_dimension=640, output_dimension=768, context_frames=300),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=768),
    replace(SMALL_STAGE, input_dimension=384, output_dimension=None),
)
DECODER_TRANSFORMER_CHECKPOINT_INDICES = (0, 2, 4, 6, 8)

QUANTIZER_PREFIX_RENAMES: list[tuple[str, str]] = [
    ("quantizer.semantic_quantizer.quantizers.0.", "quantizer.semantic_quantizer."),
    ("quantizer.quantizer.quantizers.", "quantizer.residual_quantizers."),
    ("semantic_head.", "quantizer.semantic_head."),
]


def load_checkpoint_state(
    checkpoint_path: Path,
    section: str,
    device: torch.device | str,
    prefix_renames: list[tuple[str, str]],
) -> dict[str, torch.Tensor]:
    """Load the tensors of one codec checkpoint section under the renames' prefixes and fold their weight norms on device."""
    # Folding on the inference device reproduces the GPU weight-norm numerics bit for bit. Only the tensors the renames
    # keep go to the device: the whole generator section there peaked at 8 GiB, more than an A100 has left beside the
    # int8 engine. A weight-norm pair shares its module prefix, so both halves are kept or dropped together.
    prefixes = tuple(checkpoint_prefix for checkpoint_prefix, _ in prefix_renames)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return fold_weight_norm(
        {
            name: tensor.to(device).float()
            for name, tensor in checkpoint[section].items()
            if name.startswith(prefixes)
        }
    )


class SemanticResidualQuantizer(nn.Module):
    """One semantic codebook decoded through a ConvNeXt head plus nine residual codebooks."""

    def __init__(self) -> None:
        super().__init__()
        self.semantic_quantizer = FactorizedVectorQuantizer(
            SEMANTIC_DIMENSION, CODEBOOK_SIZE
        )
        self.residual_quantizers = nn.ModuleList(
            FactorizedVectorQuantizer(LATENT_DIMENSION, CODEBOOK_SIZE)
            for _ in range(RESIDUAL_CODEBOOK_COUNT)
        )
        self.semantic_head = nn.Sequential(
            *(
                ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION)
                for _ in range(CONVNEXT_DEPTH)
            ),
            nn.Conv1d(SEMANTIC_DIMENSION, LATENT_DIMENSION, 1),
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Map (B, 10, T) codes to the (B, 1024, T) acoustic latent."""
        latent = self.semantic_head[-1](
            convnext_stack(
                self.semantic_head[:-1], self.semantic_quantizer.decode(codes[:, 0])
            ).transpose(1, 2)
        )
        for codebook_index, residual_quantizer in enumerate(self.residual_quantizers):
            latent = latent + residual_quantizer.decode(codes[:, codebook_index + 1])
        return latent

    def encode_residual(
        self, latent: torch.Tensor, semantic_prediction: torch.Tensor
    ) -> torch.Tensor:
        """Quantize what the semantic prediction leaves unexplained into (B, 9, T) residual codes, in float32."""
        residual = latent.float() - semantic_prediction.float()
        residual_codes: list[torch.Tensor] = []
        for residual_quantizer in self.residual_quantizers:
            codes, quantized = residual_quantizer.encode(residual)
            residual_codes.append(codes)
            residual = residual - quantized
        return torch.stack(residual_codes, dim=1)


@dataclass(kw_only=True)
class CodecDecodeGraph:
    """A captured decode: replay reads right-padded codes and each row's frame count and writes outputs in place, the waveforms or, on a device whose graphs hold no FFT, the trunk states."""

    graph: ReplayableGraph
    codes: torch.Tensor
    frame_counts: torch.Tensor
    outputs: torch.Tensor


class Zonos3CodecDecoder(nn.Module):
    """Codes to 44.1 kHz waveform through the quantizer, transformer stages and iSTFT head."""

    def __init__(self) -> None:
        super().__init__()
        self.quantizer = SemanticResidualQuantizer()
        self.transformer_stages = nn.ModuleList(
            ProjectedTransformer(spec) for spec in DECODER_TRANSFORMER_STAGES
        )
        self.head = IstftHead(CONVNEXT_HIDDEN_DIMENSION)
        self.register_buffer(
            "to_external_kernel",
            torch.empty(EXTERNAL_RESAMPLE_RATIO, 1, TO_EXTERNAL_KERNEL_TAPS),
            persistent=True,
        )
        # Graphs and once-eager shapes are keyed by (batch size, trunk frame count).
        self.decode_graphs: dict[tuple[int, int], CodecDecodeGraph] = {}
        self.eager_shapes: set[tuple[int, int]] = set()
        self.graph_pool: DeviceGraphPool | None = None
        self.graph_stream: torch.Stream | None = None
        self.rotary_cos: torch.Tensor | None = None
        self.rotary_signed_sin: torch.Tensor | None = None
        self.uses_fused_trunk: bool = False
        # The backend that records this decoder's graphs, or None for a
        # device whose platform records none; set when the weights land.
        self.graph_backend: DeviceGraphBackend | None = None
        self.captures_synthesis: bool = False

    @classmethod
    def from_model_directory(
        cls, model_directory: str | Path, device: torch.device | str
    ) -> Zonos3CodecDecoder:
        """Load the quantizer from generator.pt and stages 0-8 plus the iSTFT head from the head checkpoint."""
        model_directory = Path(model_directory)
        generator_renames = QUANTIZER_PREFIX_RENAMES + [
            ("to_external.kernel", "to_external_kernel")
        ]
        generator_state = rename_state_dict(
            load_checkpoint_state(
                model_directory / GENERATOR_CHECKPOINT,
                "generator",
                device,
                generator_renames,
            ),
            generator_renames,
            [],
        )
        head_renames = [
            (f"stages.{checkpoint_index}.", f"transformer_stages.{stage_index}.")
            for stage_index, checkpoint_index in enumerate(
                DECODER_TRANSFORMER_CHECKPOINT_INDICES
            )
        ] + [("head.", "head.")]
        head_state = rename_state_dict(
            load_checkpoint_state(
                model_directory / ISTFT_HEAD_CHECKPOINT,
                "trainable",
                device,
                head_renames,
            ),
            head_renames,
            TRANSFORMER_INFIX_RENAMES,
        )
        with torch.device("meta"):
            decoder = cls()
        decoder.load_state_dict(generator_state | head_state, strict=True, assign=True)
        # The state dicts still hold the float32 tensors; without them each is freed as its compute-dtype copy is made.
        del generator_state, head_state
        decoder = decoder.to(device).eval()
        if decoder.to_external_kernel.is_cuda:
            decoder.transformer_stages.to(CUDA_COMPUTE_DTYPE)
            decoder.head.blocks.to(CUDA_COMPUTE_DTYPE)
            compute_capability_major, _ = torch.cuda.get_device_capability(
                decoder.to_external_kernel.device
            )
            # A ROCm device also reports type "cuda" and may report major 9.
            decoder.uses_fused_trunk = (
                current_platform.is_cuda()
                and compute_capability_major == FLASH_ATTENTION_DEVICE_MAJOR
            )
            if decoder.uses_fused_trunk:
                head_dimension = (
                    DECODER_TRANSFORMER_STAGES[0].model_dimension
                    // DECODER_TRANSFORMER_STAGES[0].head_count
                )
                assert all(
                    stage_spec.model_dimension // stage_spec.head_count
                    == head_dimension
                    for stage_spec in DECODER_TRANSFORMER_STAGES
                ), DECODER_TRANSFORMER_STAGES
                max_stage_frames = MAX_DECODER_GRAPH_FRAMES * (
                    STAGE_PATCH_SIZE ** (len(DECODER_TRANSFORMER_STAGES) - 1)
                )
                decoder.rotary_cos, decoder.rotary_signed_sin = rotary_tables(
                    torch.arange(
                        max_stage_frames,
                        device=decoder.to_external_kernel.device,
                        dtype=torch.float32,
                    ),
                    head_dimension,
                )
            else:
                pass
        else:
            pass
        graph_backend = current_platform.get_device_graph_backend(
            decoder.to_external_kernel.device
        )
        # A trunk shape first seen while serving is captured then, which a backend
        # that reclaims on every capture cannot afford, so it keeps the eager trunk.
        if (
            graph_backend is not None
            and graph_backend.supports_non_reclaiming_capture()
        ):
            decoder.graph_backend = graph_backend
            decoder.captures_synthesis = current_platform.supports_graph_captured_fft()
        else:
            pass
        return decoder

    def decode_trunk(self, codes: torch.Tensor) -> torch.Tensor:
        """Run the causal quantizer and transformer stages at the input's exact shape; the states come back float32."""
        hidden_states = self.quantizer.decode(codes).to(
            self.transformer_stages[0].input_proj.weight.dtype
        )
        for stage_index, stage in enumerate(self.transformer_stages):
            if stage_index == 0:
                pass
            else:
                hidden_states = patch_up(hidden_states, STAGE_PATCH_SIZE)
            if self.uses_fused_trunk:
                hidden_states = fused_transformer_forward(
                    stage,
                    hidden_states,
                    rotary_cos=self.rotary_cos,
                    rotary_signed_sin=self.rotary_signed_sin,
                )
            else:
                hidden_states = stage(hidden_states)
        return hidden_states.float()

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Map (batch, 10, frames) codes to a (batch, frames * 2940) float waveform."""
        return self.decode_waveforms(codes, [codes.shape[-1]] * codes.shape[0])

    def masked_waveforms(
        self, hidden_states: torch.Tensor, frame_counts: torch.Tensor
    ) -> torch.Tensor:
        """Map right-padded (batch, head width, T * 16) trunk states to (batch, T * 2940) waveforms: row b as synthesize makes it from its first frame_counts[b] frames, followed by samples that are not defined."""
        return polyphase_resample(
            self.head.masked_waveforms(
                hidden_states, frame_counts * HEAD_FRAMES_PER_CODE_FRAME
            ),
            self.to_external_kernel,
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )

    def decode_padded(
        self, codes: torch.Tensor, frame_counts: torch.Tensor
    ) -> torch.Tensor:
        """The trunk and masked synthesis of (batch, 10, T) codes padded past each row's frame_counts (batch,)."""
        return self.masked_waveforms(self.decode_trunk(codes), frame_counts)

    @torch.inference_mode()
    def synthesize(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Map (batch, head width, frames * 16) trunk states to a (batch, frames * 2940) float waveform."""
        return polyphase_resample(
            self.head(hidden_states),
            self.to_external_kernel,
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )

    def capture_decode_graph(self, codes: torch.Tensor) -> CodecDecodeGraph:
        """Capture the decode at the padded (batch, 10, trunk frames) codes' shape on the private capture stream and keep it."""
        assert self.graph_backend is not None
        device_module = torch.get_device_module(codes.device)
        current_stream = device_module.current_stream(codes.device)
        if self.graph_stream is None:
            self.graph_stream = device_module.Stream(device=codes.device)
            self.graph_pool = self.graph_backend.graph_pool_handle()
        else:
            pass
        static_codes = codes.clone()
        static_frame_counts = torch.full(
            (codes.shape[0],), codes.shape[-1], dtype=torch.long, device=codes.device
        )
        self.graph_stream.wait_stream(current_stream)
        # The synthesis builds an FFT plan per shape, which must exist before capture.
        with device_module.stream(self.graph_stream):
            self.decode_padded(static_codes, static_frame_counts)
        # note (zhaochenyang20): torch.cuda.graph empties the device and pinned host caches on entry; capturing while serving made the engine re-pin its batch uploads through cudaHostAlloc, which waits 13-30 ms behind other threads' blocking copies.
        with self.graph_backend.capture(
            pool=self.graph_pool,
            stream=self.graph_stream,
            thread_local_errors=True,
            reclaim_memory=False,
        ) as graph:
            if self.captures_synthesis:
                outputs = self.decode_padded(static_codes, static_frame_counts)
            else:
                outputs = self.decode_trunk(static_codes)
        decode_graph = CodecDecodeGraph(
            graph=graph,
            codes=static_codes,
            frame_counts=static_frame_counts,
            outputs=outputs,
        )
        self.decode_graphs[(codes.shape[0], codes.shape[-1])] = decode_graph
        return decode_graph

    @torch.inference_mode()
    def capture_decode_graphs(
        self, max_row_count: int, max_captured_batch_frames: int
    ) -> None:
        """Before serving, capture the decode of every graph length at each batch size up to the one that holds max_row_count rows, while rows times frames stay within max_captured_batch_frames, or only of single rows off CUDA.

        Batch sizes and trunk lengths go largest first so the shared pool grows once.
        """
        device = self.to_external_kernel.device
        if current_platform.is_cuda():
            size_count = bisect.bisect_left(FULL_DECODE_BATCH_SIZES, max_row_count) + 1
        else:
            size_count = 1
        for batch_size in reversed(FULL_DECODE_BATCH_SIZES[:size_count]):
            length_count = (
                min(MAX_DECODER_GRAPH_FRAMES, max_captured_batch_frames // batch_size)
                // DECODER_GRAPH_FRAME_MULTIPLE
            )
            for length_index in range(length_count, 0, -1):
                self.capture_decode_graph(
                    torch.zeros(
                        (
                            batch_size,
                            CODEBOOK_COUNT,
                            length_index * DECODER_GRAPH_FRAME_MULTIPLE,
                        ),
                        dtype=torch.long,
                        device=device,
                    )
                )
        torch.get_device_module(device).synchronize(device)

    @torch.inference_mode()
    def decode_waveforms(
        self, codes: torch.Tensor, frame_counts: list[int]
    ) -> torch.Tensor:
        """Map (batch, 10, frames) codes, row b real for its first frame_counts[b] frames, to (batch, frames * 2940) waveforms; row b is its frames' waveform, as decode of them alone gives it, then samples that are not defined.

        Off CUDA, a shape not captured by capture_decode_graphs is captured as a graph on its second decode, so one-off shapes stay eager; replayed waveforms stay valid until the next decode.
        """
        assert codes.dim() == 3 and codes.shape[1] == CODEBOOK_COUNT, codes.shape
        device = self.to_external_kernel.device
        codes = codes.to(device)
        batch_size, _, frame_count = codes.shape
        trunk_frame_count = (
            math.ceil(frame_count / DECODER_GRAPH_FRAME_MULTIPLE)
            * DECODER_GRAPH_FRAME_MULTIPLE
        )
        # The causal trunk upsamples every frame alike, so padding never changes a real frame.
        codes = F.pad(codes, (0, trunk_frame_count - frame_count))
        host_frame_counts = torch.tensor(
            frame_counts,
            dtype=torch.long,
            device="cpu",
            pin_memory=device.type == "cuda",
        )
        trunk_shape = (batch_size, trunk_frame_count)
        is_graph_shape = (
            self.graph_backend is not None
            and 0 < trunk_frame_count <= MAX_DECODER_GRAPH_FRAMES
        )
        decode_graph = self.decode_graphs.get(trunk_shape) if is_graph_shape else None
        # note (XXXXRT666): On CUDA only the graphs captured before serving replay. An eager decode takes back memory its process has cached, a capture without reclaim_memory cannot: on ZONOS3-Small, captures made while serving ran out of memory after one clip of 136 s, with over 4 GiB cached.
        if (
            is_graph_shape
            and decode_graph is None
            and not current_platform.is_cuda()
            and trunk_shape in self.eager_shapes
            and len(self.decode_graphs) < MAX_DECODER_GRAPHS
        ):
            decode_graph = self.capture_decode_graph(codes)
        else:
            pass
        if decode_graph is not None:
            decode_graph.codes.copy_(codes)
            decode_graph.frame_counts.copy_(host_frame_counts, non_blocking=True)
            decode_graph.graph.replay()
            if self.captures_synthesis:
                waveforms = decode_graph.outputs
            else:
                waveforms = self.masked_waveforms(
                    decode_graph.outputs, decode_graph.frame_counts
                )
        else:
            if is_graph_shape:
                self.eager_shapes.add(trunk_shape)
            else:
                pass
            waveforms = self.decode_padded(
                codes, host_frame_counts.to(device, non_blocking=True)
            )
        return waveforms[:, : frame_count * EXTERNAL_SAMPLES_PER_FRAME]


@dataclass(frozen=True, kw_only=True)
class CodecRegistryEntry:
    """The registry's single codec: the decoder's output headroom in dB and the codec's silence frame (10,)."""

    headroom_db: float
    silence_frame: torch.Tensor


def codec_registry_entry(model_directory: str | Path) -> CodecRegistryEntry:
    """Read the codec registry and the codec's silence frame file under model_directory."""
    registry = json.loads((Path(model_directory) / CODEC_REGISTRY).read_text())
    assert len(registry) == 1, sorted(registry)
    entry = next(iter(registry.values()))
    codec_name = str(entry["codec"])
    silence = json.loads(
        (
            Path(model_directory) / SILENCE_FRAME_FILE.format(codec=codec_name)
        ).read_text()
    )
    assert (
        silence["codec"] == codec_name and len(silence["frame"]) == CODEBOOK_COUNT
    ), silence
    return CodecRegistryEntry(
        headroom_db=float(entry["decoder"]["headroom_db"]),
        silence_frame=torch.tensor(
            [int(code) for code in silence["frame"]], dtype=torch.int64
        ),
    )
