# SPDX-License-Identifier: Apache-2.0
"""Zonos3 codec encoder: 44.1 kHz reference audio to 10 x 4096 codes, with w2v-BERT semantic features."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.zonos3.components.codec import (
    CODEBOOK_COUNT,
    CONVNEXT_DEPTH,
    CONVNEXT_HIDDEN_DIMENSION,
    EXTERNAL_RESAMPLE_RATIO,
    EXTERNAL_SAMPLES_PER_FRAME,
    FLASH_ATTENTION_DEVICE_MAJOR,
    GENERATOR_CHECKPOINT,
    INTERNAL_RESAMPLE_RATIO,
    INTERNAL_SAMPLES_PER_FRAME,
    LARGE_STAGE,
    QUANTIZER_PREFIX_RENAMES,
    SAMPLE_RATE_HZ,
    SEMANTIC_DIMENSION,
    SMALL_STAGE,
    STAGE_PATCH_SIZE,
    SemanticResidualQuantizer,
    load_checkpoint_state,
)
from sglang_omni.models.zonos3.components.codec_encoder_kernels import biased_patch_down
from sglang_omni.models.zonos3.components.codec_encoder_layers import (
    RESIDUAL_UNIT_DILATIONS,
    EncoderBlock,
    encoder_transformer_forward,
)
from sglang_omni.models.zonos3.components.codec_layers import (
    CausalConv1d,
    ConvNeXtBlock,
    patch_down,
    rename_state_dict,
    sinc_resample,
)
from sglang_omni.models.zonos3.components.codec_transformer import (
    TRANSFORMER_INFIX_RENAMES,
    ProjectedTransformer,
    rotary_tables,
)
from sglang_omni.models.zonos3.components.semantic_features import (
    TEACHER_SAMPLE_RATE_HZ,
    W2vBertSemanticFeatures,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

TEACHER_DIRECTORY = "autoencoder/teacher"
TEACHER_HIDDEN_DIMENSION = 1024
# The encoder runs on zero-padded 20 s lanes; a clip longer than one lane continues on further lanes that each carry 10 s of real left context whose codes are discarded.
LANE_FRAMES = 300
LANE_CONTEXT_FRAMES = 150
# note (zhaochenyang20): Only the teacher sees the whole zero-padded lane; the acoustic encoder and the semantic modules are causal, so they run on the lane's real frames padded to a multiple of this many, one CUDA graph per length; on one H100 a 7.7 s reference encodes in 43 ms instead of the whole lane's 65 ms.
ENCODE_GRAPH_BUCKET_FRAMES = 8
# note (XXXXRT666): Lanes of concurrent references share one replay; a batch pads its lanes to this coarser bucket so each row count adds 19 graphs, not 38. On one H200 a 4.8 s reference's lane took 9.4 ms of replay alone.
BATCHED_ENCODE_GRAPH_BUCKET_FRAMES = 16
TEACHER_LANE_SAMPLES = math.ceil(
    LANE_FRAMES * EXTERNAL_SAMPLES_PER_FRAME * TEACHER_SAMPLE_RATE_HZ / SAMPLE_RATE_HZ
)

ENCODER_INPUT_CHANNELS = 64
ENCODER_INPUT_KERNEL_SIZE = 7
# (input channels, output channels, stride) per waveform downsampling block.
ENCODER_BLOCK_SHAPES = ((64, 128, 2), (128, 256, 4))
WAVEFORM_PATCH_SIZE = 23
ENCODER_TRANSFORMER_STAGES = (
    replace(SMALL_STAGE, input_dimension=5888),
    SMALL_STAGE,
    SMALL_STAGE,
    replace(SMALL_STAGE, output_dimension=640, context_frames=300),
    LARGE_STAGE,
)
ENCODER_TRANSFORMER_CHECKPOINT_INDICES = (4, 6, 8, 10, 12)
# Every encoder stage attends with 64-dimensional heads; the first runs at 16 frames per codec frame.
ENCODER_HEAD_DIMENSION = 64
FIRST_STAGE_FRAMES_PER_CODE_FRAME = 16
# The fused convolution stack reads bfloat16 convolutions in the channels-last memory cuDNN returns from sm80 on.
FUSED_ENCODER_MIN_DEVICE_MAJOR = 8
RESIDUAL_UNIT_INFIX_RENAMES: list[tuple[str, str]] = [
    (
        f".block.{unit}.module.block.{checkpoint_index}.{checkpoint_suffix}",
        f".residual_units.{unit}.{module_name}.",
    )
    for unit in range(len(RESIDUAL_UNIT_DILATIONS))
    for checkpoint_index, checkpoint_suffix, module_name in (
        (0, "", "input_activation"),
        (1, "conv.", "dilated_conv"),
        (2, "", "output_activation"),
        (3, "conv.", "pointwise_conv"),
    )
] + [(".block.3.", ".activation."), (".block.4.conv.", ".downsample_conv.")]


@dataclass(frozen=True, kw_only=True)
class ReferenceLane:
    """One lane on its clip's device: its internal-rate waveform zero padded to its length bucket, its whole zero-padded 16 kHz teacher waveform, and the frames it contributes.

    Lane frame f is clip frame source_frame + f; the lane contributes clip frames [output_start_frame, output_end_frame).
    """

    internal_waveform: torch.Tensor
    teacher_waveform: torch.Tensor
    source_frame: int
    output_start_frame: int
    output_end_frame: int

    @property
    def frame_count(self) -> int:
        """The lane's frames before its padding."""
        return self.output_end_frame - self.source_frame


@dataclass(kw_only=True)
class ReferenceEncodeGraph:
    """A captured (row count, lane length bucket): replay reads the rows' waveforms and frame counts and writes their codes in place."""

    graph: ReplayableGraph
    internal_waveform: torch.Tensor
    teacher_waveform: torch.Tensor
    lane_frame_counts: torch.Tensor
    codes: torch.Tensor


class Zonos3CodecEncoder(nn.Module):
    """Reference waveform to codes: acoustic encoder, w2v-BERT semantic codebook, residual RVQ.

    The acoustic encoder, semantic encoder and semantic head run under bf16 autocast, the quantizers in float32.
    """

    def __init__(
        self,
        semantic_features: W2vBertSemanticFeatures,
        to_internal_kernel: torch.Tensor,
    ) -> None:
        super().__init__()
        # Keep the original float32 kernel on the host. The resampler caches its device matrix.
        self.to_internal_kernel: torch.Tensor = to_internal_kernel
        self.input_conv = CausalConv1d(
            1, ENCODER_INPUT_CHANNELS, ENCODER_INPUT_KERNEL_SIZE
        )
        self.downsample_blocks = nn.ModuleList(
            EncoderBlock(input_channels, output_channels, stride)
            for input_channels, output_channels, stride in ENCODER_BLOCK_SHAPES
        )
        self.transformer_stages = nn.ModuleList(
            ProjectedTransformer(spec) for spec in ENCODER_TRANSFORMER_STAGES
        )
        self.semantic_encoder = nn.Sequential(
            nn.Conv1d(TEACHER_HIDDEN_DIMENSION, SEMANTIC_DIMENSION, 1),
            *(
                ConvNeXtBlock(SEMANTIC_DIMENSION, CONVNEXT_HIDDEN_DIMENSION)
                for _ in range(CONVNEXT_DEPTH)
            ),
        )
        self.quantizer = SemanticResidualQuantizer()
        self.semantic_features = semantic_features
        self.encode_graphs: dict[tuple[int, int], ReferenceEncodeGraph] = {}
        # The largest captured row count; batches of more lanes than this replay in parts.
        self.max_encode_batch: int = 1
        # Plain attributes, set on the encoder's device after loading: RoPE tables of the longest lane's first stage, which every stage slices.
        self.rotary_cos: torch.Tensor | None = None
        self.rotary_signed_sin: torch.Tensor | None = None
        self.uses_fused_encoder: bool = False
        self.uses_flash_attention: bool = False

    @classmethod
    def from_model_directory(
        cls, model_directory: str | Path, device: torch.device | str
    ) -> Zonos3CodecEncoder:
        """Load the acoustic encoder and quantizer from generator.pt and the w2v-BERT teacher."""
        model_directory = Path(model_directory)
        semantic_features = W2vBertSemanticFeatures(
            model_directory / TEACHER_DIRECTORY, SAMPLE_RATE_HZ
        )
        prefix_renames = (
            [
                ("to_internal.kernel", "to_internal_kernel"),
                ("encoder.0.conv.", "input_conv."),
                ("encoder.1.module.", "downsample_blocks.0."),
                ("encoder.2.module.", "downsample_blocks.1."),
                ("semantic_encoder.", "semantic_encoder."),
            ]
            + [
                (f"encoder.{checkpoint_index}.", f"transformer_stages.{stage_index}.")
                for stage_index, checkpoint_index in enumerate(
                    ENCODER_TRANSFORMER_CHECKPOINT_INDICES
                )
            ]
            + QUANTIZER_PREFIX_RENAMES
        )
        state = rename_state_dict(
            load_checkpoint_state(
                model_directory / GENERATOR_CHECKPOINT,
                "generator",
                device,
                prefix_renames,
            ),
            prefix_renames,
            RESIDUAL_UNIT_INFIX_RENAMES + TRANSFORMER_INFIX_RENAMES,
        )
        state |= {
            f"semantic_features.{name}": tensor
            for name, tensor in semantic_features.state_dict().items()
        }
        to_internal_kernel = state.pop("to_internal_kernel").cpu()
        with torch.device("meta"):
            encoder = cls(semantic_features, to_internal_kernel)
        encoder.load_state_dict(state, strict=True, assign=True)
        encoder = encoder.to(device).eval()
        # note (zhaochenyang20): autocast would cast these convolution and linear weights to bfloat16 on every call; holding them in bfloat16 gives the same products without the casts, while norms, scales and the quantizers keep float32.
        for module in (
            encoder.input_conv,
            encoder.downsample_blocks,
            encoder.transformer_stages,
            encoder.semantic_encoder,
            encoder.quantizer.semantic_head,
        ):
            for submodule in module.modules():
                if isinstance(submodule, nn.Linear | nn.Conv1d):
                    submodule.to(torch.bfloat16)
                else:
                    pass
        # The channels-last convolutions read each (O, I, K) weight in (O, K, I) memory.
        for module in encoder.downsample_blocks.modules():
            if isinstance(module, CausalConv1d):
                module.weight = nn.Parameter(
                    module.weight.detach().transpose(1, 2).contiguous().transpose(1, 2),
                    requires_grad=False,
                )
            else:
                pass
        for quantizer in (
            encoder.quantizer.semantic_quantizer,
            *encoder.quantizer.residual_quantizers,
        ):
            quantizer.cache_normalized_codebook()
        assert all(
            spec.model_dimension // spec.head_count == ENCODER_HEAD_DIMENSION
            for spec in ENCODER_TRANSFORMER_STAGES
        ), ENCODER_TRANSFORMER_STAGES
        # note (zhaochenyang20): the tables depend only on the frame count, so one prefix-sliced pair replaces the ten small kernels each stage of every encode spent rebuilding them, bit for bit.
        encoder.rotary_cos, encoder.rotary_signed_sin = rotary_tables(
            torch.arange(
                LANE_FRAMES * FIRST_STAGE_FRAMES_PER_CODE_FRAME,
                device=device,
                dtype=torch.float32,
            ),
            ENCODER_HEAD_DIMENSION,
        )
        if encoder.input_conv.weight.is_cuda:
            compute_capability_major, _ = torch.cuda.get_device_capability(
                encoder.input_conv.weight.device
            )
            # A ROCm device also reports type "cuda", but its libdevice lacks the kernels' rounding intrinsics.
            encoder.uses_fused_encoder = (
                current_platform.is_cuda()
                and compute_capability_major >= FUSED_ENCODER_MIN_DEVICE_MAJOR
            )
            encoder.uses_flash_attention = (
                current_platform.is_cuda()
                and compute_capability_major == FLASH_ATTENTION_DEVICE_MAJOR
            )
        else:
            pass
        return encoder

    def lane_codes(
        self,
        internal_waveform: torch.Tensor,
        teacher_waveform: torch.Tensor,
        lane_frame_counts: torch.Tensor,
    ) -> torch.Tensor:
        """(B, 10, bucket frames) codes of B lanes' device waveforms, whose own frames lane_frame_counts (B,) gives; each teacher waveform always spans the whole lane."""
        device_type = internal_waveform.device.type
        assert self.rotary_cos is not None and self.rotary_signed_sin is not None
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            hidden_states = F.conv1d(
                F.pad(internal_waveform[:, None], (self.input_conv.left_padding, 0)),
                self.input_conv.weight,
            )
            bias = self.input_conv.bias
            for block in self.downsample_blocks:
                hidden_states, bias = block(
                    hidden_states, bias, self.uses_fused_encoder
                )
            hidden_states = biased_patch_down(
                hidden_states, bias, WAVEFORM_PATCH_SIZE, self.uses_fused_encoder
            )
            for stage_index, stage in enumerate(self.transformer_stages):
                if stage_index == 0:
                    pass
                else:
                    hidden_states = patch_down(hidden_states, STAGE_PATCH_SIZE)
                hidden_states = encoder_transformer_forward(
                    stage,
                    hidden_states,
                    self.rotary_cos,
                    self.rotary_signed_sin,
                    self.uses_fused_encoder,
                    uses_flash_attention=self.uses_flash_attention,
                )
        semantic_states = self.semantic_features(
            teacher_waveform, LANE_FRAMES, hidden_states.shape[-1], lane_frame_counts
        )
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            semantic_states = self.semantic_encoder(semantic_states)
        semantic_codes, semantic_quantized = self.quantizer.semantic_quantizer.encode(
            semantic_states.float()
        )
        with torch.autocast(device_type, dtype=torch.bfloat16, cache_enabled=False):
            semantic_prediction = self.quantizer.semantic_head(semantic_quantized)
        residual_codes = self.quantizer.encode_residual(
            hidden_states, semantic_prediction
        )
        return torch.cat([semantic_codes[:, None], residual_codes], dim=1)

    @torch.inference_mode()
    def capture_encode_graphs(self, max_encode_batch: int) -> None:
        """Let up to max_encode_batch lanes encode together and, before serving so no capture overlaps the vocoder's, capture every lane length bucket of each power of two rows up to the one that holds them."""
        device = self.input_conv.weight.device
        graph_backend = current_platform.get_device_graph_backend(device)
        if graph_backend is None:
            return
        else:
            pass
        device_module = torch.get_device_module(device)
        with device_module.device(device):
            current_stream = device_module.current_stream(device)
            graph_pool = graph_backend.graph_pool_handle()
            graph_stream = device_module.Stream(device=device)
            # note (zhaochenyang20): the graphs share one pool, so longest first each shorter bucket reuses blocks the longer ones freed; on one H100 the reference encoder reserved 8.8 GiB shortest first and 5.3 GiB longest first.
            for exponent in reversed(range((max_encode_batch - 1).bit_length() + 1)):
                row_count = 1 << exponent
                for bucket_frames in reversed(encode_graph_buckets(row_count)):
                    internal_waveform = torch.zeros(
                        row_count,
                        bucket_frames * INTERNAL_SAMPLES_PER_FRAME,
                        device=device,
                    )
                    teacher_waveform = torch.zeros(
                        row_count, TEACHER_LANE_SAMPLES, device=device
                    )
                    lane_frame_counts = torch.full(
                        (row_count,), bucket_frames, device=device
                    )
                    graph_stream.wait_stream(current_stream)
                    with device_module.stream(graph_stream):
                        self.lane_codes(
                            internal_waveform, teacher_waveform, lane_frame_counts
                        )
                    current_stream.wait_stream(graph_stream)
                    with graph_backend.capture(
                        pool=graph_pool, stream=graph_stream, thread_local_errors=True
                    ) as graph:
                        codes = self.lane_codes(
                            internal_waveform, teacher_waveform, lane_frame_counts
                        )
                    self.encode_graphs[row_count, bucket_frames] = ReferenceEncodeGraph(
                        graph=graph,
                        internal_waveform=internal_waveform,
                        teacher_waveform=teacher_waveform,
                        lane_frame_counts=lane_frame_counts,
                        codes=codes,
                    )
            self.max_encode_batch = max_encode_batch

    def reference_lanes(self, waveform: torch.Tensor) -> list[ReferenceLane]:
        """Cut a (1, samples) 44.1 kHz waveform into lanes on its device, where both resamplers run."""
        assert waveform.dim() == 2 and waveform.shape[0] == 1, waveform.shape
        waveform = waveform.float()
        frame_count = math.ceil(waveform.shape[-1] / EXTERNAL_SAMPLES_PER_FRAME)
        external_waveform = F.pad(
            waveform, (0, frame_count * EXTERNAL_SAMPLES_PER_FRAME - waveform.shape[-1])
        )
        internal_waveform = sinc_resample(
            waveform,
            self.to_internal_kernel,
            EXTERNAL_RESAMPLE_RATIO,
            INTERNAL_RESAMPLE_RATIO,
        )
        internal_waveform = F.pad(
            internal_waveform,
            (0, frame_count * INTERNAL_SAMPLES_PER_FRAME - internal_waveform.shape[-1]),
        )
        lanes: list[ReferenceLane] = []
        output_start_frame = 0
        while output_start_frame < frame_count:
            source_frame = max(output_start_frame - LANE_CONTEXT_FRAMES, 0)
            output_end_frame = min(frame_count, source_frame + LANE_FRAMES)
            lane_frames = output_end_frame - source_frame
            bucket_frames = lane_bucket_frames(lane_frames, 1)
            lanes.append(
                ReferenceLane(
                    internal_waveform=F.pad(
                        internal_waveform[
                            :,
                            source_frame
                            * INTERNAL_SAMPLES_PER_FRAME : output_end_frame
                            * INTERNAL_SAMPLES_PER_FRAME,
                        ],
                        (0, (bucket_frames - lane_frames) * INTERNAL_SAMPLES_PER_FRAME),
                    ),
                    teacher_waveform=self.semantic_features.teacher_waveform(
                        F.pad(
                            external_waveform[
                                :,
                                source_frame
                                * EXTERNAL_SAMPLES_PER_FRAME : output_end_frame
                                * EXTERNAL_SAMPLES_PER_FRAME,
                            ],
                            (
                                0,
                                (LANE_FRAMES - lane_frames)
                                * EXTERNAL_SAMPLES_PER_FRAME,
                            ),
                        )
                    ),
                    source_frame=source_frame,
                    output_start_frame=output_start_frame,
                    output_end_frame=output_end_frame,
                )
            )
            output_start_frame = output_end_frame
        return lanes

    @torch.inference_mode()
    def encode_lane_batch(self, lanes: list[ReferenceLane]) -> torch.Tensor:
        """(lanes, 10, bucket frames) device codes of lanes encoded together, a view the next replay overwrites.

        One replay of the smallest captured power of two rows that holds them, or an eager pass. Rows never mix, so the rows past the lanes keep whatever an earlier replay left.
        """
        device = self.input_conv.weight.device
        lane_count = len(lanes)
        row_count = 1 << (lane_count - 1).bit_length()
        bucket_frames = lane_bucket_frames(
            max(lane.internal_waveform.shape[1] for lane in lanes)
            // INTERNAL_SAMPLES_PER_FRAME,
            row_count,
        )
        encode_graph = self.encode_graphs.get((row_count, bucket_frames))
        if encode_graph is None:
            internal_waveform = torch.zeros(
                lane_count, bucket_frames * INTERNAL_SAMPLES_PER_FRAME, device=device
            )
            teacher_waveform = torch.zeros(
                lane_count, TEACHER_LANE_SAMPLES, device=device
            )
            lane_frame_counts = torch.empty(
                lane_count, dtype=torch.int64, device=device
            )
        else:
            internal_waveform = encode_graph.internal_waveform
            teacher_waveform = encode_graph.teacher_waveform
            lane_frame_counts = encode_graph.lane_frame_counts
        for row, lane in enumerate(lanes):
            sample_count = lane.internal_waveform.shape[1]
            internal_waveform[row, :sample_count].copy_(lane.internal_waveform[0])
            if sample_count < internal_waveform.shape[1]:
                internal_waveform[row, sample_count:].zero_()
            else:
                pass
            teacher_waveform[row].copy_(lane.teacher_waveform[0])
            lane_frame_counts[row].fill_(lane.frame_count)
        if encode_graph is None:
            return self.lane_codes(
                internal_waveform, teacher_waveform, lane_frame_counts
            )
        else:
            encode_graph.graph.replay()
            return encode_graph.codes[:lane_count]

    @torch.inference_mode()
    def encode_lanes(self, lanes: list[ReferenceLane]) -> torch.Tensor:
        """(10, frames) device codes of a clip's lanes, each encoded alone."""
        return stitch_lane_codes(
            lanes, [self.encode_lane_batch([lane])[0].clone() for lane in lanes]
        )


def encode_graph_buckets(row_count: int) -> tuple[int, ...]:
    """Captured lane lengths in frames of a row count, finer for a lane alone."""
    bucket_frames = (
        ENCODE_GRAPH_BUCKET_FRAMES
        if row_count == 1
        else BATCHED_ENCODE_GRAPH_BUCKET_FRAMES
    )
    return (*range(bucket_frames, LANE_FRAMES, bucket_frames), LANE_FRAMES)


def lane_bucket_frames(lane_frames: int, row_count: int) -> int:
    """The captured lane length of a row count that holds lane_frames frames."""
    return next(
        bucket_frames
        for bucket_frames in encode_graph_buckets(row_count)
        if bucket_frames >= lane_frames
    )


def stitch_lane_codes(
    lanes: list[ReferenceLane], lane_codes: list[torch.Tensor]
) -> torch.Tensor:
    """(10, frames) codes of a clip from its lanes' (10, bucket frames) codes, on their device."""
    codes = torch.empty(
        (CODEBOOK_COUNT, lanes[-1].output_end_frame),
        dtype=lane_codes[0].dtype,
        device=lane_codes[0].device,
    )
    for lane, codes_of_lane in zip(lanes, lane_codes, strict=True):
        codes[:, lane.output_start_frame : lane.output_end_frame] = codes_of_lane[
            :,
            lane.output_start_frame
            - lane.source_frame : lane.output_end_frame
            - lane.source_frame,
        ]
    return codes
