# SPDX-License-Identifier: Apache-2.0
"""Channels-last HiFi-GAN residual convolutions for NVIDIA inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.platforms import current_platform
from sglang_omni.utils.channels_last_conv import channels_last_conv1d

ELEMENTS_PER_PROGRAM = 1024
WAVEFORM_TILE_FRAMES = 128
WIDE_WAVEFORM_TILE_FRAMES = 256
CONV_POST_TILE_FRAMES = 256
CONV_POST_KERNEL_SIZE = 7
NARROW_CHANNELS = (16, 24, 32, 48, 64)
CONV_POST_CHANNELS = (8, 16, 24, 32)

if current_platform.is_cuda():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit(do_not_specialize=["frames"])
    def mask_and_activate_kernel(
        hidden: tl.tensor,
        activated: tl.tensor,
        valid_lengths: tl.tensor,
        frames: tl.tensor,
        CHANNELS: tl.constexpr,
        SLOPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        batch = tl.program_id(1).to(tl.int64)
        positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = frames * CHANNELS
        inside = positions < total
        valid_len = tl.load(valid_lengths + batch)
        frame = positions // CHANNELS
        keep = frame < valid_len
        offset = batch * total + positions
        value = tl.load(hidden + offset, mask=inside, other=0.0)
        # note (XXXXRT666): valid frames already hold the right residual in hidden; only write zeros past valid_len.
        if (tl.program_id(0) * BLOCK + BLOCK - 1) // CHANNELS >= valid_len:
            tl.store(hidden + offset, 0.0, mask=inside & (~keep))
        else:
            pass
        masked = tl.where(keep, value, 0.0).to(value.dtype)
        output = tl.where(
            masked >= 0.0,
            masked,
            (masked.to(tl.float32) * SLOPE).to(value.dtype),
        )
        tl.store(activated + offset, output, mask=inside)

    @triton.jit(do_not_specialize=["frames", "mask_pitch", "dilation", "output_scale"])
    def narrow_convolution_kernel(
        inputs: tl.tensor,
        weight: tl.tensor,
        bias: tl.tensor,
        mask: tl.tensor,
        valid_lengths: tl.tensor,
        residual: tl.tensor,
        total: tl.tensor,
        activation: tl.tensor,
        frames: tl.tensor,
        mask_pitch: tl.tensor,
        dilation: tl.tensor,
        output_scale: tl.tensor,
        CHANNELS: tl.constexpr,
        TAPS: tl.constexpr,
        SLOPE: tl.constexpr,
        ROWS: tl.constexpr,
        COLUMNS: tl.constexpr,
        TILE: tl.constexpr,
        STAGES: tl.constexpr,
        MODE: tl.constexpr,
        DILATED: tl.constexpr,
        USE_VALID_LENGTHS: tl.constexpr,
        ACCUMULATE: tl.constexpr,
        APPLY_OUTPUT_SCALE: tl.constexpr,
        OUTPUT_SLOPE: tl.constexpr,
    ) -> None:
        batch = tl.program_id(1).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        column = tl.arange(0, COLUMNS)
        base = batch * frames * CHANNELS
        offset = base + row[:, None] * CHANNELS + column[None, :]
        inside = (row[:, None] < frames) & (column[None, :] < CHANNELS)
        if USE_VALID_LENGTHS:
            valid_len = tl.load(valid_lengths + batch)
            # note (XXXXRT666): The generator masks the residual before the first block. A tile wholly past the row's end stays zero through every block.
            if tl.program_id(0) * ROWS >= valid_len:
                if total is not None:
                    tl.store(total + offset, 0.0, mask=inside)
                else:
                    pass
                if activation is not None:
                    tl.store(activation + offset, 0.0, mask=inside)
                else:
                    pass
                return
            else:
                pass
        else:
            pass
        sums = tl.full((ROWS, COLUMNS), 0.0, tl.float32)
        half_taps: tl.constexpr = TAPS // 2
        total_k: tl.constexpr = TAPS * CHANNELS
        # note (XXXXRT666): MODE 0 reads pre-transposed [K, C, C] per tap; MODE 1 reads pre-transposed [K * C, COLUMNS] packed tiles; MODE 2 keeps static unrolled tiles for 24-channel weights.
        if MODE == 0:
            for tap in tl.range(0, TAPS, num_stages=STAGES):
                frame = row + (tap - half_taps) * dilation
                values = tl.load(
                    inputs + base + frame[:, None] * CHANNELS + column[None, :],
                    mask=(frame[:, None] >= 0) & (frame[:, None] < frames),
                    other=0.0,
                )
                weights = tl.load(
                    weight
                    + (tap * COLUMNS + column[:, None]) * COLUMNS
                    + column[None, :]
                )
                sums = tl.dot(values, weights, sums)
        elif MODE == 1:
            row_base = (row[:, None] - half_taps * dilation) * CHANNELS
            for start in tl.range(0, total_k, TILE, num_stages=STAGES):
                inner = start + tl.arange(0, TILE)
                source = row_base + inner[None, :]
                if DILATED:
                    source += (inner[None, :] // CHANNELS) * CHANNELS * (dilation - 1)
                else:
                    pass
                source = tl.max_contiguous(tl.multiple_of(source, (1, 8)), (1, 8))
                valid = inner < total_k
                values = tl.load(
                    inputs + base + source,
                    mask=(source >= 0) & (source < frames * CHANNELS) & valid[None, :],
                    other=0.0,
                )
                weights = tl.load(
                    weight + inner[:, None] * COLUMNS + column[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                sums = tl.dot(values, weights, sums)
        else:
            row_base = (row[:, None] - half_taps * dilation) * CHANNELS
            for start in tl.static_range(0, total_k, TILE):
                inner = start + tl.arange(0, TILE)
                if DILATED:
                    source = (
                        row_base
                        + inner[None, :]
                        + (inner[None, :] // CHANNELS) * CHANNELS * (dilation - 1)
                    )
                else:
                    source = row_base + inner[None, :]
                source = tl.max_contiguous(tl.multiple_of(source, (1, 8)), (1, 8))
                valid = inner < total_k
                values = tl.load(
                    inputs + base + source,
                    mask=(source >= 0) & (source < frames * CHANNELS) & valid[None, :],
                    other=0.0,
                )
                weights = tl.load(
                    weight + inner[:, None] * COLUMNS + column[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                sums = tl.dot(values, weights, sums)
        if USE_VALID_LENGTHS:
            keep = row < valid_len
        else:
            keep = (
                tl.load(mask + batch * mask_pitch + row, mask=row < frames, other=0.0)
                != 0.0
            )
        biases = tl.load(bias + column, mask=column < CHANNELS, other=0.0)
        update = (sums.to(tl.float16) + biases[None, :]).to(tl.float16)
        update = tl.where(keep[:, None], update, 0.0).to(tl.float16)
        if residual is not None:
            skip = tl.load(residual + offset, mask=inside, other=0.0)
            update = (update + skip).to(tl.float16)
            if ACCUMULATE:
                update = (update + tl.load(total + offset, mask=inside, other=0.0)).to(
                    tl.float16
                )
            else:
                pass
            if APPLY_OUTPUT_SCALE:
                stored = (update.to(tl.float32) * output_scale).to(tl.float16)
                if OUTPUT_SLOPE > 0.0:
                    stored = tl.where(
                        stored >= 0.0,
                        stored,
                        (stored.to(tl.float32) * OUTPUT_SLOPE).to(tl.float16),
                    )
                else:
                    pass
                tl.store(total + offset, stored, mask=inside)
            else:
                tl.store(total + offset, update, mask=inside)
        else:
            pass
        if activation is not None:
            activated = tl.where(update >= 0.0, update, update.to(tl.float32) * SLOPE)
            tl.store(activation + offset, activated, mask=inside)
        else:
            pass

    @triton.jit(
        do_not_specialize=[
            "frames",
            "padded_frames",
            "left",
            "input_pitch",
            "mask_pitch",
            "output_scale",
        ]
    )
    def residual_activation_kernel(
        update: tl.tensor,
        bias: tl.tensor,
        mask: tl.tensor,
        valid_lengths: tl.tensor,
        residual: tl.tensor,
        total: tl.tensor,
        activation: tl.tensor,
        frames: tl.tensor,
        padded_frames: tl.tensor,
        left: tl.tensor,
        input_pitch: tl.tensor,
        mask_pitch: tl.tensor,
        output_scale: tl.tensor,
        CHANNELS: tl.constexpr,
        SLOPE: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_VALID_LENGTHS: tl.constexpr,
        ACCUMULATE: tl.constexpr,
        APPLY_OUTPUT_SCALE: tl.constexpr,
        OUTPUT_SLOPE: tl.constexpr,
    ) -> None:
        batch = tl.program_id(1).to(tl.int64)
        positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        frame = positions // CHANNELS - left
        inside = (frame >= 0) & (frame < frames)
        if USE_VALID_LENGTHS:
            keep = inside & (frame < tl.load(valid_lengths + batch))
        else:
            keep = (
                tl.load(mask + batch * mask_pitch + frame, mask=inside, other=0.0) != 0
            )
        shifted = positions - left * CHANNELS
        value = tl.load(update + batch * input_pitch + shifted, mask=inside, other=0.0)
        # note (XXXXRT666): keep both rounding points of cuDNN bias addition followed by the masked residual.
        value = (value + tl.load(bias + positions % CHANNELS)).to(value.dtype)
        value = tl.where(keep, value, 0.0).to(value.dtype)
        if residual is not None:
            offset = batch * frames * CHANNELS + shifted
            skip = tl.load(residual + offset, mask=inside, other=0.0)
            value = (value + skip).to(value.dtype)
            if ACCUMULATE:
                value = (value + tl.load(total + offset, mask=inside, other=0.0)).to(
                    value.dtype
                )
            else:
                pass
            if APPLY_OUTPUT_SCALE:
                stored = (value.to(tl.float32) * output_scale).to(value.dtype)
                if OUTPUT_SLOPE > 0.0:
                    stored = tl.where(
                        stored >= 0.0,
                        stored,
                        (stored.to(tl.float32) * OUTPUT_SLOPE).to(value.dtype),
                    )
                else:
                    pass
                tl.store(total + offset, stored, mask=inside)
            else:
                tl.store(total + offset, value, mask=inside)
        else:
            pass
        if activation is not None:
            activated = tl.where(value >= 0.0, value, value.to(tl.float32) * SLOPE)
            tl.store(
                activation + batch * padded_frames * CHANNELS + positions,
                activated,
                mask=positions < padded_frames * CHANNELS,
            )
        else:
            pass

    @triton.jit(do_not_specialize=["padded_frames", "valid_frames"])
    def conv_post_tanh_kernel(
        inputs: tl.tensor,
        weight: tl.tensor,
        bias: tl.tensor,
        valid_lengths: tl.tensor,
        output: tl.tensor,
        padded_frames: tl.tensor,
        valid_frames: tl.tensor,
        CHANNELS: tl.constexpr,
        COLUMNS: tl.constexpr,
        ROWS: tl.constexpr,
        TAPS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ) -> None:
        batch = tl.program_id(1).to(tl.int64)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        column = tl.arange(0, COLUMNS)
        column_valid = column < CHANNELS
        valid_len = tl.load(valid_lengths + batch)
        if tl.program_id(0) * ROWS >= valid_len:
            tl.store(output + batch * valid_frames + row, 0.0, mask=row < valid_frames)
            return
        else:
            pass
        input_base = batch * padded_frames * CHANNELS
        accumulator = tl.zeros((ROWS,), dtype=tl.float32)
        for tap in tl.static_range(0, TAPS):
            frame = row + (tap - TAPS // 2)
            frame_valid = (frame >= 0) & (frame < padded_frames)
            values = tl.load(
                inputs + input_base + frame[:, None] * CHANNELS + column[None, :],
                mask=frame_valid[:, None] & column_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            weights = tl.load(
                weight + tap * CHANNELS + column, mask=column_valid, other=0.0
            ).to(tl.float32)
            accumulator += tl.sum(values * weights[None, :], axis=1)
        if HAS_BIAS:
            accumulator += tl.load(bias).to(tl.float32)
        else:
            pass
        wave = libdevice.tanh(accumulator).to(tl.float16)
        wave = tl.where(row < valid_len, wave, 0.0).to(tl.float16)
        tl.store(output + batch * valid_frames + row, wave, mask=row < valid_frames)

else:
    pass


def pack_narrow_weight(layer: nn.Conv1d) -> torch.Tensor | None:
    """Pre-transpose FP16 narrow residual weights once so narrow_convolution_kernel loads contiguous columns."""
    weight = layer.weight
    channels = weight.shape[0]
    if (
        not weight.is_cuda
        or weight.dtype != torch.float16
        or channels not in NARROW_CHANNELS
    ):
        return None
    else:
        pass
    # note (XXXXRT666): channels_last_weight gives [out, in, tap] with (out, tap, in) strides.
    transposed = weight.permute(2, 1, 0).contiguous()
    columns = triton.next_power_of_2(channels)
    if channels != columns:
        taps = weight.shape[2]
        return F.pad(
            transposed.reshape(taps * channels, channels), (0, columns - channels)
        ).contiguous()
    else:
        return transposed


def pack_conv_post_weight(layer: nn.Conv1d) -> torch.Tensor | None:
    """Pre-transpose the final 7-tap projection weight [1, C, 7] to contiguous [7, C] for conv_post_tanh_kernel."""
    weight = layer.weight
    if (
        not weight.is_cuda
        or weight.dtype != torch.float16
        or weight.shape[0] != 1
        or weight.shape[1] not in CONV_POST_CHANNELS
        or weight.shape[2] != CONV_POST_KERNEL_SIZE
    ):
        return None
    else:
        return weight[0].transpose(0, 1).contiguous()


def mask_and_activate(
    hidden: torch.Tensor,
    valid_lengths: torch.Tensor,
    slope: float,
) -> torch.Tensor:
    """Zero padded tail frames of hidden in place and return leaky_relu(masked, slope) in one pass."""
    batch, frames, channels = hidden.shape
    activated = torch.empty_like(hidden)
    grid = (triton.cdiv(frames * channels, ELEMENTS_PER_PROGRAM), batch)
    mask_and_activate_kernel[grid](
        hidden,
        activated,
        valid_lengths,
        frames,
        channels,
        slope,
        ELEMENTS_PER_PROGRAM,
    )
    return activated


def fused_conv_post_tanh(
    hidden: torch.Tensor,
    conv_post: nn.Conv1d,
    packed_weight: torch.Tensor | None,
    valid_lengths: torch.Tensor,
    valid_frames: int,
) -> torch.Tensor:
    """Apply the final 7-tap waveform projection, tanh and valid-length mask in one pass."""
    batch, padded_frames, channels = hidden.shape
    weight = (
        packed_weight if packed_weight is not None else pack_conv_post_weight(conv_post)
    )
    if (
        weight is not None
        and hidden.is_cuda
        and hidden.dtype == torch.float16
        and channels in CONV_POST_CHANNELS
        and conv_post.kernel_size[0] == CONV_POST_KERNEL_SIZE
        and conv_post.out_channels == 1
    ):
        output = hidden.new_empty((batch, 1, valid_frames))
        grid = (triton.cdiv(valid_frames, CONV_POST_TILE_FRAMES), batch)
        conv_post_tanh_kernel[grid](
            hidden,
            weight,
            conv_post.bias,
            valid_lengths,
            output,
            padded_frames,
            valid_frames,
            channels,
            triton.next_power_of_2(channels),
            CONV_POST_TILE_FRAMES,
            CONV_POST_KERNEL_SIZE,
            conv_post.bias is not None,
            num_warps=4,
        )
        return output
    else:
        waveform = (
            F.conv2d(
                hidden.transpose(1, 2).unsqueeze(2),
                conv_post.weight.unsqueeze(2),
                conv_post.bias,
                padding=(0, conv_post.padding[0]),
            )
            .squeeze(2)
            .tanh()[:, :, :valid_frames]
        )
        mask = (
            torch.arange(valid_frames, device=hidden.device)
            < valid_lengths[:, None, None]
        )
        return waveform * mask


def residual_convolution(
    inputs: torch.Tensor,
    layer: nn.Conv1d,
    mask: torch.Tensor | None,
    residual: torch.Tensor | None,
    next_convolution: nn.Conv1d | None,
    slope: float,
    accumulated: torch.Tensor | None = None,
    *,
    frames: int | None = None,
    valid_lengths: torch.Tensor | None = None,
    packed_weight: torch.Tensor | None = None,
    output_scale: float = 1.0,
    output_leaky_slope: float = 0.0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return the residual sum and the next convolution's activated, phase-padded input."""
    batch, input_frames, channels = inputs.shape
    if frames is None:
        frames = mask.shape[1] if mask is not None else input_frames
    else:
        pass
    if accumulated is not None:
        total = accumulated
    else:
        total = torch.empty_like(residual) if residual is not None else None
    use_valid_lengths = valid_lengths is not None
    mask_pitch = mask.stride(0) if mask is not None and mask.shape[0] > 1 else 0
    apply_output_scale = (
        residual is not None
        and next_convolution is None
        and (output_scale != 1.0 or output_leaky_slope > 0.0)
    )
    if inputs.dtype == torch.float16 and channels in NARROW_CHANNELS:
        activated = torch.empty_like(inputs) if next_convolution is not None else None
        taps = layer.kernel_size[0]
        dilation = layer.dilation[0]
        dilated = dilation > 1
        columns = triton.next_power_of_2(channels)
        if channels == columns:
            mode = 0
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            rows = (
                WIDE_WAVEFORM_TILE_FRAMES
                if (channels == 16 and taps >= 7) or (channels == 32 and dilated)
                else WAVEFORM_TILE_FRAMES
            )
            tile = columns
            stages = 4 if channels == 16 and taps <= 3 else 3
            warps = 4
        elif channels == 48:
            mode = 1
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            rows = WAVEFORM_TILE_FRAMES
            tile = 64
            stages = 2 if dilated else 3
            warps = 4 if dilated else 8
        else:
            mode = 2
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            if taps >= 11 or dilated:
                rows = WIDE_WAVEFORM_TILE_FRAMES
                warps = 8
            elif taps <= 3:
                rows = 64
                warps = 4
            else:
                rows = WAVEFORM_TILE_FRAMES
                warps = 4
            tile = 32
            stages = 2
        grid = (triton.cdiv(frames, rows), batch)
        narrow_convolution_kernel[grid](
            inputs,
            weight_tensor,
            layer.bias,
            mask,
            valid_lengths,
            residual,
            total,
            activated,
            frames,
            mask_pitch,
            dilation,
            output_scale,
            channels,
            taps,
            slope,
            rows,
            columns,
            tile,
            stages,
            mode,
            dilated,
            use_valid_lengths,
            accumulated is not None,
            apply_output_scale,
            output_leaky_slope,
            num_warps=warps,
        )
        return total, activated
    elif layer.dilation[0] == 1:
        update = (
            F.conv2d(
                inputs.transpose(1, 2).unsqueeze(2),
                layer.weight.unsqueeze(2),
                padding=(0, layer.padding[0]),
            )
            .squeeze(2)
            .transpose(1, 2)
        )
    else:
        update = channels_last_conv1d(
            inputs, layer, layer.weight, None, inputs.shape[1] - 2 * layer.padding[0]
        )
    dilation = 1 if next_convolution is None else next_convolution.dilation[0]
    left = next_convolution.padding[0] if dilation > 1 else 0
    padded = triton.cdiv(frames + 2 * left, dilation) * dilation
    activated = (
        update.new_empty((batch, padded, channels))
        if next_convolution is not None
        else None
    )
    grid = (triton.cdiv(padded * channels, ELEMENTS_PER_PROGRAM), batch)
    residual_activation_kernel[grid](
        update,
        layer.bias,
        mask,
        valid_lengths,
        residual,
        total,
        activated,
        frames,
        padded,
        left,
        update.stride(0),
        mask_pitch,
        output_scale,
        channels,
        slope,
        ELEMENTS_PER_PROGRAM,
        use_valid_lengths,
        accumulated is not None,
        apply_output_scale,
        output_leaky_slope,
    )
    return total, activated


def fused_residual_block(
    hidden: torch.Tensor,
    activated: torch.Tensor,
    mask: torch.Tensor | None,
    dilated: nn.ModuleList,
    regular: nn.ModuleList,
    slope: float,
    accumulated: torch.Tensor | None,
    *,
    valid_lengths: torch.Tensor | None = None,
    packed_weights: dict[int, torch.Tensor | None] | None = None,
    output_scale: float = 1.0,
    output_leaky_slope: float = 0.0,
) -> torch.Tensor:
    """Use one kernel between adjacent convolutions, including the padding for the next dilation."""
    frames = hidden.shape[1]
    for index, (first, second) in enumerate(zip(dilated, regular, strict=True)):
        _, activated = residual_convolution(
            activated,
            first,
            mask,
            None,
            second,
            slope,
            frames=frames,
            valid_lengths=valid_lengths,
            packed_weight=(
                None if packed_weights is None else packed_weights.get(id(first))
            ),
        )
        assert activated is not None
        following = dilated[index + 1] if index + 1 < len(dilated) else None
        is_last = following is None
        hidden, activated = residual_convolution(
            activated,
            second,
            mask,
            hidden,
            following,
            slope,
            accumulated if is_last else None,
            frames=frames,
            valid_lengths=valid_lengths,
            packed_weight=(
                None if packed_weights is None else packed_weights.get(id(second))
            ),
            output_scale=output_scale if is_last else 1.0,
            output_leaky_slope=output_leaky_slope if is_last else 0.0,
        )
        assert hidden is not None
    return hidden


@dataclass(kw_only=True)
class WaveformGraph:
    """One capacity of rows and frames. Results must outlive the next replay."""

    graph: torch.cuda.CUDAGraph
    latent: torch.Tensor
    timbre_bias: torch.Tensor | None
    lengths: torch.Tensor
    waveform: torch.Tensor

    def replay(
        self,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        frame_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        rows, _, frames = latent.shape
        if frame_lengths is None:
            self.lengths[:rows].fill_(frames)
        else:
            self.lengths[:rows].copy_(frame_lengths)
        self.lengths[rows:].zero_()
        # note (XXXXRT666): the kernels take the channels in whole strips, so the graph may have more of them.
        self.latent[:rows, : latent.shape[1], :frames].copy_(latent)
        self.latent[:rows, :, frames:].zero_()
        if self.timbre_bias is not None:
            assert timbre_bias is not None
            self.timbre_bias[:rows].copy_(timbre_bias)
        else:
            pass
        self.graph.replay()
        samples_per_frame = self.waveform.shape[-1] // self.latent.shape[-1]
        return self.waveform[:rows, :, : frames * samples_per_frame].clone()
