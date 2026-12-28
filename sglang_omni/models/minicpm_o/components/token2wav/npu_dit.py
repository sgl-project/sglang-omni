# SPDX-License-Identifier: Apache-2.0
"""Fuse broadcast modulation and residual updates inside Ascend FP32 chunk graphs."""

from concurrent.futures import ThreadPoolExecutor

import torch
import triton
import triton.language as tl

# note (GitWJW): A tile covers two full frames or 64 channels of a transposed chunk.
FRAME_TILE = 2
CHANNEL_TILE = 64
MAX_CHUNK_FRAMES = 54


# note (GitWJW): Runtime frame counts and operation selectors share binaries across both chunk sizes.
@triton.jit(do_not_specialize=["length", "residual"])
def transform_tiles(
    frames,
    factor,
    extra,
    result,
    length,
    CHANNELS: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    residual,
    BLOCK: tl.constexpr,
    MAX_FRAMES: tl.constexpr,
):
    index = tl.program_id(0)
    if TRANSPOSE:
        sample = index // (CHANNELS // BLOCK)
        channel = index % (CHANNELS // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        time = tl.arange(0, MAX_FRAMES)
        source = (
            frames + (sample * CHANNELS + channel[:, None]) * length + time[None, :]
        )
        data = tl.trans(tl.load(source, time[None, :] < length, other=0.0))
        target = (sample * length + time[:, None]) * CHANNELS + channel[None, :]
        weights = tl.load(factor + sample * (9 * CHANNELS) + channel)
        out = data * weights[None, :] + tl.load(
            extra + target, time[:, None] < length, other=0.0
        )
        tl.store(result + target, out, time[:, None] < length)
    else:
        sample = index // (length // BLOCK)
        channel = tl.arange(0, CHANNELS)
        start = index * BLOCK * CHANNELS
        offsets = start + tl.arange(0, BLOCK)[:, None] * CHANNELS + channel[None, :]
        data = tl.load(frames + offsets)
        weights = tl.load(factor + sample * (9 * CHANNELS) + channel)
        if residual:
            out = data * weights[None, :] + tl.load(extra + offsets)
        else:
            shift = tl.load(extra + sample * (9 * CHANNELS) + channel)
            out = data * (1.0 + weights[None, :]) + shift[None, :]
        tl.store(result + offsets, out)


@triton.jit(do_not_specialize=["length", "modulate"])
def pack_history(
    frames,
    scale,
    shift,
    history,
    lengths,
    combined,
    updated,
    length,
    CHANNELS: tl.constexpr,
    TILE: tl.constexpr,
    modulate,
    MAX_FRAMES: tl.constexpr,
):
    block = tl.program_id(0)
    row = block // (CHANNELS // TILE)
    lane = tl.arange(0, TILE)
    channel = block % (CHANNELS // TILE) * TILE + lane
    time = tl.arange(0, MAX_FRAMES + 2)
    # note (GitWJW): Each row stores two consecutive histories of equal width by two frames.
    cache = history + row * (4 * CHANNELS) + channel * 2
    first = tl.load(cache)
    second = tl.load(cache + 1)
    source = frames + row * length * CHANNELS + channel
    values = tl.load(
        source[None, :] + tl.maximum(time[:, None] - 2, 0) * CHANNELS,
        time[:, None] < length + 2,
        other=0.0,
    )
    count = tl.minimum(tl.load(lengths + row).to(tl.int32), length)
    last = tl.load(source + tl.maximum(count - 1, 0) * CHANNELS)
    prior = tl.load(source + tl.maximum(count - 2, 0) * CHANNELS)
    if modulate:
        gain = 1.0 + tl.load(scale + row * (9 * CHANNELS) + channel)
        bias = tl.load(shift + row * (9 * CHANNELS) + channel)
        values = values * gain[None, :] + bias[None, :]
        last = last * gain + bias
        prior = prior * gain + bias
    else:
        pass
    values = tl.where(time[:, None] == 1, second[None, :], values)
    values = tl.where(time[:, None] == 0, first[None, :], values)
    target = combined + (block * TILE + lane) * (length + 2)
    tl.store(
        target[:, None] + time[None, :],
        tl.trans(values),
        time[None, :] < length + 2,
    )

    # note (GitWJW): A partial row may retain one or both previous frames.
    output = updated + (block * TILE + lane) * 2
    tl.store(output, tl.where(count == 0, first, tl.where(count == 1, second, prior)))
    tl.store(output + 1, tl.where(count == 0, second, last))


def warm_up_chunk_kernels(channels: int) -> None:
    """Compile shared FP32 kernels concurrently before graph capture."""
    if not hasattr(triton, "AsyncCompileMode"):
        return
    else:
        pass
    dtype = torch.float32
    with (
        ThreadPoolExecutor(max_workers=3) as executor,
        triton.AsyncCompileMode(executor),
    ):
        for transposed, tile in ((False, FRAME_TILE), (True, CHANNEL_TILE)):
            transform_tiles.warmup(
                dtype,
                dtype,
                dtype,
                dtype,
                MAX_CHUNK_FRAMES,
                channels,
                transposed,
                transposed,
                tile,
                MAX_CHUNK_FRAMES,
                grid=(1,),
            )
        pack_history.warmup(
            dtype,
            dtype,
            dtype,
            dtype,
            torch.int64,
            dtype,
            dtype,
            MAX_CHUNK_FRAMES,
            channels,
            CHANNEL_TILE,
            True,
            MAX_CHUNK_FRAMES,
            grid=(1,),
        )


def transform(
    frames: torch.Tensor,
    factor: torch.Tensor,
    extra: torch.Tensor,
    *,
    residual: bool,
) -> torch.Tensor:
    """Read one of the nine interleaved modulation vectors without slicing a copy."""
    rows, length, channels = frames.shape
    assert 0 < length <= MAX_CHUNK_FRAMES and length % FRAME_TILE == 0
    assert frames.dtype == factor.dtype == extra.dtype == torch.float32
    assert factor.shape == (rows, 1, channels) and factor.stride() == (
        9 * channels,
        9 * channels,
        1,
    )
    if residual:
        assert extra.shape == frames.shape and extra.is_contiguous()
    else:
        assert extra.shape == factor.shape and extra.stride() == factor.stride()
    output = frames.new_empty(frames.shape)
    transposed = not frames.is_contiguous()
    if transposed:
        assert residual and frames.stride() == (length * channels, 1, length)
        tile = CHANNEL_TILE
        programs = rows * channels // tile
    else:
        tile = FRAME_TILE
        programs = rows * length // tile
    transform_tiles[(programs,)](
        frames,
        factor,
        extra,
        output,
        length,
        channels,
        transposed,
        residual,
        tile,
        MAX_CHUNK_FRAMES,
    )
    return output


def prepare_convolution(
    frames: torch.Tensor,
    history: torch.Tensor,
    lengths: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    modulate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Form the native channel-first input and retain only valid frames."""
    rows, length, channels = frames.shape
    assert 0 < length <= MAX_CHUNK_FRAMES
    assert frames.is_contiguous() and history.stride() == (4 * channels, 2, 1)
    assert history.shape == (rows, channels, 2)
    assert lengths.shape == (rows,) and lengths.is_contiguous()
    combined = frames.new_empty((rows, channels, length + 2))
    updated = frames.new_empty((rows, channels, 2))
    pack_history[(rows * channels // CHANNEL_TILE,)](
        frames,
        scale,
        shift,
        history,
        lengths,
        combined,
        updated,
        length,
        channels,
        CHANNEL_TILE,
        modulate,
        MAX_CHUNK_FRAMES,
    )
    return combined, updated
