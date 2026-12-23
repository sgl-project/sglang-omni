# SPDX-License-Identifier: Apache-2.0
"""Capture reachable AudioVAE cold starts, warm steps and single-stream drains."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import torch
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc

from sglang_omni.models.dots_tts.codec_state_arena import CodecStateArena
from sglang_omni.models.dots_tts.incremental_codec import DotsIncrementalDecoder
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph

logger = logging.getLogger(__name__)

GRAPH_CAPTURE_DEVICE_TYPES = frozenset({"cuda", "xpu"})


@dataclass
class DecoderGraph:
    graph: ReplayableGraph
    frames: torch.Tensor
    state: torch.Tensor
    audio: torch.Tensor
    updated: torch.Tensor

    def replay(
        self, frames: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.frames.copy_(frames)
        self.state.copy_(state)
        self.graph.replay()
        return self.audio.clone(), self.updated.clone()


class IncrementalCodecRunner:
    def __init__(
        self, decoder: DotsIncrementalDecoder, chunk_size: int, patch_size: int
    ) -> None:
        self.decoder = decoder
        self.chunk_size = chunk_size
        self.patch_size = patch_size
        self.cold_graphs: dict[tuple[int, int], DecoderGraph] = {}
        self.warm_graphs: dict[tuple[int, int], DecoderGraph] = {}
        # note (0xtoward): The vocoder sends the first two patches individually.
        first = min(2, math.ceil(decoder.warm_frames / patch_size)) * patch_size
        remaining = max(0, decoder.warm_frames - first)
        self.cold_widths = sorted(
            {first, first + math.ceil(remaining / chunk_size) * chunk_size}
        )

    @property
    def graph_count(self) -> int:
        return len(self.cold_graphs) + len(self.warm_graphs)

    def run_cold(
        self, window: torch.Tensor, valid: torch.Tensor, longest: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = next((size for size in self.cold_widths if size >= longest), longest)
        frames = window[..., :width]
        captured = self.cold_graphs.get((frames.size(0), width))
        if captured is None:
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                return self.decoder.cold(frames, valid)
        else:
            return captured.replay(frames, valid)

    def run(
        self, frames: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        captured = self.warm_graphs.get((frames.size(0), frames.size(-1)))
        if captured is None:
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                return self.decoder.warm(frames, history)
        else:
            return captured.replay(frames, history)

    def capture_shapes(self, max_batch_size: int) -> list[tuple[int, int, bool]]:
        shapes = set()
        for batch in range(1, max_batch_size + 1):
            shapes.update((batch, width, True) for width in self.cold_widths)
            shapes.add((batch, self.chunk_size, False))
            if self.decoder.warm_frames <= self.patch_size:
                shapes.add((batch, self.patch_size, False))
            else:
                pass
        shapes.update(
            (1, width, False)
            for width in range(self.patch_size, self.chunk_size, self.patch_size)
        )
        shapes.add((1, self.decoder.lookahead, False))
        return sorted(shapes, reverse=True)

    @torch.no_grad()
    def capture(self, max_batch_size: int) -> None:
        weight = self.decoder.decoder.conv_pre.weight
        device = weight.device
        device_module = torch.get_device_module(device)
        graph_backend = current_platform.get_device_graph_backend(device)
        assert graph_backend is not None, f"{device} has no graph backend"
        # note (0xtoward): TF32 rounds full windows and short convolutions differently on Hopper.
        with (
            device_module.device(device),
            torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
        ):
            start = time.perf_counter()
            before = device_module.mem_get_info(device)[0]
            stream = device_module.Stream(device=device)
            stream.wait_stream(device_module.current_stream(device))
            pool = graph_backend.graph_pool_handle()
            with freeze_gc(enable_cudagraph_gc=False), device_module.stream(stream):
                for batch, width, cold in self.capture_shapes(max_batch_size):
                    frames = weight.new_zeros(batch, self.decoder.channels, width)
                    if cold:
                        state = torch.full(
                            (batch,), width, dtype=torch.long, device=device
                        )
                        decode = self.decoder.cold
                        graphs = self.cold_graphs
                    else:
                        state = weight.new_zeros(batch, self.decoder.history_size)
                        decode = self.decoder.warm
                        graphs = self.warm_graphs
                    for _ in range(2):
                        decode(frames, state)
                    with graph_backend.capture(
                        pool=pool, stream=stream, thread_local_errors=True
                    ) as graph:
                        audio, updated = decode(frames, state)
                    graphs[batch, width] = DecoderGraph(
                        graph, frames, state, audio, updated
                    )
            stream.synchronize()
            after = device_module.mem_get_info(device)[0]
            logger.info(
                f"dots.tts incremental AudioVAE captured cold={sorted(self.cold_graphs)} warm={sorted(self.warm_graphs)} "
                f"for {self.chunk_size} frames in {time.perf_counter() - start:.2f} s, "
                f"used {(before - after) / 2**30:.2f} GiB, free {after / 2**30:.2f} GiB"
            )
            self.validate(max_batch_size)

    @torch.no_grad()
    def validate(self, batch: int) -> None:
        """Check continuation against full decode, including the next state after a slot permutation."""
        decoder = self.decoder
        weight = decoder.decoder.conv_pre.weight
        device = weight.device
        length = self.cold_widths[-1]
        generator = torch.Generator(device=device).manual_seed(17)
        frames = torch.randn(
            batch,
            decoder.channels,
            length + self.chunk_size,
            dtype=weight.dtype,
            device=device,
            generator=generator,
        )
        valid = torch.full((batch,), length, device=device, dtype=torch.long)
        cold_audio, initial = self.run_cold(frames[..., :length], valid, length)
        reference = decoder.decoder(frames)
        _, expected = decoder.cold(frames, valid + self.chunk_size)
        slots = torch.arange(batch - 1, -1, -1, device=device)
        hidden = torch.arange(batch, device=device, dtype=weight.dtype).view(
            1, batch, 1
        )
        arena = CodecStateArena(hidden, decoder.history_size)
        arena.history.copy_(initial)
        audio, updated = self.run(
            frames[..., length:].index_select(0, slots),
            arena.history.index_select(0, slots),
        )
        arena.commit(slots, hidden, hidden + 1, updated)
        torch.testing.assert_close(arena.lstm_h, hidden.flip(1))
        torch.testing.assert_close(arena.lstm_c, hidden.flip(1) + 1)
        begin = (length - decoder.lookahead) * decoder.hop_size
        end = begin + self.chunk_size * decoder.hop_size
        torch.testing.assert_close(
            cold_audio[..., :begin], reference[..., :begin], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            audio.index_select(0, slots),
            reference[..., begin:end],
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(arena.history, expected, atol=1e-4, rtol=1e-4)
