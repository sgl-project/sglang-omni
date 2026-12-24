# SPDX-License-Identifier: Apache-2.0
"""HiFT's decode replayed from CUDA graphs, one per row and frame tier up to a total of
frames."""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from sglang_omni.models.fun_cosyvoice3.solve_graph_capture import SolveGraphCapture
from sglang_omni.platforms.device_graph import ReplayableGraph


@dataclass(kw_only=True)
class CapturedHiftDecode:
    graph: ReplayableGraph
    mel: torch.Tensor
    source: torch.Tensor
    output: torch.Tensor


class HiftDecodeCudaGraphRunner:
    def __init__(
        self,
        hift: torch.nn.Module,
        *,
        graphs: SolveGraphCapture,
        mel_channels: int,
        samples_per_frame: int,
        row_tiers: Sequence[int],
        frame_tiers: Sequence[int],
        max_total_frames: int | None = None,
    ) -> None:
        self.hift = hift
        self.graphs = graphs
        self.device = graphs.device
        self.mel_channels = mel_channels
        self.samples_per_frame = samples_per_frame
        self.row_tiers = sorted(row_tiers)
        self.frame_tiers = sorted(frame_tiers)
        self.tiers = [
            (rows, frames)
            for frames in self.frame_tiers
            for rows in self.row_tiers
            if max_total_frames is None or rows * frames <= max_total_frames
        ]
        largest_total = max(rows * frames for rows, frames in self.tiers)
        self.mel_storage = torch.zeros(largest_total * mel_channels, device=self.device)
        self.source_storage = torch.zeros(
            largest_total * samples_per_frame, device=self.device
        )
        self.captured: dict[tuple[int, int], CapturedHiftDecode] = {}

    def frame_tier(self, rows: int, frames: int) -> int | None:
        """The smallest frame tier holding frames that is captured at the tier holding
        rows, None without one."""
        row_tier = bisect.bisect_left(self.row_tiers, rows)
        frame_tier = bisect.bisect_left(self.frame_tiers, frames)
        if row_tier == len(self.row_tiers) or frame_tier == len(self.frame_tiers):
            return None
        elif (self.row_tiers[row_tier], self.frame_tiers[frame_tier]) in self.captured:
            return self.frame_tiers[frame_tier]
        else:
            return None

    @torch.inference_mode()
    def capture(self) -> None:
        """Largest tiers first, so the smaller ones reuse the pool's memory."""
        with self.graphs.capture_session("hift decode", self.frame_tiers):
            for rows, frames in sorted(
                self.tiers, key=lambda tier: tier[0] * tier[1], reverse=True
            ):
                samples = frames * self.samples_per_frame
                mel = self.mel_storage[: rows * self.mel_channels * frames].view(
                    rows, self.mel_channels, frames
                )
                source = self.source_storage[: rows * samples].view(rows, 1, samples)

                def decode(
                    mel: torch.Tensor = mel, source: torch.Tensor = source
                ) -> torch.Tensor:
                    return self.hift.decode(x=mel, s=source, finalize=True)

                graph, output = self.graphs.capture(decode, autocast=False)
                self.captured[(rows, frames)] = CapturedHiftDecode(
                    graph=graph, mel=mel, source=source, output=output
                )

    @torch.inference_mode()
    def run(self, mel: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Replays the decode of mel (rows, channels, frames), frames a frame tier, and its
        source at the smallest row tier holding the rows. The samples are graph memory,
        consumed on this stream before the next replay of any graph in the pool."""
        rows, _, frames = mel.shape
        tier = bisect.bisect_left(self.row_tiers, rows)
        assert tier < len(self.row_tiers), f"{rows} rows past the largest row tier"
        captured = self.captured[(self.row_tiers[tier], frames)]
        # note (ratish): the tier's other rows keep an earlier step's inputs; each row
        # decodes alone, and their samples are never read.
        captured.mel[:rows].copy_(mel)
        captured.source[:rows].copy_(source)
        captured.graph.replay()
        return captured.output[:rows]
