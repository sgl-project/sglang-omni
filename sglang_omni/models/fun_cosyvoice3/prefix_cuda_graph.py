# SPDX-License-Identifier: Apache-2.0
"""The prefix hop's Euler solve replayed from CUDA graphs, one per frame tier."""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
import torch
from sglang.srt.utils import is_pin_memory_available

from sglang_omni.models.fun_cosyvoice3.packed_dit import PackedDiT
from sglang_omni.models.fun_cosyvoice3.prefix_cache import (
    PrefixCacheRow,
    PrefixKVPool,
    PrefixRowAttention,
    PrefixStepLayout,
    commit_rows,
    forward_prefix,
    load_step_indices,
    run_prefix_solve,
)
from sglang_omni.models.fun_cosyvoice3.prefix_conditioning import PrefixConditioning
from sglang_omni.models.fun_cosyvoice3.solve_graph_capture import SolveGraphCapture
from sglang_omni.platforms.device_graph import ReplayableGraph

RowsT = TypeVar("RowsT")


@dataclass(kw_only=True)
class CapturedPrefixSolve:
    layout: PrefixStepLayout
    graph: ReplayableGraph
    output: torch.Tensor


class StagedUploads:
    """Host vectors filled in turn and copied to one device vector. A vector is reused
    after its copy has run, which the stream does before the solve that reads it."""

    # note (XXXXRT): inference tensors, as the prefix warmup's are; others would compile the solve again at its first capture.
    @torch.inference_mode()
    def __init__(self, size: int, device: torch.device) -> None:
        self.device_vector = torch.zeros(size, dtype=torch.int64, device=device)
        self.host_vectors = [
            torch.empty(
                size, dtype=torch.int64, pin_memory=is_pin_memory_available(device)
            )
            for _ in range(2)
        ]
        device_module = torch.get_device_module(device)
        self.copy_done = [device_module.Event() for _ in self.host_vectors]
        self.turn = 0

    def next_host_vector(self) -> np.ndarray:
        self.turn = 1 - self.turn
        self.copy_done[self.turn].synchronize()
        return self.host_vectors[self.turn].numpy()

    def upload(self, size: int) -> None:
        self.device_vector[:size].copy_(
            self.host_vectors[self.turn][:size], non_blocking=True
        )
        self.copy_done[self.turn].record()


class PrefixCudaGraphRunner(Generic[RowsT]):
    def __init__(
        self,
        estimator: PackedDiT,
        pool: PrefixKVPool,
        *,
        graphs: SolveGraphCapture,
        conditioning: PrefixConditioning[RowsT],
        time_span: torch.Tensor,
        cfg_rate: float,
        max_rows: int,
        hop_frames: int,
        min_hop_frames: int,
        max_frames: int,
        extra_tier_frames: tuple[int, ...] = (),
    ) -> None:
        self.estimator = estimator
        self.pool = pool
        self.graphs = graphs
        self.device = pool.device
        self.conditioning = conditioning
        self.time_span = time_span
        self.cfg_rate = cfg_rate
        # note (ratish): a tier at every whole chunk from the shortest hop to max_rows
        # longest hops. Rows commit whole chunks and prompts pad to a hop, so at the
        # default hop a step is whole chunks; the prefill ladder padded it 6 %.
        chunk_size = estimator.chunk_size
        top_frames = max_rows * hop_frames
        self.tier_frames = [
            *(
                frames
                for frames in range(chunk_size, top_frames, chunk_size)
                if frames >= min_hop_frames
            ),
            top_frames,
            *(size for size in sorted(set(extra_tier_frames)) if size > top_frames),
        ]
        self.layouts: list[PrefixStepLayout] = []
        for frames in self.tier_frames:
            row_slots = min(max_rows, frames // min_hop_frames)
            self.layouts.append(
                PrefixStepLayout(
                    half_frames=frames,
                    row_slots=row_slots,
                    # note(ratish): per CFG half, the frames' chunks, a partial chunk
                    # per row and one padding segment.
                    segment_count=2 * (-(-frames // chunk_size) + row_slots + 1),
                    page_table_width=max_frames,
                )
            )
        self.angles = estimator.rope_angles(max_frames)
        # note (ratish): replays run one at a time on the vocoder's stream, each copying
        # its inputs in and its outputs out, so the tiers can share their inputs.
        self.uploads = StagedUploads(
            max(
                sum(layout.index_sizes) + conditioning.size(layout)
                for layout in self.layouts
            ),
            self.device,
        )
        self.captured: list[CapturedPrefixSolve] = []

    def solve(self, layout: PrefixStepLayout) -> torch.Tensor:
        """The solve a tier captures: the staged vector to the step's mel frames."""
        index_size = sum(layout.index_sizes)
        staged = self.uploads.device_vector[
            : index_size + self.conditioning.size(layout)
        ]
        attention = PrefixRowAttention(
            staged[:index_size], layout, max_seqlen_q=self.estimator.chunk_size
        )
        if self.pool.forward is not forward_prefix:
            attention.mark_dynamic()
        else:
            pass
        noise, mu, speaker_embeddings, mel_conditioning = self.conditioning(
            staged[index_size:], layout, attention.positions[: layout.half_frames]
        )
        return run_prefix_solve(
            self.estimator,
            self.pool,
            noise,
            self.time_span,
            mu,
            speaker_embeddings,
            mel_conditioning,
            attention,
            self.angles,
            cfg_rate=self.cfg_rate,
        )

    @torch.inference_mode()
    def capture(self) -> None:
        """Largest tier first, so the smaller ones reuse its pool memory."""
        with self.graphs.capture_session("prefix", self.tier_frames):
            for layout in reversed(self.layouts):
                staged = self.uploads.next_host_vector()
                self.load([], layout, staged)
                self.uploads.upload(len(staged))

                def solve(layout: PrefixStepLayout = layout) -> torch.Tensor:
                    return self.solve(layout)

                graph, output = self.graphs.capture(solve)
                self.captured.append(
                    CapturedPrefixSolve(layout=layout, graph=graph, output=output)
                )
        self.captured.reverse()

    def load(
        self,
        inputs: Sequence[RowsT],
        layout: PrefixStepLayout,
        staged: np.ndarray,
        *,
        rows: Sequence[PrefixCacheRow] = (),
        new_frames: Sequence[int] = (),
        is_final: Sequence[bool] = (),
        context_rows: Sequence[int | None] = (),
    ) -> tuple[list[int], int]:
        """Fill staged for a step and return the frames each row holds complete after it
        and the length to upload."""
        index_size = sum(layout.index_sizes)
        committed_frames = load_step_indices(
            staged[:index_size],
            rows=list(rows),
            new_frames=new_frames,
            layout=layout,
            pool=self.pool,
            chunk_size=self.estimator.chunk_size,
            is_final=is_final,
            context_rows=context_rows,
        )
        used = self.conditioning.load(
            staged[index_size : index_size + self.conditioning.size(layout)],
            layout,
            inputs,
        )
        return committed_frames, index_size + used

    @torch.inference_mode()
    def run(
        self,
        inputs: Sequence[RowsT],
        *,
        new_frames: list[int],
        caches: list[tuple[PrefixCacheRow, PrefixCacheRow]],
        is_final: Sequence[bool] = (),
        context_rows: Sequence[int | None] = (),
    ) -> torch.Tensor | None:
        """The solve replayed from the smallest tier holding the step's new frames and
        rows; None above the largest tier. inputs: each row's, for the conditioning;
        context_rows as in load_step_indices."""
        frame_count = sum(new_frames)
        # note (XXXXRT): a final can add fewer frames than the shortest hop, so its rows can outnumber the slots of the tier its frames fit.
        tier = max(
            bisect.bisect_left(self.tier_frames, frame_count),
            bisect.bisect_left(
                self.layouts, len(new_frames), key=lambda layout: layout.row_slots
            ),
        )
        if tier >= len(self.tier_frames):
            return None
        else:
            captured = self.captured[tier]
        twin_caches = [pair[0] for pair in caches] + [pair[1] for pair in caches]
        committed_frames, staged_size = self.load(
            inputs,
            captured.layout,
            self.uploads.next_host_vector(),
            rows=twin_caches,
            new_frames=new_frames,
            is_final=is_final,
            context_rows=context_rows,
        )
        self.uploads.upload(staged_size)
        captured.graph.replay()
        commit_rows(twin_caches, committed_frames)
        # note (ratish): the next replay of any solve graph overwrites the shared pool.
        return captured.output[:, :frame_count].clone()
