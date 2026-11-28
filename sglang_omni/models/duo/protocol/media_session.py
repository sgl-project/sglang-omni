# SPDX-License-Identifier: Apache-2.0
"""Per-conversation causal media KV state and per-block Realization sequences.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/pipelines/streaming.py.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import replace

import torch

from sglang_omni.models.duo.protocol.budget import causal_start
from sglang_omni.models.duo.protocol.codec_spec import spec
from sglang_omni.models.duo.protocol.kv_cache import KVCache
from sglang_omni.models.duo.protocol.positions import make_position_builder
from sglang_omni.models.duo.protocol.sequence import (
    RealizationSequence,
    materialize_realization,
    prepare_sequence,
)

Sampler = Callable[
    [RealizationSequence, KVCache | None, int],
    tuple[tuple[torch.Tensor, torch.Tensor], dict[str, object]],
]


def condition(features: dict[str, object], block: int) -> dict[str, object]:
    """Only selected Realization h50, never a cumulative copy of the Intent prefix."""
    pieces, groups, cursor = [], [], 0
    for g in features["text_groups"]:
        if g["block"] == block:
            piece = features["h50"][g["start"] : g["end"]].detach().cpu().clone()
            pieces.append(piece)
            groups.append(dict(g, start=cursor, end=cursor + len(piece)))
            cursor += len(piece)
        else:
            pass
    if not pieces:
        raise ValueError("Missing commit conditioning")
    else:
        pass
    return dict(
        h50=torch.cat(pieces),
        text_groups=groups,
        protocol=features["protocol"],
        block=block,
        **(
            {"conditioning_layout": features["conditioning_layout"]}
            if "conditioning_layout" in features
            else {}
        ),
    )


def shared_condition(features: dict[str, object]) -> dict[str, object]:
    return condition(features, -1)


class MediaSession:
    """Owned by one conversation/rank. A failed forward invalidates this object."""

    def __init__(
        self,
        model: torch.nn.Module,
        cache: dict[str, object],
        args: Namespace,
        device: torch.device | str,
        *,
        clean_time: float = 1.0,
        sampler: Sampler | None = None,
    ) -> None:
        self.model, self.observations, self.args = model, cache, args
        self.device, self.clean_time = torch.device(device), clean_time
        self.sampler = sampler
        self.kv: KVCache | None = None
        self.shared: dict[str, object] | None = None
        self.next_block = 0
        self.failed = False
        self.geometry = spec(cache.get("codec", {}).get("mode", "old"))

    def position(self, block: int) -> dict[str, object]:
        row = self.observations["blocks"][block]
        return dict(
            start_ms=row["start_ms"],
            end_ms=row["end_ms"],
            video_spans=self.geometry.spans(round(row["start_ms"] * 24 / 1000)),
            spatial_shape=list(self.observations["reference"].shape[-2:]),
            codec=self.geometry.identity(),
        )

    def sequence(self, part: dict[str, object]) -> RealizationSequence:
        k = part["block"]
        row = self.observations["blocks"][k]
        if "position" in part and part["position"] != self.position(k):
            raise ValueError("Commit position metadata differs from the saved clock")
        else:
            pass
        shared = self.shared
        groups = [dict(g) for g in shared["text_groups"]]
        offset = len(shared["h50"])
        groups += [
            dict(g, block=0, start=g["start"] + offset, end=g["end"] + offset)
            for g in part["text_groups"]
        ]
        reference = self.observations["reference"]
        media = dict(
            video=reference.new_zeros(24, self.geometry.latents, *reference.shape[-2:]),
            audio=torch.zeros(2, 32, self.geometry.audio_latents),
            video_weight=torch.ones(self.geometry.latents),
            audio_weight=torch.ones(self.geometry.audio_latents),
            video_spans=self.geometry.spans(round(row["start_ms"] * 24 / 1000)),
        )
        item = dict(
            codec=self.geometry.identity(),
            sample_id=self.observations["sample_id"],
            reference=reference,
            h50=torch.cat((shared["h50"], part["h50"])),
            text_groups=groups,
            protocol=part["protocol"],
            clean_blocks=0,
            blocks=[dict(row, source_block_id=k, assistant=media)],
            **(
                {"conditioning_layout": part["conditioning_layout"]}
                if "conditioning_layout" in part
                else {}
            ),
        )
        prepared = prepare_sequence(
            [(item, True)],
            seed=self.args.seed,
            max_seq_len=0,
            target_blocks=[{0}],
            position_builder=make_position_builder(self.args.rope),
        )
        seq = materialize_realization(prepared, self.device)[0]["sequence"]

        def absolute(g: dict[str, object]) -> dict[str, object]:
            return dict(g, block=k, phase=k) if g["block"] >= 0 else g

        return replace(
            seq,
            groups=tuple(map(absolute, seq.groups)),
            text_groups=tuple(map(absolute, seq.text_groups)),
            refiner_groups=tuple(map(absolute, seq.refiner_groups)),
        )


class BudgetMediaSession(MediaSession):
    """Training-budget rolling KV; normal sliding only evicts complete blocks.

    Retained KV keeps its original historical context.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cache: dict[str, object],
        args: Namespace,
        device: torch.device | str,
    ) -> None:
        super().__init__(model, cache, args, device)
        self.states: list[dict[str, object]] = []
        self.start = 0
        self.index: dict[str, object] | None = None

    def window_start(self, block: int) -> int:
        # A shorter current body can free space, but evicted blocks stay gone.
        return max(self.start, causal_start(self.index, block, self.args.max_seq_len))
