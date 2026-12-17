# SPDX-License-Identifier: Apache-2.0
"""Unit tests for S2-Pro Slow-AR and Fast-AR prefill CUDA graph helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fishaudio_s2_pro.prefill_codebook_graph import (
    PREFILL_FAST_GRAPH_ENV,
    prefill_graph_enabled,
    replay_prefill_codebooks,
)
from sglang_omni.models.fishaudio_s2_pro.sglang_model import (
    SLOW_PREFILL_GRAPH_ENV,
    S2ProSlowARBody,
    slow_prefill_graph_enabled,
)


def test_prefill_graph_env_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PREFILL_FAST_GRAPH_ENV, raising=False)
    monkeypatch.delenv(SLOW_PREFILL_GRAPH_ENV, raising=False)
    assert not prefill_graph_enabled()
    assert not slow_prefill_graph_enabled()

    monkeypatch.setenv(PREFILL_FAST_GRAPH_ENV, "1")
    monkeypatch.setenv(SLOW_PREFILL_GRAPH_ENV, "1")
    assert prefill_graph_enabled()
    assert slow_prefill_graph_enabled()

    monkeypatch.setenv(PREFILL_FAST_GRAPH_ENV, "yes")
    with pytest.raises(ValueError, match=PREFILL_FAST_GRAPH_ENV):
        prefill_graph_enabled()

    monkeypatch.setenv(SLOW_PREFILL_GRAPH_ENV, "true")
    with pytest.raises(ValueError, match=SLOW_PREFILL_GRAPH_ENV):
        slow_prefill_graph_enabled()


def test_replay_prefill_codebooks_pads_and_validates() -> None:
    class FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1

    # No graphs captured -> returns False cleanly.
    empty_model = SimpleNamespace()
    assert not replay_prefill_codebooks(
        empty_model, torch.zeros(2, 8), torch.zeros(2, 4)
    )

    g1, g4 = FakeGraph(), FakeGraph()
    static_logits_1 = torch.ones(1, 8)
    static_hidden_1 = torch.ones(1, 4)
    static_logits_4 = torch.ones(4, 8)
    static_hidden_4 = torch.ones(4, 4)
    model = SimpleNamespace(
        prefill_codebook_graphs={
            1: (g1, static_logits_1, static_hidden_1),
            4: (g4, static_logits_4, static_hidden_4),
        }
    )

    # Batch size 3 selects bucket 4, copies [:3], zeroes [3:], and replays g4.
    logits = torch.full((3, 8), 2.5)
    hidden = torch.full((3, 4), -1.5)
    assert replay_prefill_codebooks(model, logits, hidden)
    assert g4.replays == 1
    assert g1.replays == 0
    torch.testing.assert_close(static_logits_4[:3], logits)
    torch.testing.assert_close(static_hidden_4[:3], hidden)
    assert torch.all(static_logits_4[3:] == 0)
    assert torch.all(static_hidden_4[3:] == 0)

    # Batch size above max bucket falls back to eager (returns False).
    assert not replay_prefill_codebooks(model, torch.zeros(5, 8), torch.zeros(5, 4))

    # Mismatched hidden dim raises ValueError.
    with pytest.raises(ValueError, match="mismatch"):
        replay_prefill_codebooks(model, torch.zeros(2, 8), torch.zeros(2, 5))


def test_s2pro_slow_ar_body_is_non_owning_view() -> None:
    seen: list[tuple[torch.Tensor, torch.Tensor, object]] = []

    class FakeOwner:
        def __init__(self) -> None:
            self.layers = [torch.nn.Linear(4, 4)]

        def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
            return input_ids.float().unsqueeze(-1).expand(-1, 4)

        def forward_transformer(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            forward_batch: object,
        ) -> torch.Tensor:
            seen.append((positions, hidden_states, forward_batch))
            return hidden_states + 1.0

    owner = FakeOwner()
    body = S2ProSlowARBody(owner)
    assert body.layers is owner.layers
    assert list(body.parameters()) == []

    positions = torch.arange(3)
    embeds = torch.ones(3, 4)
    out = body(torch.tensor([1, 2, 3]), positions, "fb", embeds)
    torch.testing.assert_close(out, embeds + 1.0)
    assert seen[0][1] is embeds

    # Without input_embeds, falls back to owner.embed_tokens(input_ids).
    out_from_ids = body(torch.tensor([2, 3]), positions[:2], "fb2", None)
    torch.testing.assert_close(out_from_ids, torch.tensor([[3.0] * 4, [4.0] * 4]))
