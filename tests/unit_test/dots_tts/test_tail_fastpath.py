# SPDX-License-Identifier: Apache-2.0
"""CPU parity for slot-pooled acoustic decode across successive patches."""

from typing import Literal

import pytest
import torch

from sglang_omni.models.dots_tts import tail
from tests.unit_test.dots_tts.test_tail import (
    FM_HIDDEN,
    LATENT_DIM,
    NFE,
    PATCH_SIZE,
    TailModel,
    build_tail,
)


@pytest.mark.parametrize("mode", ["meanflow", "flow_matching"])
@pytest.mark.parametrize("view_slots,indexed_slots", [([1], [2]), ([1, 2], [2, 0])])
@torch.inference_mode()
def test_direct_view_matches_indexed_decode(
    mode: Literal["meanflow", "flow_matching"],
    view_slots: list[int],
    indexed_slots: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = len(view_slots)
    torch.manual_seed(83)
    hidden = torch.randn(2, batch, FM_HIDDEN)
    noise = torch.randn(2, batch, PATCH_SIZE, LATENT_DIM)
    scales = torch.arange(batch) + 0.5

    def decode(slots: list[int], view_steps: int) -> list[torch.Tensor]:
        torch.manual_seed(17)
        acoustic = build_tail(TailModel(mode).eval(), slots=3, mode=mode)
        for row, slot in enumerate(slots):
            mods = acoustic.build_slot_modulations(torch.randn(1, FM_HIDDEN))
            history = torch.randn((row + 1) * acoustic.spec.unit_len, FM_HIDDEN)
            acoustic.seed_fm_history(slot, fm_rows=history, all_mods=mods)
            acoustic.encode_prompt_patches(
                slot, torch.randn(1, (row + 1) * PATCH_SIZE, LATENT_DIM)
            )
        outputs = []
        for conditioning, patch in zip(hidden, noise):
            latent = acoustic.sample_patches(
                slots,
                fm_hidden_rows=conditioning,
                noise_patches=patch,
                guidance_scales=scales,
            )
            acoustic.commit_patches(slots, latent)
            outputs.extend((latent, acoustic.encode_feedback(slots, latent)))
        assert acoustic.dit_contiguous_view_steps == view_steps
        return outputs

    actual = decode(view_slots, 2 * NFE)
    if batch == 1:
        # A singleton cannot fragment naturally.
        monkeypatch.setattr(tail, "contiguous_slot_start", lambda slots: None)
    expected = decode(indexed_slots, 0)
    torch.testing.assert_close(actual, expected)
