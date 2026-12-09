# SPDX-License-Identifier: Apache-2.0
"""A session's reference prefix and each block's rows build on the CPU in the layout Realization reads."""

import torch

from sglang_omni.models.duo.block_spec import (
    AUDIO_LATENTS_PER_BLOCK,
    VIDEO_LATENTS_PER_BLOCK,
)
from sglang_omni.models.duo.realization_sequence import (
    SequenceGroup,
    block_sequence,
    reference_sequence,
)

LATENT_HEIGHT, LATENT_WIDTH = 4, 6
H50_WIDTH = 8


def test_the_prefix_and_a_block_lay_out_their_rows_and_pad_to_128() -> None:
    cpu = torch.device("cpu")
    shared = torch.randn(9, H50_WIDTH)
    plan = torch.randn(3, H50_WIDTH)
    reference = torch.randn(24, 1, LATENT_HEIGHT, LATENT_WIDTH)

    prefix = reference_sequence(reference, shared, cpu)
    assert prefix.groups == (
        SequenceGroup("reference", -1, 0, 6),
        SequenceGroup("shared", -1, 6, 15),
        SequenceGroup("padding", -1, 15, 128),
    )
    assert torch.equal(prefix.positions[6:15, 0], torch.arange(-9.0, 0.0).double())

    current = block_sequence(2, shared, plan, LATENT_HEIGHT, LATENT_WIDTH, cpu)
    video_rows = VIDEO_LATENTS_PER_BLOCK * LATENT_HEIGHT * LATENT_WIDTH // 4
    rows = 3 + video_rows + 2 * AUDIO_LATENTS_PER_BLOCK
    assert current.groups == (
        SequenceGroup("text", 2, 0, 3),
        SequenceGroup("noisy", 2, 3, rows),
        SequenceGroup("padding", -1, rows, 128),
    )
    assert torch.equal(current.refiner_text[0][current.text_selection], plan)
    assert current.video.shape == (1, video_rows, 96)
    assert torch.equal(current.time_ids[:rows].bool(), current.tags[:rows] != 1)
