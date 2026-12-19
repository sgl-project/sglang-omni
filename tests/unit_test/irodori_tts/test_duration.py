# SPDX-License-Identifier: Apache-2.0
"""The Duration Predictor builds its token layout on the host and predicts each row as it would alone."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.irodori_tts.duration import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
    build_token_layout,
)
from sglang_omni.models.irodori_tts.generator import host_token_rows
from sglang_omni.models.irodori_tts.model import Conditions
from tests.unit_test.irodori_tts.tiny import VOCAB_SIZE, tiny_model

WHISPER_OPEN = VOCAB_SIZE
WHISPER_CLOSE = VOCAB_SIZE + 1
ROWS = [
    [1, 20, WHISPER_OPEN, 21, 22, WHISPER_CLOSE, 23, 2],
    [1, 30, 31, 2],
    [1, WHISPER_OPEN, WHISPER_OPEN, 40, WHISPER_CLOSE, 41, WHISPER_CLOSE, 42, 2],
]


def text_conditions(text: torch.Tensor, mask: torch.Tensor) -> Conditions:
    return Conditions(
        text=text,
        text_mask=mask,
        speaker=None,
        speaker_mask=None,
        voice=None,
        voice_mask=None,
        style=None,
        style_mask=None,
        prefix=None,
        prefix_mask=None,
        prefix_positions=None,
    )


def test_batched_prediction_matches_each_row_alone() -> None:
    model = tiny_model()
    token_ids, mask, _ = host_token_rows(ROWS, pad_id=3)
    text = torch.randn(len(ROWS), token_ids.shape[1], model.config.text_dim)
    with torch.inference_mode():
        batched = model.predict_frames(text_conditions(text, mask), token_ids, mask)
        for row, ids in enumerate(ROWS):
            alone = model.predict_frames(
                text_conditions(
                    text[row : row + 1, : len(ids)], mask[row : row + 1, : len(ids)]
                ),
                token_ids[row : row + 1, : len(ids)],
                mask[row : row + 1, : len(ids)],
            )
            torch.testing.assert_close(batched[row : row + 1], alone)
    assert (batched > 0).all()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graphed_prediction_matches_the_eager_one() -> None:
    model = tiny_model().cuda()
    # note (XXXXRT666): the fused projection weights are plain tensors, so they are rebuilt on the device
    model.fuse()
    token_ids, mask, _ = host_token_rows(ROWS, pad_id=3)
    text = torch.randn(len(ROWS), token_ids.shape[1], model.config.text_dim).cuda()
    predictor = model.duration_predictor
    assert predictor is not None
    with torch.inference_mode():
        graphed = model.predict_frames(
            text_conditions(text, mask.cuda()), token_ids, mask
        )
        again = model.predict_frames(
            text_conditions(text, mask.cuda()), token_ids, mask
        )
        predictor.graphed_token_frames = predictor.token_frames
        eager = model.predict_frames(
            text_conditions(text, mask.cuda()), token_ids, mask
        )
    assert list(predictor.graphs) == [(4, 32)]
    torch.testing.assert_close(graphed, eager)
    torch.testing.assert_close(again, eager)


def test_plain_text_skips_tag_and_unit_layout_flags() -> None:
    model = tiny_model()
    assert model.duration_predictor is not None
    token_ids, mask, _ = host_token_rows([[1, 30, 31, 2], [1, 40, 2]], pad_id=3)
    layout = build_token_layout(
        token_ids,
        mask,
        model.duration_predictor.bracket_codes,
        model.duration_predictor.scope_pairs,
    )
    assert not layout.has_silent and not layout.has_unit and not layout.has_scope


def test_adjacent_bracket_units_and_unclosed_spans_stop_at_row_boundaries() -> None:
    codes = torch.zeros(10, dtype=torch.int8)
    codes[4] = BRACKET_OPEN | BRACKET_INSIDE_AFTER
    codes[5] = BRACKET_CLOSE_FIRST
    codes[6] = BRACKET_CLOSE_FIRST | BRACKET_OPEN | BRACKET_INSIDE_AFTER
    codes[7] = BRACKET_OPEN | BRACKET_SELF_CLOSED
    ids, mask, _ = host_token_rows([[4, 1, 6, 2, 5, 7, 4, 1], [5, 1]], pad_id=3)
    layout = build_token_layout(ids, mask, codes, [])
    assert layout.has_silent and layout.has_unit and not layout.has_scope
    assert layout.unit.tolist() == [0, 0, 1, 1, 1, 2, -1, -1, -1, -1]
    assert torch.equal(layout.silent, layout.unit >= 0)


def test_nested_scopes_restore_the_enclosing_tag_and_reset_per_row() -> None:
    ids, mask, _ = host_token_rows([[8, 1, 8, 2, 9, 1], [1, 9, 8, 2, 9]], pad_id=3)
    layout = build_token_layout(ids, mask, torch.zeros(10, dtype=torch.int8), [(8, 9)])
    assert layout.has_silent and layout.has_scope and not layout.has_unit
    assert layout.scope_source[:, 0].tolist() == [
        -1,
        0,
        -1,
        2,
        -1,
        0,
        -1,
        -1,
        -1,
        8,
        -1,
    ]
    assert layout.silent.nonzero().flatten().tolist() == [0, 2, 4, 7, 8, 10]
