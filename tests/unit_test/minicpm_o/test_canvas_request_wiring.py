# SPDX-License-Identifier: Apache-2.0
"""Tests for carrying canvas positions into a MiniCPM-o thinker request."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
)
from sglang_omni.models.minicpm_o.request_builders import canvas_special_tokens

IMAGE_START = 10
IMAGE_END = 11
SLICE_START = 12
SLICE_END = 13
UNKNOWN = 0
NEWLINE = 7


class StubTokenizer:
    """Only the token lookups the canvas wiring performs."""

    unk_token_id = UNKNOWN

    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<image>": IMAGE_START,
            "</image>": IMAGE_END,
            "<slice>": SLICE_START,
            "</slice>": SLICE_END,
        }.get(token, UNKNOWN)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [NEWLINE] if text == "\n" else []


class TokenizerWithoutSliceTokens(StubTokenizer):
    def convert_tokens_to_ids(self, token: str) -> int:
        return IMAGE_START if token == "<image>" else UNKNOWN


def test_canvas_special_tokens_needs_a_tokenizer() -> None:
    assert canvas_special_tokens(None) is None


def test_canvas_special_tokens_reads_ids_and_newline() -> None:
    special = canvas_special_tokens(StubTokenizer())
    assert special == CanvasSpecialTokens(
        image_start=IMAGE_START,
        image_end=IMAGE_END,
        slice_start=SLICE_START,
        slice_end=SLICE_END,
        newline=NEWLINE,
    )


def test_canvas_special_tokens_rejects_missing_tokens() -> None:
    assert canvas_special_tokens(TokenizerWithoutSliceTokens()) is None


def thinker_state(model_inputs: dict, bounds: torch.Tensor):
    from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState

    # text, <image>, four connector tokens, </image>, text
    input_ids = torch.tensor([1, IMAGE_START, 5, 5, 5, 5, IMAGE_END, 2])
    return MiniCPMOPipelineState(
        prompt={"input_ids": input_ids},
        mm_inputs={"image": {"bounds": bounds, "cache_key": "cache"}},
        thinker_inputs={"model_inputs": model_inputs},
    )


def build_request(state, tokenizer) -> object:
    from sglang_omni.models.minicpm_o.request_builders import (
        build_sglang_thinker_request,
    )

    return build_sglang_thinker_request(
        state,
        params={},
        tokenizer=tokenizer,
        vocab_size=64,
        canvas_mrope=True,
    )


def test_request_carries_canvas_positions_when_the_grid_is_present() -> None:
    pytest.importorskip("sglang")
    bounds = torch.tensor([[2, 6]])
    tgt_sizes = torch.tensor([[2, 2]])
    state = thinker_state(
        {"image_embeds": torch.zeros(4, 8), "tgt_sizes": tgt_sizes}, bounds
    )
    tokenizer = StubTokenizer()

    data = build_request(state, tokenizer)

    expected = canvas_position_ids(
        state.prompt["input_ids"], bounds, tgt_sizes, canvas_special_tokens(tokenizer)
    )
    positions = data.req.multimodal_inputs.mrope_positions
    assert tuple(positions.shape) == (3, 8)
    assert torch.equal(positions, expected)
    assert int(data.req.multimodal_inputs.mrope_position_delta) == int(
        expected.amax() + 1 - 8
    )


def test_request_without_the_grid_keeps_no_multimodal_inputs() -> None:
    pytest.importorskip("sglang")
    state = thinker_state({"image_embeds": torch.zeros(4, 8)}, torch.tensor([[2, 6]]))

    data = build_request(state, StubTokenizer())

    assert data.req.multimodal_inputs is None


def test_request_without_media_keeps_no_multimodal_inputs() -> None:
    pytest.importorskip("sglang")
    state = thinker_state(
        {"image_embeds": torch.zeros(4, 8), "tgt_sizes": torch.tensor([[2, 2]])},
        torch.zeros(0, 2, dtype=torch.long),
    )

    data = build_request(state, StubTokenizer())

    assert data.req.multimodal_inputs is None


def test_request_keeps_linear_positions_for_a_dense_checkpoint() -> None:
    pytest.importorskip("sglang")
    state = thinker_state(
        {"image_embeds": torch.zeros(8, 4), "tgt_sizes": torch.tensor([[2, 2]])},
        torch.tensor([[2, 6]]),
    )
    from sglang_omni.models.minicpm_o.request_builders import (
        build_sglang_thinker_request,
    )

    data = build_sglang_thinker_request(
        state,
        params={},
        tokenizer=StubTokenizer(),
        vocab_size=64,
        canvas_mrope=False,
    )
    assert data.req.multimodal_inputs is None
