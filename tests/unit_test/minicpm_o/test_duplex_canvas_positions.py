# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for canvas MRoPE positions across duplex session units."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
)
from sglang_omni.models.minicpm_o.session_adapters import duplex_unit_canvas_positions
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.session_positions import request_positions

SPECIAL = CanvasSpecialTokens(
    image_start=10,
    image_end=11,
    slice_start=12,
    slice_end=13,
    newline=7,
)
UNIT = 1
PLAIN = 6
PREFIX = [5, 5]
UNIT_WITH_IMAGE = [UNIT, 10, 0, 0, 0, 0, 11, PLAIN]
IMAGE_BOUNDS = torch.tensor([[2, 6]], dtype=torch.long)
IMAGE_TARGET_SIZES = torch.tensor([[2, 2]], dtype=torch.long)
TEXT_UNIT = [UNIT, PLAIN, PLAIN, PLAIN]
WIDE_UNIT = [UNIT, 10, *([0] * 8), 11, PLAIN]
WIDE_BOUNDS = torch.tensor([[2, 10]], dtype=torch.long)
WIDE_TARGET_SIZES = torch.tensor([[2, 4]], dtype=torch.long)


def plan(bounds: torch.Tensor, target_sizes: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"image_bounds": bounds, "image_tgt_sizes": target_sizes}


def test_unit_canvas_positions_match_the_checkpoint_layout() -> None:
    token_ids = PREFIX + UNIT_WITH_IMAGE
    shifted_bounds = IMAGE_BOUNDS + len(PREFIX)
    positions = duplex_unit_canvas_positions(
        token_ids, plan(IMAGE_BOUNDS, IMAGE_TARGET_SIZES), len(PREFIX), SPECIAL
    )
    expected = canvas_position_ids(
        torch.tensor(token_ids, dtype=torch.long),
        shifted_bounds,
        IMAGE_TARGET_SIZES,
        SPECIAL,
    )
    assert positions is not None and torch.equal(positions, expected)
    assert not torch.equal(
        positions[1], positions[2]
    ), "the image grid uses row and column axes"


def test_unit_canvas_positions_skip_plans_without_image_geometry() -> None:
    assert (
        duplex_unit_canvas_positions(
            TEXT_UNIT, plan(IMAGE_BOUNDS, IMAGE_TARGET_SIZES), 0, None
        )
        is None
    )
    assert (
        duplex_unit_canvas_positions(
            TEXT_UNIT,
            plan(
                torch.zeros((0, 2), dtype=torch.long),
                torch.zeros((0, 2), dtype=torch.long),
            ),
            0,
            SPECIAL,
        )
        is None
    )
    assert (
        duplex_unit_canvas_positions(
            TEXT_UNIT,
            plan(IMAGE_BOUNDS, torch.zeros((0, 2), dtype=torch.long)),
            0,
            SPECIAL,
        )
        is None
    )


def test_unit_canvas_positions_reject_mismatched_geometry() -> None:
    with pytest.raises(ValueError, match="N x 2"):
        duplex_unit_canvas_positions(
            UNIT_WITH_IMAGE,
            plan(IMAGE_BOUNDS, torch.tensor([[2, 2], [2, 2]], dtype=torch.long)),
            0,
            SPECIAL,
        )


def test_session_positions_reproduce_the_multi_unit_canvas_layout() -> None:
    full_ids = [*PREFIX, *UNIT_WITH_IMAGE, *TEXT_UNIT, *WIDE_UNIT]
    expected = canvas_position_ids(
        torch.tensor(full_ids, dtype=torch.long),
        torch.tensor(
            [
                [len(PREFIX) + 2, len(PREFIX) + 6],
                [
                    len(PREFIX) + len(UNIT_WITH_IMAGE) + len(TEXT_UNIT) + 2,
                    len(PREFIX) + len(UNIT_WITH_IMAGE) + len(TEXT_UNIT) + 10,
                ],
            ],
            dtype=torch.long,
        ),
        torch.cat((IMAGE_TARGET_SIZES, WIDE_TARGET_SIZES)),
        SPECIAL,
    )
    first_unit = [*PREFIX, *UNIT_WITH_IMAGE]
    first_positions, first_delta = request_positions(
        None,
        0,
        len(first_unit),
        duplex_unit_canvas_positions(
            first_unit,
            plan(IMAGE_BOUNDS, IMAGE_TARGET_SIZES),
            len(PREFIX),
            SPECIAL,
        ),
    )
    assert first_delta == int(first_positions.amax()) + 1 - len(first_unit)
    second_positions, _ = request_positions(
        first_positions, len(first_unit), len(TEXT_UNIT), None
    )
    third_positions, _ = request_positions(
        second_positions,
        len(first_unit) + len(TEXT_UNIT),
        len(WIDE_UNIT),
        duplex_unit_canvas_positions(
            WIDE_UNIT, plan(WIDE_BOUNDS, WIDE_TARGET_SIZES), 0, SPECIAL
        ),
    )
    assert torch.equal(third_positions, expected)


def bridge_with_unit(
    retained: list[int], prompt: list[int], unit_positions: torch.Tensor
) -> tuple[ARSessionBridge, SessionUnit, SimpleNamespace]:
    identity = SessionIdentity("thinker")
    scheduler = Mock(max_req_len=4096)
    scheduler.model_config.vocab_size = 64
    session_request = SimpleNamespace(
        origin_input_ids=[*retained, *prompt],
        to_finish=None,
        skip_radix_cache_insert=False,
        logprob_start_len=0,
        multimodal_inputs=None,
    )

    def create_req(tokenized, tokenizer, vocab_size, eos_token_ids):
        return SimpleNamespace(
            origin_input_ids=[*retained, *tokenized.input_ids],
            to_finish=None,
            skip_radix_cache_insert=False,
            logprob_start_len=0,
            multimodal_inputs=None,
        )

    scheduler.session_controller.get.return_value = SimpleNamespace(
        session_id="native", create_req=create_req, turns={}
    )
    adapter = Mock(**{"plan_history_cut.return_value": None})
    bridge = ARSessionBridge(scheduler, adapter)
    chunk = TimedChunk("audio", 0, 0, 0, {}, format="audio")
    unit = SessionUnit(
        request_id="unit-1", session_identity=identity, stages=("thinker",), chunk=chunk
    )
    bridge.sessions[identity.id] = BridgeSession(session_identity=identity, unit=unit)
    bridge.units_by_request_id["unit-1"] = unit
    return bridge, unit, scheduler
