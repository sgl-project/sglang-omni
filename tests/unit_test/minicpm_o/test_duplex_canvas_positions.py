# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for canvas MRoPE positions across duplex session units."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
)
from sglang_omni.models.minicpm_o.session_adapters import (
    ThinkerAdapter,
    duplex_unit_canvas_positions,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.sglang_backend.session_positions import (
    boundary_position,
    cut_session_positions,
    linear_positions,
    request_positions,
    rewind_session_positions,
)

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


def test_rewind_truncates_prompt_positions_and_keeps_generated_positions() -> None:
    positions = linear_positions(0, 6)
    assert torch.equal(rewind_session_positions(positions, 6), positions)
    assert torch.equal(rewind_session_positions(positions, 4), positions[:, :4])
    assert rewind_session_positions(None, 4) is None


def test_canvas_cut_recomputes_positions_and_shifts_keys_by_layout() -> None:
    unit_start = len(PREFIX)
    cut = HistoryCut(((unit_start, unit_start + len(UNIT_WITH_IMAGE)),))
    full_ids = [*PREFIX, *UNIT_WITH_IMAGE, *TEXT_UNIT, *WIDE_UNIT]
    positions = canvas_position_ids(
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
    generated_tokens = 2
    new_positions, distances = cut_session_positions(
        positions, cut, len(full_ids) + generated_tokens
    )
    kept_ids = [*PREFIX, *TEXT_UNIT, *WIDE_UNIT]
    expected = canvas_position_ids(
        torch.tensor(kept_ids, dtype=torch.long),
        torch.tensor(
            [[len(PREFIX) + len(TEXT_UNIT) + 2, len(PREFIX) + len(TEXT_UNIT) + 10]]
        ),
        WIDE_TARGET_SIZES,
        SPECIAL,
    )
    assert torch.equal(new_positions, expected)
    boundary = unit_start + len(UNIT_WITH_IMAGE)
    expected_shift = int(positions[0, boundary]) - unit_start
    assert expected_shift != cut.length
    assert (
        distances.numel() == len(full_ids) + generated_tokens - cut.length - unit_start
    )
    assert bool((distances == expected_shift).all())
    assert boundary_position(positions, boundary, int(positions.amax()) + 1) == int(
        positions[0, boundary]
    )
    assert (
        boundary_position(positions, len(full_ids), int(positions.amax()) + 1)
        == int(positions.amax()) + 1
    )


def test_canvas_cut_requires_text_boundaries() -> None:
    positions = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0]], dtype=torch.long
    )
    with pytest.raises(ValueError, match="text token"):
        cut_session_positions(positions, HistoryCut(((2, 3),)), 4)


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


def test_bridge_attaches_session_canvas_positions_and_commits_them() -> None:
    retained = [5, 5]
    prompt = [*UNIT_WITH_IMAGE]
    local = duplex_unit_canvas_positions(
        prompt, plan(IMAGE_BOUNDS, IMAGE_TARGET_SIZES), 0, SPECIAL
    )
    assert local is not None
    bridge, unit, _ = bridge_with_unit(retained, prompt, local)
    request = Req("unit-1", "", array("q", prompt), SamplingParams(), vocab_size=64)
    request.tokenizer = None
    data = SGLangARRequestData(req=request, unit_mrope_positions=local)
    bridge.create_session_request(StagePayload("unit-1", OmniRequest(None), {}), data)
    expected, expected_delta = request_positions(
        None, len(retained), len(prompt), local
    )
    native_request = data.req
    assert torch.equal(native_request.multimodal_inputs.mrope_positions, expected)
    assert int(native_request.multimodal_inputs.mrope_position_delta) == (
        expected_delta
    )
    assert unit.mrope_positions is not None and torch.equal(
        unit.mrope_positions, expected
    )
    session = bridge.sessions["thinker"]
    bridge.complete("unit-1")
    assert session.mrope_positions is not None and torch.equal(
        session.mrope_positions, expected
    )


class StubTokenizer:
    unk_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {
            "<image>": SPECIAL.image_start,
            "</image>": SPECIAL.image_end,
            "<slice>": SPECIAL.slice_start,
            "</slice>": SPECIAL.slice_end,
        }.get(token, 0)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [SPECIAL.newline] if text == "\n" else []


def test_adapter_reads_canvas_special_tokens_for_image_units_only() -> None:
    adapter = object.__new__(ThinkerAdapter)
    adapter.tokenizer = StubTokenizer()
    adapter.canvas_special = None
    adapter.is_canvas_special_checked = False
    assert (
        adapter.unit_canvas_positions(
            TEXT_UNIT,
            plan(
                torch.zeros((0, 2), dtype=torch.long),
                torch.zeros((0, 2), dtype=torch.long),
            ),
            0,
        )
        is None
    )
    assert adapter.is_canvas_special_checked is False
    positions = adapter.unit_canvas_positions(
        UNIT_WITH_IMAGE, plan(IMAGE_BOUNDS, IMAGE_TARGET_SIZES), 0
    )
    assert positions is not None
    assert torch.equal(
        positions,
        canvas_position_ids(
            torch.tensor(UNIT_WITH_IMAGE, dtype=torch.long),
            IMAGE_BOUNDS,
            IMAGE_TARGET_SIZES,
            SPECIAL,
        ),
    )
    assert adapter.is_canvas_special_checked is True
