# SPDX-License-Identifier: Apache-2.0
"""A native unit declared in samples keeps a cadence that is not whole samples from drifting."""

from fractions import Fraction

import pytest

from sglang_omni.serve.realtime.types import PCM16_BYTES_PER_SAMPLE, Capabilities
from tests.unit_test.fixtures.realtime_fakes import ScriptedAdapter
from tests.unit_test.serve.test_realtime_duplex_session import (
    SAMPLE_RATE,
    append_audio,
    build_test_client,
    open_session,
    receive_until,
    send_event,
)
from tests.unit_test.serve.test_realtime_image_input import image_event

FRAMES_PER_SECOND = 24
FRAMES_PER_UNIT = 17
UNIT_SAMPLES = Fraction(SAMPLE_RATE * FRAMES_PER_UNIT, FRAMES_PER_SECOND)
THREE_UNIT_SAMPLES = 34000
APPEND_SAMPLES = 6800


def fractional_capabilities(**fields: object) -> Capabilities:
    return Capabilities(
        native_unit_ms=708,
        native_unit_samples=UNIT_SAMPLES,
        input_modalities=("audio", "image"),
        image_frames_per_unit=(FRAMES_PER_UNIT,),
        **fields,
    )


def test_grant_names_the_exact_unit_next_to_its_rounded_cadence() -> None:
    granted = fractional_capabilities().to_granted_capabilities()
    assert granted["native_unit_ms"] == 708
    assert granted["native_unit_samples"] == {"numerator": 34000, "denominator": 3}
    assert "native_unit_samples" not in Capabilities().to_granted_capabilities()


def test_unit_boundaries_follow_the_declared_cadence() -> None:
    capabilities = fractional_capabilities()
    assert [capabilities.unit_bytes(unit_index) // 2 for unit_index in range(6)] == [
        11333,
        11333,
        11334,
        11333,
        11333,
        11334,
    ]
    assert capabilities.unit_start_sample(3 * 5000) == THREE_UNIT_SAMPLES * 5000
    assert capabilities.split_units(2, 11334 * 2) == (1, 0)
    assert capabilities.split_units(2, 11333 * 2) == (0, 11333 * 2)
    assert capabilities.split_units(0, (THREE_UNIT_SAMPLES + 1) * 2) == (3, 2)


def test_whole_sample_cadence_is_the_millisecond_cadence() -> None:
    capabilities = Capabilities()
    assert capabilities.unit_bytes(7) == capabilities.native_unit_bytes
    assert capabilities.split_units(7, 1602) == (2, 322)
    assert capabilities.unit_offset_at(7, 39.999) == 1


def test_unit_samples_must_match_the_wire_cadence() -> None:
    with pytest.raises(ValueError, match="round the declared unit samples"):
        Capabilities(native_unit_ms=700, native_unit_samples=UNIT_SAMPLES)


def test_runtime_cuts_units_and_binds_frames_on_the_declared_cadence() -> None:
    adapter = ScriptedAdapter()
    client = build_test_client(adapter, capabilities=fractional_capabilities())
    with client.websocket_connect("/v1/realtime") as websocket:
        open_session(websocket)
        for frame_index, unit_id in ((16, "unit_0"), (17, "unit_1"), (34, "unit_2")):
            websocket.send_json(image_event(frame_index * 1000 / FRAMES_PER_SECOND))
            assert websocket.receive_json()["unit_id"] == unit_id
        for sequence in range(THREE_UNIT_SAMPLES // APPEND_SAMPLES):
            append_audio(
                websocket, b"\0" * APPEND_SAMPLES * PCM16_BYTES_PER_SAMPLE, sequence
            )
        send_event(websocket, "sglang.input_audio.end")
        drained = receive_until(websocket, "sglang.input_audio.drained")[-1]
    assert [
        (unit.start_sample, unit.real_samples, len(unit.images))
        for unit in adapter.units
    ] == [(0, 11333, 1), (11333, 11333, 1), (22666, 11334, 1), (34000, 0, 0)]
    assert drained["padding_ms"] == 0.0


def test_partial_tail_pads_to_the_unit_of_its_index() -> None:
    adapter = ScriptedAdapter()
    client = build_test_client(
        adapter, capabilities=fractional_capabilities(tail_policy="pad")
    )
    with client.websocket_connect("/v1/realtime") as websocket:
        open_session(websocket)
        for sequence in range(4):
            append_audio(
                websocket, b"\0" * APPEND_SAMPLES * PCM16_BYTES_PER_SAMPLE, sequence
            )
        send_event(websocket, "sglang.input_audio.end")
        receive_until(websocket, "sglang.input_audio.drained")
    assert [len(unit.pcm) // PCM16_BYTES_PER_SAMPLE for unit in adapter.units] == [
        11333,
        11333,
        11334,
    ]
    assert adapter.units[-1].real_samples == 4 * APPEND_SAMPLES - 2 * 11333
