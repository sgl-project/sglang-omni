# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.zonos3.components.codec import CODEBOOK_COUNT
from sglang_omni.models.zonos3.components.codec_encoder import (
    ReferenceLane,
    Zonos3CodecEncoder,
)
from sglang_omni.models.zonos3.prompt import (
    PendingReferenceEncode,
    ReferenceAudio,
    Zonos3ReferenceCodeHook,
)
from tests.unit_test.fixtures.accelerator import require_cuda

MAX_ENCODE_ROWS = 4
FRAME_COUNT = 3
WAIT_SECONDS = 30


def build_lanes(
    sample_count: int, lane_count: int = 1, value: float = 0.0
) -> list[ReferenceLane]:
    return [
        ReferenceLane(
            internal_waveform=torch.full((1, sample_count), value),
            teacher_waveform=torch.zeros(1, 1),
            source_frame=0,
            output_start_frame=0,
            output_end_frame=FRAME_COUNT,
        )
        for _ in range(lane_count)
    ]


def test_a_batch_takes_the_oldest_reference_and_its_nearest_lengths() -> None:
    encoder = Mock(spec=Zonos3CodecEncoder, max_encode_rows=MAX_ENCODE_ROWS)
    hook = Zonos3ReferenceCodeHook(encoder)
    # The two-lane reference is nearest in length but does not fit once two rows are taken.
    pending = {
        name: PendingReferenceEncode(
            lanes=build_lanes(sample_count, lane_count), lane_stream=Mock()
        )
        for name, sample_count, lane_count in [
            ("oldest", 50, 2),
            ("far", 90, 1),
            ("near", 54, 1),
            ("two lanes", 55, 2),
            ("nearer", 47, 1),
        ]
    }
    hook.pending_encodes = deque(pending.values())
    assert hook.next_batch() == [
        pending["oldest"],
        pending["nearer"],
        pending["near"],
    ]
    assert list(hook.pending_encodes) == [pending["far"], pending["two lanes"]]
    assert hook.next_batch() == [pending["far"], pending["two lanes"]]
    assert not hook.pending_encodes


@pytest.mark.accelerator
@pytest.mark.parametrize("second_batch_fails", [False, True])
def test_references_that_wait_for_an_encode_share_the_next_one(
    second_batch_fails: bool,
) -> None:
    require_cuda()
    batch_values: list[list[float]] = []
    is_first_encoding = threading.Event()
    can_finish_first = threading.Event()

    def encode_lane_batch(lanes: list[ReferenceLane]) -> torch.Tensor:
        values = [lane.internal_waveform[0, 0].item() for lane in lanes]
        batch_values.append(values)
        if len(batch_values) == 1:
            is_first_encoding.set()
            assert can_finish_first.wait(WAIT_SECONDS)
        elif second_batch_fails:
            raise ValueError("no memory")
        else:
            pass
        return torch.tensor(values, device="cuda")[:, None, None].expand(
            -1, CODEBOOK_COUNT, FRAME_COUNT
        )

    encoder = Mock(spec=Zonos3CodecEncoder, max_encode_rows=MAX_ENCODE_ROWS)
    encoder.input_conv = SimpleNamespace(weight=torch.empty(0, device="cuda"))
    encoder.encode_lane_batch = encode_lane_batch
    hook = Zonos3ReferenceCodeHook(encoder)
    hook.reference_lanes = lambda reference, _device: build_lanes(
        8, value=reference.samples[0].item()
    )
    references = [
        ReferenceAudio(torch.full((8,), float(value)), 44100, 8) for value in range(4)
    ]
    with ThreadPoolExecutor(len(references)) as executor:
        futures = [executor.submit(hook.encode_one, references[0])]
        try:
            assert is_first_encoding.wait(WAIT_SECONDS)
            futures += [
                executor.submit(hook.encode_one, reference)
                for reference in references[1:]
            ]
            deadline = time.monotonic() + WAIT_SECONDS
            while len(hook.pending_encodes) < 3 and time.monotonic() < deadline:
                time.sleep(0.001)
        finally:
            can_finish_first.set()
        errors = [future.exception(WAIT_SECONDS) for future in futures]
    assert [sorted(values) for values in batch_values] == [[0.0], [1.0, 2.0, 3.0]]
    encoded_count = 1 if second_batch_fails else len(references)
    for value, future in enumerate(futures[:encoded_count]):
        codes = future.result()
        assert codes.device.type == "cpu"
        assert codes.tolist() == [[float(value)] * FRAME_COUNT] * CODEBOOK_COUNT
    assert all(
        isinstance(error, RuntimeError) and isinstance(error.__cause__, ValueError)
        for error in errors[encoded_count:]
    )
    assert not hook.pending_encodes and not hook.is_encoding
