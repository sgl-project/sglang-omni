# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

from unittest.mock import Mock

import pytest
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.haru.runner import HaruModelRunner


class FakeBuildRunner(ModelRunner):
    def build_forward_batch(self, scheduler_output):
        batch = scheduler_output.batch_data
        forward_batch = Mock(forward_mode=batch.forward_mode)
        return forward_batch, batch, batch.forward_mode.is_extend()


class FrameRunner(HaruModelRunner, FakeBuildRunner):
    pass


def frame_batch(**overrides) -> Mock:
    fields = {
        "forward_mode": ForwardMode.EXTEND,
        "extend_lens": [1, 1],
        "prefix_lens": [225, 40],
    }
    return Mock(**(fields | overrides))


def test_live_frames_build_a_decode_forward_and_retire_as_a_prefill() -> None:
    runner = object.__new__(FrameRunner)
    batch = frame_batch()

    forward_batch, schedule_batch, is_prefill = runner.build_forward_batch(
        Mock(batch_data=batch)
    )

    assert forward_batch.forward_mode == ForwardMode.DECODE
    assert schedule_batch is batch
    assert batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"extend_lens": [225], "prefix_lens": [0]}, id="prompt"),
        pytest.param(
            {"extend_lens": [1, 225], "prefix_lens": [40, 0]}, id="frame-beside-prompt"
        ),
        pytest.param({"prefix_lens": [40, 0]}, id="one-position-prompt"),
    ],
)
def test_a_step_with_a_prompt_is_built_as_an_extend(overrides: dict) -> None:
    runner = object.__new__(FrameRunner)

    forward_batch, _, is_prefill = runner.build_forward_batch(
        Mock(batch_data=frame_batch(**overrides))
    )

    assert forward_batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill
