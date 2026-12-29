# SPDX-License-Identifier: Apache-2.0
"""Rows outside a step are untouched, and a stream's output does not depend on the streams beside it."""

import copy
from dataclasses import fields

import pytest
import torch

from sglang_omni.models.magenta_rt3.architecture import MRT3_BASE
from sglang_omni.models.magenta_rt3.components.spectrostream import CODEBOOK_SIZE
from sglang_omni.models.magenta_rt3.controls import MagentaRT3Controls
from sglang_omni.models.magenta_rt3.engine import STEP_ROWS
from sglang_omni.models.magenta_rt3.stages import use_reference_kernels
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_device_streams
from tests.unit_test.magenta_rt3.conftest import create_engine, music_like_input

FRAMES = 6


def run_streams(
    engine, inputs: list[torch.Tensor], seeds: list[int], starts: list[int]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Each stream joins at its start frame and steps every frame after.

    Returns each stream's output samples and the codes of its generated frames.
    """
    rows: list[int | None] = [None] * len(inputs)
    outputs: list[list[torch.Tensor]] = [[] for _ in inputs]
    codes: list[list[torch.Tensor]] = [[] for _ in inputs]
    for frame in range(max(start + len(x) for start, x in zip(starts, inputs))):
        stepping = []
        for index, (start, waveform) in enumerate(zip(starts, inputs)):
            if start <= frame < start + len(waveform):
                if rows[index] is None:
                    rows[index] = engine.open_row(MagentaRT3Controls(seed=seeds[index]))
                else:
                    pass
                stepping.append(index)
            else:
                pass
        output = engine.step(
            [rows[index] for index in stepping],
            torch.stack([inputs[index][frame - starts[index]] for index in stepping]),
        )
        for position, index in enumerate(stepping):
            outputs[index].append(output[position])
            if frame > starts[index]:
                codes[index].append(engine.state.output_codes[rows[index]].clone())
            else:
                pass
    for row in rows:
        engine.close_row(row)
    return [torch.stack(output) for output in outputs], [
        torch.stack(stream_codes) for stream_codes in codes
    ]


def test_a_stream_alone_and_batched_draws_identical_codes():
    target = music_like_input(FRAMES, seed=0)
    _, (alone,) = run_streams(create_engine(max_rows=3), [target], [42], [0])
    _, batched = run_streams(
        create_engine(max_rows=3),
        [music_like_input(FRAMES + 2, seed=1), target, music_like_input(3, seed=2)],
        [7, 42, 42],
        [0, 1, 2],
    )
    assert len(set(alone.view(-1).tolist())) > 1
    assert torch.equal(batched[1], alone)


def test_a_reopened_stream_repeats_exactly():
    engine = create_engine(max_rows=2)
    target = music_like_input(FRAMES, seed=0)
    (first,), _ = run_streams(engine, [target], [42], [0])
    run_streams(engine, [music_like_input(3, seed=3)], [5], [0])
    (second,), _ = run_streams(engine, [target], [42], [0])
    assert torch.equal(first, second)


def test_rows_outside_the_step_are_untouched():
    engine = create_engine(max_rows=3)
    stepped = engine.open_row(MagentaRT3Controls())
    idle = engine.open_row(MagentaRT3Controls(seed=9))
    waveform = music_like_input(FRAMES, seed=0)
    for frame in range(2):
        engine.step([stepped, idle], torch.stack([waveform[frame]] * 2))
    row_index = torch.tensor([idle])

    def snapshot() -> list[torch.Tensor]:
        language_model = engine.state.select_rows(row_index)
        tensors = [
            getattr(language_model, field.name) for field in fields(language_model)
        ]
        for codec_state in (engine.slots.encode_state, engine.slots.decode_state):
            selected = codec_state.select_rows(row_index)
            tensors += [*selected.buffers, selected.is_first_step]
        return [tensor.clone() for tensor in tensors]

    before = snapshot()
    counters = (engine.rows[idle].frames_received, engine.rows[idle].frames_generated)
    for frame in range(2, FRAMES):
        engine.step([stepped], waveform[frame : frame + 1])
    after = snapshot()
    assert all(torch.equal(old, new) for old, new in zip(before, after, strict=True))
    assert (
        engine.rows[idle].frames_received,
        engine.rows[idle].frames_generated,
    ) == counters


def test_a_stream_reproduces_across_deployment_sizes():
    target = music_like_input(FRAMES, seed=0)
    _, (one_row,) = run_streams(create_engine(max_rows=1), [target], [42], [0])
    _, (many_rows,) = run_streams(create_engine(max_rows=6), [target], [42], [0])
    assert torch.equal(one_row, many_rows)


def test_more_streams_than_one_step_holds_step_in_groups():
    inputs = [music_like_input(FRAMES, seed=index) for index in range(STEP_ROWS + 1)]
    _, alone = run_streams(create_engine(max_rows=1), inputs[-1:], [9], [0])
    _, together = run_streams(
        create_engine(max_rows=STEP_ROWS + 1),
        inputs,
        list(range(STEP_ROWS)) + [9],
        [0] * (STEP_ROWS + 1),
    )
    assert torch.equal(together[-1], alone[0])


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_xpu(), reason="Requires an XPU")
def test_a_codec_decode_step_repeats_exactly_on_xpu(random_codec, monkeypatch):
    device = require_device_streams()
    monkeypatch.setattr(torch.backends.mkldnn, "deterministic", False)
    use_reference_kernels(device)
    codec = copy.deepcopy(random_codec).to(device)
    codes = torch.randint(
        0,
        CODEBOOK_SIZE,
        (STEP_ROWS, MRT3_BASE.output_codebooks),
        generator=torch.Generator().manual_seed(0),
    ).to(device)
    samples = []
    with torch.inference_mode():
        for _ in range(2):
            state = codec.init_decode_state(STEP_ROWS)
            state.is_first_step.zero_()
            samples.append(codec.decode_step(codes, state))
    assert samples[0].ne(0).any()
    assert torch.equal(samples[0], samples[1])
