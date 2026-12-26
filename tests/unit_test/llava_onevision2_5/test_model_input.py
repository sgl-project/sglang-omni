# SPDX-License-Identifier: Apache-2.0
"""Prompts, rotary positions and pixels of LLaVA-OneVision-2.5 against the recorded reference."""

from __future__ import annotations

import hashlib
import json
import re
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import Qwen2VLImageProcessor

from sglang_omni.models.llava_onevision2_5 import visual_inputs
from sglang_omni.models.llava_onevision2_5.hf_config import IMAGE_TOKEN_ID
from sglang_omni.models.llava_onevision2_5.prompt import expand_visuals
from sglang_omni.models.llava_onevision2_5.rope_positions import (
    RopePositionBuffer,
    prompt_rope_positions,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    FrameGrid,
    PromptBudget,
    VideoSampling,
    VisualInput,
    prepare_image,
    prepare_live_frame,
    prepare_video,
    select_frame_numbers,
)
from tests.unit_test.fixtures.llava_onevision_model import StandInVideoReader

DATA_DIRECTORY = Path(__file__).parent / "data"
MEDIA_DIRECTORY = Path(__file__).parents[2] / "data"
OFFLINE_CASES = json.loads((DATA_DIRECTORY / "offline_cases.json").read_text())
LIVE_FRAMES = json.loads((DATA_DIRECTORY / "live_frames.json").read_text())
RECORDED_FRAME = re.compile(
    r"(<[\d.]+ seconds>)?<\|vision_start\|><pads:\d+><\|vision_end\|>"
)


def sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("case_name", list(OFFLINE_CASES))
def test_prompts_and_positions_match_the_recording(case_name: str) -> None:
    """From the length and the rate of a video on: which frames are taken, the times written before them, and where every token is."""
    case = OFFLINE_CASES[case_name]
    source_rates = iter(case["source_frames_per_second"])
    sampling = VideoSampling(frames_per_second=case["requested_frames_per_second"])
    recorded_frames = zip(
        case["frame_numbers"],
        case["grid"],
        RECORDED_FRAME.finditer(case["text"]),
        strict=True,
    )
    visuals: list[VisualInput] = []
    template, text_start = "", 0
    for frame_count in case["frames_per_visual"]:
        numbers, grids, texts = zip(*islice(recorded_frames, frame_count))
        if texts[0].group(1) is None:
            kind, seconds = "image", []
        else:
            source_rate = next(source_rates)
            chosen = select_frame_numbers(numbers[-1] + 1, source_rate, sampling)
            assert chosen == list(numbers)
            kind, seconds = "video", [number / source_rate for number in numbers]
        visuals.append(
            VisualInput(
                kind=kind,
                pixel_values=torch.empty(0),
                patch_positions=torch.empty(0),
                frame_grids=[
                    FrameGrid(frame_number=number, patch_rows=rows, patch_columns=width)
                    for number, (_, rows, width) in zip(numbers, grids, strict=True)
                ],
                frame_seconds=seconds,
            )
        )
        template += case["text"][text_start : texts[0].start()]
        template += f"<|vision_start|><|{kind}_pad|><|vision_end|>"
        text_start = texts[-1].end()
    template += case["text"][text_start:]
    input_ids = [
        token_id for token_id, count in case["input_ids"] for _ in range(count)
    ]

    positions = prompt_rope_positions(
        input_ids, [grid for visual in visuals for grid in visual.frame_grids]
    )

    assert expand_visuals(template, visuals) == re.sub(
        r"<pads:(\d+)>",
        lambda match: "<|image_pad|>" * int(match.group(1)),
        case["text"],
    )
    assert sha256(positions.axes) == case["rope_positions_sha256"]
    assert positions.delta == case["rope_position_delta"]


def test_positions_of_a_session_go_on_from_its_history() -> None:
    """Pictures of one time share a rank, and a frame starts right after the text before it, however far the last frame reached."""

    def segment(*frame_numbers: int) -> tuple[list[int], list[FrameGrid]]:
        frame_grids = [
            FrameGrid(frame_number=number, patch_rows=6, patch_columns=3)
            for number in frame_numbers
        ]
        return [1, *[IMAGE_TOKEN_ID] * 2 * len(frame_numbers), 2], frame_grids

    buffer = RopePositionBuffer(context_length=32)
    history = buffer.append(buffer.empty_history, *segment(0, 1000, 1000))
    first_axes = history.axes.clone()
    following = buffer.append(history, *segment(2000))

    assert first_axes.tolist() == [
        [0, 1, 1, 2, 2, 2, 2, 1],
        [0, 1, 2, 1, 2, 1, 2, 1],
        [0, 1, 1, 1, 1, 1, 1, 1],
    ]
    assert following.axes[:, 8:].tolist() == [[2, 3, 3, 3], [2, 3, 4, 3], [2, 3, 3, 3]]
    assert following.delta == 4 - 12
    # note (Yanchuan): an answer still reads the positions it started on.
    assert torch.equal(history.axes, first_axes)


@pytest.mark.parametrize(
    ("case_name", "visual_names"),
    [
        ("under_10s", ["video"]),
        ("two_images", ["cars", "tile"]),
        ("image_video_image", ["cars", "video", "cars"]),
        ("cars_live", ["frame"]),
    ],
)
def test_pixels_match_the_recorded_processor(
    case_name: str, visual_names: list[str], image_processor: Qwen2VLImageProcessor
) -> None:
    """Still pictures, videos, and the frames of a session, each with its own limits on the size."""
    if "video" in visual_names:
        pytest.importorskip("decord")
    else:
        pass
    cars = Image.open(MEDIA_DIRECTORY / "cars.jpg").convert("RGB")
    tile, drawing = cars.resize((480, 336)), MEDIA_DIRECTORY / "draw.mp4"
    budget = PromptBudget(input_limit=10**6)
    prepare = {
        "cars": lambda: prepare_image(cars, image_processor, budget=budget),
        "tile": lambda: prepare_image(tile, image_processor, budget=budget),
        "video": lambda: prepare_video(
            drawing, VideoSampling(), image_processor, budget=budget
        ),
        "frame": lambda: prepare_live_frame(
            (MEDIA_DIRECTORY / "cars.jpg").read_bytes(), 2500, image_processor
        ),
    }

    visuals = [prepare[name]() for name in visual_names]

    case = (OFFLINE_CASES | LIVE_FRAMES)[case_name]
    grids = [grid for visual in visuals for grid in visual.frame_grids]
    assert [grid.frame_number for grid in grids] == case["frame_numbers"]
    sizes = [[1, grid.patch_rows, grid.patch_columns] for grid in grids]
    assert sizes == case["grid"]
    pixel_values = torch.cat([visual.pixel_values for visual in visuals])
    assert sha256(pixel_values) == case["pixel_sha256"]
    patch_positions = torch.cat([visual.patch_positions for visual in visuals])
    assert sha256(patch_positions) == case["patch_positions_sha256"]
    # note (Yanchuan): the budget is charged before any frame is resized, from the size the frame will get.
    if case_name in OFFLINE_CASES:
        assert budget.token_count == sum(grid.pad_count for grid in grids)
    else:
        pass


def test_a_long_video_does_not_stay_in_memory_at_the_size_of_its_source(
    image_processor: Qwen2VLImageProcessor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long 4K video took 18 GB for the frames that were decoded at once, and then 12 GB for those that the decoder keeps until it is sent elsewhere."""
    group_sizes: list[int] = []
    kept_counts = [0]

    class CountingReader(StandInVideoReader):
        frame_count = 40
        frame_size = (90, 160)

        def seek(self, frame_number: int) -> None:
            kept_counts.append(0)

        def get_batch(self, frame_numbers: list[int]) -> SimpleNamespace:
            group_sizes.append(len(frame_numbers))
            kept_counts.append(kept_counts[-1] + len(frame_numbers))
            return super().get_batch(frame_numbers)

    monkeypatch.setattr(visual_inputs, "VideoReader", CountingReader)
    monkeypatch.setattr(visual_inputs, "stated_frame_size", lambda video: (160, 90))
    sampling = VideoSampling(max_frames=33)
    whole = prepare_video(Path("noise.mp4"), sampling, image_processor)
    assert group_sizes == [1, 33]
    group_sizes.clear()
    kept_counts[:] = [0]
    monkeypatch.setattr(visual_inputs, "MAX_GROUP_PIXELS", 4 * 90 * 160)
    monkeypatch.setattr(visual_inputs, "MAX_KEPT_PIXELS", 12 * 90 * 160)

    grouped = prepare_video(Path("noise.mp4"), sampling, image_processor)

    assert (max(group_sizes), max(kept_counts)) == (4, 12)
    assert grouped.frame_grids == whole.frame_grids
    assert torch.equal(grouped.pixel_values, whole.pixel_values)
