# SPDX-License-Identifier: Apache-2.0
"""Expand the visual placeholders of a LLaVA-OneVision-2.5 prompt and guard user text."""

from __future__ import annotations

import re

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    INVALID_REQUEST_PREFIX,
    FrameGrid,
    VisualInput,
)

VISUAL_PLACEHOLDER = re.compile(
    r"<\|vision_start\|><\|(image|video)_pad\|><\|vision_end\|>"
)
IMAGE_PAD = "<|image_pad|>"


def vision_block(pad_count: int) -> str:
    """The pads of one frame between the vision start and end tokens."""
    return f"<|vision_start|>{IMAGE_PAD * pad_count}<|vision_end|>"


def frame_placeholder(seconds: float, frame_grid: FrameGrid) -> str:
    """The time of one video frame followed by one pad per merged patch."""
    return f"<{seconds:.1f} seconds>{vision_block(frame_grid.pad_count)}"


def expand_visuals(prompt_text: str, visuals: list[VisualInput]) -> str:
    """Replace each image or video placeholder, in prompt order, with the pads of its visual."""
    # note (Yanchuan): the captured group makes the split alternate between text and placeholder kind.
    pieces = VISUAL_PLACEHOLDER.split(prompt_text)
    assert pieces[1::2] == [
        visual.kind for visual in visuals
    ], f"prompt placeholders {pieces[1::2]} do not match the visuals"
    for visual_index, visual in enumerate(visuals):
        if visual.kind == "image":
            expansion = vision_block(visual.frame_grids[0].pad_count)
        else:
            frames: list[str] = []
            for seconds, frame_grid in zip(
                visual.frame_seconds, visual.frame_grids, strict=True
            ):
                # note (Yanchuan): the recorded prompts round a time through minutes and six-decimal seconds first, which can change the decimal that is written.
                minutes, seconds_in_minute = divmod(seconds, 60)
                timecode = f"{int(minutes):02d}:{seconds_in_minute:09.6f}"
                whole_minutes, written_seconds = timecode.split(":")
                rounded_seconds = int(whole_minutes) * 60 + float(written_seconds)
                frames.append(frame_placeholder(rounded_seconds, frame_grid))
            expansion = "".join(frames)
        pieces[2 * visual_index + 1] = expansion
    return "".join(pieces)


def check_plain_text(text: str, tokenizer: PreTrainedTokenizerBase) -> None:
    """Refuse user text that the tokenizer would read as a control token, or could not read at all."""
    try:
        text.encode()
    except UnicodeEncodeError as error:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the text is not valid Unicode"
        ) from error
    for token_text in tokenizer.get_added_vocab():
        if token_text in text:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the text contains the reserved token {token_text}"
            )
        else:
            pass
