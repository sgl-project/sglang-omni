# SPDX-License-Identifier: Apache-2.0
"""The Intent planner sends each block's new tokens only, with the MRoPE positions a single pass over the whole history gives them."""

import re
import threading
from types import SimpleNamespace

import numpy as np
import torch

from sglang_omni.models.duo.intent_planner import (
    IntentPlanner,
    IntentPlanRequest,
    IntentPositions,
    IntentReply,
)
from sglang_omni.models.duo.intent_srt import SRTPlan

VIDEO_TOKEN_ID = 1
END_TOKEN_ID = 2
CONTROLS = ("<|video_pad|>", "<|im_end|>")
GRID = [9, 4, 6]
REPLY_IDS = [300, 301, END_TOKEN_ID]


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        pieces = re.split("(" + "|".join(map(re.escape, CONTROLS)) + ")", text)
        return [
            CONTROLS.index(piece) + 1 if piece in CONTROLS else 100 + ord(character)
            for piece in pieces
            for character in ([piece] if piece in CONTROLS else piece)
        ]

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        return ""


class FakeVideoProcessor:
    merge_size = 2

    def __call__(self, videos: list[np.ndarray], **kwargs: object) -> dict:
        assert len(videos[0]) == 18
        return {
            "video_grid_thw": torch.tensor([GRID]),
            "pixel_values_videos": torch.zeros(GRID[0] * GRID[1] * GRID[2], 4),
        }


def test_intent_positions_continue_the_session_history() -> None:
    planner = IntentPlanner.__new__(IntentPlanner)
    planner.tokenizer = FakeTokenizer()
    planner.chunk_token = "<chunk_708>"
    planner.video_processor = FakeVideoProcessor()
    planner.config = SimpleNamespace(
        video_token_id=VIDEO_TOKEN_ID,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    planner.positions = IntentPositions(planner.config)
    planner.user_end_ids = planner.encode("<|im_end|>\nuser end")
    planner.blank_ids = planner.encode("blank")
    planner.reply_end_ids = planner.encode("<|im_end|>\n")[1:]
    planner.sessions = {}
    planner.usages = {}
    requests: list[IntentPlanRequest] = []

    def exchange(request: IntentPlanRequest) -> IntentReply:
        requests.append(request)
        return IntentReply(
            plan=SRTPlan(torch.zeros(1, 4), torch.zeros(1, 4), REPLY_IDS, 1, 2, 0, 0, 0)
        )

    planner.exchange = exchange
    planner.open(
        "session",
        {"appearance": "a", "environment": "b", "initial_pose": "c"},
    )
    for block, user_text in enumerate(("hi", "", "there")):
        planner.append(
            "session", np.zeros((17, 4, 4, 3)), user_text, block, threading.Event()
        )

    history_ids = [
        token for request in requests for token in request.input_ids + REPLY_IDS
    ]
    history_positions = []
    for request in requests:
        reply_start = int(request.positions.max()) + 1
        history_positions += [
            request.positions,
            torch.arange(reply_start, reply_start + len(REPLY_IDS)).expand(3, -1),
        ]
    history = torch.tensor([history_ids])
    expected, _ = planner.positions.get_rope_index(
        history,
        (history == VIDEO_TOKEN_ID).long() * 2,
        video_grid_thw=torch.tensor([GRID] * len(requests)),
        attention_mask=torch.ones_like(history),
    )
    assert torch.equal(torch.cat(history_positions, dim=1), expected[:, 0])
    assert requests[0].shared_rows.sum() == len("a b c") + len(
        "In this chunk, the assistant should say:"
    )
    assert [request.shared_rows is None for request in requests] == [
        False,
        True,
        True,
    ]
