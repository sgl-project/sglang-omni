# SPDX-License-Identifier: Apache-2.0
"""The history of a streaming session of LLaVA-OneVision-2.5 against recorded ones."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

from sglang_omni.models.llava_onevision2_5 import session_history
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid

IMAGE_TOKEN_ID, RESPONSE_TOKEN_ID = 248056, 248078
RECORDING_FILE = Path(__file__).parent / "data" / "streaming_sessions.json"
RECORDINGS = json.loads(RECORDING_FILE.read_text())
PADS = re.compile(r"(?:<\|image_pad\|>)+")


def encode_as_recorded(text: str) -> list[int]:
    """As many ids as the published tokenizer gave for this text, with the pads of every frame in a run of their own."""
    key = PADS.sub(lambda run: f"<pads:{run.group().count('pad')}>", text)
    input_ids: list[int] = []
    for run in PADS.findall(text):
        input_ids += [1, *[IMAGE_TOKEN_ID] * run.count("pad")]
    return input_ids + [1] * (RECORDINGS["token_counts"][key] - len(input_ids))


@pytest.mark.parametrize("session_name", ["compaction", "text_only"])
def test_a_recorded_session_is_reproduced(session_name: str) -> None:
    """Step by step: the text, when the history is rebuilt, its length and its text cursor. One of the two is rebuilt twice."""
    session = RECORDINGS[session_name]
    history = session_history.SessionHistory(
        system_prompt="You are a real-time streaming video assistant.",
        context_length=session["context_length"],
        answer_max_tokens=session["answer_max_tokens"],
        encode_text=encode_as_recorded,
    )
    answers = {answer["second"]: answer["text"] for answer in session["answers"]}
    for step in session["steps"]:
        time_ms, frame_count = round(step["second"] * 1000), step["frame_count"]
        grid = FrameGrid(frame_number=time_ms, patch_rows=24, patch_columns=42)
        turn = session_history.SessionTurn(
            milliseconds=time_ms,
            question=step["question"],
            frame_grids=[grid] * frame_count,
            embeddings=[torch.empty(112, 1)] * frame_count,
        )
        planned = history.plan_turn(turn)

        assert PADS.sub("<pads:112>", planned.text) == step["text"]
        assert planned.is_rebuilt == step["is_compacted"]
        assert planned.positions.axes.shape[1] == step["history_token_count"]
        assert planned.positions.delta == step["rope_position_delta"]
        assert planned.input_ids.count(IMAGE_TOKEN_ID) == 112 * len(planned.embeddings)

        is_response = step["control_token_id"] == RESPONSE_TOKEN_ID
        history.commit_turn(planned, "response" if is_response else "silence")
        if is_response and step["second"] in answers:
            history.record_answer(turn.milliseconds, answers[step["second"]])
        else:
            pass
