# SPDX-License-Identifier: Apache-2.0
"""Packet regressions for the routing tables shipped with LLaDA3.0-Live."""

import json
import os
from pathlib import Path

import pytest

from sglang_omni.models.llada3_live.duplex_live.router.qwen_chunk_router import (
    QwenChunkRouter,
)

CASES_PATH = Path(__file__).parent.parent / "data/llada3_live/router_cases.json"


@pytest.fixture(scope="module")
def router() -> QwenChunkRouter:
    model_path = os.environ.get("LLADA3_LIVE_MODEL_PATH")
    if model_path is None:
        pytest.skip("set LLADA3_LIVE_MODEL_PATH to a local LLaDA3.0-Live checkpoint")
    return QwenChunkRouter(Path(model_path) / "router")


def route(router: QwenChunkRouter, live_ids: list[int]) -> list[dict[str, object]]:
    stream = router.new_stream()
    for offset in range(0, len(live_ids), 5):
        block = live_ids[offset : offset + 5]
        stream.push(block, final=len(block) < 5)
    if len(live_ids) % 5 == 0:
        stream.finish()
    return [packet.to_dict() for packet in iter(stream.read, None)]


def test_packets_match_the_recorded_cases(router: QwenChunkRouter) -> None:
    cases = json.loads(CASES_PATH.read_text())
    assert cases
    # Compare all cases at once so that one failure does not hide the others.
    packets = {case["id"]: route(router, case["live_ids"]) for case in cases}
    assert packets == {case["id"]: case["immediate"]["packets"] for case in cases}
