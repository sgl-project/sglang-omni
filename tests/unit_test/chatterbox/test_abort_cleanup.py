# SPDX-License-Identifier: Apache-2.0
"""CFG queue pairing: admission width, ordering and the ids an abort covers."""

from __future__ import annotations

from unittest.mock import Mock

from sglang_omni.models.chatterbox.model_runner import (
    ChatterboxRequestData,
    guidance_request_id,
)
from sglang_omni.models.chatterbox.scheduler import (
    admission_width,
    paired_queue,
    public_request_id,
)


def req(request_id: str, data: ChatterboxRequestData | None) -> Mock:
    return Mock(rid=request_id, omni_data=data)


def pair(
    request_id: str,
) -> tuple[Mock, Mock, ChatterboxRequestData, ChatterboxRequestData]:
    cond_data = ChatterboxRequestData()
    uncond_data = ChatterboxRequestData()
    cond_data.cfg_uncond = uncond_data
    uncond_data.is_cfg_uncond = True
    cond = req(request_id, cond_data)
    uncond = req(guidance_request_id(request_id), uncond_data)
    cond_data.req = cond
    uncond_data.req = uncond
    return cond, uncond, cond_data, uncond_data


def test_admission_width_counts_whole_pairs() -> None:
    cond, uncond, cond_data, uncond_data = pair("r1")
    lone = req("r2", ChatterboxRequestData())
    assert admission_width([cond, uncond], 0) == 2
    assert admission_width([cond, uncond], 1) == 1
    assert admission_width([lone], 0) == 1
    # note: a twin separated from its request in the queue counts as a single row.
    assert admission_width([cond], 0) == 1


def test_paired_queue_moves_twins_behind_their_requests() -> None:
    cond1, uncond1, _, _ = pair("r1")
    cond2, uncond2, _, _ = pair("r2")
    lone = req("r3", ChatterboxRequestData())
    queue = [uncond1, lone, cond2, cond1, uncond2]
    ordered = paired_queue(queue)
    ids = [row.rid for row in ordered]
    assert ids == ["r3", "r2", "r2-cfg", "r1", "r1-cfg"]


def test_public_request_id_unwraps_guidance_rows() -> None:
    assert public_request_id("r1") == "r1"
    assert public_request_id("r1-cfg") == "r1"
    # note: a request id that merely ends in the suffix text keeps its name.
    assert public_request_id("config") == "config"
