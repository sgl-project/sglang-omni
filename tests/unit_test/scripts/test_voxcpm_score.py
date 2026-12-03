# SPDX-License-Identifier: Apache-2.0
"""Formal generation completeness checks before loading scoring models."""

import json
from pathlib import Path

import pytest

from scripts.voxcpm_score import load_generation_records


@pytest.mark.parametrize("failure", ["duplicate", "missing", "failed", "truncated"])
def test_invalid_generation_cell_cannot_be_scored(tmp_path: Path, failure: str) -> None:
    """Incomplete, failed and duplicated outputs cannot form a successful subset."""
    records = [
        dict(
            index=index,
            sample_id=str(index),
            version="v1",
            language="en",
            mode="text",
            implementation="omni",
            status="success",
            audio_path="audio.wav",
        )
        for index in [8, 9]
    ]
    if failure == "duplicate":
        records[1]["index"] = 8
    elif failure == "missing":
        records.pop()
    elif failure == "failed":
        records[1]["status"] = "failed"
    else:
        pass
    content = "".join(json.dumps(record) + "\n" for record in records)
    if failure == "truncated":
        content = content.rstrip("\n")
    else:
        pass
    path = tmp_path / "records.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_generation_records(path, 2)
