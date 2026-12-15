# SPDX-License-Identifier: Apache-2.0
"""Audio source-input row loading and forward-hook replacement tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from sglang_omni.models.index_translate.omni.audio_input_rows import (
    AUDIO_INPUT_ROWS_FILENAME,
    AUDIO_INPUT_ROWS_METADATA_FILENAME,
    AUDIO_INPUT_ROWS_TENSOR_NAME,
    load_audio_input_rows,
)


def write_audio_input_rows(
    checkpoint_dir: Path,
    rows: torch.Tensor,
    token_ids: tuple[int, ...],
    tensor_name: str = AUDIO_INPUT_ROWS_TENSOR_NAME,
) -> None:
    save_file({tensor_name: rows}, str(checkpoint_dir / AUDIO_INPUT_ROWS_FILENAME))
    metadata = {
        "file": AUDIO_INPUT_ROWS_FILENAME,
        "tensor": tensor_name,
        "token_ids": list(token_ids),
    }
    (checkpoint_dir / AUDIO_INPUT_ROWS_METADATA_FILENAME).write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def test_load_audio_input_rows_without_metadata_returns_none(tmp_path) -> None:
    embedding = nn.Embedding(8, 4)
    assert load_audio_input_rows(tmp_path, embedding) is None


def test_audio_input_rows_replace_only_inside_audio_context(tmp_path) -> None:
    embedding = nn.Embedding(8, 4)
    rows = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ],
        dtype=torch.bfloat16,
    )
    write_audio_input_rows(tmp_path, rows, (1, 2, 3))
    audio_rows = load_audio_input_rows(tmp_path, embedding)
    assert audio_rows is not None
    assert audio_rows.token_ids == (1, 2, 3)

    input_ids = torch.tensor([1, 2, 3, 4, 1])
    original = embedding(input_ids)
    assert torch.equal(embedding(input_ids), original)
    with audio_rows.audio_context():
        replaced = embedding(input_ids)
    expected = original.clone()
    for row, token_id in zip(rows, (1, 2, 3)):
        expected[input_ids == token_id] = row.to(dtype=expected.dtype)
    assert torch.equal(replaced, expected)
    assert torch.equal(embedding(input_ids), original)


def test_load_audio_input_rows_rejects_wrong_shape(tmp_path) -> None:
    embedding = nn.Embedding(8, 4)
    rows = torch.zeros(2, 4, dtype=torch.bfloat16)
    write_audio_input_rows(tmp_path, rows, (1, 2, 3))
    with pytest.raises(ValueError, match="shape"):
        load_audio_input_rows(tmp_path, embedding)


def test_load_audio_input_rows_rejects_wrong_dtype(tmp_path) -> None:
    embedding = nn.Embedding(8, 4)
    rows = torch.zeros(3, 4, dtype=torch.float32)
    write_audio_input_rows(tmp_path, rows, (1, 2, 3))
    with pytest.raises(ValueError, match="bfloat16"):
        load_audio_input_rows(tmp_path, embedding)


def test_load_audio_input_rows_rejects_wrong_tensor_name(tmp_path) -> None:
    embedding = nn.Embedding(8, 4)
    rows = torch.zeros(3, 4, dtype=torch.bfloat16)
    write_audio_input_rows(tmp_path, rows, (1, 2, 3), tensor_name="other_rows")
    metadata_path = tmp_path / AUDIO_INPUT_ROWS_METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["tensor"] = AUDIO_INPUT_ROWS_TENSOR_NAME
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain only"):
        load_audio_input_rows(tmp_path, embedding)
