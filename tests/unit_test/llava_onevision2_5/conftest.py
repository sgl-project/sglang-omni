# SPDX-License-Identifier: Apache-2.0
"""A checkpoint directory without weights."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from transformers import Qwen2VLImageProcessor

from tests.unit_test.fixtures.llava_onevision_model import byte_tokenizer

DATA_DIRECTORY = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def checkpoint_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The published 4B configs, whose own code is not there, and a tokenizer with the published control tokens."""
    directory = tmp_path_factory.mktemp("checkpoint")
    for name in ("config", "preprocessor_config"):
        shutil.copy(DATA_DIRECTORY / f"{name}-4B.json", directory / f"{name}.json")
    byte_tokenizer().save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def image_processor(checkpoint_directory: Path) -> Qwen2VLImageProcessor:
    return Qwen2VLImageProcessor.from_pretrained(checkpoint_directory)
