# SPDX-License-Identifier: Apache-2.0
"""A checkpoint directory without weights, and an engine for its stages."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from transformers import Qwen2VLImageProcessor

from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from tests.unit_test.fixtures.answering_session import open_session
from tests.unit_test.fixtures.llava_onevision_model import byte_tokenizer
from tests.unit_test.fixtures.llava_onevision_session import (
    build_adapter,
    live_scheduler,
)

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


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> Iterator[OmniScheduler]:
    """The language model stage with one session open."""
    with live_scheduler(monkeypatch, build_adapter()) as session_scheduler:
        open_session(session_scheduler)
        yield session_scheduler
