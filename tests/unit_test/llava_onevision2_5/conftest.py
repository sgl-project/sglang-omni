# SPDX-License-Identifier: Apache-2.0
"""A checkpoint directory without weights."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

DATA_DIRECTORY = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def checkpoint_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The published 4B config, whose own code is not there."""
    directory = tmp_path_factory.mktemp("checkpoint")
    shutil.copy(DATA_DIRECTORY / "config-4B.json", directory / "config.json")
    return directory
