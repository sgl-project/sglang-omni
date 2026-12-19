# SPDX-License-Identifier: Apache-2.0
"""Offline Irodori fixtures and isolated CPU model initialization."""

from collections.abc import Iterator

import pytest
import torch

from tests.unit_test.fixtures.irodori_tts import (
    codec_dependencies,
    codec_directory,
    meanflow_snapshot,
    snapshot,
)

__all__ = ["codec_dependencies", "codec_directory", "meanflow_snapshot", "snapshot"]


@pytest.fixture(autouse=True)
def isolated_cpu_rng() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        yield
