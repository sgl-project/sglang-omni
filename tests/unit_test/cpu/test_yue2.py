# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for YuE2."""

from __future__ import annotations


import pytest

from sglang_omni.models.yue2 import engine_builder, stages
from sglang_omni.platforms.cuda import CUDAOmniPlatform


def test_cpu_host_without_the_cpu_engine_is_told_how_to_enable_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "current_platform", CUDAOmniPlatform())

    with pytest.raises(ValueError, match="SGLANG_USE_CPU_ENGINE=1"):
        engine_builder.create_ar_executor("model", max_concurrency=1, device="cpu")
