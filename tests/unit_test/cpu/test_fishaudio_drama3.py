# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for Fish Audio Drama 3."""

from __future__ import annotations

import pytest
from sglang.srt.layers.quantization import CPU_QUANTIZATION_METHODS

from sglang_omni.models.fishaudio_drama3.engine_builder import Drama3EngineBuilder
from sglang_omni.models.fishaudio_drama3.quantization import (
    ExpertDenseInt4Config,
    ExpertFp8Config,
)

CONTEXT_LENGTH = 1024


def test_sglangs_cpu_registry_resolves_both_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for method_name in ("bsgemm-moe", "drama3-int4"):
        monkeypatch.setitem(CPU_QUANTIZATION_METHODS, method_name, None)

    Drama3EngineBuilder(
        context_length=CONTEXT_LENGTH, max_running_requests=1
    ).pre_infra_setup("unused")

    assert CPU_QUANTIZATION_METHODS["bsgemm-moe"] is ExpertFp8Config
    assert CPU_QUANTIZATION_METHODS["drama3-int4"] is ExpertDenseInt4Config
