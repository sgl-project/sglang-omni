# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for Nemotron Transcribe."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.nemotron_transcribe import engine_builder
from sglang_omni.models.nemotron_transcribe.config import (
    NemotronTranscribePipelineConfig,
)
from sglang_omni.models.nemotron_transcribe.engine_builder import (
    NemotronTranscribeEngineBuilder,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform

CONTEXT_LENGTH = 4096


def make_builder(tp_size: int = 1) -> NemotronTranscribeEngineBuilder:
    configuration = NemotronTranscribePipelineConfig(model_path="unused")
    parameters = configuration.stages[0].factory.model_dump(exclude_none=True)
    parameters.pop("dtype")
    parameters.update(
        context_length=CONTEXT_LENGTH,
        mem_fraction_static=None,
        checkpoint_revision=None,
        tp_rank=0,
        tp_size=tp_size,
        nccl_port=None,
        mm_embedding_cache_size_bytes=None,
    )
    return NemotronTranscribeEngineBuilder(**parameters)


class RecordingMambaBackend:
    def __init__(self, model_runner: SimpleNamespace) -> None:
        self.model_runner = model_runner


@pytest.mark.parametrize(
    ("platform", "replaces_backend"),
    [
        (CPUOmniPlatform(), True),
        (CUDAOmniPlatform(), False),
        (XPUOmniPlatform(), False),
    ],
    ids=["cpu", "cuda", "xpu"],
)
def test_only_cpu_replaces_the_mamba_backend(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    replaces_backend: bool,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(
        engine_builder, "CPUMamba2Backend", RecordingMambaBackend, raising=False
    )
    attention_backend = SimpleNamespace(
        linear_attn_backend="native", attn_backend_list=["full", "native"]
    )
    model_runner = SimpleNamespace(attn_backend=attention_backend)

    make_builder().setup_model(
        model_worker=SimpleNamespace(model_runner=model_runner),
        checkpoint_dir="unused",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )

    linear_backend = attention_backend.linear_attn_backend
    assert isinstance(linear_backend, RecordingMambaBackend) is replaces_backend
    assert attention_backend.attn_backend_list == ["full", linear_backend]
    if replaces_backend:
        assert linear_backend.model_runner is model_runner
    else:
        pass
