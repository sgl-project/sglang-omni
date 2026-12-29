# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the MiniCPM-o pipelines."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from unittest.mock import MagicMock

import pytest
import torch

from sglang_omni.models.minicpm_o import stages
from sglang_omni.models.minicpm_o.components import code2wav as code2wav_module
from sglang_omni.models.minicpm_o.components.code2wav import MiniCPMOCode2Wav
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import Token2Wav
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.scheduling.omni_scheduler import OmniScheduler

if os.environ.get("SGLANG_USE_CPU_ENGINE") != "1":
    pytest.skip(
        "SGLang picks its CPU layer kernels from SGLANG_USE_CPU_ENGINE at import time",
        allow_module_level=True,
    )
else:
    pass

GIB = 1024**3


class Built(Exception):
    pass


class EngineFactory(Protocol):
    def __call__(
        self, model_path: str, *, server_args_overrides: dict[str, str]
    ) -> OmniScheduler: ...


@pytest.mark.parametrize(
    ("is_cpu", "written", "dtype", "compiled"),
    [
        (True, "float16", "bfloat16", False),
        (True, "float32", "float32", False),
        (False, "float16", "float16", True),
    ],
)
def test_code2wav_runs_uncompiled_in_a_dtype_the_cpu_is_fast_in(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    written: str,
    dtype: str,
    compiled: bool,
) -> None:
    build = MagicMock(side_effect=Built)
    monkeypatch.setattr(stages, "MiniCPMOCode2Wav", build)
    monkeypatch.setattr(stages.current_platform, "is_cpu", lambda: is_cpu)
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    factory = config.stage_named("code2wav").factory.model_dump(exclude_none=True)

    with pytest.raises(Built):
        stages.create_code2wav_executor(
            "unused",
            device="cpu",
            **{
                **factory,
                "dtype": written,
                "enable_dit_torch_compile": True,
                "enable_hift_torch_compile": True,
            },
        )

    built = build.call_args.kwargs
    assert built["dtype"] == dtype
    assert built["enable_dit_torch_compile"] is compiled
    assert built["enable_hift_torch_compile"] is compiled


@pytest.mark.parametrize("is_cpu", [True, False])
def test_code2wav_takes_the_cpu_only_under_the_cpu_engine(
    monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    def stop(path: str) -> Path:
        raise Built

    monkeypatch.setattr(code2wav_module.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(code2wav_module, "resolve_model_path", stop)
    outcome = (
        pytest.raises(Built)
        if is_cpu
        else pytest.raises(ValueError, match="SGLANG_USE_CPU_ENGINE=1")
    )

    with outcome:
        MiniCPMOCode2Wav(
            "unused",
            device="cpu",
            enable_flow_variable_length=True,
            enable_flow_cuda_graph=False,
            flow_cuda_graph_capture_shapes=(),
            packed_dit_cuda_graph_capture_shapes=(),
            reference_workers=1,
            prompt_cache_capacity=1,
            decode_stream_priority=0,
            enable_flow_block_compile=False,
        )


def test_a_streamed_chunk_is_decoded_in_the_vocoder_dtype() -> None:
    seen: list[torch.dtype] = []

    def decode(**kwargs: object) -> None:
        seen.append(torch.mm(torch.ones(2, 2), torch.ones(2, 2)).dtype)
        raise Built

    chunk = SimpleNamespace(
        token_ids=[1],
        prompt=SimpleNamespace(speaker_embedding=torch.ones(1, 2)),
        caches=({}, {}),
        is_last_chunk=False,
    )
    vocoder = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        n_timesteps=5,
        flow=SimpleNamespace(inference_chunks=decode),
    )
    with pytest.raises(Built):
        Token2Wav.stream_batch(vocoder, [chunk])

    assert seen == [torch.bfloat16]
