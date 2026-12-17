# SPDX-License-Identifier: Apache-2.0
"""Thinker TP factory configuration with CFG safeguards."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang_omni import platforms
from sglang_omni.models.llada2_uni import stages
from sglang_omni.models.llada2_uni.cfg_attention_backend_cpu import (
    CFG_CPU_ATTENTION_BACKEND,
)
from sglang_omni.models.llada2_uni.config import CFG_ATTENTION_BACKEND


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("algorithm", ["LowConfidence", "LowConfidenceCFG"])
def test_thinker_factory_preserves_tp_and_cfg_configuration(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, tp_rank: int, algorithm: str
) -> None:
    server_args = SimpleNamespace(dllm_algorithm=algorithm, mem_fraction_static=0.5)
    build_args = Mock(return_value=server_args)
    create_scheduler = Mock()
    monkeypatch.setattr(stages, "build_sglang_server_args", build_args)
    monkeypatch.setattr(stages, "create_dllm_thinker_scheduler", create_scheduler)
    monkeypatch.setattr(stages, "register_llada2_uni_cfg", Mock())
    override_args = Mock()
    monkeypatch.setattr(stages, "override_server_args", override_args)
    monkeypatch.setattr(stages, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(device_type="cuda")
    )

    scheduler = stages.create_sglang_dllm_thinker_executor_from_config(
        "model",
        device="cuda",
        gpu_id=tp_rank + 2,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=29500,
        dllm_algorithm=algorithm,
        server_args_overrides={"tp_size": 8, "mem_fraction_static": 0.5},
    )

    assert scheduler is create_scheduler.return_value
    create_scheduler.assert_called_once_with(
        server_args,
        tp_rank + 2,
        tp_rank=tp_rank,
        nccl_port=29500,
        enable_serial_offload=False,
    )
    settings = build_args.call_args.kwargs
    assert settings["tp_size"] == tp_size
    assert settings["disable_cuda_graph"] is True
    assert settings["mem_fraction_static"] == 0.5
    assert settings["dllm_algorithm"] == algorithm
    if algorithm == "LowConfidenceCFG":
        assert settings["attention_backend"] == CFG_ATTENTION_BACKEND
        assert settings["dllm_fdfo"] is False
        override_args.assert_called_once_with(
            server_args,
            "sglang_omni.llada2_uni.cfg_attention",
            attention_backend=CFG_ATTENTION_BACKEND,
        )
    else:
        assert settings["attention_backend"] == "flashinfer"


def test_cfg_thinker_selects_cpu_attention_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_args = SimpleNamespace(
        dllm_algorithm="LowConfidenceCFG", mem_fraction_static=0.5
    )
    build_args = Mock(return_value=server_args)
    override_args = Mock()
    monkeypatch.setattr(stages, "build_sglang_server_args", build_args)
    monkeypatch.setattr(stages, "create_dllm_thinker_scheduler", Mock())
    monkeypatch.setattr(stages, "register_llada2_uni_cfg", Mock())
    monkeypatch.setattr(stages, "override_server_args", override_args)
    monkeypatch.setattr(stages, "resolved_view", lambda args: args)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(device_type="cpu")
    )

    stages.create_sglang_dllm_thinker_executor_from_config(
        "model", device="cpu", dllm_algorithm="LowConfidenceCFG"
    )

    assert build_args.call_args.kwargs["attention_backend"] == CFG_CPU_ATTENTION_BACKEND
    override_args.assert_called_once_with(
        server_args,
        "sglang_omni.llada2_uni.cfg_attention",
        attention_backend=CFG_CPU_ATTENTION_BACKEND,
    )


def test_cpu_cfg_starts_without_flashinfer() -> None:
    script = """
import sys
from types import SimpleNamespace
sys.modules["flashinfer"] = None
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang_omni.models.llada2_uni import stages
from sglang_omni.models.llada2_uni.bootstrap import validate_cfg
from sglang_omni.models.llada2_uni.cfg_attention_backend_cpu import CFG_CPU_ATTENTION_BACKEND

stages.register_llada2_uni_cfg("cpu")
assert CFG_CPU_ATTENTION_BACKEND in ATTENTION_BACKENDS
validate_cfg(SimpleNamespace(
    device="cpu",
    dllm_algorithm="LowConfidenceCFG",
    attention_backend=CFG_CPU_ATTENTION_BACKEND,
    prefill_attention_backend=None,
    decode_attention_backend=None,
    dllm_fdfo=False,
    cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(backend=Backend.DISABLED)),
    _resolved_overrides=[],
))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "SGLANG_USE_CPU_ENGINE": "1"},
    )
    assert result.returncode == 0, result.stderr
