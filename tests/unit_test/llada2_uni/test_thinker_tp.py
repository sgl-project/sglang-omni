# SPDX-License-Identifier: Apache-2.0
"""Thinker TP factory configuration with CFG safeguards."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang_omni import platforms
from sglang_omni.models.llada2_uni import bootstrap, stages
from sglang_omni.models.llada2_uni.cfg_attention_backend import CFG_ATTENTION_BACKEND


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


@pytest.mark.parametrize(
    "device_type,algorithm,expected_backend",
    [
        ("xpu", "LowConfidenceCFG", "llada2_uni_cfg_triton"),
        ("musa", "LowConfidence", "fa3"),
        ("musa", "LowConfidenceCFG", "llada2_uni_cfg_musa"),
    ],
)
def test_thinker_platform_attention_with_graph_defaults(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    algorithm: str,
    expected_backend: str,
) -> None:
    server_args = SimpleNamespace(
        dllm_algorithm=algorithm,
        mem_fraction_static=0.5,
        attention_backend="flashinfer" if algorithm == "LowConfidenceCFG" else "fa3",
    )
    build_args = Mock(return_value=server_args)
    monkeypatch.setattr(stages, "build_sglang_server_args", build_args)
    monkeypatch.setattr(stages, "create_dllm_thinker_scheduler", Mock())
    monkeypatch.setattr(stages, "register_llada2_uni_cfg", Mock())
    monkeypatch.setattr(
        stages,
        "resolve_concrete_device",
        Mock(return_value=SimpleNamespace(type=device_type, index=0)),
    )
    stages.create_sglang_dllm_thinker_executor_from_config(
        "model", device=device_type, dllm_algorithm=algorithm
    )
    settings = build_args.call_args.kwargs
    assert settings["attention_backend"] == expected_backend
    assert settings["disable_cuda_graph"] is (device_type == "xpu")
    assert stages.resolved_view(server_args).attention_backend == expected_backend


def test_musa_cfg_rejects_unmasked_phase_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-phase override must not bypass CFG padding."""
    monkeypatch.setattr(bootstrap, "is_musa", lambda: True)
    monkeypatch.setattr(bootstrap, "algo_name_to_cls", {})
    monkeypatch.setattr(bootstrap.LowConfidenceCFG, "supported_attention_backends", ())
    monkeypatch.setattr(
        bootstrap, "register_llada2_cfg_musa_backend", Mock(), raising=False
    )
    server_args = SimpleNamespace(
        dllm_algorithm="LowConfidenceCFG",
        attention_backend="llada2_uni_cfg_musa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dllm_fdfo=False,
    )
    bootstrap.validate_cfg(server_args)
    server_args.prefill_attention_backend = "fa3"
    with pytest.raises(ValueError, match="llada2_uni_cfg_musa"):
        bootstrap.validate_cfg(server_args)
