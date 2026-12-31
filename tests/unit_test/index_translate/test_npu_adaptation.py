# SPDX-License-Identifier: Apache-2.0
"""NPU platform adaptation tests for Index-Translate."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend

import sglang_omni.models.index_translate.config as config_module
import sglang_omni.models.index_translate.stages as stages_module
from sglang_omni.models.index_translate.config import IndexTranslatePipelineConfig
from sglang_omni.models.index_translate.stages import TranslationEngine

MODEL = "IndexTeam/Index-Translate-omni-2B"
TASK_QUEUE_OFF = {"TASK_QUEUE_ENABLE": "0"}


def use_platform(monkeypatch, device_type):
    platform = SimpleNamespace(
        device_type=device_type,
        is_npu=lambda: device_type == "npu",
        is_cuda=lambda: device_type == "cuda",
    )
    monkeypatch.setattr(config_module, "current_platform", platform)
    monkeypatch.setattr(stages_module, "current_platform", platform)


@pytest.mark.parametrize(
    ("device", "tp_size", "env_defaults", "task_queue"),
    [
        ("npu", 1, None, None),
        ("npu", 2, None, "0"),
        ("npu", 2, {"TASK_QUEUE_ENABLE": "1"}, "1"),
        ("cuda", 2, None, None),
    ],
)
def test_stage_env_defaults(monkeypatch, device, tp_size, env_defaults, task_queue):
    use_platform(monkeypatch, device)
    config = IndexTranslatePipelineConfig(
        model_path=MODEL, env_defaults=env_defaults or {}
    )
    config.stage_named("translate").tp_size = tp_size
    env = config.resolved_stage_env_defaults("translate")
    assert env.get("TASK_QUEUE_ENABLE") == task_queue
    assert "PER_STREAM_QUEUE" not in env
    assert device != "npu" or "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND" not in env


@pytest.mark.parametrize(
    ("is_npu", "graph_on", "env", "tp_size", "valid"),
    [
        (True, True, {}, 1, True),
        (True, True, {"PER_STREAM_QUEUE": "0", "TASK_QUEUE_ENABLE": "1"}, 1, True),
        (False, True, {}, 2, True),
        (True, False, {}, 2, True),
        (True, True, TASK_QUEUE_OFF, 2, True),
        (True, True, {}, 2, False),
        (True, True, {"TASK_QUEUE_ENABLE": "1"}, 2, False),
        (True, True, {**TASK_QUEUE_OFF, "ASCEND_LAUNCH_BLOCKING": "1"}, 2, False),
    ],
)
def test_graph_startup_requires_valid_queue_settings(
    monkeypatch, is_npu, graph_on, env, tp_size, valid
):
    use_platform(monkeypatch, "cuda")
    monkeypatch.setattr(stages_module.current_platform, "is_npu", lambda: is_npu)
    for key in ("PER_STREAM_QUEUE", "TASK_QUEUE_ENABLE", "ASCEND_LAUNCH_BLOCKING"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        stages_module.AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda self, server_args: None,
    )
    ns = SimpleNamespace
    backend = CudaGraphBackend.FULL if graph_on else CudaGraphBackend.DISABLED
    prefill = CudaGraphBackend.BREAKABLE if graph_on else CudaGraphBackend.DISABLED
    graph = ns(
        decode=ns(backend=backend, max_bs=1, bs=[1]),
        prefill=ns(backend=prefill),
    )
    monkeypatch.setattr(
        stages_module,
        "resolved_view",
        lambda _: ns(
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            cuda_graph_config=graph,
            tp_size=tp_size,
        ),
    )
    validate = TranslationEngine().validate_before_infrastructure
    if valid:
        validate(ns())
    else:
        with pytest.raises(ValueError, match="NPU graphs"):
            validate(ns())
