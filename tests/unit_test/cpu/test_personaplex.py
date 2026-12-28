# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the PersonaPlex pipelines."""

from __future__ import annotations

import os

import pytest
from sglang.srt.server_args import ServerArgs

from sglang_omni.models.personaplex import config as personaplex_config
from sglang_omni.models.personaplex import engine_builder
from sglang_omni.models.personaplex.config import (
    PersonaPlexPipelineConfig,
    PersonaPlexSessionPipelineConfig,
)
from sglang_omni.models.personaplex.engine_builder import PersonaPlexEngineBuilder
from sglang_omni.models.personaplex.sampling import AudioSampling
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)

if os.environ.get("SGLANG_USE_CPU_ENGINE") != "1":
    pytest.skip(
        "SGLang picks its CPU layer kernels from SGLANG_USE_CPU_ENGINE at import time",
        allow_module_level=True,
    )
else:
    pass

CONFIG_CLASSES = [PersonaPlexPipelineConfig, PersonaPlexSessionPipelineConfig]
MODEL_STAGES = ("mimi_encode", "lm", "code2wav")


def make_builder(*, context_length: int | None = None) -> PersonaPlexEngineBuilder:
    return PersonaPlexEngineBuilder(
        enable_async_decode=False,
        depformer_cuda_graph_batch_sizes=[],
        depformer_cuda_graph_sampling=AudioSampling(0.8, 250),
        context_length=context_length,
    )


@pytest.mark.parametrize(
    ("is_cpu", "written_tokens", "kv_cache_bytes", "expected"),
    [
        (True, None, None, 3 * 2048),
        (True, 4096, None, 4096),
        (True, None, 2 * 1024**3, None),
        (False, None, None, None),
    ],
)
def test_cpu_kv_pool_holds_one_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    written_tokens: int | None,
    kv_cache_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: is_cpu)
    overrides: dict[str, object] = {
        "max_running_requests": 3,
        "max_total_tokens": written_tokens,
    }

    with stage_kv_cache_budget("lm", kv_cache_bytes):
        make_builder(context_length=2048).adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides["max_total_tokens"] == expected


@pytest.mark.parametrize(
    ("has_amx", "dtype", "message"),
    [(False, "bfloat16", "with AMX"), (True, "float32", "requires a bfloat16 LM")],
)
def test_cpu_engine_refuses_what_its_kernels_cannot_run(
    monkeypatch: pytest.MonkeyPatch, has_amx: bool, dtype: str, message: str
) -> None:
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)
    server_args = ServerArgs(model_path="unused", dtype=dtype, disable_radix_cache=True)

    with pytest.raises(ValueError, match=message):
        make_builder().validate_before_infrastructure(server_args)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    make_builder().validate_before_infrastructure(server_args)


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
def test_cpu_lm_takes_no_host_memory_share_and_no_shared_process(
    config_class: type[PersonaPlexPipelineConfig],
) -> None:
    config = config_class(model_path="unused")

    assert config.stage_named("lm").engine.mem_fraction_static is None
    assert len({config.stage_named(name).process for name in MODEL_STAGES}) == 3


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
@pytest.mark.parametrize("stage_name", MODEL_STAGES)
@pytest.mark.parametrize(
    ("usable_cpus", "node_cores", "threads"),
    [(512, 128, "32"), (192, 48, "12"), (24, 128, "6"), (64, None, "16"), (2, 2, "1")],
)
def test_cpu_stage_threads_leave_room_for_every_openmp_pool(
    monkeypatch: pytest.MonkeyPatch,
    config_class: type[PersonaPlexPipelineConfig],
    stage_name: str,
    usable_cpus: int,
    node_cores: int | None,
    threads: str,
) -> None:
    monkeypatch.setattr(personaplex_config, "effective_cpu_count", lambda: usable_cpus)
    monkeypatch.setattr(
        personaplex_config.current_platform,
        "get_process_thread_budget",
        lambda: node_cores,
    )
    config = config_class(model_path="unused")

    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == threads
    assert "OMP_NUM_THREADS" not in config.resolved_stage_env_defaults("preprocessing")
    config.stage_named(stage_name).env["OMP_NUM_THREADS"] = "48"
    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == "48"
