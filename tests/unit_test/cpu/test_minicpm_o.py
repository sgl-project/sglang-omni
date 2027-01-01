# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the MiniCPM-o pipelines."""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol
from unittest.mock import MagicMock

import pytest
import torch

from sglang_omni.config.schema import PipelineConfig
from sglang_omni.models.minicpm_o import native_stages, stages
from sglang_omni.models.minicpm_o.components import code2wav as code2wav_module
from sglang_omni.models.minicpm_o.components.code2wav import MiniCPMOCode2Wav
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SpeakerPrompt,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)
from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexPipelineConfig
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from sglang_omni.utils import cpu as cpu_utils
from tests.unit_test.fixtures.minicpm_o_flow import (
    PROMPT_TOKENS,
    WINDOW_TOKENS,
    prompt_mel,
    random_token_ids,
    speaker_embedding,
    tiny_token2wav,
)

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
    ("config_class", "model_stages"),
    [
        (MiniCPMOPipelineConfig, {"thinker"}),
        (MiniCPMOSpeechPipelineConfig, {"thinker", "talker", "code2wav"}),
        (MiniCPMODuplexPipelineConfig, {"perception", "thinker", "talker", "speech"}),
    ],
)
def test_model_stages_take_a_quarter_of_a_node_as_openmp_threads(
    config_class: type[PipelineConfig],
    model_stages: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages.current_platform, "get_process_thread_budget", lambda: 48
    )
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: 64)
    config = config_class(model_path="unused")
    threads = {
        stage.name: config.resolved_stage_env_defaults(stage.name).get(
            "OMP_NUM_THREADS"
        )
        for stage in config.stages
    }

    assert {name: value for name, value in threads.items() if value} == dict.fromkeys(
        model_stages, "12"
    )


def test_threads_written_for_a_process_mate_keep_the_default_away() -> None:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    config.stage_named("preprocessing").env["OMP_NUM_THREADS"] = "7"

    assert "OMP_NUM_THREADS" not in config.resolved_stage_env_defaults("thinker")
    assert "OMP_NUM_THREADS" in config.resolved_stage_env_defaults("talker")


@pytest.mark.parametrize(
    ("is_cpu", "written", "kv_cache_bytes", "expected"),
    [
        (True, {}, None, 16 * 2048),
        (True, {"max_running_requests": 3}, None, 3 * 2048),
        (True, {"max_total_tokens": 5000}, None, 5000),
        (True, {}, 2 * GIB, None),
        (False, {}, None, None),
    ],
)
def test_the_thinker_pool_holds_its_running_requests(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    written: dict[str, int],
    kv_cache_bytes: int | None,
    expected: int | None,
) -> None:
    built: list[dict[str, int]] = []

    def record(model_path: str, **overrides: int) -> None:
        built.append(overrides)
        consume_stage_kv_cache_bytes()
        raise Built

    monkeypatch.setattr(stages.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(stages, "checkpoint_uses_hybrid_backbone", lambda path: False)
    monkeypatch.setattr(stages, "build_sglang_server_args", record)
    budget = (
        nullcontext()
        if kv_cache_bytes is None
        else stage_kv_cache_budget("thinker", kv_cache_bytes)
    )
    with budget, pytest.raises(Built):
        stages.create_sglang_thinker_executor_from_config(
            "unused", max_seq_len=2048, server_args_overrides=written
        )

    assert built[0].get("max_total_tokens") == expected


@pytest.mark.parametrize("is_cpu", [True, False])
@pytest.mark.parametrize(
    ("create", "scheduler_factory"),
    [
        (
            stages.create_sglang_thinker_executor_from_config,
            "create_thinker_scheduler",
        ),
        (stages.create_sglang_talker_executor_from_config, "create_talker_scheduler"),
    ],
)
def test_engines_decode_async_only_off_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
    create: EngineFactory,
    scheduler_factory: str,
    is_cpu: bool,
) -> None:
    build = MagicMock(side_effect=Built)
    monkeypatch.setattr(stages.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(stages, "checkpoint_uses_hybrid_backbone", lambda path: False)
    monkeypatch.setattr(stages, "build_sglang_server_args", MagicMock())
    monkeypatch.setattr(stages, "validate_generation_batch_policy", MagicMock())
    monkeypatch.setattr(stages, "resolved_view", MagicMock())
    monkeypatch.setattr(stages, "avail_gpu_mem", lambda gpu_id: 0)
    monkeypatch.setattr(stages, scheduler_factory, build)

    with pytest.raises(Built):
        create("unused", server_args_overrides={})

    assert build.call_args.kwargs["enable_async_decode"] is not is_cpu


@pytest.mark.parametrize(
    "create",
    [
        stages.create_sglang_thinker_executor_from_config,
        stages.create_sglang_talker_executor_from_config,
        native_stages.create_thinker_scheduler,
    ],
)
def test_engines_refuse_float32_at_startup(
    monkeypatch: pytest.MonkeyPatch, create: EngineFactory
) -> None:
    monkeypatch.setattr(stages.current_platform, "is_cpu", lambda: True)

    with pytest.raises(ValueError, match="has no float32 path"):
        create("unused", server_args_overrides={"dtype": "float32"})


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
def test_the_speech_detector_leaves_the_duplex_thinker_its_threads(
    monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    threads_at_build: list[int] = []
    detector = MagicMock(side_effect=lambda: torch.set_num_threads(1))

    def build(self: object, model_path: str, **kwargs: object) -> None:
        threads_at_build.append(torch.get_num_threads())

    monkeypatch.setattr(native_stages.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(native_stages, "load_silero_stream", detector)
    monkeypatch.setattr(native_stages.MiniCPMOThinkerEngineBuilder, "build", build)
    threads = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        native_stages.create_thinker_scheduler("unused")
    finally:
        torch.set_num_threads(threads)

    assert threads_at_build == [3]
    assert detector.called is is_cpu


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


def test_a_stream_opens_and_decodes_in_the_vocoder_dtype() -> None:
    vocoder = tiny_token2wav().to(torch.bfloat16)
    vocoder.dtype = torch.bfloat16
    prompt = SpeakerPrompt(
        prompt_tokens=random_token_ids(PROMPT_TOKENS, 1),
        prompt_token_lengths=torch.tensor([PROMPT_TOKENS]),
        speaker_embedding=speaker_embedding(1),
        prompt_mel=prompt_mel(1),
    )
    caches = vocoder.open_stream(prompt)
    assert caches[0]["estimator_attention_cache"].dtype == torch.bfloat16
    chunk = StreamChunk(
        token_ids=random_token_ids(WINDOW_TOKENS, 2)[0].tolist(),
        prompt=prompt,
        caches=caches,
        is_last_chunk=False,
    )
    ((audio, _),) = vocoder.stream_batch([chunk])

    assert audio
