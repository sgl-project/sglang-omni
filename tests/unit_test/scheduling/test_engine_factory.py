# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs

import sglang_omni.platforms as platforms
import sglang_omni.scheduling.engine_factory as engine_factory
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.interface import OmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.scheduling import bootstrap, sglang_backend
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_generation_batch_overrides,
)
from sglang_omni.scheduling.stage_kv_budget import stage_kv_cache_budget
from sglang_omni.utils import cuda_graph_batch_validator
from tests.unit_test.fixtures.accelerator import fake_gcn_arch_name
from tests.unit_test.fixtures.mini_checkpoint import MINI_LLAMA_CONFIG

TEST_MAX_TOTAL_TOKENS = 82000
# note (Xuanfei): override_platform flags under which SGLang picks trtllm_mha, as on a B200.
SM100_PLATFORM: dict[str, bool] = {"is_sm100": True, "is_hopper_with_cuda_12_3": False}


def write_sm100_checkpoint(directory: Path) -> str:
    """The mini checkpoint with 64-wide attention heads: on SM100 SGLang picks trtllm_mha only for the head sizes trtllm-gen has kernels for, as for Qwen3-ASR's 128."""
    config = {**MINI_LLAMA_CONFIG, "num_attention_heads": 2, "num_key_value_heads": 2}
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


def test_legacy_tts_engine_factory_paths_remain_importable() -> None:
    module_names = (
        "sglang_omni.models.moss_tts.stages",
        "sglang_omni.models.moss_tts_local.stages",
        "sglang_omni.models.qwen3_tts.stages",
    )

    for module_name in module_names:
        module = importlib.import_module(module_name)
        assert (
            module.create_tts_engine_executor
            is module.create_sglang_tts_engine_executor
        )


@pytest.mark.parametrize("value", [True, 3.0])
def test_normalize_context_length_rejects_non_integral_values(value: Any) -> None:
    from sglang_omni.scheduling.engine_factory import normalize_context_length

    with pytest.raises(ValueError, match="context length must be a positive integer"):
        normalize_context_length(value, model_name="MOSS-TTS")


@pytest.mark.parametrize("value", [0])
def test_normalize_context_length_rejects_non_positive_values(value: int) -> None:
    from sglang_omni.scheduling.engine_factory import normalize_context_length

    with pytest.raises(ValueError, match="resolved an invalid context length"):
        normalize_context_length(value, model_name="MOSS-TTS")


@pytest.mark.parametrize("value", [1])
def test_normalize_context_length_preserves_integral_values(value: int) -> None:
    from sglang_omni.scheduling.engine_factory import normalize_context_length

    assert normalize_context_length(value, model_name="MOSS-TTS") == value


def test_tts_engine_builder_phase_order_and_override_contract(monkeypatch) -> None:
    from sglang_omni.scheduling import bootstrap, sglang_backend
    from sglang_omni.scheduling.engine_factory import (
        GenerationDefaults,
        TtsEngineBuilder,
    )

    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )
    monkeypatch.setattr(platforms.current_platform, "is_cpu", lambda: False)

    events: list[str] = []
    build_kwargs: dict[str, Any] = {}
    init_graph_calls: list[bool] = []

    class FakeModel:
        pass

    class FakeSGLangRunner:
        def __init__(self, server_args: Any) -> None:
            self.server_args = server_args
            self.model = FakeModel()

        def init_cuda_graphs(self) -> None:
            events.append("init_graphs")
            init_graph_calls.append(True)

    class FakeWorker:
        speculative_worker = None

        def __init__(self, server_args: Any) -> None:
            self.model_runner = FakeSGLangRunner(server_args)
            self.model_config = SimpleNamespace(is_multimodal=False)
            self.enable_prefill_input_embeds = False

    def fake_build_sglang_server_args(
        checkpoint_dir: str,
        *,
        context_length: int,
        **kwargs: Any,
    ) -> Any:
        events.append("build_server_args")
        build_kwargs.update(kwargs)
        return SimpleNamespace(
            checkpoint_dir=checkpoint_dir,
            context_length=context_length,
            cuda_graph_bs=kwargs["cuda_graph_bs"],
            cuda_graph_max_bs=kwargs["cuda_graph_max_bs"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=kwargs["cuda_graph_max_bs"],
                    bs=kwargs["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=kwargs["disable_cuda_graph"],
            enable_torch_compile=kwargs["enable_torch_compile"],
            max_running_requests=kwargs["max_running_requests"],
            mem_fraction_static=kwargs["mem_fraction_static"],
            torch_compile_max_bs=kwargs["torch_compile_max_bs"],
        )

    def fake_create_sglang_infrastructure(
        server_args: Any,
        gpu_id: int,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        events.append("infrastructure")
        assert gpu_id == 2
        before_memory_pool = kwargs.pop("before_memory_pool")
        assert kwargs == {
            "defer_cuda_graph_capture": True,
            "model_arch_override": "TestArch",
        }
        worker = FakeWorker(server_args)
        before_memory_pool(worker)
        return (
            worker,
            "tree_cache",
            "req_pool",
            "kv_pool",
            "model_config",
        )

    def fake_output_processor(**kwargs: Any) -> Any:
        events.append("output_processor")
        assert kwargs == {}
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        sglang_backend,
        "build_sglang_server_args",
        fake_build_sglang_server_args,
    )
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure",
        fake_create_sglang_infrastructure,
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", fake_output_processor)

    class RecordingBuilder(TtsEngineBuilder):
        model_name = "Test TTS"
        context_length = 123
        model_arch_override = "TestArch"

        def resolve_checkpoint(self, model_path: str) -> str:
            events.append("resolve_checkpoint")
            return f"{model_path}-resolved"

        def pre_infra_setup(self, checkpoint_dir: str) -> None:
            events.append("pre_infra_setup")
            assert checkpoint_dir == "model-resolved"

        def resolve_context_length(
            self,
            checkpoint_dir: str,
            *,
            server_args_overrides: dict[str, Any] | None = None,
        ) -> int:
            events.append("resolve_context_length")
            assert checkpoint_dir == "model-resolved"
            assert server_args_overrides == {
                "cuda_graph_max_bs": 8,
                "torch_compile_max_bs": 8,
                "mem_fraction_static": 0.7,
                "max_total_tokens": TEST_MAX_TOTAL_TOKENS,
                "max_running_requests": 2,
                "trust_remote_code": False,
                "model_config_parser": "hf",
                "json_model_override_args": (
                    '{"language_config": {"max_position_embeddings": 4096}}'
                ),
                "decrypted_config_file": "/tmp/override.json",
            }
            return super().resolve_context_length(
                checkpoint_dir,
                server_args_overrides=server_args_overrides,
            )

        def generation_defaults(
            self,
            *,
            dtype: str,
        ) -> GenerationDefaults:
            events.append("generation_defaults")
            assert dtype == "bfloat16"
            return {
                "max_running_requests": 4,
                "cuda_graph_max_bs": 4,
                "torch_compile_max_bs": 4,
                "dtype": dtype,
                "disable_cuda_graph": False,
                "enable_torch_compile": True,
                "mem_fraction_static": 0.5,
            }

        def adjust_overrides(self, overrides: dict[str, Any]) -> None:
            events.append("adjust_overrides")
            assert overrides["mem_fraction_static"] == 0.7

        def customize_server_args(self, server_args: Any) -> None:
            events.append("customize_server_args")
            assert server_args.context_length == 123

        def before_memory_pool(
            self,
            *,
            model_worker: Any,
            checkpoint_dir: str,
            device: str,
            gpu_id: int,
            server_args: Any,
        ) -> None:
            events.append("before_memory_pool")
            assert isinstance(model_worker.model_runner.model, FakeModel)
            assert checkpoint_dir == "model-resolved"
            assert device == "cuda:2"
            assert gpu_id == 2
            assert server_args.disable_cuda_graph is False

        def setup_model(
            self,
            *,
            model_worker: Any,
            checkpoint_dir: str,
            device: str,
            gpu_id: int,
            server_args: Any,
        ) -> None:
            events.append("setup_model")
            assert isinstance(model_worker.model_runner.model, FakeModel)
            assert checkpoint_dir == "model-resolved"
            assert device == "cuda:2"
            assert gpu_id == 2
            assert server_args.disable_cuda_graph is False

        def get_model_buffer_bs(self, model: Any) -> int | None:
            events.append("get_model_buffer_bs")
            assert isinstance(model, FakeModel)
            return 2

        def compile_model(self, model: Any, server_args: Any) -> None:
            events.append("compile_model")
            assert isinstance(model, FakeModel)
            assert server_args.torch_compile_max_bs == 8

        def post_cuda_graph_setup(self, model: Any, server_args: Any) -> None:
            events.append("post_cuda_graph_setup")
            assert isinstance(model, FakeModel)
            assert server_args.disable_cuda_graph is False

        def make_model_runner(self, model_worker: Any, output_proc: Any) -> Any:
            events.append("make_model_runner")
            return SimpleNamespace(model_worker=model_worker, output_proc=output_proc)

        def make_adapters(self, model: Any) -> tuple[Any, Any]:
            events.append("make_adapters")
            assert isinstance(model, FakeModel)
            return "request_builder", "result_adapter"

        def make_scheduler(
            self,
            *,
            model_worker: Any,
            tree_cache: Any,
            req_to_token_pool: Any,
            token_to_kv_pool_allocator: Any,
            server_args: Any,
            model_config: Any,
            model_runner: Any,
            request_builder: Any,
            result_adapter: Any,
        ) -> Any:
            events.append("make_scheduler")
            assert request_builder == "request_builder"
            assert result_adapter == "result_adapter"
            return SimpleNamespace(
                outbox="outbox",
                kwargs={
                    "model_worker": model_worker,
                    "tree_cache": tree_cache,
                    "req_to_token_pool": req_to_token_pool,
                    "token_to_kv_pool_allocator": token_to_kv_pool_allocator,
                    "server_args": server_args,
                    "model_config": model_config,
                    "model_runner": model_runner,
                },
            )

        def post_scheduler_setup(self, scheduler: Any, model_runner: Any) -> None:
            events.append("post_scheduler_setup")
            model_runner.outbox = scheduler.outbox

    scheduler = RecordingBuilder().build(
        "model",
        device="cuda",
        gpu_id=2,
        server_args_overrides={
            "cuda_graph_max_bs": 8,
            "torch_compile_max_bs": 8,
            "mem_fraction_static": 0.7,
            "max_total_tokens": TEST_MAX_TOTAL_TOKENS,
            "max_running_requests": 2,
            "trust_remote_code": False,
            "model_config_parser": "hf",
            "json_model_override_args": (
                '{"language_config": {"max_position_embeddings": 4096}}'
            ),
            "decrypted_config_file": "/tmp/override.json",
        },
    )

    assert events == [
        "resolve_checkpoint",
        "pre_infra_setup",
        "resolve_context_length",
        "generation_defaults",
        "adjust_overrides",
        "build_server_args",
        "customize_server_args",
        "infrastructure",
        "before_memory_pool",
        "setup_model",
        "get_model_buffer_bs",
        "compile_model",
        "init_graphs",
        "post_cuda_graph_setup",
        "output_processor",
        "make_model_runner",
        "make_adapters",
        "make_scheduler",
        "post_scheduler_setup",
    ]
    assert build_kwargs["max_running_requests"] == 2
    assert build_kwargs["device"] == "cuda"
    assert build_kwargs["cuda_graph_max_bs"] == 8
    assert build_kwargs["torch_compile_max_bs"] == 8
    assert build_kwargs["mem_fraction_static"] == 0.7
    assert build_kwargs["max_total_tokens"] == TEST_MAX_TOTAL_TOKENS
    assert build_kwargs["trust_remote_code"] is False
    assert build_kwargs["model_config_parser"] == "hf"
    assert build_kwargs["json_model_override_args"] == (
        '{"language_config": {"max_position_embeddings": 4096}}'
    )
    assert build_kwargs["decrypted_config_file"] == "/tmp/override.json"
    assert init_graph_calls == [True]
    assert scheduler.kwargs["server_args"].disable_cuda_graph is False
    assert scheduler.kwargs["model_runner"].outbox == "outbox"


def build_minimal_tts_builder_harness(monkeypatch):
    """Fakes for exercising build() without CUDA graphs or a real engine."""
    from sglang_omni.scheduling import bootstrap, sglang_backend
    from sglang_omni.scheduling.engine_factory import (
        GenerationDefaults,
        TtsEngineBuilder,
    )
    from sglang_omni.scheduling.stage_kv_budget import consume_stage_kv_cache_bytes

    monkeypatch.setattr(
        platforms.current_platform, "device_type", "cuda", raising=False
    )

    build_kwargs: dict[str, Any] = {}
    consumed: list[int | None] = []

    class FakeModel:
        pass

    class FakeWorker:
        speculative_worker = None

        def __init__(self, server_args: Any) -> None:
            self.model_runner = SimpleNamespace(
                model=FakeModel(), server_args=server_args
            )
            self.model_config = SimpleNamespace(is_multimodal=False)
            self.enable_prefill_input_embeds = False

    def fake_build_sglang_server_args(
        checkpoint_dir: str, *, context_length: int, **kwargs: Any
    ) -> Any:
        build_kwargs.update(kwargs)
        return SimpleNamespace(
            checkpoint_dir=checkpoint_dir,
            context_length=context_length,
            cuda_graph_bs=None,
            cuda_graph_max_bs=None,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(max_bs=None, bs=None),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=True,
            enable_torch_compile=False,
            max_running_requests=kwargs["max_running_requests"],
            mem_fraction_static=kwargs.get("mem_fraction_static"),
            torch_compile_max_bs=None,
        )

    def fake_create_sglang_infrastructure(
        server_args: Any, gpu_id: int, **kwargs: Any
    ) -> tuple[Any, ...]:
        consumed.append(consume_stage_kv_cache_bytes())
        return (
            FakeWorker(server_args),
            "tree_cache",
            "req_pool",
            "kv_pool",
            "model_config",
        )

    monkeypatch.setattr(
        sglang_backend, "build_sglang_server_args", fake_build_sglang_server_args
    )
    monkeypatch.setattr(
        bootstrap, "create_sglang_infrastructure", fake_create_sglang_infrastructure
    )
    monkeypatch.setattr(
        sglang_backend,
        "SGLangOutputProcessor",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    class MinimalBuilder(TtsEngineBuilder):
        model_name = "Test TTS"
        context_length = 123

        def resolve_checkpoint(self, model_path: str) -> str:
            return model_path

        def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
            return {
                "max_running_requests": 4,
                "dtype": dtype,
                "disable_cuda_graph": True,
                "mem_fraction_static": 0.2,
            }

        def setup_model(self, **kwargs: Any) -> None:
            pass

        def make_model_runner(self, model_worker: Any, output_proc: Any) -> Any:
            return SimpleNamespace(model_worker=model_worker)

        def make_adapters(self, model: Any) -> tuple[Any, Any]:
            return "request_builder", "result_adapter"

        def make_scheduler(self, **kwargs: Any) -> Any:
            return SimpleNamespace(outbox="outbox")

    return MinimalBuilder, build_kwargs, consumed


def test_byte_budget_clears_builder_default_mem_fraction(monkeypatch, caplog) -> None:
    """A KV-tuned builder default (e.g. dots 0.20) must not shape ServerArgs when
    the byte budget owns KV sizing, or post-capture headroom inherits it."""
    import logging

    from sglang_omni.scheduling import engine_factory
    from sglang_omni.scheduling.stage_kv_budget import stage_kv_cache_budget

    MinimalBuilder, build_kwargs, consumed = build_minimal_tts_builder_harness(
        monkeypatch
    )

    with caplog.at_level(logging.INFO, logger=engine_factory.logger.name):
        with stage_kv_cache_budget("tts_engine", 2 * 1024**3):
            MinimalBuilder().build("model", device="cuda", gpu_id=0)

    assert "mem_fraction_static" not in build_kwargs
    assert consumed == [2 * 1024**3]
    assert "clearing builder default mem_fraction_static=0.2" in caplog.text


def test_without_byte_budget_builder_default_mem_fraction_is_kept(
    monkeypatch,
) -> None:
    MinimalBuilder, build_kwargs, consumed = build_minimal_tts_builder_harness(
        monkeypatch
    )

    MinimalBuilder().build("model", device="cuda", gpu_id=0)

    assert build_kwargs["mem_fraction_static"] == 0.2
    assert consumed == [None]


def test_asr_engine_builder_phase_order_and_failure_cleanup(monkeypatch) -> None:
    from sglang_omni.scheduling import bootstrap, engine_factory, sglang_backend
    from sglang_omni.scheduling.engine_factory import (
        AsrEngineBuilder,
        GenerationDefaults,
    )

    events: list[str] = []

    class FakeModel:
        pass

    class FakeSGLangRunner:
        def __init__(self) -> None:
            self.model = FakeModel()

        def init_cuda_graphs(self) -> None:
            events.append("init_cuda_graphs")

    model_worker = SimpleNamespace(
        speculative_worker=None,
        model_runner=FakeSGLangRunner(),
        model_config=SimpleNamespace(is_multimodal=False),
        enable_prefill_input_embeds=False,
    )

    def fake_server_args(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        events.append("server_args")
        return SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend="disabled")
            ),
            _cuda_graph_config_locked=set(),
        )

    def fake_validate(**kwargs: Any) -> None:
        assert kwargs["model_name"] == "Test ASR"
        events.append("validate")

    def fake_infrastructure(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        del args, kwargs
        events.append("infrastructure")
        return True, (
            model_worker,
            "tree_cache",
            "req_pool",
            "kv_pool",
            "model_config",
        )

    def fake_output_processor(**kwargs: Any) -> Any:
        assert kwargs == {}
        events.append("output_processor")
        return object()

    monkeypatch.setattr(sglang_backend, "build_sglang_server_args", fake_server_args)
    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        fake_infrastructure,
    )
    monkeypatch.setattr(sglang_backend, "SGLangOutputProcessor", fake_output_processor)
    monkeypatch.setattr(
        engine_factory, "validate_generation_batch_policy", fake_validate
    )

    class RecordingBuilder(AsrEngineBuilder):
        model_name = "Test ASR"
        context_length = 256

        def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
            events.append("generation_defaults")
            return {"max_running_requests": 4, "dtype": dtype}

        def setup_model(self, **kwargs: Any) -> None:
            del kwargs
            events.append("setup_model")

        def compile_model(self, model: Any, server_args: Any) -> None:
            del model, server_args
            events.append("compile_model")

        def post_cuda_graph_setup(self, model: Any, server_args: Any) -> None:
            del model, server_args
            events.append("post_cuda_graph_setup")

        def setup_model_resources(
            self,
            model: Any,
            server_args: Any,
            *,
            generation_cuda_graph_enabled: bool,
        ) -> None:
            del model, server_args
            assert generation_cuda_graph_enabled is True
            events.append("setup_model_resources")

        def setup_runtime_resources(self, model: Any, server_args: Any) -> None:
            del model, server_args
            events.append("setup_runtime_resources")

        def make_adapters(self, model: Any) -> tuple[Any, Any]:
            del model
            events.append("make_adapters")
            return "request_builder", "result_adapter"

        def make_model_runner(self, model_worker: Any, output_proc: Any) -> Any:
            del model_worker, output_proc
            events.append("make_model_runner")
            return "model_runner"

        def extra_scheduler_kwargs(self) -> dict[str, Any]:
            events.append("extra_scheduler_kwargs")
            return {"stream_output_builder": "stream_builder"}

        def make_scheduler(self, **kwargs: Any) -> Any:
            assert kwargs["extra_scheduler_kwargs"] == {
                "stream_output_builder": "stream_builder"
            }
            events.append("make_scheduler")
            raise RuntimeError("scheduler failed")

        def cleanup_build_failure(self) -> None:
            events.append("cleanup_build_failure")

    with pytest.raises(RuntimeError, match="scheduler failed"):
        RecordingBuilder().build("repo/id")

    assert events == [
        "generation_defaults",
        "server_args",
        "validate",
        "infrastructure",
        "setup_model",
        "compile_model",
        "init_cuda_graphs",
        "post_cuda_graph_setup",
        "setup_model_resources",
        "output_processor",
        "setup_runtime_resources",
        "make_adapters",
        "extra_scheduler_kwargs",
        "make_model_runner",
        "make_scheduler",
        "cleanup_build_failure",
    ]


def test_tts_engine_builder_base_scheduler_preserves_abort_with_extra_kwargs(
    monkeypatch,
) -> None:
    from sglang_omni.scheduling import omni_scheduler
    from sglang_omni.scheduling.engine_factory import TtsEngineBuilder

    captured_kwargs: dict[str, Any] = {}

    class FakeScheduler:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(omni_scheduler, "OmniScheduler", FakeScheduler)

    def abort_callback(request_id: str) -> None:
        del request_id

    def shutdown_callback() -> None:
        pass

    class SchedulerKwargsBuilder(TtsEngineBuilder):
        model_name = "Test TTS"
        context_length = 123

        def resolve_checkpoint(self, model_path: str) -> str:
            return model_path

        def generation_defaults(
            self,
            *,
            dtype: str,
        ) -> dict[str, object]:
            del dtype
            return {}

        def setup_model(
            self,
            *,
            model_worker: Any,
            checkpoint_dir: str,
            device: str,
            gpu_id: int,
            server_args: Any,
        ) -> None:
            del model_worker, checkpoint_dir, device, gpu_id, server_args

        def make_model_runner(self, model_worker: Any, output_proc: Any) -> Any:
            del output_proc
            return model_worker

        def make_adapters(self, model: Any) -> tuple[Any, Any]:
            del model
            return object(), object()

        def make_abort_callback(self) -> Any | None:
            return abort_callback

        def extra_scheduler_callbacks(self) -> dict[str, Callable[[], None]]:
            return {"shutdown_callback": shutdown_callback}

        def extra_scheduler_kwargs(self) -> dict[str, Any]:
            return {
                "enable_async_decode": True,
                "async_decode_min_batch_size": 3,
            }

    scheduler = SchedulerKwargsBuilder().make_scheduler(
        model_worker="worker",
        tree_cache="tree_cache",
        req_to_token_pool="req_pool",
        token_to_kv_pool_allocator="kv_pool",
        server_args="server_args",
        model_config="model_config",
        model_runner="runner",
        request_builder="request_builder",
        result_adapter="result_adapter",
    )

    assert isinstance(scheduler, FakeScheduler)
    assert captured_kwargs["abort_callback"] is abort_callback
    assert captured_kwargs["shutdown_callback"] is shutdown_callback
    assert captured_kwargs["enable_async_decode"] is True
    assert captured_kwargs["async_decode_min_batch_size"] == 3
    assert captured_kwargs["tp_worker"] == "worker"
    assert captured_kwargs["request_builder"] == "request_builder"
    assert captured_kwargs["result_adapter"] == "result_adapter"


def test_builder_forwards_placement_fraction_to_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.scheduling import bootstrap

    MinimalBuilder, _, _ = build_minimal_tts_builder_harness(monkeypatch)
    with patch.object(
        bootstrap,
        "create_sglang_infrastructure_defer_cuda_graph",
        wraps=bootstrap.create_sglang_infrastructure_defer_cuda_graph,
    ) as create_infrastructure:
        MinimalBuilder().build(
            "model", device="cuda", gpu_id=0, total_gpu_memory_fraction=0.52
        )

    assert create_infrastructure.call_args.kwargs["total_gpu_memory_fraction"] == 0.52


class AttentionDefaultsTestBuilder(engine_factory.AsrEngineBuilder[object]):
    model_name = "Test ASR"
    context_length = 4096

    def generation_defaults(self, *, dtype: str) -> engine_factory.GenerationDefaults:
        defaults: engine_factory.GenerationDefaults = {
            "max_running_requests": 16,
            "dtype": dtype,
        }
        self.apply_platform_attention_defaults(defaults)
        return defaults

    def make_adapters(self, model: object) -> tuple[None, None]:
        return None, None


@pytest.mark.parametrize(
    (
        "platform_type",
        "gcn_arch_name",
        "expected_backend",
        "expected_mm_backend",
        "expected_lean",
    ),
    [
        (ROCMOmniPlatform, "gfx1100", "triton", "triton_attn", False),
        (CUDAOmniPlatform, "gfx1100", None, None, None),
    ],
)
def test_apply_platform_attention_defaults_by_platform_and_arch(
    monkeypatch: pytest.MonkeyPatch,
    platform_type: type[OmniPlatform],
    gcn_arch_name: str,
    expected_backend: str | None,
    expected_mm_backend: str | None,
    expected_lean: bool | None,
) -> None:
    """Shared engine builder delegates GPU attention defaults to the active platform and lets explicit overrides win."""
    monkeypatch.setattr(platforms, "current_platform", platform_type())
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, gcn_arch_name)
    builder = AttentionDefaultsTestBuilder()
    builder.gpu_id = 1

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )
    explicit_overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16"),
        server_args_overrides={
            "attention_backend": "aiter",
            "mm_attention_backend": "aiter_attn",
            "enable_lean_attention": True,
        },
    )

    assert overrides.get("attention_backend") == expected_backend
    assert overrides.get("mm_attention_backend") == expected_mm_backend
    assert overrides.get("enable_lean_attention") == expected_lean
    assert explicit_overrides["attention_backend"] == "aiter"
    assert explicit_overrides["mm_attention_backend"] == "aiter_attn"
    assert explicit_overrides["enable_lean_attention"] is True
    assert queried_gpu_ids == ([1, 1] if platform_type is ROCMOmniPlatform else [])


def test_apply_platform_attention_defaults_skips_cpu_stage_without_probing_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage placed on cpu on a consumer RDNA host must keep the CPU attention default without querying GPU properties."""
    monkeypatch.setattr(platforms, "current_platform", ROCMOmniPlatform())
    queried_gpu_ids = fake_gcn_arch_name(monkeypatch, "gfx1100")
    builder = AttentionDefaultsTestBuilder()
    builder.device = "cpu"
    builder.gpu_id = 0

    overrides = build_generation_batch_overrides(
        **builder.generation_defaults(dtype="bfloat16")
    )

    assert overrides.get("attention_backend") is None
    assert overrides.get("mm_attention_backend") is None
    assert overrides.get("enable_lean_attention") is None
    assert queried_gpu_ids == []


class ModelWorkerReached(Exception):
    def __init__(self, server_args: Any) -> None:
        from sglang.srt.arg_groups.overrides import resolution_result

        super().__init__("model worker reached")
        self.disable_overlap_schedule = resolution_result(
            server_args, "disable_overlap_schedule"
        )


@pytest.mark.parametrize(
    ("decodes_draft_synchronously", "enable_async_decode", "overlaps"),
    [(True, True, False), (False, True, True), (True, False, False)],
)
def test_a_draft_stage_decodes_synchronously_where_the_platform_has_no_speculative_overlap(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    decodes_draft_synchronously: bool,
    enable_async_decode: bool,
    overlaps: bool,
) -> None:
    """The draft worker is built for overlap or for the synchronous verify loop, so the platform's choice reaches its server args before the worker is built."""
    from sglang.srt.server_args import ServerArgs

    import sglang_omni.model_runner.model_worker as model_worker_module
    from sglang_omni.scheduling import bootstrap

    def reach_model_worker(*, server_args: Any, **kwargs: Any) -> None:
        raise ModelWorkerReached(server_args)

    monkeypatch.setattr(
        bootstrap.current_platform,
        "decodes_draft_synchronously",
        lambda: decodes_draft_synchronously,
    )
    monkeypatch.setattr(
        bootstrap,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda namespace: False),
    )
    monkeypatch.setattr(model_worker_module, "ModelWorker", reach_model_worker)
    server_args = ServerArgs(
        model_path="dummy",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
    )

    with (
        caplog.at_level("INFO", logger=bootstrap.__name__),
        pytest.raises(ModelWorkerReached) as reached,
    ):
        bootstrap.create_sglang_infrastructure(
            server_args,
            0,
            supports_speculative_decoding=True,
            enable_async_decode=enable_async_decode,
        )

    assert reached.value.disable_overlap_schedule is not overlaps
    assert ("decodes its draft synchronously" in caplog.text) is (
        enable_async_decode and not overlaps
    )


def build_full_prefill_builder(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sm_versions: frozenset[int] | None,
    sm_version: int | None,
    is_cuda: bool = True,
    supports_breakable: bool = False,
) -> tuple[type[TtsEngineBuilder], list[ServerArgs]]:
    """A model that defaults to the full prefill graph, built with real SGLang argument parsing on a visible GPU that reports sm_version.

    By default the model has not adopted the breakable graph, and sm_versions None keeps the inherited opt-in. Graph capture and attestation, which need a real model runner, are skipped. The list collects the server args of every build that reaches model setup.
    """
    real_build_sglang_server_args = sglang_backend.build_sglang_server_args
    MinimalBuilder, _, _ = build_minimal_tts_builder_harness(monkeypatch)
    monkeypatch.setattr(
        sglang_backend, "build_sglang_server_args", real_build_sglang_server_args
    )
    monkeypatch.setattr(
        engine_factory, "get_visible_gpu_sm_version", lambda gpu_id: sm_version
    )
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(bootstrap, "init_sglang_cuda_graphs", lambda model_worker: None)
    monkeypatch.setattr(
        cuda_graph_batch_validator,
        "attest_prefill_cuda_graphs",
        lambda model_runner, *, operator_selected: None,
    )
    server_args_by_build: list[ServerArgs] = []

    class FullPrefillBuilder(MinimalBuilder):
        context_length = 1024
        supports_full_prefill_cuda_graph = True
        supports_breakable_prefill_cuda_graph = supports_breakable

        def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
            return {
                "max_running_requests": 4,
                "dtype": dtype,
                "cuda_graph_backend_prefill": CudaGraphBackend.FULL,
                "mem_fraction_static": 0.2,
            }

        def validate_after_model_setup(
            self, model: torch.nn.Module, server_args: ServerArgs
        ) -> None:
            super().validate_after_model_setup(model, server_args)
            server_args_by_build.append(server_args)

    if sm_versions is not None:
        FullPrefillBuilder.full_prefill_substitute_sm_versions = sm_versions
    else:
        pass
    return FullPrefillBuilder, server_args_by_build


@pytest.mark.parametrize(
    ("engine_overrides", "expected"),
    [
        ({}, ("flashinfer", "trtllm_mha", CudaGraphBackend.FULL)),
        (
            {"disable_cuda_graph": True},
            ("trtllm_mha", "trtllm_mha", CudaGraphBackend.DISABLED),
        ),
        (
            {"cuda_graph_config": {"prefill": {"backend": "disabled"}}},
            ("trtllm_mha", "trtllm_mha", CudaGraphBackend.DISABLED),
        ),
    ],
    ids=[
        "default",
        "disabled_graph",
        "nested_disabled_graph",
    ],
)
def test_the_substitute_keeps_the_full_prefill_graph_on_a_listed_sm_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    engine_overrides: dict[str, object],
    expected: tuple[str, str, CudaGraphBackend],
) -> None:
    """On a listed SM version the substitute keeps the full graph where the fallback would prefill this model eagerly; default turns red if SGLang stops picking trtllm_mha on SM100 (issue 4269)."""
    FullPrefillBuilder, server_args_by_build = build_full_prefill_builder(
        monkeypatch, sm_versions=frozenset({100}), sm_version=100
    )

    with override_platform(**SM100_PLATFORM):
        FullPrefillBuilder().build(
            write_sm100_checkpoint(tmp_path),
            device="cuda",
            gpu_id=0,
            server_args_overrides=engine_overrides,
        )

    (server_args,) = server_args_by_build
    cfg = resolved_view(server_args)
    assert (
        *attention_backends_of(cfg),
        cfg.cuda_graph_config.prefill.backend,
    ) == expected


@pytest.mark.parametrize(
    ("sm_versions", "sm_version", "is_cuda", "engine_overrides", "kv_cache_bytes"),
    [
        (None, 100, True, {}, None),
        (frozenset({100}), 90, True, {}, None),
        (frozenset({100}), 103, True, {}, None),
        (frozenset({100}), None, True, {}, None),
        (frozenset({100}), 100, False, {}, None),
        (frozenset({100}), 100, True, {"attention_backend": "trtllm_mha"}, None),
        (
            frozenset({100}),
            100,
            True,
            {"prefill_attention_backend": "trtllm_mha"},
            None,
        ),
        (
            frozenset({100}),
            100,
            True,
            {"decode_attention_backend": "trtllm_mha"},
            None,
        ),
        (frozenset({100}), 100, True, {"kv_cache_dtype": "fp8_e4m3"}, None),
        (frozenset({100}), 100, True, {"max_total_tokens": 16384}, None),
        (frozenset({100}), 100, True, {"mem_fraction_static": 0.5}, None),
        (frozenset({100}), 100, True, {}, 2 * 1024**3),
    ],
    ids=[
        "not_opted_in",
        "sm90",
        "sm103",
        "unknown_sm",
        "not_cuda",
        "explicit_attention_backend",
        "explicit_prefill_backend",
        "explicit_decode_backend",
        "quantized_kv",
        "explicit_token_budget",
        "explicit_memory_fraction",
        "explicit_kv_bytes",
    ],
)
def test_without_the_substitute_the_fallback_prefills_eagerly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sm_versions: frozenset[int] | None,
    sm_version: int | None,
    is_cuda: bool,
    engine_overrides: dict[str, object],
    kv_cache_bytes: int | None,
) -> None:
    """Outside the measured case the prefill attention backend stays as resolved, and the fallback prefills this model eagerly."""
    FullPrefillBuilder, server_args_by_build = build_full_prefill_builder(
        monkeypatch, sm_versions=sm_versions, sm_version=sm_version, is_cuda=is_cuda
    )
    kv_budget = (
        contextlib.nullcontext()
        if kv_cache_bytes is None
        else stage_kv_cache_budget("tts_engine", kv_cache_bytes)
    )

    with override_platform(**SM100_PLATFORM), kv_budget:
        FullPrefillBuilder().build(
            write_sm100_checkpoint(tmp_path),
            device="cuda",
            gpu_id=0,
            server_args_overrides=engine_overrides,
        )

    (server_args,) = server_args_by_build
    cfg = resolved_view(server_args)
    assert (
        *attention_backends_of(cfg),
        cfg.cuda_graph_config.prefill.backend,
    ) == ("trtllm_mha", "trtllm_mha", CudaGraphBackend.DISABLED)


@pytest.mark.parametrize(
    ("sm_version", "engine_overrides", "expected"),
    [
        (100, {}, ("flashinfer", "trtllm_mha", CudaGraphBackend.FULL)),
        (103, {}, ("trtllm_mha", "trtllm_mha", CudaGraphBackend.BREAKABLE)),
        (
            100,
            {"max_total_tokens": 16384, "mem_fraction_static": 0.5},
            ("trtllm_mha", "trtllm_mha", CudaGraphBackend.BREAKABLE),
        ),
    ],
    ids=["listed_sm", "sm103", "explicit_memory_sizing"],
)
def test_a_model_with_the_breakable_graph_gets_the_substitute_or_falls_back_to_breakable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sm_version: int,
    engine_overrides: dict[str, object],
    expected: tuple[str, str, CudaGraphBackend],
) -> None:
    """A model that has adopted the breakable graph, as Qwen3-ASR has, gets the substitute on a listed SM version and falls back to the breakable graph wherever the substitute does not apply."""
    FullPrefillBuilder, server_args_by_build = build_full_prefill_builder(
        monkeypatch,
        sm_versions=frozenset({100}),
        sm_version=sm_version,
        supports_breakable=True,
    )

    with override_platform(**SM100_PLATFORM):
        FullPrefillBuilder().build(
            write_sm100_checkpoint(tmp_path),
            device="cuda",
            gpu_id=0,
            server_args_overrides=engine_overrides,
        )

    (server_args,) = server_args_by_build
    cfg = resolved_view(server_args)
    assert (
        *attention_backends_of(cfg),
        cfg.cuda_graph_config.prefill.backend,
    ) == expected
