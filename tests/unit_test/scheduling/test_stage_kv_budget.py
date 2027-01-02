# SPDX-License-Identifier: Apache-2.0
"""The ambient KV byte budget scope and its stage-worker wiring.

The budget must reach the engine bootstrap without touching model factory
signatures, and a declared budget that no engine consumes must fail startup
instead of being silently dropped.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import sglang_omni.model_runner.model_worker as model_worker_mod
import sglang_omni.pipeline.stage_workers as stage_workers_mod
import sglang_omni.scheduling.bootstrap as bootstrap_mod
import sglang_omni.scheduling.sglang_backend as sglang_backend_mod
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, construct_scheduler
from sglang_omni.scheduling.stage_kv_budget import (
    StageFractionBudget,
    consume_stage_kv_cache_bytes,
    current_stage_fraction_budget,
    peek_stage_kv_cache_bytes,
    resolve_stage_fraction_budget,
    stage_gpu_memory_fraction_budget,
    stage_kv_cache_budget,
)
from tests.unit_test.fixtures.pipeline_fakes import fake_factory_path

LOG = logging.getLogger(__name__)


def test_scope_delivers_budget_once_consumed() -> None:
    with stage_kv_cache_budget("thinker", 2 * 1024**3):
        assert peek_stage_kv_cache_bytes() == 2 * 1024**3
        assert consume_stage_kv_cache_bytes() == 2 * 1024**3
    assert consume_stage_kv_cache_bytes() is None


def test_second_consume_in_one_scope_raises() -> None:
    """Two engines each taking the full stage budget would silently commit
    twice the declared bytes."""
    with stage_kv_cache_budget("thinker", 2 * 1024**3):
        assert consume_stage_kv_cache_bytes() == 2 * 1024**3
        with pytest.raises(RuntimeError, match="second SGLang engine"):
            consume_stage_kv_cache_bytes()
    assert peek_stage_kv_cache_bytes() is None


def test_unconsumed_scope_raises_on_exit() -> None:
    with pytest.raises(RuntimeError, match="'vocoder'.*did not build"):
        with stage_kv_cache_budget("vocoder", 1024**3):
            pass
    assert peek_stage_kv_cache_bytes() is None


def test_peek_does_not_count_as_consumption() -> None:
    with pytest.raises(RuntimeError, match="did not build"):
        with stage_kv_cache_budget("thinker", 1024**3):
            peek_stage_kv_cache_bytes()


def test_factory_exception_is_not_masked_by_consumption_check() -> None:
    with pytest.raises(ValueError, match="factory boom"):
        with stage_kv_cache_budget("thinker", 1024**3):
            raise ValueError("factory boom")
    assert peek_stage_kv_cache_bytes() is None


def test_nested_scopes_are_rejected() -> None:
    with pytest.raises(RuntimeError, match="cannot nest"):
        with stage_kv_cache_budget("thinker", 1024**3):
            with stage_kv_cache_budget("talker_ar", 1024**3):
                pass


def make_spec(
    factory_name: str, kv_cache_bytes: int | None = None
) -> StageLaunchConfig:
    return StageLaunchConfig(
        stage_name="thinker",
        factory=fake_factory_path(factory_name),
        kv_cache_bytes=kv_cache_bytes,
    )


def test_construct_scheduler_scopes_budget_around_factory() -> None:
    spec = make_spec(
        "make_scheduler_consuming_kv_budget",
        kv_cache_bytes=3 * 1024**3,
    )

    scheduler = construct_scheduler(spec, None, LOG)

    assert scheduler.consumed_kv_cache_bytes == 3 * 1024**3
    assert "kv_cache_bytes" not in scheduler.factory_kwargs


def test_construct_scheduler_fails_when_budget_is_not_consumed() -> None:
    spec = make_spec("make_scheduler", kv_cache_bytes=3 * 1024**3)

    with pytest.raises(RuntimeError, match="'thinker'.*did not build"):
        construct_scheduler(spec, None, LOG)


def test_construct_scheduler_without_budget_opens_no_scope() -> None:
    spec = make_spec("make_scheduler_consuming_kv_budget")

    scheduler = construct_scheduler(spec, None, LOG)

    assert scheduler.consumed_kv_cache_bytes is None
    assert construct_scheduler(make_spec("make_scheduler"), None, LOG) is not None


def test_total_reserve_cap_accumulates_across_colocated_stages(monkeypatch):
    from types import SimpleNamespace

    import sglang_omni.pipeline.stage_workers as stage_workers

    calls: list[tuple[float, int]] = []
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda device: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda fraction, device: calls.append(
            (round(fraction, 4), device)
        ),
    )
    monkeypatch.setattr(stage_workers, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(stage_workers, "_process_reserve_bytes", {})

    first = StageLaunchConfig(stage_name="a", total_reserve_bytes=30)
    second = StageLaunchConfig(stage_name="b", total_reserve_bytes=50)
    stage_workers.apply_total_reserve_cap(first, 0, LOG)
    stage_workers.apply_total_reserve_cap(second, 0, LOG)

    assert calls == [(0.3, 0), (0.8, 0)]


def test_total_reserve_cap_respects_opt_out_and_absence(monkeypatch):
    from types import SimpleNamespace

    import sglang_omni.pipeline.stage_workers as stage_workers

    calls: list[tuple[float, int]] = []
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda device: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda fraction, device: calls.append(
            (fraction, device)
        ),
    )
    monkeypatch.setattr(stage_workers, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(stage_workers, "_process_reserve_bytes", {})

    opted_out = StageLaunchConfig(
        stage_name="a", total_reserve_bytes=30, enforce_total_reserve=False
    )
    undeclared = StageLaunchConfig(stage_name="b")
    stage_workers.apply_total_reserve_cap(opted_out, 0, LOG)
    stage_workers.apply_total_reserve_cap(undeclared, 0, LOG)

    assert calls == []


def test_fraction_scope_delivers_stage_and_process_fractions_and_clears() -> None:
    with stage_gpu_memory_fraction_budget(
        "tts_engine", stage_fraction=0.30, process_fraction=0.45
    ) as scoped:
        assert current_stage_fraction_budget() == StageFractionBudget(
            stage_name="tts_engine",
            stage_fraction=0.30,
            process_fraction=0.45,
        )
        assert scoped.effective_stage_fraction() == 0.30
        assert scoped.effective_process_fraction() == 0.45
        assert resolve_stage_fraction_budget() == (0.30, 0.45)

    assert current_stage_fraction_budget() is None


def test_fraction_scope_rejects_nesting_and_invalid_values() -> None:
    with pytest.raises(RuntimeError, match="cannot nest"):
        with stage_gpu_memory_fraction_budget("a", stage_fraction=0.30):
            with stage_gpu_memory_fraction_budget("b", stage_fraction=0.20):
                pass
    with pytest.raises(ValueError, match="requires stage_fraction or process_fraction"):
        with stage_gpu_memory_fraction_budget("a"):
            pass
    with pytest.raises(ValueError, match="must be in"):
        with stage_gpu_memory_fraction_budget("a", stage_fraction=0.0):
            pass
    with pytest.raises(ValueError, match="must be in"):
        with stage_gpu_memory_fraction_budget("a", process_fraction=1.2):
            pass


def test_resolve_stage_fraction_budget_preserves_model_overrides_and_opt_outs() -> None:
    with stage_gpu_memory_fraction_budget(
        "thinker", stage_fraction=0.50, process_fraction=0.65
    ):
        omitted = resolve_stage_fraction_budget()
        matching_stage = resolve_stage_fraction_budget(stage_fraction=0.50)
        reduced_override = resolve_stage_fraction_budget(stage_fraction=0.45)
        explicit_opt_out = resolve_stage_fraction_budget(stage_fraction=None)
        both_explicit = resolve_stage_fraction_budget(
            stage_fraction=0.40, process_fraction=0.55
        )

    assert omitted == (0.50, 0.65), "omitted args inherit active fraction scope"
    assert matching_stage == (
        0.50,
        0.65,
    ), "forwarding unchanged stage fraction inherits cumulative process fraction"
    assert reduced_override == (
        0.45,
        None,
    ), "model-specific reduced stage fraction is not overridden by raw process fraction"
    assert explicit_opt_out == (
        None,
        None,
    ), "explicit None preserves model-specific fallback to upstream profiling"
    assert both_explicit == (
        0.40,
        0.55,
    ), "explicit stage and process fractions override the ambient scope"


def test_construct_scheduler_scopes_fraction_budget_only_for_opted_in_factories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[StageFractionBudget | None] = []

    def opted_in_factory() -> object:
        observed.append(current_stage_fraction_budget())
        return object()

    opted_in_factory.supports_process_scoped_gpu_memory_fraction = True

    def plain_factory() -> object:
        observed.append(current_stage_fraction_budget())
        return object()

    factories = {"opted_in": opted_in_factory, "plain": plain_factory}
    monkeypatch.setattr(
        stage_workers_mod, "import_string", lambda path: factories[path]
    )

    opted_in_spec = StageLaunchConfig(
        stage_name="tts_engine",
        factory="opted_in",
        factory_arg_defaults={
            "total_gpu_memory_fraction": 0.30,
            "process_total_gpu_memory_fraction": 0.45,
        },
    )
    plain_spec = StageLaunchConfig(
        stage_name="higgs_engine",
        factory="plain",
        factory_arg_defaults={"total_gpu_memory_fraction": 0.85},
    )

    construct_scheduler(opted_in_spec, None, LOG)
    construct_scheduler(plain_spec, None, LOG)

    assert observed[0] == StageFractionBudget(
        stage_name="tts_engine",
        stage_fraction=0.30,
        process_fraction=0.45,
    ), "opted-in factory receives scoped stage and process fractions without extra kwargs"
    assert (
        observed[1] is None
    ), "non-opted-in factory keeps existing behavior with no ambient fraction scope"


def test_create_sglang_infrastructure_consumes_scoped_fraction_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_configs: list[model_worker_mod.ModelWorkerConfig] = []

    class RecordingModelWorker:
        def __init__(
            self,
            *,
            config: model_worker_mod.ModelWorkerConfig,
            server_args: object,
            gpu_id: int,
            tp_rank: int,
        ) -> None:
            captured_configs.append(config)
            self.device = "cpu"
            self.speculative_worker = None
            self.model_config = SimpleNamespace()
            self.model_runner = SimpleNamespace(
                model_config=self.model_config,
                sliding_window_size=None,
                alloc_memory_pool=lambda: None,
                init_attention_backends=lambda: None,
                init_cuda_graphs=lambda: None,
                get_max_running_requests=lambda: 1,
            )
            self.enable_prefill_input_embeds = False

        def get_memory_pool(self) -> tuple[object, object]:
            return object(), object()

    fake_server_args = SimpleNamespace(
        model_path="dummy",
        attention_backend="torch_native",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        sampling_backend="pytorch",
        speculative_algorithm=None,
    )
    monkeypatch.setattr(model_worker_mod, "ModelWorker", RecordingModelWorker)
    monkeypatch.setattr(
        sglang_backend_mod, "create_tree_cache", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        bootstrap_mod,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda name: False),
    )
    monkeypatch.setattr(
        bootstrap_mod,
        "get_schedule",
        lambda: SimpleNamespace(page_size=1),
    )
    monkeypatch.setattr(bootstrap_mod, "resolved_view", lambda server_args: server_args)
    monkeypatch.setattr(
        bootstrap_mod,
        "describe_sglang_runtime_configuration",
        lambda server_args, gpu_id: "fake",
    )

    with stage_gpu_memory_fraction_budget(
        "tts_engine", stage_fraction=0.30, process_fraction=0.45
    ):
        bootstrap_mod.create_sglang_infrastructure(
            fake_server_args, gpu_id=0, defer_cuda_graph_capture=True
        )
        bootstrap_mod.create_sglang_infrastructure(
            fake_server_args,
            gpu_id=0,
            total_gpu_memory_fraction=None,
            defer_cuda_graph_capture=True,
        )

    assert (
        captured_configs[0].total_gpu_memory_fraction == 0.30
        and captured_configs[0].process_total_gpu_memory_fraction == 0.45
    ), "omitted kwargs inherit both stage and process fractions from ambient scope"
    assert (
        captured_configs[1].total_gpu_memory_fraction is None
        and captured_configs[1].process_total_gpu_memory_fraction is None
    ), "explicit None preserves model-specific fallback opt-out"
