# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_schedule

import sglang_omni.model_runner.sglang_model_runner as runner_mod
import sglang_omni.models.qwen3_omni.bootstrap as qwen_bootstrap
import sglang_omni.models.qwen3_omni.stages as qwen_stages
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.qwen3_omni.config import (
    TALKER_MAX_RUNNING_REQUESTS,
    Qwen3OmniPipelineConfig,
)
from sglang_omni.platforms import current_platform


def thinker_sampling_backend() -> str:
    return "flashinfer" if current_platform.is_cuda() else "pytorch"


@pytest.fixture(autouse=True)
def schedule_bag(monkeypatch):
    monkeypatch.setattr(
        runner_mod, "get_schedule", lambda: SimpleNamespace(mem_fraction_static=0.9)
    )


@pytest.fixture(autouse=True)
def default_settings() -> Iterator[None]:
    with get_context().override_server_args():
        yield


PUBLISHED: list = []


@pytest.fixture(autouse=True)
def restore_published_context():
    yield
    while PUBLISHED:
        PUBLISHED.pop().restore()


def publish_for(server_args) -> object:
    """Stand in for the scheduler construction, which publishes the record."""
    published = get_context().override_server_args(
        mem_fraction_static=resolved_view(server_args).mem_fraction_static
    )
    published.install()
    PUBLISHED.append(published)
    return object()


def make_configurator(
    *, total_gpu_memory_fraction: float | None, kv_cache_bytes: int | None = None
):
    """Build the profiling surface without upstream's full field set.

    _OmniKVCacheConfigurator is a slots dataclass with ~25 required fields,
    so populate only the attributes _profile_available_bytes reads.
    """
    configurator = runner_mod.OmniKVCacheConfigurator.__new__(
        runner_mod.OmniKVCacheConfigurator
    )
    configurator.gpu_id = 0
    configurator.device = "cuda"
    configurator.total_gpu_memory_fraction = total_gpu_memory_fraction
    configurator.kv_cache_bytes = kv_cache_bytes
    configurator.mambaish_config = None
    configurator.is_draft_worker = False
    configurator.native_budget_cap_bytes = None
    return configurator


def test_kv_cache_bytes_budget_wins_over_stage_fraction(monkeypatch) -> None:
    configurator = make_configurator(
        total_gpu_memory_fraction=0.4, kv_cache_bytes=2 * 1024**3
    )
    monkeypatch.setattr(
        runner_mod, "free_gpu_memory_bytes", lambda device, gpu_id: 50 * 1024**3
    )

    assert (
        configurator._profile_available_bytes(0) == 2 * 1024**3
    )  # noqa: leading-underscore  # production name


def test_a_draft_kv_ring_comes_out_of_the_stage_kv_budget(monkeypatch) -> None:
    """A stage with a draft KV ring sizes its target pool to the whole budget and allocates the ring on top of it."""
    monkeypatch.setattr(
        runner_mod, "free_gpu_memory_bytes", lambda device, gpu_id: 50 * 1024**3
    )
    monkeypatch.setattr(
        runner_mod, "get_process_gpu_memory_bytes", lambda gpu_id: 30 * 1024**3
    )
    monkeypatch.setattr(
        runner_mod,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=100 * 1024**3),
    )
    monkeypatch.setattr(
        KVCacheConfigurator,
        "_dflash_draft_kv_ring_bytes",
        lambda self: 1024**3,
    )
    declared = make_configurator(
        total_gpu_memory_fraction=None, kv_cache_bytes=2 * 1024**3
    )
    fraction = make_configurator(total_gpu_memory_fraction=0.4)

    assert (
        declared._profile_available_bytes(0) == 1024**3
    )  # noqa: leading-underscore  # production name
    assert (
        fraction._profile_available_bytes(0) == 9 * 1024**3
    )  # noqa: leading-underscore  # production name

    declared.kv_cache_bytes = 1024**3
    with pytest.raises(ValueError, match="draft KV ring"):
        declared._profile_available_bytes(
            0
        )  # noqa: leading-underscore  # production name


def test_kv_cache_bytes_rejects_mambaish_models() -> None:
    """The byte branch bypasses upstream's mamba cache derivation; it must
    refuse instead of booting a mamba model with the cache never sized."""
    configurator = make_configurator(
        total_gpu_memory_fraction=None, kv_cache_bytes=2 * 1024**3
    )
    configurator.mambaish_config = object()

    with pytest.raises(ValueError, match="mamba"):
        configurator._profile_available_bytes(
            0
        )  # noqa: leading-underscore  # production name


def test_kv_cache_bytes_over_free_memory_raises_actionable_error(monkeypatch) -> None:
    configurator = make_configurator(
        total_gpu_memory_fraction=None, kv_cache_bytes=8 * 1024**3
    )
    monkeypatch.setattr(
        runner_mod, "free_gpu_memory_bytes", lambda device, gpu_id: 3 * 1024**3
    )

    with pytest.raises(ValueError) as exc_info:
        configurator._profile_available_bytes(
            0
        )  # noqa: leading-underscore  # production name

    message = str(exc_info.value)
    assert "8.00GiB" in message
    assert "3.00GiB" in message
    assert "gpu_id=0" in message


def test_post_capture_resize_shrinking_a_byte_budget_raises(monkeypatch) -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    runner = runner_mod.SGLModelRunner.__new__(runner_mod.SGLModelRunner)
    runner.kv_cache_bytes = 4 * 1024**3
    runner.max_total_num_tokens = 1000
    runner.gpu_id = 0
    runner.device = "cuda"

    def shrinking_resize(self):
        self.max_total_num_tokens = 600

    monkeypatch.setattr(ModelRunner, "post_capture_resize_kv_pool", shrinking_resize)
    monkeypatch.setattr(
        runner_mod, "free_gpu_memory_bytes", lambda device, gpu_id: 1024**3
    )

    with pytest.raises(RuntimeError) as exc_info:
        runner.post_capture_resize_kv_pool()

    message = str(exc_info.value)
    assert "4.00GiB" in message
    assert "1000" in message
    assert "600" in message


def test_post_capture_resize_without_byte_budget_delegates(monkeypatch) -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    runner = runner_mod.SGLModelRunner.__new__(runner_mod.SGLModelRunner)
    runner.kv_cache_bytes = None
    runner.max_total_num_tokens = 1000

    def shrinking_resize(self):
        self.max_total_num_tokens = 600

    monkeypatch.setattr(ModelRunner, "post_capture_resize_kv_pool", shrinking_resize)

    runner.post_capture_resize_kv_pool()

    assert runner.max_total_num_tokens == 600


def test_post_capture_resize_preserving_byte_budget_passes(monkeypatch) -> None:
    from sglang.srt.model_executor.model_runner import ModelRunner

    runner = runner_mod.SGLModelRunner.__new__(runner_mod.SGLModelRunner)
    runner.kv_cache_bytes = 4 * 1024**3
    runner.max_total_num_tokens = 1000

    monkeypatch.setattr(ModelRunner, "post_capture_resize_kv_pool", lambda self: None)

    runner.post_capture_resize_kv_pool()


def patch_thinker_startup(
    monkeypatch, *, expected_context_length: int | None = None
) -> list[dict[str, object]]:
    scheduler_calls: list[dict[str, object]] = []

    def fake_server_args_builder(model_path, context_length, **overrides):
        assert model_path == "dummy"
        assert context_length == expected_context_length
        assert overrides["sampling_backend"] == thinker_sampling_backend()
        return SimpleNamespace(
            mem_fraction_static=overrides["mem_fraction_static"],
            sampling_backend=overrides["sampling_backend"],
            max_running_requests=overrides["max_running_requests"],
            cuda_graph_max_bs=overrides["cuda_graph_max_bs"],
            cuda_graph_bs=overrides["cuda_graph_bs"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=overrides["cuda_graph_max_bs"],
                    bs=overrides["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=overrides["disable_cuda_graph"],
            enable_torch_compile=overrides.get("enable_torch_compile", False),
            torch_compile_max_bs=overrides["torch_compile_max_bs"],
        )

    def fake_create_thinker_scheduler(server_args, gpu_id, **kwargs):
        scheduler_calls.append(
            {
                "mem_fraction_static": server_args.mem_fraction_static,
                "sampling_backend": server_args.sampling_backend,
                "gpu_id": gpu_id,
                "total_gpu_memory_fraction": kwargs["total_gpu_memory_fraction"],
            }
        )
        return publish_for(server_args)

    monkeypatch.setattr(
        qwen_stages,
        "build_sglang_server_args",
        fake_server_args_builder,
    )
    monkeypatch.setattr(
        qwen_stages,
        "create_thinker_scheduler",
        fake_create_thinker_scheduler,
    )
    monkeypatch.setattr(qwen_stages, "avail_gpu_mem", lambda gpu_id: 90.0)
    monkeypatch.setattr(
        qwen_stages,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )
    return scheduler_calls


@pytest.mark.parametrize("algorithm", [None, "DFLASH", "EAGLE3"])
@pytest.mark.parametrize("requested_async", [None, False, True])
@pytest.mark.parametrize("execution_mode", ["request", "session"])
def test_thinker_overlaps_a_dflash_request_server_by_default(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str | None,
    requested_async: bool | None,
    execution_mode: str,
) -> None:
    """Unset, async decode is on without a draft and for a DFlash request server, where it drains every prefill; an explicit value wins."""
    patch_thinker_startup(
        monkeypatch, expected_context_length=8192 if algorithm else None
    )
    monkeypatch.setattr(
        qwen_stages.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=8192),
    )
    create_scheduler = Mock(wraps=qwen_stages.create_thinker_scheduler)
    monkeypatch.setattr(qwen_stages, "create_thinker_scheduler", create_scheduler)
    config = Qwen3OmniPipelineConfig(model_path="dummy")
    if requested_async is not None:
        config = ConfigManager(config).merge_config(
            [("thinker.factory.enable_async_decode", str(requested_async).lower())]
        )
    overrides = (
        {"speculative_algorithm": algorithm, "speculative_draft_model_path": "draft"}
        if algorithm
        else {}
    )
    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy",
        total_gpu_memory_fraction=0.75,
        server_args_overrides=overrides,
        **{
            **resolve_stage_typed_kwargs(config.stage_named("thinker")),
            "execution_mode": execution_mode,
        },
    )

    if requested_async is None:
        expected_async = algorithm is None or (
            algorithm == "DFLASH" and execution_mode == "request"
        )
    else:
        expected_async = requested_async
    expected_drain = sys.maxsize if algorithm and expected_async else None
    scheduler_kwargs = create_scheduler.call_args.kwargs
    assert scheduler_kwargs["enable_async_decode"] is expected_async
    assert scheduler_kwargs["prefill_drain_below_batch_size"] == expected_drain


@pytest.mark.parametrize("prefill_drain_below_batch_size", [None, 0, 64])
def test_thinker_passes_the_prefill_drain_to_its_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    prefill_drain_below_batch_size: int | None,
) -> None:
    """A prefill drain set in the pipeline config reaches the thinker scheduler; unset, overlap drains every prefill."""
    patch_thinker_startup(monkeypatch, expected_context_length=8192)
    monkeypatch.setattr(
        qwen_stages.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=8192),
    )
    create_scheduler = Mock(wraps=qwen_stages.create_thinker_scheduler)
    monkeypatch.setattr(qwen_stages, "create_thinker_scheduler", create_scheduler)
    config_entries = [("thinker.factory.enable_async_decode", "true")]
    if prefill_drain_below_batch_size is not None:
        config_entries.append(
            (
                "thinker.factory.prefill_drain_below_batch_size",
                str(prefill_drain_below_batch_size),
            )
        )
    else:
        pass
    config = ConfigManager(Qwen3OmniPipelineConfig(model_path="dummy")).merge_config(
        config_entries
    )
    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy",
        total_gpu_memory_fraction=0.75,
        server_args_overrides={
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": "draft",
        },
        **resolve_stage_typed_kwargs(config.stage_named("thinker")),
    )

    expected_drain = (
        sys.maxsize
        if prefill_drain_below_batch_size is None
        else prefill_drain_below_batch_size
    )
    assert (
        create_scheduler.call_args.kwargs["prefill_drain_below_batch_size"]
        == expected_drain
    )


def test_colocated_ar_budget_uses_stage_total_fraction(monkeypatch) -> None:
    configurator = make_configurator(total_gpu_memory_fraction=0.4)
    monkeypatch.setattr(
        runner_mod,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: 30 * 1024**3,
    )
    monkeypatch.setattr(
        runner_mod,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=100 * 1024**3),
    )

    available = configurator._profile_available_bytes(
        0
    )  # noqa: leading-underscore  # production name

    assert available == 10 * 1024**3


@pytest.mark.parametrize("process_memory", [None, 0])
def test_colocated_ar_budget_uses_stage_load_delta_when_process_memory_unavailable(
    monkeypatch,
    process_memory,
) -> None:
    configurator = make_configurator(total_gpu_memory_fraction=0.4)
    monkeypatch.setattr(
        runner_mod,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: process_memory,
    )
    monkeypatch.setattr(
        runner_mod,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=100 * 1024**3),
    )

    def fake_stage_load_delta(self, pre_model_load_memory, total_memory):
        assert pre_model_load_memory == 95.0
        assert total_memory == 100 * 1024**3
        return 7 * 1024**3

    monkeypatch.setattr(
        runner_mod.OmniKVCacheConfigurator,
        "profile_available_bytes_from_stage_load_delta",
        fake_stage_load_delta,
    )

    assert (
        configurator._profile_available_bytes(95.0) == 7 * 1024**3
    )  # noqa: leading-underscore  # production name


def test_non_colocated_ar_delegates_to_upstream_available_bytes(
    monkeypatch,
) -> None:
    configurator = make_configurator(total_gpu_memory_fraction=None)

    def fake_upstream_profile(self, pre_model_load_memory):
        assert pre_model_load_memory == 123
        return 456

    monkeypatch.setattr(
        KVCacheConfigurator,
        "_profile_available_bytes",
        fake_upstream_profile,
    )

    assert (
        configurator._profile_available_bytes(123) == 456
    )  # noqa: leading-underscore  # production name


HYBRID_STATE_BYTES_PER_REQUEST = 64 * 1024**2
HYBRID_MAX_RUNNING_REQUESTS = 8


@pytest.fixture
def hybrid_schedule() -> Iterator[None]:
    """Publish the schedule fields upstream's state-pool sizing reads and writes."""
    published = get_context().override_server_args(
        disable_radix_cache=True,
        max_running_requests=HYBRID_MAX_RUNNING_REQUESTS,
    )
    published.install()
    yield
    published.restore()


def make_hybrid_configurator(
    *, total_gpu_memory_fraction: float | None
) -> runner_mod.OmniKVCacheConfigurator:
    """A configurator whose model keeps per-request linear-attention state."""
    configurator = make_configurator(
        total_gpu_memory_fraction=total_gpu_memory_fraction
    )
    hybrid_config = SimpleNamespace(
        mamba2_cache_params=SimpleNamespace(
            layers=[0, 1, 2],
            mamba_cache_per_req=HYBRID_STATE_BYTES_PER_REQUEST,
        )
    )
    configurator.mambaish_config = hybrid_config
    configurator.hybrid_gdn_config = hybrid_config
    configurator.pp_size = 1
    configurator.attn_dp_size = 1
    configurator.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    configurator.spec_aux_config = SpecAuxHiddenStateConfig()
    configurator.is_hybrid_swa = False
    configurator.model_config = SimpleNamespace(hf_config=SimpleNamespace())
    configurator.extra_mamba_cache_bytes_per_req = 0
    configurator.extra_mamba_cache_bytes_per_request_row = 0
    return configurator


def test_colocated_hybrid_budget_sizes_state_pool_before_kv(
    monkeypatch: pytest.MonkeyPatch,
    hybrid_schedule: None,
) -> None:
    """The stage budget must size the state pool the way upstream's profile does."""
    configurator = make_hybrid_configurator(total_gpu_memory_fraction=0.4)
    monkeypatch.setattr(
        runner_mod, "get_process_gpu_memory_bytes", lambda gpu_id: 30 * 1024**3
    )
    monkeypatch.setattr(
        runner_mod,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=100 * 1024**3),
    )
    assert get_schedule().max_mamba_cache_size is None

    available_bytes = configurator._profile_available_bytes(
        0
    )  # noqa: leading-underscore  # production name

    # One state slot per running request, plus the pool's padding slot.
    assert get_schedule().max_mamba_cache_size == HYBRID_MAX_RUNNING_REQUESTS
    assert available_bytes == (
        10 * 1024**3
        - (HYBRID_MAX_RUNNING_REQUESTS + 1) * HYBRID_STATE_BYTES_PER_REQUEST
    )


def test_colocated_hybrid_budget_without_kv_headroom_raises(
    monkeypatch: pytest.MonkeyPatch, hybrid_schedule: None
) -> None:
    configurator = make_hybrid_configurator(total_gpu_memory_fraction=0.4)
    # A 512 MiB stage budget cannot hold nine 64 MiB state slots.
    monkeypatch.setattr(
        runner_mod,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: 40 * 1024**3 - 512 * 1024**2,
    )
    monkeypatch.setattr(
        runner_mod,
        "get_gpu_device_info",
        lambda gpu_id: SimpleNamespace(total_memory_bytes=100 * 1024**3),
    )

    with pytest.raises(RuntimeError, match="hybrid state cache"):
        configurator._profile_available_bytes(
            0
        )  # noqa: leading-underscore  # production name


def test_non_colocated_hybrid_budget_leaves_state_sizing_to_upstream(
    monkeypatch: pytest.MonkeyPatch, hybrid_schedule: None
) -> None:
    """Upstream's profile already sizes the state pool; it must not shrink twice."""
    configurator = make_hybrid_configurator(total_gpu_memory_fraction=None)
    monkeypatch.setattr(
        KVCacheConfigurator,
        "_profile_available_bytes",
        lambda self, pre_model_load_memory: 456,
    )

    assert (
        configurator._profile_available_bytes(123) == 456
    )  # noqa: leading-underscore  # production name
    assert get_schedule().max_mamba_cache_size is None


def test_qwen_ar_factory_derives_mem_fraction_from_total_budget() -> None:
    overrides = {"disable_cuda_graph": False}

    contract = qwen_stages.apply_colocated_ar_memory_contract(
        overrides,
        stage_name="thinker",
        total_gpu_memory_fraction=0.78,
    )

    assert overrides["mem_fraction_static"] == 0.78
    assert contract.effective_total_gpu_memory_fraction == 0.78
    assert contract.applied_encoder_mem_reserve == 0.0


def test_qwen_colocated_thinker_reserve_reduces_effective_ar_budget() -> None:
    overrides = {"disable_cuda_graph": False}

    contract = qwen_stages.apply_colocated_ar_memory_contract(
        overrides,
        stage_name="thinker",
        total_gpu_memory_fraction=0.75,
        encoder_mem_reserve=0.05,
    )

    assert overrides["mem_fraction_static"] == 0.70
    assert contract.effective_total_gpu_memory_fraction == 0.70
    assert contract.applied_encoder_mem_reserve == 0.05


def test_qwen_colocated_ar_explicit_matching_mem_fraction_keeps_stage_budget() -> None:
    overrides = {"mem_fraction_static": 0.75}

    contract = qwen_stages.apply_colocated_ar_memory_contract(
        overrides,
        stage_name="thinker",
        total_gpu_memory_fraction=0.75,
    )

    assert overrides["mem_fraction_static"] == 0.75
    assert contract.effective_total_gpu_memory_fraction == 0.75
    assert contract.applied_encoder_mem_reserve == 0.0


def test_qwen_ar_factory_rejects_conflicting_memory_contract() -> None:
    with pytest.raises(ValueError, match="conflicting colocated memory contracts"):
        qwen_stages.apply_colocated_ar_memory_contract(
            {"mem_fraction_static": 0.7},
            stage_name="thinker",
            total_gpu_memory_fraction=0.78,
        )


def test_qwen_colocated_thinker_startup_threads_effective_budget(
    monkeypatch,
    caplog,
) -> None:
    scheduler_calls = patch_thinker_startup(monkeypatch)

    with caplog.at_level(logging.INFO, logger=qwen_stages.logger.name):
        qwen_stages.create_sglang_thinker_executor_from_config(
            "dummy",
            total_gpu_memory_fraction=0.75,
            encoder_mem_reserve=0.05,
        )

    assert scheduler_calls == [
        {
            "mem_fraction_static": 0.70,
            "sampling_backend": thinker_sampling_backend(),
            "gpu_id": 0,
            "total_gpu_memory_fraction": 0.70,
        }
    ]
    assert "total_gpu_memory_fraction=0.75" in caplog.text
    assert "effective_total_gpu_memory_fraction=0.7" in caplog.text
    assert "encoder_mem_reserve=0.05" in caplog.text


def test_qwen_colocated_thinker_explicit_mem_fraction_skips_default_reserve(
    monkeypatch,
    caplog,
) -> None:
    scheduler_calls = patch_thinker_startup(monkeypatch)

    with caplog.at_level(logging.INFO, logger=qwen_stages.logger.name):
        qwen_stages.create_sglang_thinker_executor_from_config(
            "dummy",
            server_args_overrides={"mem_fraction_static": 0.75},
            total_gpu_memory_fraction=0.75,
        )

    assert scheduler_calls == [
        {
            "mem_fraction_static": 0.75,
            "sampling_backend": thinker_sampling_backend(),
            "gpu_id": 0,
            "total_gpu_memory_fraction": 0.75,
        }
    ]
    assert "effective_total_gpu_memory_fraction=0.75" in caplog.text
    assert "encoder_mem_reserve=0.0" in caplog.text


@pytest.mark.parametrize("speculative_algorithm", ["DFLASH", "EAGLE3"])
@pytest.mark.parametrize("execution_mode", ["request", "session"])
def test_a_speech_thinker_keeps_its_speculative_draft(
    monkeypatch, execution_mode: str, speculative_algorithm: str
) -> None:
    """The talker's capture and the draft's run side by side, so speech output keeps the draft."""
    scheduler_calls = patch_thinker_startup(monkeypatch, expected_context_length=8192)
    monkeypatch.setattr(
        qwen_stages.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=8192),
    )

    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy",
        speech_enabled=True,
        execution_mode=execution_mode,
        total_gpu_memory_fraction=0.75,
        server_args_overrides={
            "speculative_algorithm": speculative_algorithm,
            "speculative_draft_model_path": "draft",
        },
    )

    assert len(scheduler_calls) == 1


@pytest.mark.parametrize(
    ("speculative_overrides", "message"),
    [
        ({"speculative_draft_model_path": "draft"}, "needs a speculative_algorithm"),
        ({"speculative_algorithm": "DFLASH"}, "needs speculative_draft_model_path"),
        ({"speculative_algorithm": "EAGLE3"}, "needs speculative_draft_model_path"),
        (
            {"speculative_algorithm": "NGRAM", "speculative_draft_model_path": "draft"},
            "supports DFLASH and EAGLE3",
        ),
        (
            {
                "speculative_algorithm": "DSPARK",
                "speculative_draft_model_path": "draft",
            },
            "supports DFLASH and EAGLE3",
        ),
    ],
)
def test_the_thinker_checks_the_speculative_algorithm_and_draft_together(
    monkeypatch, speculative_overrides: dict[str, str], message: str
) -> None:
    """Speculation is on whenever an algorithm is set, so an algorithm without its
    draft, or one the thinker does not serve, cannot skip the speculative guards."""
    patch_thinker_startup(monkeypatch)

    with pytest.raises(ValueError, match=message):
        qwen_stages.create_sglang_thinker_executor_from_config(
            "dummy", server_args_overrides=speculative_overrides
        )


@pytest.mark.parametrize("continuation_aware_admission", [True, False])
def test_session_thinker_hands_continuation_aware_admission_to_its_scheduler(
    monkeypatch, continuation_aware_admission: bool
) -> None:
    patch_thinker_startup(monkeypatch)
    scheduler_kwargs: list[dict[str, object]] = []

    def create_thinker_scheduler(server_args, gpu_id, **kwargs):
        scheduler_kwargs.append(kwargs)
        return publish_for(server_args)

    monkeypatch.setattr(
        qwen_stages, "create_thinker_scheduler", create_thinker_scheduler
    )

    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy",
        execution_mode="session",
        total_gpu_memory_fraction=0.75,
        continuation_aware_admission=continuation_aware_admission,
    )

    assert (
        scheduler_kwargs[-1]["continuation_aware_admission"]
        is continuation_aware_admission
    )


def test_qwen_thinker_threads_explicit_generation_batch_policy(monkeypatch) -> None:
    build_calls: list[dict[str, object]] = []
    validation_calls: list[tuple[str, object]] = []
    validate_generation_batch_policy = qwen_stages.validate_generation_batch_policy

    def fake_server_args_builder(model_path, context_length, **overrides):
        assert model_path == "dummy"
        assert context_length is None
        build_calls.append(dict(overrides))
        return SimpleNamespace(
            mem_fraction_static=0.85,
            max_running_requests=overrides["max_running_requests"],
            cuda_graph_max_bs=overrides["cuda_graph_max_bs"],
            cuda_graph_bs=overrides["cuda_graph_bs"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=overrides["cuda_graph_max_bs"],
                    bs=overrides["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=overrides["disable_cuda_graph"],
            enable_torch_compile=overrides.get("enable_torch_compile", False),
            torch_compile_max_bs=overrides["torch_compile_max_bs"],
        )

    def fake_validate_generation_batch_policy(*, model_name, server_args):
        validation_calls.append((model_name, server_args))
        validate_generation_batch_policy(
            model_name=model_name,
            server_args=server_args,
        )

    monkeypatch.setattr(
        qwen_stages,
        "build_sglang_server_args",
        fake_server_args_builder,
    )
    monkeypatch.setattr(
        qwen_stages,
        "validate_generation_batch_policy",
        fake_validate_generation_batch_policy,
    )
    monkeypatch.setattr(
        qwen_stages,
        "create_thinker_scheduler",
        lambda server_args, *args, **kwargs: publish_for(server_args),
    )
    monkeypatch.setattr(qwen_stages, "avail_gpu_mem", lambda gpu_id: 90.0)
    monkeypatch.setattr(
        qwen_stages,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )

    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy",
        server_args_overrides={"max_running_requests": 16},
    )

    assert build_calls[-1]["max_running_requests"] == 16
    assert build_calls[-1]["cuda_graph_max_bs"] == 16
    assert max(build_calls[-1]["cuda_graph_bs"]) == 16
    assert build_calls[-1]["torch_compile_max_bs"] == 16
    assert validation_calls[-1][0] == "Qwen3-Omni thinker"
    assert validation_calls[-1][1].max_running_requests == 16


def test_qwen_talker_ar_threads_explicit_generation_batch_policy(monkeypatch) -> None:
    build_calls: list[dict[str, object]] = []
    scheduler_calls: list[dict[str, object]] = []

    def fake_server_args_builder(model_path, context_length, **overrides):
        assert model_path == "dummy"
        assert context_length is None
        build_calls.append(dict(overrides))
        return SimpleNamespace(
            mem_fraction_static=0.55,
            sampling_backend=overrides["sampling_backend"],
            max_running_requests=overrides["max_running_requests"],
            cuda_graph_max_bs=overrides["cuda_graph_max_bs"],
            cuda_graph_bs=overrides["cuda_graph_bs"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=overrides["cuda_graph_max_bs"],
                    bs=overrides["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            disable_cuda_graph=overrides["disable_cuda_graph"],
            enable_torch_compile=overrides.get("enable_torch_compile", False),
            torch_compile_max_bs=overrides["torch_compile_max_bs"],
        )

    def fake_create_talker_scheduler(server_args, gpu_id, **kwargs):
        scheduler_calls.append(
            {
                "gpu_id": gpu_id,
                "sampling_backend": server_args.sampling_backend,
                "max_running_requests": server_args.max_running_requests,
                "cuda_graph_max_bs": server_args.cuda_graph_max_bs,
                "cuda_graph_bs": server_args.cuda_graph_bs,
                "torch_compile_max_bs": server_args.torch_compile_max_bs,
                "weight_prefix": kwargs["weight_prefix"],
            }
        )
        return publish_for(server_args)

    monkeypatch.setattr(
        qwen_stages,
        "build_sglang_server_args",
        fake_server_args_builder,
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "create_talker_scheduler",
        fake_create_talker_scheduler,
    )
    monkeypatch.setattr(qwen_stages, "avail_gpu_mem", lambda gpu_id: 90.0)
    monkeypatch.setattr(
        qwen_stages,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )

    qwen_stages.create_talker_ar_executor_from_config(
        "dummy", max_running_requests=TALKER_MAX_RUNNING_REQUESTS
    )

    prefill_ladder = qwen_stages.build_default_prefill_cuda_graph_bs(
        qwen_stages.TALKER_PREFILL_CUDA_GRAPH_MAX_TOKENS
    )
    if current_platform.is_cuda() and current_platform.enable_talker_graph():
        prefill_backend = "breakable"
    else:
        prefill_backend = "disabled"
    assert build_calls == [
        {
            "cuda_graph_bs": [1, 2, 4, 8, 12, 16, 24, 32],
            "cuda_graph_max_bs": 32,
            "device": current_platform.device_type,
            "disable_cuda_graph": not current_platform.enable_talker_graph(),
            "enable_torch_compile": False,
            "max_running_requests": 32,
            "sampling_backend": "pytorch",
            "torch_compile_max_bs": 32,
            "tp_size": 1,
            "cuda_graph_backend_prefill": prefill_backend,
            "cuda_graph_bs_prefill": prefill_ladder,
            "cuda_graph_max_bs_prefill": max(prefill_ladder),
        }
    ]
    assert scheduler_calls == [
        {
            "gpu_id": 0,
            "sampling_backend": "pytorch",
            "max_running_requests": 32,
            "cuda_graph_max_bs": 32,
            "cuda_graph_bs": [1, 2, 4, 8, 12, 16, 24, 32],
            "torch_compile_max_bs": 32,
            "weight_prefix": "talker.",
        }
    ]


def thinker_overrides(
    monkeypatch,
    *,
    allows: bool,
    expected_context_length: int | None = None,
    **kwargs,
) -> dict[str, object]:
    captured: list[dict[str, object]] = []
    patch_thinker_startup(monkeypatch, expected_context_length=expected_context_length)
    inner = qwen_stages.build_sglang_server_args

    def recording_builder(model_path, context_length, **overrides):
        captured.append(dict(overrides))
        return inner(model_path, context_length, **overrides)

    monkeypatch.setattr(qwen_stages, "build_sglang_server_args", recording_builder)
    monkeypatch.setattr(current_platform, "enable_thinker_decode_graph", lambda: allows)
    qwen_stages.create_sglang_thinker_executor_from_config(
        "dummy", total_gpu_memory_fraction=0.75, **kwargs
    )
    return captured[-1]


@pytest.mark.parametrize("allows, expected", [(False, True), (True, None)])
def test_thinker_decode_graph_follows_the_platform_gate(
    monkeypatch, allows: bool, expected: bool | None
) -> None:
    overrides = thinker_overrides(monkeypatch, allows=allows)

    assert overrides.get("disable_decode_cuda_graph") is expected
    # The gate reaches for the decode key only, never the global switch.
    assert overrides["disable_cuda_graph"] is False


def test_thinker_decode_graph_stays_available_to_an_explicit_override(
    monkeypatch,
) -> None:
    overrides = thinker_overrides(
        monkeypatch,
        allows=False,
        server_args_overrides={"disable_decode_cuda_graph": False},
    )

    assert overrides["disable_decode_cuda_graph"] is False


@pytest.mark.parametrize(
    "is_cuda, expected", [(True, "breakable"), (False, "disabled")]
)
def test_thinker_prefill_graph_defaults_to_breakable_on_cuda(
    monkeypatch, is_cuda: bool, expected: str
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    overrides = thinker_overrides(monkeypatch, allows=True)

    assert overrides["cuda_graph_backend_prefill"] == expected
    if is_cuda:
        token_buckets = overrides["cuda_graph_bs_prefill"]
        assert token_buckets[:2] == [1, 4]
        assert token_buckets[-1] == overrides["cuda_graph_max_bs_prefill"] == 8192
    else:
        assert "cuda_graph_bs_prefill" not in overrides


@pytest.mark.parametrize(
    ("server_args_overrides", "max_num_tokens"),
    [
        ({"chunked_prefill_size": 1}, 1),
        ({"chunked_prefill_size": 2}, 2),
        ({"chunked_prefill_size": 512}, 512),
        ({"chunked_prefill_size": 513}, 513),
        ({"cuda_graph_max_bs_prefill": 256}, 256),
        ({"cuda_graph_config": {"prefill": {"max_bs": 1024}}}, 1024),
        ({"chunked_prefill_size": 512, "max_total_tokens": 100}, 100),
    ],
)
def test_thinker_single_token_prefill_replays_with_operator_caps(
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
    max_num_tokens: int,
) -> None:
    """A cached one-token thinker prefill must replay without changing the operator's token cap."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    overrides = thinker_overrides(
        monkeypatch, allows=True, server_args_overrides=server_args_overrides
    )
    token_buckets = overrides["cuda_graph_bs_prefill"]
    assert (
        PrefillCudaGraphRunner._pad_to_bucket(  # noqa: leading-underscore  # upstream spelling
            1, token_buckets
        )
        == 1
    )
    assert token_buckets[-1] == overrides["cuda_graph_max_bs_prefill"] == max_num_tokens
    assert all(left < right for left, right in zip(token_buckets, token_buckets[1:]))


@pytest.mark.parametrize(
    ("server_args_overrides", "expected_backend", "expected_token_buckets"),
    [
        ({"cuda_graph_bs_prefill": [4, 8]}, "breakable", [4, 8]),
        ({"cuda_graph_config": {"prefill": {"bs": [4, 8]}}}, "breakable", [4, 8]),
        ({"disable_prefill_cuda_graph": True}, "disabled", None),
        ({"disable_cuda_graph": True}, "disabled", None),
        ({"cuda_graph_config": {"prefill": {"backend": "disabled"}}}, "disabled", None),
    ],
)
def test_thinker_single_token_bucket_respects_operator_graph_overrides(
    monkeypatch: pytest.MonkeyPatch,
    server_args_overrides: dict[str, object],
    expected_backend: str,
    expected_token_buckets: list[int] | None,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    overrides = thinker_overrides(
        monkeypatch, allows=True, server_args_overrides=server_args_overrides
    )
    assert overrides["cuda_graph_backend_prefill"] == expected_backend
    assert overrides.get("cuda_graph_bs_prefill") == expected_token_buckets


@pytest.mark.parametrize("speculative_algorithm", ["EAGLE3", "DFLASH"])
def test_a_speculative_thinker_keeps_the_prefill_graph_on_cuda(
    monkeypatch, speculative_algorithm: str
) -> None:
    """An EAGLE3 draft used to switch the prefill graph off for the whole stage,
    so the target lost its graph along with the draft."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        qwen_stages.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(max_position_embeddings=8192),
    )
    overrides = thinker_overrides(
        monkeypatch,
        allows=True,
        expected_context_length=8192,
        server_args_overrides={
            "speculative_algorithm": speculative_algorithm,
            "speculative_draft_model_path": "draft",
        },
    )

    assert overrides["cuda_graph_backend_prefill"] == "breakable"
    token_buckets = overrides["cuda_graph_bs_prefill"]
    assert token_buckets[:2] == [1, 4]
    assert token_buckets[-1] == overrides["cuda_graph_max_bs_prefill"] == 8192
    assert (
        PrefillCudaGraphRunner._pad_to_bucket(  # noqa: leading-underscore  # upstream spelling
            1, token_buckets
        )
        == 1
    )


def test_importing_the_stages_module_does_not_load_the_platform_layer() -> None:
    """Read in a subprocess: the suite loads the platform layer long before this."""
    probe = (
        "import sys;"
        "import sglang_omni.models.qwen3_omni.stages;"
        "print('LOADED' if 'sglang_omni.platforms' in sys.modules else 'ABSENT')"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().splitlines()[-1] == "ABSENT"


def talker_overrides(
    monkeypatch,
    *,
    allows: bool,
    max_running_requests: int = TALKER_MAX_RUNNING_REQUESTS,
    **kwargs,
) -> dict[str, object]:
    captured: list[dict[str, object]] = []

    def recording_builder(model_path, context_length, **overrides):
        captured.append(dict(overrides))
        return SimpleNamespace(
            mem_fraction_static=overrides.get("mem_fraction_static"),
            sampling_backend=overrides["sampling_backend"],
            max_running_requests=overrides["max_running_requests"],
            cuda_graph_max_bs=overrides["cuda_graph_max_bs"],
            cuda_graph_bs=overrides["cuda_graph_bs"],
            torch_compile_max_bs=overrides["torch_compile_max_bs"],
            disable_cuda_graph=overrides["disable_cuda_graph"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=overrides["cuda_graph_max_bs"],
                    bs=overrides["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            enable_torch_compile=overrides.get("enable_torch_compile", False),
        )

    monkeypatch.setattr(qwen_stages, "build_sglang_server_args", recording_builder)
    monkeypatch.setattr(
        qwen_bootstrap,
        "create_talker_scheduler",
        lambda server_args, *a, **k: publish_for(server_args),
    )
    monkeypatch.setattr(qwen_stages, "avail_gpu_mem", lambda gpu_id: 90.0)
    monkeypatch.setattr(
        qwen_stages, "get_process_gpu_memory_bytes", lambda gpu_id: None
    )
    monkeypatch.setattr(current_platform, "enable_talker_graph", lambda: allows)

    qwen_stages.create_talker_ar_executor_from_config(
        "dummy", max_running_requests=max_running_requests, **kwargs
    )
    return captured[-1]


@pytest.mark.parametrize("allows, expected", [(False, True), (True, False)])
def test_talker_decode_graph_follows_the_platform_gate(
    monkeypatch, allows: bool, expected: bool
) -> None:
    overrides = talker_overrides(monkeypatch, allows=allows)

    assert overrides["disable_cuda_graph"] is expected


@pytest.mark.parametrize(
    ("server_args_overrides", "expected"),
    [(None, 40), ({"max_running_requests": 24}, 24)],
)
def test_the_talker_runs_its_cap_unless_the_engine_overrides_it(
    monkeypatch, server_args_overrides: dict[str, int] | None, expected: int
) -> None:
    overrides = talker_overrides(
        monkeypatch,
        allows=True,
        max_running_requests=40,
        server_args_overrides=server_args_overrides,
    )

    assert overrides["max_running_requests"] == expected


def test_talker_graph_stays_available_to_an_explicit_override(monkeypatch) -> None:
    """The stage note promises engine.disable_cuda_graph wins."""
    overrides = talker_overrides(
        monkeypatch,
        allows=False,
        server_args_overrides={"disable_cuda_graph": False},
    )

    assert overrides["disable_cuda_graph"] is False


@pytest.mark.parametrize(
    ("is_npu", "overrides", "expected"),
    [
        (True, {"enable_torch_compile": True}, False),
        (True, None, False),
        (False, {"enable_torch_compile": True}, True),
    ],
)
def test_torch_compile_is_disabled_on_npu(
    monkeypatch,
    is_npu: bool,
    overrides: dict[str, object] | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(current_platform, "is_npu", lambda: is_npu)

    result = qwen_stages.disable_torch_compile_on_npu(overrides)

    assert result is not None
    assert result["enable_torch_compile"] is expected


@pytest.mark.parametrize(
    ("max_seq_len", "override_value", "expected_context_length"),
    [(None, 8192, 8192), (4096, 8192, 8192), (4096, None, 4096)],
    ids=["sets-context", "replaces-max-seq-len", "null-keeps-max-seq-len"],
)
def test_thinker_accepts_engine_context_length_override(
    monkeypatch: pytest.MonkeyPatch,
    max_seq_len: int | None,
    override_value: int | None,
    expected_context_length: int,
) -> None:
    """engine.context_length must pop out of overrides instead of colliding with max_seq_len."""
    captured = thinker_overrides(
        monkeypatch,
        allows=True,
        max_seq_len=max_seq_len,
        expected_context_length=expected_context_length,
        server_args_overrides={"context_length": override_value},
    )

    assert "context_length" not in captured


@pytest.mark.parametrize(
    ("max_seq_len", "override_value", "expected_context_length"),
    [(None, 8192, 8192), (4096, 8192, 8192), (4096, None, 4096)],
    ids=["sets-context", "replaces-max-seq-len", "null-keeps-max-seq-len"],
)
def test_talker_accepts_engine_context_length_override(
    monkeypatch: pytest.MonkeyPatch,
    max_seq_len: int | None,
    override_value: int | None,
    expected_context_length: int,
) -> None:
    """engine.context_length on talker_ar must pop out of overrides and update context_length."""
    captured_context: list[int | None] = []
    captured_overrides: list[dict[str, object]] = []

    def recording_builder(model_path, context_length, **overrides):
        captured_context.append(context_length)
        captured_overrides.append(dict(overrides))
        return SimpleNamespace(
            mem_fraction_static=overrides.get("mem_fraction_static"),
            sampling_backend=overrides["sampling_backend"],
            max_running_requests=overrides["max_running_requests"],
            cuda_graph_max_bs=overrides["cuda_graph_max_bs"],
            cuda_graph_bs=overrides["cuda_graph_bs"],
            torch_compile_max_bs=overrides["torch_compile_max_bs"],
            disable_cuda_graph=overrides["disable_cuda_graph"],
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(
                    max_bs=overrides["cuda_graph_max_bs"],
                    bs=overrides["cuda_graph_bs"],
                ),
                prefill=SimpleNamespace(backend="disabled", bs=None, max_bs=None),
            ),
            enable_torch_compile=overrides.get("enable_torch_compile", False),
        )

    monkeypatch.setattr(qwen_stages, "build_sglang_server_args", recording_builder)
    monkeypatch.setattr(
        qwen_bootstrap,
        "create_talker_scheduler",
        lambda server_args, *a, **k: publish_for(server_args),
    )
    monkeypatch.setattr(qwen_stages, "avail_gpu_mem", lambda gpu_id: 90.0)
    monkeypatch.setattr(
        qwen_stages, "get_process_gpu_memory_bytes", lambda gpu_id: None
    )
    monkeypatch.setattr(current_platform, "enable_talker_graph", lambda: True)

    qwen_stages.create_talker_ar_executor_from_config(
        "dummy",
        max_seq_len=max_seq_len,
        max_running_requests=TALKER_MAX_RUNNING_REQUESTS,
        server_args_overrides={"context_length": override_value},
    )

    assert captured_context == [expected_context_length]
    assert "context_length" not in captured_overrides[0]
