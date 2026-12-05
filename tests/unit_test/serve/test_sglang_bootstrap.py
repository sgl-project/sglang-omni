# SPDX-License-Identifier: Apache-2.0
"""SGLang bootstrap helpers."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from sglang.srt.runtime_context import get_context

from sglang_omni.model_runner import model_worker as model_worker_module
from sglang_omni.scheduling import bootstrap, sglang_backend


@pytest.fixture
def published() -> Iterator[list]:
    overrides: list = []
    yield overrides
    while overrides:
        overrides.pop().restore()


def test_create_sglang_infrastructure_runs_the_upstream_initialization_phases(
    monkeypatch, published
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda _server_args, _gpu_id: (
            events.append("runtime_configuration") or "runtime configuration"
        ),
    )

    class FakeRunner:
        model = object()
        sliding_window_size = 8

        def alloc_memory_pool(self) -> None:
            events.append("alloc_memory_pool")

        def init_attention_backends(self) -> None:
            events.append("init_attention_backends")

        def init_cuda_graphs(self) -> None:
            events.append("init_cuda_graphs")

    class FakeWorker:
        speculative_worker = None
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, **kwargs) -> None:
            del kwargs
            events.append("model_worker")
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

        def get_memory_pool(self):
            events.append("get_memory_pool")
            return "req_pool", "kv_pool"

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    monkeypatch.setattr(
        sglang_backend,
        "create_tree_cache",
        lambda *args: ("tree_cache", args),
    )

    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
        disable_overlap_schedule=False,
    )
    infrastructure = bootstrap.create_sglang_infrastructure(server_args, 0)

    assert events == [
        "runtime_configuration",
        "model_worker",
        "alloc_memory_pool",
        "init_attention_backends",
        "init_cuda_graphs",
        "get_memory_pool",
    ]
    assert infrastructure[0].model_runner.model is FakeRunner.model
    assert infrastructure[1][1] == ("req_pool", "kv_pool", 1, 8)


def test_a_build_without_a_dspark_draft_never_imports_the_fa3_backend(
    monkeypatch, published
) -> None:
    """SGLang's FA3 backend imports sgl_kernel, which an MPS or CPU install lacks, so
    an engine without a DSpark draft must build without it."""
    monkeypatch.setitem(sys.modules, "sgl_kernel", None)
    for module_name in (
        "sglang_omni.vendor.sglang.flashattention_backend",
        "sglang.srt.layers.attention.flashattention_backend",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda *args: "runtime configuration",
    )

    class FakeRunner:
        model = object()
        sliding_window_size = None

        def alloc_memory_pool(self) -> None:
            pass

        def init_attention_backends(self) -> None:
            pass

        def init_cuda_graphs(self) -> None:
            pass

    class FakeWorker:
        speculative_worker = None
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, **kwargs: object) -> None:
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

        def get_memory_pool(self) -> tuple[str, str]:
            return "req_pool", "kv_pool"

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    monkeypatch.setattr(sglang_backend, "create_tree_cache", lambda *args: "tree")
    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
        disable_overlap_schedule=False,
    )

    bootstrap.create_sglang_infrastructure(server_args, 0)

    assert "sglang_omni.vendor.sglang.flashattention_backend" not in sys.modules


def test_a_stage_that_does_not_opt_in_refuses_a_draft(monkeypatch, published) -> None:
    """Speculative tokens skip the runner's decode hooks, so a stage must opt in."""
    built_drafts: list[dict[str, object]] = []
    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda *args: "runtime configuration",
    )

    class FakeRunner:
        model = object()
        sliding_window_size = None

        def alloc_memory_pool(self) -> None:
            pytest.fail("a stage without speculative support must not size its pool")

    class FakeWorker:
        speculative_worker = None
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, **kwargs: object) -> None:
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    server_args = SimpleNamespace(
        speculative_algorithm="DFLASH",
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
        disable_overlap_schedule=False,
    )

    with pytest.raises(ValueError, match="does not support speculative decoding"):
        bootstrap.create_sglang_infrastructure(
            server_args,
            0,
            speculative_worker_class=lambda **kwargs: built_drafts.append(kwargs),
        )
    assert built_drafts == []


def test_before_memory_pool_runs_after_the_weights_and_before_the_pool(
    monkeypatch, published
) -> None:
    events: list[object] = []
    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda *args: "runtime configuration",
    )

    class FakeRunner:
        model = object()
        sliding_window_size = None

        def alloc_memory_pool(self) -> None:
            events.append("alloc_memory_pool")

        def init_attention_backends(self) -> None:
            events.append("init_attention_backends")

        def init_cuda_graphs(self) -> None:
            events.append("init_cuda_graphs")

    class FakeWorker:
        speculative_worker = None
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, **kwargs) -> None:
            del kwargs
            events.append("model_worker")
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

        def get_memory_pool(self):
            return "req_pool", "kv_pool"

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    monkeypatch.setattr(
        sglang_backend,
        "create_tree_cache",
        lambda *args: ("tree_cache", args),
    )
    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
        disable_overlap_schedule=False,
    )

    bootstrap.create_sglang_infrastructure(
        server_args,
        0,
        defer_cuda_graph_capture=True,
        before_memory_pool=lambda worker: events.append(
            ("before_memory_pool", worker.model_runner.model)
        ),
    )

    assert events == [
        "model_worker",
        ("before_memory_pool", FakeRunner.model),
        "alloc_memory_pool",
        "init_attention_backends",
    ]


def test_an_engine_is_refused_in_a_process_with_a_published_context(
    monkeypatch,
) -> None:
    """ModelWorker publishes the process-wide runtime context, so a process
    that already holds one cannot host a second engine.
    """
    from sglang.srt.runtime_context import get_context

    def constructed(**kwargs):
        raise AssertionError("engine constructed in a published process")

    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda _server_args, _gpu_id: "runtime configuration",
    )
    monkeypatch.setattr(model_worker_module, "ModelWorker", constructed)
    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
    )

    with get_context().override_server_args():
        with pytest.raises(RuntimeError, match="published SGLang runtime context"):
            bootstrap.create_sglang_infrastructure(server_args, 0)


def test_a_construction_that_failed_after_publishing_is_not_retried(
    monkeypatch,
) -> None:
    from sglang.srt.runtime_context import get_context

    published = get_context().override_server_args()

    def publish_then_fail(**kwargs):
        published.install()
        raise RuntimeError("weights missing")

    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda _server_args, _gpu_id: "runtime configuration",
    )
    monkeypatch.setattr(model_worker_module, "ModelWorker", publish_then_fail)
    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
    )

    try:
        with pytest.raises(RuntimeError, match="weights missing"):
            bootstrap.create_sglang_infrastructure(server_args, 0)
        with pytest.raises(RuntimeError, match="published SGLang runtime context"):
            bootstrap.create_sglang_infrastructure(server_args, 0)
    finally:
        published.restore()


def test_cuda_graph_init_scopes_prefill_embedding_capture_flag() -> None:
    model_config = SimpleNamespace(is_multimodal=False)
    capture_values: list[bool] = []
    model_worker = SimpleNamespace(
        speculative_worker=None,
        model_config=model_config,
        enable_prefill_input_embeds=True,
        model_runner=SimpleNamespace(
            init_cuda_graphs=lambda: capture_values.append(model_config.is_multimodal)
        ),
    )

    bootstrap.init_sglang_cuda_graphs(model_worker)

    assert capture_values == [True]
    assert model_config.is_multimodal is False


def test_defer_cuda_graph_requests_deferred_capture_without_touching_args(
    monkeypatch,
) -> None:
    server_args = SimpleNamespace(disable_cuda_graph=False)
    seen: list[bool] = []

    def fake_create_sglang_infrastructure(server_args, gpu_id, **kwargs):
        seen.append(bool(server_args.disable_cuda_graph))
        return ("infra", gpu_id, kwargs)

    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure",
        fake_create_sglang_infrastructure,
    )

    want_cuda_graph, infrastructure = (
        bootstrap.create_sglang_infrastructure_defer_cuda_graph(
            server_args,
            3,
            model_arch_override="TestModel",
        )
    )

    assert want_cuda_graph is True
    assert seen == [False]
    assert server_args.disable_cuda_graph is False
    assert infrastructure == (
        "infra",
        3,
        {
            "defer_cuda_graph_capture": True,
            "model_arch_override": "TestModel",
        },
    )


def test_defer_cuda_graph_leaves_disabled_graph_capture_disabled(monkeypatch) -> None:
    server_args = SimpleNamespace(disable_cuda_graph=True)
    seen: list[tuple[bool, bool]] = []

    def fake_create_sglang_infrastructure(server_args, gpu_id, **kwargs):
        del gpu_id
        seen.append(
            (bool(server_args.disable_cuda_graph), kwargs["defer_cuda_graph_capture"])
        )
        return object()

    monkeypatch.setattr(
        bootstrap,
        "create_sglang_infrastructure",
        fake_create_sglang_infrastructure,
    )

    want_cuda_graph, _ = bootstrap.create_sglang_infrastructure_defer_cuda_graph(
        server_args,
        0,
    )

    assert want_cuda_graph is False
    assert seen == [(True, False)]
    assert server_args.disable_cuda_graph is True


def test_create_sglang_infrastructure_consumes_scoped_kv_budget(
    monkeypatch: pytest.MonkeyPatch, published
) -> None:
    from sglang_omni.scheduling.stage_kv_budget import stage_kv_cache_budget

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        bootstrap,
        "describe_sglang_runtime_configuration",
        lambda _server_args, _gpu_id: "runtime configuration",
    )

    class FakeRunner:
        model = object()
        sliding_window_size = None

        def alloc_memory_pool(self) -> None:
            pass

        def init_attention_backends(self) -> None:
            pass

        def init_cuda_graphs(self) -> None:
            pass

    class FakeWorker:
        speculative_worker = None
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, *, config, **kwargs) -> None:
            del kwargs
            captured["kv_cache_bytes"] = config.kv_cache_bytes
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

        def get_memory_pool(self):
            return "req_pool", "kv_pool"

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    monkeypatch.setattr(
        sglang_backend,
        "create_tree_cache",
        lambda *args: ("tree_cache", args),
    )

    server_args = SimpleNamespace(
        speculative_algorithm=None,
        attention_backend=None,
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend=None,
        disable_overlap_schedule=False,
    )

    with stage_kv_cache_budget("thinker", 2 * 1024**3):
        bootstrap.create_sglang_infrastructure(server_args, 0)
    assert captured["kv_cache_bytes"] == 2 * 1024**3
    published.pop().restore()

    captured.clear()
    bootstrap.create_sglang_infrastructure(server_args, 0)
    assert captured["kv_cache_bytes"] is None


def test_create_sglang_infrastructure_fails_fast_on_arch_mismatch(
    monkeypatch, published
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )

    class FakeRunner:
        model = object()
        sliding_window_size = 8

        def alloc_memory_pool(self) -> None:
            pass

        def init_attention_backends(self) -> None:
            pass

        def init_cuda_graphs(self) -> None:
            pass

    class FakeWorker:
        model_config = SimpleNamespace(is_multimodal=False)
        enable_prefill_input_embeds = False

        def __init__(self, **kwargs) -> None:
            del kwargs
            published.append(get_context().override_server_args(page_size=1))
            published[-1].install()
            self.model_runner = FakeRunner()

        def get_memory_pool(self):
            return "req_pool", "kv_pool"

    monkeypatch.setattr(model_worker_module, "ModelWorker", FakeWorker)
    monkeypatch.setattr(
        sglang_backend,
        "create_tree_cache",
        lambda *args: ("tree_cache", args),
    )
    server_args = SimpleNamespace(
        attention_backend="fa4",
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend="pytorch",
        speculative_algorithm=None,
    )

    with pytest.raises(
        RuntimeError,
        match="attention_backend='fa4' does not support the detected SM89",
    ):
        bootstrap.create_sglang_infrastructure(server_args, 0)


def test_runtime_configuration_rejects_fa4_on_ada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )
    server_args = SimpleNamespace(
        attention_backend="fa4",
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend="pytorch",
    )

    with pytest.raises(
        RuntimeError, match="attention_backend='fa4' does not support the detected SM89"
    ):
        bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_rejects_prefill_fa4_on_ada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )
    server_args = SimpleNamespace(
        attention_backend="flashinfer",
        decode_attention_backend=None,
        prefill_attention_backend="fa4",
        sampling_backend="pytorch",
    )

    with pytest.raises(RuntimeError, match="prefill_attention_backend='fa4'"):
        bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_rejects_decode_fa4_on_ada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )
    server_args = SimpleNamespace(
        attention_backend="flashinfer",
        decode_attention_backend="fa4",
        prefill_attention_backend=None,
        sampling_backend="pytorch",
    )

    with pytest.raises(RuntimeError, match="decode_attention_backend='fa4'"):
        bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_accepts_portable_backends_on_ada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )
    for backend in ("flashinfer", "torch_native", "triton", None):
        server_args = SimpleNamespace(
            attention_backend=backend,
            decode_attention_backend=None,
            prefill_attention_backend=None,
            sampling_backend="pytorch",
        )

        bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_accepts_fa3_on_ada(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fa3 is not gated here on purpose: upstream asserts its own SM range at
    # backend construction (SM80-90), so an entry would false-positive on the
    # SM89 GPUs this roadmap targets.
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: 89, raising=False
    )
    server_args = SimpleNamespace(
        attention_backend="fa3",
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend="pytorch",
    )

    bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_accepts_fa4_on_hopper_and_blackwell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for sm_version in (90, 100, 103, 110, 120):
        monkeypatch.setattr(
            bootstrap,
            "get_visible_gpu_sm_version",
            lambda _gpu_id, sm=sm_version: sm,
            raising=False,
        )
        server_args = SimpleNamespace(
            attention_backend="fa4",
            decode_attention_backend=None,
            prefill_attention_backend=None,
            sampling_backend="pytorch",
        )

        bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)


def test_runtime_configuration_skips_validation_when_sm_undetectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bootstrap, "get_visible_gpu_sm_version", lambda _gpu_id: None, raising=False
    )
    server_args = SimpleNamespace(
        attention_backend="fa4",
        decode_attention_backend=None,
        prefill_attention_backend=None,
        sampling_backend="pytorch",
    )

    bootstrap.validate_sglang_runtime_configuration(server_args, gpu_id=0)
