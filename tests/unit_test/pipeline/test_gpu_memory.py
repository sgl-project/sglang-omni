# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import fcntl
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import sglang_omni.model_runner.sglang_model_runner as sglang_model_runner
import sglang_omni.models.dots_tts.stages as dots_tts_stages
import sglang_omni.models.higgs_tts.stages as higgs_tts_stages
import sglang_omni.models.qwen3_tts.stages as qwen3_tts_stages
import sglang_omni.models.voxcpm_common.stages as voxcpm_stages
import sglang_omni.pipeline.stage_workers as stage_workers
import sglang_omni.utils.gpu_memory as gpu_memory
from sglang_omni.scheduling.stage_kv_budget import stage_gpu_memory_fraction_budget

ACCELERATOR_ONLY = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        or (hasattr(torch, "xpu") and torch.xpu.is_available())
    ),
    reason="requires cuda or xpu",
)


class FakeNVML(ModuleType):
    def __init__(
        self,
        *,
        device_count: int = 4,
        device_name: str | bytes = b"NVIDIA H200",
        total_memory: int = 141 * 1024**3,
        processes: list[SimpleNamespace] | None = None,
        init_error: Exception | None = None,
        query_error: Exception | None = None,
        uuid_requires_bytes: bool = False,
    ) -> None:
        super().__init__("pynvml")
        self.device_count = device_count
        self.device_name = device_name
        self.total_memory = total_memory
        self.processes = processes or []
        self.init_error = init_error
        self.query_error = query_error
        self.uuid_requires_bytes = uuid_requires_bytes
        self.shutdown_called = False
        self.index_handles: list[int] = []
        self.uuid_handles: list[str | bytes] = []

    def nvmlInit(self) -> None:
        if self.init_error is not None:
            raise self.init_error

    def nvmlShutdown(self) -> None:
        self.shutdown_called = True

    def nvmlDeviceGetCount(self) -> int:
        return self.device_count

    def nvmlDeviceGetHandleByIndex(self, device_id: int) -> str:
        self.index_handles.append(device_id)
        return f"index:{device_id}"

    def nvmlDeviceGetHandleByUUID(self, device_id: str | bytes) -> str:
        if self.uuid_requires_bytes and isinstance(device_id, str):
            raise TypeError("uuid must be bytes")
        self.uuid_handles.append(device_id)
        return f"uuid:{device_id}"

    def nvmlDeviceGetComputeRunningProcesses(
        self,
        handle: str,
    ) -> list[SimpleNamespace]:
        if self.query_error is not None:
            raise self.query_error
        return self.processes

    def nvmlDeviceGetName(self, handle: str) -> str | bytes:
        if self.query_error is not None:
            raise self.query_error
        return self.device_name

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> SimpleNamespace:
        if self.query_error is not None:
            raise self.query_error
        return SimpleNamespace(total=self.total_memory)


def install_fake_nvml(monkeypatch: pytest.MonkeyPatch, fake: FakeNVML) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", fake)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        ("", []),
        (
            " 0, 2, GPU-deadbeef, MIG-GPU-deadbeef/1/2,, ",
            [0, 2, "GPU-deadbeef", "MIG-GPU-deadbeef/1/2"],
        ),
    ],
)
def test_parse_cuda_visible_devices_handles_supported_forms(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    expected: list[int | str],
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_memory.parse_cuda_visible_devices(value) == expected


def test_parse_cuda_visible_devices_reads_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,GPU-abc")

    assert gpu_memory.parse_cuda_visible_devices() == [3, "GPU-abc"]


@pytest.mark.parametrize(
    ("logical_gpu_id", "visible_devices", "expected"),
    [
        (2, [], 2),
        (1, [4, "GPU-abc"], "GPU-abc"),
    ],
)
def test_resolve_visible_device_id_maps_logical_gpu_id(
    logical_gpu_id: int,
    visible_devices: list[int | str],
    expected: int | str,
) -> None:
    assert (
        gpu_memory.resolve_visible_device_id(logical_gpu_id, visible_devices)
        == expected
    )


@pytest.mark.parametrize(
    ("logical_gpu_id", "visible_devices", "match"),
    [
        (-1, [], "Invalid GPU device -1"),
        (1, [0], "CUDA_VISIBLE_DEVICES exposes 1"),
    ],
)
def test_resolve_visible_device_id_rejects_invalid_mapping(
    logical_gpu_id: int,
    visible_devices: list[int | str],
    match: str,
) -> None:
    with pytest.raises(RuntimeError, match=match):
        gpu_memory.resolve_visible_device_id(logical_gpu_id, visible_devices)


def test_process_scoped_memory_available_uses_nvml_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML()
    install_fake_nvml(monkeypatch, fake)

    assert gpu_memory.is_process_scoped_memory_available() is True
    assert fake.shutdown_called is True


def test_process_scoped_memory_unavailable_when_nvml_import_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_module_not_found(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(gpu_memory.importlib, "import_module", raise_module_not_found)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_memory.is_process_scoped_memory_available() is False
    assert gpu_memory.get_process_gpu_memory_bytes(0) is None


def test_process_scoped_memory_unavailable_when_nvml_init_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(init_error=RuntimeError("driver unavailable"))
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_memory.is_process_scoped_memory_available() is False
    assert gpu_memory.get_process_gpu_memory_bytes(0) is None


def test_get_process_gpu_memory_uses_current_pid_and_visible_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(
        processes=[
            SimpleNamespace(pid=111, usedGpuMemory=256),
            SimpleNamespace(pid=os.getpid(), usedGpuMemory=1024),
        ]
    )
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    assert gpu_memory.get_process_gpu_memory_bytes(0) == 1024
    assert fake.index_handles == [3]
    assert fake.shutdown_called is True


def test_get_process_gpu_memory_uses_visible_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(processes=[SimpleNamespace(pid=os.getpid(), usedGpuMemory=2048)])
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")

    assert gpu_memory.get_process_gpu_memory_bytes(0) == 2048
    assert fake.uuid_handles == ["GPU-abc"]


def test_get_process_gpu_memory_retries_uuid_as_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(
        processes=[SimpleNamespace(pid=os.getpid(), usedGpuMemory=4096)],
        uuid_requires_bytes=True,
    )
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")

    assert gpu_memory.get_process_gpu_memory_bytes(0) == 4096
    assert fake.uuid_handles == [b"GPU-abc"]


def test_get_process_gpu_memory_returns_zero_when_pid_not_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(processes=[SimpleNamespace(pid=os.getpid() + 1, usedGpuMemory=1)])
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_memory.get_process_gpu_memory_bytes(0) == 0
    assert fake.index_handles == [0]


def test_get_process_gpu_memory_returns_none_on_query_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(query_error=RuntimeError("driver query failed"))
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert gpu_memory.get_process_gpu_memory_bytes(0) is None


def test_get_gpu_device_info_falls_back_to_torch_when_nvml_import_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_properties(device_id: int) -> SimpleNamespace:
            assert device_id == 0
            return SimpleNamespace(name="NVIDIA H20", total_memory=96 * 1024**3)

    fake_torch = SimpleNamespace(get_device_module=lambda: FakeCuda())

    def import_module(name: str):
        if name == "pynvml":
            raise ModuleNotFoundError(name)
        if name == "torch":
            return fake_torch
        raise AssertionError(name)

    monkeypatch.setattr(gpu_memory.importlib, "import_module", import_module)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    info = gpu_memory.get_gpu_device_info(0)

    assert info.device_id == 1
    assert info.name == "NVIDIA H20"
    assert info.total_memory_bytes == 96 * 1024**3


@pytest.mark.accelerator
@ACCELERATOR_ONLY
def test_device_info_reports_real_memory_on_this_accelerator() -> None:
    """The live half, where an accelerator is actually present."""
    info = gpu_memory.get_gpu_device_info(0)

    assert info.name
    assert info.total_memory_bytes is not None and info.total_memory_bytes > 0


def test_get_process_gpu_memory_rejects_invalid_device_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES exposes 1"):
        gpu_memory.get_process_gpu_memory_bytes(1)

    fake = FakeNVML(device_count=1)
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises(RuntimeError, match="Only 1 GPU"):
        gpu_memory.get_process_gpu_memory_bytes(2)


def test_calculate_stage_budget_available_bytes_subtracts_accounted_memory() -> None:
    available = gpu_memory.calculate_stage_budget_available_bytes(
        total_memory_bytes=1000,
        accounted_memory_bytes=300,
        memory_fraction=0.5,
    )

    assert available == 200


def test_calculate_stage_budget_available_bytes_rejects_no_headroom() -> None:
    with pytest.raises(RuntimeError, match="stage_load_used"):
        gpu_memory.calculate_stage_budget_available_bytes(
            total_memory_bytes=1000,
            accounted_memory_bytes=500,
            memory_fraction=0.5,
            accounted_memory_label="stage_load_used",
        )


def test_calculate_stage_load_delta_bytes_uses_free_memory_samples() -> None:
    assert gpu_memory.calculate_stage_load_delta_bytes(
        pre_model_load_memory_gib=95.0,
        post_model_load_memory_gib=35.5,
    ) == int(59.5 * 1024**3)


def test_calculate_stage_load_delta_bytes_rejects_memory_growth() -> None:
    with pytest.raises(RuntimeError, match="delta is negative"):
        gpu_memory.calculate_stage_load_delta_bytes(
            pre_model_load_memory_gib=35.0,
            post_model_load_memory_gib=36.0,
        )


def test_gpu_startup_lock_path_uses_visible_device_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,MIG-GPU-deadbeef/1/2")

    first = gpu_memory.get_gpu_startup_lock_path(0, base_dir=tmp_path)
    second = gpu_memory.get_gpu_startup_lock_path(1, base_dir=tmp_path)

    assert first.name == "sglang_omni_gpu_3_startup.lock"
    assert second.name == "sglang_omni_gpu_MIG-GPU-deadbeef_1_2_startup.lock"


def test_gpu_startup_lock_releases_after_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(gpu_memory.tempfile, "gettempdir", lambda: str(tmp_path))

    with pytest.raises(RuntimeError, match="factory failed"):
        with gpu_memory.gpu_startup_lock(0):
            raise RuntimeError("factory failed")

    lock_path = gpu_memory.get_gpu_startup_lock_path(0, base_dir=tmp_path)
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def test_gpu_startup_lock_reports_every_poll_until_the_holder_releases_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """A process queued on the startup lock used to block without a sign of life, so the launcher read a long queue as a stalled start."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(gpu_memory.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(gpu_memory, "STARTUP_LOCK_POLL_INTERVAL_SECONDS", 0.0)
    lock_path = gpu_memory.get_gpu_startup_lock_path(0, base_dir=tmp_path)
    poll_count = 0

    with open(lock_path, "a+") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)

        def release_on_third_poll() -> None:
            nonlocal poll_count
            poll_count += 1
            if poll_count == 3:
                fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
            else:
                pass

        with gpu_memory.gpu_startup_lock(0, release_on_third_poll):
            assert poll_count == 3
            with pytest.raises(BlockingIOError):
                fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_get_gpu_device_info_reports_name_and_total_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeNVML(device_name=b"NVIDIA H200", total_memory=141 * 1024**3)
    install_fake_nvml(monkeypatch, fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    info = gpu_memory.get_gpu_device_info(0)

    assert info.logical_gpu_id == 0
    assert info.device_id == 3
    assert info.name == "NVIDIA H200"
    assert info.total_memory_bytes == 141 * 1024**3
    assert fake.index_handles == [3]
    assert fake.shutdown_called is True


def test_get_gpu_device_info_returns_unknown_without_nvml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_module_not_found(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(gpu_memory.importlib, "import_module", raise_module_not_found)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    info = gpu_memory.get_gpu_device_info(0)

    assert info.logical_gpu_id == 0
    assert info.device_id == 0
    assert info.name is None
    assert info.total_memory_bytes is None


def test_gpu_startup_lock_allows_concurrent_shared_holders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "shared_gpu_startup.lock"
    monkeypatch.setattr(
        gpu_memory,
        "get_gpu_startup_lock_path",
        lambda logical_gpu_id: lock_path,
    )
    both_entered = threading.Barrier(2, timeout=5.0)
    errors: list[BaseException] = []

    def hold_shared() -> None:
        try:
            with gpu_memory.gpu_startup_lock(0, shared=True):
                both_entered.wait()
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=hold_shared)
    second = threading.Thread(target=hold_shared)
    first.start()
    second.start()
    first.join(timeout=5.0)
    second.join(timeout=5.0)

    assert not first.is_alive() and not second.is_alive(), "shared holders deadlocked"
    assert errors == [], f"shared lock holders raised: {errors}"


def test_gpu_startup_lock_excludes_exclusive_holder_while_shared_held(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "rw_gpu_startup.lock"
    monkeypatch.setattr(
        gpu_memory,
        "get_gpu_startup_lock_path",
        lambda logical_gpu_id: lock_path,
    )
    monkeypatch.setattr(gpu_memory, "STARTUP_LOCK_POLL_INTERVAL_SECONDS", 0.01)
    shared_acquired = threading.Event()
    release_shared = threading.Event()
    exclusive_acquired = threading.Event()
    waited_polls = 0

    def hold_shared() -> None:
        with gpu_memory.gpu_startup_lock(0, shared=True):
            shared_acquired.set()
            assert release_shared.wait(timeout=5.0), "shared holder timed out waiting"

    def record_poll() -> None:
        nonlocal waited_polls
        waited_polls += 1
        if waited_polls >= 2:
            release_shared.set()
        else:
            pass

    holder = threading.Thread(target=hold_shared)
    holder.start()
    assert shared_acquired.wait(timeout=5.0), "shared holder did not acquire lock"

    with gpu_memory.gpu_startup_lock(0, record_poll, shared=False):
        exclusive_acquired.set()
    holder.join(timeout=5.0)

    assert exclusive_acquired.is_set(), "exclusive holder never acquired lock"
    assert waited_polls >= 2, "exclusive holder did not wait for shared holder"


@pytest.mark.parametrize(
    (
        "allow_child_processes",
        "holds_kv_cache",
        "kv_cache_bytes",
        "delivered_fraction",
        "supports_process_scoped_fraction",
        "nvml_process_accounting",
        "requires_exclusive",
        "expected_shared",
    ),
    [
        (False, False, None, None, False, False, False, True),
        (False, False, None, None, False, True, True, False),
        (False, True, 4 * 1024**3, None, False, False, False, True),
        (False, True, None, 0.35, True, True, False, True),
        (False, True, None, 0.35, False, True, False, False),
        (False, True, None, 0.35, True, False, False, False),
        (False, True, None, None, True, True, False, False),
        (True, True, None, 0.35, True, True, False, False),
        (True, False, None, None, False, True, False, False),
    ],
)
def test_stage_uses_shared_gpu_startup_lock_matches_kv_budget_contract(
    monkeypatch: pytest.MonkeyPatch,
    allow_child_processes: bool,
    holds_kv_cache: bool,
    kv_cache_bytes: int | None,
    delivered_fraction: float | None,
    supports_process_scoped_fraction: bool,
    nvml_process_accounting: bool,
    requires_exclusive: bool,
    expected_shared: bool,
) -> None:
    monkeypatch.setattr(
        stage_workers,
        "can_account_process_gpu_memory",
        lambda gpu_id: nvml_process_accounting,
    )
    factory_arg_defaults: dict[str, str | int | float | None] = {}
    if delivered_fraction is not None:
        factory_arg_defaults["total_gpu_memory_fraction"] = delivered_fraction
    else:
        pass
    factory = SimpleNamespace(
        requires_exclusive_gpu_startup_lock=requires_exclusive,
        supports_process_scoped_gpu_memory_fraction=supports_process_scoped_fraction,
    )
    spec = stage_workers.StageLaunchConfig(
        stage_name="stage_a",
        gpu_id=0,
        allow_child_processes=allow_child_processes,
        holds_kv_cache=holds_kv_cache,
        kv_cache_bytes=kv_cache_bytes,
        factory_arg_defaults=factory_arg_defaults,
    )

    result = stage_workers.stage_uses_shared_gpu_startup_lock(
        spec, 0, {}, factory=factory
    )

    assert result is expected_shared, "shared lock eligibility did not match KV budget"


def test_real_model_factories_fail_closed_for_mem_fraction_static_only_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stage_workers, "can_account_process_gpu_memory", lambda gpu_id: True
    )
    spec = stage_workers.StageLaunchConfig(
        stage_name="tts_engine",
        gpu_id=0,
        holds_kv_cache=True,
        factory_arg_defaults={"total_gpu_memory_fraction": 0.85},
    )
    factory_args = {"total_gpu_memory_fraction": 0.85}

    higgs_shared = stage_workers.stage_uses_shared_gpu_startup_lock(
        spec,
        0,
        factory_args,
        factory=higgs_tts_stages.create_sglang_tts_engine_executor,
    )
    voxcpm_shared = stage_workers.stage_uses_shared_gpu_startup_lock(
        spec,
        0,
        factory_args,
        factory=voxcpm_stages.create_voxcpm_tts_engine_executor,
    )
    dots_shared = stage_workers.stage_uses_shared_gpu_startup_lock(
        spec,
        0,
        factory_args,
        factory=dots_tts_stages.create_sglang_latent_engine_executor,
    )
    qwen3_tts_shared = stage_workers.stage_uses_shared_gpu_startup_lock(
        spec,
        0,
        factory_args,
        factory=qwen3_tts_stages.create_sglang_tts_engine_executor,
    )

    assert higgs_shared is False, "Higgs TTS builder only sets mem_fraction_static"
    assert voxcpm_shared is False, "VoxCPM builder only sets mem_fraction_static"
    assert (
        dots_shared is False
    ), "dots.tts acoustic tail checks whole-device free memory via mem_get_info"
    assert qwen3_tts_shared is True, "Qwen3-TTS wires OmniKVCacheConfigurator fractions"


def test_omni_kv_cache_configurator_uses_stage_fraction_on_ex_delta_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_memory = 100 * 1024**3
    vocoder_memory = 10 * 1024**3
    engine_weights_memory = 10 * 1024**3
    expected_kv_bytes = 20 * 1024**3
    configurator = object.__new__(sglang_model_runner.OmniKVCacheConfigurator)
    configurator.device = "cuda"
    configurator.gpu_id = 0
    configurator.total_gpu_memory_fraction = 0.30
    configurator.process_total_gpu_memory_fraction = 0.40
    monkeypatch.setattr(
        sglang_model_runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=1, cpu_group=None)
        ),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.30),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_available_gpu_memory",
        lambda *args, **kwargs: 80.0,
    )

    nvml_kv_bytes = configurator.profile_available_bytes_from_process_memory(
        total_memory=total_memory,
        process_memory=vocoder_memory + engine_weights_memory,
    )
    fallback_kv_bytes = configurator.profile_available_bytes_from_stage_load_delta(
        pre_model_load_memory=90.0,
        total_memory=total_memory,
    )

    assert (
        nvml_kv_bytes == expected_kv_bytes
    ), "NVML path uses cumulative process fraction against full process memory"
    assert (
        fallback_kv_bytes == expected_kv_bytes
    ), "EX fallback uses stage fraction against stage load delta without over-allocating"


def test_omni_kv_cache_configurator_profile_available_bytes_fails_closed_under_shared_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_memory = 100 * 1024**3
    pre_load_gib = 90.0
    expected_kv_bytes = 20 * 1024**3
    configurator = object.__new__(sglang_model_runner.OmniKVCacheConfigurator)
    configurator.device = "cuda"
    configurator.gpu_id = 0
    configurator.kv_cache_bytes = None
    configurator.total_gpu_memory_fraction = 0.30
    configurator.process_total_gpu_memory_fraction = 0.40
    configurator.mambaish_config = None
    configurator.native_budget_cap_bytes = None
    configurator.mem_fraction_static_explicit = False
    monkeypatch.setattr(
        sglang_model_runner.OmniKVCacheConfigurator,
        "_dflash_draft_kv_ring_bytes",
        lambda self: 0,
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=1, cpu_group=None)
        ),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.30),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_available_gpu_memory",
        lambda *args, **kwargs: 80.0,
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_gpu_device_info",
        lambda gpu_id: gpu_memory.GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name="fake",
            total_memory_bytes=total_memory,
        ),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )

    ex_fallback_bytes = configurator._profile_available_bytes(  # noqa: leading-underscore  # upstream name
        pre_load_gib
    )
    with gpu_memory.require_process_scoped_gpu_memory():
        with pytest.raises(
            gpu_memory.ProcessGpuMemoryUnavailableError,
            match="NVML reported no active GPU memory",
        ):
            configurator._profile_available_bytes(  # noqa: leading-underscore  # upstream name
                pre_load_gib
            )
        configurator.total_gpu_memory_fraction = None
        configurator.process_total_gpu_memory_fraction = None
        with pytest.raises(
            gpu_memory.ProcessGpuMemoryUnavailableError,
            match="Cannot fall back to device-wide free-memory KV profiling",
        ):
            configurator._profile_available_bytes(  # noqa: leading-underscore  # upstream name
                pre_load_gib
            )

    assert (
        ex_fallback_bytes == expected_kv_bytes
    ), "EX fallback uses stage fraction against stage load delta when NVML returns None"


def test_construct_scheduler_fails_closed_when_process_memory_accounting_drops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observed_locks: list[bool] = []
    factory_calls = 0

    @contextmanager
    def recording_lock(
        gpu_id: int,
        startup_lock_wait_callback: object = None,
        *,
        shared: bool = False,
    ):
        observed_locks.append(shared)
        yield tmp_path / f"gpu-{gpu_id}-{startup_lock_wait_callback is not None}.lock"

    def flaky_factory(*, total_gpu_memory_fraction: float | None = None) -> str:
        nonlocal factory_calls
        factory_calls += 1
        if (
            total_gpu_memory_fraction is not None
            and gpu_memory.is_process_scoped_gpu_memory_required()
        ):
            raise gpu_memory.ProcessGpuMemoryUnavailableError("nvml disappeared")
        else:
            return "unexpected_scheduler"

    flaky_factory.supports_process_scoped_gpu_memory_fraction = True

    class RecordingLog:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def info(self, message: str, *args: object) -> None:
            self.messages.append(message % args if args else message)

        def warning(self, message: str, *args: object) -> None:
            self.messages.append(message % args if args else message)

    monkeypatch.setattr(stage_workers, "import_string", lambda path: flaky_factory)
    monkeypatch.setattr(stage_workers, "gpu_startup_lock", recording_lock)
    monkeypatch.setattr(
        stage_workers, "can_account_process_gpu_memory", lambda gpu_id: True
    )
    spec = stage_workers.StageLaunchConfig(
        stage_name="tts_engine",
        factory="fake.factory",
        gpu_id=0,
        holds_kv_cache=True,
        factory_arg_defaults={"total_gpu_memory_fraction": 0.25},
    )

    with pytest.raises(
        gpu_memory.ProcessGpuMemoryUnavailableError, match="nvml disappeared"
    ):
        stage_workers.construct_scheduler(spec, 0, RecordingLog())

    assert observed_locks == [True], "shared failure never retries in-place"
    assert factory_calls == 1, "factory runs at most once per worker process"


def test_profile_process_gpu_memory_budget_enforces_strict_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_memory = 100 * 1024**3
    process_memory = 25 * 1024**3
    monkeypatch.setattr(
        gpu_memory,
        "get_gpu_device_info",
        lambda gpu_id: gpu_memory.GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name="fake",
            total_memory_bytes=total_memory,
        ),
    )
    monkeypatch.setattr(
        gpu_memory,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: process_memory,
    )

    budget = gpu_memory.profile_process_gpu_memory_budget(0, memory_fraction=0.40)

    assert budget == gpu_memory.ProcessGpuMemoryBudget(
        gpu_id=0,
        total_memory_bytes=total_memory,
        process_memory_bytes=process_memory,
        memory_fraction=0.40,
        available_bytes=15 * 1024**3,
    ), "NVML process budget subtracts process footprint from total-GPU share"

    monkeypatch.setattr(
        gpu_memory,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )

    assert (
        gpu_memory.profile_process_gpu_memory_budget(0, memory_fraction=0.40) is None
    ), "non-strict profile returns None so EX callers can fall back"
    with pytest.raises(
        gpu_memory.ProcessGpuMemoryUnavailableError,
        match="NVML reported no active GPU memory",
    ):
        gpu_memory.profile_process_gpu_memory_budget(
            0, memory_fraction=0.40, require_process_memory=True
        )
    with gpu_memory.require_process_scoped_gpu_memory():
        with pytest.raises(
            gpu_memory.ProcessGpuMemoryUnavailableError,
            match="NVML reported no active GPU memory",
        ):
            gpu_memory.profile_process_gpu_memory_budget(0, memory_fraction=0.40)


def test_profile_scoped_gpu_kv_available_bytes_reuses_stage_fraction_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    total_memory = 100 * 1024**3
    process_memory = 20 * 1024**3
    draft_ring_bytes = 2 * 1024**3
    configurator = object.__new__(sglang_model_runner.KVCacheConfigurator)
    configurator.device = "cuda"
    configurator.gpu_id = 0
    configurator.mambaish_config = None
    monkeypatch.setattr(
        sglang_model_runner.KVCacheConfigurator,
        "_dflash_draft_kv_ring_bytes",
        lambda self: draft_ring_bytes,
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_parallel",
        lambda: SimpleNamespace(
            world_group=SimpleNamespace(world_size=1, cpu_group=None)
        ),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.35),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_gpu_device_info",
        lambda gpu_id: gpu_memory.GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name="fake",
            total_memory_bytes=total_memory,
        ),
    )
    monkeypatch.setattr(
        sglang_model_runner,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: process_memory,
    )

    with stage_gpu_memory_fraction_budget(
        "chat", stage_fraction=0.35, process_fraction=0.35
    ):
        with gpu_memory.require_process_scoped_gpu_memory():
            available_bytes = sglang_model_runner.profile_scoped_gpu_kv_available_bytes(
                configurator, pre_model_load_memory=80.0
            )

    assert (
        available_bytes == 13 * 1024**3
    ), "scoped external SGLang profiling deducts process memory and draft KV ring"

    monkeypatch.setattr(
        sglang_model_runner,
        "get_process_gpu_memory_bytes",
        lambda gpu_id: None,
    )
    with stage_gpu_memory_fraction_budget(
        "chat", stage_fraction=0.35, process_fraction=0.35
    ):
        with gpu_memory.require_process_scoped_gpu_memory():
            with pytest.raises(
                gpu_memory.ProcessGpuMemoryUnavailableError,
                match="NVML reported no active GPU memory",
            ):
                sglang_model_runner.profile_scoped_gpu_kv_available_bytes(
                    configurator, pre_model_load_memory=80.0
                )
