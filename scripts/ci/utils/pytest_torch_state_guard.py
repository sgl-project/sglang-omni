# SPDX-License-Identifier: Apache-2.0
"""Scope-aware pytest guard for Torch backend flags and default dtype."""

import sys
from dataclasses import dataclass

import pytest


@dataclass(frozen=True, kw_only=True)
class TorchBackendState:
    """Snapshot of global PyTorch backend and dtype flags."""

    cudnn_enabled: bool
    cudnn_sdp_enabled: bool | None
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    default_dtype: object


DEFAULT_CLEAN_STATE = TorchBackendState(
    cudnn_enabled=True,
    cudnn_sdp_enabled=None,
    cudnn_benchmark=False,
    cudnn_deterministic=False,
    default_dtype=None,
)
MODULE_ENTRY_STATES: dict[str, TorchBackendState] = {}
ITEM_SETUP_STATES: dict[str, TorchBackendState] = {}


def resolve_module_key(item: pytest.Item) -> str:
    """Return a stable module identifier for a pytest item."""
    return item.nodeid.split("::", maxsplit=1)[0]


def read_torch_state() -> TorchBackendState | None:
    """Read current PyTorch global state when torch has already been imported."""
    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return None
    else:
        pass
    backends = getattr(torch_module, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    get_default_dtype = getattr(torch_module, "get_default_dtype", None)
    if cudnn is None or get_default_dtype is None:
        return None
    else:
        pass
    cuda_backend = getattr(backends, "cuda", None)
    read_sdp = getattr(cuda_backend, "cudnn_sdp_enabled", None)
    if callable(read_sdp):
        cudnn_sdp_enabled: bool | None = bool(read_sdp())
    else:
        cudnn_sdp_enabled = None
    return TorchBackendState(
        cudnn_enabled=bool(cudnn.enabled),
        cudnn_sdp_enabled=cudnn_sdp_enabled,
        cudnn_benchmark=bool(cudnn.benchmark),
        cudnn_deterministic=bool(cudnn.deterministic),
        default_dtype=get_default_dtype(),
    )


def restore_torch_state(target_state: TorchBackendState) -> None:
    """Restore PyTorch global flags and default dtype to a recorded snapshot."""
    torch_module = sys.modules.get("torch")
    if torch_module is None:
        return
    else:
        pass
    backends = getattr(torch_module, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    if cudnn is not None:
        if bool(cudnn.enabled) != target_state.cudnn_enabled:
            cudnn.enabled = target_state.cudnn_enabled
        else:
            pass
        if bool(cudnn.benchmark) != target_state.cudnn_benchmark:
            cudnn.benchmark = target_state.cudnn_benchmark
        else:
            pass
        if bool(cudnn.deterministic) != target_state.cudnn_deterministic:
            cudnn.deterministic = target_state.cudnn_deterministic
        else:
            pass
    else:
        pass
    cuda_backend = getattr(backends, "cuda", None)
    read_sdp = getattr(cuda_backend, "cudnn_sdp_enabled", None)
    enable_sdp = getattr(cuda_backend, "enable_cudnn_sdp", None)
    if (
        target_state.cudnn_sdp_enabled is not None
        and callable(read_sdp)
        and callable(enable_sdp)
        and bool(read_sdp()) != target_state.cudnn_sdp_enabled
    ):
        enable_sdp(target_state.cudnn_sdp_enabled)
    else:
        pass
    get_default_dtype = getattr(torch_module, "get_default_dtype", None)
    set_default_dtype = getattr(torch_module, "set_default_dtype", None)
    if get_default_dtype is not None and set_default_dtype is not None:
        if (
            target_state.default_dtype is not None
            and get_default_dtype() != target_state.default_dtype
        ):
            set_default_dtype(target_state.default_dtype)
        else:
            pass
    else:
        pass


def build_failure_exception(message: str) -> pytest.fail.Exception:
    """Construct a pytest failure exception preserving traceback metadata."""
    try:
        pytest.fail(message, pytrace=False)
    except pytest.fail.Exception as exception:
        return exception
    return pytest.fail.Exception(message)


def state_has_drifted(
    baseline: TorchBackendState,
    current: TorchBackendState,
) -> bool:
    """Return whether current Torch state diverges from non-None baseline fields."""
    if (
        current.cudnn_enabled != baseline.cudnn_enabled
        or current.cudnn_benchmark != baseline.cudnn_benchmark
        or current.cudnn_deterministic != baseline.cudnn_deterministic
    ):
        return True
    else:
        pass
    if (
        baseline.cudnn_sdp_enabled is not None
        and current.cudnn_sdp_enabled != baseline.cudnn_sdp_enabled
    ):
        return True
    else:
        pass
    if (
        baseline.default_dtype is not None
        and current.default_dtype != baseline.default_dtype
    ):
        return True
    else:
        return False


def reconcile_state_transition(
    entry_state: TorchBackendState | None,
    after_state: TorchBackendState | None,
    subject: str,
    leak_description: str,
) -> str | None:
    """Restore drifted Torch state and return an error message on cuDNN leaks."""
    if after_state is None:
        return None
    else:
        pass
    baseline = entry_state if entry_state is not None else DEFAULT_CLEAN_STATE
    leaked_cudnn = baseline.cudnn_enabled and not after_state.cudnn_enabled
    if state_has_drifted(baseline, after_state):
        restore_torch_state(baseline)
    else:
        pass
    if leaked_cudnn:
        return f"{subject} {leak_description}"
    else:
        return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> object:
    """Capture PyTorch state at module entry and after per-item setup fixtures."""
    module_key = resolve_module_key(item)
    if module_key not in MODULE_ENTRY_STATES:
        initial_state = read_torch_state()
        if initial_state is not None:
            MODULE_ENTRY_STATES[module_key] = initial_state
        else:
            pass
    else:
        pass
    yield
    after_setup = read_torch_state()
    if after_setup is not None:
        ITEM_SETUP_STATES[item.nodeid] = after_setup
    else:
        pass


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> object:
    """Verify test and module teardowns restore PyTorch global state cleanly."""
    outcome = yield
    current_module_key = resolve_module_key(item)
    if nextitem is not None:
        next_module_key = resolve_module_key(nextitem)
    else:
        next_module_key = None
    item_entry_state = ITEM_SETUP_STATES.pop(item.nodeid, None)
    after_teardown = read_torch_state()
    if next_module_key != current_module_key:
        module_entry_state = MODULE_ENTRY_STATES.pop(current_module_key, None)
        failure_message = reconcile_state_transition(
            entry_state=module_entry_state,
            after_state=after_teardown,
            subject=item.nodeid,
            leak_description=(
                "left torch.backends.cudnn.enabled=False after test/module teardown "
                "(restored before next module)"
            ),
        )
    else:
        failure_message = reconcile_state_transition(
            entry_state=item_entry_state,
            after_state=after_teardown,
            subject=item.nodeid,
            leak_description=(
                "leaked torch.backends.cudnn.enabled=False after test teardown "
                "(restored for subsequent tests)"
            ),
        )
    if failure_message is not None:
        if outcome.excinfo is None:
            outcome.force_exception(build_failure_exception(failure_message))
        else:
            sys.stderr.write(f"warning: {failure_message}\n")
    else:
        pass
