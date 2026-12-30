# SPDX-License-Identifier: Apache-2.0
"""Each colocated Qwen3-Omni router launch gets its own MPS state root."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

import tests.test_model.conftest as model_conftest
import tests.test_model.omni_router_utils as omni_router_utils
import tests.utils.mps_state as mps_state
from tests.utils.mps_state import MPS_STATE_ROOT_ENV, isolated_mps_state_root

GPU_DIR = "GPU-6b95f33d-d139-af5e-7d4e-a5f349847336"


@pytest.fixture
def short_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(mps_state, "SHORT_STATE_PARENT", tmp_path)
    return tmp_path


@pytest.fixture
def quit_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    monkeypatch.setattr(
        mps_state.SubprocessMpsControlClient,
        "quit_daemon",
        lambda self, pipe_dir: calls.append(pipe_dir),
    )
    return calls


def test_clean_teardown_leaves_only_locks_and_removes_the_root(
    short_parent: Path, quit_calls: list[Path]
) -> None:
    with isolated_mps_state_root() as env:
        root = Path(env[MPS_STATE_ROOT_ENV])
        assert root.parent == short_parent
        assert root.stat().st_mode & 0o777 == 0o700
        (root / f".lock-{GPU_DIR}").touch()

    assert not root.exists()
    assert quit_calls == []


def test_state_left_after_teardown_quits_its_daemon_and_fails(
    short_parent: Path, quit_calls: list[Path]
) -> None:
    with pytest.raises(RuntimeError, match=GPU_DIR):
        with isolated_mps_state_root() as env:
            root = Path(env[MPS_STATE_ROOT_ENV])
            pipe_dir = root / GPU_DIR / "pipe"
            pipe_dir.mkdir(parents=True)
            (pipe_dir / "control").touch()

    assert quit_calls == [pipe_dir]
    assert not root.exists()


def test_a_failing_launch_still_removes_the_root(short_parent: Path) -> None:
    with pytest.raises(ValueError, match="worker died"):
        with isolated_mps_state_root() as env:
            root = Path(env[MPS_STATE_ROOT_ENV])
            raise ValueError("worker died")

    assert not root.exists()


@pytest.mark.parametrize(
    "start",
    [
        lambda factory: model_conftest.start_qwen3_omni_fp8_colocated_router(factory),
        lambda factory: model_conftest.start_qwen3_omni_bf16_colocated_router(
            factory, worker_extra_args="", audio_output=True
        ),
        lambda factory: model_conftest.start_qwen3_omni_bf16_colocated_router(
            factory, worker_extra_args="", audio_output=False
        ),
    ],
    ids=["fp8_colocated", "bf16_colocated_tts", "bf16_colocated_thinker"],
)
def test_colocated_router_fixtures_give_each_launch_its_own_root(
    start,
    short_parent: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    roots: list[Path] = []

    @contextmanager
    def fake_launch(**kwargs):
        root = Path(kwargs["worker_env"][MPS_STATE_ROOT_ENV])
        assert root.is_dir()
        roots.append(root)
        yield object()

    monkeypatch.setattr(omni_router_utils, "launch_managed_router", fake_launch)

    for _ in range(2):
        launch = start(tmp_path_factory)
        next(launch)
        launch.close()

    assert len(roots) == 2
    assert roots[0] != roots[1]
    assert all(root.parent == short_parent for root in roots)
    assert not any(root.exists() for root in roots)
