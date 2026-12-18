# SPDX-License-Identifier: Apache-2.0
"""A private MPS state root per server launch, checked empty after teardown."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sglang_omni.mps.control import SubprocessMpsControlClient
from sglang_omni.mps.manager import MpsControlError
from sglang_omni.mps.runtime import SHORT_STATE_PARENT

MPS_STATE_ROOT_ENV = "SGLANG_OMNI_MPS_STATE_ROOT"


@contextmanager
def isolated_mps_state_root() -> Iterator[dict[str, str]]:
    """Yield worker env that gives this launch its own MPS state root.

    A worker killed during teardown leaves a dead owner lease that makes the
    next acquire on the same root refuse to start, and run_flaky_pytest.sh
    retries in the same container. A fresh root per launch keeps a retry clear
    of that state. After the workers stop, any state left for a GPU is
    reported as an error once its daemon is quit and the root is removed.
    """

    # note: the root sits under /tmp, not pytest's basetemp, because the
    # daemon's sockets under <root>/<GPU uuid>/pipe must fit in AF_UNIX
    # sun_path and a deep TMPDIR would not leave room.
    root = Path(tempfile.mkdtemp(prefix="omni-ci-mps-", dir=SHORT_STATE_PARENT))
    try:
        yield {MPS_STATE_ROOT_ENV: str(root)}
    finally:
        leftovers = remove_mps_state_root(root)
    if leftovers:
        raise RuntimeError(
            f"MPS state remained in {root} after the workers stopped: "
            f"{', '.join(leftovers)}. Its daemons were asked to quit and the "
            "root was removed."
        )
    else:
        pass


def remove_mps_state_root(root: Path) -> list[str]:
    """Quit any daemon left under root, remove root, and name what was left."""

    if not root.exists():
        return []
    else:
        pass
    client = SubprocessMpsControlClient()
    leftovers: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith(".lock-"):
            continue
        else:
            pass
        leftovers.append(entry.name)
        pipe_dir = entry / "pipe"
        if (pipe_dir / "control").exists():
            try:
                client.quit_daemon(pipe_dir)
            except MpsControlError as exc:
                leftovers.append(f"{entry.name} daemon quit failed: {exc}")
            else:
                pass
        else:
            pass
    shutil.rmtree(root, ignore_errors=True)
    return leftovers
