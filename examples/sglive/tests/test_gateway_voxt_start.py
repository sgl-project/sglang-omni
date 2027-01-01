"""What SGLive does when Voxt starts it, with no option or setting of the user: the behaviour that Chenyang Zhao decided on.

Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.session import routing
from gateway.session.gateway import Gateway

# Those of gatewayMode in Voxt/internal/sglive/gateway.go, but --native-client, which needs macOS.
VOXT = ("--supervised", "--desktop", "--executor-notes")


def is_stopped_by_escape(options: tuple[str, ...]) -> bool:
    """The options are read on import, so this looks at them in another process."""
    code = f"""
import sys
from gateway import config
config.settings = config.from_command_line({list(options)!r})
if sys.platform == "darwin":
    from gateway.desktop.macos_input import InputMonitor as Keys
else:
    from gateway.desktop.windows import InputListeners as Keys
print(Keys.escape_stops)
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        check=True,
    )
    return run.stdout.split()[-1] == b"True"


@pytest.mark.skipif(
    sys.platform not in ("darwin", "win32"), reason="Keys of macOS and Windows"
)
def test_in_voxt_escape_stops_no_task() -> None:
    """Chenyang: a stop said alone, the shortcut, the button of the bar and quitting Voxt do."""
    assert not is_stopped_by_escape(VOXT)
    # Without Voxt it still does.
    assert is_stopped_by_escape(VOXT[1:])


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_a_task_that_failed_goes_on_by_itself(
    monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """Chenyang: a task that failed must be tried again without being asked. It is, up to twice."""
    no_pauses = SimpleNamespace(**vars(asyncio) | {"sleep": AsyncMock()})
    monkeypatch.setattr(routing, "asyncio", no_pauses)

    async def run() -> tuple[str | None, int]:
        gateway = Gateway()
        gateway.task = asyncio.current_task()
        errors = [RuntimeError("Screen capture failed")] * failures
        attempts = AsyncMock(side_effect=[*errors, "done"])
        executor = Mock(resume=attempts, can_resume=lambda: True)
        try:
            return await gateway.run_task(executor, attempts()), attempts.await_count
        except RuntimeError:
            return None, attempts.await_count
        finally:
            await gateway.http.aclose()

    answer = "done" if failures <= 2 else None
    assert asyncio.run(run()) == (answer, min(failures, 2) + 1)
