"""What SGLive does when Voxt starts it, with no option or setting of the user: the behaviour that Chenyang Zhao decided on.

Do not change or remove a test here without their permission.
"""

from __future__ import annotations

import asyncio
import json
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
STOP_WORDS = ("停", "停下来", "Stop.")


def started_with(options: tuple[str, ...]) -> dict[str, object]:
    """The options are read on import, so this looks at them in another process."""
    code = f"""
import asyncio, json, sys
import pytest
from gateway import config
sys.path.insert(0, "tests")
config.settings = config.from_command_line({list(options)!r})
from test_gateway_voice_stops import hear, working_gateway

async def is_stopped(words, patches):
    async with working_gateway("stop", patches) as gateway:
        await hear(gateway, words, from_text=False)
        return gateway.stop.called

with pytest.MonkeyPatch.context() as patches:
    stops = [asyncio.run(is_stopped(words, patches)) for words in {STOP_WORDS!r}]
if sys.platform == "darwin":
    from gateway.desktop.macos_input import InputMonitor as Keys
elif sys.platform == "win32":
    from gateway.desktop.windows import InputListeners as Keys
else:
    Keys = None
print(json.dumps({{"stops": stops, "escape": Keys and Keys.escape_stops}}))
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(run.stdout.splitlines()[-1])


def test_in_voxt_no_word_and_no_escape_stops_a_task() -> None:
    """Chenyang: only the shortcut, the button of the bar and quitting Voxt do."""
    has_keys = sys.platform in ("darwin", "win32")
    assert started_with(VOXT) == {
        "stops": [False] * len(STOP_WORDS),
        "escape": False if has_keys else None,
    }
    # Without Voxt they still do, so the words above are ones that can stop a task.
    assert started_with(VOXT[1:]) == {
        "stops": [True] * len(STOP_WORDS),
        "escape": True if has_keys else None,
    }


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
