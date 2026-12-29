"""Keep an admission slot reserved until a cancelled native open resolves."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import server


async def scenario(fail):
    entered = threading.Event()
    release = threading.Event()
    opened, closed = [], []

    def open_session(sid):
        entered.set()
        assert release.wait(5)
        if fail:
            raise ValueError("failed to initialize")
        opened.append(sid)
        return {}

    frontend = SimpleNamespace(
        info={"max_sessions": 1}, open=open_session, close=closed.append
    )
    harness = SimpleNamespace(frontend=frontend, sessions={}, opening_sessions=0)
    with patch.object(server, "h", harness):
        request = asyncio.create_task(server.create_session({}))
        assert await asyncio.to_thread(entered.wait, 2)
        request.cancel()
        await asyncio.sleep(0)
        try:
            await server.create_session({})
        except server.HTTPException as e:
            assert e.status_code == 429
        else:
            raise AssertionError("reserved slot was reused")
        finally:
            release.set()
        try:
            await request
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("cancellation not propagated")
        assert len(opened) == int(not fail) and closed == opened
        assert not harness.sessions and harness.opening_sessions == 0


if __name__ == "__main__":
    asyncio.run(scenario(False))
    asyncio.run(scenario(True))
    print("SESSION_CANCEL_PASS")
