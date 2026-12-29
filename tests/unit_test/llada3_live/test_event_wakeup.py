"""Exercise the actual event route when publication races disconnect checking."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import server
from duplex_live.tasks import TaskManager


async def check():
    with tempfile.TemporaryDirectory() as directory:
        tasks = TaskManager(
            Path(directory) / "state.db",
            json.load(open("config/protocol.json"))["tools"],
        )
        s = SimpleNamespace(closed=False, changed=asyncio.Event())
        old = server.h
        server.h = SimpleNamespace(sessions={"test": s}, tasks=tasks)

        class Request:
            published = False

            async def is_disconnected(self):
                if not self.published:
                    self.published = True
                    await asyncio.sleep(0)
                    tasks.event(
                        "test", "chunk_result", {"audio_seq": 0, "state": "silence"}
                    )
                    s.changed.set()
                return False

        response = await server.events("test", Request())
        try:
            line = await asyncio.wait_for(anext(response.body_iterator), 0.1)
            assert json.loads(line)["audio_seq"] == 0
        finally:
            await response.body_iterator.aclose()
            server.h = old
            tasks.close()
    print(
        "EVENT_WAKEUP_PASS: publication during disconnect check delivered immediately"
    )


asyncio.run(check())
