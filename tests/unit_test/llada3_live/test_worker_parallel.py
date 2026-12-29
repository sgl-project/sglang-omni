"""Four independent pull workers overlap leases and survive a transient claim error."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import worker
from duplex_live.tasks import TaskManager


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        tools = json.loads(
            (Path(__file__).resolve().parents[1] / "config/protocol.json").read_text()
        )["tools"]
        tasks = TaskManager(Path(tmp) / "tasks.db", tools)
        for i in range(4):
            tasks.delegate("parallel-test", dict(id=str(i), content=f"test {i}"))
        barrier = asyncio.Event()
        entered = set()
        claimed_workers = set()
        claims = 0

        async def handler(goal, ctx):
            entered.add(ctx.identity["task_id"])
            if len(entered) == 4:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), 3)
            return dict(result=goal)

        async def transport(request):
            nonlocal claims
            body = json.loads(request.content)
            if request.url.path == "/backend/claim":
                claims += 1
                if claims == 1:
                    return httpx.Response(503)
                task = tasks.claim(body["worker"])
                if task:
                    claimed_workers.add(body["worker"])
                return httpx.Response(200, json={"task": task})
            return httpx.Response(200, json=tasks.report(**body))

        client_type = httpx.AsyncClient

        def client(*args, **kwargs):
            return client_type(
                *args, **kwargs, transport=httpx.MockTransport(transport)
            )

        key = Path(tmp) / "key"
        key.write_text("test")
        module = SimpleNamespace(handle=handler)
        with (
            patch.object(worker.importlib, "import_module", return_value=module),
            patch.object(worker.httpx, "AsyncClient", client),
        ):
            await asyncio.wait_for(
                asyncio.gather(
                    *(
                        worker.run(
                            SimpleNamespace(
                                handler="test:handle",
                                key_file=str(key),
                                url="http://worker.test",
                                name=f"worker-{i}",
                                once=True,
                            )
                        )
                        for i in range(4)
                    )
                ),
                5,
            )
        assert len(entered) == len(claimed_workers) == 4
        assert all(
            t["status"] == "completed" and t["lease"] is None for t in tasks.list()
        )
        tasks.close()
    print(
        "WORKER_PARALLEL_PASS: four overlapping leases, unique claims, terminal results, transient claim retry"
    )


asyncio.run(main())
