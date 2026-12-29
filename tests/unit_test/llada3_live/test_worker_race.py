"""Pause arriving between checkpoint and completion must not orphan a worker."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.tasks import TaskManager
from duplex_live.worker import TaskContext


async def main():
    cfg = json.load(open("config/protocol.json"))
    with tempfile.TemporaryDirectory() as d:
        m = TaskManager(Path(d) / "t.db", cfg["tools"])

        def tool(name, args, cid):
            return {"id": cid, "type": "function", "name": name, "arguments": args}

        m.dispatch("s", tool("start_task", {"goal": "race"}, "s"))
        t = m.claim("w")
        tid = t["task_id"]

        def transport(req):
            try:
                return httpx.Response(200, json=m.report(**json.loads(req.content)))
            except ValueError as e:
                return httpx.Response(409, json={"detail": str(e)})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(transport), base_url="http://test"
        ) as c:
            ctx = TaskContext(c, t)
            await ctx.checkpoint()
            m.dispatch(
                "s", tool("control_task", {"task_id": tid, "action": "pause"}, "p")
            )
            ack = await ctx.report(status="completed", result="race result")
            assert not ack["applied"] and ctx.desired == "pause"

            async def resume():
                while m.get("s", tid)["status"] != "paused":
                    await asyncio.sleep(0.01)
                m.dispatch(
                    "s", tool("control_task", {"task_id": tid, "action": "resume"}, "r")
                )

            resume_job = asyncio.create_task(resume())
            await ctx.checkpoint()
            await resume_job
            ack = await ctx.report(status="completed", result="valid result")
            assert ack["applied"] and m.get("s", tid)["result"] == "valid result"
        m.close()
    print("WORKER_RACE_PASS")


asyncio.run(main())
