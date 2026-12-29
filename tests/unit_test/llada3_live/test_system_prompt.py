"""Exercise session prompt binding through the actual HTTP routes, without a model."""

import asyncio
import concurrent.futures
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import server
from duplex_live.thinker_api import resolve_system_prompt


async def main():
    default = "你是默认助手。\n请简短回答。"
    opened = {}
    entered = threading.Event()
    release = threading.Event()

    class Frontend:
        info = {
            "supports_custom_system_prompt": True,
            "chunk_ms": [400],
            "max_sessions": 8,
        }

        def open(self, sid, system_prompt=None):
            if system_prompt == "slow":
                entered.set()
                assert release.wait(timeout=5)
            opened[sid] = resolve_system_prompt(system_prompt, default)
            return {"system_prompt": opened[sid]}

    async def idle(session):
        await asyncio.Event().wait()

    previous = server.h
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    harness = SimpleNamespace(
        frontend=Frontend(),
        sessions={},
        opening_sessions=0,
        pool=pool,
        loop=idle,
        tasks=SimpleNamespace(list=lambda sid: []),
    )
    server.h = harness
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://test"
        ) as client:
            for mode in ["execute", "invalid"]:
                response = await client.post(
                    "/sessions", json={"delegation_mode": mode}
                )
                assert response.status_code == 422
            harness.frontend.info["automatic_delegation"] = True
            sessions = []
            for value, expected, source in [
                (None, default, "default"),
                (" \n ", default, "default"),
                ("你是甲助手。", "你是甲助手。", "custom"),
                (
                    "  你是乙助手。\n保留内部换行。  ",
                    "你是乙助手。\n保留内部换行。",
                    "custom",
                ),
            ]:
                response = await client.post(
                    "/sessions",
                    json={
                        "system_prompt": value,
                        "tts": False,
                        **({"delegation_mode": "execute"} if not sessions else {}),
                    },
                )
                response.raise_for_status()
                data = response.json()
                assert data["system_prompt"]["text"] == expected
                assert data["system_prompt"]["source"] == source
                sessions.append(data)
            assert sessions[1]["delegation_mode"] == "preview"
            for data in sessions:
                response = await client.get("/sessions/" + data["session_id"])
                response.raise_for_status()
                assert response.json()["system_prompt"] == data["system_prompt"]
                assert opened[data["session_id"]] == data["system_prompt"]
            assert (
                sessions[0]["system_prompt"]["text"]
                == sessions[1]["system_prompt"]["text"]
            )
            assert (
                sessions[2]["system_prompt"]["text"]
                != sessions[3]["system_prompt"]["text"]
            )
            dispatched = []
            harness.tasks.delegate = lambda sid, goal, **kw: dispatched.append(
                (sid, goal)
            )
            for prompt in ["GUI 预览指令", "GUI 预览指令，编辑后仍然预览"]:
                response = await client.post(
                    "/sessions",
                    json={
                        "system_prompt": prompt,
                        "delegation_mode": "preview",
                        "tts": False,
                    },
                )
                response.raise_for_status()
                data = response.json()
                assert data["preview_only"] and data["delegation_mode"] == "preview"
                state = (await client.get("/sessions/" + data["session_id"])).json()
                assert state["preview_only"]
                server.Harness.dispatch_delegation(
                    harness,
                    harness.sessions[data["session_id"]],
                    {"id": "preview", "content": "打开文档"},
                )
            assert not dispatched
            server.Harness.dispatch_delegation(
                harness,
                harness.sessions[sessions[0]["session_id"]],
                {"id": "execute", "content": "查天气"},
            )
            assert len(dispatched) == 1
            for value in [None, False, {}, "PREVIEW", "invalid"]:
                response = await client.post(
                    "/sessions", json={"delegation_mode": value}
                )
                assert response.status_code == 422
            count = len(opened)
            for invalid in [123, True, [], {}]:
                response = await client.post(
                    "/sessions", json={"system_prompt": invalid}
                )
                assert response.status_code == 422, response.text
            harness.frontend.info["supports_custom_system_prompt"] = False
            response = await client.post(
                "/sessions", json={"system_prompt": "不能静默忽略此覆盖"}
            )
            assert response.status_code == 422
            assert len(opened) == count
            harness.frontend.info.update(
                supports_custom_system_prompt=True,
                max_sessions=len(harness.sessions) + 1,
            )
            pending = asyncio.create_task(
                client.post("/sessions", json={"system_prompt": "slow"})
            )
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                assert (await client.post("/sessions", json={})).status_code == 429
            finally:
                release.set()
                assert (await pending).status_code == 200
            assert harness.opening_sessions == 0
        print(
            "SYSTEM_PROMPT_PASS: default alignment, per-session isolation, metadata, invalid/unsupported rejection"
        )
    finally:
        for session in harness.sessions.values():
            session.task.cancel()
        await asyncio.gather(
            *(s.task for s in harness.sessions.values()), return_exceptions=True
        )
        pool.shutdown()
        server.h = previous


asyncio.run(main())
