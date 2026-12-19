# SPDX-License-Identifier: Apache-2.0
"""The streaming cascade demo's page modules, and its server with and without the tasks of a harness bridge."""

from __future__ import annotations

import importlib.util
import re
import runpy
import sys
from pathlib import Path

import pytest
from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer, unused_port

CASCADE = Path(__file__).resolve().parents[3] / "playground" / "cascade"
CONFIG = "/static/orb/config.js"
STATE = b'data: {"tasks": []}\n'


def demo(tasks: str | None) -> TestClient:
    spec = importlib.util.spec_from_file_location(
        "cascade_playground", CASCADE / "app.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return TestClient(TestServer(module.create_app("http://127.0.0.1:9", tasks)))


def harness_bridge(requests: list[str]) -> TestServer:
    async def serve(request: web.Request) -> web.StreamResponse:
        requests.append(f"{request.method} {request.rel_url.raw_path}")
        if "/decide/" in request.path:
            assert request.headers["X-Task-Action"] == "once"
        else:
            pass
        if request.method == "POST":
            return web.Response(status=204)
        return web.Response(body=STATE, content_type="text/event-stream")

    application = web.Application()
    application.router.add_route("*", "/{path:.*}", serve)
    return TestServer(application)


def test_task_page_requires_local_listener(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["app.py", "--host", "0.0.0.0", "--tasks", "http://127.0.0.1:8801"]
    )
    monkeypatch.setattr(
        web,
        "run_app",
        lambda *args, **kwargs: pytest.fail("started a public task page"),
    )
    with pytest.raises(SystemExit):
        runpy.run_path(str(CASCADE / "app.py"), run_name="__main__")
    assert "--tasks requires a local --host" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_with_a_bridge_the_page_has_its_tasks_and_nothing_else_of_it() -> None:
    requests: list[str] = []
    async with (
        harness_bridge(requests) as bridge,
        demo(str(bridge.make_url("/"))) as page,
    ):
        assert "window.DEMO_TASKS = true;" in await (await page.get(CONFIG)).text()
        events = await page.get("/tasks/events")
        assert events.content_type == "text/event-stream"
        assert await events.read() == STATE
        assert (await page.post("/tasks/a1/stop")).status == 204
        assert (
            await page.post("/tasks/a1/decide/allow", headers={"X-Task-Action": "once"})
        ).status == 204
        assert (await page.post("/tasks/a1/voice/detach")).status == 204
        assert (await page.get("/tasks/other")).status == 404
    assert requests == [
        "GET /tasks/events",
        "POST /tasks/a1/stop",
        "POST /tasks/a1/decide/allow",
        "POST /tasks/a1/voice/detach",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers", [{"Origin": "http://elsewhere.example"}, {"Host": "elsewhere.example"}]
)
async def test_another_web_page_cannot_see_stop_or_start_the_tasks(
    headers: dict[str, str],
) -> None:
    requests: list[str] = []
    async with (
        harness_bridge(requests) as bridge,
        demo(str(bridge.make_url("/"))) as page,
    ):
        assert (await page.get("/tasks/events", headers=headers)).status == 403
        assert (await page.post("/tasks/a1/stop", headers=headers)).status == 403
        assert (
            await page.post("/tasks/a1/decide/allow", headers=headers)
        ).status == 403
        assert (
            await page.post("/tasks/a1/voice/detach", headers=headers)
        ).status == 403
        with pytest.raises(WSServerHandshakeError, match="403"):
            await page.ws_connect("/v1/realtime", headers=headers)
    assert requests == []


@pytest.mark.asyncio
async def test_a_bridge_that_is_not_running_is_a_bad_gateway() -> None:
    async with demo(f"http://127.0.0.1:{unused_port()}") as page:
        assert (await page.get("/tasks/events")).status == 502


@pytest.mark.asyncio
async def test_without_a_bridge_the_page_has_no_tasks() -> None:
    async with demo(None) as page:
        assert "DEMO_TASKS" not in await (await page.get(CONFIG)).text()
        assert (await page.get("/tasks/events")).status == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("tasks", [None, "http://127.0.0.1:9"])
async def test_the_page_itself_can_talk(tasks: str | None) -> None:
    async with demo(tasks) as page:
        origin = str(page.make_url("/")).rstrip("/")
        async with page.ws_connect("/v1/realtime", origin=origin) as talk:
            assert (await talk.receive_json())["type"] == "error"


@pytest.mark.asyncio
async def test_without_tasks_a_page_of_another_host_can_still_talk() -> None:
    async with demo(None) as page:
        async with page.ws_connect("/v1/realtime", origin="https://a.example") as talk:
            assert (await talk.receive_json())["type"] == "error"


@pytest.mark.asyncio
async def test_cascade_page_serves_every_module_its_app_imports() -> None:
    app_source = (CASCADE / "frontend" / "orb" / "app.js").read_text()
    module_names = re.findall(
        r'^import .+ from "\./([a-z_]+\.js)";$', app_source, re.MULTILINE
    )
    assert "camera.js" in module_names
    async with demo(None) as client:
        statuses = {
            name: (await client.get(f"/static/orb/{name}")).status
            for name in module_names
        }
    assert statuses == dict.fromkeys(module_names, 200)
