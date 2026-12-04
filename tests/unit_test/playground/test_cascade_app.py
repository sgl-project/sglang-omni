# SPDX-License-Identifier: Apache-2.0
"""The streaming cascade demo's page modules."""

import importlib.util
import re
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

CASCADE = Path(__file__).resolve().parents[3] / "playground" / "cascade"


@pytest.mark.asyncio
async def test_cascade_page_serves_every_module_its_app_imports() -> None:
    """A module app.js imports that the page does not serve stops app.js from loading, and the whole page with it."""
    spec = importlib.util.spec_from_file_location(
        "cascade_playground", CASCADE / "app.py"
    )
    playground = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(playground)
    app_source = (CASCADE / "frontend" / "orb" / "app.js").read_text()
    module_names = re.findall(
        r'^import .+ from "\./([a-z_]+\.js)";$', app_source, re.MULTILINE
    )
    assert "camera.js" in module_names
    async with TestClient(
        TestServer(playground.create_app("http://127.0.0.1:1"))
    ) as client:
        statuses = {
            name: (await client.get(f"/static/orb/{name}")).status
            for name in module_names
        }
    assert statuses == dict.fromkeys(module_names, 200)
