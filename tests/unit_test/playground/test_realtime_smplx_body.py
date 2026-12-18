# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

APP_PATH = Path(__file__).resolve().parents[3] / "playground" / "realtime" / "app.py"
NUM_VERTICES = 6
NUM_JOINTS = 3


@pytest.fixture
def playground() -> ModuleType:
    spec = importlib.util.spec_from_file_location("realtime_playground", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    generator = np.random.default_rng(0)
    weights = np.zeros((NUM_VERTICES, NUM_JOINTS), np.float32)
    weights[[0, 1, 2, 3, 4, 5], [0, 0, 1, 1, 2, 2]] = 1
    weights[3] = [0, 0.25, 0.75]
    posedirs = np.zeros((NUM_VERTICES, 3, NUM_JOINTS - 1, 9), np.float32)
    posedirs[2, :, 0] = generator.normal(scale=1e-3, size=(3, 9))
    posedirs[4, :, 1] = generator.normal(scale=1e-3, size=(3, 9))
    posedirs[5, :, 1] = generator.normal(scale=1e-3, size=(3, 9))
    shapedirs = np.full((NUM_VERTICES, 3, 400), 9.0)
    shapedirs[:, :, 300:] = 0
    shapedirs[[1, 5], :, 300:] = generator.normal(scale=1e-3, size=(2, 3, 100))
    regressor = np.zeros((NUM_JOINTS, NUM_VERTICES), np.float32)
    regressor[[0, 1, 2], [0, 2, 5]] = 1
    arrays = {
        "v_template": generator.normal(size=(NUM_VERTICES, 3)).astype(np.float32),
        "f": np.array([[0, 1, 2], [3, 4, 5]], np.uint32),
        "J_regressor": regressor,
        "weights": weights,
        "posedirs": posedirs.reshape(NUM_VERTICES, 3, -1),
        "shapedirs": shapedirs,
        "kintree_table": np.array([[2**32 - 1, 0, 1], [0, 1, 2]], np.int64),
    }
    path = tmp_path / "SMPLX_NEUTRAL_2020.npz"
    np.savez(path, **arrays)
    return path, arrays


def parse(asset: bytes) -> dict[str, np.ndarray]:
    header_bytes = int(np.frombuffer(asset[:4], "<u4")[0])
    header = json.loads(asset[4 : 4 + header_bytes])
    return {
        name: np.frombuffer(
            asset,
            np.dtype(entry["dtype"]).newbyteorder("<"),
            int(np.prod(entry["shape"])),
            4 + header_bytes + entry["offset"],
        ).reshape(entry["shape"])
        for name, entry in header.items()
    }


def test_the_body_asset_carries_what_browser_posing_reads(
    playground: ModuleType, model: tuple[Path, dict[str, np.ndarray]]
) -> None:
    path, source = model
    body = parse(playground.smplx_body_asset(path))
    expression_dirs = source["shapedirs"][:, :, 300:]

    np.testing.assert_array_equal(body["template"], source["v_template"])
    np.testing.assert_array_equal(body["faces"], source["f"])
    np.testing.assert_array_equal(body["parents"], [-1, 0, 1])
    np.testing.assert_allclose(
        body["joints"], source["J_regressor"] @ source["v_template"], rtol=1e-6
    )
    np.testing.assert_allclose(
        body["joint_expression_dirs"],
        np.einsum("jv,vcn->jcn", source["J_regressor"], expression_dirs),
        rtol=1e-6,
    )
    weights = np.zeros_like(source["weights"])
    for vertex in range(NUM_VERTICES):
        entries = slice(*body["skin_offsets"][vertex : vertex + 2])
        weights[vertex, body["skin_joints"][entries]] = body["skin_weights"][entries]
    np.testing.assert_array_equal(weights, source["weights"])

    posedirs = np.zeros((NUM_VERTICES, 3, NUM_JOINTS - 1, 9))
    for joint in range(NUM_JOINTS - 1):
        rows = slice(*body["pose_offsets"][joint : joint + 2])
        posedirs[body["pose_vertices"][rows], :, joint] = (
            body["pose_dirs"][rows] * body["pose_dirs_scale"][rows, None]
        ).reshape(-1, 3, 9)
    np.testing.assert_array_equal(body["pose_vertices"], [2, 4, 5])
    np.testing.assert_allclose(
        posedirs.reshape(NUM_VERTICES, 3, -1), source["posedirs"], atol=1e-7
    )

    np.testing.assert_array_equal(body["expression_vertices"], [1, 5])
    np.testing.assert_allclose(
        (body["expression_dirs"] * body["expression_dirs_scale"][:, None]).reshape(
            -1, 3, 100
        ),
        expression_dirs[[1, 5]],
        atol=1e-7,
    )


@pytest.mark.asyncio
async def test_the_page_gets_the_body_from_the_hub_cache_or_how_to_download_it(
    playground: ModuleType,
    model: tuple[Path, dict[str, np.ndarray]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached = {}
    monkeypatch.setattr(
        playground,
        "try_to_load_from_cache",
        lambda repo_id, filename: cached.get((repo_id, filename)),
    )
    app = playground.create_app("http://127.0.0.1:1")
    app.on_startup.clear()
    async with TestClient(TestServer(app)) as client:
        missing = await client.get("/api/smplx_body")
        assert missing.status == 404
        assert (
            "hf download m-hamza-mughal/miburi-release-assets "
            "smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz" in await missing.text()
        )

        cached[(playground.SMPLX_REPO, playground.SMPLX_FILE)] = str(model[0])
        served = await client.get("/api/smplx_body")
        assert served.status == 200
        assert await served.read() == playground.smplx_body_asset(model[0])
