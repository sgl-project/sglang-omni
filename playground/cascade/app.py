# SPDX-License-Identifier: Apache-2.0
"""Serve the streaming cascade demo with a transparent SGLang-Omni realtime connection."""

import argparse
import asyncio
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from huggingface_hub import try_to_load_from_cache

ROOT = Path(__file__).parent
FRONTEND = ROOT / "frontend"
# Note (ruoyu): the settings panel and the camera are the realtime page's modules, served under this page's own path so their ./session.js import resolves to the cascade session.
SHARED_MODULES = ROOT.parent / "realtime" / "frontend" / "orb"
logger = logging.getLogger(__name__)
SMPLX_REPO = "m-hamza-mughal/miburi-release-assets"
SMPLX_FILE = "smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz"
# Note (Junnan Li): SMPL-X stores its 300 shape components before the expression ones, of which ELLSA 2 and MIBURI drive the first 100.
SMPLX_EXPRESSION_COMPONENTS = slice(300, 400)


@lru_cache(maxsize=1)
def smplx_body_asset(path: Path) -> bytes:
    model = np.load(path)
    template = model["v_template"].astype(np.float64)
    expression_dirs = model["shapedirs"][:, :, SMPLX_EXPRESSION_COMPONENTS]
    regressor = model["J_regressor"].astype(np.float64)
    num_vertices, num_joints = model["weights"].shape
    skin_vertices, skin_joints = np.nonzero(model["weights"])
    # Note (Junnan Li): Each joint but the root has 9 pose-corrective components, one per entry of its rotation minus identity, and moves only the vertices near it.
    pose_dirs = model["posedirs"].reshape(num_vertices, 3, num_joints - 1, 9)
    pose_joints, pose_vertices = np.nonzero(np.abs(pose_dirs).max(axis=(1, 3)).T)
    face_vertices = np.flatnonzero(np.abs(expression_dirs).max(axis=(1, 2)))
    arrays = {
        "template": template.astype("<f4"),
        "faces": model["f"].astype("<u4"),
        "parents": np.concatenate([[-1], model["kintree_table"][0, 1:]]).astype("<i4"),
        "joints": (regressor @ template).astype("<f4"),
        "joint_expression_dirs": np.einsum(
            "jv,vcn->jcn", regressor, expression_dirs
        ).astype("<f4"),
        "skin_offsets": np.searchsorted(
            skin_vertices, np.arange(num_vertices + 1)
        ).astype("<u4"),
        "skin_joints": skin_joints.astype("u1"),
        "skin_weights": model["weights"][skin_vertices, skin_joints].astype("<f4"),
        "pose_offsets": np.searchsorted(pose_joints, np.arange(num_joints)).astype(
            "<u4"
        ),
        "pose_vertices": pose_vertices.astype("<u4"),
        "pose_dirs": pose_dirs[pose_vertices, :, pose_joints, :].astype("<f4"),
        "expression_vertices": face_vertices.astype("<u4"),
        "expression_dirs": expression_dirs[face_vertices].astype("<f4"),
    }
    # Note (Junnan Li): Corrective and expression offsets travel as int16 scaled per row, which halves the download and stays within 1e-5 m of float32.
    for name in ("pose_dirs", "expression_dirs"):
        dirs = arrays.pop(name).reshape(
            len(arrays[name.replace("dirs", "vertices")]), -1
        )
        scale = (np.abs(dirs).max(axis=1, keepdims=True) / 32767).astype("<f4")
        arrays[name] = np.round(dirs / scale).astype("<i2")
        arrays[f"{name}_scale"] = scale[:, 0]
    header, chunks, offset = {}, [], 0
    for name, array in arrays.items():
        header[name] = {
            "dtype": array.dtype.name,
            "shape": list(array.shape),
            "offset": offset,
        }
        data = array.tobytes()
        chunks.append(data + bytes(-len(data) % 4))
        offset += len(chunks[-1])
    header_bytes = json.dumps(header).encode()
    header_bytes += b" " * (-len(header_bytes) % 4)
    return b"".join(
        [np.uint32(len(header_bytes)).astype("<u4").tobytes(), header_bytes, *chunks]
    )


def create_app(api_base: str, tasks: str | None = None) -> web.Application:
    app = web.Application()

    async def capabilities(request: web.Request) -> web.Response:
        try:
            async with ClientSession(timeout=ClientTimeout(total=10)) as client:
                async with client.get(
                    f"{api_base}/v1/realtime/capabilities"
                ) as response:
                    return web.Response(
                        body=await response.read(),
                        status=response.status,
                        content_type="application/json",
                    )
        except (ClientError, TimeoutError) as error:
            return web.json_response({"error": str(error)}, status=502)

    def check_is_own_page(request: web.Request) -> None:
        # Any web page can reach a port of this machine; only ours may see, stop and, by talking, start its tasks.
        is_local = request.url.host in ("127.0.0.1", "localhost")
        origin = request.headers.get("Origin")
        if not is_local or origin not in (None, f"http://{request.host}"):
            raise web.HTTPForbidden()

    async def realtime(request: web.Request) -> web.WebSocketResponse:
        if tasks:
            check_is_own_page(request)
        browser = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
        await browser.prepare(request)
        try:
            async with ClientSession() as client:
                async with client.ws_connect(
                    f"{api_base}/v1/realtime", max_msg_size=16 * 1024 * 1024
                ) as upstream:

                    async def send_input() -> None:
                        async for message in browser:
                            if message.type == WSMsgType.TEXT:
                                await upstream.send_str(message.data)
                            else:
                                break

                    async def receive_output() -> None:
                        async for message in upstream:
                            if message.type == WSMsgType.TEXT:
                                await browser.send_str(message.data)
                            else:
                                break

                    relays = [
                        asyncio.create_task(send_input()),
                        asyncio.create_task(receive_output()),
                    ]
                    try:
                        await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for relay in relays:
                            relay.cancel()
                        results = await asyncio.gather(*relays, return_exceptions=True)
                    for result in results:
                        if isinstance(result, Exception):
                            raise result
        except (ClientError, TimeoutError, ConnectionError) as error:
            if not browser.closed:
                await browser.send_json(
                    {"type": "error", "error": {"message": str(error)}}
                )
        finally:
            await browser.close()
        return browser

    async def index(request: web.Request) -> web.FileResponse:
        return web.FileResponse(FRONTEND / "orb" / "index.html")

    async def shared_module(request: web.Request) -> web.FileResponse:
        return web.FileResponse(SHARED_MODULES / request.match_info["name"])

    async def smplx_body(request: web.Request) -> web.Response:
        path = try_to_load_from_cache(SMPLX_REPO, SMPLX_FILE)
        if not isinstance(path, str):
            return web.Response(
                status=404,
                text=f"no SMPL-X model; run `hf download {SMPLX_REPO} {SMPLX_FILE}` "
                "(MPI SMPL-X license, non-commercial use only) and reload",
            )
        else:
            return web.Response(
                body=await asyncio.to_thread(smplx_body_asset, Path(path)),
                content_type="application/octet-stream",
                headers={"Cache-Control": "max-age=86400"},
            )

    async def config_with_tasks(request: web.Request) -> web.Response:
        config = (FRONTEND / "orb" / "config.js").read_text()
        return web.Response(
            text=f"{config}window.DEMO_TASKS = true;\n",
            content_type="application/javascript",
        )

    async def forward_tasks(request: web.Request) -> web.StreamResponse:
        check_is_own_page(request)
        action = request.headers.get("X-Task-Action")
        headers = {"X-Task-Action": action} if action else {}
        url = f"{tasks.rstrip('/')}{request.rel_url.raw_path}"
        try:
            # The states of the tasks are a stream that does not end.
            async with ClientSession(timeout=ClientTimeout(total=None)) as client:
                async with client.request(
                    request.method, url, headers=headers, allow_redirects=False
                ) as upstream:
                    response = web.StreamResponse(status=upstream.status)
                    response.content_type = upstream.content_type
                    await response.prepare(request)
                    async for piece in upstream.content.iter_any():
                        await response.write(piece)
                    return response
        except ClientError as error:
            raise web.HTTPBadGateway(text=str(error))

    app.router.add_get("/v1/realtime/capabilities", capabilities)
    app.router.add_get("/api/smplx_body", smplx_body)
    app.router.add_get("/v1/realtime", realtime)
    app.router.add_get("/", index)

    app.router.add_get("/orb", index)
    # Note (ruoyu): aiohttp matches routes in the order they are added, so this must come before the static mount.
    app.router.add_get(r"/static/orb/{name:settings\.js|camera\.js}", shared_module)
    if tasks:
        app.router.add_get("/static/orb/config.js", config_with_tasks)
        app.router.add_get("/tasks/events", forward_tasks)
        app.router.add_post("/tasks/{id}/stop", forward_tasks)
        app.router.add_post(
            "/tasks/{id}/decide/{action:start|repeat|allow|deny}", forward_tasks
        )
        app.router.add_post("/tasks/{id}/voice/{action:detach|focus}", forward_tasks)
    app.router.add_static("/static/", FRONTEND)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tasks", help="harness bridge, e.g. http://127.0.0.1:8801")
    args = parser.parse_args()
    if args.tasks and args.host not in ("127.0.0.1", "localhost"):
        parser.error("--tasks requires a local --host (127.0.0.1 or localhost)")
    app = create_app(args.api_base.rstrip("/"), args.tasks)
    # An open page keeps its stream of tasks open; quitting does not wait a minute for it.
    patience = 1 if args.tasks else 60
    web.run_app(app, host=args.host, port=args.port, shutdown_timeout=patience)
