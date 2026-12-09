# SPDX-License-Identifier: Apache-2.0
"""Serve the MiniCPM demo with a transparent SGLang-Omni realtime connection."""

import argparse
import asyncio
import base64
import io
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from scipy.signal import resample_poly

ROOT = Path(__file__).parent
FRONTEND = ROOT / "frontend"
DEFAULT_PRESET_ROOT = ROOT / "assets" / "minicpmo" / "presets"
# Note (Junnan Li): The jpeg_frame renderer is the cascade page's module, served under this page's own path so its ./session.js import resolves to the realtime session.
SHARED_VIDEO_FRAME_MODULE = (
    ROOT.parent / "cascade" / "frontend" / "orb" / "video_frame.js"
)
logger = logging.getLogger(__name__)
REFERENCE_SAMPLE_RATE_HZ = 16000
# Note (ruoyu): Deterministic and quick on MiniCPM-o, sent only where declared.
WARMUP_SAMPLING = {"greedy": True, "force_listen_count": 0}
SMPLX_REPO = "m-hamza-mughal/miburi-release-assets"
SMPLX_FILE = "smplx_2020/smplx/SMPLX_NEUTRAL_2020.npz"
# Note (Junnan Li): SMPL-X stores its 300 shape components before the expression ones, of which MIBURI drives the first 100.
SMPLX_EXPRESSION_COMPONENTS = slice(300, 400)


async def warmup(api_base: str) -> None:
    """Exercise audio, vision and speech before accepting browser sessions."""
    reference = load_reference("assets/minicpmo/ref_audio/ref_en_dlc_1.wav")
    reference_samples = np.frombuffer(base64.b64decode(reference["data"]), dtype="<f4")
    image = io.BytesIO()
    Image.new("RGB", (448, 448), "white").save(image, format="JPEG")
    async with ClientSession() as client:
        async with client.get(f"{api_base}/v1/realtime/capabilities") as response:
            response.raise_for_status()
            capabilities = await response.json()
        if not capabilities.get("native_full_duplex"):
            logger.info(
                f"Skipping warmup: {capabilities['interaction']} deployments "
                "generate through their own services"
            )
            return
        else:
            pass
        if any(
            port["modality"] == "video"
            for port in capabilities.get("plugin_output_ports", [])
        ):
            logger.info(
                "Skipping warmup: it sends one camera frame, and a deployment "
                "that answers with video takes every frame of a unit"
            )
            return
        else:
            pass
        input_rate_hz = capabilities["input_audio_format"]["rate"]
        divisor = math.gcd(REFERENCE_SAMPLE_RATE_HZ, input_rate_hz)
        input_rate_samples = resample_poly(
            reference_samples,
            input_rate_hz // divisor,
            REFERENCE_SAMPLE_RATE_HZ // divisor,
        )
        audio = np.zeros(8 * input_rate_hz, dtype="<i2")
        speech_sample_count = min(len(input_rate_samples), 4 * input_rate_hz)
        audio[:speech_sample_count] = np.clip(
            input_rate_samples[:speech_sample_count] * 32767, -32768, 32767
        ).astype("<i2")
        extension = {
            "sampling": {
                name: value
                for name, value in WARMUP_SAMPLING.items()
                if name in capabilities["sampling_parameters"]
            }
        }
        if capabilities["supports_reference_audio"]:
            reference_wav = io.BytesIO()
            sf.write(
                reference_wav,
                reference_samples,
                REFERENCE_SAMPLE_RATE_HZ,
                format="WAV",
                subtype="PCM_16",
            )
            extension["reference_audio"] = {
                "media_type": "audio/wav",
                "data": base64.b64encode(reference_wav.getvalue()).decode(),
            }
        else:
            pass
        modes = (
            (False, True) if "image" in capabilities["input_modalities"] else (False,)
        )
        for with_image in modes:
            mode = "video" if with_image else "audio"
            logger.info(f"Warming up {mode} conversation and speech generation")
            received_audio = False
            drained = False
            async with asyncio.timeout(180):
                async with client.ws_connect(
                    f"{api_base}/v1/realtime", max_msg_size=16 * 1024 * 1024
                ) as websocket:
                    async for message in websocket:
                        if message.type != WSMsgType.TEXT:
                            raise RuntimeError(
                                f"Warmup connection ended: {message.type}"
                            )
                        else:
                            event = json.loads(message.data)
                        kind = event["type"]
                        if kind == "session.created":
                            await websocket.send_json(
                                {
                                    "type": "session.update",
                                    "event_id": "warmup-config",
                                    "session": {
                                        "instructions": "You are a helpful voice assistant. Reply briefly to what you hear.",
                                        "output_modalities": ["audio"],
                                        "sglang": extension,
                                    },
                                }
                            )
                        elif kind == "session.updated":
                            if with_image:
                                await websocket.send_json(
                                    {
                                        "type": "sglang.input_image.append",
                                        "event_id": "warmup-image",
                                        "image": base64.b64encode(
                                            image.getvalue()
                                        ).decode(),
                                        "sglang": {"t_ms": 0},
                                    }
                                )
                            else:
                                pass
                            for sequence, offset in enumerate(
                                range(0, len(audio), 1280)
                            ):
                                await websocket.send_json(
                                    {
                                        "type": "input_audio_buffer.append",
                                        "event_id": f"warmup-audio-{sequence}",
                                        "audio": base64.b64encode(
                                            audio[offset : offset + 1280].tobytes()
                                        ).decode(),
                                        "sglang": {
                                            "seq": sequence,
                                            "t_start_ms": offset * 1000 / input_rate_hz,
                                        },
                                    }
                                )
                            await websocket.send_json(
                                {
                                    "type": "sglang.input_audio.end",
                                    "event_id": "warmup-end",
                                }
                            )
                        elif kind == "response.output_audio.delta":
                            received_audio = received_audio or bool(event["delta"])
                        elif kind == "sglang.input_audio.drained":
                            drained = True
                            await websocket.send_json(
                                {"type": "session.close", "event_id": "warmup-close"}
                            )
                        elif kind == "session.closed":
                            break
                        elif kind == "error":
                            raise RuntimeError(f"Warmup failed: {event['error']}")
                        else:
                            pass
            if not received_audio or not drained:
                raise RuntimeError(f"{mode} warmup did not complete speech generation")
            else:
                logger.info(f"{mode} warmup complete")


@lru_cache(maxsize=16)
def load_reference(relative_path: str) -> dict:
    audio, rate = sf.read(ROOT / relative_path, dtype="float32", always_2d=True)
    divisor = math.gcd(rate, REFERENCE_SAMPLE_RATE_HZ)
    samples = resample_poly(
        audio.mean(axis=1), REFERENCE_SAMPLE_RATE_HZ // divisor, rate // divisor
    )
    return {
        "data": base64.b64encode(samples.astype("<f4").tobytes()).decode(),
        "name": Path(relative_path).name,
        "duration": len(samples) / REFERENCE_SAMPLE_RATE_HZ,
    }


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


def create_app(
    api_base: str,
    model_name: str | None = None,
    preset_root: Path = DEFAULT_PRESET_ROOT,
) -> web.Application:
    app = web.Application()

    async def prepare(application: web.Application) -> None:
        await warmup(api_base)

    app.on_startup.append(prepare)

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

    async def realtime(request: web.Request) -> web.WebSocketResponse:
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

                    tasks = [
                        asyncio.create_task(send_input()),
                        asyncio.create_task(receive_output()),
                    ]
                    try:
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for task in tasks:
                            task.cancel()
                        results = await asyncio.gather(*tasks, return_exceptions=True)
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

    app.router.add_get("/v1/realtime/capabilities", capabilities)
    app.router.add_get("/v1/realtime", realtime)
    app.router.add_get("/", index)

    presets = {}
    for mode in ("audio_duplex", "omni"):
        presets[mode] = []
        for path in sorted((preset_root / mode).glob("*.yaml")):
            preset = yaml.safe_load(path.read_text())
            reference_path = preset.pop("ref_audio_path", None)
            if reference_path:
                preset["ref_audio"] = {
                    "path": reference_path,
                    "name": Path(reference_path).name,
                    "data": None,
                }
            presets[mode].append(preset)
        presets[mode].sort(key=lambda preset: preset.get("order", 999))

    async def list_presets(request: web.Request) -> web.Response:
        return web.json_response(presets)

    async def preset_audio(request: web.Request) -> web.Response:
        preset = next(
            (
                entry
                for entry in presets.get(request.match_info["mode"], [])
                if entry["id"] == request.match_info["preset_id"]
            ),
            None,
        )
        if preset is None:
            raise web.HTTPNotFound()
        if "ref_audio" not in preset:
            return web.json_response({})
        reference = await asyncio.to_thread(load_reference, preset["ref_audio"]["path"])
        return web.json_response({"ref_audio": reference})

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

    app.router.add_get("/orb", index)
    app.router.add_get("/api/presets", list_presets)
    app.router.add_get("/api/smplx_body", smplx_body)
    app.router.add_get("/api/presets/{mode}/{preset_id}/audio", preset_audio)
    if model_name is not None:

        async def deployment_config(request: web.Request) -> web.Response:
            source = (FRONTEND / "orb" / "config.js").read_text()
            return web.Response(
                text=source
                + "\nwindow.DEMO_MODEL_NAME = "
                + json.dumps(model_name)
                + ";\n",
                content_type="application/javascript",
            )

        app.router.add_get("/static/orb/config.js", deployment_config)
    else:
        pass

    async def video_frame_module(request: web.Request) -> web.FileResponse:
        return web.FileResponse(SHARED_VIDEO_FRAME_MODULE)

    app.router.add_get("/static/orb/video_frame.js", video_frame_module)
    app.router.add_static("/static/", FRONTEND)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-name", default=None)
    parser.add_argument(
        "--preset-root",
        type=Path,
        default=DEFAULT_PRESET_ROOT,
        help="directory of <mode>/*.yaml presets, whose first is the page's default",
    )
    args = parser.parse_args()
    web.run_app(
        create_app(args.api_base.rstrip("/"), args.model_name, args.preset_root),
        host=args.host,
        port=args.port,
    )
