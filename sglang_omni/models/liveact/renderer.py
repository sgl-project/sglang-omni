# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from sglang_omni.models.liveact.model import (
    DEFAULT_PROMPT,
    SAMPLE_RATE_HZ,
    WINDOW_FRAMES,
    LiveActModel,
)
from sglang_omni.models.liveact.node import (
    CHUNK_FRAMES,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FPS,
    LOOKAHEAD_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.liveact.session import ChunkGeometry, SpeechVideoHooks
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_device_spec

logger = logging.getLogger(__name__)

FRAME_SAMPLES = SAMPLE_RATE_HZ // FPS
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=(WINDOW_FRAMES - CHUNK_FRAMES) * FRAME_SAMPLES,
    lookahead_samples=LOOKAHEAD_FRAMES * FRAME_SAMPLES,
)
JPEG_QUALITY = 80
# Note (Junnan Li): A Session's first chunk, a later one and one that updates the memory each compile their own graphs.
WARMUP_CHUNKS = 3


def load_model(
    device: torch.device, group: dist.ProcessGroup | None, options: dict
) -> LiveActModel:
    with device_guard(device):
        model = LiveActModel(
            device,
            Image.open(options["image"]),
            width=options["width"],
            height=options["height"],
            prompt=options["prompt"],
            group=group,
        )
    model.compile()
    return model


def init_group(rank: int, world: int, port: int, device: torch.device) -> None:
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        device_id=device,
    )


def follow(
    rank: int, world: int, port: int, gpu: int, options: dict, conn: Connection
) -> None:
    device = torch.device("cuda", gpu)
    init_group(rank, world, port, device)
    model = load_model(device, dist.group.WORLD, options)
    while (message := conn.recv()) is not None:
        with device_guard(device):
            model.render(*message)
    dist.destroy_process_group()


class LiveActRenderer:
    def __init__(self, model: LiveActModel, followers: list[Connection]) -> None:
        self.model = model
        # Note (Junnan Li): The other GPUs' processes run every chunk's steps with this one.
        self.followers = followers
        self.geometry = GEOMETRY
        self.pool = ThreadPoolExecutor(max_workers=CHUNK_FRAMES)
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = b""

    def frames(self, first_frame: int, speech: np.ndarray) -> np.ndarray:
        with device_guard(self.model.device):
            # Note (Junnan Li): The model's caches hold one Session, whose first chunk is its frame 0.
            for conn in self.followers:
                conn.send((first_frame == 0, speech))
            return self.model.render(first_frame == 0, speech)

    def encode(self, frame: np.ndarray) -> bytes:
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="JPEG", quality=JPEG_QUALITY)
        return out.getvalue()

    def render(self, first_frame: int, speech: np.ndarray) -> list[bytes]:
        frames = self.device_thread.submit(self.frames, first_frame, speech).result()
        return list(self.pool.map(self.encode, frames))


def create_scheduler(
    *,
    image: str,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    gpu_id: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    prompt: str = DEFAULT_PROMPT,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
    runtime_gpu_ids: list[int] | None = None,
) -> SessionScheduler:
    device = torch.device(resolve_device_spec(None, gpu_id))
    options = {"image": image, "width": width, "height": height, "prompt": prompt}
    gpus = runtime_gpu_ids or [device.index]
    followers = []
    if len(gpus) > 1:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        context = mp.get_context("spawn")
        for rank, gpu in enumerate(gpus[1:], start=1):
            parent, child = context.Pipe()
            context.Process(
                target=follow,
                args=(rank, len(gpus), port, gpu, options, child),
                daemon=True,
            ).start()
            followers.append(parent)
        init_group(0, len(gpus), port, device)
        model = load_model(device, dist.group.WORLD, options)
    else:
        model = load_model(device, None, options)
    renderer = LiveActRenderer(model, followers)
    silence = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        pictures = renderer.render(index * CHUNK_FRAMES, silence)
        logger.info(
            f"liveact warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
        if index == 0:
            renderer.idle_picture = pictures[0]
        else:
            pass
    return SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_or_chunk_ms(render_lead_ms),
            max_output_lead_ms=max_output_lead_ms,
            tail_ms=tail_ms,
            input_sample_rate_hz=input_sample_rate_hz,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )


__all__ = ["GEOMETRY", "LiveActRenderer", "create_scheduler"]
