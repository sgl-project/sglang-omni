# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from torchvision.io import encode_jpeg

from sglang_omni.models.liveact.model import (
    DEFAULT_PROMPT,
    SAMPLE_RATE_HZ,
    SEED,
    WINDOW_FRAMES,
    LiveActModel,
    LiveActState,
)
from sglang_omni.models.liveact.node import (
    CHUNK_FRAMES,
    CHUNK_MS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FPS,
    LOOKAHEAD_FRAMES,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.connection import find_available_port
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
# Note (Junnan Li): A Session's first chunk compiles the graphs of a block that keeps the memory, and of block 0 unless priming did, and the second those of every later chunk, which update it.
WARMUP_CHUNKS = 2
# Note (Junnan Li): the memory follows the authors' two-GPU code, which splits a block's frames between two GPUs.
MAX_GPUS = 2
FOLLOWER_EXIT_TIMEOUT_S = 5.0


def load_model(
    device: torch.device,
    group: dist.ProcessGroup | None,
    image: str,
    width: int,
    height: int,
    prompt: str,
    fp8: bool,
    prime: bool,
) -> LiveActModel:
    with device_guard(device):
        model = LiveActModel(
            device,
            Image.open(image),
            width=width,
            height=height,
            prompt=prompt,
            group=group,
            fp8=fp8,
            prime=prime,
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
    rank: int,
    world: int,
    port: int,
    gpu: int,
    image: str,
    width: int,
    height: int,
    prompt: str,
    fp8: bool,
    prime: bool,
    conn: Connection,
) -> None:
    device = torch.device("cuda", gpu)
    init_group(rank, world, port, device)
    model = load_model(
        device, dist.group.WORLD, image, width, height, prompt, fp8, prime
    )
    while (message := conn.recv()) is not None:
        method, *args = message
        getattr(model, method)(*args)
    dist.destroy_process_group()


class LiveActRenderer(ChunkRenderer):
    def __init__(
        self, model: LiveActModel, followers: list[tuple[BaseProcess, Connection]]
    ) -> None:
        self.model = model
        # Note (Junnan Li): The other GPUs' processes run every chunk's steps with this one.
        self.followers = followers
        self.geometry = GEOMETRY
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so every chunk runs on the one thread the warm-up primed.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        # Note (Junnan Li): The other GPUs run the steps in the order they are sent, which has to be the order this one runs them.
        self.order = threading.Lock()
        self.idle_picture = b""

    def on_gpus(self, method: str, run: Callable, *args) -> Future:
        with self.order:
            for _, conn in self.followers:
                conn.send((method, *args))
            return self.device_thread.submit(run, *args)

    def render_jpegs(
        self, state: LiveActState, speech: np.ndarray
    ) -> tuple[LiveActState, list[bytes]]:
        with device_guard(self.model.device):
            next_state, frames = self.model.render(state, speech)
            assert frames is not None
            jpegs = encode_jpeg(list(frames), quality=JPEG_QUALITY)
            sizes = [jpeg.numel() for jpeg in jpegs]
            data = torch.cat(jpegs).cpu().numpy()
        offsets = np.cumsum([0, *sizes])
        return next_state, [
            data[start:end].tobytes() for start, end in zip(offsets[:-1], offsets[1:])
        ]

    def first_state(self, seed: int) -> LiveActState:
        with device_guard(self.model.device):
            return self.model.first_state(seed)

    def prepare_state(self, settings: SessionSettings) -> Future[LiveActState]:
        seed = SEED if settings.seed is None else settings.seed
        return self.on_gpus("first_state", self.first_state, seed)

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[LiveActState, list[bytes]]:
        assert isinstance(state, LiveActState)
        next_state, jpegs = self.on_gpus(
            "render", self.render_jpegs, state, speech
        ).result()
        return next_state, jpegs

    def close(self) -> None:
        for _, conn in self.followers:
            conn.send(None)
        # Note (Junnan Li): A follower's destroy_process_group returns only once this one's has, so the group goes first.
        if self.followers:
            dist.destroy_process_group()
        else:
            pass
        for process, _ in self.followers:
            process.join(FOLLOWER_EXIT_TIMEOUT_S)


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
    runtime_gpu_ids: list[int] | None = None,
    fp8: bool = True,
    prime: bool = True,
) -> SessionScheduler:
    device = torch.device(resolve_device_spec(None, gpu_id))
    gpus = runtime_gpu_ids or [device.index]
    if len(gpus) > MAX_GPUS:
        raise ValueError(
            f"the liveact stage runs on at most {MAX_GPUS} GPUs, not runtime_gpu_ids {gpus}"
        )
    else:
        pass
    followers = []
    if len(gpus) > 1:
        port = find_available_port("127.0.0.1")
        context = mp.get_context("spawn")
        for rank, gpu in enumerate(gpus[1:], start=1):
            parent, child = context.Pipe()
            process = context.Process(
                target=follow,
                args=(
                    rank,
                    len(gpus),
                    port,
                    gpu,
                    image,
                    width,
                    height,
                    prompt,
                    fp8,
                    prime,
                    child,
                ),
                daemon=True,
            )
            process.start()
            followers.append((process, parent))
        init_group(0, len(gpus), port, device)
        model = load_model(
            device, dist.group.WORLD, image, width, height, prompt, fp8, prime
        )
    else:
        model = load_model(device, None, image, width, height, prompt, fp8, prime)
    renderer = LiveActRenderer(model, followers)
    silence = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    state = renderer.prepare_state(SessionSettings()).result()
    for index in range(WARMUP_CHUNKS):
        start = time.perf_counter()
        state, pictures = renderer.render(state, silence)
        logger.info(
            f"liveact warm-up chunk {index}: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
        if index == 0:
            renderer.idle_picture = pictures[0]
        else:
            pass
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    scheduler = SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # Note (Junnan Li): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
            # Note (Junnan Li): A chunk renders in most of its 1.6 s, so a reply's second chunk is on time only if its first starts on the reply's first frame.
            start_chunk_at_reply=True,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        scheduler.release_sessions_on_scheduler_stop()
        renderer.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = ["GEOMETRY", "LiveActRenderer", "create_scheduler"]
