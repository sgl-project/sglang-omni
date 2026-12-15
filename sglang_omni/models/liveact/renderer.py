# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from sglang.srt.utils import kill_itself_when_parent_died
from torchvision.io import encode_jpeg

from sglang_omni.models.liveact.model import (
    DEFAULT_PROMPT,
    SAMPLE_RATE_HZ,
    SEED,
    WINDOW_FRAMES,
    AvatarEncoding,
    LiveActModel,
    LiveActState,
    portrait_pixels,
)
from sglang_omni.models.liveact.node import (
    AVATAR_SETTINGS,
    CHUNK_FRAMES,
    CHUNK_MS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FPS,
    LOOKAHEAD_FRAMES,
    T5Device,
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
from sglang_omni.utils.device import device_guard, resolve_device_spec
from sglang_omni.utils.process import terminate_gpu_worker

logger = logging.getLogger(__name__)

FRAME_SAMPLES = SAMPLE_RATE_HZ // FPS
GEOMETRY = ChunkGeometry(
    fps=FPS,
    chunk_frames=CHUNK_FRAMES,
    context_samples=(WINDOW_FRAMES - CHUNK_FRAMES) * FRAME_SAMPLES,
    lookahead_samples=LOOKAHEAD_FRAMES * FRAME_SAMPLES,
)
JPEG_QUALITY = 80
# Note (Junnan Li): The first chunk compiles a block that keeps the memory, and block 0 unless priming did; the second a block that updates it.
WARMUP_CHUNKS = 2
# Note (Junnan Li): The authors' two-GPU code splits a block over at most two GPUs.
MAX_GPUS = 2
FOLLOWER_EXIT_TIMEOUT_S = 5.0


@dataclass(frozen=True, kw_only=True)
class FirstStateStep:
    """The step every GPU runs when a Session opens."""

    seed: int
    avatar: AvatarEncoding | None


@dataclass(frozen=True, kw_only=True)
class RenderStep:
    """The step every GPU runs for a chunk."""

    state: LiveActState
    speech: np.ndarray


def load_model(
    device: torch.device,
    group: dist.ProcessGroup | None,
    image: str,
    width: int,
    height: int,
    prompt: str,
    fp8: bool,
    prime: bool,
    t5_device: T5Device,
    clip_offload: bool,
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
            t5_device=t5_device,
            clip_offload=clip_offload,
        )
        model.compile()
    return model


def init_group(
    rank: int, world: int, store: dist.TCPStore, device: torch.device
) -> None:
    torch.cuda.set_device(device)
    # note (ratish): Two ranks gain nothing from NVLink SHARP, and NCCL fails to set it up where the stage holds some of a machine's GPUs.
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    dist.init_process_group(
        "nccl", store=store, rank=rank, world_size=world, device_id=device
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
    t5_device: T5Device,
    clip_offload: bool,
    conn: Connection,
) -> None:
    # note (ratish): A stage process that is killed sends its followers nothing, so each ends with it.
    kill_itself_when_parent_died()
    device = torch.device("cuda", gpu)
    init_group(rank, world, dist.TCPStore("127.0.0.1", port, is_master=False), device)
    model = load_model(
        device,
        dist.group.WORLD,
        image,
        width,
        height,
        prompt,
        fp8,
        prime,
        t5_device,
        clip_offload,
    )
    # Note (Junnan Li): This GPU drops the encoders it loaded for the stage's prompt and portrait, so their memory goes back.
    torch.cuda.empty_cache()
    while (step := conn.recv()) is not None:
        if isinstance(step, FirstStateStep):
            model.first_state(step.seed, step.avatar)
        else:
            model.render(step.state, step.speech)
    dist.destroy_process_group()


def watch_follower(process: BaseProcess, is_closing: threading.Event) -> None:
    process.join()
    if is_closing.is_set():
        pass
    else:
        # note (ratish): The first GPU waits inside a step, or the load, for the process that left and would never come back, so the stage process ends and the server sees it.
        logger.critical(
            f"liveact process {process.pid} of another GPU exited with code {process.exitcode}; the stage stops"
        )
        terminate_gpu_worker()


class LiveActRenderer(ChunkRenderer):
    # note (ratish): The KV caches, the compressed memory and the decoder's causal cache stay in the model, about 40 GB that no state can hand back.
    can_render_again = False
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self,
        model: LiveActModel,
        followers: list[tuple[BaseProcess, Connection]],
        is_closing: threading.Event,
    ) -> None:
        self.model = model
        # Note (Junnan Li): The other GPUs' processes run every chunk's steps with this one.
        self.followers = followers
        self.geometry = GEOMETRY
        # Note (Junnan Li): A thread's first chunk on the GPU pays its setup, so every chunk runs on the thread the warm-up ran on.
        # note (ratish): The thread also sends each step to the other GPUs as it starts it, so they run the steps in this GPU's order.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = b""
        self.is_closing = is_closing

    def tell_followers(self, step: FirstStateStep | RenderStep) -> None:
        if self.is_closing.is_set():
            # note (ratish): The stop already went to the other GPUs, so a step taken just before it starts on none.
            raise RuntimeError("the liveact stage is closing")
        else:
            for _, connection in self.followers:
                connection.send(step)

    def stop_after_failed_step(self) -> None:
        # note (ratish): A step that fails on this GPU leaves the others inside it, so a stage on several GPUs ends where one GPU fails its Session and serves on.
        if self.followers:
            logger.exception("a liveact step failed on the first GPU; the stage stops")
            terminate_gpu_worker()
        else:
            pass

    def prepare(self, settings: SessionSettings) -> LiveActState:
        seed = SEED if settings.seed is None else settings.seed
        with device_guard(self.model.device):
            if settings.image is None and settings.prompt is None:
                avatar = None
            else:
                avatar = self.model.encode_avatar(settings.image, settings.prompt)
            # Note (Junnan Li): Only this GPU encodes avatars, so the others are sent the first-state step after the encoding, in order with the steps sent meanwhile.
            self.tell_followers(FirstStateStep(seed=seed, avatar=avatar))
            try:
                return self.model.first_state(seed, avatar)
            except Exception:
                self.stop_after_failed_step()
                raise

    def prepare_state(self, settings: SessionSettings) -> Future[LiveActState]:
        return self.device_thread.submit(self.prepare, settings)

    def render_jpegs(
        self, state: LiveActState, speech: np.ndarray
    ) -> tuple[LiveActState, list[bytes]]:
        if state.session != self.model.session:
            # note (ratish): The model's memory is the Session's that opened last, so a chunk of one that closed is refused before any GPU starts it.
            raise RuntimeError("the chunk's Session is not the one the model holds")
        else:
            self.tell_followers(RenderStep(state=state, speech=speech))
        with device_guard(self.model.device):
            try:
                next_state, frames = self.model.render(state, speech)
            except Exception:
                self.stop_after_failed_step()
                raise
            assert frames is not None
            jpegs = encode_jpeg(list(frames), quality=JPEG_QUALITY)
            sizes = [jpeg.numel() for jpeg in jpegs]
            data = torch.cat(jpegs).cpu().numpy()
        offsets = np.cumsum([0, *sizes])
        return next_state, [
            data[start:end].tobytes() for start, end in zip(offsets[:-1], offsets[1:])
        ]

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        """The stage's idle picture, or the Session's own picture framed as its portrait is."""
        if settings.image is None:
            return self.idle_picture
        else:
            pixels = portrait_pixels(
                Image.open(io.BytesIO(settings.image)),
                self.model.width,
                self.model.height,
            )
            picture = ((pixels[0, :, 0] + 1) * 127.5).round().to(torch.uint8)
            return encode_jpeg(picture, quality=JPEG_QUALITY).numpy().tobytes()

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[LiveActState, list[bytes]]:
        assert isinstance(state, LiveActState)
        return self.device_thread.submit(self.render_jpegs, state, speech).result()

    def stop_followers(self) -> None:
        # note (ratish): Set here, after the step before it, so a process that dies inside that step still ends the stage.
        self.is_closing.set()
        for _, connection in self.followers:
            connection.send(None)
        # Note (Junnan Li): A follower's destroy_process_group returns only once this one's has, so the group goes first.
        if self.followers:
            dist.destroy_process_group()
        else:
            pass

    def close(self) -> None:
        # note (ratish): The stop is a step of its own on the device thread, so a chunk being rendered ends on every GPU first.
        self.device_thread.submit(self.stop_followers).result()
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
    t5_device: T5Device = "cpu",
    clip_offload: bool = False,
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
    is_closing = threading.Event()
    if len(gpus) > 1:
        # note (ratish): The store holds its port from here on, so no other process takes it before the followers connect.
        store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
        port = store.port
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
                    t5_device,
                    clip_offload,
                    child,
                ),
                daemon=True,
            )
            process.start()
            threading.Thread(
                target=watch_follower, args=(process, is_closing), daemon=True
            ).start()
            followers.append((process, parent))
        init_group(0, len(gpus), store, device)
        model = load_model(
            device,
            dist.group.WORLD,
            image,
            width,
            height,
            prompt,
            fp8,
            prime,
            t5_device,
            clip_offload,
        )
    else:
        model = load_model(
            device,
            None,
            image,
            width,
            height,
            prompt,
            fp8,
            prime,
            t5_device,
            clip_offload,
        )
    renderer = LiveActRenderer(model, followers, is_closing)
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
            # Note (Junnan Li): A chunk takes most of its length to render, so a reply's second chunk is on time only if its first starts on the reply's first frame.
            should_start_chunk_at_reply=True,
        ),
        max_open_sessions=1,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            renderer.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = [
    "GEOMETRY",
    "FirstStateStep",
    "LiveActRenderer",
    "RenderStep",
    "create_scheduler",
]
