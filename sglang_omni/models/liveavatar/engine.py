# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Alibaba-Quark/LiveAvatar, Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0.

from __future__ import annotations

import io
import logging
import queue
import random
import socket
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file

from sglang_omni.models.liveavatar.model import (
    AUDIO_FEATURE_HZ,
    AUDIO_SAMPLE_RATE_HZ,
    BLOCK_FRAMES,
    DTYPE,
    LATENT_CHANNELS,
    MOTION_FRAMES,
    REF_DISTANCE,
    REF_FRAME,
    VAE_MEAN,
    VAE_REPO,
    VAE_REVISION,
    VAE_STD,
    AudioFeatures,
    Grid,
    LiveAvatarDiT,
    RopeTable,
    StepCache,
    encode_prompt,
    load_dit,
)

logger = logging.getLogger(__name__)

FPS = 25
STEPS = 4
FRAMES_PER_BLOCK = 4 * BLOCK_FRAMES
BLOCKS_PER_CLIP = 4
# Note (Junnan Li): Live Avatar's decoder drops the first 3 frames of a Session's first block; the block keeps its 12 frames by holding the first kept one.
FIRST_BLOCK_DROPPED_FRAMES = 3
# Note (Junnan Li): the decoder is primed on the first 7 motion latents, as the authors' streaming code does before a Session's first block.
DECODER_PRIME_LATENTS = 7
SHIFT = 3.0
TRAIN_TIMESTEPS = 1000
HEADER = 4
JPEG_THREADS = 12


@dataclass(frozen=True)
class EngineSettings:
    picture: np.ndarray
    prompt: str
    seed: int
    fp8: bool
    compile: bool
    context_samples: int
    lookahead_samples: int
    jpeg_quality: int
    devices: tuple[int, ...]

    @property
    def window_samples(self) -> int:
        return (
            self.context_samples
            + FRAMES_PER_BLOCK * AUDIO_SAMPLE_RATE_HZ // FPS
            + self.lookahead_samples
        )

    @property
    def grid(self) -> Grid:
        height, width = self.picture.shape[:2]
        return Grid(rows=height // 16, cols=width // 16)


def feature_index(settings: EngineSettings) -> list[int]:
    return [
        round(
            (settings.context_samples / AUDIO_SAMPLE_RATE_HZ + frame / FPS)
            * AUDIO_FEATURE_HZ
        )
        for frame in range(FRAMES_PER_BLOCK)
    ]


class Vae:
    def __init__(self, device: torch.device) -> None:
        from sglang.multimodal_gen.configs.models.vaes.wanvae import WanVAEConfig
        from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan

        self.vae = AutoencoderKLWan(
            WanVAEConfig(
                use_parallel_encode=False,
                use_parallel_decode=False,
                use_parallel_tiling=False,
            )
        )
        self.vae.load_state_dict(
            load_file(
                Path(
                    snapshot_download(
                        VAE_REPO, revision=VAE_REVISION, allow_patterns=["vae/*"]
                    )
                )
                / "vae"
                / "diffusion_pytorch_model.safetensors"
            ),
            strict=True,
        )
        self.vae.to(device=device, dtype=DTYPE).eval().requires_grad_(False)
        shape = (1, LATENT_CHANNELS, 1, 1, 1)
        self.mean = torch.tensor(VAE_MEAN, dtype=DTYPE, device=device).view(shape)
        self.inv_std = (1.0 / torch.tensor(VAE_STD, dtype=DTYPE, device=device)).view(
            shape
        )

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        mu = self.vae.encode(pixels).mean
        return ((mu - self.mean) * self.inv_std).float()

    def reset(self) -> None:
        self.vae.reset_causal_decode_state()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.vae.causal_decode(latents / self.inv_std + self.mean)


def reference_latents(
    settings: EngineSettings, vae: Vae, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    pixels = torch.from_numpy(settings.picture).permute(2, 0, 1).float() / 255.0
    pixels = (pixels * 2 - 1.0)[None, :, None].to(device=device, dtype=DTYPE)
    with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
        ref = vae.encode(pixels)
        motion = vae.encode(pixels.repeat(1, 1, MOTION_FRAMES, 1, 1))
    return ref, motion


def block_noise(
    settings: EngineSettings, clip: int, device: torch.device
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(settings.seed + clip)
    grid = settings.grid
    return torch.randn(
        LATENT_CHANNELS,
        BLOCKS_PER_CLIP * BLOCK_FRAMES,
        grid.rows * 2,
        grid.cols * 2,
        dtype=DTYPE,
        device=device,
        generator=generator,
    )


class Denoiser:
    def __init__(
        self,
        settings: EngineSettings,
        model: LiveAvatarDiT,
        context: torch.Tensor,
        ref: torch.Tensor,
        motion: torch.Tensor,
        steps: list[int],
        device: torch.device,
    ) -> None:
        self.settings = settings
        self.model = model
        self.forward = torch.compile(model) if settings.compile else model
        self.device = device
        self.grid = settings.grid
        self.rope = RopeTable(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
            self.context = model.embed_text(context)
        self.first_ref = ref
        self.ref = ref
        self.motion = motion
        self.steps = steps
        tokens = BLOCKS_PER_CLIP * BLOCK_FRAMES * self.grid.frame_tokens
        self.caches = {step: StepCache(tokens, device) for step in steps}
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=TRAIN_TIMESTEPS, shift=SHIFT
        )
        scheduler.set_timesteps(STEPS, device=device)
        self.timesteps = scheduler.timesteps
        self.sigmas = scheduler.sigmas
        self.rngs: dict[int, random.Random] = {}

    def reset(self) -> None:
        self.ref = self.first_ref
        self.rngs = {
            step: random.Random(self.settings.seed * STEPS + step)
            for step in self.steps
        }

    def prefill(self, step: int) -> None:
        self.model.prefill(
            self.ref[0],
            self.motion[0],
            self.context,
            self.caches[step],
            self.rope,
            self.grid,
        )

    def denoise(
        self, step: int, latents: torch.Tensor, audio: torch.Tensor, block: int
    ) -> torch.Tensor:
        cache = self.caches[step]
        block_tokens = BLOCK_FRAMES * self.grid.frame_tokens
        frame = block * BLOCK_FRAMES
        start = block * block_tokens
        slot = start % cache.tokens
        active = cache.tokens if start >= cache.tokens else start + block_tokens
        distance = self.rngs[step].randint(*REF_DISTANCE)
        rows, cols = self.grid.rows, self.grid.cols
        cos, sin = self.rope.rotation(
            [
                self.rope.group(
                    (frame, 0, 0),
                    (frame + BLOCK_FRAMES, rows, cols),
                    (BLOCK_FRAMES, rows, cols),
                )
            ]
        )
        cond_cos, cond_sin = self.model.cond_rotation(
            self.rope,
            self.grid,
            REF_FRAME + max(0, frame - (REF_FRAME - distance)),
        )
        t = self.timesteps[step]
        prediction = self.forward(
            latents,
            t,
            audio,
            self.context,
            cache.layers,
            slot,
            active,
            cos,
            sin,
            cond_cos,
            cond_sin,
        )
        # Note (Junnan Li): FlowMatchEulerDiscreteScheduler.step for this step, which each GPU takes on its own.
        return (
            latents.float() + (self.sigmas[step + 1] - self.sigmas[step]) * prediction
        ).to(prediction.dtype)


class Decoder:
    def __init__(
        self,
        settings: EngineSettings,
        vae: Vae,
        motion: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.vae = vae
        self.decode = (
            torch.compile(self.vae.decode) if settings.compile else self.vae.decode
        )
        self.motion = motion.to(device=device, dtype=DTYPE)

    def reset(self) -> None:
        self.vae.reset()
        self.vae.decode(self.motion[:, :, :DECODER_PRIME_LATENTS])

    def frames(self, latents: torch.Tensor, block: int) -> np.ndarray:
        image = self.decode(latents[None])[:, :, -FRAMES_PER_BLOCK:]
        if block == 0:
            image = image[:, :, FIRST_BLOCK_DROPPED_FRAMES:]
            image = torch.cat(
                [
                    image[:, :, :1].repeat(1, 1, FIRST_BLOCK_DROPPED_FRAMES, 1, 1),
                    image,
                ],
                dim=2,
            )
        else:
            pass
        return (
            ((image[0].float() + 1) * 127.5)
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(frame).save(out, format="JPEG", quality=quality)
    return out.getvalue()


class Rank:
    def __init__(
        self,
        rank: int,
        settings: EngineSettings,
        jobs: mp.Queue,
        results: mp.Queue,
        vae: Vae,
    ) -> None:
        self.rank = rank
        self.settings = settings
        self.jobs = jobs
        self.results = results
        self.device = torch.device("cuda", settings.devices[rank])
        self.grid = settings.grid
        self.latent_shape = (
            LATENT_CHANNELS,
            BLOCK_FRAMES,
            self.grid.rows * 2,
            self.grid.cols * 2,
        )
        self.audio_shape = (1, 25, 1024, FRAMES_PER_BLOCK)
        self.gloo = dist.new_group(backend="gloo", timeout=timedelta(days=7))
        self.is_decoder = rank == STEPS
        ref, motion = reference_latents(settings, vae, self.device)
        context = self.share_context()
        if self.is_decoder:
            self.decoder = Decoder(settings, vae, motion, self.device)
        else:
            del vae
            model = load_dit(self.device, fp8=settings.fp8)
            self.denoiser = Denoiser(
                settings, model, context, ref, motion, [rank], self.device
            )
        if rank == 0:
            self.audio = AudioFeatures(self.device)
            self.index = feature_index(settings)
        else:
            pass
        self.pending_ref: list = []
        self.owes_ref = False
        self.tag = -1
        torch.cuda.empty_cache()

    def share_context(self) -> torch.Tensor:
        length = torch.zeros(1, dtype=torch.int64, device=self.device)
        if self.rank == 0:
            context = encode_prompt(self.settings.prompt, self.device)
            length[0] = context.shape[0]
        else:
            pass
        dist.broadcast(length, src=0)
        if self.rank != 0:
            context = torch.empty(int(length), 4096, dtype=DTYPE, device=self.device)
        else:
            pass
        dist.broadcast(context, src=0)
        return context

    def send(
        self, header: list[int], latents: torch.Tensor, audio: torch.Tensor
    ) -> None:
        dst = self.rank + 1
        dist.send(torch.tensor(header, dtype=torch.int64, device=self.device), dst)
        dist.send(latents.contiguous(), dst)
        if dst < STEPS:
            dist.send(audio, dst)
        else:
            pass

    def receive(self) -> tuple[list[int], torch.Tensor, torch.Tensor | None]:
        src = self.rank - 1
        header = torch.empty(HEADER, dtype=torch.int64, device=self.device)
        dist.recv(header, src)
        latents = torch.empty(self.latent_shape, dtype=DTYPE, device=self.device)
        dist.recv(latents, src)
        audio = None
        if not self.is_decoder:
            audio = torch.empty(self.audio_shape, dtype=DTYPE, device=self.device)
            dist.recv(audio, src)
        else:
            pass
        return header.tolist(), latents, audio

    def receive_ref(self) -> None:
        cpu = torch.empty((1, LATENT_CHANNELS, 1, *self.latent_shape[2:]), dtype=DTYPE)
        dist.recv(cpu, src=STEPS - 1, group=self.gloo, tag=self.tag % (1 << 30))
        self.denoiser.ref = cpu.to(self.device)
        self.owes_ref = False

    def reset(self, tag: int) -> None:
        if self.is_decoder:
            self.decoder.reset()
        else:
            if self.rank < STEPS - 1 and self.owes_ref:
                # Note (Junnan Li): the previous Session's first block sent a sink this rank never needed, so it is still on the wire.
                self.receive_ref()
            else:
                pass
            for work, _ in self.pending_ref:
                work.wait()
            self.pending_ref = []
            self.denoiser.reset()
        self.tag = tag
        self.owes_ref = False

    def step(
        self, latents: torch.Tensor, audio: torch.Tensor, block: int
    ) -> torch.Tensor:
        denoiser = self.denoiser
        clip, index = divmod(block, BLOCKS_PER_CLIP)
        if index == 0 and clip in (0, 1):
            if clip == 1 and self.rank < STEPS - 1:
                self.receive_ref()
            elif clip == 1:
                denoiser.ref = self.own_ref
            else:
                pass
            denoiser.prefill(self.rank)
        else:
            pass
        latents = denoiser.denoise(self.rank, latents, audio, block)
        if block == 0 and self.rank == STEPS - 1:
            # Note (Junnan Li): the first block's clean first frame becomes the sink from the second clip on, as in the authors' streaming code.
            self.own_ref = latents[None, :, 0:1].contiguous()
            cpu = self.own_ref.cpu()
            for peer in range(STEPS - 1):
                self.pending_ref.append(
                    (
                        dist.isend(
                            cpu, dst=peer, group=self.gloo, tag=self.tag % (1 << 30)
                        ),
                        cpu,
                    )
                )
        elif block == 0:
            self.owes_ref = True
        else:
            pass
        return latents

    def encode_speech(self, speech: np.ndarray) -> torch.Tensor:
        features = self.audio(speech)
        index = torch.tensor(
            [min(i, features.shape[1] - 1) for i in self.index], device=features.device
        )
        return (
            features[:, index]
            .permute(0, 2, 1)
            .unsqueeze(0)
            .to(self.device, DTYPE)
            .contiguous()
        )

    def run(self) -> None:
        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
            if self.rank == 0:
                self.run_first()
            elif self.is_decoder:
                self.run_decoder()
            else:
                self.run_middle()

    def run_first(self) -> None:
        noise = None
        while True:
            job = self.jobs.get()
            if job is None:
                return
            else:
                tag, block, job_id, speech = job
            if block == 0:
                self.reset(tag)
            else:
                pass
            clip, index = divmod(block, BLOCKS_PER_CLIP)
            if index == 0 or noise is None:
                noise = block_noise(self.settings, clip, self.device)
            else:
                pass
            audio = self.encode_speech(speech)
            latents = noise[:, index * BLOCK_FRAMES : (index + 1) * BLOCK_FRAMES]
            latents = self.step(latents.contiguous(), audio, block)
            self.send([tag, block, job_id, 0], latents, audio)

    def run_middle(self) -> None:
        while True:
            (tag, block, job_id, _), latents, audio = self.receive()
            if block == 0:
                self.reset(tag)
            else:
                pass
            latents = self.step(latents, audio, block)
            self.send([tag, block, job_id, 0], latents, audio)

    def run_decoder(self) -> None:
        encoder = ThreadPoolExecutor(max_workers=JPEG_THREADS)
        quality = self.settings.jpeg_quality
        while True:
            (tag, block, job_id, _), latents, _ = self.receive()
            if block == 0:
                self.reset(tag)
            else:
                pass
            frames = self.decoder.frames(latents, block)
            jpegs = list(encoder.map(lambda frame: encode_jpeg(frame, quality), frames))
            self.results.put((job_id, jpegs, None))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_rank(
    rank: int,
    world: int,
    port: int,
    settings: EngineSettings,
    jobs: mp.Queue,
    results: mp.Queue,
) -> None:
    torch.cuda.set_device(settings.devices[rank])
    try:
        # Note (Junnan Li): SGLang's Wan VAE looks up its own sequence-parallel group when torch.distributed is up, so it is built before the process group.
        vae = Vae(torch.device("cuda", settings.devices[rank]))
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world,
            timeout=timedelta(days=7),
            device_id=torch.device("cuda", settings.devices[rank]),
        )
        worker = Rank(rank, settings, jobs, results, vae)
        del vae
        dist.barrier()
        results.put(("ready", rank, None))
        worker.run()
    except BaseException:
        results.put(("error", rank, traceback.format_exc()))
        raise


class LiveAvatarEngine:
    def __init__(self, settings: EngineSettings, startup_timeout_s: float) -> None:
        world = STEPS + 1
        if len(settings.devices) != world:
            raise ValueError(
                f"Live Avatar runs four denoising GPUs and a decoding GPU, {world} in all, not {len(settings.devices)}"
            )
        else:
            pass
        context = mp.get_context("spawn")
        self.jobs = context.Queue()
        self.results = context.Queue()
        port = free_port()
        self.processes = [
            context.Process(
                target=run_rank,
                args=(rank, world, port, settings, self.jobs, self.results),
                name=f"liveavatar-rank{rank}",
                daemon=True,
            )
            for rank in range(world)
        ]
        for process in self.processes:
            process.start()
        ready = set()
        deadline = time.monotonic() + startup_timeout_s
        while len(ready) < world:
            try:
                kind, rank, detail = self.results.get(
                    timeout=max(1.0, deadline - time.monotonic())
                )
            except queue.Empty:
                self.close()
                raise TimeoutError(
                    f"Live Avatar's GPU processes were not ready in {startup_timeout_s:.0f} s"
                ) from None
            if kind == "error":
                self.close()
                raise RuntimeError(
                    f"Live Avatar rank {rank} failed to start:\n{detail}"
                )
            else:
                ready.add(rank)
        self.lock = threading.Lock()
        self.pending: dict[int, Future] = {}
        self.next_job = 0
        self.tag = 0
        self.block = 0
        self.error: BaseException | None = None
        threading.Thread(
            target=self.collect, name="liveavatar-results", daemon=True
        ).start()

    def submit(self, new_session: bool, speech: np.ndarray) -> Future:
        future: Future = Future()
        with self.lock:
            if self.error is not None:
                future.set_exception(self.error)
                return future
            else:
                pass
            if new_session:
                self.tag += 1
                self.block = 0
            else:
                pass
            job_id = self.next_job
            self.next_job += 1
            self.pending[job_id] = future
            self.jobs.put((self.tag, self.block, job_id, speech.astype(np.float32)))
            self.block += 1
        return future

    def collect(self) -> None:
        while True:
            kind, payload, detail = self.results.get()
            if kind == "error":
                error = RuntimeError(f"Live Avatar rank {payload} failed:\n{detail}")
                with self.lock:
                    self.error = error
                    pending, self.pending = self.pending, {}
                for future in pending.values():
                    future.set_exception(error)
                return
            else:
                with self.lock:
                    future = self.pending.pop(kind)
                future.set_result(payload)

    def close(self) -> None:
        self.jobs.put(None)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
            else:
                pass


__all__ = [
    "EngineSettings",
    "FPS",
    "FRAMES_PER_BLOCK",
    "LiveAvatarEngine",
    "STEPS",
    "encode_jpeg",
]
