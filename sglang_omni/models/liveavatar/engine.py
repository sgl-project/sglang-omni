# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Alibaba-Quark/LiveAvatar, Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0.

from __future__ import annotations

import io
import logging
import os
import threading
import time
import traceback
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing.connection import wait as wait_for_any
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from sglang.multimodal_gen.configs.models.vaes.wanvae import WanVAEConfig
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
from sglang.srt.utils import kill_itself_when_parent_died
from torchvision import transforms
from torchvision.io import encode_jpeg as encode_jpegs_on_gpu

from sglang_omni.models.liveavatar.model import (
    AUDIO_DIM,
    AUDIO_FEATURE_HZ,
    AUDIO_LAYERS,
    AUDIO_SAMPLE_RATE_HZ,
    BLOCK_FRAMES,
    DTYPE,
    LATENT_CHANNELS,
    MOTION_FRAMES,
    REF_FRAME,
    VAE_MEAN,
    VAE_REPO,
    VAE_REVISION,
    VAE_STD,
    AudioFeatures,
    Grid,
    LiveAvatarDiT,
    PromptEncoder,
    RopeTable,
    Shard,
    StepCache,
    load_dit,
    quantize_linears,
)
from sglang_omni.models.liveavatar.node import FPS, FRAMES_PER_BLOCK, STEPS
from sglang_omni.utils.process import exit_without_teardown, terminate_gpu_worker

logger = logging.getLogger(__name__)

BLOCKS_PER_CLIP = 4
# Note (Junnan Li): Live Avatar's decoder drops the first 3 frames of a Session's first block; the block keeps its 12 frames by holding the first kept one.
FIRST_BLOCK_DROPPED_FRAMES = 3
# Note (Junnan Li): the decoder is primed on the first 7 motion latents, as the authors' streaming code does before a Session's first block.
DECODER_PRIME_LATENTS = 7
SHIFT = 3.0
TRAIN_TIMESTEPS = 1000
# Note (Junnan Li): a block's header is its block in the Session, its job and the reference distance of each step.
HEADER = 2 + STEPS
# Note (Junnan Li): What a header holds in place of a block for a step that renders none.
STOP = -1
OPEN_SESSION = -2
# Note (Junnan Li): an idle stage's GPU processes wait for the next block inside a collective, so their timeout outlasts any pause between Sessions.
COLLECTIVE_TIMEOUT = timedelta(days=7)
RANKS_EXIT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class EngineSettings:
    picture: np.ndarray
    prompt: str
    seed: int
    context_samples: int
    lookahead_samples: int
    jpeg_quality: int
    devices: tuple[int, ...]
    fp8: bool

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


@dataclass(frozen=True, kw_only=True)
class SessionJob:
    """What every GPU opens a Session with; a picture or prompt of None is the stage's."""

    image: bytes | None
    prompt: str | None
    seed: int


@dataclass(frozen=True, kw_only=True)
class BlockJob:
    block: int
    job_id: int
    distances: list[int]
    speech: np.ndarray


@dataclass(frozen=True, kw_only=True)
class Avatar:
    """What the DiT renders a Session from: its prompt, its picture and the first clip's attention sink they fill."""

    context: torch.Tensor
    ref: torch.Tensor
    motion: torch.Tensor
    sink: list[list[tuple[torch.Tensor, torch.Tensor]]]


def reference_picture(image: str | BinaryIO, width: int, height: int) -> np.ndarray:
    with Image.open(image) as stored:
        # Note (Junnan Li): A camera stores a picture as its sensor read it and writes which way is up in a tag.
        picture = ImageOps.exif_transpose(stored).convert("RGB")
    return np.array(
        transforms.CenterCrop((height, width))(
            transforms.Resize(min(height, width))(picture)
        )
    )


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
    picture: np.ndarray, vae: Vae, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    pixels = torch.from_numpy(picture).permute(2, 0, 1).float() / 255.0
    pixels = (pixels * 2 - 1.0)[None, :, None].to(device=device, dtype=DTYPE)
    with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
        ref = vae.encode(pixels)
        motion = vae.encode(pixels.repeat(1, 1, MOTION_FRAMES, 1, 1))
    return ref, motion


def block_noise(seed: int, clip: int, grid: Grid, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    # Note (Junnan Li): manual_seed takes 64 bits, which a late clip of a Session with the largest seed would pass.
    generator.manual_seed((seed + clip) % 2**64)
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
        device: torch.device,
        shard: Shard,
    ) -> None:
        self.settings = settings
        self.model = model
        self.forward = torch.compile(model)
        self.device = device
        self.shard = shard
        self.grid = settings.grid
        self.rope = RopeTable(device)
        tokens = BLOCKS_PER_CLIP * BLOCK_FRAMES * self.grid.frame_tokens
        self.caches = [StepCache(tokens, device, shard.heads) for _ in range(STEPS)]
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=TRAIN_TIMESTEPS, shift=SHIFT
        )
        scheduler.set_timesteps(STEPS, device=device)
        self.timesteps = scheduler.timesteps
        self.sigmas = scheduler.sigmas
        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE):
            self.stage_avatar = self.avatar_of(model.embed_text(context), ref, motion)

    def avatar_of(
        self, context: torch.Tensor, ref: torch.Tensor, motion: torch.Tensor
    ) -> Avatar:
        # Note (Junnan Li): The first clip's sink depends only on the picture and the prompt, so the stage's is filled once and every Session that brings neither starts from it.
        self.context, self.ref, self.motion = context, ref, motion
        for step in range(STEPS):
            self.prefill(step)
        return Avatar(
            context=context,
            ref=ref,
            motion=motion,
            sink=[
                [(layer.cond_k, layer.cond_v) for layer in cache.layers]
                for cache in self.caches
            ],
        )

    def open_session(
        self,
        context: torch.Tensor | None,
        latents: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        stage = self.stage_avatar
        if context is None and latents is None:
            avatar = stage
        else:
            avatar = self.avatar_of(
                stage.context if context is None else self.model.embed_text(context),
                *((stage.ref, stage.motion) if latents is None else latents),
            )
        self.context, self.ref, self.motion = avatar.context, avatar.ref, avatar.motion
        for cache, sink in zip(self.caches, avatar.sink):
            for layer, (cond_k, cond_v) in zip(cache.layers, sink):
                layer.cond_k, layer.cond_v = cond_k, cond_v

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
        self,
        step: int,
        latents: torch.Tensor,
        audio: torch.Tensor,
        block: int,
        distance: int,
    ) -> torch.Tensor:
        cache = self.caches[step]
        block_tokens = BLOCK_FRAMES * self.grid.frame_tokens
        frame = block * BLOCK_FRAMES
        start = block * block_tokens
        slot = start % cache.tokens
        active = cache.tokens if start >= cache.tokens else start + block_tokens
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
            self.shard,
        )
        # Note (Junnan Li): FlowMatchEulerDiscreteScheduler.step for this step, which each GPU takes on its own.
        return (
            latents.float() + (self.sigmas[step + 1] - self.sigmas[step]) * prediction
        ).to(prediction.dtype)

    def block(
        self,
        latents: torch.Tensor,
        audio: torch.Tensor,
        block: int,
        distances: list[int],
    ) -> torch.Tensor:
        if block == BLOCKS_PER_CLIP:
            self.ref = self.own_ref
            for step in range(STEPS):
                self.prefill(step)
        else:
            pass
        for step, distance in enumerate(distances):
            latents = self.denoise(step, latents, audio, block, distance)
        if block == 0:
            # Note (Junnan Li): the first block's clean first frame becomes the sink from the second clip on, as in the authors' streaming code.
            self.own_ref = latents[None, :, 0:1].contiguous()
        else:
            pass
        return latents


class Decoder:
    def __init__(
        self,
        settings: EngineSettings,
        vae: Vae,
        motion: torch.Tensor,
        device: torch.device,
    ) -> None:
        self.vae = vae
        self.decode = torch.compile(self.vae.decode)
        self.stage_motion = motion.to(device=device, dtype=DTYPE)

    def open_session(self, motion: torch.Tensor | None) -> None:
        motion = self.stage_motion if motion is None else motion.to(DTYPE)
        self.vae.reset()
        self.vae.decode(motion[:, :, :DECODER_PRIME_LATENTS])

    def frames(self, latents: torch.Tensor, block: int) -> torch.Tensor:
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
        return ((image[0].float() + 1) * 127.5).clamp(0, 255).to(torch.uint8)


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
        sessions: mp.Queue,
        results: mp.Queue,
        vae: Vae,
    ) -> None:
        self.rank = rank
        self.settings = settings
        self.jobs = jobs
        # Note (Junnan Li): Every GPU has a queue of its own for the Sessions, and the header says when the next one opens.
        self.sessions = sessions
        self.results = results
        self.device = torch.device("cuda", settings.devices[rank])
        self.grid = settings.grid
        self.denoisers = len(settings.devices) - 1
        self.is_decoder = rank == self.denoisers
        self.latent_shape = (
            LATENT_CHANNELS,
            BLOCK_FRAMES,
            self.grid.rows * 2,
            self.grid.cols * 2,
        )
        self.audio_shape = (1, AUDIO_LAYERS, AUDIO_DIM, FRAMES_PER_BLOCK)
        self.group = dist.new_group(list(range(self.denoisers)))
        ref, motion = reference_latents(settings.picture, vae, self.device)
        self.latents_like = (ref, motion)
        if rank == 0:
            self.prompt_encoder = PromptEncoder(self.device)
        else:
            pass
        if self.is_decoder:
            self.vae = vae
            self.decoder = Decoder(settings, vae, motion, self.device)
        else:
            del vae
            context = self.share_context(settings.prompt)
            model = load_dit(self.device)
            if settings.fp8:
                quantize_linears(model)
            else:
                pass
            self.denoiser = Denoiser(
                settings,
                model,
                context,
                ref,
                motion,
                self.device,
                Shard(self.group, self.denoisers, rank),
            )
        if rank == 0:
            self.audio = AudioFeatures(self.device)
            self.index = feature_index(settings)
        else:
            pass
        torch.cuda.empty_cache()

    def share_context(self, prompt: str) -> torch.Tensor:
        """The prompt's encoding on every DiT GPU, which the first one encodes."""
        length = torch.zeros(1, dtype=torch.int64, device=self.device)
        if self.rank == 0:
            context = self.prompt_encoder.encode(prompt)
            length[0] = context.shape[0]
        else:
            pass
        dist.broadcast(length, src=0, group=self.group)
        if self.rank != 0:
            context = torch.empty(int(length), 4096, dtype=DTYPE, device=self.device)
        else:
            pass
        dist.broadcast(context, src=0, group=self.group)
        return context

    def share_latents(self, image: bytes) -> tuple[torch.Tensor, torch.Tensor]:
        """The picture's latents on every GPU, which the decoding GPU encodes, as it alone keeps the VAE."""
        if self.is_decoder:
            height, width = self.settings.picture.shape[:2]
            ref, motion = reference_latents(
                reference_picture(io.BytesIO(image), width, height),
                self.vae,
                self.device,
            )
        else:
            ref, motion = (torch.empty_like(latents) for latents in self.latents_like)
        for latents in (ref, motion):
            dist.broadcast(latents, src=self.denoisers)
        return ref, motion

    def open_session(self) -> int:
        """Open the next Session on this GPU and return its seed."""
        session = self.sessions.get()
        latents = None if session.image is None else self.share_latents(session.image)
        if self.is_decoder:
            self.decoder.open_session(None if latents is None else latents[1])
        else:
            self.denoiser.open_session(
                None if session.prompt is None else self.share_context(session.prompt),
                latents,
            )
        return session.seed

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
            if self.is_decoder:
                self.run_decoder()
            else:
                self.run_denoiser()

    def run_denoiser(self) -> None:
        header = torch.empty(HEADER, dtype=torch.int64, device=self.device)
        audio = torch.empty(self.audio_shape, dtype=DTYPE, device=self.device)
        seed, noise_clip, noise = 0, -1, None
        while True:
            if self.rank == 0:
                job = self.jobs.get()
                if isinstance(job, BlockJob):
                    header.copy_(torch.tensor([job.block, job.job_id, *job.distances]))
                    audio = self.encode_speech(job.speech)
                else:
                    header.fill_(STOP if job is None else OPEN_SESSION)
                    dist.send(header, self.denoisers)
            else:
                pass
            dist.broadcast(header, src=0, group=self.group)
            block, job_id, *distances = header.tolist()
            if block == STOP:
                return
            elif block == OPEN_SESSION:
                seed, noise_clip = self.open_session(), -1
                continue
            else:
                dist.broadcast(audio, src=0, group=self.group)
            clip, index = divmod(block, BLOCKS_PER_CLIP)
            if clip != noise_clip:
                noise_clip = clip
                noise = block_noise(seed, clip, self.grid, self.device)
            else:
                pass
            latents = self.denoiser.block(
                noise[
                    :, index * BLOCK_FRAMES : (index + 1) * BLOCK_FRAMES
                ].contiguous(),
                audio,
                block,
                distances,
            )
            if self.rank == 0:
                dist.send(header, self.denoisers)
                dist.send(latents.contiguous(), self.denoisers)
            else:
                pass

    def run_decoder(self) -> None:
        quality = self.settings.jpeg_quality
        header = torch.empty(HEADER, dtype=torch.int64, device=self.device)
        latents = torch.empty(self.latent_shape, dtype=DTYPE, device=self.device)
        while True:
            dist.recv(header, 0)
            block, job_id, *_ = header.tolist()
            if block == STOP:
                return
            elif block == OPEN_SESSION:
                self.open_session()
                continue
            else:
                dist.recv(latents, 0)
            frames = self.decoder.frames(latents, block)
            jpegs = encode_jpegs_on_gpu(
                list(frames.permute(1, 0, 2, 3)), quality=quality
            )
            self.results.put(
                (job_id, [bytes(jpeg.cpu().numpy()) for jpeg in jpegs], None)
            )


def run_rank(
    rank: int,
    world: int,
    port: int,
    settings: EngineSettings,
    jobs: mp.Queue,
    sessions: mp.Queue,
    results: mp.Queue,
) -> None:
    # Note (Junnan Li): A stage process that is killed sends its GPU processes nothing, so each ends with it.
    kill_itself_when_parent_died()
    torch.cuda.set_device(settings.devices[rank])
    # Note (Junnan Li): NCCL fails to set NVLink SHARP up where the stage holds some of a machine's GPUs.
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    try:
        # Note (Junnan Li): SGLang's Wan VAE looks up its own sequence-parallel group when torch.distributed is up, so it is built before the process group.
        vae = Vae(torch.device("cuda", settings.devices[rank]))
        dist.init_process_group(
            "nccl",
            store=dist.TCPStore(
                "127.0.0.1", port, is_master=False, timeout=COLLECTIVE_TIMEOUT
            ),
            rank=rank,
            world_size=world,
            timeout=COLLECTIVE_TIMEOUT,
            device_id=torch.device("cuda", settings.devices[rank]),
        )
        worker = Rank(rank, settings, jobs, sessions, results, vae)
        del vae
        dist.barrier()
        results.put(("ready", rank, None))
        worker.run()
        dist.destroy_process_group()
        exit_without_teardown(0)
    except BaseException:
        results.put(("error", rank, traceback.format_exc()))
        raise


class LiveAvatarEngine:
    def __init__(self, settings: EngineSettings) -> None:
        world = len(settings.devices)
        context = mp.get_context("spawn")
        self.jobs = context.Queue()
        self.sessions = [context.Queue() for _ in range(world)]
        self.results = context.Queue()
        self.is_closing = threading.Event()
        # Note (Junnan Li): The store holds its port from here on, so no other process takes it before the GPU processes connect.
        self.store = dist.TCPStore(
            "127.0.0.1", 0, is_master=True, wait_for_workers=False
        )
        self.processes = [
            context.Process(
                target=run_rank,
                args=(
                    rank,
                    world,
                    self.store.port,
                    settings,
                    self.jobs,
                    self.sessions[rank],
                    self.results,
                ),
                name=f"liveavatar-rank{rank}",
                daemon=True,
            )
            for rank in range(world)
        ]
        for process in self.processes:
            process.start()
        threading.Thread(
            target=self.watch, name="liveavatar-ranks", daemon=True
        ).start()
        ready = set()
        # Note (Junnan Li): The launcher stops a stage that makes no startup progress for SGLANG_OMNI_STARTUP_TIMEOUT, so the GPU processes have no deadline of their own.
        while len(ready) < world:
            kind, rank, detail = self.results.get()
            if kind == "error":
                self.terminate_ranks()
                raise RuntimeError(
                    f"Live Avatar rank {rank} failed to start:\n{detail}"
                )
            else:
                ready.add(rank)
        self.lock = threading.Lock()
        self.pending: dict[int, Future] = {}
        self.next_job = 0
        self.epoch = 0
        threading.Thread(
            target=self.collect, name="liveavatar-results", daemon=True
        ).start()

    def open_session(self, job: SessionJob) -> int:
        """Open a Session on every GPU after the blocks before it, and return the epoch its blocks are submitted in."""
        with self.lock:
            self.epoch += 1
            for sessions in self.sessions:
                sessions.put(job)
            self.jobs.put(job)
            return self.epoch

    def submit(
        self, epoch: int, block: int, distances: list[int], speech: np.ndarray
    ) -> Future:
        future: Future = Future()
        with self.lock:
            if epoch != self.epoch:
                # Note (Junnan Li): A closed Session's block submitted after the next Session opened would write into that Session's KV cache, and a closed Session shows no frames.
                future.set_result([])
                return future
            else:
                pass
            job_id = self.next_job
            self.next_job += 1
            self.pending[job_id] = future
            self.jobs.put(
                BlockJob(
                    block=block,
                    job_id=job_id,
                    distances=distances,
                    speech=speech.astype(np.float32),
                )
            )
        return future

    def watch(self) -> None:
        sentinels = [process.sentinel for process in self.processes]
        rank = sentinels.index(wait_for_any(sentinels)[0])
        if self.is_closing.is_set():
            # Note (Junnan Li): close() reaps the processes; of two threads that wait for one, the second finds no exit code.
            return
        else:
            process = self.processes[rank]
            process.join()
        # Note (Junnan Li): A process killed by a signal, as the kernel kills one out of memory, reports no error of its own; one that reports its error puts it on the queue before it exits, so the collector reads that first.
        self.results.put(
            ("error", rank, f"its process exited with code {process.exitcode}")
        )

    def collect(self) -> None:
        while True:
            kind, payload, detail = self.results.get()
            if kind == "error" and self.is_closing.is_set():
                return
            elif kind == "error":
                # Note (Junnan Li): The other GPUs wait inside a step for the one that failed, so the stage process ends and the server sees it.
                logger.critical(
                    f"Live Avatar rank {payload} failed; the stage stops:\n{detail}"
                )
                terminate_gpu_worker()
            else:
                with self.lock:
                    future = self.pending.pop(kind)
                future.set_result(payload)

    def terminate_ranks(self) -> None:
        for process in self.processes:
            if process.is_alive():
                process.terminate()
            else:
                pass

    def close(self) -> None:
        self.is_closing.set()
        # Note (Junnan Li): The stop is a job of its own, so the blocks before it end on every GPU first.
        self.jobs.put(None)
        deadline = time.monotonic() + RANKS_EXIT_TIMEOUT_S
        for process in self.processes:
            process.join(max(0.0, deadline - time.monotonic()))
        self.terminate_ranks()


__all__ = [
    "Avatar",
    "BlockJob",
    "EngineSettings",
    "LiveAvatarEngine",
    "SessionJob",
    "encode_jpeg",
    "reference_picture",
]
