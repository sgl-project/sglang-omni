# SPDX-License-Identifier: Apache-2.0
"""Persistent workers that decode the Duo video VAE's overlapping spatial tiles, one GPU each.

Ported from the Duo release (inclusionAI/Duo).
"""

import atexit
import gc
import os
import threading
import traceback
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sglang.multimodal_gen.runtime.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    global_force_attn_backend,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args
from sglang.srt.utils.gc_utils import freeze_gc

from sglang_omni.models.duo.media import DuoCodecs, encode_jpeg
from sglang_omni.models.duo.rank_group import exchange, start_ranks, stop_ranks


@dataclass(kw_only=True)
class VideoDecodeRequest:
    latents: torch.Tensor
    session_id: str


@dataclass(kw_only=True)
class VideoStreamClose:
    session_id: str


@dataclass(kw_only=True)
class VideoDecodeReply:
    frames: list[bytes] | None = None
    error: str | None = None


def run_video_decode_rank(
    connection: Connection,
    rank: int,
    devices: tuple[int, ...],
    model_path: str,
    rendezvous: str,
) -> None:
    device = torch.device("cuda", devices[rank])
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(devices[rank]),
        WORLD_SIZE=str(len(devices)),
    )
    torch.cuda.set_device(device)
    try:
        set_global_server_args(ServerArgs(model_path=model_path))
        global_force_attn_backend(AttentionBackendEnum.TORCH_SDPA)
        init_distributed_environment(
            world_size=len(devices),
            rank=rank,
            local_rank=devices[rank],
            device_id=device,
            distributed_init_method=rendezvous,
            backend="nccl",
        )
        initialize_model_parallel(
            sequence_parallel_degree=len(devices),
            ulysses_degree=len(devices),
            backend="nccl",
        )
        codecs = DuoCodecs(
            model_path,
            device=str(device),
            parallel_video_decode=True,
            load_audio=False,
        )
        gc.collect()
        freeze_gc(f"VAE tile rank {rank}")
        connection.send(VideoDecodeReply())
        with torch.inference_mode():
            while True:
                command: VideoDecodeRequest | VideoStreamClose | None = (
                    connection.recv()
                )
                if command is None:
                    break
                else:
                    pass
                try:
                    if isinstance(command, VideoStreamClose):
                        codecs.close_stream(command.session_id)
                        reply = VideoDecodeReply()
                    else:
                        frames = codecs.decode_video_frames(
                            command.session_id, command.latents
                        )
                        # Note (Junnan Li): Every rank holds the blended frames; only rank 0 encodes and returns them, as JPEG, so raw RGB never crosses the pipe.
                        reply = VideoDecodeReply(
                            frames=(encode_jpeg(frames) if rank == 0 else None)
                        )
                except Exception:
                    # Note (Junnan Li): A decode fails only its session: the rank drops that session's stream and keeps serving the others.
                    codecs.close_stream(command.session_id)
                    reply = VideoDecodeReply(error=traceback.format_exc())
                connection.send(reply)
    except BaseException:
        connection.send(VideoDecodeReply(error=traceback.format_exc()))
        raise
    finally:
        connection.close()
        if torch.distributed.is_initialized():
            cleanup_dist_env_and_memory()
        else:
            pass


class ParallelDuoCodecs(DuoCodecs):
    def __init__(
        self,
        model_path: str,
        *,
        device: str,
        devices: tuple[int, ...],
    ) -> None:
        super().__init__(model_path, device=device)
        # Note (Junnan Li): The tile workers decode the video, so the parent keeps only the encoder a session's reference needs.
        del self.video.decoder
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
        self.connections: list[Connection] = []
        self.processes: list[BaseProcess] = []
        self.decode_lock = threading.Lock()
        self.rendezvous = TemporaryDirectory(prefix="realization-vae-ranks-")
        atexit.register(self.shutdown)
        start_ranks(
            run_video_decode_rank,
            devices,
            model_path,
            (Path(self.rendezvous.name) / "group").as_uri(),
            group="Codec tile",
            connections=self.connections,
            processes=self.processes,
            stop=partial(self.shutdown, abort=True),
        )

    def exchange(
        self, command: VideoDecodeRequest | VideoStreamClose
    ) -> list[VideoDecodeReply]:
        with self.decode_lock:
            return exchange(
                self.connections,
                self.processes,
                command,
                group="Codec tile",
                stop=partial(self.shutdown, abort=True),
            )

    @torch.inference_mode()
    def decode(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        audio_samples: int,
        session_id: str,
    ) -> tuple[list[bytes], torch.Tensor]:
        """JPEG frames and the [2, audio_samples] wave of one block."""
        with torch.cuda.device(self.device):
            audio_latents = (
                audio_latent.to(self.device).float() * self.audio_std + self.audio_mean
            )
            caller_stream = torch.cuda.current_stream(self.device)
            self.audio_decode_stream.wait_stream(caller_stream)
            audio_latents.record_stream(self.audio_decode_stream)
            audio_future = self.audio_decode_executor.submit(
                self.decode_audio, audio_latents
            )
            try:
                frames = self.exchange(
                    VideoDecodeRequest(latents=video_latent, session_id=session_id)
                )[0].frames
            finally:
                wave = audio_future.result()
                caller_stream.wait_stream(self.audio_decode_stream)
            wave.record_stream(caller_stream)
        return frames, wave[:, :audio_samples].cpu().contiguous()

    def close_stream(self, session_id: str) -> None:
        self.exchange(VideoStreamClose(session_id=session_id))

    def shutdown(self, *, abort: bool = False) -> None:
        stop_ranks(self.connections, self.processes, abort=abort)
        self.rendezvous.cleanup()
        super().shutdown()
