# SPDX-License-Identifier: Apache-2.0
"""Stage factories: preprocessing and generation for recordings, ingest and generation for sessions."""

from __future__ import annotations

from functools import partial

import torch

from sglang_omni.models.magenta_rt3.architecture import MUSICCOCA_DIRECTORY
from sglang_omni.models.magenta_rt3.components.musiccoca import (
    SAMPLE_RATE_HZ as MUSICCOCA_SAMPLE_RATE_HZ,
)
from sglang_omni.models.magenta_rt3.components.musiccoca import load_musiccoca
from sglang_omni.models.magenta_rt3.controls import StyleResolver
from sglang_omni.models.magenta_rt3.engine import load_engine, resolve_model_directory
from sglang_omni.models.magenta_rt3.offline import (
    REQUEST_ERROR_PREFIX,
    generate_batch,
    prepare_request,
)
from sglang_omni.models.magenta_rt3.session_hooks import IngestHooks, MagentaRT3Hooks
from sglang_omni.models.magenta_rt3.session_scheduler import MagentaRT3SessionScheduler
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_concrete_device


def use_reference_kernels(device: torch.device) -> None:
    """Sets the codec's backend flags for the whole stage process before any graph is captured: deterministic cuDNN without TF32 or autotuning on CUDA, deterministic oneDNN on XPU."""
    if device.type == "cuda":
        # Note (Junnan Li): TF32 convolutions drop the codec decoder to about 55 dB SNR against the reference, 108 dB in float32, while a float32 codec step stays near 3 ms of the 40 ms frame.
        torch.backends.cudnn.allow_tf32 = False
        # Note (Junnan Li): The default transposed-convolution kernels accumulate with atomics, which moved decoded samples by one int16 step between identical runs.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif device.type == "xpu":
        # note (anupa): oneDNN's default float32 matmul gives the decoder's 2560-wide shortcut a different result each run, which moved decoded samples by up to 3e-5 and flipped int16 output steps.
        torch.backends.mkldnn.deterministic = True
    else:
        pass


def load_style_resolver(
    model_path: str, device: str | None, gpu_id: int | None
) -> StyleResolver:
    """MusicCoCa on the stage's device, after one text and one audio encode."""
    device = resolve_concrete_device(device, gpu_id)
    use_reference_kernels(device)
    # Note (Yucheng Hu): Running MusicCoCa on its own stream keeps style encoding and .tolist() syncs off the default stream that mrt3 replays graphs on.
    device_stream = (
        torch.get_device_module(device).Stream(device=device)
        if device.type != "cpu"
        else None
    )
    style_resolver = StyleResolver(
        load_musiccoca(
            resolve_model_directory(model_path) / MUSICCOCA_DIRECTORY, device
        ),
        device_stream=device_stream,
    )
    style_resolver.embed_text("")
    style_resolver.embed_audio(torch.zeros(MUSICCOCA_SAMPLE_RATE_HZ))
    return style_resolver


def create_preprocessing_executor(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    style_resolver = load_style_resolver(model_path, device, gpu_id)

    def preprocess(payload: StagePayload) -> StagePayload:
        try:
            return prepare_request(payload, style_resolver)
        except ValueError as exc:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} {exc}") from exc

    return SimpleScheduler(preprocess)


def create_generate_executor(
    model_path: str,
    *,
    max_batch_size: int,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """Up to max_batch_size requests step together, frame by frame, on one stream row each."""
    device = resolve_concrete_device(device, gpu_id)
    use_reference_kernels(device)
    engine = load_engine(model_path, max_rows=max_batch_size, device=device)

    def generate_one(payload: StagePayload) -> StagePayload:
        return generate_batch(engine, [payload])[0]

    return SimpleScheduler(
        generate_one,
        batch_compute_fn=partial(generate_batch, engine),
        max_batch_size=max_batch_size,
    )


def create_session_ingest_executor(
    model_path: str,
    *,
    max_open_sessions: int,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    return SessionScheduler(
        IngestHooks(load_style_resolver(model_path, device, gpu_id)),
        max_open_sessions=max_open_sessions,
    )


def create_session_generate_executor(
    model_path: str,
    *,
    max_open_sessions: int,
    gather_window_ms: float,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    """Every open session holds one stream row; one step runs every ready session."""
    device = resolve_concrete_device(device, gpu_id)
    use_reference_kernels(device)
    engine = load_engine(model_path, max_rows=max_open_sessions, device=device)
    return MagentaRT3SessionScheduler(
        MagentaRT3Hooks(engine),
        max_open_sessions=max_open_sessions,
        gather_window_ms=gather_window_ms,
    )


__all__ = [
    "create_generate_executor",
    "create_preprocessing_executor",
    "create_session_generate_executor",
    "create_session_ingest_executor",
]
