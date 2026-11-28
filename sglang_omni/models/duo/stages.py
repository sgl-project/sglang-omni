# SPDX-License-Identifier: Apache-2.0
"""Builds the Duo stage: Intent ranks, Realization ranks and the Codec tile workers under one session owner."""

import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    global_force_attn_backend,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

from sglang_omni.models.duo.intent_planner import IntentPlanner
from sglang_omni.models.duo.live import LiveDuoSessionHooks, QwenASR
from sglang_omni.models.duo.media import DuoCodecs
from sglang_omni.models.duo.media_parallel import ParallelDuoCodecs
from sglang_omni.models.duo.native_execution import NativeDCPOptions
from sglang_omni.models.duo.realization_loading import read_realization_checkpoint
from sglang_omni.models.duo.realization_ranks import RealizationRanks
from sglang_omni.models.duo.realization_session import RealizationArguments
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

CODEC_DIRECTORY = "codec"
REALIZATION_DIRECTORY = "realization"
INTENT_DIRECTORY = "intent"
INTENT_ADAPTER_DIRECTORY = "intent_adapter"
REALIZATION_STAGE = "dmd"
# Note (Junnan Li): The base release also ships the speech recognizer under speech/, 6.1 GB the ASR service loads from asr_model_path instead.
BASE_RELEASE_IGNORE_PATTERNS = ["speech/*"]
# Note (Junnan Li): The Realization workspace holds its KV window and the widest block appended to it: 2,218 media rows and at most max_new_tokens plan rows fit in 4,096.
REALIZATION_WORKSPACE_BLOCK_TOKENS = 4096


def create_duo_session_scheduler(
    model_path: str,
    *,
    base_model_path: str,
    device: str | None = None,
    gpu_id: int | None = None,
    runtime_gpu_ids: list[int] | None = None,
    intent_gpus: list[int],
    realization_gpus: list[int],
    codec_gpus: list[int],
    height: int,
    width: int,
    steps: int,
    flow_shift: float,
    max_new_tokens: int,
    intent_kv_window_tokens: int,
    intent_mem_fraction_static: float,
    realization_kv_window_tokens: int,
    realization_reference_window_chunks: int,
    max_blocks: int,
    asr_port: int,
    asr_model_name: str,
) -> SessionScheduler:
    # Note (Junnan Li): The placements index the stage's native runtime GPU group; without one, every worker shares the stage GPU.
    devices = (
        runtime_gpu_ids
        if runtime_gpu_ids is not None
        else [resolve_concrete_device(device, gpu_id).index]
    )
    if os.path.isdir(base_model_path):
        base = Path(base_model_path)
    else:
        repo_id, _, revision = base_model_path.partition("@")
        base = Path(
            snapshot_download(
                repo_id,
                revision=revision or None,
                ignore_patterns=BASE_RELEASE_IGNORE_PATTERNS,
            )
        )
    codec_path = str(base / CODEC_DIRECTORY)
    checkpoint = read_realization_checkpoint(
        Path(resolve_checkpoint(model_path)) / REALIZATION_DIRECTORY,
        base / REALIZATION_DIRECTORY,
    )
    planner = IntentPlanner(
        base / INTENT_DIRECTORY,
        base / INTENT_ADAPTER_DIRECTORY,
        adapter_weights=checkpoint.intent_adapter_weights,
        devices=tuple(devices[gpu] for gpu in intent_gpus),
        max_context_tokens=intent_kv_window_tokens,
        kv_window_tokens=intent_kv_window_tokens,
        max_new_tokens=max_new_tokens,
        memory_fraction=intent_mem_fraction_static,
    )
    realization = RealizationRanks(
        checkpoint,
        RealizationArguments(
            stage=REALIZATION_STAGE,
            steps=steps,
            flow_shift=flow_shift,
            height=height,
            width=width,
        ),
        devices=tuple(devices[gpu] for gpu in realization_gpus),
        kv_window_tokens=realization_kv_window_tokens,
        reference_window_chunks=realization_reference_window_chunks,
        options=NativeDCPOptions(
            kv_workspace_capacity_tokens=realization_kv_window_tokens
            + REALIZATION_WORKSPACE_BLOCK_TOKENS
        ),
    )
    set_global_server_args(ServerArgs(model_path=codec_path))
    global_force_attn_backend(AttentionBackendEnum.TORCH_SDPA)
    codec_devices = tuple(devices[gpu] for gpu in codec_gpus)
    if len(codec_devices) == 1:
        codecs = DuoCodecs(codec_path, device=f"cuda:{codec_devices[0]}")
    else:
        codecs = ParallelDuoCodecs(
            codec_path, device=f"cuda:{codec_devices[0]}", devices=codec_devices
        )
    return SessionScheduler(
        LiveDuoSessionHooks(
            planner,
            realization,
            codecs,
            QwenASR(f"http://127.0.0.1:{asr_port}/v1/", asr_model_name),
            height=height,
            width=width,
            max_blocks=max_blocks,
        ),
        max_open_sessions=1,
        max_concurrency=1,
        # Note (Junnan Li): The KV windows bound a session's state, so the scheduler's byte budget has nothing to enforce.
        max_state_bytes_per_session=sys.maxsize,
    )
