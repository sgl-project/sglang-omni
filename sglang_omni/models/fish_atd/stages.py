# SPDX-License-Identifier: Apache-2.0
"""Load one Fish ATD checkpoint and step its reference engine on the mic clock."""

from pathlib import Path

from sglang_omni.models.fish_atd.hooks import FishAtdStandaloneHooks
from sglang_omni.models.fish_realtime.checkpoint import atd_module, atd_package
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device


def create_scheduler(
    *,
    model_path: str,
    checkpoint_dir: str | None = None,
    trust_checkpoint_code: bool = False,
    attn_implementation: str = "sdpa",
    preroll_chunks: int = 4,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    """The ATD stage of the standalone model, admitting exactly one session."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    if trust_checkpoint_code is not True:
        raise ValueError(
            "set factory.trust_checkpoint_code=true only for a trusted Fish ATD checkpoint"
        )
    else:
        pass
    directory = str(
        Path(resolve_checkpoint(checkpoint_dir or model_path)).resolve(strict=True)
    )
    package_name = atd_package(directory, trust_checkpoint_code)
    engine_class = atd_module(package_name, "streaming_engine").AtdStreamingEngine
    engine = engine_class(
        directory,
        device=str(concrete_device),
        attn_implementation=attn_implementation,
        preroll_chunks=preroll_chunks,
    )
    return SessionScheduler(
        FishAtdStandaloneHooks(engine), max_open_sessions=1, max_concurrency=1
    )
