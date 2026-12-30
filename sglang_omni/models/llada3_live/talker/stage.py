# SPDX-License-Identifier: Apache-2.0
"""Build and release the streaming MTP stage on its assigned GPU."""

from collections.abc import Iterator

import numpy as np
import torch

from sglang_omni.models.llada3_live.config import component_path
from sglang_omni.models.llada3_live.speech import SpeechHooks
from sglang_omni.models.llada3_live.talker.modeling_talker import (
    LLaDA3LiveTalker,
    ReindexConfig,
)
from sglang_omni.models.llada3_live.talker.runtime import MTPRuntime
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.utils.device import resolve_concrete_device


class TalkerScheduler(SessionScheduler):
    def __init__(
        self, hooks: SpeechHooks, max_sessions: int, runtime: MTPRuntime
    ) -> None:
        self.runtime = runtime
        super().__init__(hooks, max_open_sessions=max_sessions)

    def release_sessions_on_scheduler_stop(self) -> None:
        try:
            super().release_sessions_on_scheduler_stop()
        finally:
            self.runtime.close()


def create_talker(
    model_path: str,
    *,
    speaker: str,
    max_sessions: int,
    max_output_lead_ms: float,
    talker_compact_graphs: bool,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    target = resolve_concrete_device(device, gpu_id)
    torch.cuda.set_device(target)
    runtime = MTPRuntime(component_path(model_path, "talker"), target, max_sessions)

    def synthesize(
        text: Iterator[str], *, language: str, instruct: str = ""
    ) -> Iterator[np.ndarray]:
        torch.cuda.set_device(target)
        yield from model.synthesize_stream(
            text, speaker=speaker, language=language, instruct=instruct
        )

    try:
        model = LLaDA3LiveTalker(runtime, ReindexConfig())
        # note (SolarisAdams): Collect one frame for capture, then warm replay through both batch workers.
        next(synthesize(iter(["你好。"]), language="chinese"))
        for worker in runtime.workers:
            worker.warm(talker_compact_graphs)
        for _ in synthesize(iter(["你好。"]), language="chinese"):
            pass
    except Exception:
        runtime.close()
        raise
    hooks = SpeechHooks(synthesize, max_output_lead_ms)
    return TalkerScheduler(hooks, max_sessions, runtime)
