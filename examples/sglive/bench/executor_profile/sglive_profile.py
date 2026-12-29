"""Opt-in SGLang plugin for isolated, single-rank screenshot replays."""

from __future__ import annotations

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner, ModelRunnerOutput
else:
    pass

REQUEST_ID = re.compile(r"sglive-profile-[a-f0-9]{32}")
OUTPUT_ENV = "SGLIVE_PROFILE_DIR"


def mark() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def time_forward(
    original: Callable[..., ModelRunnerOutput],
    runner: ModelRunner,
    forward_batch: ForwardBatch,
    *args,
    **kwargs,
) -> ModelRunnerOutput:
    """Time a model call, including graph replay, with nested vision intervals."""
    ids = forward_batch.rids or []
    if len(ids) != 1 or not REQUEST_ID.fullmatch(ids[0]):
        return original(runner, forward_batch, *args, **kwargs)
    else:
        mode = forward_batch.forward_mode.name
        starts: list[torch.cuda.Event] = []
        ends: list[torch.cuda.Event] = []
        with ExitStack() as stack:
            if mode == "EXTEND":
                tower = runner.model.visual
                stack.enter_context(
                    tower.register_forward_pre_hook(lambda *_: starts.append(mark()))
                )
                stack.enter_context(
                    tower.register_forward_hook(lambda *_: ends.append(mark()))
                )
            else:
                pass
            start = mark()
            output = original(runner, forward_batch, *args, **kwargs)
            end = mark()

        # Note (Yuanfan Chen): Synchronize only the tagged benchmark call, after its last event.
        end.synchronize()
        record = {
            "mode": mode,
            "elapsed_ms": start.elapsed_time(end),
            "vision_ms": sum(
                a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)
            ),
            "vision_calls": len(starts),
        }
        path = Path(os.environ[OUTPUT_ENV]) / f"{ids[0]}.jsonl"
        with path.open("a", encoding="utf-8") as file:
            print(json.dumps(record), file=file)
        return output


def register() -> None:
    """Install only on a server explicitly started for profiling."""
    if os.getenv(OUTPUT_ENV):
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.forward",
            time_forward,
            HookType.AROUND,
        )
    else:
        pass
