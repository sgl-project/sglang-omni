# SPDX-License-Identifier: Apache-2.0
"""Warm MiniCPM-o native realtime sampling before the server reports ready."""
from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import replace

import numpy as np
from PIL import Image

from sglang_omni.serve.realtime.control import Closed, Drained, Failure
from sglang_omni.serve.realtime.output import AudioDelta
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import AdapterFactory, Capabilities, RuntimeLimits

# Four native units are the verified short-session warmup shape, not a minimum or full graph-coverage claim.
WARMUP_UNIT_COUNT = 4
# The smallest positive float32 binary speak threshold almost always speaks at the first free decision, so the warm-up runs the talker and vocoder.
WARMUP_SPEAK_THRESHOLD = float(np.finfo(np.float32).tiny)
WARMUP_IMAGE_SIZE = (448, 448)

logger = logging.getLogger(__name__)


def warmup_image_jpeg() -> bytes:
    """A fixed-pattern RGB JPEG that takes the same decode and image encoder path as a client frame."""
    width, height = WARMUP_IMAGE_SIZE
    ramp = np.linspace(0, 255, width, dtype=np.uint8)
    pixels = np.stack(
        [
            np.tile(ramp, (height, 1)),
            np.tile(ramp[::-1], (height, 1)),
            np.full((height, width), 128, dtype=np.uint8),
        ],
        axis=-1,
    )
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


async def warm_up_minicpm_session(
    capabilities: Capabilities,
    adapter_factory: AdapterFactory,
    limits: RuntimeLimits,
    timeout_seconds: float,
) -> None:
    """Run a short audio session whose first unit takes the non-forced sampler path and speaks."""
    runtime = SessionRuntime(
        "minicpm-o",
        capabilities,
        adapter_factory,
        replace(
            limits,
            session_update_timeout_s=min(
                limits.session_update_timeout_s, timeout_seconds
            ),
        ),
    )

    spoken_bytes = 0

    async def drain(until: type[Drained] | type[Closed]) -> None:
        nonlocal spoken_bytes
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Failure):
                raise RuntimeError(envelope.event.message)
            elif isinstance(envelope.event, AudioDelta):
                spoken_bytes += len(envelope.event.pcm)
            elif isinstance(envelope.event, until):
                return
            else:
                pass

    drain_task = asyncio.create_task(drain(Drained))
    try:
        await runtime.update(
            {
                "output_modalities": ["audio"],
                "audio": {
                    "input": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": capabilities.input_sample_rate_hz,
                        }
                    }
                },
                "sglang": {
                    "sampling": {
                        "force_listen_count": 0,
                        "listen_prob_scale": 0.0,
                        "listen_speak_decision_mode": "binary",
                        "speak_threshold": WARMUP_SPEAK_THRESHOLD,
                    }
                },
            },
            "minicpm-warmup-configure",
        )
        if "image" in capabilities.input_modalities:
            await runtime.append_image(warmup_image_jpeg(), 0.0, "minicpm-warmup-image")
        else:
            pass
        await runtime.append(
            bytes(capabilities.native_unit_bytes * WARMUP_UNIT_COUNT),
            0,
            None,
            "minicpm-warmup-audio",
        )
        await runtime.end("minicpm-warmup-end")
        await drain_task
        await runtime.close("minicpm-warmup-finished")
        await drain(Closed)
        if spoken_bytes == 0:
            logger.warning(
                "MiniCPM-o warm-up spoke no audio: the first reply after start "
                "runs the talker and vocoder for the first time"
            )
        else:
            logger.info(f"MiniCPM-o warm-up spoke {spoken_bytes} audio bytes")
    finally:
        await runtime.close("minicpm-warmup-finished")
        drain_task.cancel()
        await asyncio.gather(drain_task, return_exceptions=True)
