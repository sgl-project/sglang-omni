# SPDX-License-Identifier: Apache-2.0
"""Direct component tests; graph integration uses the real coordinator."""

import asyncio
from dataclasses import dataclass

from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import control_type

QUIET = bytes(3200)


@dataclass(frozen=True)
class Emitted:
    """A place among drain's inputs that waits until the component has emitted a control chunk of this type."""

    control_type: str


async def drain(component, inputs: list) -> list[TimedChunk]:
    """Run the component over the chunks; a coroutine function among them runs at its place, and an Emitted waits there for its control chunk."""
    outputs: list[TimedChunk] = []
    emitted = asyncio.Condition()

    async def stream():
        for chunk in inputs:
            if isinstance(chunk, Emitted):
                async with emitted:
                    await emitted.wait_for(
                        lambda: chunk.control_type in map(control_type, outputs)
                    )
            elif callable(chunk):
                await chunk()
            else:
                yield chunk

    try:
        async for chunk in component.run(stream()):
            outputs.append(chunk)
            async with emitted:
                emitted.notify_all()
        return outputs
    finally:
        await component.close()


def build(spec: dict):
    return COMPONENTS.build(COMPONENTS.parse(spec))
