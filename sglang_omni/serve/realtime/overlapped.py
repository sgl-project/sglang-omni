# SPDX-License-Identifier: Apache-2.0
"""The adapter of a pipeline whose Session nodes work on consecutive units at once."""

from collections.abc import AsyncIterator

from sglang_omni.client.client import Client
from sglang_omni.proto.session import OutputChunk, SessionIdentity
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter, OutputConverter
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import OutputSink


class OverlappedFramesAdapter(CoordinatorAdapter):
    """Speak each output as it arrives: a frame that overlaps later ones is spoken after its input is confirmed, where the shared adapter no longer takes its output."""

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.client = LateOutputClient(self.client, self.output_converter, emit)
        await super().open(session_id, config, emit)


class LateOutputClient:
    """The client of one adapter: it hands the outputs on itself and yields only the input confirmations."""

    def __init__(
        self, client: Client, convert: OutputConverter, emit: OutputSink
    ) -> None:
        self.convert = convert
        self.emit = emit
        self.client = client
        self.open_session = client.open_session
        self.append_session = client.append_session
        self.control_session = client.control_session
        self.close_session = client.close_session

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        async for output in self.client.session_outputs(session_identity):
            if output.kind == "input_done":
                yield output
            else:
                for event in self.convert(output):
                    await self.emit(event)


__all__ = ["OverlappedFramesAdapter"]
