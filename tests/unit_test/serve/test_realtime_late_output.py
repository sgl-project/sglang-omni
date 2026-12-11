# SPDX-License-Identifier: Apache-2.0
"""Contract tests for publishing the output of a unit that already succeeded."""

from __future__ import annotations

import asyncio

import pytest

from sglang_omni.client.client import Client
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.output import TextDelta
from sglang_omni.serve.realtime.types import OutputBudgetError
from tests.unit_test.serve.test_realtime_coordinator_adapter import (
    PROCESS_TIMEOUT_S,
    SESSION_CONFIG,
    RecordingSink,
    SessionCoordinator,
    build_request,
    build_unit,
    convert_output,
)


def build_adapter(
    coordinator: SessionCoordinator,
    adapter_type: type[CoordinatorAdapter],
    limits: SessionLimits | None = None,
) -> CoordinatorAdapter:
    return adapter_type(
        Client(coordinator),
        request_builder=build_request,
        output_converter=convert_output,
        atomic_consumption=True,
        limits=limits,
    )


class LateOutputCoordinator(SessionCoordinator):
    """Answers each chunk after the first with an output of the unit before it, then the chunk's own replies."""

    def answer(self, chunk: TimedChunk) -> None:
        if chunk.seq > 0:
            self.emit("text", None, b"late", input_seq=chunk.seq - 1)
        else:
            pass
        super().answer(chunk)


class OwnUnitAdapter(CoordinatorAdapter):
    """Names each output's unit itself, as an adapter whose producer finishes a unit after later units arrived does."""

    def unit_index_of(self, output: OutputChunk) -> int:
        return output.input_seq


@pytest.mark.asyncio
async def test_output_of_a_succeeded_unit_is_dropped_by_default() -> None:
    coordinator = LateOutputCoordinator([b"own"])
    sink = RecordingSink()
    adapter = build_adapter(coordinator, CoordinatorAdapter)
    await adapter.open("sess_1", SESSION_CONFIG, sink)
    first, second = build_unit(0), build_unit(1)

    await adapter.process(first)
    await adapter.process(second)
    await adapter.close()

    assert sink.published == [
        (TextDelta("resp", "item", "own"), first),
        (TextDelta("resp", "item", "own"), second),
    ]


@pytest.mark.asyncio
async def test_output_of_a_succeeded_unit_is_published_as_it_arrives() -> None:
    coordinator = LateOutputCoordinator([b"own"])
    sink = RecordingSink()
    adapter = build_adapter(
        coordinator, OwnUnitAdapter, SessionLimits(max_output_chunks=1)
    )
    await adapter.open("sess_1", SESSION_CONFIG, sink)
    first, second = build_unit(0), build_unit(1)

    await adapter.process(first)
    await adapter.process(second)
    coordinator.emit("text", None, b"between", input_seq=1)
    sink.has_published.clear()
    await asyncio.wait_for(sink.has_published.wait(), PROCESS_TIMEOUT_S)
    await adapter.close()

    assert sink.published == [
        (TextDelta("resp", "item", "own"), first),
        (TextDelta("resp", "item", "late"), None),
        (TextDelta("resp", "item", "own"), second),
        (TextDelta("resp", "item", "between"), None),
    ]


@pytest.mark.asyncio
async def test_failed_unit_keeps_the_output_of_the_unit_before_it() -> None:
    coordinator = LateOutputCoordinator([b"a", b"b"])
    sink = RecordingSink()
    adapter = build_adapter(
        coordinator, OwnUnitAdapter, SessionLimits(max_output_chunks=2)
    )
    await adapter.open("sess_1", SESSION_CONFIG, sink)
    first = build_unit(0)
    await adapter.process(first)
    adapter.limits = SessionLimits(max_output_chunks=1)

    with pytest.raises(OutputBudgetError, match="output budget"):
        await adapter.process(build_unit(1))
    await adapter.close()

    assert sink.published == [
        (TextDelta("resp", "item", "a"), first),
        (TextDelta("resp", "item", "b"), first),
        (TextDelta("resp", "item", "late"), None),
    ]
