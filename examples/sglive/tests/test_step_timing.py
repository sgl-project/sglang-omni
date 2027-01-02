"""With SGLIVE_STEP_TIMING=1 the record of a model call says when each stage of the reply was reached."""

import asyncio

import httpx
import pytest
from gateway.executor.executor import Executor
from gateway.executor.requests import start_turn
from gateway.executor.tabs import Tabs

# In the order a reply reaches them.
STAGES = ("response_ms", "first_chunk_ms", "first_reasoning_ms", "first_text_ms")
REASONING = b'data: {"choices": [{"delta": {"reasoning_content": "thinking"}}]}\n\n'
TEXT = (
    b'data: {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}\n\n'
    b"data: [DONE]\n\n"
)
DELAY_S = 0.2


def model_call_record(late: str) -> dict:
    """One streamed call against a server that waits DELAY_S just before the stage named late."""
    events: list[dict] = []

    async def wait(stage: str) -> None:
        if stage == late:
            await asyncio.sleep(DELAY_S)

    class Reply(httpx.AsyncByteStream):
        async def __aiter__(self):
            await wait("first_chunk_ms")
            # The first chunk ends inside a line, so it arrives before any line does.
            yield REASONING[:10]
            await wait("first_reasoning_ms")
            yield REASONING[10:]
            await wait("first_text_ms")
            yield TEXT

    async def answer(_: httpx.Request) -> httpx.Response:
        await wait("response_ms")
        return httpx.Response(200, stream=Reply())

    async def emit(event: dict) -> None:
        events.append(event)

    async def ignore(*_: object) -> bool:
        return False

    async def run() -> None:
        start_turn(emit, "turn-1")
        executor = Executor("http://model/v1", "test", Tabs([None]), ignore, ignore)
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            async for _ in executor.deltas(client, "data:,", "step"):
                pass

    asyncio.run(run())
    [call] = [event for event in events if event["type"] == "model_call"]
    return call


@pytest.mark.parametrize("late", STAGES)
def test_a_wait_shows_from_the_stage_it_delays_on(
    monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    monkeypatch.setenv("SGLIVE_STEP_TIMING", "1")
    call = model_call_record(late)
    times = [call[stage] for stage in STAGES]
    gaps = [after - before for before, after in zip([0, *times], times)]
    for stage, gap in zip(STAGES, gaps):
        # The clock can fire a little early.
        assert (gap >= DELAY_S * 900) == (stage == late), (stage, times)


def test_the_record_is_unchanged_without_the_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SGLIVE_STEP_TIMING", raising=False)
    call = model_call_record("")
    assert set(call) == {
        "type",
        "turn",
        "id",
        "kind",
        "sent_ns",
        "ended_ns",
        "outcome",
        "sent_monotonic_ns",
        "ended_monotonic_ns",
        "elapsed_ms",
        "first_text_ms",
        "usage",
    }
