# SPDX-License-Identifier: Apache-2.0
"""SGLive gateway injects executor results and confirmations into a capable front session."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest

SGLIVE_ROOT = Path(__file__).resolve().parents[1]
if str(SGLIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLIVE_ROOT))

# Allow running without optional browser/Anthropic SDK dependencies installed.
if "playwright" not in sys.modules:
    try:
        import playwright  # noqa: F401
    except ModuleNotFoundError:
        pw = types.ModuleType("playwright")
        pw_async = types.ModuleType("playwright.async_api")
        pw_async.Error = RuntimeError
        pw_async.Page = object
        pw_async.async_playwright = lambda: None
        sys.modules["playwright"] = pw
        sys.modules["playwright.async_api"] = pw_async
if "anthropic" not in sys.modules:
    try:
        import anthropic  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["anthropic"] = types.ModuleType("anthropic")


from gateway.session.routing import WaitingRequest


class FakeFront:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


@pytest.mark.asyncio
async def test_gateway_injects_done_and_confirm_when_front_supports_it() -> None:
    from gateway.server import Gateway

    gw = Gateway()
    gw.clients.add(object())
    front = FakeFront()
    gw.front = front
    gw.front_supports_inject = True

    broadcasts: list[dict] = []

    async def capture(event: dict) -> None:
        broadcasts.append(event)

    gw.broadcast = capture

    await gw.on_executor_event({"type": "done", "answer": "First paragraph."})
    assert len(front.sent) == 1
    assert front.sent[0]["type"] == "conversation.item.create"
    assert front.sent[0]["item"]["type"] == "message"
    assert front.sent[0]["item"]["role"] == "system"
    assert "First paragraph." in front.sent[0]["item"]["content"][0]["text"]
    assert "spoken_by_front" not in broadcasts[-1]

    confirm_task = asyncio.create_task(
        gw.ask_confirm({"action": "click", "target": "Submit"})
    )
    await asyncio.sleep(0)
    assert len(front.sent) == 2
    assert front.sent[1]["type"] == "conversation.item.create"
    assert "Submit" in front.sent[1]["item"]["content"][0]["text"]
    assert broadcasts[-1]["type"] == "confirm_request"
    assert "spoken_by_front" not in broadcasts[-1]
    gw.pending_confirm.set_result(True)
    assert await confirm_task is True
    assert front.sent[2]["type"] == "response.cancel"

    gw.pending = asyncio.current_task()
    await gw.begin_task("search SGLang", since=None, vision=False)
    assert len(front.sent) == 4
    assert front.sent[3]["type"] == "conversation.item.create"
    assert front.sent[3]["item"]["content"][0]["text"] == "Current task: search SGLang"

    # Long text is clipped to 3000 characters so the server never rejects it.
    assert await gw.front_inject("a" * 3500) is True
    assert len(front.sent[4]["item"]["content"][0]["text"]) == 3000


@pytest.mark.asyncio
async def test_gateway_skips_injection_when_front_lacks_capability() -> None:
    from gateway.server import Gateway

    gw = Gateway()
    front = FakeFront()
    gw.front = front
    gw.front_supports_inject = False

    assert await gw.front_inject("hello") is False
    assert front.sent == []


@pytest.mark.asyncio
async def test_ask_confirm_cancellation_during_front_inject_clears_pending_confirm() -> (
    None
):
    from gateway.server import Gateway

    gw = Gateway()
    gw.clients.add(object())
    inject_started = asyncio.Event()
    release_inject = asyncio.Event()

    class BlockingFront:
        async def send(self, raw: str) -> None:
            inject_started.set()
            await release_inject.wait()

    gw.front = BlockingFront()
    gw.front_supports_inject = True

    confirm_task = asyncio.create_task(
        gw.ask_confirm({"action": "click", "target": "Delete"})
    )
    await asyncio.wait_for(inject_started.wait(), timeout=2)
    assert gw.pending_confirm is not None

    confirm_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await confirm_task

    assert gw.pending_confirm is None


@pytest.mark.asyncio
async def test_stale_stop_skips_response_cancel_after_newer_task_begins() -> None:
    from gateway.server import Gateway

    gw = Gateway()
    front = FakeFront()
    gw.front = front
    gw.front_supports_inject = True
    gw.broadcast = lambda event: asyncio.sleep(0)

    stop_loading_started = asyncio.Event()
    release_stop_loading = asyncio.Event()

    class SlowStoppingExecutor:
        def __init__(self) -> None:
            self.stopped = asyncio.Event()
            self.may_act = asyncio.Event()

        async def stop_loading(self) -> None:
            stop_loading_started.set()
            await release_stop_loading.wait()

    gw.front_response_id = "resp-old"
    gw.executor = SlowStoppingExecutor()
    stop_task = asyncio.create_task(gw.stop("voice"))
    await asyncio.wait_for(stop_loading_started.wait(), timeout=2)

    # The old reply is muted and cancelled before stop_loading() yields.
    assert "resp-old" in gw.cancelled_response_ids
    assert [msg["type"] for msg in front.sent] == ["response.cancel"]

    # A newer task begins and injects its context while the older stop() is still waiting on stop_loading().
    gw.pending = asyncio.current_task()
    await gw.begin_task("open settings", since=None, vision=False)
    assert [msg["type"] for msg in front.sent] == [
        "response.cancel",
        "conversation.item.create",
    ]

    release_stop_loading.set()
    await stop_task

    # Finishing stop_loading() does not emit a second response.cancel that would wipe out the newer task's injection.
    assert [msg["type"] for msg in front.sent] == [
        "response.cancel",
        "conversation.item.create",
    ]


@pytest.mark.asyncio
async def test_delegated_task_done_uses_function_call_output_without_duplicate_front_inject() -> (
    None
):
    from gateway.server import Gateway

    gw = Gateway()
    front = FakeFront()
    gw.front = front
    gw.front_supports_inject = True
    gw.delegate_call_id = "call-1"
    gw.broadcast = lambda event: asyncio.sleep(0)

    await gw.on_executor_event({"type": "done", "answer": "Submitted."})

    assert len(front.sent) == 1
    assert front.sent[0]["type"] == "conversation.item.create"
    assert front.sent[0]["item"] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "Submitted.",
    }
    assert gw.delegate_call_id is None


@pytest.mark.asyncio
async def test_done_with_waiting_request_injects_offer_to_front() -> None:
    from gateway.server import Gateway

    gw = Gateway()
    front = FakeFront()
    gw.front = front
    gw.front_supports_inject = True
    gw.waiting.append(WaitingRequest("open calendar", from_text=False))
    broadcasts: list[dict] = []

    async def capture(event: dict) -> None:
        broadcasts.append(event)

    gw.broadcast = capture

    await gw.on_executor_event(
        {"type": "done", "status": "completed", "answer": "Finished."}
    )

    assert len(front.sent) == 1
    injected = front.sent[0]["item"]["content"][0]["text"]
    assert "Finished." in injected
    assert "open calendar" in injected
    assert broadcasts[-1]["answer"].endswith("Say yes to start.")
    assert gw.offer is not None and gw.offer[0].text == "open calendar"
