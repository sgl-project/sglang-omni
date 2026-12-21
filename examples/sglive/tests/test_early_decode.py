"""Only use a draft when the normal step builds the identical request."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from test_frame_prefill import jpeg, reply


@pytest.mark.parametrize(
    "case", ["hit", "pixels", "title", "error", "cancel", "hold", "timeout", "prefill"]
)
def test_verified_decode(case):
    async def run():
        page = MagicMock()
        page.screenshot = AsyncMock(return_value=jpeg(120))
        page.wait_for_load_state = AsyncMock()
        page.evaluate = AsyncMock(return_value=False)
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        agent.may_act.set()
        history = ["click 50 50 next"]
        started = asyncio.Event()
        closed = asyncio.Event()
        requests = []
        responses = []

        async def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                started.set()
                if case == "cancel":
                    try:
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                if case == "error":
                    return httpx.Response(503)
            response = reply(
                "done draft"
                if len(requests) == 1 and case != "timeout"
                else "done normal"
            )
            responses.append(response)
            return response

        async def slow():
            await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:

            async def settle():
                async with agent.prefilling(client):
                    if case == "timeout":
                        with patch.object(agent, "screenshot", slow):
                            await agent.settle("test", history, None, None, client)
                    else:
                        await agent.settle("test", history, None, None, client)
                    if case == "prefill":
                        assert agent.draft is None
                        return
                    assert agent.metrics == []
                    agent.emit.assert_not_called()
                    if case == "hold":
                        agent.may_act.clear()
                    if case == "title":
                        agent.tabs.describe = AsyncMock(return_value="different tab")
                    image = jpeg(121 if case == "pixels" else 120)
                    actions = [
                        action
                        async for action, _ in agent.ask_model(
                            client, "test", history, "", image
                        )
                    ]
                    assert agent.draft_missed == (
                        case in {"pixels", "title", "hold", "error"}
                    )
                    if agent.draft_missed:
                        page.screenshot.reset_mock()
                        await agent.settle("test", history, None, None, client)
                        page.screenshot.assert_not_awaited()
                    assert actions[0]["answer"] == (
                        "draft" if case == "hit" else "normal"
                    )

            with patch.multiple(
                executor,
                EARLY_DECODE=True,
                PREFILL=case == "prefill",
                SETTLE_S=0.1,
                PREFILL_PERIOD_S=0.02,
            ):
                if case == "cancel":
                    task = asyncio.create_task(settle())
                    await asyncio.wait_for(started.wait(), 1)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert closed.is_set()
                else:
                    await settle()
            assert agent.draft is None
            if case == "prefill":
                assert requests and all(body["max_tokens"] == 1 for body in requests)
            else:
                assert len(requests) == (
                    1 if case in ("hit", "timeout", "cancel") else 2
                )
            assert all(response.is_closed for response in responses)

    asyncio.run(run())


def test_hold_invalidates_a_pending_draft_even_after_release():
    from gateway.server import Gateway

    async def run():
        agent = Executor(
            "https://example.org/v1", "test", Tabs([]), AsyncMock(), AsyncMock()
        )
        gateway = MagicMock(pending=None, executor=agent, speech=[])
        agent.may_act.set()
        started = asyncio.Event()
        resume = asyncio.Event()
        body = executor.line_body("test", "image", "text")

        async def respond():
            started.set()
            await resume.wait()
            response = reply("done stale")
            response.request = httpx.Request("POST", "https://example.org")
            return response

        async def interrupt():
            await started.wait()
            Gateway.hold(gateway)
            Gateway.release(gateway)
            resume.set()

        agent.draft_body = body
        agent.draft = asyncio.create_task(respond())
        interrupt_task = asyncio.create_task(interrupt())
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: reply("done fresh"))
        ) as client:
            async with agent.line_response(client, body) as response:
                assert b"done fresh" in await response.aread()
        await interrupt_task
        assert agent.draft is None

    asyncio.run(run())


@pytest.mark.parametrize("moving", [False, True])
def test_skip_unchanged_or_moving_frames(moving):
    async def run():
        agent = Executor(
            "https://example.org/v1", "test", Tabs([]), AsyncMock(), AsyncMock()
        )
        agent.tabs.pages.append(MagicMock(evaluate=AsyncMock(return_value=False)))
        frames = [jpeg(110), jpeg(120), jpeg(130)] if moving else [jpeg(100), jpeg(100)]
        agent.may_act.set()
        client = MagicMock()
        with (
            patch.object(agent, "screenshot", AsyncMock(side_effect=frames)),
            patch.multiple(
                executor,
                EARLY_DECODE=True,
                PREFILL=False,
                SETTLE_S=0.1,
                PREFILL_PERIOD_S=0.02,
            ),
        ):
            await agent.settle(
                "test", ["click"], executor.ScreenSample(jpeg(100)), None, client
            )
        client.send.assert_not_called()
        assert agent.draft is None

    asyncio.run(run())


@pytest.mark.parametrize("shades", [(100, 200), (140, 200, 200)])
def test_retry_after_delayed_change_or_short_animation(shades):
    async def run():
        agent = Executor(
            "https://example.org/v1", "test", Tabs([]), AsyncMock(), AsyncMock()
        )
        agent.may_act.set()
        agent.tabs.pages.append(MagicMock(evaluate=AsyncMock(return_value=False)))
        requests = []

        async def handle(request):
            requests.append(json.loads(request.content))
            return reply("done saved")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with (
                patch.object(
                    agent,
                    "screenshot",
                    AsyncMock(side_effect=[jpeg(x) for x in shades]),
                ),
                patch.object(agent, "step_text", AsyncMock(return_value="step")),
                patch.multiple(
                    executor,
                    EARLY_DECODE=True,
                    PREFILL=False,
                    SETTLE_S=0.2,
                    PREFILL_PERIOD_S=0.025,
                ),
            ):
                async with agent.prefilling(client):
                    await agent.settle(
                        "test",
                        ["click"],
                        executor.ScreenSample(jpeg(100)),
                        None,
                        client,
                    )
                    assert agent.draft is not None
                    agent.emit.assert_not_called()
                    async with agent.line_response(
                        client,
                        executor.line_body(
                            "test", executor.data_url(jpeg(200)), "step"
                        ),
                    ) as response:
                        assert b"done saved" in await response.aread()
                    assert len(requests) == 1

    asyncio.run(run())


def test_busy_page_skips_speculation():
    page = MagicMock(evaluate=AsyncMock(return_value=True))
    agent = Executor(
        "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
    )
    with patch.object(agent, "screenshot", AsyncMock()) as capture:
        assert asyncio.run(agent.draft_frame(None, float("inf"))) is None
        capture.assert_not_awaited()
