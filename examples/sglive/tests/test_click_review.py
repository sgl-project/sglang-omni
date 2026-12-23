"""Scripted model responses for the opt-in repeat review, without a model service."""

import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from PIL import Image


def frame(shade: int) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (320, 200), (shade,) * 3).save(output, "PNG")
    return output.getvalue()


@pytest.mark.parametrize(
    "proposal,enabled,expected",
    [
        (
            "click 250 500 Left\nclick 750 500 Right\nclick 900 900 Tail",
            True,
            [320, 960],
        ),
        ("click 750 500 Right", True, [320, 960]),
        ("click 760 500 Nearby", True, [320, 960, 972.8]),
        ("click 250 500 Left\nclick 750 500 Right", False, [320, 960, 320, 960]),
        ("click 250 500 Left\nclick 850 500 Other", True, [320, 960, 320, 1088]),
        ("click 250 500 Left", True, [320, 960, 320]),
    ],
)
@pytest.mark.parametrize("trailer", ["", "\ndone placed", "\ndone"])
def test_hold_only_a_repeated_prefix(
    monkeypatch: pytest.MonkeyPatch,
    proposal: str,
    enabled: bool,
    expected: list[float],
    trailer: str,
) -> None:
    """A repeated selection and placement used to run before a model could check the placement."""
    bodies = []
    replies = iter(
        ["click 250 500 Left\nclick 750 500 Right" + trailer, proposal, "done checked"]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        chunk = {"choices": [{"delta": {"content": next(replies) + "\n"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

    async def run() -> None:
        page = MagicMock()
        page.url = "https://example.org"
        # The executor may take another screenshot between clicks in one reply.
        page.screenshot = AsyncMock(
            side_effect=lambda **kw: frame((0, 50, 200)[len(bodies)])
        )
        page.wait_for_load_state = AsyncMock()
        page.mouse.click = AsyncMock()
        page.evaluate = AsyncMock(return_value=False)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent = Executor(
                "https://example.org",
                "test",
                Tabs([page]),
                AsyncMock(),
                AsyncMock(),
                http=client,
            )
            agent.may_act.set()
            agent.laid_out = AsyncMock(return_value=None)
            agent.read_focus = MagicMock(return_value=None)
            agent.moved_on = AsyncMock(return_value=False)
            with (
                patch.object(agent, "snap", AsyncMock()),
                patch.object(
                    agent, "read_target", AsyncMock(return_value=("", False, False))
                ),
            ):
                assert await agent.run("click the pad") == "checked"
            assert [
                call.args[0] for call in page.mouse.click.await_args_list
            ] == expected
            assert len(agent.metrics) == len(expected)

    monkeypatch.setattr(executor, "SETTLE_S", 0)
    monkeypatch.setattr(executor, "REVIEW_REPEAT", enabled)
    asyncio.run(run())
    if trailer:
        assert "NOT CONFIRMED YET" in str(bodies[1]["messages"])
    content = bodies[-1]["messages"][-1]["content"]
    if len(expected) == 2:
        assert len(content) == 4
        assert "NOT been executed" in content[-1]["text"]
        assert "Tail" not in content[-1]["text"]
        images = [
            Image.open(
                io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1]))
            )
            for part in content[:-1]
        ]
        assert [img.size for img in images] == [(320, 200), (40, 24), (40, 24)]
        assert [img.getpixel((1, 1))[0] for img in images] == [200, 0, 200]
    else:
        assert len(content) == 2


@pytest.mark.parametrize(
    "decision",
    [
        "done already",
        "click 900 500 New",
        "click 100 500 Pad",
        "error",
        "cancel",
        "navigated",
        "disabled",
    ],
)
def test_review_replaces_the_old_stream_once(
    monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    """A replacement may repeat intentionally, but a cancelled or failed review must not replay the old click."""

    async def run() -> None:
        page = MagicMock()
        page.url = "https://example.org"
        page.screenshot = AsyncMock(return_value=frame(100))
        page.wait_for_load_state = AsyncMock()
        page.mouse.click = AsyncMock()
        page.evaluate = AsyncMock(return_value=False)
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            if len(requests) == 2 and decision == "navigated":
                page.url = "https://example.org/next"
            else:
                pass
            if len(requests) == 3 and decision == "error":
                return httpx.Response(503)
            elif len(requests) == 3 and decision == "cancel":
                raise asyncio.CancelledError
            else:
                text = [
                    "click 100 500 Pad",
                    "click 100 500 Pad\nclick 200 500 Tail",
                    (
                        "done finished"
                        if decision in ("navigated", "disabled")
                        else decision
                    ),
                    "done finished",
                ][len(requests) - 1]
                chunk = {"choices": [{"delta": {"content": text + "\n"}}]}
                return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent = Executor(
                "https://example.org",
                "test",
                Tabs([page]),
                AsyncMock(),
                AsyncMock(),
                http=client,
            )
            agent.may_act.set()
            agent.laid_out = AsyncMock(return_value=None)
            agent.read_focus = MagicMock(return_value=None)
            agent.moved_on = AsyncMock(return_value=False)
            with (
                patch.object(agent, "snap", AsyncMock()),
                patch.object(
                    agent,
                    "read_target",
                    AsyncMock(return_value=("", False, decision == "disabled")),
                ),
            ):
                if decision in ("error", "cancel"):
                    with pytest.raises(
                        httpx.HTTPStatusError
                        if decision == "error"
                        else asyncio.CancelledError
                    ):
                        await agent.run("click the pad")
                else:
                    await agent.run("click the pad")
            expected = [128]
            if decision == "disabled":
                expected.extend([128, 256])
            elif decision.startswith("click"):
                expected.append(1152 if "New" in decision else 128)
            else:
                pass
            assert [
                call.args[0] for call in page.mouse.click.await_args_list
            ] == expected
            assert sum(
                len(body["messages"][-1]["content"]) == 4 for body in requests
            ) == int(decision not in ("navigated", "disabled"))

    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    asyncio.run(run())


@pytest.mark.parametrize(
    "proposal,pass_through",
    [
        ([(100, "Left"), (800, "Right")], True),
        ([(800, "Right")], False),
        ([(100, "Left"), (801, "Right")], False),
        ([(100, "Left"), (800, "Other")], False),
    ],
)
def test_only_the_whole_expected_round_bypasses_review(
    proposal: list[tuple[int, str]], pass_through: bool
) -> None:
    async def run() -> None:
        review = executor.ClickReview(
            b"",
            [(100, 500), (800, 500)],
            expected=((100, 500, "Left"), (800, 500, "Right")),
        )

        async def actions():
            for x, label in proposal:
                yield {"action": "click", "x": x, "y": 500, "element": label}, label

        released = [
            line async for _, line in review.filter_proposal(actions(), AsyncMock())
        ]
        assert released == (["Left", "Right"] if pass_through else [])
        assert bool(review.proposal) != pass_through

    asyncio.run(run())


@pytest.mark.parametrize(
    "first,next_clicks,requested,held",
    [
        ("ABAB", "AB", "", "AB"),
        ("ABABAB", "AB", "", "AB"),
        ("ABCABC", "ABC", "", "ABC"),
        ("ABAB", "ABC", "", "AB"),
        ("ABAB", "B", "", "B"),
        ("ABAB", "AC", "", ""),
        ("ABAB", "A", "", ""),
        ("ABABC", "AB", "", ""),
        ("ABAB", "AB", "AB", ""),
        ("ABAB", "ABAB", "ABAB", ""),
        ("ABAB", "B", "AB", "B"),
        ("ABAB", "AB", "AC", "AB"),
        ("ABAABA", "ABA", "ABA", ""),
        ("ABABABAB", "ABAB", "ABAB", ""),
    ],
)
def test_review_whole_rounds(first, next_clicks, requested, held):
    points = {"A": (200, 500), "B": (500, 500), "C": (800, 500)}

    async def run():
        review = executor.ClickReview(
            b"",
            [points[key] for key in first],
            expected=tuple((*points[key], key) for key in requested),
        )

        async def actions():
            for key in next_clicks:
                x, y = points[key]
                yield {"action": "click", "x": x, "y": y, "element": key}, key

        released = [
            line async for _, line in review.filter_proposal(actions(), AsyncMock())
        ]
        assert released == ([] if held else list(next_clicks))
        assert review.proposal == [points[key] for key in held]

    asyncio.run(run())
