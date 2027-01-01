"""Scripted model responses for the opt-in repeat review, without a model service."""

import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway.executor import browser, executor
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patch_all
from PIL import Image


def frame(shade: int) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (320, 200), (shade,) * 3).save(output, "PNG")
    return output.getvalue()


@pytest.mark.parametrize(
    "proposal,enabled,expected,progress_at",
    [
        (
            "click 250 500 Left\nclick 750 500 Right\nclick 900 900 Tail",
            True,
            [320, 960],
            "",
        ),
        ("click 750 500 Right", True, [320, 960], ""),
        ("click 760 500 Nearby", True, [320, 960, 972.8], ""),
        ("click 250 500 Left\nclick 750 500 Right", False, [320, 960, 320, 960], ""),
        ("click 250 500 Left\nclick 850 500 Other", True, [320, 960, 320, 1088], ""),
        ("click 250 500 Left", True, [320, 960, 320], ""),
        ("click 250 500 Left\nclick 750 500 Right", True, [320, 960], "head"),
        ("click 250 500 Left\nclick 750 500 Right", True, [320, 960], "middle"),
        ("click 250 500 Left\nclick 750 500 Right", True, [320, 960], "tail"),
    ],
)
@pytest.mark.parametrize("trailer", ["", "\ndone placed", "\ndone"])
def test_hold_only_a_repeated_prefix(
    monkeypatch: pytest.MonkeyPatch,
    proposal: str,
    enabled: bool,
    expected: list[float],
    trailer: str,
    progress_at: str,
) -> None:
    """A repeated selection and placement used to run before a model could check the placement."""
    bodies = []
    first = "click 250 500 Left\nclick 750 500 Right"
    if progress_at:
        position = {"head": 0, "middle": 1, "tail": 2}[progress_at]
        first_lines, proposal_lines = first.splitlines(), proposal.splitlines()
        first_lines.insert(position, "progress Checked the target")
        proposal_lines.insert(position, "progress Checked the target")
        first, proposal = "\n".join(first_lines), "\n".join(proposal_lines)
    replies = iter([first + trailer, proposal, "done checked"])

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        chunk = {"choices": [{"delta": {"content": next(replies) + "\n"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

    async def run() -> None:
        page = MagicMock(url="http://site/", title=AsyncMock(return_value=""))
        page.url = "https://example.org"
        # The executor may take another screenshot between clicks in one reply.
        page.screenshot = AsyncMock(
            side_effect=lambda **kw: frame((0, 50, 200)[len(bodies)])
        )
        page.wait_for_load_state = AsyncMock()
        page.evaluate = AsyncMock(return_value=[])
        page.evaluate_handle = AsyncMock(
            return_value=MagicMock(
                as_element=MagicMock(return_value=None), dispose=AsyncMock()
            )
        )
        page.mouse.click = AsyncMock()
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
            agent.read_page_lines = AsyncMock(return_value=None)
            agent.read_focus = MagicMock(return_value=None)
            agent.moved_on = AsyncMock(return_value=False)
            agent.may_lose = AsyncMock(return_value=False)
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

    monkeypatch.setattr(browser, "SETTLE_S", 0)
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
        page = MagicMock(url="http://site/", title=AsyncMock(return_value=""))
        page.url = "https://example.org"
        page.screenshot = AsyncMock(return_value=frame(100))
        page.wait_for_load_state = AsyncMock()
        page.mouse.click = AsyncMock()
        page.evaluate = AsyncMock(return_value=False)
        page.evaluate_handle = AsyncMock(
            return_value=MagicMock(
                as_element=MagicMock(return_value=None), dispose=AsyncMock()
            )
        )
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
            agent.read_page_lines = AsyncMock(return_value=None)
            agent.read_focus = MagicMock(return_value=None)
            agent.moved_on = AsyncMock(return_value=False)
            agent.may_lose = AsyncMock(return_value=False)
            with (
                patch.object(agent, "snap", AsyncMock()),
                patch.object(
                    agent,
                    "read_target",
                    AsyncMock(return_value=("", False, decision == "disabled")),
                ),
            ):
                if decision == "cancel":
                    with pytest.raises(asyncio.CancelledError):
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
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "LOST_REPLY_WAITS_S", (0,))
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


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("progress_at", [0, 1])
def test_progress_preserves_the_requested_round_and_held_proposal_order(
    requested: bool, progress_at: int
) -> None:
    """A progress update must neither release a repeat nor count as one of its clicks."""

    async def run() -> None:
        expected = ((100, 500, "Left"), (800, 500, "Right"))
        review = executor.ClickReview(
            b"", [(100, 500), (800, 500)], expected=expected if requested else ()
        )
        actions = [
            ({"action": "click", "x": x, "y": y, "element": name}, name)
            for x, y, name in expected
        ]
        actions.insert(
            progress_at, ({"action": "progress", "text": "Checked"}, "progress")
        )

        async def stream():
            for action in actions:
                yield action

        released = [
            line async for _, line in review.filter_proposal(stream(), AsyncMock())
        ]
        assert released == ([line for _, line in actions] if requested else [])
        assert review.proposal == ([] if requested else [(100, 500), (800, 500)])

    asyncio.run(run())


def test_question_is_a_hard_boundary_for_the_production_review_filter() -> None:
    """Review must never consume a stale GUI action after a clarification question."""

    async def run() -> None:
        review = executor.ClickReview(b"", [(100, 500), (800, 500)])
        reached_tail = MagicMock()

        async def stream():
            yield {"action": "click", "x": 100, "y": 500}, "Left"
            yield {"action": "progress", "text": "Checked"}, "progress"
            yield {"action": "question", "text": "Which?"}, "question"
            reached_tail()
            yield {"action": "key", "key": "Enter"}, "stale key"

        released = [
            line async for _, line in review.filter_proposal(stream(), AsyncMock())
        ]
        assert released == ["Left", "progress", "question"]
        reached_tail.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("progress_at", [0, 1])
def test_requested_round_with_repeated_endpoint_ignores_progress_in_prefix_count(
    progress_at: int,
) -> None:
    """Progress must not make the requested A-B-A prefix look like an unrequested suffix."""

    async def run() -> None:
        expected = ((100, 500, "Left"), (800, 500, "Right"), (100, 500, "Left"))
        review = executor.ClickReview(
            b"", [(x, y) for x, y, name in expected], expected=expected
        )
        actions = [
            ({"action": "click", "x": x, "y": y, "element": name}, name)
            for x, y, name in expected
        ]
        actions.insert(
            progress_at, ({"action": "progress", "text": "Checked"}, "progress")
        )

        async def stream():
            for action in actions:
                yield action

        released = [
            line async for _, line in review.filter_proposal(stream(), AsyncMock())
        ]
        assert released == [line for _, line in actions] and not review.proposal

    asyncio.run(run())


def test_complete_repeat_before_question_is_held_without_reading_the_question() -> None:
    """A question cannot release an already complete repeated click proposal."""

    async def run() -> None:
        review = executor.ClickReview(b"", [(100, 500), (800, 500)])
        reached_question = MagicMock()

        async def stream():
            yield {"action": "click", "x": 100, "y": 500}, "Left"
            yield {"action": "progress", "text": "Checked"}, "progress"
            yield {"action": "click", "x": 800, "y": 500}, "Right"
            reached_question()
            yield {"action": "question", "text": "Which?"}, "question"
            pytest.fail("Review consumed an action after the question")

        released = [
            line async for _, line in review.filter_proposal(stream(), AsyncMock())
        ]
        assert not released and review.proposal == [(100, 500), (800, 500)]
        reached_question.assert_not_called()

    asyncio.run(run())


def test_repeat_review_reports_proposed_clicks_in_pixels_for_deepseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In pixel mode, the repeat review prompt must report pixel coordinates, not 0-1000 grid numbers."""
    bodies = []
    replies = iter(["click 1000 600 Target", "click 1000 600 Target", "done checked"])

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        chunk = {"choices": [{"delta": {"content": next(replies) + "\n"}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

    async def run() -> None:
        page = MagicMock(url="http://site/", title=AsyncMock(return_value=""))
        page.url = "https://example.org"
        page.screenshot = AsyncMock(
            side_effect=lambda **kw: frame((0, 50, 200)[len(bodies)])
        )
        page.wait_for_load_state = AsyncMock()
        page.evaluate = AsyncMock(return_value=[])
        page.evaluate_handle = AsyncMock(
            return_value=MagicMock(
                as_element=MagicMock(return_value=None), dispose=AsyncMock()
            )
        )
        page.mouse.click = AsyncMock()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent = Executor(
                "https://example.org",
                "deepseek-flash",
                Tabs([page]),
                AsyncMock(),
                AsyncMock(),
                http=client,
            )
            agent.may_act.set()
            agent.laid_out = AsyncMock(return_value=None)
            agent.read_page_lines = AsyncMock(return_value=None)
            agent.read_focus = MagicMock(return_value=None)
            agent.moved_on = AsyncMock(return_value=False)
            agent.may_lose = AsyncMock(return_value=False)
            with (
                patch.object(agent, "snap", AsyncMock()),
                patch.object(
                    agent, "read_target", AsyncMock(return_value=("", False, False))
                ),
            ):
                assert await agent.run("click target") == "checked"
            assert page.mouse.click.await_count == 1

    monkeypatch.setattr(browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    asyncio.run(run())
    review_text = bodies[-1]["messages"][-1]["content"][-1]["text"]
    assert "Proposed clicks [(1000, 600)] have NOT been executed." in review_text
    assert "(781, 750)" not in review_text
