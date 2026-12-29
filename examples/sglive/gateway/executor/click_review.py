"""Hold a possible click repeat until its prefix is unambiguous."""

from __future__ import annotations

import io
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from PIL import Image

# Same tolerance as same_action on the executor's 0-1000 grid.
CLICK_TOLERANCE = 5
# Use the replay's local window of roughly one eighth of the frame per axis.
CROP_WIDTH = 0.125
CROP_HEIGHT = 0.12

Point = tuple[int, int]
LineStream = AsyncGenerator[tuple[dict[str, str | int], str], None]


@runtime_checkable
class HasExpectedClicks(Protocol):
    """An optional, request-local promise of one more explicit click group."""

    @property
    def expected_clicks(self) -> tuple[tuple[int, int, str], ...]: ...


def basic_round(batch: list[Point]) -> list[Point]:
    """Keep the shortest exact multi-target round that tiles the entire reply."""
    if len(set(batch)) >= 2:
        for width in range(2, len(batch) // 2 + 1):
            rounds, remainder = divmod(len(batch), width)
            if not remainder and batch[:width] * rounds == batch:
                return batch[:width]
    return batch


def near(point: Point, target: Point) -> bool:
    return max(abs(point[0] - target[0]), abs(point[1] - target[1])) <= CLICK_TOLERANCE


@dataclass
class ClickReview:
    before: bytes
    previous: list[Point]
    proposal: list[Point] = field(default_factory=list)
    expected: tuple[tuple[int, int, str], ...] = ()

    async def filter_proposal(
        self, stream: LineStream, resolve: Callable[[dict], Awaitable[None]]
    ) -> LineStream:
        """After A B, review A B or B unless explicitly requested. Pass A C through in order."""
        # An explicit group can itself contain multiple identical rounds.
        previous = (
            self.previous[: len(self.expected)]
            if self.expected
            else basic_round(self.previous)
        )
        held = []
        proposed = []
        async with aclosing(stream):
            async for action, line in stream:
                held.append((action, line))
                if action["action"] in ("progress", "note"):
                    continue
                elif action["action"] == "question":
                    for item in held:
                        yield item
                    return
                elif action["action"] == "click":
                    # Only preview a target. Released actions must still resolve against the live page.
                    click = action.copy()
                    await resolve(click)
                else:
                    click = {}
                if "x" in click and "y" in click:
                    point = (int(click["x"]), int(click["y"]))
                    proposed.append((*point, str(click.get("element", ""))))
                    suffix = len(proposed) == 1 and near(point, previous[-1])
                    prefix = near(point, previous[len(proposed) - 1])
                    # A requested A B A starts with the same click as its suffix.
                    requested_prefix = tuple(proposed) == self.expected[: len(proposed)]
                    if (
                        prefix
                        and len(proposed) < len(previous)
                        and (not suffix or requested_prefix)
                    ):
                        continue
                    elif suffix or prefix:
                        if tuple(proposed) != self.expected:
                            self.proposal = [(x, y) for x, y, _ in proposed]
                            return
                        else:
                            pass
                    else:
                        pass
                else:
                    pass
                for item in held:
                    yield item
                async for item in stream:
                    yield item
                    if item[0]["action"] == "question":
                        return
                return
            for item in held:
                yield item

    def crop(self, screenshot: bytes) -> bytes:
        x, y = self.previous[-1]
        with Image.open(io.BytesIO(screenshot)) as image:
            center_x, center_y = round(x * image.width / 1000), round(
                y * image.height / 1000
            )
            radius_x, radius_y = max(1, round(image.width * CROP_WIDTH / 2)), round(
                image.height * CROP_HEIGHT / 2
            )
            box = (
                max(0, center_x - radius_x),
                max(0, center_y - radius_y),
                min(image.width, center_x + radius_x),
                min(image.height, center_y + radius_y),
            )
            region = image.crop(box).convert("RGB")
            region.thumbnail((320, 200))
            output = io.BytesIO()
            region.save(output, "JPEG", quality=90)
            return output.getvalue()
