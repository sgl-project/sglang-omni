"""Hold a possible click repeat until its prefix is unambiguous."""

from __future__ import annotations

import io
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass, field

from PIL import Image

# Same tolerance as same_action on the executor's 0-1000 grid.
CLICK_TOLERANCE = 5
# Use the replay's local window of roughly one eighth of the frame per axis.
CROP_WIDTH = 0.125
CROP_HEIGHT = 0.12

Point = tuple[int, int]
LineStream = AsyncGenerator[tuple[dict[str, str | int], str], None]


def near(point: Point, target: Point) -> bool:
    return max(abs(point[0] - target[0]), abs(point[1] - target[1])) <= CLICK_TOLERANCE


@dataclass
class ClickReview:
    before: bytes
    previous: list[Point]
    proposal: list[Point] = field(default_factory=list)

    async def filter_proposal(self, stream: LineStream) -> LineStream:
        """After A B, pass A C through in order. Discard a reply starting with A B or B."""
        held = []
        async with aclosing(stream):
            async for action, line in stream:
                if action["action"] == "click" and "x" in action and "y" in action:
                    point = (int(action["x"]), int(action["y"]))
                    if not held and near(point, self.previous[-1]):
                        self.proposal = [point]
                        return
                    elif near(point, self.previous[len(held)]):
                        held.append((action, line))
                        if len(held) == len(self.previous):
                            self.proposal = [
                                (int(click["x"]), int(click["y"])) for click, _ in held
                            ]
                            return
                        else:
                            continue
                    else:
                        pass
                else:
                    pass
                for item in held:
                    yield item
                yield action, line
                async for item in stream:
                    yield item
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
