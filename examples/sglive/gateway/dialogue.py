"""Optional browser check for repeated clicks on bordered dialogue panels."""

from __future__ import annotations

import io
from enum import Enum

from PIL import Image, ImageChops, ImageStat

# Measured in screenshot pixels on the 1280 x 800 browser viewport.
HALF_WIDTH = 120
MIN_DISTANCE = 16
# Allow clicks on the first line of a tall panel without expanding the
# maximum distance between its edges.
SEARCH_HEIGHT = 160
MAX_PANEL_HEIGHT = 238
MIN_CONTRAST = 50
REPEAT_RADIUS = 8


class PanelChange(Enum):
    UNCHANGED = "unchanged"
    CHANGED = "changed"
    LOST = "lost"


def repeats(point: tuple[float, float], previous: tuple[float, float]) -> bool:
    return max(abs(a - b) for a, b in zip(point, previous)) <= REPEAT_RADIUS


def _bounds(
    band: Image.Image, y: int, min_distance: int = MIN_DISTANCE
) -> tuple[int, int] | None:
    rows = band.resize((1, band.height), Image.Resampling.BOX).tobytes()
    edges = []
    for direction in (-1, 1):
        for offset in range(min_distance, SEARCH_HEIGHT):
            row = y + direction * offset
            if not 0 <= row < band.height:
                break
            if abs(rows[row] - rows[row - direction]) >= MIN_CONTRAST:
                edges.append(row)
                break
    if len(edges) != 2:
        return None
    top, bottom = edges
    if bottom - top > MAX_PANEL_HEIGHT:
        return None
    return top, bottom


def compare_panel(
    before: bytes, after: bytes, point: tuple[float, float]
) -> PanelChange | None:
    """Compare the text band only when two long horizontal edges bracket the click."""
    x, y = map(round, point)
    left, right = x - HALF_WIDTH, x + HALF_WIDTH
    with Image.open(io.BytesIO(before)) as image:
        if left < 0 or right > image.width or not 0 <= y < image.height:
            return None
        size = image.size
        band = image.crop((left, 0, right, image.height)).convert("L")
    bounds = _bounds(band, y)
    if bounds is None:
        return None
    top, bottom = bounds
    with Image.open(io.BytesIO(after)) as image:
        if image.size != size:
            return None
        current_band = image.crop((left, 0, right, image.height)).convert("L")
    current = current_band.crop((0, top, band.width, bottom + 1))
    previous = band.crop((0, top, band.width, bottom + 1))
    delta = ImageChops.difference(current, previous)
    edge_changes = [
        ImageStat.Stat(delta.crop((0, row, delta.width, row + 1))).mean[0]
        for row in (0, delta.height - 1)
    ]
    if min(edge_changes) >= MIN_CONTRAST:
        # A restyled or shifted control can still bracket the same click.
        if _bounds(current_band, y, min_distance=1) is not None:
            return None
        return PanelChange.LOST
    if max(edge_changes) >= MIN_CONTRAST:
        return None
    interior = delta.crop((0, 2, delta.width, delta.height - 2))
    if ImageStat.Stat(interior).mean[0] < 0.5:
        return PanelChange.UNCHANGED
    return PanelChange.CHANGED
