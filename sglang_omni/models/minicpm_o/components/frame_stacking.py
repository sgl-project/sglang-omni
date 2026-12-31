# SPDX-License-Identifier: Apache-2.0
"""The checkpoint's high-refresh collage: the later camera frames of a unit tiled into one image."""

from PIL import Image

CELL_BACKGROUND_RGB = (255, 255, 255)
SEPARATOR_RGB = (0, 0, 0)
SEPARATOR_PIXELS = 6
GRID_FRAME_COUNT = 4


def stacked_frame(frames: list[Image.Image]) -> Image.Image:
    """Tile frames in reading order with separators only at the joints.

    Four frames form a 2x2 grid, two or three the row or column closest to square, any other count one row.
    """
    cell_width = max(frame.width for frame in frames)
    cell_height = max(frame.height for frame in frames)

    def distance_from_square(rows: int, columns: int) -> float:
        canvas_width = columns * cell_width + (columns - 1) * SEPARATOR_PIXELS
        canvas_height = rows * cell_height + (rows - 1) * SEPARATOR_PIXELS
        return abs(canvas_width / max(1, canvas_height) - 1.0)

    if len(frames) == GRID_FRAME_COUNT:
        rows, columns = 2, 2
    elif len(frames) in (2, 3):
        row_distance = distance_from_square(1, len(frames))
        column_distance = distance_from_square(len(frames), 1)
        if len(frames) == 2 and row_distance == column_distance:
            mean_aspect_ratio = sum(
                frame.width / max(1, frame.height) for frame in frames
            ) / len(frames)
            rows, columns = (1, 2) if mean_aspect_ratio >= 1.0 else (2, 1)
        elif column_distance < row_distance:
            rows, columns = len(frames), 1
        else:
            rows, columns = 1, len(frames)
    else:
        rows, columns = 1, len(frames)

    canvas = Image.new(
        "RGB",
        (
            columns * cell_width + (columns - 1) * SEPARATOR_PIXELS,
            rows * cell_height + (rows - 1) * SEPARATOR_PIXELS,
        ),
        SEPARATOR_RGB,
    )
    for index, frame in enumerate(frames):
        row, column = divmod(index, columns)
        scale = min(cell_width / frame.width, cell_height / frame.height)
        resized_width = max(1, round(frame.width * scale))
        resized_height = max(1, round(frame.height * scale))
        cell = Image.new("RGB", (cell_width, cell_height), CELL_BACKGROUND_RGB)
        cell.paste(
            frame.convert("RGB").resize(
                (resized_width, resized_height), Image.Resampling.BICUBIC
            ),
            ((cell_width - resized_width) // 2, (cell_height - resized_height) // 2),
        )
        canvas.paste(
            cell,
            (
                column * (cell_width + SEPARATOR_PIXELS),
                row * (cell_height + SEPARATOR_PIXELS),
            ),
        )
    return canvas
