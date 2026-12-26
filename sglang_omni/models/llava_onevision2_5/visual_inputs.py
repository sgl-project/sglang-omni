# SPDX-License-Identifier: Apache-2.0
"""Turn images, videos and live frames into LLaVA-OneVision-2.5 vision inputs."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import av
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as torchvision_functional
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.vision_utils import get_vision_position_ids

from sglang_omni.models.llava_onevision2_5.constants import INVALID_REQUEST_PREFIX
from sglang_omni.models.llava_onevision2_5.hf_config import SPATIAL_MERGE_SIZE
from sglang_omni.models.llava_onevision2_5.pictures import (
    LIVE_PICTURE_FORMATS,
    LIVE_PICTURE_MAX_PIXELS,
    read_picture,
)

try:
    from decord import DECORDError, VideoReader
except ImportError:
    DECORDError = RuntimeError
    VideoReader = None

DEFAULT_SOURCE_FRAMES_PER_SECOND = 30.0
# note (Yanchuan): the recorded reference applies these to a video for any limit a request leaves unset; they are not the checkpoint's still image limits.
DEFAULT_VIDEO_MIN_PIXELS = 256 * 28 * 28
DEFAULT_VIDEO_MAX_PIXELS = 1605632
# note (Yanchuan): source pixels, not those the model sees. A group is what is decoded and resized at once: 36 frames of 720p, 4 of 4K, and always at least one frame.
MAX_GROUP_PIXELS = 32 * 1024**2
MAX_SOURCE_FRAME_PIXELS = 64 * 1024**2
MAX_KEPT_PIXELS = 128 * 1024**2
LIVE_FRAME_MIN_PIXELS = 4096
LIVE_FRAME_MAX_PIXELS = 258048


@dataclass(frozen=True, kw_only=True)
class FrameGrid:
    """Patch grid of one frame; frame_number is milliseconds for a live frame."""

    frame_number: int
    patch_rows: int
    patch_columns: int

    @property
    def pad_count(self) -> int:
        """Placeholder tokens of the frame, one per merged patch."""
        return self.patch_rows * self.patch_columns // SPATIAL_MERGE_SIZE**2


@dataclass(kw_only=True)
class VisualInput:
    kind: Literal["image", "video"]
    pixel_values: torch.Tensor
    patch_positions: torch.Tensor
    frame_grids: list[FrameGrid]
    frame_seconds: list[float]


@dataclass(kw_only=True)
class PromptBudget:
    """Counts the tokens of a prompt as they become known, so one that cannot fit is refused before the work on it."""

    input_limit: int
    token_count: int = 0

    def add(self, token_count: int) -> None:
        self.token_count += token_count
        if self.token_count > self.input_limit:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} the input needs at least {self.token_count} tokens. This model's maximum context length is {self.input_limit} tokens on this server"
            )
        else:
            pass


@dataclass(frozen=True, kw_only=True)
class VideoSampling:
    frames_per_second: float | None = None
    max_frames: int = 64
    min_pixels: int | None = 153664
    max_pixels: int | None = 153664


def select_frame_numbers(
    frame_count: int, source_frames_per_second: float, sampling: VideoSampling
) -> list[int]:
    """Source frame numbers to decode, spread evenly from the first to the last frame."""
    if source_frames_per_second <= 0:
        source_frames_per_second = DEFAULT_SOURCE_FRAMES_PER_SECOND
    else:
        pass
    duration_seconds = frame_count / source_frames_per_second
    if sampling.frames_per_second is not None and sampling.frames_per_second > 0:
        wanted_count = duration_seconds * sampling.frames_per_second
        sample_count = int(min(max(1, wanted_count), sampling.max_frames))
    elif duration_seconds < 10:
        sample_count = 8
    elif duration_seconds < 30:
        sample_count = 16
    else:
        sample_count = sampling.max_frames
    if frame_count <= sample_count:
        return list(range(frame_count))
    else:
        return torch.linspace(0, frame_count - 1, sample_count).round().long().tolist()


def resized_frame_size(
    frame_size: tuple[int, int], *, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Height and width after a resize to multiples of factor within the pixel limits."""
    try:
        return smart_resize(
            *frame_size, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
    except ValueError as error:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} {error}") from error


def frame_pad_count(
    frame_size: tuple[int, int], image_processor: Qwen2VLImageProcessor
) -> int:
    """Placeholder tokens a frame of this height and width will take once the image processor resized it."""
    merged_patch_size = image_processor.patch_size * image_processor.merge_size
    height, width = resized_frame_size(
        frame_size,
        factor=merged_patch_size,
        min_pixels=image_processor.size.shortest_edge,
        max_pixels=image_processor.size.longest_edge,
    )
    return height * width // merged_patch_size**2


def build_visual_input(
    *,
    kind: Literal["image", "video"],
    frames: list[Image.Image],
    frame_numbers: list[int],
    frame_seconds: list[float],
    min_pixels: int,
    max_pixels: int,
    image_processor: Qwen2VLImageProcessor,
) -> VisualInput:
    """Run the image processor over the frames and place every patch in time and space."""
    try:
        processed = image_processor(
            images=frames,
            size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
            return_tensors="pt",
        )
    except ValueError as error:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} {error}") from error
    grids = processed["image_grid_thw"]
    frame_grids = [
        FrameGrid(
            frame_number=frame_number,
            patch_rows=patch_rows,
            patch_columns=patch_columns,
        )
        for frame_number, (_, patch_rows, patch_columns) in zip(
            frame_numbers, grids.tolist(), strict=True
        )
    ]
    # note (Yanchuan): the processor emits patches block by block, and so are these rows and columns ordered.
    patch_places = get_vision_position_ids(grids, image_processor.merge_size)
    patch_times = torch.tensor(frame_numbers).repeat_interleave(grids.prod(-1))
    return VisualInput(
        kind=kind,
        pixel_values=processed["pixel_values"],
        patch_positions=torch.column_stack([patch_times, patch_places]),
        frame_grids=frame_grids,
        frame_seconds=frame_seconds,
    )


def prepare_image(
    image: Image.Image,
    image_processor: Qwen2VLImageProcessor,
    *,
    budget: PromptBudget | None = None,
) -> VisualInput:
    """A still image, resized only by the checkpoint's own pixel limits."""
    if budget is None:
        pass
    else:
        budget.add(frame_pad_count((image.height, image.width), image_processor))
    return build_visual_input(
        kind="image",
        frames=[image],
        frame_numbers=[0],
        frame_seconds=[],
        min_pixels=image_processor.size.shortest_edge,
        max_pixels=image_processor.size.longest_edge,
        image_processor=image_processor,
    )


class ProgressCheck(Protocol):
    """Raises when the work it is called from must not go on."""

    def __call__(self) -> None: ...


@contextmanager
def decoder_errors() -> Iterator[None]:
    """Report a failure of the video decoder as a request error."""
    try:
        yield
    except (DECORDError, RuntimeError) as error:
        # note (Yanchuan): the decoder message can name a server or temporary path, so it stays in the exception chain only.
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the video could not be decoded"
        ) from error


def stated_frame_size(video: Path) -> tuple[int, int]:
    """Width and height that the container of a video states; a video whose size cannot be read within the limit is a request error."""
    # note (Yanchuan): PyAV 19 removed metadata_errors from av.open; before that, a file with odd metadata cannot be opened without it.
    metadata_settings = (
        {"metadata_errors": "ignore"} if int(av.__version__.split(".")[0]) < 19 else {}
    )
    width, height = 0, 0
    failure: Exception | None = None
    try:
        # note (Yanchuan): opening a video can decode a frame to learn more about it. max_pixels refuses that for a frame over the limit, and most containers then report no size.
        with av.open(
            str(video),
            options={"max_pixels": str(MAX_SOURCE_FRAME_PIXELS)},
            **metadata_settings,
        ) as container:
            codec_context = container.streams.best("video").codec_context
            width, height = codec_context.width, codec_context.height
    except Exception as error:
        # note (Yanchuan): only the file can fail here, in more ways than PyAV has error types for, and a file without a video stream has no codec context.
        failure = error
    if width * height > 0:
        return width, height
    else:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the frame size of the video could not be read, or is over {MAX_SOURCE_FRAME_PIXELS} pixels"
        ) from failure


def check_frame_size(width: int, height: int) -> None:
    if width * height > MAX_SOURCE_FRAME_PIXELS:
        raise ValueError(
            f"{INVALID_REQUEST_PREFIX} the video has {width}x{height} pixels per frame, and at most {MAX_SOURCE_FRAME_PIXELS} are allowed"
        )
    else:
        pass


def decode_frames(video_reader: VideoReader, frame_numbers: list[int]) -> torch.Tensor:
    """The frames at the size of the source, as [frames, height, width, 3] bytes."""
    with decoder_errors():
        return torch.from_numpy(video_reader.get_batch(frame_numbers).asnumpy())


def prepare_video(
    video: Path | bytes,
    sampling: VideoSampling,
    image_processor: Qwen2VLImageProcessor,
    *,
    budget: PromptBudget | None = None,
    decode_threads: int = 0,
    check_progress: ProgressCheck | None = None,
) -> VisualInput:
    """Decode the sampled frames of a video, resize them to the request's limits and process them; decode_threads 0 lets the decoder choose, and check_progress runs before every group of frames and before they are processed together."""
    if VideoReader is None:
        raise RuntimeError(
            "LLaVA-OneVision-2.5 video input needs decord==0.6.0, which is published for Linux x86_64 only"
        )
    elif isinstance(video, bytes):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as temporary_video:
            temporary_video.write(video)
            temporary_video.flush()
            return prepare_video(
                Path(temporary_video.name),
                sampling,
                image_processor,
                budget=budget,
                decode_threads=decode_threads,
                check_progress=check_progress,
            )
    else:
        check_frame_size(*stated_frame_size(video))
        with decoder_errors():
            video_reader = VideoReader(str(video), num_threads=decode_threads)
            source_frames_per_second = video_reader.get_avg_fps()
            frame_count = len(video_reader)
    if source_frames_per_second <= 0:
        source_frames_per_second = DEFAULT_SOURCE_FRAMES_PER_SECOND
    else:
        pass
    if frame_count == 0:
        raise ValueError(f"{INVALID_REQUEST_PREFIX} the video has no frames")
    else:
        frame_numbers = select_frame_numbers(
            frame_count, source_frames_per_second, sampling
        )
    _, source_height, source_width, _ = decode_frames(video_reader, [0]).shape
    # note (Yanchuan): the frames can differ from what the container states.
    check_frame_size(source_width, source_height)
    source_frame_pixels = source_height * source_width
    frames_per_group = max(1, MAX_GROUP_PIXELS // source_frame_pixels)
    # note (Yanchuan): this first resize aligns to two patches; the image processor then resizes again to three, and the recorded pixels need both.
    resized_size = resized_frame_size(
        (source_height, source_width),
        factor=image_processor.patch_size * 2,
        min_pixels=(
            DEFAULT_VIDEO_MIN_PIXELS
            if sampling.min_pixels is None
            else sampling.min_pixels
        ),
        max_pixels=(
            DEFAULT_VIDEO_MAX_PIXELS
            if sampling.max_pixels is None
            else sampling.max_pixels
        ),
    )
    if budget is None:
        pass
    else:
        budget.add(len(frame_numbers) * frame_pad_count(resized_size, image_processor))
    frames: list[Image.Image] = []
    kept_pixels = source_frame_pixels
    for group_start in range(0, len(frame_numbers), frames_per_group):
        if check_progress is None:
            pass
        else:
            check_progress()
        group = frame_numbers[group_start : group_start + frames_per_group]
        group_pixels = len(group) * source_frame_pixels
        if kept_pixels + group_pixels > MAX_KEPT_PIXELS:
            # note (Yanchuan): the decoder keeps every frame of a dense run, 45 MiB for one of 4K, until it is sent to another place.
            with decoder_errors():
                video_reader.seek(0)
            kept_pixels = group_pixels
        else:
            kept_pixels += group_pixels
        # note (Yanchuan): no name holds the decoded group, so it is gone before the next one is decoded.
        resized_frames = torchvision_functional.resize(
            decode_frames(video_reader, group).permute(0, 3, 1, 2).contiguous(),
            list(resized_size),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        frames.extend(
            Image.fromarray(pixels)
            for pixels in resized_frames.permute(0, 2, 3, 1).contiguous().numpy()
        )
    if check_progress is None:
        pass
    else:
        check_progress()
    return build_visual_input(
        kind="video",
        frames=frames,
        frame_numbers=frame_numbers,
        frame_seconds=[number / source_frames_per_second for number in frame_numbers],
        min_pixels=image_processor.size.shortest_edge,
        max_pixels=image_processor.size.longest_edge,
        image_processor=image_processor,
    )


def prepare_live_frame(
    frame: bytes, milliseconds: int, image_processor: Qwen2VLImageProcessor
) -> VisualInput:
    """One encoded frame of a live stream, stamped with its arrival time."""
    return build_visual_input(
        kind="video",
        frames=[
            read_picture(
                frame,
                formats=LIVE_PICTURE_FORMATS,
                max_pixels=LIVE_PICTURE_MAX_PIXELS,
            )
        ],
        frame_numbers=[milliseconds],
        frame_seconds=[milliseconds / 1000],
        min_pixels=LIVE_FRAME_MIN_PIXELS,
        max_pixels=LIVE_FRAME_MAX_PIXELS,
        image_processor=image_processor,
    )
