# SPDX-License-Identifier: Apache-2.0
"""Tests for video audio extraction."""

from __future__ import annotations

import asyncio
import functools
import threading
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.prompt_frontend import render_ordered_chat
from sglang_omni.models.minicpm_o.video_frontend import MAX_VIDEO_FRAMES
from sglang_omni.preprocessing import audio, image, video
from sglang_omni.preprocessing.resource_connector import MultiModalResourceConnector
from sglang_omni.serve.openai_errors import (
    generation_error_status_code,
    is_bad_request_error,
)

MPEG4_KEYFRAME_INTERVAL = 2


def write_mpeg4_video(path: Path, *, frame_count: int, faststart: bool = False) -> None:
    options = {"movflags": "faststart"} if faststart else {}
    with video.av.open(str(path), mode="w", options=options) as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            pixels = np.full((64, 64, 3), (index * 15) % 256, dtype=np.uint8)
            frame = video.av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_video_with_audio(path: Path) -> None:
    with video.av.open(str(path), mode="w") as container:
        frames = container.add_stream("mpeg4", rate=10)
        frames.width = frames.height = 64
        frames.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=8000)
        audio.layout = "stereo"
        for _ in range(2):
            frame = video.av.VideoFrame.from_ndarray(
                np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in frames.encode(frame):
                container.mux(packet)
        for packet in frames.encode():
            container.mux(packet)
        samples = np.sin(2 * np.pi * 440 * np.arange(1600) / 8000).astype(np.float32)
        frame = video.av.AudioFrame.from_ndarray(
            np.stack([samples, samples]), format="fltp", layout="stereo"
        )
        frame.sample_rate = 8000
        frame.pts = 0
        for packet in audio.encode(frame):
            container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)


@pytest.mark.parametrize("has_frame", [False, True])
def test_invalid_video_probe_is_bounded(monkeypatch, has_frame):
    packets = []

    class Container:
        streams = [SimpleNamespace(type="video", codec_context=object())]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def demux(self, stream):
            while True:
                packets.append(1)
                assert len(packets) <= 32
                yield SimpleNamespace(decode=lambda: [object()] if has_frame else [])

    monkeypatch.setattr(video.av, "open", lambda path: Container())
    assert not video.is_invalid_video(Path("video.mp4"), RuntimeError("reader failed"))
    assert len(packets) == 32


@pytest.mark.parametrize("cut_fraction", [0.25, 0.5, 0.75, 0.95])
def test_faststart_video_cut_partway_is_invalid_media(
    tmp_path, monkeypatch, cut_fraction
) -> None:
    path = tmp_path / "clip.mp4"
    write_mpeg4_video(path, frame_count=16, faststart=True)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * cut_fraction)])

    def fail(_item):
        raise AttributeError("module 'torchvision.io' has no attribute 'read_video'")

    monkeypatch.setattr(
        video.qwen_vision, "get_video_reader_backend", lambda: "torchvision"
    )
    monkeypatch.setattr(
        video.qwen_vision, "VIDEO_READER_BACKENDS", {"torchvision": fail}
    )

    with pytest.raises(video.VideoDecodeError, match="Invalid media data") as caught:
        video.load_video_path(path, decode_threads=16)

    assert is_bad_request_error(caught.value)


def test_whole_faststart_video_with_reader_failure_keeps_backend_error(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "clip.mp4"
    write_mpeg4_video(path, frame_count=16, faststart=True)

    def fail(_item):
        raise RuntimeError("reader unavailable")

    monkeypatch.setattr(
        video.qwen_vision, "get_video_reader_backend", lambda: "torchvision"
    )
    monkeypatch.setattr(
        video.qwen_vision, "VIDEO_READER_BACKENDS", {"torchvision": fail}
    )

    with pytest.raises(
        video.VideoDecodeError, match="Failed to decode video"
    ) as caught:
        video.load_video_path(path, decode_threads=16)

    assert not is_bad_request_error(caught.value)


def test_single_frame_video_is_invalid_media(tmp_path, monkeypatch) -> None:
    path = tmp_path / "single.mp4"
    write_mpeg4_video(path, frame_count=1)

    class SingleFrameDecoder:
        def __init__(self, source, *, num_ffmpeg_threads):
            self.metadata = SimpleNamespace(average_fps=4.0, num_frames=1)

    monkeypatch.setattr(video, "VideoDecoder", SingleFrameDecoder)
    monkeypatch.setattr(
        video.qwen_vision, "get_video_reader_backend", lambda: "torchcodec"
    )

    with pytest.raises(video.VideoDecodeError, match="Invalid media data") as caught:
        video.load_video_path(path, decode_threads=16)

    assert is_bad_request_error(caught.value)


def test_single_frame_video_fallback_is_invalid_media(tmp_path, monkeypatch) -> None:
    path = tmp_path / "single.mp4"
    write_mpeg4_video(path, frame_count=1)

    def fail_backend(_item):
        raise RuntimeError("reader unavailable")

    def fail_sampling(_item):
        video.qwen_vision.smart_nframes({}, total_frames=1, video_fps=4.0)

    monkeypatch.setattr(video.qwen_vision, "get_video_reader_backend", lambda: "decord")
    monkeypatch.setattr(
        video.qwen_vision,
        "VIDEO_READER_BACKENDS",
        {"decord": fail_backend, "torchvision": fail_sampling},
    )

    with pytest.raises(video.VideoDecodeError, match="Invalid media data") as caught:
        video.load_video_path(path, decode_threads=16)

    assert is_bad_request_error(caught.value)


def test_extract_audio_from_path_decodes_resamples_and_downmixes(
    tmp_path: Path,
) -> None:
    media = tmp_path / "audio.mp4"
    write_video_with_audio(media)

    audio = video.extract_audio_from_path(media, 16_000)

    assert audio is not None
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert 3_000 <= audio.size <= 4_500
    assert np.max(np.abs(audio)) > 0.01


@pytest.fixture
def mono_audio_stream() -> SimpleNamespace:
    return SimpleNamespace(
        type="audio",
        index=2,
        codec_context=SimpleNamespace(
            name="aac", extradata=None, sample_rate=16000, layout=av.AudioLayout("mono")
        ),
    )


@pytest.mark.parametrize(
    ("error", "bad_request"),
    [
        (video.av.error.InvalidDataError(1094995529, "broken stream"), True),
        (video.av.error.EOFError(541478725, "broken stream"), True),
        (RuntimeError("broken stream"), False),
        (av.error.NotImplementedError(38, "broken stream"), False),
        (MemoryError("broken stream"), False),
        (PermissionError("broken stream"), False),
    ],
)
@pytest.mark.parametrize("stage", ["open", "decode"])
def test_extract_audio_from_path_surfaces_decode_failure(
    monkeypatch, error, bad_request, stage, mono_audio_stream
) -> None:
    class Container:
        streams = [SimpleNamespace(type="video", index=0), mono_audio_stream]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, stream):
            assert stream is mono_audio_stream
            raise error

    def open_media(_path):
        if stage == "open":
            raise error
        return Container()

    monkeypatch.setattr(video.av, "open", open_media)

    with pytest.raises(video.VideoDecodeError, match="broken stream") as exc_info:
        video.extract_audio_from_path(Path("broken.mp4"), 16_000)

    assert exc_info.value.__cause__ is error
    assert is_bad_request_error(exc_info.value) is bad_request


def test_extract_audio_from_path_rejects_corrupt_media(tmp_path: Path) -> None:
    media = tmp_path / "corrupt.mp4"
    media.write_bytes(b"not an mp4 file")

    with pytest.raises(video.VideoDecodeError, match="Invalid media data") as exc_info:
        video.extract_audio_from_path(media, 16_000)

    assert isinstance(exc_info.value.__cause__, video.av.error.InvalidDataError)
    assert is_bad_request_error(exc_info.value)


def test_invalid_embedded_aac_is_a_bad_request(tmp_path: Path) -> None:
    """A broken AAC track in a readable MP4 returned a server error."""
    media = tmp_path / "broken-audio.mp4"
    write_video_with_audio(media)
    with av.open(str(media)) as container:
        audio_config = container.streams.audio[0].codec_context.extradata
    contents = bytearray(media.read_bytes())
    # note (Ricky): An audio object type of zero in the top five bits invalidates only the AAC track.
    contents[contents.rindex(audio_config)] &= 0x07
    media.write_bytes(contents)

    with pytest.raises(video.VideoDecodeError) as caught:
        video.extract_audio_from_path(media, 16_000)

    assert is_bad_request_error(caught.value)


def test_extract_audio_from_path_rejects_missing_codec_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An existing audio track without a codec context returned HTTP 500."""

    class Container:
        streams = [
            SimpleNamespace(type="video", index=0),
            SimpleNamespace(type="audio", index=2, codec_context=None),
        ]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(video.av, "open", lambda _path: Container())

    with pytest.raises(
        video.VideoDecodeError, match="no decodable audio track"
    ) as caught:
        video.extract_audio_from_path(Path("broken.mp4"), 16_000)

    assert generation_error_status_code(caught.value) == 400


def test_extract_audio_from_path_rejects_empty_audio_stream(
    monkeypatch, mono_audio_stream
) -> None:
    class Container:
        streams = [mono_audio_stream]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def decode(self, _stream):
            return iter(())

    monkeypatch.setattr(video.av, "open", lambda _path: Container())

    with pytest.raises(video.VideoDecodeError, match="decoded no samples"):
        video.extract_audio_from_path(Path("empty.mp4"), 16_000)


@pytest.mark.parametrize(
    ("backend", "error", "bad_request"),
    [
        (
            "torchvision",
            video.av.error.InvalidDataError(1094995529, "broken stream"),
            True,
        ),
        ("torchvision", video.av.error.EOFError(541478725, "broken stream"), True),
        ("torchvision", RuntimeError("reader unavailable"), False),
        ("torchvision", MemoryError("allocation failed"), False),
        ("torchvision", PermissionError("permission denied"), False),
        ("decord", video.av.error.InvalidDataError(1094995529, "broken stream"), True),
        ("decord", RuntimeError("reader unavailable"), False),
    ],
)
def test_video_reader_error_classification(
    tmp_path, monkeypatch, backend, error, bad_request
):
    """Reader fallback must distinguish invalid media from backend failures."""
    path = tmp_path / "valid.mp4"
    write_video_with_audio(path)

    def fail(_item):
        raise error

    monkeypatch.setattr(video.qwen_vision, "get_video_reader_backend", lambda: backend)
    monkeypatch.setattr(
        video.qwen_vision,
        "VIDEO_READER_BACKENDS",
        {"torchvision": fail, "decord": fail},
    )
    with pytest.raises(video.VideoDecodeError) as caught:
        video.load_video_path(path, decode_threads=16)
    assert caught.value.__cause__ is error
    assert is_bad_request_error(caught.value) is bad_request


def test_video_cut_before_its_codec_description_is_invalid_media(tmp_path, monkeypatch):
    """A video track without a codec context must be a bad request, not a crash in PyAV."""
    path = tmp_path / "cut.mp4"
    write_video_with_audio(path)
    media = path.read_bytes()
    path.write_bytes(media[: media.index(b"vide") + 13])
    with av.open(str(path)) as container:
        assert container.streams.video[0].codec_context is None

    def fail(_item):
        raise RuntimeError("reader failed")

    monkeypatch.setattr(
        video.qwen_vision, "get_video_reader_backend", lambda: "torchvision"
    )
    monkeypatch.setattr(
        video.qwen_vision, "VIDEO_READER_BACKENDS", {"torchvision": fail}
    )
    with pytest.raises(video.VideoDecodeError, match="Invalid media data") as caught:
        video.load_video_path(path, decode_threads=16)
    assert is_bad_request_error(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("kind", ["video", "image", "audio"])
async def test_media_loads_cancel_and_await_siblings(cancel, kind):
    """Both a failed video and request cancellation must finish sibling cleanup."""
    started = asyncio.Event()
    cleaned = asyncio.Event()

    class Connector:
        async def fetch_video_async(self, url, **_kwargs):
            if url.endswith("bad"):
                await started.wait()
                raise video.VideoDecodeError("broken video")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

    Connector.fetch_image_async = Connector.fetch_video_async
    Connector.fetch_audio_async = Connector.fetch_video_async
    loader = {
        "video": functools.partial(
            video.ensure_video_list_async, video_decode_threads=16
        ),
        "image": image.ensure_image_list_async,
        "audio": audio.ensure_audio_list_async,
    }[kind]
    connector_arg = "media_connector" if kind == "image" else "resource_connector"
    urls = ["https://example/slow"]
    if not cancel:
        urls.append("https://example/bad")
    task = asyncio.create_task(loader(urls, **{connector_arg: Connector()}))
    await asyncio.wait_for(started.wait(), timeout=5)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else video.VideoDecodeError):
        await asyncio.wait_for(task, timeout=5)
    assert cleaned.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("through_video_loader", [False, "video", "image", "audio"])
async def test_cancelled_decoder_is_drained_before_returning(
    through_video_loader, monkeypatch
):
    """A cancelled awaiter must not leave its decoder thread using request resources."""
    started = asyncio.Event()
    released = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()

    def decode(self, data: bytes, media_type: str | None) -> None:
        loop.call_soon_threadsafe(started.set)
        released.wait(timeout=5)
        finished.set()

    async def load_http_bytes(
        self, url: str, *, timeout: float, max_bytes: int | None
    ) -> tuple[bytes, str]:
        return b"media", "application/octet-stream"

    monkeypatch.setattr(
        MultiModalResourceConnector, "load_http_bytes_async", load_http_bytes
    )
    monkeypatch.setattr(video.VideoMediaIO, "load_http_bytes", decode)
    monkeypatch.setattr(image.ImageMediaIO, "load_http_bytes", decode)
    monkeypatch.setattr(audio.AudioMediaIO, "load_http_bytes", decode)
    connector = MultiModalResourceConnector()
    loaders = {
        "video": functools.partial(
            video.ensure_video_list_async, video_decode_threads=16
        ),
        "image": image.ensure_image_list_async,
        "audio": audio.ensure_audio_list_async,
    }
    connector_arg = (
        "media_connector" if through_video_loader == "image" else "resource_connector"
    )
    task = asyncio.create_task(
        loaders[through_video_loader](
            ["https://example/video.mp4"], **{connector_arg: connector}
        )
        if through_video_loader
        else connector.load_resource_async(
            "https://example/video.mp4", video.VideoMediaIO(decode_threads=16)
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        released.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert finished.is_set()
    finally:
        released.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_local_video_audio_decode_concurrently_and_drain(
    tmp_path, monkeypatch, outcome
):
    started = [asyncio.Event(), asyncio.Event()]
    release = [threading.Event(), threading.Event()]
    finished = [threading.Event(), threading.Event()]
    loop = asyncio.get_running_loop()
    frames = torch.zeros((2, 3, 4, 4))
    waveform = np.zeros(160, dtype=np.float32)

    def decode(index):
        loop.call_soon_threadsafe(started[index].set)
        try:
            if not release[index].wait(timeout=10):
                raise TimeoutError("decoder was not released")
            if index == 0 and outcome == "failure":
                raise video.VideoDecodeError("decode failed")
            return (frames, 2.0) if index == 0 else waveform
        finally:
            finished[index].set()

    monkeypatch.setattr(video.VideoMediaIO, "load_path", lambda self, path: decode(0))
    monkeypatch.setattr(video, "extract_audio_from_path", lambda path, sr: decode(1))
    path = tmp_path / "video.mp4"
    path.touch()
    task = asyncio.create_task(
        video.ensure_video_list_async(
            [path], extract_audio=True, video_decode_threads=16
        )
    )
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), 5)
        if outcome == "cancel":
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
        release[0].set()
        await asyncio.sleep(0.05)
        assert not task.done()
        release[1].set()
        if outcome == "success":
            videos, fps, audios = await asyncio.wait_for(task, 5)
            assert videos[0] is frames
            assert fps == [2.0]
            assert audios[0] is waveform
        else:
            error = (
                asyncio.CancelledError
                if outcome == "cancel"
                else video.VideoDecodeError
            )
            with pytest.raises(error):
                await asyncio.wait_for(task, 5)
        assert all(event.is_set() for event in finished)
    finally:
        for event in release:
            event.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.fixture
def mpeg4_video(tmp_path: Path) -> Path:
    path = tmp_path / "video.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream(
            "mpeg4",
            rate=4,
            options={"g": str(MPEG4_KEYFRAME_INTERVAL), "sc_threshold": "1000000000"},
        )
        stream.width = stream.height = 56
        stream.pix_fmt = "yuv420p"
        for index in range(8):
            pixels = np.full((56, 56, 3), index * 25, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.parametrize(
    "over_budget",
    [
        # A minimum frame size that pushes the clip past the total budget.
        lambda path: video.load_video_path(
            path, fps=2, min_pixels=200704, total_pixels=200704, decode_threads=16
        ),
        lambda path: video.check_caller_video_budget(
            max_frames=None,
            min_pixels=video.qwen_vision.VIDEO_MAX_PIXELS + 1,
            total_pixels=None,
        ),
        lambda path: video.check_caller_video_budget(
            max_frames=video.qwen_vision.FPS_MAX_FRAMES + 2,
            min_pixels=None,
            total_pixels=None,
        ),
        lambda path: video.check_caller_video_budget(
            max_frames=None,
            min_pixels=None,
            total_pixels=video.qwen_vision.VIDEO_TOTAL_PIXELS + 1,
        ),
        lambda path: video.check_caller_video_budget(
            max_frames=None,
            min_pixels=None,
            total_pixels=None,
            max_pixels=602112,
            server_max_pixels=200704,
        ),
        # MiniCPM-o's inline loader caps a clip at its own frame count.
        lambda path: asyncio.run(
            render_ordered_chat(
                [
                    {
                        "role": "user",
                        "content": [{"type": "video_url", "video_url": str(path)}],
                    }
                ],
                video_max_frames=MAX_VIDEO_FRAMES + 1,
            )
        ),
    ],
    ids=[
        "min_pixels_past_total",
        "caller_min_pixels",
        "caller_max_frames",
        "caller_total_pixels",
        "caller_max_pixels_over_server_setting",
        "minicpmo_inline_max_frames",
    ],
)
def test_video_requests_over_the_server_budget_are_rejected(
    mpeg4_video: Path, over_budget
) -> None:
    with pytest.raises(video.VideoBudgetError) as excinfo:
        over_budget(mpeg4_video)
    assert is_bad_request_error(excinfo.value)


@pytest.mark.parametrize("tensor_index", [0, 1, 2])
@pytest.mark.parametrize("extract_audio", [False, True])
def test_a_processed_video_before_a_file_keeps_every_video_in_place(
    mpeg4_video: Path, tensor_index: int, extract_audio: bool
) -> None:
    decoded, _ = video.load_video_path(mpeg4_video, fps=2, decode_threads=16)
    processed = torch.zeros_like(decoded)
    inputs: list[object] = [mpeg4_video, mpeg4_video]
    inputs.insert(tensor_index, processed)

    videos, sample_fps, audios = asyncio.run(
        video.ensure_video_list_async(
            inputs, fps=2, extract_audio=extract_audio, video_decode_threads=16
        )
    )

    assert len(videos) == 3
    for index, loaded in enumerate(videos):
        if index == tensor_index:
            assert loaded is processed
        else:
            assert torch.equal(loaded, decoded)
    assert sample_fps is None
    assert audios == ([None, None, None] if extract_audio else None)


@pytest.fixture
def opened_decoders(monkeypatch) -> list[tuple[int, list[int]]]:
    native_decoder = video.VideoDecoder
    opened: list[tuple[int, list[int]]] = []

    class RecordingDecoder:
        def __init__(self, source: str, *, num_ffmpeg_threads: int) -> None:
            self.decoder = native_decoder(source, num_ffmpeg_threads=num_ffmpeg_threads)
            self.metadata = self.decoder.metadata
            self.requested_indices: list[int] = []
            opened.append((num_ffmpeg_threads, self.requested_indices))

        def _get_key_frame_indices(self) -> torch.Tensor:
            return self.decoder._get_key_frame_indices()  # noqa: leading-underscore

        def get_frames_at(self, indices: list[int]) -> SimpleNamespace:
            self.requested_indices.extend(indices)
            return SimpleNamespace(
                data=self.decoder.get_frames_at(indices=indices).data
            )

    monkeypatch.delenv("TORCHCODEC_NUM_THREADS", raising=False)
    monkeypatch.setattr(video, "VideoDecoder", RecordingDecoder)
    return opened


@pytest.mark.skipif(
    video.VideoDecoder is None, reason="the torchcodec native decoder is unavailable"
)
@pytest.mark.parametrize(
    "frame_range",
    [
        {"video_start": 0.25, "video_end": 1.5},
        {"video_start": 0.5, "video_end": 0.75},
    ],
)
def test_parallel_torchcodec_decode_returns_the_reader_frames(
    mpeg4_video: Path,
    opened_decoders: list[tuple[int, list[int]]],
    frame_range: dict[str, float],
) -> None:
    """Frames of one keyframe group went to several decoders that each decoded the group from its keyframe, and decoders beyond the reader's took threads past the budget, so dense sampling ran slower than the reader."""
    decode_threads = 16
    video_options = {"video": str(mpeg4_video), "fps": 4.0, **frame_range}

    frames, sample_fps = video.read_video_torchcodec(
        dict(video_options), decode_threads
    )
    expected_frames, expected_fps = video.qwen_vision.VIDEO_READER_BACKENDS[
        "torchcodec"
    ](dict(video_options))

    assert torch.equal(frames, expected_frames)
    assert sample_fps == expected_fps
    decoder_groups = [
        {frame_index // MPEG4_KEYFRAME_INTERVAL for frame_index in requested_indices}
        for _, requested_indices in opened_decoders
    ]
    sampled_groups = set().union(*decoder_groups)
    assert sum(len(groups) for groups in decoder_groups) == len(sampled_groups)
    assert opened_decoders[0][0] == video.READER_FFMPEG_THREADS
    assert sum(thread_count for thread_count, _ in opened_decoders) <= max(
        decode_threads, video.READER_FFMPEG_THREADS
    )
    assert len(opened_decoders) <= len(sampled_groups)


@pytest.mark.skipif(
    video.VideoDecoder is None, reason="the torchcodec native decoder is unavailable"
)
def test_videos_of_one_request_share_its_decode_threads(
    mpeg4_video: Path, opened_decoders: list[tuple[int, list[int]]]
) -> None:
    """Each video a request loaded at once took the whole decode thread count, so videos loading together multiplied the FFmpeg threads."""
    videos, _, _ = asyncio.run(
        video.ensure_video_list_async(
            [mpeg4_video, mpeg4_video], fps=4.0, video_decode_threads=16
        )
    )

    assert len(videos) == 2
    assert [thread_count for thread_count, _ in opened_decoders] == [
        video.READER_FFMPEG_THREADS
    ] * 2


def test_torchcodec_reader_of_record_runs_when_the_native_decoder_is_unavailable(
    mpeg4_video: Path, monkeypatch
) -> None:
    """A torchcodec package whose native decoder failed to load surfaced as a call of None, not the reader's error."""
    reader_calls: list[str] = []

    def reader(
        video_options: dict[str, str | float | int],
    ) -> tuple[torch.Tensor, float]:
        reader_calls.append(str(video_options["video"]))
        return torch.zeros(2, 3, 28, 28, dtype=torch.uint8), 2.0

    monkeypatch.setattr(video, "VideoDecoder", None)
    monkeypatch.setattr(
        video.qwen_vision, "get_video_reader_backend", lambda: "torchcodec"
    )
    monkeypatch.setitem(video.qwen_vision.VIDEO_READER_BACKENDS, "torchcodec", reader)

    frames, sample_fps = video.load_video_path(mpeg4_video, fps=4.0, decode_threads=16)

    assert reader_calls == [str(mpeg4_video)]
    assert frames.shape[0] == 2
    assert sample_fps == 2.0
