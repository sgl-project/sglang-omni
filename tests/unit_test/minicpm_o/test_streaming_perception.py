# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for native duplex image and audio unit plans."""

import copy
import wave
from collections.abc import Callable
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoProcessor, ProcessorMixin, WhisperFeatureExtractor

from sglang_omni.models.minicpm_o.components.audio_encoder import (
    MiniCPMOAudioEncoder,
    StreamingAudioChunk,
)
from sglang_omni.models.minicpm_o.components.frame_stacking import stacked_frame
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    CONTEXT_FRAMES,
    DYNAMIC_NORM_MIN_SAMPLES,
    DYNAMIC_RANGE_DB,
    FIRST_CHUNK_MS,
    FIRST_CHUNK_SAMPLES,
    HOP_LENGTH,
    IMAGE_TOKENS,
    LOG_FLOOR_DB,
    SAMPLE_RATE,
    SLIDE_STRIDE_SAMPLES,
    SLIDE_TRIGGER_SAMPLES,
    UNIT_FRAMES,
    UNIT_MS,
    UNIT_SAMPLES,
    LogMelFilterBank,
    MiniCPMOPerceptionState,
    PerceptionStepPlan,
    PreparedImageFeatures,
    decode_frame,
)
from sglang_omni.models.minicpm_o.native_stages import PerceptionHooks
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope
from tests.unit_test.minicpm_o.test_audio_encoder import (
    checkpoint_dir,
    tiny_audio_encoder,
)


@pytest.fixture
def state() -> MiniCPMOPerceptionState:
    tokenizer = Mock(unk_token_id=0)
    tokenizer.convert_tokens_to_ids.side_effect = {
        "<unit>": 1,
        "<image>": 2,
        "</image>": 3,
        "<slice>": 4,
        "</slice>": 5,
    }.__getitem__
    return MiniCPMOPerceptionState(
        tokenizer=tokenizer,
        processor=Mock(),
        audio_encoder=Mock(),
        image_encoder=Mock(),
        max_slice_nums=1,
        stack_frames=1,
        mel_filter_bank=Mock(),
    )


@pytest.mark.parametrize(
    ("chunk_index", "reference_audio"), [(1, False), (1, True), (2, True)]
)
def test_audio_plan_without_image(
    state: MiniCPMOPerceptionState, chunk_index: int, reference_audio: bool
) -> None:
    state.audio_chunk_index = chunk_index
    if reference_audio:
        state.prefix_token_ids = [7, 0, 0, 8]
        state.prefix_schema = [("token", 1), ("audio", 2), ("token", 1)]
        state.prefix_embeds = torch.full((2, 4), 5.0)
        prefix_spans = [
            dict(
                modality="audio",
                token_start=1,
                token_end=3,
                embedding_start=0,
                embedding_end=2,
            )
        ]
    else:
        state.prefix_token_ids = [7, 8]
        state.prefix_schema = [("token", 2)]
        prefix_spans = []
    audio = torch.full((10, 4), 9.0)
    plan = state.build_step_plan(audio)
    is_first_unit = chunk_index == 1
    prefix_ids = state.prefix_token_ids if is_first_unit else []
    spans = prefix_spans if is_first_unit else []
    embedding_start = 2 if is_first_unit and reference_audio else 0
    token_start = len(prefix_ids) + 1
    assert plan["token_ids"] == prefix_ids + [1] + [0] * 10
    assert plan["embedding_spans"] == spans + [
        dict(
            modality="audio",
            token_start=token_start,
            token_end=token_start + 10,
            embedding_start=embedding_start,
            embedding_end=embedding_start + 10,
        )
    ]
    assert plan["input_embeds"].shape[0] == embedding_start + 10
    assert torch.equal(plan["input_embeds"][embedding_start:], audio)


@pytest.mark.parametrize("chunk_index", [1, 2])
def test_image_plan_follows_official_slice_order(
    state: MiniCPMOPerceptionState, chunk_index: int
) -> None:
    state.audio_chunk_index = chunk_index
    state.prefix_token_ids = [7, 0, 0, 8]
    state.prefix_schema = [("token", 1), ("audio", 2), ("token", 1)]
    state.prefix_embeds = torch.full((2, 4), 5.0)
    first = torch.cat([torch.full((64, 4), float(i)) for i in (1, 2, 3)])
    second = torch.full((64, 4), 4.0)
    audio = torch.full((10, 4), 9.0)
    plan = state.build_step_plan(audio, (first, second), ((64, 64, 64), (64,)))
    prefix = state.prefix_token_ids if chunk_index == 1 else []
    offset = len(prefix)
    # note (Junnan Li): Overview, its two slices, then the second frame's overview.
    expected = prefix + [1]
    for open_id, close_id in [(2, 3), (4, 5), (4, 5), (2, 3)]:
        expected += [open_id, *[0] * 64, close_id]
    assert plan["token_ids"] == expected + [0] * 10
    unit_spans = plan["embedding_spans"][-5:]
    assert [span["modality"] for span in unit_spans] == ["image"] * 4 + ["audio"]
    assert [(span["token_start"], span["token_end"]) for span in unit_spans] == [
        (offset + 2 + 66 * index, offset + 66 + 66 * index) for index in range(4)
    ] + [(offset + 265, offset + 275)]
    blocks = [state.prefix_embeds] if prefix else []
    blocks += [*first.split(64), second, audio]
    assert torch.equal(plan["input_embeds"], torch.cat(blocks))
    for span, block in zip(plan["embedding_spans"], blocks, strict=True):
        assert torch.equal(
            plan["input_embeds"][span["embedding_start"] : span["embedding_end"]], block
        )


def encoded_image(format: str) -> bytes:
    encoded = BytesIO()
    Image.new("RGB", (16, 16)).save(encoded, format=format)
    return encoded.getvalue()


def test_prepare_images_and_batch_encoder_preserve_frame_order(
    state: MiniCPMOPerceptionState,
) -> None:
    first_slice = torch.full((3, 2, 3), 1.0)
    second_slice = torch.full((3, 2, 6), 2.0)
    third_slice = torch.full((3, 2, 9), 3.0)
    fourth_slice = torch.full((3, 2, 12), 4.0)
    first_tgt_sizes = torch.tensor([[1, 1], [1, 2], [1, 3]], dtype=torch.int32)
    second_tgt_sizes = torch.tensor([[1, 4]], dtype=torch.int32)
    state.processor.process_image.side_effect = [
        {
            "pixel_values": [[first_slice, second_slice, third_slice]],
            "tgt_sizes": [first_tgt_sizes],
        },
        {"pixel_values": [[fourth_slice]], "tgt_sizes": [second_tgt_sizes]},
    ]
    all_image_embeds = torch.arange(4 * IMAGE_TOKENS * 4, dtype=torch.float32).reshape(
        4 * IMAGE_TOKENS, 4
    )
    state.image_encoder.return_value = {"image_embeds": all_image_embeds}

    first_image = state.prepare_image(decode_frame(encoded_image("PNG")), 4)
    second_image = state.prepare_image(decode_frame(encoded_image("JPEG")), 4)
    image_embeds, slice_tokens = state.encode_images((first_image, second_image))
    assert slice_tokens == ((64, 64, 64), (64,))

    assert state.processor.process_image.call_count == 2
    for process_image_call in state.processor.process_image.call_args_list:
        assert len(process_image_call.args) == 1
        assert len(process_image_call.args[0]) == 1
        assert process_image_call.kwargs == {
            "max_slice_nums": 4,
            "downsample_mode": "16x",
        }
    state.image_encoder.assert_called_once()
    encoder_call = state.image_encoder.call_args
    assert encoder_call is not None
    for actual, expected in zip(
        encoder_call.kwargs["pixel_values"],
        [first_slice, second_slice, third_slice, fourth_slice],
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        encoder_call.kwargs["tgt_sizes"],
        torch.cat([first_tgt_sizes, second_tgt_sizes]),
    )
    torch.testing.assert_close(image_embeds[0], all_image_embeds[: 3 * IMAGE_TOKENS])
    torch.testing.assert_close(image_embeds[1], all_image_embeds[3 * IMAGE_TOKENS :])


def test_prepare_image_uses_processor_visual_token_counts(
    state: MiniCPMOPerceptionState,
) -> None:
    slice_a = torch.zeros((3, 2, 3))
    slice_b = torch.zeros((3, 2, 6))
    state.max_slice_nums = 4
    state.processor.process_image.side_effect = [
        {
            "pixel_values": [[slice_a, slice_b]],
            "tgt_sizes": [torch.tensor([[1, 1], [1, 2]], dtype=torch.int32)],
            "source_image_visual_tokens": [[48]],
            "patch_visual_tokens": [[12]],
        }
    ]
    all_embeds = torch.arange((48 + 12) * 4, dtype=torch.float32).reshape(60, 4)
    state.image_encoder.return_value = {"image_embeds": all_embeds}

    prepared = state.prepare_image(decode_frame(encoded_image("PNG")), 4)
    assert prepared.slice_tokens == (48, 12)
    frame_embeds, slice_tokens = state.encode_images((prepared,))
    assert slice_tokens == ((48, 12),)
    assert frame_embeds[0].shape == (60, 4)

    audio = torch.zeros((10, 4))
    plan = state.build_step_plan(audio, frame_embeds, slice_tokens)
    assert plan["token_ids"] == [
        1,
        2,
        *[0] * 48,
        3,
        4,
        *[0] * 12,
        5,
        *[0] * 10,
    ]


def test_plan_reports_canvas_image_bounds_and_target_sizes(
    state: MiniCPMOPerceptionState,
) -> None:
    state.audio_chunk_index = 2
    tgt_sizes = torch.tensor([[8, 8], [8, 8]], dtype=torch.int32)
    plan = state.build_step_plan(
        torch.zeros((10, 4)),
        (torch.zeros((128, 4)),),
        ((64, 64),),
        (tgt_sizes,),
    )
    assert plan["image_bounds"].tolist() == [[2, 66], [68, 132]]
    assert torch.equal(plan["image_tgt_sizes"], tgt_sizes)
    empty = state.build_step_plan(torch.zeros((10, 4)))
    assert empty["image_bounds"].shape == (0, 2)
    assert empty["image_tgt_sizes"].shape == (0, 2)


def test_state_prepare_image_passes_the_configured_downsample_mode(
    state: MiniCPMOPerceptionState,
) -> None:
    state = replace(state, downsample_mode="4x")
    state.processor.process_image.side_effect = [
        {
            "pixel_values": [[torch.zeros((3, 2, 3)), torch.zeros((3, 2, 6))]],
            "tgt_sizes": [torch.tensor([[1, 1], [1, 2]], dtype=torch.int32)],
            "source_image_visual_tokens": [[256]],
            "patch_visual_tokens": [[256]],
        }
    ]
    prepared = state.prepare_image(decode_frame(encoded_image("PNG")), 1)
    assert state.processor.process_image.call_args.kwargs == {
        "max_slice_nums": 1,
        "downsample_mode": "4x",
    }
    assert prepared.slice_tokens == (256, 256)


def test_canvas_grid_slice_tokens_follow_downsample_mode(
    state: MiniCPMOPerceptionState,
) -> None:
    state.processor.process_image.return_value = {
        "pixel_values": [[torch.zeros((3, 2, 3))]],
        "tgt_sizes": [torch.tensor([[24, 40]], dtype=torch.int32)],
        "source_image_visual_tokens": [[60]],
        "patch_visual_tokens": [[0]],
    }
    four = replace(state, canvas_token_grid=True, downsample_mode="4x")
    assert four.prepare_image(decode_frame(encoded_image("PNG")), 1).slice_tokens == (
        240,
    )
    sixteen = replace(state, canvas_token_grid=True, downsample_mode="16x")
    assert sixteen.prepare_image(
        decode_frame(encoded_image("PNG")), 1
    ).slice_tokens == (60,)


def test_state_rejects_an_unknown_downsample_mode(
    state: MiniCPMOPerceptionState,
) -> None:
    with pytest.raises(ValueError, match="downsample_mode"):
        replace(state, downsample_mode="8x")


class LegacyProcessor:
    """An o4.5 processor whose process_image takes neither downsample_mode nor extra keywords."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def process_image(
        self,
        images: list[Image.Image] | None = None,
        do_pad: bool = True,
        max_slice_nums: int = 1,
        return_tensors: str = "pt",
    ) -> dict[str, object]:
        self.calls.append(
            {
                "images": images,
                "do_pad": do_pad,
                "max_slice_nums": max_slice_nums,
                "return_tensors": return_tensors,
            }
        )
        return {
            "pixel_values": [[torch.zeros((3, 2, 3))]],
            "tgt_sizes": [torch.tensor([[1, 1]], dtype=torch.int32)],
            "source_image_visual_tokens": [[64]],
            "patch_visual_tokens": [[64]],
        }


def test_legacy_processor_omits_downsample_mode_for_16x(
    state: MiniCPMOPerceptionState,
) -> None:
    legacy = LegacyProcessor()
    legacy_state = replace(state, processor=legacy)
    prepared = legacy_state.prepare_image(decode_frame(encoded_image("PNG")), 2)
    assert len(legacy.calls) == 1
    assert legacy.calls[0]["max_slice_nums"] == 2
    assert "downsample_mode" not in legacy.calls[0]
    assert prepared.slice_tokens == (64,)


def test_legacy_processor_rejects_4x(
    state: MiniCPMOPerceptionState,
) -> None:
    with pytest.raises(ValueError, match="downsample_mode"):
        replace(state, processor=LegacyProcessor(), downsample_mode="4x")


def test_slot_protocol_wraps_image_audio_and_decision() -> None:
    tokenizer = Mock(unk_token_id=0)
    ids = {
        "<unit>": 1,
        "<image>": 2,
        "</image>": 3,
        "<slice>": 4,
        "</slice>": 5,
        "<user_video_slot>": 6,
        "</user_video_slot>": 7,
        "<user_audio_slot>": 8,
        "</user_audio_slot>": 9,
        "<ai_spoken_slot>": 10,
        "</ai_spoken_slot>": 11,
    }
    tokenizer.convert_tokens_to_ids.side_effect = lambda token: ids.get(token, 0)
    state = MiniCPMOPerceptionState(
        tokenizer=tokenizer,
        processor=Mock(),
        audio_encoder=Mock(),
        image_encoder=Mock(),
        max_slice_nums=1,
        stack_frames=1,
        mel_filter_bank=Mock(),
    )
    state.audio_chunk_index = 2
    audio = torch.zeros((10, 4))
    frame = torch.zeros((48, 4))
    plan = state.build_step_plan(audio, (frame,), ((48,),))
    assert plan["token_ids"] == [
        1,
        6,
        2,
        *[0] * 48,
        3,
        7,
        8,
        *[0] * 10,
        9,
        10,
    ]


def test_encode_images_empty_skips_image_encoder(
    state: MiniCPMOPerceptionState,
) -> None:
    assert state.encode_images(()) == ((), ())
    state.image_encoder.assert_not_called()


def test_encode_images_rejects_output_row_mismatch(
    state: MiniCPMOPerceptionState,
) -> None:
    prepared_image = PreparedImageFeatures(
        pixel_values=[torch.zeros((3, 2, 3))],
        tgt_sizes=torch.tensor([[1, 1]], dtype=torch.int32),
        slice_tokens=(IMAGE_TOKENS,),
    )
    state.image_encoder.return_value = {
        "image_embeds": torch.zeros((IMAGE_TOKENS - 1, 4))
    }

    with pytest.raises(AssertionError):
        state.encode_images((prepared_image,))


@pytest.mark.parametrize(
    ("encoded", "error", "match", "pixel_limit"),
    [
        (encoded_image("GIF"), ValueError, "JPEG or PNG", None),
        (b"\x89PNG\r\n\x1a\ninvalid", UnidentifiedImageError, None, None),
        (encoded_image("PNG")[:45], OSError, None, None),
        (encoded_image("PNG"), ValueError, "pixel limit", 15),
    ],
)
def test_decode_frame_rejects_unsupported_input(
    monkeypatch: pytest.MonkeyPatch,
    encoded: bytes,
    error: type[Exception],
    match: str | None,
    pixel_limit: int | None,
) -> None:
    if pixel_limit is not None:
        monkeypatch.setattr(
            "sglang_omni.models.minicpm_o.components.streaming_perception.MAX_FRAME_PIXELS",
            pixel_limit,
        )
    else:
        pass
    with pytest.raises(error, match=match):
        decode_frame(encoded)


STACKED_COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]


@pytest.mark.parametrize(
    ("stack_frames", "frame_count", "expected_images"),
    [
        (1, 3, [([0], 2), ([1], 2), ([2], 2)]),
        (5, 1, [([0], 2)]),
        (5, 2, [([0], 2), ([1], 1)]),
        (5, 5, [([0], 2), ([1, 2, 3, 4], 1)]),
    ],
)
def test_stacking_session_sees_first_frame_and_one_stacked_frame(
    state: MiniCPMOPerceptionState,
    stack_frames: int,
    frame_count: int,
    expected_images: list[tuple[list[int], int]],
) -> None:
    """A stacking unit is its first frame at the session's slice count plus one unsliced frame stacking the rest; without stacking each frame stays its own image."""
    frames = [Image.new("RGB", (8, 6), color) for color in STACKED_COLORS[:frame_count]]
    state.max_slice_nums = 2
    state.stack_frames = stack_frames

    unit_images = state.unit_images(frames)

    assert len(unit_images) == len(expected_images)
    for (image, max_slice_nums), (frame_indices, expected_slice_nums) in zip(
        unit_images, expected_images, strict=True
    ):
        expected_image = (
            frames[frame_indices[0]]
            if len(frame_indices) == 1
            else stacked_frame([frames[index] for index in frame_indices])
        )
        assert (image.size, image.tobytes()) == (
            expected_image.size,
            expected_image.tobytes(),
        )
        assert max_slice_nums == expected_slice_nums


@pytest.mark.parametrize(
    ("frame_size", "frame_count", "grid"),
    [
        ((8, 6), 1, (1, 1)),
        ((8, 6), 2, (2, 1)),
        ((6, 30), 2, (1, 2)),
        ((22, 30), 2, (2, 1)),
        ((8, 6), 3, (3, 1)),
        ((6, 40), 3, (1, 3)),
        ((8, 6), 4, (2, 2)),
        ((8, 6), 5, (1, 5)),
    ],
)
def test_stacked_frame_matches_checkpoint_collage(
    frame_size: tuple[int, int], frame_count: int, grid: tuple[int, int]
) -> None:
    """The checkpoint's collage: four frames on a 2x2 grid, two or three in the row or column closer to square (a two-frame tie goes by mean aspect ratio), any other count in one row; cells in reading order with 6 px black joints and no outer border."""
    width, height = frame_size
    rows, columns = grid
    stacked = stacked_frame(
        [Image.new("RGB", frame_size, color) for color in STACKED_COLORS[:frame_count]]
    )
    assert stacked.size == (
        columns * width + (columns - 1) * 6,
        rows * height + (rows - 1) * 6,
    )
    for index, color in enumerate(STACKED_COLORS[:frame_count]):
        row, column = divmod(index, columns)
        left, top = column * (width + 6), row * (height + 6)
        assert stacked.getpixel((left + width // 2, top + height // 2)) == color
        if column > 0:
            assert stacked.getpixel((left - 3, top + height // 2)) == (0, 0, 0)
        elif row > 0:
            assert stacked.getpixel((left + width // 2, top - 3)) == (0, 0, 0)
        else:
            pass


def test_stacked_frame_letterboxes_smaller_frames_on_white() -> None:
    """A smaller frame is scaled to fit the largest cell and centered on white, never stretched."""
    stacked = stacked_frame(
        [Image.new("RGB", (8, 6), (255, 0, 0)), Image.new("RGB", (4, 6), (0, 255, 0))]
    )
    assert stacked.size == (8, 18)
    assert [stacked.getpixel((x, 15)) for x in range(8)] == [
        (255, 255, 255),
        (255, 255, 255),
        *[(0, 255, 0)] * 4,
        (255, 255, 255),
        (255, 255, 255),
    ]


SESSION_STARTS = {"early": 0, "next": 1, "late": 7}
UNITS_PER_SESSION = 31


# note (Junnan Li): The unit whose last samples become the mel buffer's first ones at the 30 s slide.
SLIDE_EDGE_UNIT = 9
SLIDE_EDGE_OFFSET = UNIT_SAMPLES - (FIRST_CHUNK_MS * SAMPLE_RATE // 1000 - UNIT_SAMPLES)
CLICK_SAMPLES = 40
# note (Junnan Li): The slide drops the burst, so the buffer peak moves to the click in the reflect-padded edge frames.
BURST_UNIT = 3
BURST_LOUDNESS = 0.9
CLICK_LOUDNESS = 0.3
SILENT_UNIT_PERIOD = 6


def session_units(seed: int) -> list[np.ndarray]:
    """One session's 1 s PCM units: noise, silent units, a loud burst and a click at the slide's new buffer start."""
    generator = np.random.default_rng(seed)
    units = []
    for index in range(UNITS_PER_SESSION):
        if index == BURST_UNIT:
            loudness = BURST_LOUDNESS
        elif index % SILENT_UNIT_PERIOD == 1:
            loudness = 0.0
        else:
            loudness = generator.uniform(0.001, 0.2)
        samples = generator.standard_normal(UNIT_SAMPLES) * loudness
        if index == SLIDE_EDGE_UNIT:
            samples[SLIDE_EDGE_OFFSET : SLIDE_EDGE_OFFSET + CLICK_SAMPLES] = (
                CLICK_LOUDNESS
            )
        else:
            pass
        pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2")
        units.append(pcm.astype(np.float32) / 32768.0)
    return units


def whole_buffer_mel_chunks(
    units: list[np.ndarray], mel_filter_bank: LogMelFilterBank
) -> list[torch.Tensor]:
    """The checkpoint's exact streaming mel: the whole buffer's mel recomputed every unit."""
    buffer = np.zeros(0, dtype=np.float32)
    pending = np.zeros(0, dtype=np.float32)
    first_frame = 0
    core_frame = 0
    chunks = []
    for index, waveform in enumerate(units):
        if index == 0:
            padding = max(FIRST_CHUNK_MS * SAMPLE_RATE // 1000 - waveform.size, 0)
            chunk_samples = FIRST_CHUNK_SAMPLES
        else:
            padding = 0
            chunk_samples = UNIT_SAMPLES
        pending = np.concatenate(
            [np.zeros(padding, dtype=np.float32), pending, waveform]
        )
        buffer = np.concatenate([buffer, pending[:chunk_samples]])
        pending = pending[chunk_samples:]
        if buffer.size >= SLIDE_TRIGGER_SAMPLES:
            buffer = buffer[SLIDE_STRIDE_SAMPLES:]
            first_frame += SLIDE_STRIDE_SAMPLES // HOP_LENGTH
        else:
            pass
        log_mel = mel_filter_bank.log_mel(torch.from_numpy(buffer)[None])[0]
        if buffer.size < DYNAMIC_NORM_MIN_SAMPLES:
            threshold = torch.tensor(LOG_FLOOR_DB)
        else:
            threshold = log_mel.max() - DYNAMIC_RANGE_DB
        mel = (torch.maximum(log_mel, threshold) + 4.0) / 4.0
        start = max(core_frame - CONTEXT_FRAMES, 0) - first_frame
        end = core_frame + UNIT_FRAMES + CONTEXT_FRAMES - first_frame
        chunks.append(mel[:, start:end])
        core_frame += UNIT_FRAMES
    return chunks


def checkpoint_mel_chunks(
    processor: ProcessorMixin, units: list[np.ndarray]
) -> list[torch.Tensor]:
    """The checkpoint processor's own streaming mel, configured as the official duplex demo does."""
    session_processor = copy.copy(processor)
    session_processor.set_streaming_mode(
        mode="exact",
        chunk_ms=UNIT_MS,
        first_chunk_ms=FIRST_CHUNK_MS,
        cnn_redundancy_ms=20,
        enable_sliding_window=True,
        slide_trigger_seconds=30.0,
        slide_stride_seconds=10.0,
    )
    pending = np.zeros(0, dtype=np.float32)
    chunks = []
    for index, waveform in enumerate(units):
        if index == 0:
            padding = max(FIRST_CHUNK_MS * SAMPLE_RATE // 1000 - waveform.size, 0)
            chunk_samples = FIRST_CHUNK_SAMPLES
        else:
            padding = 0
            chunk_samples = UNIT_SAMPLES
        pending = np.concatenate(
            [np.zeros(padding, dtype=np.float32), pending, waveform]
        )
        assert session_processor.get_streaming_chunk_size() == chunk_samples
        features = session_processor.process_audio_streaming(
            pending[:chunk_samples].copy(), reset=False, return_batch_feature=True
        )["audio_features"]
        chunks.append(features[0])
        pending = pending[chunk_samples:]
    return chunks


def run_staggered_sessions(
    mel_filter_bank: LogMelFilterBank, units: dict[str, list[np.ndarray]]
) -> tuple[
    dict[str, list[torch.Tensor]],
    dict[str, list[PerceptionStepPlan]],
    MiniCPMOAudioEncoder,
]:
    """Drive PerceptionHooks with sessions that start at different units, so batches mix first and later units."""
    tokenizer = Mock(unk_token_id=0)
    tokenizer.convert_tokens_to_ids.side_effect = {
        "<unit>": 1,
        "<image>": 2,
        "</image>": 3,
        "<slice>": 4,
        "</slice>": 5,
    }.__getitem__
    encoder = tiny_audio_encoder(pool_step=5)
    hooks = PerceptionHooks(
        tokenizer,
        Mock(),
        encoder,
        reference_audio=b"",
        image_encoder=Mock(),
        mel_filter_bank=mel_filter_bank,
        reference_cache_capacity=1,
    )
    features = {name: [] for name in units}
    plans = {name: [] for name in units}
    for name in units:
        state = MiniCPMOPerceptionState(
            tokenizer=tokenizer,
            processor=Mock(),
            audio_encoder=encoder,
            image_encoder=Mock(),
            max_slice_nums=1,
            stack_frames=1,
            mel_filter_bank=mel_filter_bank,
        )
        cut_chunk = state.mel_chunk

        def recording_mel_chunk(
            window_log_mel: torch.Tensor,
            cut_chunk: Callable[[torch.Tensor], StreamingAudioChunk] = cut_chunk,
            name: str = name,
        ) -> StreamingAudioChunk:
            chunk = cut_chunk(window_log_mel)
            features[name].append(chunk.audio_features[0])
            return chunk

        state.mel_chunk = recording_mel_chunk
        hooks.states[SessionIdentity(name)] = state
    last_tick = max(SESSION_STARTS.values()) + UNITS_PER_SESSION
    for tick in range(last_tick):
        appends = []
        for name, start in SESSION_STARTS.items():
            index = tick - start
            if 0 <= index < UNITS_PER_SESSION:
                pcm = (units[name][index] * 32768).astype("<i2").tobytes()
                appends.append(
                    SessionAppend(
                        chunk=TimedChunk("audio", 0, UNIT_MS, index, pcm),
                        payload=StagePayload("unit", OmniRequest(None), None),
                        context=SimpleNamespace(session_identity=SessionIdentity(name)),
                    )
                )
            else:
                pass
        for append, payload in zip(appends, hooks.append_batch(appends), strict=True):
            plans[append.context.session_identity.id].append(payload.data)
    return features, plans, encoder


@pytest.mark.parametrize("reference", ["whole_buffer", "checkpoint"])
def test_batched_perception_matches_each_session_alone(reference: str) -> None:
    """Batched mel and encoding give every session the checkpoint's own features and step plans."""
    units = {
        name: session_units(seed) for seed, name in enumerate(SESSION_STARTS, start=1)
    }
    if reference == "checkpoint":
        checkpoint = checkpoint_dir()
        if checkpoint is None:
            pytest.skip("no MiniCPM-o checkpoint with remote processing files")
        else:
            processor = AutoProcessor.from_pretrained(
                str(checkpoint), trust_remote_code=True
            )
            mel_filter_bank = LogMelFilterBank.from_feature_extractor(
                processor.audio_processor
            )
            expected_features = {
                name: checkpoint_mel_chunks(processor, session)
                for name, session in units.items()
            }
    else:
        mel_filter_bank = LogMelFilterBank.from_feature_extractor(
            WhisperFeatureExtractor(feature_size=80)
        )
        expected_features = {
            name: whole_buffer_mel_chunks(session, mel_filter_bank)
            for name, session in units.items()
        }
    features, plans, encoder = run_staggered_sessions(mel_filter_bank, units)
    for name in units:
        assert len(features[name]) == UNITS_PER_SESSION
        state = None
        for index, (actual, expected, plan) in enumerate(
            zip(features[name], expected_features[name], plans[name], strict=True)
        ):
            assert torch.equal(actual, expected), (name, index)
            [(alone_embeds, state)] = encoder.forward_streaming_batch(
                [
                    StreamingAudioChunk(
                        audio_features=expected[None],
                        state=state,
                        prefix_extra_frames=0 if index == 0 else CONTEXT_FRAMES,
                        suffix_extra_frames=CONTEXT_FRAMES,
                    )
                ]
            )
            assert plan["token_ids"] == [1] + [0] * alone_embeds.shape[0]
            torch.testing.assert_close(
                plan["input_embeds"], alone_embeds, rtol=1e-5, atol=1e-5
            )


REFERENCE_MEL_FRAMES = 200


def wav_bytes(seed: int) -> bytes:
    """One second of 16 kHz mono PCM noise as a WAV file."""
    samples = (np.random.default_rng(seed).standard_normal(SAMPLE_RATE) * 3000).astype(
        "<i2"
    )
    encoded = BytesIO()
    with wave.open(encoded, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.tobytes())
    return encoded.getvalue()


def reference_processor() -> Mock:
    return Mock(
        process_audio=Mock(
            side_effect=lambda audio, sampling_rate: {
                "audio_features": torch.from_numpy(
                    np.resize(audio, (1, 80, REFERENCE_MEL_FRAMES))
                ),
                "audio_feature_lens": [torch.tensor([REFERENCE_MEL_FRAMES])],
            }
        )
    )


def test_sessions_share_one_encoding_per_reference_audio() -> None:
    """Opening sessions encodes each distinct reference once; the least recently used one is evicted past the capacity."""
    tokenizer = Mock(unk_token_id=0)
    tokenizer.encode.return_value = [7]
    encoder = tiny_audio_encoder(pool_step=5)
    encoder.forward = Mock(wraps=encoder.forward)
    default_reference, other_reference = wav_bytes(seed=1), wav_bytes(seed=2)
    hooks = PerceptionHooks(
        tokenizer,
        reference_processor(),
        encoder,
        reference_audio=default_reference,
        image_encoder=Mock(),
        mel_filter_bank=Mock(),
        reference_cache_capacity=1,
    )
    for name, params in (
        ("first", {}),
        ("second", {}),
        ("own", {"reference_audio": other_reference}),
        ("third", {}),
    ):
        hooks.open(
            SessionIdentity(name),
            OmniRequest(
                None,
                params={
                    "instructions": "",
                    "max_slice_nums": 1,
                    "stack_frames": 1,
                    **params,
                },
            ),
        )
    states = {identity.id: state for identity, state in hooks.states.items()}
    assert states["first"].prefix_embeds is states["second"].prefix_embeds
    assert not torch.equal(states["first"].prefix_embeds, states["own"].prefix_embeds)
    assert torch.equal(states["first"].prefix_embeds, states["third"].prefix_embeds)
    # note (Junnan Li): Capacity 1: the default, the session's own, then the default again after its eviction.
    assert encoder.forward.call_count == 3


def test_warm_up_keeps_no_session_state() -> None:
    hooks = PerceptionHooks(
        Mock(unk_token_id=0),
        reference_processor(),
        tiny_audio_encoder(pool_step=5),
        reference_audio=wav_bytes(seed=0),
        image_encoder=Mock(),
        mel_filter_bank=LogMelFilterBank.from_feature_extractor(
            WhisperFeatureExtractor(feature_size=80)
        ),
        reference_cache_capacity=1,
    )
    hooks.warm_up(2)
    assert hooks.states == {}
    assert list(hooks.reference_embeds_cache) == [hash_bytes(hooks.reference_audio)]


def test_fc_open_keeps_the_bare_im_start_prefix() -> None:
    encoded: list[str] = []

    class Tokenizer:
        unk_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            encoded.append(text)
            return [100 + len(encoded)]

        def convert_tokens_to_ids(self, token: str) -> int:
            return {"<|audio_start|>": 7, "<|audio_end|>": 8}.get(token, 0)

    state = MiniCPMOPerceptionState.open(
        tokenizer=Tokenizer(),
        processor=Mock(),
        audio_encoder=Mock(),
        prompt="",
        reference_embeds=torch.zeros(2, 4),
        image_encoder=Mock(),
        max_slice_nums=1,
        stack_frames=1,
        mel_filter_bank=Mock(),
        post_audio_prompt="task",
        fc_mode=True,
    )
    # note (MayDomine): The reference FC prefill puts the optional prefix text directly
    # after <|im_start|>, with no "system" role header before the reference audio.
    assert encoded == ["<|im_start|>", "task<|im_end|>"]
    assert state.prefix_token_ids == [101, 7, 0, 0, 8, 102]
    assert state.prefix_schema == [("token", 2), ("audio", 2), ("token", 2)]


def test_flush_reencodes_reference_without_discarding_open_session_embeddings() -> None:
    registry = StageCacheRegistry()
    encoder = tiny_audio_encoder(pool_step=5)
    encoder.forward = Mock(wraps=encoder.forward)
    tokenizer = Mock(unk_token_id=0)
    tokenizer.encode.return_value = [7]
    with stage_cache_scope(registry):
        hooks = PerceptionHooks(
            tokenizer,
            reference_processor(),
            encoder,
            reference_audio=wav_bytes(seed=1),
            image_encoder=Mock(),
            mel_filter_bank=Mock(),
            reference_cache_capacity=1,
        )
    request = OmniRequest(
        None,
        params={"instructions": "", "max_slice_nums": 1, "stack_frames": 1},
    )
    first_session = SessionIdentity("first")
    hooks.open(first_session, request)
    first_embeddings = hooks.states[first_session].prefix_embeds

    [(cache_id, counters)] = registry.cache_stats().items()
    assert counters == {
        "hits": None,
        "misses": None,
        "merged": None,
        "evictions": None,
        "entries": 1,
        "bytes": None,
    }
    assert registry.clear() == ([cache_id], [])
    assert tuple(registry.cache_stats().values()) == ({**counters, "entries": 0},)
    second_session = SessionIdentity("second")
    hooks.open(second_session, request)
    assert encoder.forward.call_count == 2
    assert hooks.states[first_session].prefix_embeds is first_embeddings
    assert torch.equal(hooks.states[second_session].prefix_embeds, first_embeddings)
