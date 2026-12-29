# SPDX-License-Identifier: Apache-2.0
"""Native relay of unit images and audio from perception into the thinker session."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.minicpm_o.components.streaming_perception import (
    ImageFeatureBatch,
    MiniCPMOPerceptionState,
    PerceptionStepPlan,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_WINDOW_SETTINGS,
    MiniCPMODuplexSampling,
)
from sglang_omni.models.minicpm_o.native_stages import PerceptionHooks
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    splice_embedding_spans,
)

IDENTITY = SessionIdentity("vision")
RED, GREEN, BLUE, YELLOW, CYAN = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
)


def encoded_frame(
    color: tuple[int, int, int],
    size: tuple[int, int] = (4, 4),
    image_format: str = "PNG",
) -> bytes:
    encoded = BytesIO()
    Image.new("RGB", size, color).save(encoded, format=image_format)
    return encoded.getvalue()


def frame_colors(frames: list[Image.Image]) -> list[tuple[int, int, int]]:
    return [frame.getpixel((0, 0)) for frame in frames]


def one_tile_features(
    images: list[Image.Image],
    max_slice_nums: int,
    *,
    downsample_mode: str = "16x",
) -> ImageFeatureBatch:
    return {
        "pixel_values": [[torch.zeros((3, 2, 3))]],
        "tgt_sizes": [torch.tensor([[1, 1]], dtype=torch.int32)],
    }


def processed_frames(state: MiniCPMOPerceptionState) -> list[Image.Image]:
    """The images the session's processor was given, in order."""
    return [
        process_image_call.args[0][0]
        for process_image_call in state.processor.process_image.call_args_list
    ]


def perception_state(
    tokenizer: Mock, audio_encoder: Mock, stack_frames: int
) -> MiniCPMOPerceptionState:
    state = MiniCPMOPerceptionState(
        tokenizer=tokenizer,
        processor=Mock(process_image=Mock(side_effect=one_tile_features)),
        audio_encoder=audio_encoder,
        image_encoder=Mock(),
        max_slice_nums=1,
        stack_frames=stack_frames,
        mel_filter_bank=Mock(),
    )
    state.prepare_audio = Mock(return_value=np.zeros(4, dtype=np.float32))
    state.mel_chunk = Mock(return_value=Mock(batch_key=Mock(return_value=())))
    state.finish_audio = Mock()
    image = torch.full((64, 4), 6.0)
    state.encode_images = Mock(
        side_effect=lambda prepared_image_features: (
            ((image,), ((64,),)) if prepared_image_features else ((), ())
        )
    )
    return state


@pytest.fixture
def perception() -> MiniCPMOPerceptionState:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=[])
    tokenizer.convert_tokens_to_ids.side_effect = dict(
        zip(REQUIRED_SPECIAL_TOKENS, range(1, 17))
    ).get
    audio_encoder = Mock()
    audio_encoder.forward_streaming_batch.side_effect = lambda chunks: [
        (torch.full((10, 4), 9.0), None) for _ in chunks
    ]
    return perception_state(tokenizer, audio_encoder, stack_frames=1)


@pytest.fixture
def hooks(perception: MiniCPMOPerceptionState) -> PerceptionHooks:
    hooks = PerceptionHooks(
        perception.tokenizer,
        Mock(),
        perception.audio_encoder,
        reference_audio=b"",
        image_encoder=Mock(),
        mel_filter_bank=Mock(
            log_mel=Mock(side_effect=lambda windows: torch.zeros(len(windows), 80, 1))
        ),
        reference_cache_capacity=1,
    )
    hooks.states[IDENTITY] = perception
    return hooks


def append_unit(
    hooks: PerceptionHooks, chunk: TimedChunk, payload: StagePayload
) -> StagePayload:
    [result] = hooks.append_batch(
        [
            SessionAppend(
                chunk=chunk,
                payload=payload,
                context=SimpleNamespace(session_identity=IDENTITY),
            )
        ]
    )
    return result


def thinker_adapter(tokenizer: Mock) -> ThinkerAdapter:
    return ThinkerAdapter(
        tokenizer,
        100,
        random_seed=0,
        window=DEFAULT_WINDOW_SETTINGS,
        rotary_embedding=SimpleNamespace(
            head_size=64, rotary_dim=64, is_neox_style=True, cos_sin_cache=None
        ),
        is_draft_enabled=True,
    )


def unit_payload(data: PerceptionStepPlan | None = None) -> StagePayload:
    return StagePayload(
        "unit", OmniRequest(None, params=MiniCPMODuplexSampling().model_dump()), data
    )


@pytest.mark.parametrize(
    ("has_image", "first_unit"), [(False, False), (True, False), (True, True)]
)
def test_append_and_thinker_splice(
    perception: MiniCPMOPerceptionState,
    hooks: PerceptionHooks,
    has_image: bool,
    first_unit: bool,
) -> None:
    pcm = np.arange(16000, dtype="<i2").tobytes()
    chunk = TimedChunk(
        "audio",
        0,
        1000,
        0,
        {"pcm": pcm, "images": [encoded_frame(RED)]} if has_image else pcm,
    )
    payload = unit_payload()
    result = append_unit(hooks, chunk, payload)
    assert result is payload
    np.testing.assert_array_equal(
        perception.prepare_audio.call_args.args[0],
        np.arange(16000, dtype=np.float32) / 32768,
    )
    assert frame_colors(processed_frames(perception)) == ([RED] if has_image else [])
    perception.encode_images.assert_called_once()
    assert len(perception.encode_images.call_args.args[0]) == (1 if has_image else 0)
    adapter = thinker_adapter(perception.tokenizer)
    adapter.open(IDENTITY, payload.request)
    adapter.states[IDENTITY].is_prefix_pending = first_unit
    request = adapter.build(IDENTITY, chunk, payload)
    assert len(request.unit_embedding_spans) == (2 if has_image else 1)
    prefix_length = 0 if first_unit else 1
    for actual, planned in zip(
        request.unit_embedding_spans, payload.data["embedding_spans"]
    ):
        assert (actual.start, actual.end) == (
            planned["token_start"] + prefix_length,
            planned["token_end"] + prefix_length,
        )
    rows = splice_embedding_spans(
        torch.full((len(request.input_ids), 4), -1.0), 0, request.unit_embedding_spans
    )
    assert torch.equal(rows[-10:], torch.full((10, 4), 9.0))
    if has_image:
        assert torch.equal(
            rows[prefix_length + 2 : prefix_length + 66], torch.full((64, 4), 6.0)
        )
        assert torch.equal(rows[prefix_length + 66], torch.full((4,), -1.0))
    else:
        pass


def test_batched_sessions_keep_vision_and_audio_associated(
    perception: MiniCPMOPerceptionState, hooks: PerceptionHooks
) -> None:
    """One call carries an unstacked and a stacking session; each unit keeps its own frames and its own session's stacking."""
    second_identity = SessionIdentity("second")
    second_state = perception_state(
        perception.tokenizer, perception.audio_encoder, stack_frames=5
    )
    second_state.prepare_audio = Mock(return_value=np.ones(4, dtype=np.float32))
    second_image_embeds = (
        torch.full((64, 4), 3.0),
        torch.full((64, 4), 4.0),
    )
    second_state.encode_images = Mock(
        return_value=(second_image_embeds, ((64,), (64,)))
    )
    hooks.states[second_identity] = second_state

    first_image_embeds = (
        torch.full((64, 4), 1.0),
        torch.full((64, 4), 2.0),
    )
    perception.encode_images.side_effect = None
    perception.encode_images.return_value = (first_image_embeds, ((64,), (64,)))
    perception.audio_encoder.forward_streaming_batch.side_effect = lambda chunks: [
        (torch.full((10, 4), 9.0 + index), None) for index, _ in enumerate(chunks)
    ]

    first_payload = unit_payload()
    second_payload = unit_payload()
    appends = [
        SessionAppend(
            chunk=TimedChunk(
                "audio",
                0,
                1000,
                0,
                {"pcm": b"\0\0", "images": [encoded_frame(RED), encoded_frame(GREEN)]},
            ),
            payload=first_payload,
            context=SimpleNamespace(session_identity=IDENTITY),
        ),
        SessionAppend(
            chunk=TimedChunk(
                "audio",
                0,
                1000,
                0,
                {
                    "pcm": b"\0\0",
                    "images": [
                        encoded_frame(BLUE),
                        encoded_frame(YELLOW),
                        encoded_frame(CYAN),
                    ],
                },
            ),
            payload=second_payload,
            context=SimpleNamespace(session_identity=second_identity),
        ),
    ]

    assert hooks.append_batch(appends) == [first_payload, second_payload]
    assert frame_colors(processed_frames(perception)) == [RED, GREEN]
    perception.encode_images.assert_called_once()
    assert len(perception.encode_images.call_args.args[0]) == 2
    first_image, stacked_image = processed_frames(second_state)
    assert first_image.getpixel((0, 0)) == BLUE
    assert stacked_image.size == (4, 14)
    assert stacked_image.getpixel((0, 0)) == YELLOW
    assert stacked_image.getpixel((0, 13)) == CYAN
    assert len(second_state.encode_images.call_args.args[0]) == 2
    perception.audio_encoder.forward_streaming_batch.assert_called_once()
    assert len(perception.audio_encoder.forward_streaming_batch.call_args.args[0]) == 2
    perception.finish_audio.assert_called_once_with(None)
    second_state.finish_audio.assert_called_once_with(None)

    assert first_payload.data is not None
    assert second_payload.data is not None
    assert torch.equal(first_payload.data["input_embeds"][:64], first_image_embeds[0])
    assert torch.equal(
        first_payload.data["input_embeds"][64:128], first_image_embeds[1]
    )
    assert torch.equal(second_payload.data["input_embeds"][:64], second_image_embeds[0])
    assert torch.equal(
        second_payload.data["input_embeds"][64:128], second_image_embeds[1]
    )
    assert torch.equal(
        first_payload.data["input_embeds"][-10:], torch.full((10, 4), 9.0)
    )
    assert torch.equal(
        second_payload.data["input_embeds"][-10:], torch.full((10, 4), 10.0)
    )


@pytest.mark.parametrize("finish", ["complete", "abort"])
def test_image_audio_commit_atomically(
    perception: MiniCPMOPerceptionState, finish: str
) -> None:
    payload = unit_payload(
        perception.build_step_plan(
            torch.full((10, 4), 9.0), (torch.full((64, 4), 6.0),), ((64,),)
        )
    )
    adapter = thinker_adapter(perception.tokenizer)
    adapter.open(IDENTITY, payload.request)
    request = adapter.build(IDENTITY, TimedChunk("audio", 0, 1000, 0, b""), payload)
    history = EmbeddingSpan(start=1, end=3, input_embeds=torch.ones(2, 4))
    unit = SimpleNamespace(
        session_identity=IDENTITY,
        session_request=None,
        embedding_spans=[],
        is_draft=False,
        is_opening=False,
        is_continuation=False,
        waiting_request_id=None,
    )
    session = SimpleNamespace(unit=unit, embedding_spans=[history])
    native = Mock(session_id=IDENTITY.id, turns={})
    native.create_req.return_value = Mock(
        origin_input_ids=[7] * 12 + list(request.req.origin_input_ids), to_finish=None
    )
    bridge = ARSessionBridge.__new__(ARSessionBridge)
    bridge.adapter = adapter
    bridge.drain = Mock()
    bridge.sessions = {IDENTITY.id: session}
    bridge.units_by_request_id = {"unit": unit}
    bridge.speculative_reserve_tokens = 0
    bridge.draft_kv = None
    bridge.bridge_scheduler = Mock(max_req_len=8191)
    bridge.bridge_scheduler.session_controller.get.return_value = native
    bridge.create_session_request(payload, request)
    assert session.embedding_spans == [history]
    assert [(span.start, span.end) for span in unit.embedding_spans] == [
        (14, 78),
        (79, 89),
    ]
    assert request.session_embedding_spans == [history, *unit.embedding_spans]
    assert request.req.skip_radix_cache_insert is True
    if finish == "complete":
        bridge.complete("unit")
        assert session.embedding_spans == [history, *unit.embedding_spans]
        native.abort_req.assert_not_called()
    else:
        bridge.release_append_unit("unit")
        assert session.embedding_spans == [history]
        native.abort_req.assert_called_once_with()
    assert session.unit is None


def test_empty_eos_does_not_encode(
    perception: MiniCPMOPerceptionState, hooks: PerceptionHooks
) -> None:
    payload = unit_payload()
    append_unit(hooks, TimedChunk("audio", 0, 0, 1, None, eos=True), payload)
    assert payload.data is None
    perception.prepare_audio.assert_not_called()
    perception.processor.process_image.assert_not_called()
    perception.encode_images.assert_not_called()


def test_image_encoder_failure_propagates(
    perception: MiniCPMOPerceptionState, hooks: PerceptionHooks
) -> None:
    perception.encode_images.side_effect = ValueError("image encoder failed")
    payload = unit_payload()
    with pytest.raises(ValueError, match="image encoder failed"):
        append_unit(
            hooks,
            TimedChunk(
                "audio", 0, 1000, 0, {"pcm": b"\0\0", "images": [encoded_frame(RED)]}
            ),
            payload,
        )
    assert frame_colors(processed_frames(perception)) == [RED]


@pytest.mark.parametrize(
    ("bad_frame", "max_image_pixels"),
    [
        (encoded_frame(BLUE, image_format="GIF"), None),
        (b"\x89PNG\r\n\x1a\ninvalid", None),
        (encoded_frame(BLUE, size=(16, 16)), 100),
    ],
)
def test_undecodable_frame_is_dropped_and_siblings_kept(
    perception: MiniCPMOPerceptionState,
    hooks: PerceptionHooks,
    monkeypatch: pytest.MonkeyPatch,
    bad_frame: bytes,
    max_image_pixels: int | None,
) -> None:
    """A frame of another format, a corrupt one and a decompression bomb are each dropped while the unit's other frames go on in order."""
    if max_image_pixels is not None:
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", max_image_pixels)
    else:
        pass
    first = torch.full((64, 4), 3.0)
    last = torch.full((64, 4), 7.0)
    perception.encode_images.side_effect = lambda _: (
        (first, last),
        ((64,), (64,)),
    )
    payload = unit_payload()
    append_unit(
        hooks,
        TimedChunk(
            "audio",
            0,
            1000,
            0,
            {
                "pcm": b"\0\0",
                "images": [encoded_frame(RED), bad_frame, encoded_frame(GREEN)],
            },
        ),
        payload,
    )
    assert frame_colors(processed_frames(perception)) == [RED, GREEN]
    spans = payload.data["embedding_spans"]
    assert [span["modality"] for span in spans] == ["image", "image", "audio"]
    assert torch.equal(payload.data["input_embeds"][:128], torch.cat([first, last]))


@pytest.mark.parametrize(
    ("stack_frames", "colors", "kept_images"),
    [
        (1, [RED, BLUE, GREEN], [((4, 4), RED), ((4, 4), GREEN)]),
        (5, [BLUE, RED, GREEN], [((4, 14), RED)]),
        (5, [RED, BLUE, GREEN], [((4, 4), RED)]),
    ],
)
def test_unprocessable_image_is_dropped_and_the_batch_goes_on(
    perception: MiniCPMOPerceptionState,
    hooks: PerceptionHooks,
    stack_frames: int,
    colors: list[tuple[int, int, int]],
    kept_images: list[tuple[tuple[int, int], tuple[int, int, int]]],
) -> None:
    """A frame that decodes but that the image processor rejects, such as a 480x1 PNG, used to fail every session in the batch; now only that image is dropped, the frame itself or the stacked frame holding it, and the rest of the unit and of the batch goes on."""
    kept: list[Image.Image] = []

    def reject_blue(
        images: list[Image.Image],
        max_slice_nums: int,
        *,
        downsample_mode: str = "16x",
    ) -> ImageFeatureBatch:
        [image] = images
        if BLUE in [color for _, color in image.getcolors()]:
            raise ValueError("mean must have 14 elements if it is an iterable, got 3")
        else:
            kept.append(image)
            return one_tile_features(images, max_slice_nums)

    perception.stack_frames = stack_frames
    perception.processor.process_image.side_effect = reject_blue
    perception.encode_images.side_effect = lambda prepared_image_features: (
        tuple(torch.full((64, 4), 6.0) for _ in prepared_image_features),
        tuple((64,) for _ in prepared_image_features),
    )
    other_identity = SessionIdentity("other")
    other_state = perception_state(
        perception.tokenizer, perception.audio_encoder, stack_frames=1
    )
    hooks.states[other_identity] = other_state
    payload, other_payload = unit_payload(), unit_payload()

    hooks.append_batch(
        [
            SessionAppend(
                chunk=TimedChunk(
                    "audio",
                    0,
                    1000,
                    0,
                    {
                        "pcm": b"\0\0",
                        "images": [encoded_frame(color) for color in colors],
                    },
                ),
                payload=payload,
                context=SimpleNamespace(session_identity=IDENTITY),
            ),
            SessionAppend(
                chunk=TimedChunk(
                    "audio",
                    0,
                    1000,
                    0,
                    {"pcm": b"\0\0", "images": [encoded_frame(YELLOW)]},
                ),
                payload=other_payload,
                context=SimpleNamespace(session_identity=other_identity),
            ),
        ]
    )

    assert [(image.size, image.getpixel((0, 0))) for image in kept] == kept_images
    assert [span["modality"] for span in payload.data["embedding_spans"]] == [
        "image"
    ] * len(kept_images) + ["audio"]
    assert frame_colors(processed_frames(other_state)) == [YELLOW]
    assert [span["modality"] for span in other_payload.data["embedding_spans"]] == [
        "image",
        "audio",
    ]
