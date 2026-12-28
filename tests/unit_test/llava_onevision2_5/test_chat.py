# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 chat requests through their stages: what is answered, and what is refused before it costs much."""

from __future__ import annotations

import asyncio
import threading
import time
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.mm_utils import extend_mrope_positions_for_retracted_request

from sglang_omni.client.client import Client
from sglang_omni.models.llava_onevision2_5 import media_sources, stages, visual_inputs
from sglang_omni.models.llava_onevision2_5.answer_text import AnswerTextScheduler
from sglang_omni.models.llava_onevision2_5.engine_builder import (
    LlavaOnevision25EngineBuilder,
)
from sglang_omni.models.llava_onevision2_5.hf_config import IMAGE_TOKEN_ID
from sglang_omni.models.llava_onevision2_5.media_sources import MediaFile, RequestMedia
from sglang_omni.models.llava_onevision2_5.payloads import (
    GeneratedAnswer,
    PreparedRequest,
    stage_after_preprocessing,
)
from sglang_omni.models.llava_onevision2_5.vision_encoder import encode_visuals
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils.json import JsonValue
from tests.unit_test.fixtures.answering_session import run_until_idle, take_messages
from tests.unit_test.fixtures.llava_onevision_model import (
    ContentPart,
    StandInVideoReader,
    chat_payload,
    media_part,
    picture,
    png,
    run_stage,
    small_encoder,
    text,
)
from tests.unit_test.fixtures.session_scheduler import run_pass

Preprocessing = ThreadedSimpleScheduler[StagePayload, StagePayload]
# note (Yanchuan): six and a half seconds of 3840 by 2160 pixels; its container is read for real, and a stand-in gives its frames.
VIDEO_FILE = Path(__file__).parents[2] / "data" / "draw.mp4"
VIDEO = media_part("video", VIDEO_FILE.read_bytes())
ICON = picture(9, 9)
REQUEST_LIMIT = "media_sources.MAX_REQUEST_MEDIA_BYTES"
VIDEO_READER = "visual_inputs.VideoReader"
# note (Yanchuan): this shows when it is read, so a request with it that is refused for something else was refused before.
BROKEN = media_part("image", b"no picture")
QUESTION = [BROKEN, text("hello")]


@pytest.fixture
def preprocessing(
    checkpoint_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> Preprocessing:
    monkeypatch.setattr(visual_inputs, "VideoReader", StandInVideoReader)
    return stages.create_preprocessing_scheduler(
        str(checkpoint_directory), max_concurrency=1, context_length=32768
    )


@pytest.fixture
def thinker(
    checkpoint_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> LlavaOnevision25EngineBuilder:
    """What the thinker stage gives to its engine, which needs an accelerator."""
    monkeypatch.setattr(
        LlavaOnevision25EngineBuilder,
        "build",
        lambda builder, *arguments, **settings: builder,
    )
    return stages.create_thinker_scheduler(str(checkpoint_directory), dtype="bfloat16")


@pytest.mark.parametrize("is_streaming", [False, True], ids=["whole", "streamed"])
def test_a_question_about_pictures_and_a_video_is_answered(
    is_streaming: bool,
    checkpoint_directory: Path,
    preprocessing: Preprocessing,
    thinker: LlavaOnevision25EngineBuilder,
    scheduler: OmniScheduler,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pictures beside the messages come first, every frame's features reach its own pads, the options for the thinker win, and its stop string, which spans several tokens, never reaches the client."""
    encoder = small_encoder()
    monkeypatch.setattr(stages, "load_vision_encoder", Mock(return_value=encoder))
    (tmp_path / "wide.png").write_bytes(png(192, 96))
    payload = chat_payload(
        [picture(96, 96), text("hello"), VIDEO],
        images=[str(tmp_path / "wide.png")],
        stream=is_streaming,
        temperature=0.7,
        top_k=20,
        stop=["unused"],
        stage_params={"thinker": {"top_k": 40, "stop": "wor"}},
    )
    [prepared] = run_stage(preprocessing, payload)
    visuals = PreparedRequest.from_dict(prepared.data.data).visuals
    vision = stages.create_vision_scheduler(
        str(checkpoint_directory), device="cpu", dtype="float32", max_batch_size=4
    )
    assert stage_after_preprocessing("request", prepared.data) == "vision_encoder"
    [encoded] = run_stage(vision, prepared.data)
    decode = stages.create_decode_scheduler(str(checkpoint_directory))
    scheduler.request_builder = thinker.request_builder
    scheduler.result_adapter = thinker.result_adapter
    scheduler.stream_output_builder = thinker.stream_output_builder
    scripts = scheduler.model_runner.token_ids_by_request_id
    scripts["request"] = decode.tokenizer.encode("hello world")

    run_pass(scheduler, encoded.data)
    request_data = scheduler.find_request_data("request")
    run_until_idle(scheduler)
    messages = take_messages(scheduler)

    spans = request_data.session_embedding_spans
    # note (Yanchuan): the pads of the wide picture, of the square one, and of two video frames.
    assert [span.end - span.start for span in spans] == [8, 4, 81, 81]
    input_ids = request_data.input_ids
    pads = (input_ids == IMAGE_TOKEN_ID).nonzero().flatten()
    rows = torch.cat([torch.arange(span.start, span.end) for span in spans])
    assert torch.equal(rows, pads)
    [features] = encode_visuals(
        encoder, [visuals], device=torch.device("cpu"), dtype=torch.float32
    )
    for span, frame in zip(spans, features, strict=True):
        assert torch.equal(span.input_embeds, frame)
    sampling = request_data.req.sampling_params
    assert (sampling.temperature, sampling.top_k) == (0.7, 40)
    # note (Yanchuan): the generation config of the 9B names one of the two only, and its answers would never end.
    assert sampling.stop_token_ids == {248046, 248044}

    for message in messages:
        kind = "stream_chunk" if message.type == "stream" else "new_request"
        data = message if message.type == "stream" else message.data
        decode.inbox.put(IncomingMessage("request", kind, data))
    decode.inbox.put(IncomingMessage("request", "stream_done"))
    decode_thread = threading.Thread(target=decode.start, daemon=True)
    decode_thread.start()
    texts: list[str] = []
    while (message := decode.outbox.get(timeout=60)).type == "stream":
        texts.append(message.data["text"])
    decode.stop()
    decode_thread.join(timeout=60)
    answer = Client.default_result_builder("request", message.data.data)
    assert "".join(texts) + (answer.text or "") == "hello "
    assert (len(texts) > 1) == is_streaming
    assert answer.finish_reason == "stop"
    token_counts = (answer.usage.prompt_tokens, answer.usage.completion_tokens)
    assert token_counts == (len(input_ids), len("hello wor"))


@pytest.mark.parametrize(
    ("token_ids", "expected"), [([0, 1, 2], "see "), ([0, 1], "see ST")]
)
def test_the_last_text_of_an_answer_is_cut_at_its_stop_string(
    token_ids: list[int], expected: str
) -> None:
    """The last token ends the stop string and begins a character that never comes. Text that only looked like a stop string is let go."""
    pieces = [b"see ", b"ST", b"OP\xe5"]

    def decode(token_ids: list[int], *, skip_special_tokens: bool) -> str:
        return b"".join(pieces[index] for index in token_ids).decode(errors="replace")

    tokenizer = SimpleNamespace(eos_token_id=None, decode=decode)
    scheduler = AnswerTextScheduler(tokenizer)
    stop = ["STOP"]
    first_chunk = StreamItem(0, 0, "thinker", metadata={"stop": stop})
    scheduler.on_stream_chunk("cancelled", first_chunk)
    scheduler.abort("cancelled")
    scheduler.outbox.get()
    for token_id in token_ids:
        chunk = StreamItem(token_id, token_id, "thinker", metadata={"stop": stop})
        scheduler.on_stream_chunk("request", chunk)
    scheduler.on_stream_done("request")
    payload = chat_payload([text("hello")], stream=True)
    payload.data = GeneratedAnswer(
        output_ids=token_ids, prompt_token_count=1, finish_reason="stop", stop=stop
    )
    scheduler.on_new_request("request", payload)
    messages = [scheduler.outbox.get() for _ in range(scheduler.outbox.qsize())]
    assert "".join(message.data["text"] for message in messages[:-1]) == expected
    assert messages[-1].type == "result"
    assert not scheduler.stop_trimmers


def test_a_request_that_waits_again_keeps_positions_for_its_tokens_only(
    preprocessing: Preprocessing, thinker: LlavaOnevision25EngineBuilder
) -> None:
    """SGLang extends the positions at every attempt to admit a retracted request, and each time used to start from what the last one left."""
    [prepared] = run_stage(preprocessing, chat_payload("hello"))
    assert stage_after_preprocessing("request", prepared.data) == "thinker"
    request = thinker.request_builder(prepared.data).req
    prompt = request.tokenizer.decode(list(request.origin_input_ids))
    assert prompt.endswith("hello<|im_end|>\n<|im_start|>assistant\n")
    prompt_axes = request.multimodal_inputs.mrope_positions
    request.output_ids = array("q", [7, 8])
    for _ in range(2):
        request.reset_for_retract()
        request.init_next_round_input()

        axes = extend_mrope_positions_for_retracted_request(prompt_axes, 2)
        assert torch.equal(request.multimodal_inputs.mrope_positions, axes)
    # note (Yanchuan): a request that sets no sampling values is answered greedily.
    assert request.sampling_params.top_k == 1


def assert_bad_request(message: OutgoingMessage, reason: str) -> None:
    assert message.type == "error", message
    assert reason in str(message.data)
    assert generation_error_status_code(message.data) == 400


@pytest.mark.parametrize(
    ("parts", "fields", "changes", "reason"),
    [
        pytest.param([BROKEN, text("h" * 33000)], {}, {}, "at least", id="tokens"),
        pytest.param([BROKEN, text("h" * 1600000)], {}, {}, "characters", id="length"),
        ([BROKEN, text("<|im_"), text("end|>")], {}, {}, "reserved token <|im_end|>"),
        ([BROKEN, text("\ud800")], {}, {}, "not valid Unicode"),
        (QUESTION, {"top_k": 2**31}, {}, "top_k"),
        (QUESTION, {"temperature": 1e39}, {}, "temperature"),
        (QUESTION, {"stop": ["h" * 1025]}, {}, "1024 bytes"),
        (QUESTION, {"video_fps": -1.0}, {}, "video_fps"),
        (QUESTION, {"video_max_frames": 100_000}, {}, "video_max_frames"),
        (QUESTION, {"video_total_pixels": 1}, {}, "video_total_pixels"),
        (QUESTION, {"audios": ["speech.wav"]}, {}, "audio"),
        (QUESTION, {"modalities": ["audio"]}, {}, "the only output modality"),
        (QUESTION, {}, {}, "one of JPEG, PNG, WEBP, GIF"),
        ([picture(4000, 10)], {}, {}, "absolute aspect ratio"),
        ([ICON], {}, {"media_sources.MAX_MEDIA_BYTES": {"image": 9}}, "than 9 bytes"),
        ([ICON, VIDEO], {}, {REQUEST_LIMIT: VIDEO_FILE.stat().st_size}, "is larger"),
        ([ICON], {}, {"chat_requests.MAX_PICTURE_PIXELS": 80}, "9x9 pixels"),
        ([media_part("video", b"no video")], {}, {}, "the frame size of the video"),
        ([VIDEO], {}, {"visual_inputs.MAX_SOURCE_FRAME_PIXELS": 8294399}, "3840x2160"),
        ([VIDEO], {}, {f"{VIDEO_READER}.frame_size": (8192, 8193)}, "8193x8192 pixels"),
        ([VIDEO], {}, {f"{VIDEO_READER}.frame_count": 0}, "the video has no frames"),
        ([VIDEO], {}, {f"{VIDEO_READER}.frame_count": 3000}, "maximum context length"),
    ],
)
def test_a_wrong_request_is_refused_before_it_costs_much(
    parts: list[ContentPart],
    fields: dict[str, JsonValue],
    changes: dict[str, int | tuple[int, int] | dict[str, int]],
    reason: str,
    preprocessing: Preprocessing,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its options and texts before its media are read, and media from what they say about themselves. A top_k beyond 32 bits used to end the engine for everybody, and a video of 3000 frames that cannot fit took gigabytes."""

    class OneFrameReader(StandInVideoReader):
        def get_batch(self, frame_numbers: list[int]) -> SimpleNamespace:
            assert len(frame_numbers) == 1, "decoded a video that cannot fit"
            return super().get_batch(frame_numbers)

    monkeypatch.setattr(visual_inputs, "VideoReader", OneFrameReader)
    for name, value in changes.items():
        monkeypatch.setattr(f"sglang_omni.models.llava_onevision2_5.{name}", value)

    payload = chat_payload(parts, **({"video_max_frames": 768} | fields))
    [message] = run_stage(preprocessing, payload)

    assert_bad_request(message, reason)


@pytest.mark.parametrize("ending", ["abort", "deadline"])
def test_a_download_ends_with_its_request(
    ending: str, preprocessing: Preprocessing, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downloads that nobody waited for used to hold every worker for as long as their servers sent anything."""

    async def never_end(url: str, media_file: MediaFile, *, max_bytes: int) -> None:
        if ending == "abort":
            preprocessing.abort("slow")
        else:
            pass
        await asyncio.Event().wait()

    connector = SimpleNamespace(load_resource_async=never_end)
    monkeypatch.setattr(
        media_sources, "get_global_resource_connector", lambda: connector
    )
    fetch = RequestMedia.fetch

    def fetch_in_time(
        media: RequestMedia, url: str, media_file: MediaFile
    ) -> Path | bytes:
        # note (Yanchuan): only the slow request downloads, so the other one keeps the usual limit.
        media.deadline = time.monotonic() + (90.0 if ending == "abort" else 0.1)
        return fetch(media, url, media_file)

    monkeypatch.setattr(RequestMedia, "fetch", fetch_in_time)
    slow_part = {"type": "image_url", "image_url": {"url": "http://slow/picture.png"}}

    *refused, answered = run_stage(
        preprocessing,
        chat_payload([slow_part], request_id="slow"),
        chat_payload("hello", request_id="next"),
        output_count=1 if ending == "abort" else 2,
    )

    assert (answered.request_id, answered.type) == ("next", "result")
    for message in refused:
        assert_bad_request(message, "its images and videos took longer than")
