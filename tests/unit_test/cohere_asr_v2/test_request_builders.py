# SPDX-License-Identifier: Apache-2.0
"""Request, result and stream adapters of Cohere ASR v2 (CPU-only, no checkpoint download)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import io

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.client.client import Client
from sglang_omni.models.cohere_asr_v2.config import CohereAsrV2PipelineConfig
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.host_log_mel import HostLogMelExtractor
from sglang_omni.models.cohere_asr_v2.request_builders import (
    CohereAsrV2RequestData,
    CohereAsrV2StreamOutputBuilder,
    make_cohere_asr_v2_scheduler_adapters,
)
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto import CompleteMessage, OmniRequest, StagePayload, StreamMessage
from sglang_omni.scheduling.types import DeferredAdmission, RequestOutput
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.openai_errors import is_bad_request_error
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_config
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane

SAMPLE_RATE = 16000
DECODER_MAX_LENGTH = 512
EOS_TOKEN_ID = 3
# Word-start pieces carry the space before the word, as in the checkpoint's SentencePiece vocabulary.
PIECES = {10: "▁Hello", 11: "▁wor", 12: "ld", 13: ",", 14: "▁again", 15: "."}
# Byte-fallback pieces spelling 你 (E4 BD A0) and 好 (E5 A5 BD).
BYTE_PIECES = {20: 0xE4, 21: 0xBD, 22: 0xA0, 23: 0xE5, 24: 0xA5, 25: 0xBD}


class PieceTokenizer:
    """Decodes like a Metaspace tokenizer: the first piece of a call loses its leading space."""

    unk_token_id = 0
    eos_token_id = EOS_TOKEN_ID

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [
            self.vocabulary.setdefault(token, 100 + len(self.vocabulary))
            for token in tokens
        ]

    def get_vocab(self) -> dict[str, int]:
        byte_tokens = {
            f"<0x{value:02X}>": token_id for token_id, value in BYTE_PIECES.items()
        }
        return {**self.vocabulary, **byte_tokens}

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        """Decode a run of byte tokens together; a run that is not valid UTF-8 becomes U+FFFD per byte."""
        parts: list[str] = []
        byte_run = bytearray()
        for token_id in [*token_ids, None]:
            if token_id in BYTE_PIECES:
                byte_run.append(BYTE_PIECES[token_id])
                continue
            else:
                pass
            try:
                parts.append(byte_run.decode("utf-8"))
            except UnicodeDecodeError:
                parts.append("\ufffd" * len(byte_run))
            byte_run.clear()
            parts.append(PIECES.get(token_id, ""))
        return "".join(parts).replace("▁", " ").removeprefix(" ")


def wav_payload(seconds: float, params: dict[str, object]) -> StagePayload:
    buffer = io.BytesIO()
    waveform = 0.1 * np.sin(np.linspace(0, 2000 * seconds, int(SAMPLE_RATE * seconds)))
    soundfile.write(buffer, waveform.astype(np.float32), SAMPLE_RATE, format="WAV")
    return StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs={"audio_bytes": buffer.getvalue()}, params=params),
        data={},
    )


def adapters(audio_encoder_service: object = None):
    return make_cohere_asr_v2_scheduler_adapters(
        tokenizer=PieceTokenizer(),
        feature_extractor=CohereAsrFeatureExtractor(
            max_audio_clip_s=35, overlap_chunk_second=5
        ),
        hf_config=tiny_config(),
        decoder_max_length=DECODER_MAX_LENGTH,
        audio_encoder_service=audio_encoder_service,
    )


def test_request_reserves_one_slot_per_valid_encoder_frame() -> None:
    """The pad run must match the encoder frames the decoder will cross-attend to."""
    request_builder, _ = adapters()
    data = request_builder(wav_payload(2.0, {"language": "en-US"}))
    item = data.req.multimodal_inputs.mm_items[0]
    mel_frames = item.feature.shape[1]
    encoder_frames = int(
        encoder_output_lengths(
            tiny_config().encoder_config, torch.tensor([mel_frames])
        )[0]
    )
    pad_token_id = tiny_config().pad_token_id
    assert (
        data.input_ids.tolist()
        == [pad_token_id] * encoder_frames + data.prompt_token_ids
    )
    assert data.req.multimodal_inputs.num_image_tokens == encoder_frames
    assert len(data.prompt_token_ids) == 6
    assert data.language == "en"
    assert data.max_new_tokens == DECODER_MAX_LENGTH - len(data.prompt_token_ids)


def test_request_drops_the_frame_the_feature_extractor_masks() -> None:
    request_builder, _ = adapters()
    payload = wav_payload(2.0, {})
    waveform, _ = soundfile.read(
        io.BytesIO(payload.request.inputs["audio_bytes"]), dtype="float32"
    )
    extracted = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        return_attention_mask=True,
    )
    item = request_builder(payload).req.multimodal_inputs.mm_items[0]
    assert item.feature.shape[1] == int(extracted["attention_mask"].sum())


def extractor_features(waveform: np.ndarray) -> torch.Tensor:
    """The feature extractor's masked frames, which the request builder used to send."""
    extracted = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        return_attention_mask=True,
    )
    return extracted["input_features"][:, : int(extracted["attention_mask"].sum())]


def assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Exact equality that also holds for NaN, which a one-frame clip's zero variance gives."""
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)
    )


def int16_noise(num_samples: int) -> np.ndarray:
    noise = np.random.default_rng(num_samples).standard_normal(num_samples)
    return (3000 * noise).clip(-32768, 32767).astype(np.int16)


@pytest.mark.parametrize(
    "num_samples",
    [0, 1, 159, 160, 8000, 80000, 478400, 480000],
    ids=lambda n: f"{n}samples",
)
def test_host_log_mel_matches_the_feature_extractor_bit_for_bit(
    num_samples: int,
) -> None:
    """Empty, single-sample and one-frame clips too; the caller's waveform keeps its values."""
    waveform = int16_noise(num_samples).astype(np.float32) / 32768.0
    original = waveform.copy()
    log_mel = HostLogMelExtractor(
        CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)
    )
    assert_same_bits(log_mel(waveform), extractor_features(waveform))
    assert np.array_equal(waveform, original)


def int16_wav_bytes(num_samples: int, source_rate: int) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(
        buffer, int16_noise(num_samples), source_rate, format="WAV", subtype="PCM_16"
    )
    return buffer.getvalue()


def int16_wav_payload(num_samples: int, source_rate: int) -> StagePayload:
    return StagePayload(
        request_id="req-1",
        request=OmniRequest(
            inputs={"audio_bytes": int16_wav_bytes(num_samples, source_rate)},
            params={},
        ),
        data={},
    )


# Per upload rate: the most samples that resample to no log-mel frame, and the fewest that resample to one and to two.
FRAME_BOUNDARY_SAMPLES = {
    8000: (79, 80, 160),
    16000: (159, 160, 320),
    24000: (238, 239, 479),
    44100: (438, 439, 880),
}


def assert_builds_like_the_feature_extractor(
    payload: StagePayload,
) -> CohereAsrV2RequestData:
    """Features, encoder frames and input ids must be the ones the extractor's mask gives the resampled clip."""
    waveform = prepare_audio(
        payload, source_name="Cohere ASR v2", target_sample_rate=SAMPLE_RATE
    ).waveform
    expected = extractor_features(waveform)
    encoder_frames = int(
        encoder_output_lengths(
            tiny_config().encoder_config, torch.tensor([expected.shape[1]])
        )[0]
    )
    request_builder, _ = adapters()
    request_data = request_builder(payload)
    audio_item = request_data.req.multimodal_inputs.mm_items[0]
    assert_same_bits(audio_item.feature, expected)
    assert audio_item.model_specific_data["num_audio_tokens"] == encoder_frames
    assert request_data.req.multimodal_inputs.num_image_tokens == encoder_frames
    assert request_data.input_ids.tolist() == (
        [tiny_config().pad_token_id] * encoder_frames + request_data.prompt_token_ids
    )
    return request_data


@pytest.mark.parametrize("source_rate", [8000, 16000, 24000, 44100])
@pytest.mark.parametrize("seconds", [0.5, 5.0, 29.9, 30.0])
def test_request_features_match_the_feature_extractor_bit_for_bit(
    source_rate: int, seconds: float
) -> None:
    """int16 WAVs resampled to the model rate."""
    assert_builds_like_the_feature_extractor(
        int16_wav_payload(round(seconds * source_rate), source_rate)
    )


@pytest.mark.parametrize("source_rate", list(FRAME_BOUNDARY_SAMPLES))
@pytest.mark.parametrize("mel_frames", [1, 2])
def test_one_and_two_frame_clips_build_like_the_feature_extractor(
    source_rate: int, mel_frames: int
) -> None:
    """The shortest clips the model takes keep their features, a one-frame clip's NaN included, and input ids."""
    payload = int16_wav_payload(
        FRAME_BOUNDARY_SAMPLES[source_rate][mel_frames], source_rate
    )
    request_data = assert_builds_like_the_feature_extractor(payload)
    assert request_data.req.multimodal_inputs.mm_items[0].feature.shape[1] == (
        mel_frames
    )


@pytest.mark.parametrize(
    ("requested", "expected"), [(32, 32), (10_000, DECODER_MAX_LENGTH - 6)]
)
def test_max_new_tokens_stays_within_the_decoder_length(
    requested: int, expected: int
) -> None:
    request_builder, _ = adapters()
    data = request_builder(wav_payload(1.0, {"max_new_tokens": requested}))
    assert data.max_new_tokens == expected


def test_audio_longer_than_one_chunk_is_a_bad_request() -> None:
    """Uploads the route did not chunk must fail with HTTP 400, not reach the extractor's own splitter."""
    request_builder, _ = adapters()
    with pytest.raises(ValueError) as error:
        request_builder(wav_payload(30.5, {}))
    assert is_bad_request_error(error.value)


class RecordingEncoderService:
    def __init__(self) -> None:
        self.items: list[object] = []
        self.future: concurrent.futures.Future[torch.Tensor] = (
            concurrent.futures.Future()
        )

    def submit(self, item: object) -> concurrent.futures.Future[torch.Tensor]:
        self.items.append(item)
        return self.future


def test_encoder_service_defers_admission_until_the_clip_is_encoded() -> None:
    service = RecordingEncoderService()
    request_builder, _ = adapters(service)
    result = request_builder(wav_payload(1.0, {}))
    assert isinstance(result, DeferredAdmission)
    assert result.ready is service.future
    assert service.items == result.value.req.multimodal_inputs.mm_items


@pytest.mark.parametrize(
    ("source_rate", "num_samples"),
    [
        (source_rate, num_samples)
        for source_rate, (most_samples, _, _) in FRAME_BOUNDARY_SAMPLES.items()
        for num_samples in (1, most_samples)
    ],
)
def test_audio_without_a_log_mel_frame_is_a_bad_request(
    source_rate: int, num_samples: int
) -> None:
    """Such a clip failed the encoder's subsampling convolution alone (HTTP 500) and came back as made-up text when padded in a batch."""
    service = RecordingEncoderService()
    request_builder, _ = adapters(service)
    with pytest.raises(ValueError, match="too short to transcribe") as error:
        request_builder(int16_wav_payload(num_samples, source_rate))
    assert is_bad_request_error(error.value)
    assert service.items == []


class RequestBuildingCoordinator(Coordinator):
    """Runs the request builder on each submitted request and completes it as the stage runtime does."""

    def __init__(self) -> None:
        super().__init__(
            completion_endpoint="inproc://complete",
            abort_endpoint="inproc://abort",
            entry_stage="asr",
            terminal_stages=["asr"],
        )
        self.control_plane = RecordingCoordinatorControlPlane()
        self.register_stage("asr", "inproc://asr")
        self.request_builder, self.result_adapter = adapters()

    async def submit_request(
        self,
        request_id: str,
        request: OmniRequest,
        *,
        stream_queue: asyncio.Queue[CompleteMessage | StreamMessage] | None = None,
    ) -> None:
        await super().submit_request(request_id, request, stream_queue=stream_queue)
        try:
            request_data = self.request_builder(
                StagePayload(request_id=request_id, request=request, data={})
            )
        except ValueError as error:
            completion = CompleteMessage(
                request_id=request_id,
                from_stage="asr",
                success=False,
                error=str(error),
            )
        else:
            request_data.output_ids = [EOS_TOKEN_ID]
            completion = CompleteMessage(
                request_id=request_id,
                from_stage="asr",
                success=True,
                result=self.result_adapter(request_data).data,
            )
        await self.handle_completion(completion)


@pytest.mark.parametrize("stream", ["false", "true"])
def test_transcription_route_answers_audio_without_a_log_mel_frame_with_400(
    stream: str,
) -> None:
    """Streaming uploads too get the builder's reason before any event, and a one-frame clip still transcribes."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    client = TestClient(
        create_app(
            Client(RequestBuildingCoordinator()),
            model_name="cohere-asr",
            architectures=[config.architecture],
            audio_chunking=config.resolved_audio_chunking,
        )
    )
    too_short, one_frame = [
        client.post(
            "/v1/audio/transcriptions",
            data={"model": "cohere-asr", "stream": stream},
            files={
                "file": (
                    "clip.wav",
                    int16_wav_bytes(num_samples, SAMPLE_RATE),
                    "audio/wav",
                )
            },
        )
        for num_samples in FRAME_BOUNDARY_SAMPLES[SAMPLE_RATE][:2]
    ]
    assert too_short.status_code == 400
    assert "too short to transcribe" in too_short.json()["detail"]
    assert one_frame.status_code == 200, one_frame.text


def test_result_adapter_strips_the_decoded_transcript() -> None:
    _, result_adapter = adapters()
    payload = wav_payload(1.0, {})
    data = CohereAsrV2RequestData(
        output_ids=[10, 11, 12, EOS_TOKEN_ID], language=None, stage_payload=payload
    )
    data.finish_reason = "length"
    output = result_adapter(data)
    assert output.data["text"] == "Hello world"
    assert output.data["language"] is None
    assert output.data["finish_reason"] == "length"


def streamed_text(
    builder: CohereAsrV2StreamOutputBuilder, token_ids: list[int]
) -> tuple[list[str], CohereAsrV2RequestData]:
    data = CohereAsrV2RequestData(stage_payload=wav_payload(0.5, {"stream": True}))
    deltas = []
    for token_id in token_ids:
        for message in builder(
            "req-1", data, RequestOutput(request_id="req-1", data=token_id)
        ):
            deltas.append(message.data["text"])
    for message in builder.flush("req-1", data):
        deltas.append(message.data["text"])
    return deltas, data


@pytest.mark.parametrize("interval_seconds", [0.0, 60.0])
def test_stream_deltas_join_to_the_final_transcript(interval_seconds: float) -> None:
    """Deltas keep word-start spaces and the finish flush sends whatever the interval held back."""
    token_ids = [10, 11, 12, 13, 14, 15, EOS_TOKEN_ID]
    builder = CohereAsrV2StreamOutputBuilder(PieceTokenizer(), interval_seconds)
    deltas, _ = streamed_text(builder, token_ids)
    final = PieceTokenizer().decode(token_ids, skip_special_tokens=True).strip()
    assert final == "Hello world, again."
    assert "".join(deltas).strip() == final


def test_stream_holds_back_a_partial_byte_fallback_character() -> None:
    """Emitting after 你 but inside 好 must not drop the 你 already sent."""
    token_ids = [10, 20, 21, 22, 23, 24, 25, EOS_TOKEN_ID]
    builder = CohereAsrV2StreamOutputBuilder(PieceTokenizer(), 0.0)
    deltas, _ = streamed_text(builder, token_ids)
    assert "".join(deltas).strip() == "Hello你好"
    assert all("\ufffd" not in delta for delta in deltas)


def test_result_adapter_keeps_a_truncated_byte_fallback_character() -> None:
    """A final output cut inside a character still decodes the complete characters before it."""
    _, result_adapter = adapters()
    data = CohereAsrV2RequestData(
        output_ids=[10, 20, 21, 22, 23],
        language=None,
        stage_payload=wav_payload(1.0, {}),
    )
    assert result_adapter(data).data["text"] == "Hello你"


def test_non_streaming_requests_emit_no_deltas() -> None:
    builder = CohereAsrV2StreamOutputBuilder(PieceTokenizer(), 0.0)
    data = CohereAsrV2RequestData(stage_payload=wav_payload(0.5, {}))
    assert builder("req-1", data, RequestOutput(request_id="req-1", data=10)) == []
    assert builder.flush("req-1", data) == []
