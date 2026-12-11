# SPDX-License-Identifier: Apache-2.0
"""Request, result and stream adapters of Cohere ASR v2 (CPU-only, no checkpoint download)."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import math
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient
from torch.nn.utils.rnn import pad_sequence
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.client.client import Client
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.models.cohere_asr_v2 import resample
from sglang_omni.models.cohere_asr_v2.config import CohereAsrV2PipelineConfig
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.encoder_cuda_graph import MEL_FRAME_BUCKET
from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from sglang_omni.models.cohere_asr_v2.host_log_mel import HostLogMelExtractor
from sglang_omni.models.cohere_asr_v2.mel_features import (
    CohereAsrV2MelFrontend,
    dithered_waveform,
    mel_frame_count,
)
from sglang_omni.models.cohere_asr_v2.request_builders import (
    CohereAsrV2RequestData,
    CohereAsrV2StreamOutputBuilder,
    make_cohere_asr_v2_scheduler_adapters,
)
from sglang_omni.models.cohere_asr_v2.resample import CohereAsrV2Resampler
from sglang_omni.models.cohere_asr_v2.source_rate_audio import (
    load_audio_at_source_rate,
    prepare_audio_at_source_rate,
)
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto import CompleteMessage, OmniRequest, StagePayload, StreamMessage
from sglang_omni.scheduling.types import DeferredAdmission, RequestOutput
from sglang_omni.serve import speech_to_text
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.serve.transcriptions import probe_upload_duration_s
from sglang_omni.utils.audio import cached_resample, load_audio, resample_kernel
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_audio_model, tiny_config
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


def adapters(audio_encoder_service: object = None, **device_flags: bool):
    return make_cohere_asr_v2_scheduler_adapters(
        tokenizer=PieceTokenizer(),
        feature_extractor=CohereAsrFeatureExtractor(
            max_audio_clip_s=35, overlap_chunk_second=5
        ),
        hf_config=tiny_config(),
        decoder_max_length=DECODER_MAX_LENGTH,
        audio_encoder_service=audio_encoder_service,
        **device_flags,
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
    "device_flags",
    [
        {},
        {"device_mel_features": True},
        {"device_mel_features": True, "device_resample": True},
    ],
    ids=["host_mel", "device_mel", "device_resample"],
)
@pytest.mark.parametrize("source_rate", list(FRAME_BOUNDARY_SAMPLES))
@pytest.mark.parametrize(
    ("mel_frames", "max_new_tokens"), [(1, 1), (2, DECODER_MAX_LENGTH - 6)]
)
def test_one_frame_clips_stop_after_their_first_token(
    device_flags: dict[str, bool],
    source_rate: int,
    mel_frames: int,
    max_new_tokens: int,
) -> None:
    """A one-frame clip's features are all NaN on the host and on the encoder's device, and it decoded <unk>, an empty transcript, for the whole output budget."""
    request_builder, _ = adapters(**device_flags)
    request_data = request_builder(
        int16_wav_payload(FRAME_BOUNDARY_SAMPLES[source_rate][mel_frames], source_rate)
    )
    audio_item = request_data.req.multimodal_inputs.mm_items[0]
    if device_flags:
        model = tiny_audio_model()
        model.mel_frontend = CohereAsrV2MelFrontend(
            CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5),
            torch.device("cpu"),
        )
        model.resampler = CohereAsrV2Resampler(torch.device("cpu"), SAMPLE_RATE)
        features = model.mel_features(
            [audio_item.feature.squeeze(0)],
            [audio_item.model_specific_data["audio_sample_rate"]],
            [audio_item.model_specific_data.get("audio_dither")],
        )[0]
    else:
        features = audio_item.feature.squeeze(0)
    assert features.shape[0] == mel_frames
    assert bool(torch.isnan(features).all()) == (mel_frames == 1)
    assert bool(torch.isfinite(features).all()) == (mel_frames == 2)
    assert request_data.req.sampling_params.max_new_tokens == max_new_tokens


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


@pytest.mark.parametrize("device_kernel_fits", [True, False])
@pytest.mark.parametrize("source_rate", list(FRAME_BOUNDARY_SAMPLES))
def test_device_resampling_keeps_the_shortest_clips_the_host_build_takes(
    source_rate: int, device_kernel_fits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Device resampling leaves the builder the upload-rate clip, which has a frame at 438 samples of 44.1 kHz and none at 80 of 8 kHz, unlike their 16 kHz resampling; the builder must still reject and take exactly what the host build does, also when it resamples a rate whose kernel does not fit on the device."""
    if not device_kernel_fits:
        monkeypatch.setattr(resample, "MAX_DEVICE_KERNEL_ELEMENTS", 0)
    else:
        pass
    most_samples, one_frame_samples, _ = FRAME_BOUNDARY_SAMPLES[source_rate]
    host_builder, _ = adapters()
    device_builder, _ = adapters(device_mel_features=True, device_resample=True)
    too_short = int16_wav_payload(most_samples, source_rate)
    with pytest.raises(ValueError, match="too short to transcribe") as host_error:
        host_builder(too_short)
    with pytest.raises(ValueError, match="too short to transcribe") as device_error:
        device_builder(too_short)
    assert str(device_error.value) == str(host_error.value)
    one_frame = int16_wav_payload(one_frame_samples, source_rate)
    host, device = host_builder(one_frame), device_builder(one_frame)
    assert device.input_ids.tolist() == host.input_ids.tolist()
    assert device.audio_duration_s == host.audio_duration_s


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


def is_on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    else:
        return True


@pytest.mark.parametrize(
    (
        "audio_format",
        "subtype",
        "overwritten_header",
        "extra_header",
        "is_opted_in",
        "stream",
        "expected_reads",
    ),
    [
        ("WAV", "PCM_16", None, b"", True, "false", [("soundfile_duration", True)]),
        ("WAV", "PCM_16", None, b"", True, "true", [("soundfile_duration", True)]),
        # An XMP chunk after the data chunk, which libsndfile skips.
        (
            "WAV",
            "PCM_16",
            None,
            struct.pack("<4sI", b"_PMX", 4096) + bytes(4096),
            True,
            "false",
            [("soundfile_duration", True)],
        ),
        ("FLAC", "PCM_16", None, b"", True, "false", [("soundfile_duration", True)]),
        # A STREAMINFO block without the total sample count, so PyAV measures it.
        (
            "FLAC",
            "PCM_16",
            (22, bytes(4)),
            b"",
            True,
            "false",
            [("soundfile_duration", True), ("av_duration", False)],
        ),
        # libsndfile decodes audio to open other codecs, which state no exact sample count.
        (
            "WAV",
            "IMA_ADPCM",
            None,
            b"",
            True,
            "false",
            [("soundfile_duration", False), ("av_duration", False)],
        ),
        # 24-bit samples in 4-byte containers, which libsndfile scans the audio to classify.
        (
            "WAV",
            "PCM_32",
            (34, (24).to_bytes(2, "little")),
            b"",
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # libsndfile reads every chunk header, so repeated chunks stay off the loop.
        (
            "WAV",
            "PCM_16",
            None,
            struct.pack("<4sI", b"JUNK", 0) * 64,
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # libsndfile parses every LIST entry.
        (
            "WAV",
            "PCM_16",
            None,
            struct.pack("<4sI8sI4s", b"LIST", 16, b"INFOISFT", 4, b"Lavf"),
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # libsndfile reads a 4-byte frame count past a shorter fact chunk.
        (
            "WAV",
            "PCM_16",
            None,
            struct.pack("<4sI", b"fact", 0),
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # libFLAC reads every metadata block before the first frame.
        (
            "FLAC",
            "PCM_16",
            None,
            bytes([2]) + (65536).to_bytes(3, "big") + bytes(65536),
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # A repeated metadata block type, which a crafted header could repeat many times.
        (
            "FLAC",
            "PCM_16",
            None,
            (bytes([1]) + (16).to_bytes(3, "big") + bytes(16)) * 2,
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        # libFLAC parses every Vorbis comment; the writer's own comment block becomes padding.
        (
            "FLAC",
            "PCM_16",
            (42, bytes([0x81])),
            bytes([4])
            + (2048).to_bytes(3, "big")
            + struct.pack("<I", 2040)
            + bytes(2040)
            + struct.pack("<I", 0),
            True,
            "false",
            [("soundfile_duration", False)],
        ),
        (
            "OGG",
            "VORBIS",
            None,
            b"",
            True,
            "false",
            [("soundfile_duration", False), ("av_duration", False)],
        ),
        # A pipeline that keeps the shared default probes every upload on a worker thread.
        ("WAV", "PCM_16", None, b"", False, "false", [("soundfile_duration", False)]),
    ],
)
def test_transcription_route_reads_bounded_wav_flac_duration_headers_on_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    audio_format: str,
    subtype: str,
    overwritten_header: tuple[int, bytes] | None,
    extra_header: bytes,
    is_opted_in: bool,
    stream: str,
    expected_reads: list[tuple[str, bool]],
) -> None:
    """Only WAV/FLAC headers of bounded cost are read on the event loop, PyAV never runs there, and every upload gets the worker-thread probe's duration."""
    buffer = io.BytesIO()
    soundfile.write(
        buffer,
        int16_noise(int(1.3 * SAMPLE_RATE)),
        SAMPLE_RATE,
        format=audio_format,
        subtype=subtype,
    )
    encoded = buffer.getvalue()
    if overwritten_header is not None:
        header_offset, header_bytes = overwritten_header
        encoded = (
            encoded[:header_offset]
            + header_bytes
            + encoded[header_offset + len(header_bytes) :]
        )
    else:
        pass
    if audio_format == "FLAC":
        # After the fLaC marker and the 34-byte STREAMINFO block, which libsndfile never writes as the last block.
        upload = encoded[:42] + extra_header + encoded[42:]
    else:
        upload = encoded + extra_header
    expected_duration_s = speech_to_text.probe_audio_duration(upload)
    duration_reads: list[tuple[str, bool]] = []
    soundfile_duration = speech_to_text.soundfile_duration
    av_duration = speech_to_text.av_duration

    def recording_soundfile_duration(audio_bytes: bytes) -> float:
        duration_reads.append(("soundfile_duration", is_on_event_loop()))
        return soundfile_duration(audio_bytes)

    def recording_av_duration(audio_bytes: bytes) -> float:
        duration_reads.append(("av_duration", is_on_event_loop()))
        return av_duration(audio_bytes)

    monkeypatch.setattr(
        speech_to_text, "soundfile_duration", recording_soundfile_duration
    )
    monkeypatch.setattr(speech_to_text, "av_duration", recording_av_duration)
    chunking = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    ).resolved_audio_chunking
    if not is_opted_in:
        chunking = replace(
            chunking,
            probe_wav_flac_duration_on_event_loop=(
                PipelineConfig.probe_wav_flac_duration_on_event_loop
            ),
        )
    else:
        pass
    client = TestClient(
        create_app(
            Client(RequestBuildingCoordinator()),
            model_name="cohere-asr",
            architectures=[CohereAsrV2PipelineConfig.architecture],
            audio_chunking=chunking,
        )
    )
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "cohere-asr", "stream": stream},
        files={
            "file": (
                f"clip.{audio_format.lower()}",
                upload,
                f"audio/{audio_format.lower()}",
            )
        },
    )
    assert response.status_code == 200, response.text
    if stream == "true":
        final_event = json.loads(response.text.split("data: ")[-2])
    else:
        final_event = response.json()
    # A duration the probes cannot tell is reported without usage.
    reported_usage = final_event.get("usage") or {}
    assert reported_usage.get("seconds", 0) == math.ceil(expected_duration_s)
    assert duration_reads == expected_reads
    assert asyncio.run(probe_upload_duration_s(upload, chunking)) == expected_duration_s


def test_wav_whose_fmt_chunk_outgrows_the_extensible_format_is_probed_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PCM WAV whose fmt chunk is longer than the extensible format's 40 bytes, a size a crafted upload can stretch to the whole file, is probed on a worker thread with the same duration."""
    buffer = io.BytesIO()
    soundfile.write(
        buffer,
        int16_noise(int(1.3 * SAMPLE_RATE)),
        SAMPLE_RATE,
        format="WAV",
        subtype="PCM_16",
    )
    encoded = buffer.getvalue()
    fmt_bytes = int.from_bytes(encoded[16:20], "little")
    # 2 bytes past the extensible format's 40, and even, so no pad byte follows.
    extra_fmt_bytes = 42 - fmt_bytes
    upload = (
        struct.pack("<4sI4s", b"RIFF", len(encoded) - 8 + extra_fmt_bytes, b"WAVE")
        + struct.pack("<4sI", b"fmt ", fmt_bytes + extra_fmt_bytes)
        + encoded[20 : 20 + fmt_bytes]
        + bytes(extra_fmt_bytes)
        + encoded[20 + fmt_bytes :]
    )
    reads_on_event_loop: list[bool] = []
    soundfile_duration = speech_to_text.soundfile_duration

    def recording_soundfile_duration(audio_bytes: bytes) -> float:
        reads_on_event_loop.append(is_on_event_loop())
        return soundfile_duration(audio_bytes)

    monkeypatch.setattr(
        speech_to_text, "soundfile_duration", recording_soundfile_duration
    )
    chunking = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    ).resolved_audio_chunking
    encoded_duration_s = asyncio.run(probe_upload_duration_s(encoded, chunking))
    assert asyncio.run(probe_upload_duration_s(upload, chunking)) == encoded_duration_s
    assert reads_on_event_loop == [True, False]


def test_device_resampled_clips_get_the_extractor_features_with_its_dither(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With device mel features and resampling, the encoder service's features for a 24 kHz clip
    are the extractor's on the host-resampled clip: the build thread draws the dither for the
    resampled length and the service adds it after resampling (the silent half is all dither).
    """
    source_rate = 24000
    waveform = np.concatenate(
        [0.1 * np.sin(np.linspace(0, 3000, source_rate)), np.zeros(source_rate // 2)]
    )
    buffer = io.BytesIO()
    soundfile.write(buffer, waveform.astype(np.float32), source_rate, format="WAV")
    payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs={"audio_bytes": buffer.getvalue()}, params={}),
        data={},
    )
    host_item = adapters()[0](payload).req.multimodal_inputs.mm_items[0]
    device_data = adapters(device_mel_features=True, device_resample=True)[0](payload)
    device_item = device_data.req.multimodal_inputs.mm_items[0]
    assert device_item.feature.shape[1] == source_rate * 3 // 2
    assert device_item.model_specific_data["audio_sample_rate"] == source_rate
    assert device_item.model_specific_data["audio_dither"].shape[0] == (
        SAMPLE_RATE * 3 // 2
    )
    model = tiny_audio_model()
    model.mel_frontend = CohereAsrV2MelFrontend(
        CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5),
        torch.device("cpu"),
    )
    model.resampler = CohereAsrV2Resampler(torch.device("cpu"), SAMPLE_RATE)
    monkeypatch.setattr(model, "encode_audio", lambda mel_features: mel_features)
    service = CohereAsrV2PreLMEncoderService(
        model, max_batch_size=1, max_batch_wait_ms=0.0
    )
    try:
        features = service.submit(device_item).result(timeout=60.0)
    finally:
        service.close()
    # The float64 resampling differs from the host's float32 one by about 2e-8, which the
    # all-dither half turns into feature differences of about 1.4e-4.
    torch.testing.assert_close(
        features, torch.as_tensor(host_item.feature).squeeze(0), rtol=0, atol=2e-4
    )
    assert "audio_dither" not in device_item.model_specific_data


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


def speech_like_clip(seconds: float, seed: int) -> torch.Tensor:
    """Noise bursts with silent gaps, so the log-mel holds both speech-like and floor values."""
    generator = torch.Generator().manual_seed(seed)
    samples = int(SAMPLE_RATE * seconds)
    envelope = (torch.arange(samples) // (SAMPLE_RATE // 4)) % 3 != 2
    return 0.1 * torch.randn(samples, generator=generator) * envelope


def test_device_mel_features_of_a_clip_do_not_depend_on_its_batch() -> None:
    """A clip's device features are bitwise the same alone and padded next to a 30 s clip.

    The batch's padded length changes the rounding of the mel matmul and the
    normalization sums in float32; the extractor's own per-clip features stay
    within its float32 rounding of these.
    """
    extractor = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)
    frontend = CohereAsrV2MelFrontend(extractor, torch.device("cpu"))
    long_clip = dithered_waveform(extractor, speech_like_clip(30.0, seed=0))
    for seed, seconds in enumerate((1.3, 4.0, 7.7), start=1):
        clip = speech_like_clip(seconds, seed)
        dithered = dithered_waveform(extractor, clip)
        alone = frontend([dithered])[0]
        assert torch.equal(alone, frontend([dithered, long_clip])[0])
        assert torch.equal(alone, frontend([long_clip, dithered])[1])
        extracted = extractor(
            clip.numpy(),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
        )
        mel_frames = int(extracted["attention_mask"].sum())
        torch.testing.assert_close(
            alone, extracted["input_features"][0, :mel_frames], rtol=0, atol=2e-4
        )


@pytest.mark.parametrize(
    ("seconds", "batch_bucket", "spare_mel_buckets"),
    [
        ((4.0,), 1, 0),
        ((1.3, 7.7, 4.0), 4, 0),
        ((1.3, 4.0, 7.7), 4, 1),
        ((30.0, 1.3), 2, 0),
    ],
    ids=["one_clip", "padding_row", "larger_bucket", "long_clip"],
)
def test_encoder_input_from_a_stale_waveform_buffer_matches_zero_padded_features(
    seconds: tuple[float, ...], batch_bucket: int, spare_mel_buckets: int
) -> None:
    """The encoder graph's log-mel input equals the zero-padded bfloat16 features the encoder took before, bit for bit.

    It reads a buffer whose samples past each clip and padding rows hold an earlier batch's values, NaN included; -0.0 in place of a padded +0.0 fails too. The eager fallback's bucket-width padding keeps every clip's features as well.
    """
    extractor = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)
    frontend = CohereAsrV2MelFrontend(extractor, torch.device("cpu"))
    clips = [
        dithered_waveform(extractor, speech_like_clip(clip_seconds, seed))
        for seed, clip_seconds in enumerate(seconds, start=1)
    ]
    frame_counts = [mel_frame_count(extractor, clip.shape[0]) for clip in clips]
    mel_bucket = (
        -(-max(frame_counts) // MEL_FRAME_BUCKET) + spare_mel_buckets
    ) * MEL_FRAME_BUCKET
    waveform_samples = frontend.waveform_samples(mel_bucket)
    features = frontend(clips)
    padded = frontend(clips, pad_to_samples=waveform_samples)
    for clip_features, padded_features in zip(features, padded):
        assert torch.equal(padded_features, clip_features)
    expected = torch.zeros(
        batch_bucket, mel_bucket, extractor.feature_size, dtype=torch.bfloat16
    )
    expected[: len(clips), : max(frame_counts)] = pad_sequence(
        [clip_features.to(torch.bfloat16) for clip_features in features],
        batch_first=True,
    )

    generator = torch.Generator().manual_seed(0)
    buffer = 100 * torch.randn(8, waveform_samples + 7, generator=generator)
    buffer[0, clips[0].shape[0] + 3] = float("nan")
    buffer[batch_bucket - 1, 5] = float("nan")
    padding_rows = batch_bucket - len(clips)
    for row, clip in enumerate(clips):
        buffer[row, : clip.shape[0]] = clip
    lengths = torch.tensor(
        [
            [clip.shape[0] for clip in clips] + [0] * padding_rows,
            frame_counts + [2] * padding_rows,
            frame_counts + [0] * padding_rows,
        ]
    )
    encoder_input = frontend.encoder_input(
        buffer[:batch_bucket, :waveform_samples],
        lengths[0],
        lengths[1],
        lengths[2],
        mel_bucket,
        torch.bfloat16,
    )
    assert encoder_input.is_contiguous()
    assert torch.equal(encoder_input.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "source_rate", [8000, 11025, 22050, 24000, 44100, 47952, 48000, 96000, 192000]
)
def test_resample_kernel_elements_match_the_host_kernel(source_rate: int) -> None:
    kernel, _ = resample_kernel(
        source_rate,
        SAMPLE_RATE,
        math.gcd(source_rate, SAMPLE_RATE),
        (),
        torch.device("cpu"),
        torch.float32,
    )
    assert resample.resample_kernel_elements(source_rate, SAMPLE_RATE) == kernel.numel()
    assert resample.fits_device_resample(source_rate, SAMPLE_RATE) == (
        kernel.numel() <= resample.MAX_DEVICE_KERNEL_ELEMENTS
        and source_rate <= resample.MAX_DEVICE_SOURCE_SAMPLE_RATE
    )


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_resampled_length_is_the_host_resampling_length_under_the_default_dtype(
    default_dtype: torch.dtype,
) -> None:
    """torchaudio rounds the length ratio to the default dtype: 361,507 samples at 44.1 kHz are 131,159.002 at 16 kHz, which float32 rounds down to 131,159 and float64 keeps above it."""
    num_samples = 361_507
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        resampled = cached_resample(
            torch.zeros(num_samples, dtype=torch.float32), 44100, SAMPLE_RATE, None
        )
        length = resample.resampled_length(num_samples, 44100, SAMPLE_RATE)
    finally:
        torch.set_default_dtype(previous_dtype)
    assert length == resampled.shape[-1]
    assert length == (131_159 if default_dtype == torch.float32 else 131_160)


def test_rates_whose_kernel_does_not_fit_the_device_are_resampled_by_the_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Such a clip reaches the encoder at 16 kHz, resampled as the host loader resamples it
    and dithered like a 16 kHz clip, so the encoder's thread never resamples on the host;
    other rates keep their own and carry their dither separately."""
    source_rate = 24000
    buffer = io.BytesIO()
    waveform = 0.1 * np.sin(np.linspace(0, 3000, source_rate * 3 // 2))
    soundfile.write(buffer, waveform.astype(np.float32), source_rate, format="WAV")
    payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs={"audio_bytes": buffer.getvalue()}, params={}),
        data={},
    )
    request_builder, _ = adapters(device_mel_features=True, device_resample=True)
    item = request_builder(payload).req.multimodal_inputs.mm_items[0]
    assert item.model_specific_data["audio_sample_rate"] == source_rate
    assert item.feature.shape[1] == source_rate * 3 // 2
    assert "audio_dither" in item.model_specific_data

    monkeypatch.setattr(resample, "MAX_DEVICE_KERNEL_ELEMENTS", 0)
    item = request_builder(payload).req.multimodal_inputs.mm_items[0]
    assert item.model_specific_data["audio_sample_rate"] == SAMPLE_RATE
    assert "audio_dither" not in item.model_specific_data
    host_loaded = load_audio(buffer.getvalue(), target_sample_rate=SAMPLE_RATE)
    extractor = CohereAsrFeatureExtractor(max_audio_clip_s=35, overlap_chunk_second=5)
    assert torch.equal(item.feature[0], dithered_waveform(extractor, host_loaded))
    host_item = adapters()[0](payload).req.multimodal_inputs.mm_items[0]
    assert item.model_specific_data["num_audio_tokens"] == (
        host_item.model_specific_data["num_audio_tokens"]
    )


def rated_wav_bytes(
    seconds: float, sample_rate: int, *, channels: int = 1, subtype: str = "FLOAT"
) -> bytes:
    """A tone clip at sample_rate, with each channel at its own frequency."""
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    waveform = np.stack(
        [
            0.1 * np.sin(2 * np.pi * (220 + 110 * channel) * time)
            for channel in range(channels)
        ],
        axis=-1,
    )
    buffer = io.BytesIO()
    soundfile.write(
        buffer, waveform.astype(np.float32), sample_rate, format="WAV", subtype=subtype
    )
    return buffer.getvalue()


def bytes_payload(audio_bytes: bytes) -> StagePayload:
    return StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs={"audio_bytes": audio_bytes}, params={}),
        data={},
    )


@pytest.mark.parametrize("source_rate", [16000, 24000, 44100])
def test_device_flags_change_only_what_the_audio_item_carries(source_rate: int) -> None:
    """Without device flags the item holds the host log-mel features and only the keys it always had.

    With them it holds the waveform and its rate instead; tokens, durations and the
    item's other data stay the host build's.
    """
    payload = bytes_payload(rated_wav_bytes(2.5, source_rate, subtype="PCM_16"))
    host = adapters()[0](payload)
    host_item = host.req.multimodal_inputs.mm_items[0]
    assert host_item.feature.dim() == 3
    assert list(host_item.model_specific_data) == [
        "audio_fingerprint",
        "num_audio_tokens",
    ]
    for flags, waveform_rate in (
        ({"device_mel_features": True}, SAMPLE_RATE),
        ({"device_mel_features": True, "device_resample": True}, source_rate),
    ):
        device = adapters(**flags)[0](payload)
        item = device.req.multimodal_inputs.mm_items[0]
        assert item.feature.dim() == 2
        assert item.model_specific_data["audio_sample_rate"] == waveform_rate
        assert item.model_specific_data["num_audio_tokens"] == (
            host_item.model_specific_data["num_audio_tokens"]
        )
        assert device.input_ids.tolist() == host.input_ids.tolist()
        assert device.audio_duration_s == host.audio_duration_s
        if waveform_rate == SAMPLE_RATE:
            assert item.model_specific_data["audio_fingerprint"] == (
                host_item.model_specific_data["audio_fingerprint"]
            )
        else:
            assert item.model_specific_data["audio_fingerprint"] != (
                host_item.model_specific_data["audio_fingerprint"]
            )


@pytest.mark.parametrize(
    ("source_rate", "item_sample_rate"),
    [(44100, 44100), (48000, 48000), (96000, SAMPLE_RATE), (192000, SAMPLE_RATE)],
)
def test_rates_above_48_khz_are_resampled_by_the_builder(
    source_rate: int, item_sample_rate: int
) -> None:
    """A 96 or 192 kHz upload reached the encoder at its own rate, so its pinned host buffer and device copy grew with whatever rate the file declared; it must arrive as the host loader's 16 kHz clip with the extractor's dither, while 44.1 and 48 kHz uploads keep their rate."""
    audio_bytes = rated_wav_bytes(1.5, source_rate)
    request_builder, _ = adapters(device_mel_features=True, device_resample=True)
    item = request_builder(bytes_payload(audio_bytes)).req.multimodal_inputs.mm_items[0]
    assert item.model_specific_data["audio_sample_rate"] == item_sample_rate
    if item_sample_rate == SAMPLE_RATE:
        host_loaded = load_audio(audio_bytes, target_sample_rate=SAMPLE_RATE)
        extractor = CohereAsrFeatureExtractor(
            max_audio_clip_s=35, overlap_chunk_second=5
        )
        assert torch.equal(item.feature[0], dithered_waveform(extractor, host_loaded))
        assert "audio_dither" not in item.model_specific_data
    else:
        assert item.feature.shape[1] == int(1.5 * source_rate)


@pytest.mark.parametrize(
    "kind",
    [
        "wav",
        "stereo_pcm24_wav",
        "stereo_flac",
        "data_uri",
        "file_url",
        "path",
        "bytearray",
        "memoryview",
    ],
)
def test_source_rate_audio_is_what_load_audio_decodes_before_it_resamples(
    kind: str, tmp_path: Path
) -> None:
    """load_audio at a source's own rate does not resample, so it must return the same samples."""
    if kind == "stereo_flac":
        source_rate = 22050
        time = np.arange(source_rate) / source_rate
        buffer = io.BytesIO()
        soundfile.write(
            buffer,
            np.stack([0.1 * np.sin(2 * np.pi * 220 * time), 0.05 * np.cos(time)], -1),
            source_rate,
            format="FLAC",
        )
        source: object = buffer.getvalue()
    elif kind == "stereo_pcm24_wav":
        source_rate = 44100
        source = rated_wav_bytes(1.0, source_rate, channels=2, subtype="PCM_24")
    else:
        source_rate = {"data_uri": 8000, "file_url": 48000, "path": 48000}.get(
            kind, 24000
        )
        source = rated_wav_bytes(1.0, source_rate, subtype="PCM_16")
    if kind == "data_uri":
        source = "data:audio/wav;base64," + base64.b64encode(source).decode()
    elif kind in ("file_url", "path"):
        path = tmp_path / "clip.wav"
        path.write_bytes(source)
        source = path.as_uri() if kind == "file_url" else str(path)
    elif kind == "bytearray":
        source = bytearray(source)
    elif kind == "memoryview":
        source = memoryview(source)
    else:
        pass
    samples, sample_rate = load_audio_at_source_rate(
        source, source_name="Cohere ASR v2"
    )
    assert sample_rate == source_rate
    assert samples.dtype == np.float32 and samples.ndim == 1
    expected = load_audio(
        source, source_name="Cohere ASR v2", target_sample_rate=source_rate
    )
    assert np.array_equal(samples, expected)


def test_source_rate_preparation_keeps_prepare_audios_duration_limit_and_fingerprints() -> (
    None
):
    """16 kHz audio is prepare_audio's own; other rates keep the resampled duration and its limit."""
    native = bytes_payload(rated_wav_bytes(2.0, SAMPLE_RATE))
    kept = prepare_audio_at_source_rate(
        native, source_name="Cohere ASR v2", target_sample_rate=SAMPLE_RATE
    )
    host = prepare_audio(
        native, source_name="Cohere ASR v2", target_sample_rate=SAMPLE_RATE
    )
    assert kept.sample_rate == SAMPLE_RATE
    assert np.array_equal(kept.waveform, host.waveform)
    assert (kept.duration_s, kept.fingerprint) == (host.duration_s, host.fingerprint)

    rated = bytes_payload(rated_wav_bytes(2.0001, 44100))
    kept = prepare_audio_at_source_rate(
        rated, source_name="Cohere ASR v2", target_sample_rate=SAMPLE_RATE
    )
    host = prepare_audio(
        rated, source_name="Cohere ASR v2", target_sample_rate=SAMPLE_RATE
    )
    assert kept.sample_rate == 44100
    assert kept.duration_s == host.duration_s
    assert kept.fingerprint != host.fingerprint

    request_builder, _ = adapters(device_mel_features=True, device_resample=True)
    with pytest.raises(ValueError) as error:
        request_builder(bytes_payload(rated_wav_bytes(30.5, 44100)))
    assert is_bad_request_error(error.value)
