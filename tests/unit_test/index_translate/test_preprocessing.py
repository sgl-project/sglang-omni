# SPDX-License-Identifier: Apache-2.0
"""CPU preprocessing tests for official image and audio input conventions."""

from __future__ import annotations

import base64
from io import BytesIO

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.index_translate.omni.components import (
    preprocessor as preprocessor_module,
)
from sglang_omni.models.index_translate.omni.components.preprocessor import (
    IndexOmniPreprocessor,
    load_image_source,
)
from sglang_omni.models.index_translate.omni.prompts import (
    AUDIO_PAD,
    SAMPLE_RATE,
    build_feature_extractor,
)
from sglang_omni.preprocessing import resource_connector
from sglang_omni.preprocessing.resource_connector import (
    MediaPolicyError,
    MultiModalResourceConnector,
    ResourceHTTPConnection,
)
from sglang_omni.preprocessing.transcription import PreparedAudio
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.utils.audio import audio_fingerprint


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (4, 4), color=(1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def connector_with_handler(
    handler: object,
    **kwargs: object,
) -> MultiModalResourceConnector:
    connection = ResourceHTTPConnection()
    connection.client = httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    return MultiModalResourceConnector(connection=connection, **kwargs)


def clear_media_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(resource_connector.ALLOWED_LOCAL_MEDIA_PATH_ENV, "")
    monkeypatch.setenv(resource_connector.ALLOWED_MEDIA_DOMAINS_ENV, "")


def test_image_processor_keeps_original_resolution() -> None:
    image = Image.new("RGB", (37, 29), color=(12, 34, 56))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                },
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    preprocessor = IndexOmniPreprocessor.__new__(IndexOmniPreprocessor)
    processed = preprocessor.processor_messages(messages)
    image_part = processed[0]["content"][0]
    assert isinstance(image_part, dict)
    loaded = image_part["image"]
    assert isinstance(loaded, Image.Image)
    assert loaded.size == (37, 29)


def test_image_loader_follows_local_media_policy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_media_policy(monkeypatch)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    inside = allowed / "inside.png"
    outside = tmp_path / "outside.png"
    inside.write_bytes(png_bytes())
    outside.write_bytes(png_bytes())
    connector = MultiModalResourceConnector(allowed_local_media_path=allowed)
    monkeypatch.setattr(
        preprocessor_module,
        "get_global_resource_connector",
        lambda: connector,
    )
    assert load_image_source(str(inside)).size == (4, 4)
    for source in (str(outside), outside.as_uri()):
        with pytest.raises(ValueError, match="not within allowed directory"):
            load_image_source(source)


def test_image_loader_enforces_domain_policy_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_media_policy(monkeypatch)
    content = png_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "allowed.example" and request.url.path == "/redirect":
            return httpx.Response(
                302,
                headers={"location": "https://blocked.example/image.png"},
                request=request,
            )
        else:
            return httpx.Response(
                200,
                content=content,
                headers={"content-type": "image/png"},
                request=request,
            )

    connector = connector_with_handler(
        handler,
        allowed_media_domains=["allowed.example"],
    )
    monkeypatch.setattr(
        preprocessor_module,
        "get_global_resource_connector",
        lambda: connector,
    )
    assert load_image_source("https://allowed.example/image.png").size == (4, 4)
    with pytest.raises(MediaPolicyError, match="Domain blocked.example is not allowed"):
        load_image_source("https://blocked.example/image.png")
    with pytest.raises(MediaPolicyError, match="Domain blocked.example is not allowed"):
        load_image_source("https://allowed.example/redirect")


def test_image_loader_applies_timeout_and_size_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_media_policy(monkeypatch)
    content = png_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        else:
            return httpx.Response(200, content=content, request=request)

    connector = connector_with_handler(
        handler,
        allowed_media_domains=["allowed.example"],
    )
    monkeypatch.setattr(
        preprocessor_module,
        "get_global_resource_connector",
        lambda: connector,
    )
    with pytest.raises(ValueError, match="Timed out loading media URL"):
        load_image_source("https://allowed.example/timeout")
    with pytest.raises(ValueError, match="Media URL response exceeds"):
        load_image_source("https://allowed.example/image.png", max_bytes=16)


class AudioPadTokenizer:
    audio_pad_id = 3

    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        del add_special_tokens
        return [2] + [self.audio_pad_id] * text.count(AUDIO_PAD) + [4]


def test_audio_features_use_official_padding(monkeypatch) -> None:
    waveform = np.random.default_rng(7).standard_normal(8000).astype(np.float32)
    prepared = PreparedAudio(
        waveform=waveform,
        sample_rate=SAMPLE_RATE,
        duration_s=0.5,
        fingerprint=audio_fingerprint(waveform),
    )

    def fake_prepare_audio(
        payload: StagePayload,
        *,
        source_name: str,
        target_sample_rate: int,
        max_duration_s: float | None,
    ) -> PreparedAudio:
        del payload, source_name, target_sample_rate, max_duration_s
        return prepared

    monkeypatch.setattr(
        preprocessor_module,
        "prepare_audio",
        fake_prepare_audio,
    )
    preprocessor = IndexOmniPreprocessor.__new__(IndexOmniPreprocessor)
    preprocessor.feature_extractor = build_feature_extractor()
    preprocessor.tokenizer = AudioPadTokenizer()
    preprocessor.audio_pad_id = preprocessor.tokenizer.audio_pad_id
    preprocessor.max_audio_seconds = 120.0
    preprocessor.max_new_tokens = 64
    preprocessor.max_seq_len = 4096
    params = {
        "prompt": "<audio>\nTranscribe the speech.",
        "language": "en",
    }
    payload = StagePayload(
        request_id="audio-preprocess",
        request=OmniRequest(inputs={"audio_path": "unused"}, params=params),
        data=None,
    )
    state = preprocessor.build_audio_state(payload, params)

    extractor = build_feature_extractor()
    extracted = extractor(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        return_attention_mask=True,
    )
    frames = int(extracted.attention_mask.sum().item())
    expected_features = extracted.input_features[0, :, :frames]
    audio_inputs = state.encoder_inputs["audio_encoder"]
    assert torch.equal(audio_inputs["input_features"], expected_features)
    assert int(audio_inputs["audio_feature_lengths"][0]) == frames
