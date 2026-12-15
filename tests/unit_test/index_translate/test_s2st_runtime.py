# SPDX-License-Identifier: Apache-2.0
"""S2ST runtime input-policy and size-limit checks."""

from __future__ import annotations

import base64

import httpx
import pytest

from sglang_omni.models.index_translate.s2st import runtime as runtime_module
from sglang_omni.models.index_translate.s2st.runtime import (
    audio_path_for_pipeline,
    optional_int,
    stage_params,
)
from sglang_omni.preprocessing import resource_connector, transcription
from sglang_omni.preprocessing.resource_connector import (
    MultiModalResourceConnector,
    ResourceHTTPConnection,
)
from sglang_omni.proto import OmniRequest, StagePayload


def audio_payload(source: object) -> StagePayload:
    return StagePayload(
        request_id="s2st-request",
        request=OmniRequest(inputs={"audio_path": source}, params={}),
        data=None,
    )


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


def test_s2st_url_download_is_size_limited_and_follows_domain_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_media_policy(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "blocked.example":
            return httpx.Response(200, content=b"blocked", request=request)
        else:
            return httpx.Response(200, content=b"x" * 128, request=request)

    connector = connector_with_handler(
        handler,
        allowed_media_domains=["allowed.example"],
    )
    monkeypatch.setattr(
        transcription,
        "get_global_resource_connector",
        lambda: connector,
    )
    monkeypatch.setattr(
        runtime_module,
        "get_global_resource_connector",
        lambda: connector,
    )
    with pytest.raises(ValueError, match="Media URL response exceeds 32 bytes"):
        audio_path_for_pipeline(
            audio_payload("https://allowed.example/audio.wav"),
            max_bytes=32,
        )
    with pytest.raises(ValueError, match="Domain blocked.example is not allowed"):
        audio_path_for_pipeline(
            audio_payload("https://blocked.example/audio.wav"),
            max_bytes=32,
        )


def test_s2st_data_uri_uses_the_configured_size_limit() -> None:
    data = base64.b64encode(b"RIFF" + b"x" * 64).decode("ascii")
    with pytest.raises(ValueError, match="exceeds 32 bytes"):
        audio_path_for_pipeline(
            audio_payload(f"data:audio/wav;base64,{data}"),
            max_bytes=32,
        )


def test_s2st_local_path_follows_local_media_policy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_media_policy(monkeypatch)
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    inside = allowed / "input.wav"
    outside = tmp_path / "outside.wav"
    inside.write_bytes(b"RIFF")
    outside.write_bytes(b"RIFF")
    connector = MultiModalResourceConnector(allowed_local_media_path=allowed)
    monkeypatch.setattr(
        transcription,
        "get_global_resource_connector",
        lambda: connector,
    )
    monkeypatch.setattr(
        runtime_module,
        "get_global_resource_connector",
        lambda: connector,
    )
    assert audio_path_for_pipeline(audio_payload(str(inside)), max_bytes=32)[0] == str(
        inside
    )
    with pytest.raises(ValueError, match="not within allowed directory"):
        audio_path_for_pipeline(audio_payload(str(outside)), max_bytes=32)


def test_s2st_stage_params_and_optional_int_validation() -> None:
    payload = StagePayload(
        request_id="params-request",
        request=OmniRequest(
            inputs=None,
            params={"stage_params": {"s2st": {"target_language": "en"}}},
        ),
        data=None,
    )
    assert stage_params(payload)["target_language"] == "en"
    assert optional_int({"max_tokens": "12"}, "max_tokens") == 12
    with pytest.raises(ValueError, match="must be an integer"):
        optional_int({"max_tokens": True}, "max_tokens")
