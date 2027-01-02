# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image
from sglang.srt.sampling.sampling_params import (
    MAX_STOP_COUNT,
    MAX_STOP_REGEX_COUNT,
    MAX_STOP_REGEX_LEN,
    SamplingParams,
)

from sglang_omni.client.types import ClientError
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.preprocessing.image import ensure_image_list_async
from sglang_omni.preprocessing.resource_connector import (
    MultiModalResourceConnector,
    media_http_error,
)
from sglang_omni.proto import SubmitMessage
from sglang_omni.serve.openai_errors import (
    generation_error_status_code,
    is_bad_request_error,
)
from tests.unit_test.fixtures.pipeline_fakes import (
    RecordingCoordinatorControlPlane,
    make_stage_payload,
)
from tests.unit_test.pipeline.helpers import make_stage


def normalize_error(**kwargs) -> ValueError:
    with pytest.raises(ValueError) as raised:
        SamplingParams(**kwargs).normalize(None)
    return raised.value


def test_too_many_stop_strings_is_a_bad_request() -> None:
    error = normalize_error(stop=["."] * (MAX_STOP_COUNT + 1))

    assert is_bad_request_error(error)


def test_too_many_stop_regexes_is_a_bad_request() -> None:
    error = normalize_error(stop_regex=[r"\."] * (MAX_STOP_REGEX_COUNT + 1))

    assert is_bad_request_error(error)


def test_an_oversized_stop_regex_is_a_bad_request() -> None:
    error = normalize_error(stop_regex=["a" * (MAX_STOP_REGEX_LEN + 1)])

    assert is_bad_request_error(error)


def test_cfg_capacity_rejection_is_a_bad_request() -> None:
    error = RuntimeError(
        "CFG request group requires 3 running requests, but max_running_requests=2"
    )

    assert generation_error_status_code(error) == 400


def test_request_id_conflicts_are_bad_requests() -> None:
    async def conflict_messages() -> list[str]:
        coordinator = Coordinator(
            "inproc://complete", "inproc://abort", entry_stage="preprocess"
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")
        await coordinator.submit_request("req-live", "hello")
        with pytest.raises(ValueError) as duplicate:
            await coordinator.submit_request("req-live", "hello")

        stage = make_stage(name="preprocess")
        stage.record_aborted_request_id("req-retired")
        await stage.on_submit(
            SubmitMessage(
                request_id="req-retired",
                data=make_stage_payload(request_id="req-retired"),
            )
        )
        (retired,) = stage.control_plane.completions
        return [str(duplicate.value), retired.error]

    for message in asyncio.run(conflict_messages()):
        assert is_bad_request_error(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    [
        "voxcpm2 ref_text requires reference audio",
        "voxcpm accepts at most one reference audio",
        "ref_continuation requires VoxCPM2, reference audio and ref_text",
        "VoxCPM min_len must be >= 0 and below max_new_tokens",
        "VoxCPM inference_timesteps plus one must fit in int64",
        "VoxCPM temperature must be non-negative and finite in FP32",
        "VoxCPM cfg_value must be non-negative and finite in FP32",
        "VoxCPM prompt is too long: 129 > 128",
        "VoxCPM prompt plus max_new_tokens exceeds model context: 100 + 50 > 128",
    ],
)
def test_voxcpm_request_errors_return_400(message: str) -> None:
    """Invalid VoxCPM speech parameters surfaced as internal server errors."""
    assert generation_error_status_code(RuntimeError(message)) == 400


def test_an_unrelated_failure_stays_internal() -> None:
    for message in (
        "CUDA out of memory",
        "AuK generated latent contains NaN/Inf",
        "internal cache size is a server-level setting",
        "index out of range in self",
        "decoder said Media URL returned HTTP 404: internal",
        "Qwen3-TTS CustomVoice requires a checkpoint with configured spk_id",
        "Invalid request: session id s1 does not exist",
    ):
        assert not is_bad_request_error(RuntimeError(message))


@pytest.mark.parametrize(("status_code", "expected_status"), [(404, 400), (500, 500)])
def test_only_a_missing_media_url_is_a_bad_request(
    status_code: int, expected_status: int
) -> None:
    url = "https://example.com/media.mp4"
    response = httpx.Response(status_code, request=httpx.Request("GET", url))
    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    error = media_http_error(raised.value, url)

    assert generation_error_status_code(error) == expected_status


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (32, 32), (200, 10, 10)).save(buffer, "PNG")
    return buffer.getvalue()


def image_load_status_codes(image_reference: str) -> tuple[int, int]:
    """Status codes for a failed image load, raised directly and after the client round trip."""
    load = ensure_image_list_async(
        [image_reference], media_connector=MultiModalResourceConnector()
    )
    with pytest.raises(ValueError) as raised:
        asyncio.run(load)
    return (
        generation_error_status_code(raised.value),
        generation_error_status_code(ClientError(str(raised.value))),
    )


@pytest.mark.parametrize(
    "image_url",
    [
        pytest.param("data:image/png;base64,abc", id="bad-base64"),
        pytest.param("data:image/png,hello", id="not-base64-encoded"),
        pytest.param("data:image/png;base64", id="no-comma"),
        pytest.param(
            "data:image/png;base64," + base64.b64encode(b"hello world").decode(),
            id="not-an-image",
        ),
        pytest.param(
            "data:image/png;base64," + base64.b64encode(png_bytes()[:-40]).decode(),
            id="truncated-png",
        ),
    ],
)
def test_unreadable_image_data_urls_are_bad_requests(image_url: str) -> None:
    """A data URL image the server cannot decode answered 500 instead of 400."""
    assert image_load_status_codes(image_url) == (400, 400)


@pytest.mark.parametrize(
    "file_payload",
    [
        pytest.param(None, id="missing"),
        pytest.param(b"hello world", id="not-an-image"),
        pytest.param(png_bytes()[:-40], id="truncated-png"),
    ],
)
def test_unreadable_local_images_are_bad_requests(
    tmp_path: Path, file_payload: bytes | None
) -> None:
    """A local image path the server cannot decode answered 500 instead of 400."""
    image_path = tmp_path / "image.png"
    if file_payload is not None:
        image_path.write_bytes(file_payload)
    else:
        pass

    assert image_load_status_codes(str(image_path)) == (400, 400)
