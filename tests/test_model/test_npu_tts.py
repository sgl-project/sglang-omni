# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS Base serving and full English SeedTTS generation on Ascend."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import requests
from pydantic import JsonValue

from benchmarks.dataset.prepare import SEEDTTS_DATASET_ID
from benchmarks.dataset.seedtts import load_seedtts_samples
from benchmarks.metrics.performance import print_speed_summary
from benchmarks.tasks.tts import preload_reference_audio
from benchmarks.tasks.tts_seedtts import (
    TtsSeedttsBenchmarkConfig,
    run_tts_seedtts_benchmark,
)
from sglang_omni.models.qwen3_tts.config import Qwen3TTSPipelineConfig
from tests import utils
from tests.test_model.tts_ci_config import select_tts_ci_preset
from tests.utils.npu_ci import NpuServer, managed_npu_server

pytestmark = [
    pytest.mark.benchmark,
    pytest.mark.accelerator,
    pytest.mark.skipif(
        os.environ.get("OMNI_RUN_NPU_TESTS") != "1",
        reason="Set OMNI_RUN_NPU_TESTS=1 with a reserved NPU and local model",
    ),
]

PRESET = select_tts_ci_preset("qwen3-tts")[1].model
TTS_REQUESTS: dict[bool, list[dict[str, JsonValue]]] = {}


@pytest.fixture(scope="module")
def tts_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return Path(
        os.environ.get("OMNI_NPU_TTS_OUTPUT") or tmp_path_factory.mktemp("npu-tts")
    )


@pytest.fixture(scope="module")
def tts_server(tts_output: Path) -> Iterator[NpuServer]:
    TTS_REQUESTS.clear()
    with managed_npu_server("TTS", tts_output) as server:
        yield server


@pytest.mark.parametrize("text", ["Hello from Ascend.", "你好，欢迎测试语音合成。"])
def test_streaming_after_rejection(tts_server: NpuServer, text: str) -> None:
    sample = load_seedtts_samples(SEEDTTS_DATASET_ID, max_samples=1)[0]
    audio = preload_reference_audio([sample])[sample.ref_audio]
    with requests.Session() as session:
        session.trust_env = False
        url = f"{tts_server.base_url}/v1/audio/speech"
        assert session.post(url, json={}, timeout=10).status_code in {400, 422}
        with session.post(
            url,
            json={
                "model": tts_server.model_path,
                "input": text,
                "references": [{"audio_path": audio, "text": sample.ref_text}],
                "stream": True,
                "response_format": "pcm",
            },
            stream=True,
            timeout=(10, 600),
        ) as response:
            response.raise_for_status()
            assert response.headers["x-sample-rate"] == "24000"
            assert response.headers["x-channels"] == "1"
            assert response.headers["x-bit-depth"] == "16"
            pcm = b"".join(response.iter_content(chunk_size=8192))
            assert len(pcm) % 2 == 0 and any(pcm)


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_full_seedtts(tts_server: NpuServer, tts_output: Path, stream: bool) -> None:
    config = TtsSeedttsBenchmarkConfig(
        meta=SEEDTTS_DATASET_ID,
        model=tts_server.model_path,
        base_url=tts_server.base_url,
        server_config=os.environ["OMNI_NPU_TTS_CONFIG"],
        ref_format=PRESET.ref_format,
        voice_clone=PRESET.voice_clone,
        inline_ref_audio=True,
        token_count=PRESET.token_count,
        device="npu:0",
        stream=stream,
        output_dir=str(tts_output / ("en-stream" if stream else "en")),
        warmup=1,
        **Qwen3TTSPipelineConfig.generation_admission_defaults(),
    )
    results = asyncio.run(run_tts_seedtts_benchmark(config, save_audio=False))
    summary, rows = results["summary"], results["per_request"]
    print_speed_summary(summary, config.model, config.concurrency)
    assert summary["completed_requests"] == len(rows) == 1088
    utils.assert_summary_metrics(summary, check_tokens=not stream)
    utils.assert_per_request_fields(rows, check_tokens=not stream)
    TTS_REQUESTS[stream] = rows
    if len(TTS_REQUESTS) == 2:
        utils.assert_streaming_consistency(
            TTS_REQUESTS[False], TTS_REQUESTS[True], expected_stream_count=len(rows)
        )
    else:
        pass
