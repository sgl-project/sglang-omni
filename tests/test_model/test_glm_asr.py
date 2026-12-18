# SPDX-License-Identifier: Apache-2.0
"""Run file transcription against a local GLM-ASR-Nano-2512 checkpoint."""

import os
from pathlib import Path

import httpx
import pytest
import torch

from benchmarks.benchmarker.utils import REPO_ROOT, managed_omni_server, parse_sse_event
from sglang_omni.utils.connection import find_available_port


@pytest.mark.accelerator
def test_glm_asr_upload_and_stream(tmp_path: Path) -> None:
    """A rejected prompt must leave the server able to transcribe and stream."""
    checkpoint = os.environ.get("GLM_ASR_PATH")
    if not checkpoint or not torch.cuda.is_available():
        pytest.skip("Requires CUDA and GLM_ASR_PATH pointing to GLM-ASR-Nano-2512")
    else:
        pass

    audio = (
        REPO_ROOT
        / "benchmarks/duplex/assets/minicpmo_baseline_clips/capital_question.wav"
    )
    files = {"file": (audio.name, audio.read_bytes(), "audio/wav")}
    host = "127.0.0.1"
    port = find_available_port(host)
    url = f"http://{host}:{port}/v1/audio/transcriptions"
    with (
        managed_omni_server(
            model_path=checkpoint,
            port=port,
            host=host,
            log_file=tmp_path / "glm-asr.log",
            wait_for_gpu_release=False,
        ),
        httpx.Client(trust_env=False, timeout=120) as client,
    ):
        invalid = client.post(url, files=files, data={"prompt": "<|pad|>"})
        assert invalid.status_code == 400
        response = client.post(
            url, files=files, data={"response_format": "verbose_json", "language": "zh"}
        )
        response.raise_for_status()
        result = response.json()
        assert "capital of australia" in result["text"].casefold()
        assert result.get("language") is None

        streamed = client.post(url, files=files, data={"stream": "true"})
        streamed.raise_for_status()
        events = [
            event for line in streamed.iter_lines() if (event := parse_sse_event(line))
        ]
        assert "".join(event.get("delta", "") for event in events) == result["text"]
        assert events[-1]["text"] == result["text"]
