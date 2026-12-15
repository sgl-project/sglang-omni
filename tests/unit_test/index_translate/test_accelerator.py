# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-checkpoint accelerator smoke tests for Index-Translate.

Set INDEX_ECHO_TEST_MODEL and INDEX_ECHO_TEST_AUDIO for the Index-Echo
speech-to-text checkpoint and a Chinese speech sample, INDEX_OMNI_TEST_MODEL
for the Index-Translate-Omni checkpoint, and INDEX_S2ST_TEST_MODEL for the
Index-Echo-S2ST checkpoint. Optional INDEX_*_TEST_CONFIG variables select a
non-default example config.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from sglang_omni.utils import find_available_port
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.utils import REPO_ROOT, server_log_file, start_server_from_cmd, stop_server

pytestmark = pytest.mark.accelerator

REQUEST_TIMEOUT_S = 600.0


def env_model_path(env_name: str) -> Path:
    value = os.environ.get(env_name)
    if not value:
        pytest.skip(f"set {env_name} to a local Index-Translate checkpoint")
    else:
        path = Path(value)
        if not path.is_dir():
            pytest.fail(f"{env_name} does not name a directory: {path}")
        else:
            return path


def env_config_path(env_name: str, default: str) -> Path:
    value = os.environ.get(env_name, default)
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    else:
        pass
    if not path.is_file():
        pytest.fail(f"{env_name} does not name a config: {path}")
    else:
        return path


def start_index_server(
    tmp_path_factory: pytest.TempPathFactory,
    name: str,
    model_path: Path,
    config_path: Path,
) -> tuple[subprocess.Popen, int]:
    port = find_available_port()
    process = start_server_from_cmd(
        [
            sys.executable,
            "-m",
            "sglang_omni.cli",
            "serve",
            "--config",
            str(config_path),
            "--model-path",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        server_log_file(tmp_path_factory, name),
        port,
        env={
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}"
            f"{os.environ.get('PATH', '')}",
        },
    )
    return process, port


def post_json(
    port: int,
    path: str,
    payload: dict[str, object],
) -> dict[str, object]:
    with httpx.Client(timeout=REQUEST_TIMEOUT_S, trust_env=False) as client:
        response = client.post(f"http://127.0.0.1:{port}{path}", json=payload)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        pytest.fail(f"expected a JSON object from {path}")
    else:
        return data


def test_echo_s2tt_real_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> None:
    require_cuda()
    model_path = env_model_path("INDEX_ECHO_TEST_MODEL")
    audio_value = os.environ.get("INDEX_ECHO_TEST_AUDIO")
    if not audio_value:
        pytest.skip("set INDEX_ECHO_TEST_AUDIO to a Chinese speech sample")
    else:
        audio_path = Path(audio_value)
    if not audio_path.is_file():
        pytest.fail(f"INDEX_ECHO_TEST_AUDIO does not name a file: {audio_path}")
    else:
        pass
    config_path = env_config_path(
        "INDEX_ECHO_TEST_CONFIG",
        "examples/configs/index_echo_2b.yaml",
    )
    process, port = start_index_server(
        tmp_path_factory,
        "index_echo_accelerator",
        model_path,
        config_path,
    )
    try:
        with audio_path.open("rb") as audio_file:
            with httpx.Client(
                timeout=REQUEST_TIMEOUT_S,
                trust_env=False,
            ) as client:
                response = client.post(
                    f"http://127.0.0.1:{port}/v1/audio/translations",
                    files={"file": (audio_path.name, audio_file, "audio/wav")},
                    data={
                        "language": "zh",
                        "response_format": "json",
                        "max_new_tokens": "256",
                    },
                )
        response.raise_for_status()
        result = response.json()
        assert isinstance(result.get("text"), str)
        assert result["text"].strip()
    finally:
        stop_server(process)


def test_omni_real_checkpoint_text(tmp_path_factory: pytest.TempPathFactory) -> None:
    require_cuda()
    model_path = env_model_path("INDEX_OMNI_TEST_MODEL")
    config_path = env_config_path(
        "INDEX_OMNI_TEST_CONFIG",
        "examples/configs/index_omni_2b_fp8.yaml",
    )
    process, port = start_index_server(
        tmp_path_factory,
        "index_omni_accelerator",
        model_path,
        config_path,
    )
    try:
        result = post_json(
            port,
            "/v1/chat/completions",
            {
                "model": "index-translate-omni",
                "messages": [
                    {
                        "role": "user",
                        "content": "将下面这句话翻译成英文：人工智能正在改变内容创作的方式。",
                    }
                ],
                "max_tokens": 64,
            },
        )
        choices = result.get("choices")
        assert isinstance(choices, list) and choices
        message = choices[0].get("message")
        assert isinstance(message, dict)
        content = message.get("content")
        assert isinstance(content, str)
        assert content.strip()
    finally:
        stop_server(process)


def test_s2st_real_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> None:
    require_cuda()
    model_path = env_model_path("INDEX_S2ST_TEST_MODEL")
    config_path = env_config_path(
        "INDEX_S2ST_TEST_CONFIG",
        "examples/configs/index_s2st_2b.yaml",
    )
    audio_path = REPO_ROOT / "tests" / "data" / "query_to_cars.wav"
    process, port = start_index_server(
        tmp_path_factory,
        "index_s2st_accelerator",
        model_path,
        config_path,
    )
    try:
        result = post_json(
            port,
            "/generate",
            {
                "prompt": str(audio_path),
                "stage_params": {
                    "s2st": {
                        "target_language": "zh",
                        "max_tokens": 256,
                    }
                },
                "return_logprob": False,
            },
        )
        assert isinstance(result.get("text"), str)
        assert result["text"].strip()
        audio = result.get("audio")
        assert isinstance(audio, dict)
        data = audio.get("data")
        assert isinstance(data, str)
        assert data
    finally:
        stop_server(process)
