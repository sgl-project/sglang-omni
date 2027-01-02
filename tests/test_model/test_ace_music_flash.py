"""End-to-end ACE Music checks against a local BF16 checkpoint."""

import io
import os
import sys
from pathlib import Path
from subprocess import TimeoutExpired

import httpx
import numpy as np
import pytest
import soundfile as sf

from sglang_omni.utils import find_available_port
from tests.utils import server_log_file, start_server_from_cmd, stop_server


def local_model_path() -> str:
    path = os.environ.get("ACE_MUSIC_MODEL_PATH")
    if path is None:
        pytest.skip("set ACE_MUSIC_MODEL_PATH to a local ACE-Music-V1-Flash copy")
    else:
        assert Path(path).is_dir()
        return path


def generate_audio(
    port: int, *, duration: int, use_abc: bool
) -> tuple[np.ndarray, int]:
    response = httpx.post(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        json={
            "model": "ace-music-v1-flash",
            "input": "[Verse]\nMorning finds the road\nThe river carries light",
            "instructions": "Acoustic folk pop, guitar, steady drums, clear lead vocal",
            "response_format": "wav",
            "seed": 7,
            "stage_params": {
                "ace_music_ar": {
                    "duration_seconds": duration,
                    "use_abc": use_abc,
                }
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    audio, sample_rate = sf.read(
        io.BytesIO(response.content), dtype="float32", always_2d=True
    )
    return audio, sample_rate


@pytest.mark.accelerator
def test_speech_route_generates_music_with_and_without_abc(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    port = find_available_port()
    command = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        local_model_path(),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    process = start_server_from_cmd(
        command,
        server_log_file(tmp_path_factory, "ace_music_flash"),
        port,
        env={
            "PATH": os.pathsep.join(
                [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
            )
        },
    )
    try:
        music, music_rate = generate_audio(port, duration=12, use_abc=False)
        abc, abc_rate = generate_audio(port, duration=2, use_abc=True)
    finally:
        # Let the launcher shut down its workers before signaling the process group.
        process.terminate()
        try:
            process.wait(timeout=30)
        except TimeoutExpired:
            stop_server(process)

    for audio, sample_rate, duration_limit in (
        (music, music_rate, 12),
        (abc, abc_rate, 2),
    ):
        assert sample_rate == 48_000
        assert audio.shape[1] == 2
        assert sample_rate < audio.shape[0] <= (duration_limit + 1) * sample_rate
        assert np.isfinite(audio).all()
        assert float(np.sqrt(np.mean(audio**2))) > 1e-5
