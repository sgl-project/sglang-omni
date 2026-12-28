# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the Nemotron 3 Sortformer pipeline."""

import io
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

import sglang_omni.platforms as platforms
from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest
from sglang_omni.models.nemotron_diarization import config as config_module
from sglang_omni.models.nemotron_diarization import stages
from sglang_omni.models.nemotron_diarization.backend import PROFILES
from sglang_omni.models.nemotron_diarization.config import (
    NemotronDiarizationPipelineConfig,
)
from sglang_omni.models.nemotron_diarization.model import (
    NemotronDiarizationModel,
    RotaryEmbedding,
    TransformerEncoder,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.step_scheduler import StepScheduler
from sglang_omni.utils import cpu as cpu_utils

SAMPLE_RATE = 16000


def seeded_model() -> NemotronDiarizationModel:
    with torch.device("meta"):
        model = NemotronDiarizationModel(profile=PROFILES["low_latency"])
    model.encoder.layers = model.encoder.layers[:1]
    model.to_empty(device="cpu")
    model.encoder.pos_enc = RotaryEmbedding(sum(PROFILES["low_latency"][:4]))
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.05, generator=generator)
        featurizer = model.preprocessor.featurizer
        featurizer.window.copy_(torch.hann_window(400, periodic=False))
        featurizer.fb.uniform_(generator=generator)
    return model.eval()


def run_request(
    scheduler: StepScheduler, prompt: dict[str, bytes | str], task: str
) -> dict[str, float | list[dict[str, float | str]]]:
    request = Client.build_omni_request(
        GenerateRequest(prompt=prompt, stream=False, metadata={"task": task})
    )
    payload = StagePayload(request_id=task, request=request, data={})
    scheduler.inbox.put(IncomingMessage(task, "new_request", payload))
    result = scheduler.outbox.get(timeout=60)
    if result.type == "error":
        raise result.data
    else:
        return result.data.data["diarization"]


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_cpu_stage_gives_uploads_and_live_audio_the_same_speaker_timeline(
    monkeypatch: pytest.MonkeyPatch, max_concurrency: int
) -> None:
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(device_type="cpu", supports_torchaudio_resample=lambda: True),
    )
    model = seeded_model()
    monkeypatch.setattr(
        stages, "load_diarization_model", lambda model_path, *, device, profile: model
    )
    scheduler = stages.create_diarization_executor(
        "unused",
        gpu_id=0,
        profile="low_latency",
        max_concurrency=max_concurrency,
        max_live_sessions=1,
        max_running_requests=2,
        max_queued_requests=2,
    )
    noise = np.random.default_rng(0).normal(scale=3000, size=3 * SAMPLE_RATE)
    samples = noise.astype(np.int16)
    recording = io.BytesIO()
    sf.write(recording, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")

    thread = threading.Thread(target=scheduler.start)
    thread.start()
    try:
        upload = run_request(
            scheduler, {"audio_bytes": recording.getvalue()}, "diarization"
        )
        live_active: dict[str, set[int]] = {}
        for operation, pcm in [
            ("open", b""),
            *(("append", second.tobytes()) for second in np.split(samples, 3)),
            ("finish", b""),
        ]:
            live = run_request(
                scheduler,
                {"session_id": "live", "operation": operation, "pcm": pcm},
                "diarization_stream",
            )
            for segment in live["segments"]:
                live_active.setdefault(segment["speaker"], set()).update(
                    range(round(segment["start"] * 100), round(segment["end"] * 100))
                )
    finally:
        scheduler.stop()
        thread.join(timeout=5)
    upload_active: dict[str, set[int]] = {}
    for segment in upload["segments"]:
        upload_active.setdefault(segment["speaker"], set()).update(
            range(round(segment["start"] * 100), round(segment["end"] * 100))
        )
    assert upload["duration"] == live["duration"] == 3.0
    assert 0 < sum(len(frames) for frames in upload_active.values()) < 300 * 8
    assert live_active == upload_active


def test_cpu_rotary_matches_complex_rotation() -> None:
    rotary = RotaryEmbedding(16)
    generator = torch.Generator().manual_seed(1)
    query, key = torch.randn(2, 1, 8, 12, 64, generator=generator)
    angles = torch.outer(torch.arange(12.0), 10000 ** (-torch.arange(0, 64, 2) / 64))
    rotation = torch.polar(torch.ones_like(angles), angles)
    for value, actual in zip((query, key), rotary(query, key)):
        rotated = torch.complex(value[..., :32], value[..., 32:]) * rotation
        torch.testing.assert_close(
            actual, torch.cat([rotated.real, rotated.imag], dim=-1), rtol=0, atol=2e-6
        )


@pytest.mark.parametrize("frame_count, valid_length", [(9, 5), (200, 131)])
def test_cpu_encoder_output_ignores_padded_frames(
    frame_count: int, valid_length: int
) -> None:
    encoder: TransformerEncoder = seeded_model().encoder
    generator = torch.Generator().manual_seed(2)
    embeddings = torch.randn(1, frame_count, 512, generator=generator)
    with torch.inference_mode():
        padded = encoder(embeddings, valid_length)[:, :valid_length]
        unpadded = encoder(embeddings[:, :valid_length], valid_length)
    torch.testing.assert_close(padded, unpadded, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "is_cpu, cpu_count, max_concurrency, env_defaults, expected",
    [
        (True, 512, 1, {}, "32"),
        (True, 512, 4, {}, "8"),
        (True, 8, 1, {}, "8"),
        (True, 2, 4, {}, "1"),
        (True, 512, 1, {"OMP_NUM_THREADS": "64"}, "64"),
        (False, 512, 1, {}, None),
    ],
)
def test_cpu_stage_thread_default(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    cpu_count: int,
    max_concurrency: int,
    env_defaults: dict[str, str],
    expected: str | None,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: cpu_count)
    config = NemotronDiarizationPipelineConfig(
        model_path="unused", env_defaults=env_defaults
    )
    config.stage_named("diarization").factory.max_concurrency = max_concurrency
    stage_environment = config.resolved_stage_env_defaults("diarization")
    assert stage_environment.get("OMP_NUM_THREADS") == expected
