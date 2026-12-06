# SPDX-License-Identifier: Apache-2.0
"""Intel XPU policy tests for MOSS-TTS."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend

import sglang_omni.models.moss_tts.attention as attention_module
import sglang_omni.models.moss_tts.vocoder as vocoder_module
from sglang_omni import platforms
from sglang_omni.models.moss_tts import request_builders as rb
from sglang_omni.models.moss_tts import stages
from sglang_omni.models.moss_tts.attention import MossAudioTokenizerAttention
from sglang_omni.models.moss_tts.audio_tokenizer import codec_autocast_enabled
from sglang_omni.models.moss_tts.vocoder import autocast_if_supported


def _mock_xpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms.current_platform, "is_xpu", lambda: True)
    monkeypatch.setattr(platforms.current_platform, "device_type", "xpu", raising=False)


def test_moss_tts_codec_device_follows_xpu_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_xpu_platform(monkeypatch)
    processor = SimpleNamespace(
        audio_tokenizer=None,
        model_config=SimpleNamespace(n_vq=32, audio_tokenizer_name_or_path="codec"),
    )
    encoder = SimpleNamespace(
        sample_rate=24000,
        number_channels=1,
        device="cpu",
        model=SimpleNamespace(encoder_dtype=torch.float32),
    )
    loaded: list[str] = []

    def load_encoder(model_path, *, device, compute_dtype, attention_backend):
        del model_path, compute_dtype, attention_backend
        loaded.append(device)
        return encoder

    monkeypatch.setattr(stages, "load_moss_processor", lambda model_path: processor)
    monkeypatch.setattr(stages, "load_moss_audio_encoder", load_encoder)

    try:
        stages.create_preprocessing_executor("model", gpu_id=2, ref_audio_cache=False)
    finally:
        rb.clear_moss_tts_preprocessing_context()

    assert loaded == ["xpu:2"]


@pytest.mark.parametrize(
    ("device_type", "dtype", "expected"),
    [
        ("xpu", torch.bfloat16, True),
        ("xpu", torch.float16, True),
        ("xpu", torch.float32, False),
        ("cuda", torch.bfloat16, True),
        ("cpu", torch.bfloat16, True),
        ("cpu", torch.float16, False),
    ],
)
def test_moss_tts_codec_autocast_covers_xpu(
    device_type: str, dtype: torch.dtype, expected: bool
) -> None:
    # The streaming decoder and the segment vocoder share this predicate, so
    # XPU streaming and non-streaming PCM use the same autocast boundary.
    assert codec_autocast_enabled(torch.device(device_type), dtype) is expected


@pytest.mark.parametrize(
    ("device_type", "expected"),
    [
        ("xpu", torch.bfloat16),
        ("cuda", torch.bfloat16),
        ("cpu", torch.float32),
    ],
)
def test_moss_tts_streaming_kv_dtype_follows_autocast_on_input_device(
    monkeypatch: pytest.MonkeyPatch, device_type: str, expected: torch.dtype
) -> None:
    # The streaming KV cache is sized from this dtype; on XPU it must match the
    # BF16 K/V autocast produces or index_copy_ rejects them. CUDA keeps its
    # behavior and CPU stays on the input dtype.
    queried: list[str] = []

    def is_autocast_enabled(device: str) -> bool:
        queried.append(device)
        return True

    monkeypatch.setattr(torch, "is_autocast_enabled", is_autocast_enabled)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device: torch.bfloat16)
    x = SimpleNamespace(dtype=torch.float32, device=torch.device(device_type))

    assert MossAudioTokenizerAttention.get_backend_dtype(x) is expected
    assert queried == ([] if device_type == "cpu" else [device_type])


@pytest.mark.parametrize(
    ("device_type", "expected"),
    [
        ("xpu", [[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]]),
        ("cuda", []),
        ("cpu", []),
    ],
)
def test_moss_tts_streaming_sdpa_avoids_default_xpu_kernel(
    monkeypatch: pytest.MonkeyPatch, device_type: str, expected: list
) -> None:
    # The default XPU BF16 SDPA kernel returns NaN for 16-frame streaming chunks.
    pinned: list[list[SDPBackend]] = []

    def fake_sdpa_kernel(backends):
        pinned.append(list(backends))
        return nullcontext()

    monkeypatch.setattr(attention_module, "sdpa_kernel", fake_sdpa_kernel)

    with attention_module.streaming_sdpa_backends(torch.device(device_type)):
        pass

    assert pinned == expected


def test_moss_tts_vocoder_enables_bfloat16_autocast_on_xpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, torch.dtype]] = []

    def fake_autocast(*, device_type: str, dtype: torch.dtype):
        calls.append((device_type, dtype))
        return nullcontext()

    monkeypatch.setattr(vocoder_module.torch, "autocast", fake_autocast)

    with autocast_if_supported(torch.device("xpu:0"), torch.bfloat16):
        pass

    assert calls == [("xpu", torch.bfloat16)]
