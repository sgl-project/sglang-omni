# SPDX-License-Identifier: Apache-2.0
"""Parakeet registration, request isolation, and CUDA transcription parity."""

import os
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch
import torchaudio
from pydantic import ValidationError
from transformers import BatchFeature

from sglang_omni.models.parakeet_tdt import stages
from sglang_omni.models.parakeet_tdt.config import ParakeetTdtPipelineConfig
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.preprocessing.transcription import PreparedAudio
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.openai_errors import generation_error_status_code


def test_pipeline_is_discovered() -> None:
    """Architecture lookup must select the new stage without a config override."""
    configuration = PIPELINE_CONFIG_REGISTRY.get_config("ParakeetForTDT")(
        model_path="checkpoint"
    )
    assert isinstance(configuration, ParakeetTdtPipelineConfig)
    assert configuration.entry_stage == "asr"
    assert configuration.terminal_stages == ["asr"]
    assert configuration.resolved_audio_chunking.max_native_clip_s == 30.0


@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_quantization_rejects_cpu_before_loading(quantization: str) -> None:
    with pytest.raises(ValueError, match="bfloat16 on a CUDA device"):
        stages.create_parakeet_tdt_executor(
            "checkpoint", device="cpu", dtype="bfloat16", quantization=quantization
        )


def test_quantization_only_selects_encoder_feed_forward_linear() -> None:
    linear = torch.nn.Linear(16, 16)
    assert stages.encoder_feed_forward_linear(linear, "layers.0.feed_forward1.linear1")
    assert stages.encoder_feed_forward_linear(linear, "layers.0.feed_forward2.linear2")
    assert not stages.encoder_feed_forward_linear(linear, "layers.0.self_attn.q_proj")
    assert not stages.encoder_feed_forward_linear(
        torch.nn.LayerNorm(16), "layers.0.feed_forward1.norm"
    )


@pytest.mark.parametrize("quantization", ["fp8", "nvfp4"])
def test_quantization_rejects_unsupported_gpu(
    monkeypatch: pytest.MonkeyPatch, quantization: str
) -> None:
    monkeypatch.setattr(stages, "quantize_", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    with pytest.raises(ValueError, match="requires SM"):
        stages.ParakeetTdtRunner(
            "checkpoint",
            device="cuda",
            dtype="bfloat16",
            max_new_tokens=None,
            quantization=quantization,
        )


def test_nvfp4_requires_fused_quantizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing fused kernels must not silently select slow eager quantization."""
    monkeypatch.setattr(stages, "quantize_", Mock())
    monkeypatch.setattr(stages, "find_spec", lambda name: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with pytest.raises(ValueError, match="mslk for fused activation"):
        stages.ParakeetTdtRunner(
            "checkpoint",
            device="cuda",
            dtype="bfloat16",
            max_new_tokens=None,
            quantization="nvfp4",
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"temperature": 0.5},
        {"prompt": "hint"},
        {"language": "not-a-language-code"},
        {"task": "translate"},
        {"beam_width": 2},
        {"segment_timestamps": True},
        {"max_new_tokens": True},
        {"max_new_tokens": 0},
    ],
)
def test_unsupported_controls_are_rejected(parameters: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        stages.ParakeetTdtParameters.model_validate(parameters)


def test_mixed_batch_keeps_limits_order_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed request cannot fail valid neighbors or change their limits."""
    processor = Mock()
    feature_extractor = Mock(
        side_effect=lambda waveforms, **options: BatchFeature(
            {"input_features": torch.tensor([[waveform[0]] for waveform in waveforms])}
        )
    )
    processor.batch_decode.side_effect = lambda sequences, **options: [
        f"heard {int(sequence[0])}" for sequence in sequences
    ]
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    model.generate.side_effect = lambda input_features, **options: Mock(
        sequences=input_features + options["max_new_tokens"]
    )
    monkeypatch.setattr(
        stages.AutoProcessor, "from_pretrained", Mock(return_value=processor)
    )
    monkeypatch.setattr(
        stages.DeviceParakeetFeatureExtractor,
        "from_pretrained",
        Mock(return_value=feature_extractor),
    )
    monkeypatch.setattr(
        stages.ParakeetForTDT, "from_pretrained", Mock(return_value=model)
    )
    monkeypatch.setattr(
        stages,
        "prepare_audio",
        lambda payload, **options: PreparedAudio(
            waveform=np.full(1600, int(payload.request_id), dtype=np.float32),
            sample_rate=16000,
            duration_s=0.1,
            fingerprint=payload.request_id,
        ),
    )
    scheduler = stages.create_parakeet_tdt_executor("checkpoint", device="cpu")
    payloads = [
        StagePayload(
            request_id=str(index),
            request=OmniRequest(inputs=b"audio", params=parameters),
            data=None,
        )
        for index, parameters in enumerate(
            [
                {"max_new_tokens": 8},
                {"temperature": 1},
                {"max_new_tokens": 9},
                {"max_new_tokens": 8},
            ]
        )
    ]
    results = scheduler.batch_fn(payloads)
    assert [
        result.request_id for result in results if isinstance(result, StagePayload)
    ] == ["0", "2", "3"]
    assert [
        result.data["text"] for result in results if isinstance(result, StagePayload)
    ] == ["heard 8", "heard 11", "heard 11"]
    assert isinstance(results[1], ValueError)
    assert str(results[1]).startswith("Parakeet TDT request:")
    assert generation_error_status_code(RuntimeError(str(results[1]))) == 400
    assert [
        call.kwargs["max_new_tokens"] for call in model.generate.call_args_list
    ] == [8, 9]


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or stages.quantize_ is None,
    reason="Requires CUDA and TorchAO",
)
def test_fp8_zero_padding_remains_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero padding rows previously produced zero FP8 scales and NaN activations."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 hardware is unavailable")
    else:
        pass
    model = torch.nn.Module()
    model.encoder = torch.nn.Module()
    block = torch.nn.Module()
    block.feed_forward1 = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    block.feed_forward2 = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    model.encoder.layers = torch.nn.ModuleList([block])
    monkeypatch.setattr(stages.AutoProcessor, "from_pretrained", Mock())
    monkeypatch.setattr(
        stages.DeviceParakeetFeatureExtractor, "from_pretrained", Mock()
    )
    monkeypatch.setattr(
        stages.ParakeetForTDT, "from_pretrained", Mock(return_value=model)
    )
    runner = stages.ParakeetTdtRunner(
        "checkpoint",
        device="cuda:0",
        dtype="bfloat16",
        max_new_tokens=None,
        quantization="fp8",
    )
    inputs = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16)
    inputs[8:].normal_()
    with torch.inference_mode():
        outputs = runner.model.encoder.layers[0].feed_forward2(
            runner.model.encoder.layers[0].feed_forward1(inputs)
        )
    assert torch.isfinite(outputs).all()
    assert torch.count_nonzero(outputs[:8]) == 0


@pytest.mark.accelerator
@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TDT_TEST_MODEL") or not torch.cuda.is_available(),
    reason="Set PARAKEET_TDT_TEST_MODEL on a CUDA host",
)
def test_cuda_features_match_cpu_math() -> None:
    """CUDA extraction must move both padded audio and lengths without changing masks."""
    model_path = os.environ["PARAKEET_TDT_TEST_MODEL"]
    original = stages.ParakeetFeatureExtractor.from_pretrained(model_path)
    accelerated = stages.DeviceParakeetFeatureExtractor.from_pretrained(model_path)
    accelerated.compute_device = torch.device("cuda:0")
    generator = np.random.default_rng(42)
    waveforms = [
        generator.standard_normal(length).astype(np.float32)
        for length in (16001, 48013)
    ]
    cpu = original(waveforms, sampling_rate=16000, return_tensors="pt")
    gpu = accelerated(
        waveforms, sampling_rate=16000, return_tensors="pt", device="cuda:0"
    )
    assert gpu.input_features.is_cuda
    assert torch.equal(cpu.attention_mask, gpu.attention_mask.cpu())
    torch.testing.assert_close(
        cpu.input_features, gpu.input_features.cpu(), atol=0.001, rtol=0.001
    )


@pytest.mark.accelerator
@pytest.mark.parametrize("quantization", ["none", "fp8", "nvfp4"])
@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TDT_TEST_MODEL") or not torch.cuda.is_available(),
    reason="Set PARAKEET_TDT_TEST_MODEL to a downloaded checkpoint on a CUDA host",
)
def test_cuda_batch_matches_individual_transcription(quantization: str) -> None:
    """Padding and batching must preserve independent utterance transcripts."""
    if quantization != "none" and (
        stages.quantize_ is None
        or torch.cuda.get_device_capability()
        < ((8, 9) if quantization == "fp8" else (10, 0))
        or (quantization == "nvfp4" and find_spec("mslk") is None)
    ):
        pytest.skip("Quantized CUDA backend is unavailable")
    else:
        pass
    runner = stages.ParakeetTdtRunner(
        os.environ["PARAKEET_TDT_TEST_MODEL"],
        device="cuda:0",
        dtype="float32" if quantization == "none" else "bfloat16",
        max_new_tokens=None,
        quantization=quantization,
    )
    audio_directory = Path(__file__).resolve().parents[2] / "data"
    paths = [
        audio_directory / "query_to_cars.wav",
        audio_directory / "query_to_draw.wav",
    ]
    payloads = [
        StagePayload(
            request_id=str(index),
            request=OmniRequest(inputs={"audio_path": str(path)}),
            data=None,
        )
        for index, path in enumerate(paths)
    ]
    references = []
    with torch.inference_mode():
        for path in paths:
            waveform, sample_rate = sf.read(path, dtype="float32")
            waveform = torchaudio.functional.resample(
                torch.from_numpy(waveform), sample_rate, stages.SAMPLE_RATE
            ).numpy()
            inputs = runner.processor(
                waveform, sampling_rate=stages.SAMPLE_RATE, return_tensors="pt"
            ).to(runner.device, dtype=runner.dtype)
            sequences = runner.model.generate(
                **inputs, do_sample=False, return_dict_in_generate=False
            )
            references.extend(
                runner.processor.batch_decode(
                    sequences.sequences, skip_special_tokens=True
                )
            )
    results = runner.run_batch(payloads)
    assert all(isinstance(result, StagePayload) for result in results)
    assert [result.data["text"] for result in results] == [
        text.strip() for text in references
    ]
    assert all(result.data["text"] for result in results)
