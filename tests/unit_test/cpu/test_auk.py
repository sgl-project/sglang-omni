# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the AuK and AuK-Flash stages."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor

from sglang_omni.models.auk import config as config_module
from sglang_omni.models.auk import constants as C
from sglang_omni.models.auk import stages
from sglang_omni.models.auk.config import (
    CONDITIONING_STAGE,
    CPU_MAX_INTRAOP_THREADS,
    DECODE_STAGE,
    ENGINE_STAGE,
    AuKPipelineConfig,
)
from sglang_omni.models.auk.dit import AuKDit
from sglang_omni.models.auk.flow_matching import AuKFlowMatching
from sglang_omni.models.auk.hf_config import AuKRuntimeConfig
from sglang_omni.models.auk.payload_types import AuKState
from sglang_omni.models.auk.reference_encode import AuKConditionEncoder
from sglang_omni.models.auk.vae import UpSample1d
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.pipeline_state import load_state
from sglang_omni.utils import cpu as cpu_utils

HIDDEN_SIZE = 16
MEL_BINS = 80


class MelProcessor:
    def __init__(self) -> None:
        self.feature_extractor = WhisperFeatureExtractor(feature_size=MEL_BINS)

    def apply_chat_template(self, messages: list[str], **kwargs: bool) -> list[str]:
        return messages

    def __call__(
        self, text: list[str], audio: list[np.ndarray], **kwargs: bool | str
    ) -> dict[str, torch.Tensor]:
        features = self.feature_extractor(
            audio, sampling_rate=C.QWEN_AUDIO_SAMPLE_RATE, return_tensors="pt"
        )
        return {
            "input_features": features["input_features"],
            "attention_mask": torch.ones(len(text), 4, dtype=torch.long),
        }


def test_reference_mel_stays_float32_while_the_thinker_runs_in_bf16() -> None:
    encoder = AuKConditionEncoder.__new__(AuKConditionEncoder)
    encoder.device = torch.device("cpu")
    encoder.processor = MelProcessor()
    projection = torch.nn.Linear(MEL_BINS, HIDDEN_SIZE)
    mels: list[torch.Tensor] = []

    def thinker(
        input_features: torch.Tensor, attention_mask: torch.Tensor, **kwargs: bool
    ) -> SimpleNamespace:
        mels.append(input_features)
        hidden_states = projection(input_features[..., :4].transpose(1, 2))
        return SimpleNamespace(hidden_states=(hidden_states, hidden_states))

    encoder.model = thinker
    waveform = np.random.default_rng(0).standard_normal(1600).astype(np.float32)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        [(hidden_states, text_mask)] = encoder.encode_batch(["edit"], [waveform])

    expected = encoder.processor(["edit"], [waveform])["input_features"]
    torch.testing.assert_close(mels[0], expected, rtol=0, atol=0)
    assert hidden_states.dtype == torch.bfloat16
    assert hidden_states.shape == (2, 4, HIDDEN_SIZE)
    assert text_mask.all()


@pytest.mark.parametrize(("ratio", "batch"), [(2, 1), (2, 3), (3, 2)])
def test_upsampling_matches_the_grouped_transposed_convolution(
    ratio: int, batch: int
) -> None:
    channels = 5
    upsample = UpSample1d(ratio, 6 * ratio)
    signal = torch.randn(
        batch, channels, 40, generator=torch.Generator().manual_seed(0)
    )

    grouped = ratio * F.conv_transpose1d(
        F.pad(signal, (upsample.pad, upsample.pad), mode="replicate"),
        upsample.filter.expand(channels, -1, -1),
        stride=ratio,
        groups=channels,
    )

    torch.testing.assert_close(
        upsample(signal), grouped[..., upsample.pad_left : -upsample.pad_right]
    )


@pytest.mark.parametrize(
    ("name", "expected_steps"),
    [("AuK", C.DEFAULT_NFE), ("AuK-Flash", C.FLASH_NFE)],
)
def test_default_engine_runs_each_checkpoint_recipe_eagerly_in_bf16(
    monkeypatch: pytest.MonkeyPatch, name: str, expected_steps: int
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformer = AuKDit(
            dim=32,
            heads=2,
            dim_head=16,
            text_hidden_dim=HIDDEN_SIZE,
            num_layers=1,
            num_single_layers=1,
        )
        for parameter in transformer.parameters():
            torch.nn.init.normal_(parameter, std=0.05)
        conditioning = torch.randn(4, HIDDEN_SIZE)
    flow = AuKFlowMatching(transformer.to(torch.bfloat16), num_llm_layers=2).eval()
    batch_sizes: list[int] = []
    transformer.proj_out.register_forward_hook(
        lambda module, inputs, output: batch_sizes.append(output.shape[0])
    )
    monkeypatch.setattr(stages, "resolve_checkpoint", lambda path: path)
    monkeypatch.setattr(
        stages, "make_runtime_config", lambda path: AuKRuntimeConfig(path, name=name)
    )
    monkeypatch.setattr(stages, "load_flow", lambda *args: flow)
    defaults = AuKPipelineConfig(model_path=name).stage_named(ENGINE_STAGE).factory
    scheduler = stages.create_auk_engine_executor(
        name,
        device="cpu",
        nfe=defaults.nfe,
        cfg_strength=defaults.cfg_strength,
        weight_dtype=defaults.weight_dtype,
        enable_dit_fused_qk_norm_rope=defaults.enable_dit_fused_qk_norm_rope,
        enable_dit_cuda_graph=True,
    )
    state = AuKState(
        conditioning=conditioning,
        text_mask=torch.ones(4, dtype=torch.bool),
        gen_frames=5,
        seed=7,
    )

    first, second = (
        load_state(
            scheduler.fn(
                StagePayload(
                    request_id="request",
                    request=OmniRequest(inputs=""),
                    data=state.to_dict(),
                )
            ),
            AuKState,
        )
        for _ in range(2)
    )

    assert first.latent.shape == (5, C.LATENT_DIM)
    assert bool(torch.isfinite(first.latent).all())
    torch.testing.assert_close(first.latent, second.latent, rtol=0, atol=0)
    rows_per_step = 1 if name == "AuK-Flash" else 2
    assert batch_sizes == [rows_per_step] * expected_steps * 2


@pytest.mark.parametrize(
    ("is_cpu", "cpu_count", "written", "expected"),
    [
        (True, 512, {}, str(CPU_MAX_INTRAOP_THREADS)),
        (True, 8, {}, "8"),
        (True, 512, {"OMP_NUM_THREADS": "96"}, "96"),
        (False, 512, {}, None),
    ],
    ids=["capped", "small-host", "written", "accelerator"],
)
def test_only_cpu_bounds_the_pipeline_omp_threads(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    cpu_count: int,
    written: dict[str, str],
    expected: str | None,
) -> None:
    monkeypatch.setattr(config_module.current_platform, "is_cpu", lambda: is_cpu)
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: cpu_count)
    config = AuKPipelineConfig(model_path="AuK", env_defaults=written)

    assert config.resolved_env_defaults().get("OMP_NUM_THREADS") == expected
    assert config.env_defaults == written


def test_stage_offload_is_refused_on_cpu() -> None:
    config = AuKPipelineConfig(model_path="AuK")
    for name in (CONDITIONING_STAGE, ENGINE_STAGE, DECODE_STAGE):
        config.stage_named(name).factory.device = "cpu"

    with pytest.raises(ValueError, match="AuK offload requires CUDA or XPU devices"):
        config.with_serial_offload(frozenset({"conditioning", "dit", "vae"}))
