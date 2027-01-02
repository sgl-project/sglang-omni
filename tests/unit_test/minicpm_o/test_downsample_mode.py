# SPDX-License-Identifier: Apache-2.0
"""Tests for the checkpoint's 16x/4x visual downsample modes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.minicpm_o.components import preprocessor as preprocessor_module
from sglang_omni.models.minicpm_o.components.canvas_vision import (
    CanvasPatchMerger,
    DownsampleMLP,
)
from sglang_omni.models.minicpm_o.components.image_encoder import (
    canvas_merge_grid,
    canvas_merge_kernel,
)
from sglang_omni.models.minicpm_o.components.image_processing import token_divisor_for
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)
from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexPipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_token_divisor_matches_the_encoder_merge_factor() -> None:
    for mode, divisor in (("4x", 4), ("16x", 16)):
        assert token_divisor_for(mode) == divisor
        sizes = torch.tensor([[32, 32]], dtype=torch.int32)
        merge_grid = canvas_merge_grid(mode, sizes)
        tokens = int(merge_grid[0, 0] // 2) * int(merge_grid[0, 1] // 2)
        assert tokens == 32 * 32 // divisor
    assert token_divisor_for(None) == 16


def test_canvas_merge_grid_selects_the_tower_output() -> None:
    sizes = torch.tensor([[32, 32], [16, 24]], dtype=torch.int32)
    torch.testing.assert_close(canvas_merge_grid("4x", sizes), sizes)
    torch.testing.assert_close(canvas_merge_grid("16x", sizes), sizes // 2)
    with pytest.raises(ValueError, match="downsample_mode"):
        canvas_merge_grid("8x", sizes)
    with pytest.raises(ValueError, match="downsample_mode"):
        token_divisor_for("8x")


def test_window_merge_factors_follow_the_configured_kernel() -> None:
    sizes = torch.tensor([[36, 24]], dtype=torch.int32)
    torch.testing.assert_close(
        canvas_merge_grid("16x", sizes, (3, 3)),
        torch.tensor([[12, 8]], dtype=torch.int32),
    )
    assert DownsampleMLP(4, 2, (3, 3)).linear_1.in_features == 36
    assert CanvasPatchMerger(4, 2, (4, 2)).mlp[0].linear_1.in_features == 32


def test_canvas_path_rejects_a_non_two_by_two_window_kernel() -> None:
    assert canvas_merge_kernel(SimpleNamespace(window_kernel_size=[2, 2])) == (2, 2)
    assert canvas_merge_kernel(SimpleNamespace()) == (2, 2)
    with pytest.raises(ValueError, match="2x2 window merge only"):
        canvas_merge_kernel(SimpleNamespace(window_kernel_size=[3, 3]))
    with pytest.raises(ValueError, match="pair of positive integers"):
        canvas_merge_kernel(SimpleNamespace(window_kernel_size=[2]))


@pytest.mark.parametrize(
    ("config_name", "expected_config_cls", "thinker_tp_size"),
    [
        ("minicpm_o5_5_chat.yaml", MiniCPMOPipelineConfig, 1),
        ("minicpm_o5_5_chat_tp2.yaml", MiniCPMOPipelineConfig, 2),
        ("minicpm_o5_5_chat_tp2_npu.yaml", MiniCPMOPipelineConfig, 2),
        ("minicpm_o5_5_chat_dspark.yaml", MiniCPMOPipelineConfig, 1),
        ("minicpm_o5_5_speech.yaml", MiniCPMOSpeechPipelineConfig, 1),
        ("minicpm_o5_5_speech_tp2.yaml", MiniCPMOSpeechPipelineConfig, 2),
        ("minicpm_o5_5_speech_tp2_npu.yaml", MiniCPMOSpeechPipelineConfig, 2),
    ],
)
def test_o5_5_simplex_example_configs_select_4x_and_tp2(
    config_name: str,
    expected_config_cls: type,
    thinker_tp_size: int,
) -> None:
    config = ConfigManager.from_file(
        str(REPO_ROOT / "examples" / "configs" / config_name)
    ).config
    assert type(config) is expected_config_cls
    assert config.downsample_mode == "4x"
    assert config.stage_named("thinker").tp_size == thinker_tp_size
    assert config.stage_factory_kwargs("preprocessing")["downsample_mode"] == "4x"
    assert config.stage_factory_kwargs("image_encoder")["downsample_mode"] == "4x"


def test_pipeline_config_defaults_to_16x_and_reaches_both_stages() -> None:
    text = MiniCPMOPipelineConfig(model_path="checkpoint")
    assert text.downsample_mode == "16x"
    assert text.stage_factory_kwargs("preprocessing") == {"downsample_mode": "16x"}
    assert text.stage_factory_kwargs("image_encoder") == {"downsample_mode": "16x"}
    assert text.stage_factory_kwargs("thinker") == {}

    four = MiniCPMOPipelineConfig(model_path="checkpoint", downsample_mode="4x")
    assert four.stage_factory_kwargs("preprocessing")["downsample_mode"] == "4x"
    assert four.stage_factory_kwargs("image_encoder")["downsample_mode"] == "4x"

    speech = MiniCPMOSpeechPipelineConfig(model_path="checkpoint")
    assert speech.stage_factory_kwargs("preprocessing")["downsample_mode"] == "16x"
    assert speech.stage_factory_kwargs("image_encoder")["downsample_mode"] == "16x"

    with pytest.raises(ValueError):
        MiniCPMOPipelineConfig(model_path="checkpoint", downsample_mode="8x")


@pytest.mark.parametrize(
    ("config_name", "expected_config_cls"),
    [
        ("minicpm_o5_5_chat_tp2_npu.yaml", MiniCPMOPipelineConfig),
        ("minicpm_o5_5_speech_tp2_npu.yaml", MiniCPMOSpeechPipelineConfig),
        ("minicpm_o5_5_session_tp2_npu.yaml", MiniCPMODuplexPipelineConfig),
        ("minicpm_o5_5_duplex_fc_tp2_npu.yaml", MiniCPMODuplexPipelineConfig),
    ],
)
def test_o5_5_npu_example_configs_match_ascend_constraints(
    config_name: str,
    expected_config_cls: type[
        MiniCPMOPipelineConfig
        | MiniCPMOSpeechPipelineConfig
        | MiniCPMODuplexPipelineConfig
    ],
) -> None:
    config = ConfigManager.from_file(
        str(REPO_ROOT / "examples" / "configs" / config_name)
    ).config
    assert type(config) is expected_config_cls
    thinker = config.stage_named("thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert thinker.engine is not None
    assert thinker.engine.attention_backend == "ascend"
    assert thinker.engine.sampling_backend == "pytorch"
    assert thinker.engine.enable_torch_compile is False
    assert thinker.engine.mamba_ssm_dtype == "bfloat16"
    assert thinker.engine.disable_radix_cache is True
    assert thinker.engine.quantization is None
    if expected_config_cls is MiniCPMODuplexPipelineConfig:
        assert config.mps == "off"
        assert config.window.cut_strategy == "kv_only"
        assert config.speech.dtype == "float32"
        assert config.speech.enable_chunk_cuda_graph is False
        assert config.speech.enable_chunk_npu_graph is True
        assert config.stage_named("speech").env.get("PER_STREAM_QUEUE") == "1"
        assert "PER_STREAM_QUEUE" not in config.stage_named("thinker").env
        assert "PER_STREAM_QUEUE" not in config.stage_named("talker").env
        talker = config.stage_named("talker")
        assert talker.engine.attention_backend == "ascend"
        assert talker.engine.sampling_backend == "pytorch"
        assert talker.engine.enable_torch_compile is False
        assert talker.engine.disable_radix_cache is True
    elif expected_config_cls is MiniCPMOSpeechPipelineConfig:
        talker = config.stage_named("talker")
        assert talker.engine.attention_backend == "ascend"
        assert talker.engine.sampling_backend == "pytorch"
        assert talker.engine.enable_torch_compile is False
        assert talker.engine.disable_radix_cache is True
        code2wav = config.stage_named("code2wav")
        assert code2wav.factory.enable_dit_torch_compile is False
        assert code2wav.factory.enable_hift_torch_compile is False
        assert code2wav.factory.enable_flow_cuda_graph is False
    else:
        pass


def test_non_cuda_processor_propagates_served_downsample_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_processor = SimpleNamespace(
        image_processor=SimpleNamespace(downsample_mode="16x")
    )
    monkeypatch.setattr(
        preprocessor_module,
        "resolve_model_path",
        lambda path: path,
    )
    monkeypatch.setattr(
        preprocessor_module.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: fake_processor,
    )
    monkeypatch.setattr(
        preprocessor_module.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    preprocessor = preprocessor_module.MiniCPMOPreprocessor(
        "unused",
        device=torch.device("cpu"),
        video_decode_threads=1,
        downsample_mode="4x",
    )
    loaded = preprocessor.processor
    assert loaded.image_processor.downsample_mode == "4x"
