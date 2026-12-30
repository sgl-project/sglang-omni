# SPDX-License-Identifier: Apache-2.0
"""Tests for the checkpoint's 16x/4x visual downsample modes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.config.manager import ConfigManager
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
        ("minicpm_o5_5_chat_dspark.yaml", MiniCPMOPipelineConfig, 1),
        ("minicpm_o5_5_speech.yaml", MiniCPMOSpeechPipelineConfig, 1),
        ("minicpm_o5_5_speech_tp2.yaml", MiniCPMOSpeechPipelineConfig, 2),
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
