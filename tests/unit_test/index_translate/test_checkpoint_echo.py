# SPDX-License-Identifier: Apache-2.0
"""Index-Echo checkpoint view generation and layout resolution."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.index_translate.checkpoint import prepare_sglang_view
from sglang_omni.models.index_translate.config import (
    IndexEchoPipelineConfig,
    IndexOmniPipelineConfig,
)
from sglang_omni.models.index_translate.constants import ECHO_ARCH
from sglang_omni.utils.hf import try_resolve_arch_from_index_translate_layout


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_echo_view_merges_components_and_links_weights(tmp_path: Path) -> None:
    model_dir = tmp_path / "Index-Echo-S2TT-2B"
    write_json(
        model_dir / "config.json",
        {
            "model_type": "index_echo_s2tt",
            "components": {
                "audio_encoder": {
                    "config": "audio_config.json",
                    "weights": "audio_tower.safetensors",
                },
                "audio_connector": {"weights": "connector.safetensors"},
                "text_decoder": {"directory": "llm", "config": "llm/config.json"},
            },
        },
    )
    write_json(
        model_dir / "llm" / "config.json",
        {"model_type": "qwen3_5_text", "dtype": "bfloat16"},
    )
    write_json(
        model_dir / "audio_config.json",
        {"model_type": "qwen3_omni_moe_audio_encoder", "num_mel_bins": 8},
    )
    save_file(
        {"model.embed_tokens.weight": torch.zeros(2, 2)},
        str(model_dir / "llm" / "model.safetensors"),
    )
    save_file(
        {"conv2d1.weight": torch.zeros(2, 2)},
        str(model_dir / "audio_tower.safetensors"),
    )
    save_file(
        {"proj.weight": torch.zeros(2, 2)},
        str(model_dir / "connector.safetensors"),
    )

    view = prepare_sglang_view(model_dir)
    assert view == model_dir / "sglang_view"
    config = json.loads((view / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == [ECHO_ARCH]
    index = json.loads(
        (view / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert set(index["weight_map"]) == {
        "model.embed_tokens.weight",
        "conv2d1.weight",
        "proj.weight",
    }
    assert (view / "audio_tower.safetensors").is_symlink()
    assert (view / "connector.safetensors").is_symlink()
    assert (view / "model.safetensors").is_symlink()

    assert prepare_sglang_view(model_dir) == view
    assert (
        json.loads((view / "model.safetensors.index.json").read_text(encoding="utf-8"))
        == index
    )


def test_index_translate_layouts_resolve_architectures(tmp_path: Path) -> None:
    echo_dir = tmp_path / "echo"
    write_json(echo_dir / "config.json", {"model_type": "index_echo_s2tt"})
    assert try_resolve_arch_from_index_translate_layout(str(echo_dir)) == ECHO_ARCH

    s2st_dir = tmp_path / "s2st"
    write_json(s2st_dir / "config.json", {"model_type": "dubbing_bridge"})
    assert (
        try_resolve_arch_from_index_translate_layout(str(s2st_dir)) == "IndexEchoS2ST"
    )

    omni_dir = tmp_path / "omni"
    write_json(omni_dir / "config.json", {"model_type": "qwen3_5"})
    write_json(omni_dir / "audio" / "native-omni-config.json", {})
    assert (
        try_resolve_arch_from_index_translate_layout(str(omni_dir))
        == "IndexOmniForConditionalGeneration"
    )


def test_index_translate_model_paths_resolve_to_pipeline_configs(
    tmp_path: Path,
) -> None:
    echo_dir = tmp_path / "echo"
    write_json(echo_dir / "config.json", {"model_type": "index_echo_s2tt"})
    assert resolve_config_cls_for_model_path(str(echo_dir)) is IndexEchoPipelineConfig

    omni_dir = tmp_path / "omni"
    write_json(omni_dir / "config.json", {"model_type": "qwen3_5"})
    write_json(omni_dir / "audio" / "native-omni-config.json", {})
    assert resolve_config_cls_for_model_path(str(omni_dir)) is IndexOmniPipelineConfig
