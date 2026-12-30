# SPDX-License-Identifier: Apache-2.0
"""How a LLaDA3.0-Live release directory is recognized and read."""

import json
from pathlib import Path

import pytest

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.llada3_live.config import (
    LLaDA3LivePipelineConfig,
    component_directory,
)
from sglang_omni.utils.hf import try_resolve_arch_from_raw_config

ROOT_CONFIG = {
    "model_name": "LLaDA3.0-Live",
    "component_paths": {
        "thinker": "thinker/",
        "talker": "talker/",
        "router": "router/",
    },
}


def write_config(directory: Path, config: dict[str, object]) -> str:
    (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


def test_release_root_selects_the_pipeline_and_names_its_components(
    tmp_path: Path,
) -> None:
    root = write_config(tmp_path, ROOT_CONFIG)
    assert resolve_config_cls_for_model_path(root) is LLaDA3LivePipelineConfig
    assert component_directory(root, "talker") == tmp_path / "talker"


def test_thinker_directory_is_refused_as_a_model_path(tmp_path: Path) -> None:
    thinker = write_config(
        tmp_path, {"architectures": ["LLaDA3LiveForConditionalGeneration"]}
    )
    assert resolve_config_cls_for_model_path(thinker) is LLaDA3LivePipelineConfig
    with pytest.raises(ValueError, match="release root"):
        component_directory(thinker, "thinker")


def test_a_registered_model_type_still_decides_the_architecture(
    tmp_path: Path,
) -> None:
    """The release's root-config rule ran ahead of the model_type table and took over configs that table already resolved."""
    path = write_config(tmp_path, {**ROOT_CONFIG, "model_type": "index_echo_s2tt"})
    assert try_resolve_arch_from_raw_config(path) == "IndexEchoS2TT"
