# SPDX-License-Identifier: Apache-2.0
"""Checkpoint discovery and nested language-model configuration."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from transformers import AutoConfig

from sglang_omni.model_runner.model_worker import _ARCH_CONFIG_MAP
from sglang_omni.scheduling.dots_tts import hf_config
from sglang_omni.scheduling.dots_tts.hf_config import (
    DotsTTSConfig,
    register_dots_tts_hf_config,
    resolve_dots_tts_checkpoint_paths,
)
from tests.unit_test.fixtures.dots_tts_checkpoint import write_dots_checkpoint


def test_dots_hf_config_attaches_llm_config_without_checkpoint_view(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dots_tts",
                "architectures": ["DotsTTSForConditionalGeneration"],
                "latent_dim": 128,
                "patch_size": 4,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "llm_config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 1536,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "vocab_size": 151672,
            }
        ),
        encoding="utf-8",
    )

    register_dots_tts_hf_config()
    config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)

    assert isinstance(config, DotsTTSConfig)
    assert config.name_or_path == str(tmp_path)
    assert config.llm_config.hidden_size == 1536
    assert config.dots_tts_config["patch_size"] == 4


def test_dots_arch_uses_nested_llm_config() -> None:
    assert _ARCH_CONFIG_MAP["DotsTTSForConditionalGeneration"] == (
        "llm_config",
        None,
    )


def test_standalone_checkpoint_without_core(tmp_path: Path) -> None:
    paths = resolve_dots_tts_checkpoint_paths(tmp_path)
    assert paths.base_dir == tmp_path.resolve()
    assert paths.core_weights_path is None
    assert paths.vocab_size_override is None


@pytest.mark.parametrize("split", [False, True], ids=["flat", "split"])
@pytest.mark.parametrize(
    ("core_vocab_size", "override"), [(15, None), (16, None), (17, 17)]
)
def test_core_vocabulary_override(
    tmp_path: Path, split: bool, core_vocab_size: int, override: int | None
) -> None:
    base_dir = write_dots_checkpoint(
        tmp_path, split=split, base_vocab_size=16, core_vocab_size=core_vocab_size
    )
    paths = resolve_dots_tts_checkpoint_paths(tmp_path)
    assert paths.base_dir == base_dir.resolve()
    assert paths.core_weights_path == tmp_path / "dots_core.safetensors"
    assert paths.latent_stats_path == base_dir / "latent_stats.pt"
    assert paths.vocoder_weights_path == base_dir / "vocoder.safetensors"
    assert paths.speaker_weights_path == base_dir / "speaker_encoder.safetensors"
    assert paths.vocab_size_override == override


@pytest.mark.parametrize("split", [False, True], ids=["flat", "split"])
def test_from_dict_reads_base_config_without_opening_core(
    tmp_path: Path, split: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_dots_checkpoint(tmp_path, split=split, base_vocab_size=16, core_vocab_size=17)
    monkeypatch.setattr(
        hf_config, "safe_open", Mock(side_effect=AssertionError("unexpected core read"))
    )
    config = DotsTTSConfig.from_dict(
        json.loads((tmp_path / "config.json").read_text()), name_or_path=str(tmp_path)
    )
    assert config.llm_config.vocab_size == 16
    assert config.dots_tts_config["patch_size"] == 4
