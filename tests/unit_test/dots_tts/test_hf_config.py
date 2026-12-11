# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import torch
from safetensors.torch import save_file

from sglang_omni.models.dots_tts.hf_config import (
    DotsTTSConfig,
    resolve_dots_tts_checkpoint_paths,
)


def test_dots_hf_config_attaches_llm_config_without_checkpoint_view(tmp_path) -> None:
    from transformers import AutoConfig

    from sglang_omni.models.dots_tts.hf_config import (
        DotsTTSConfig,
        register_dots_tts_hf_config,
    )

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
    from sglang_omni.model_runner.model_worker import _ARCH_CONFIG_MAP

    assert _ARCH_CONFIG_MAP["DotsTTSForConditionalGeneration"] == (
        "llm_config",
        None,
    )


def write_split_checkpoint(root, *, base_vocab_size: int, core_vocab_size: int) -> None:
    base_dir = root / "dots_base"
    base_dir.mkdir()
    (root / "config.json").write_text(
        json.dumps({"model_type": "dots_tts", "patch_size": 4}), encoding="utf-8"
    )
    (base_dir / "llm_config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": base_vocab_size,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"llm.model.embed_tokens.weight": torch.zeros(core_vocab_size, 8)},
        str(root / "dots_core.safetensors"),
    )


def test_split_checkpoint_resolves_base_dir_and_core_vocabulary(tmp_path) -> None:
    standalone = resolve_dots_tts_checkpoint_paths(tmp_path)
    assert standalone.base_dir == tmp_path.resolve()
    assert standalone.core_weights_path is None
    assert standalone.vocab_size_override is None

    write_split_checkpoint(tmp_path, base_vocab_size=151672, core_vocab_size=151673)
    split = resolve_dots_tts_checkpoint_paths(str(tmp_path))

    assert split.base_dir == (tmp_path / "dots_base").resolve()
    assert split.core_weights_path == tmp_path / "dots_core.safetensors"
    assert split.latent_stats_path == split.base_dir / "latent_stats.pt"
    assert split.vocoder_weights_path == split.base_dir / "vocoder.safetensors"
    assert split.speaker_weights_path == split.base_dir / "speaker_encoder.safetensors"
    assert split.vocab_size_override == 151673


def test_split_checkpoint_keeps_base_vocabulary_when_core_is_not_larger(
    tmp_path,
) -> None:
    write_split_checkpoint(tmp_path, base_vocab_size=16, core_vocab_size=16)

    assert resolve_dots_tts_checkpoint_paths(tmp_path).vocab_size_override is None


def test_dots_hf_config_reads_llm_config_from_split_base_dir(tmp_path) -> None:
    write_split_checkpoint(tmp_path, base_vocab_size=16, core_vocab_size=17)

    config = DotsTTSConfig.from_dict(
        json.loads((tmp_path / "config.json").read_text(encoding="utf-8")),
        name_or_path=str(tmp_path),
    )

    assert config.llm_config.vocab_size == 16
    assert config.dots_tts_config["patch_size"] == 4
