# SPDX-License-Identifier: Apache-2.0
"""Small flat and split dots.tts checkpoints with a vocabulary overlay."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def write_dots_checkpoint(
    root: Path, *, split: bool, base_vocab_size: int, core_vocab_size: int
) -> Path:
    base_dir = root / "dots_base" if split else root
    base_dir.mkdir(exist_ok=True)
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
        {
            "llm.model.embed_tokens.weight": torch.zeros(core_vocab_size, 8),
            "eos_proj.0.weight": torch.ones(2, 2),
        },
        str(root / "dots_core.safetensors"),
    )
    return base_dir
