# SPDX-License-Identifier: Apache-2.0
# Adapted from higurashi-ai/Haru (haru-speech 0.1.1).
"""Tokenizer loading from a local directory or the Hugging Face Hub."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

CHECKPOINT_FILES = ("config.json", "model.safetensors", "tokenizer.json")


def load_tokenizer(path_or_repo: str) -> Tokenizer:
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        directory = path
    else:
        directory = Path(
            snapshot_download(path_or_repo, allow_patterns=list(CHECKPOINT_FILES))
        )
    return Tokenizer.from_file(str(directory / "tokenizer.json"))
