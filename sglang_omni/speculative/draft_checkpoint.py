# SPDX-License-Identifier: Apache-2.0
"""Loadable temporary copies of draft checkpoints, and the DSpark one."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

DRAFT_ARCHITECTURE = "ReducedVocabularyDSparkDraftModel"


def resolve_draft_directory(draft_model_path: str, revision: str | None) -> str:
    """The draft's local directory: the path itself, or its downloaded snapshot."""
    if os.path.isdir(draft_model_path):
        return draft_model_path
    else:
        return snapshot_download(draft_model_path, revision=revision)


def write_draft_checkpoint(
    source_directory: str,
    draft_config: dict[str, object],
    linked_file_names: list[str],
    *,
    prefix: str,
) -> TemporaryDirectory[str]:
    """Write a draft config beside links to source files; the caller releases the copy once loaded."""
    draft_checkpoint = TemporaryDirectory(prefix=prefix)
    with open(os.path.join(draft_checkpoint.name, "config.json"), "w") as config_file:
        json.dump(draft_config, config_file, indent=2)
    for file_name in linked_file_names:
        os.symlink(
            os.path.realpath(os.path.join(source_directory, file_name)),
            os.path.join(draft_checkpoint.name, file_name),
        )
    return draft_checkpoint


def materialize_draft_checkpoint(
    draft_model_path: str, revision: str | None
) -> TemporaryDirectory[str]:
    """Flatten a speculators DSpark config and retain its checkpoint-local heads."""
    source_directory = Path(resolve_draft_directory(draft_model_path, revision))
    source_config = json.loads((source_directory / "config.json").read_text())
    draft_config = {
        **source_config["transformer_layer_config"],
        "model_type": "qwen3",
        "architectures": [DRAFT_ARCHITECTURE],
        "tie_word_embeddings": False,
        "dtype": source_config["dtype"],
        "draft_vocab_size": source_config["draft_vocab_size"],
        "sample_from_anchor": source_config["sample_from_anchor"],
        "markov_rank": source_config["markov_rank"],
        "markov_head_type": source_config["markov_head_type"],
        "enable_confidence_head": source_config["enable_confidence_head"],
        "confidence_head_with_markov": source_config["confidence_head_with_markov"],
        "dflash_config": {
            # note (wirybeaver): training captures layer inputs; the target exposes layer outputs.
            "target_layer_ids": [
                layer_id - 1 for layer_id in source_config["aux_hidden_state_layer_ids"]
            ],
            "mask_token_id": source_config["mask_token_id"],
            "block_size": source_config["block_size"],
        },
    }
    return write_draft_checkpoint(
        str(source_directory),
        draft_config,
        [source_file.name for source_file in source_directory.glob("*.safetensors*")],
        prefix="dspark-draft-",
    )
