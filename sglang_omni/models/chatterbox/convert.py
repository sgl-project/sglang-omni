# SPDX-License-Identifier: Apache-2.0
"""Assemble a serving checkpoint from the ResembleAI/chatterbox download.

The upstream t3 safetensors keys the backbone with a "tfmr." prefix; the SGLang
Llama loader expects "model." names and a speech-token lm_head. This script
renames the keys, drops the placeholder embedding and the unused text head,
writes the config and copies the front-end components next to the weights.

Usage:

    python -m sglang_omni.models.chatterbox.convert \
        --input <chatterbox download> --output <serving checkpoint>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.chatterbox.hf_config import (
    ARCHITECTURE,
    MODEL_TYPE,
    SPEECH_VOCAB_SIZE,
    TEXT_VOCAB_SIZE,
)

COMPONENT_FILES = (
    "s3gen.pt",
    "ve.pt",
    "mtl_tokenizer.json",
    "grapheme_mtl_merged_expanded_v1.json",
    "Cangjie5_TC.json",
    "conds.pt",
)
# note: the placeholder tfmr embedding (vocab 8) and the training-only text head
# never run at inference time.
DROPPED_PREFIXES = ("tfmr.embed_tokens.", "text_head.")
T3_WEIGHTS_FILE = "t3_mtl23ls_v2.safetensors"


def rename_t3_key(name: str) -> str | None:
    """Map an upstream T3 state-dict key to the serving checkpoint, or None to drop it."""
    if name.startswith(DROPPED_PREFIXES):
        return None
    elif name == "speech_head.weight":
        return "lm_head.weight"
    elif name in ("speech_pos_emb.emb.weight", "text_pos_emb.emb.weight"):
        return f"{name.removesuffix('.emb.weight')}.weight"
    elif name.startswith("tfmr."):
        return f"model.{name.removeprefix('tfmr.')}"
    else:
        return name


def unwrap_t3_state(state: dict[str, object]) -> dict[str, torch.Tensor]:
    """The file may wrap the tensors in {"model": [state_dict]} like the v2 release."""
    if "model" in state:
        wrapped = state["model"]
        if isinstance(wrapped, list):
            return wrapped[0]
        else:
            return wrapped
    else:
        return state


def convert_checkpoint(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import load_file

    tensors = unwrap_t3_state(load_file(str(input_dir / T3_WEIGHTS_FILE)))
    renamed: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        mapped = rename_t3_key(name)
        if mapped is None:
            continue
        else:
            pass
        if mapped in renamed:
            raise ValueError(f"Chatterbox convert: duplicate key {mapped}")
        else:
            pass
        renamed[mapped] = tensor
    save_file(renamed, str(output_dir / "model.safetensors"))
    config = {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "speech_vocab_size": SPEECH_VOCAB_SIZE,
        "text_vocab_size": TEXT_VOCAB_SIZE,
        "torch_dtype": str(next(iter(renamed.values())).dtype).removeprefix("torch."),
        "chatterbox_components": list(COMPONENT_FILES),
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as fp:
        json.dump(config, fp, indent=2)
        fp.write("\n")
    for component in COMPONENT_FILES:
        source = input_dir / component
        if not source.exists():
            raise FileNotFoundError(
                f"Chatterbox convert: the input directory is missing {component}"
            )
        else:
            pass
        shutil.copy2(source, output_dir / component)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble a Chatterbox serving checkpoint."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.input, args.output)
    print(f"Chatterbox serving checkpoint written to {args.output}")


if __name__ == "__main__":
    main()
else:
    pass
