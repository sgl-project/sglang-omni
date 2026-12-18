# SPDX-License-Identifier: Apache-2.0
"""Resolve complete GPT-SoVITS directories and Hub entries with pinned components."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from huggingface_hub.utils import validate_repo_id

from sglang_omni.models.gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SOVITS_VERSIONS,
    SPEAKER_EMBEDDING_VERSIONS,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint as resolve_snapshot

SHARED_COMPONENTS = {"text_to_semantic", "bert", "hubert", "g2pw", "frontend"}


def resolve_checkpoint(model_path: str) -> str:
    """Use a complete checkpoint directly or assemble the files pinned by its entry."""
    entry = Path(resolve_snapshot(model_path))
    config = json.loads((entry / "config.json").read_text(encoding="utf-8"))
    if "gpt_sovits_components" not in config:
        return str(entry)
    else:
        components = config["gpt_sovits_components"]

    version = json.loads((entry / "sovits/config.json").read_text(encoding="utf-8"))[
        "version"
    ]
    if version in FLOW_MATCHING_VERSIONS:
        required = SHARED_COMPONENTS | {"vocoder"}
    elif version in SPEAKER_EMBEDDING_VERSIONS:
        required = SHARED_COMPONENTS | {"speaker_verification"}
    elif version in SOVITS_VERSIONS:
        required = SHARED_COMPONENTS
    else:
        raise ValueError(f"Unknown SoVITS version {version!r}")
    if not isinstance(components, dict) or components.keys() != required:
        raise ValueError(f"GPT-SoVITS {version} requires components {sorted(required)}")
    else:
        for name, reference in components.items():
            if not isinstance(reference, str) or not re.fullmatch(
                r"[^@]+/[^@]+@[0-9a-f]{40}", reference
            ):
                raise ValueError(f"Pin {name} to a Hub repository and full commit SHA")
            else:
                validate_repo_id(reference.partition("@")[0])
    return assemble_checkpoint(entry.resolve(), tuple(sorted(components.items()))).name


@cache
def assemble_checkpoint(
    entry: Path, components: tuple[tuple[str, str], ...]
) -> TemporaryDirectory[str]:
    """Keep one process-local view alive for all stages without modifying Hub snapshots."""
    directory = TemporaryDirectory(prefix="gpt-sovits-")
    root = Path(directory.name)
    (root / "sovits").symlink_to(entry / "sovits", target_is_directory=True)
    for name, reference in components:
        repo_id, _, revision = reference.partition("@")
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=["*.json", "*.safetensors", "*.txt"],
            )
        ).absolute()
        if name == "text_to_semantic":
            for filename in ("config.json", "model.safetensors"):
                (root / filename).symlink_to(snapshot / filename)
        else:
            (root / name).symlink_to(snapshot, target_is_directory=True)
    return directory
