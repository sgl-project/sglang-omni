# SPDX-License-Identifier: Apache-2.0
"""Locate the language, image and audio parts of an Index-Translate Omni release."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AUDIO_FILES = {
    "2B": "audio529.safetensors",
    "9B": "audio526.safetensors",
    "35B": "audio-shared529.safetensors",
}


def echo_scale(language_dir: Path) -> Literal["2B", "9B"]:
    config = json.loads((language_dir / "config.json").read_text())
    return "9B" if config.get("text_config", config)["hidden_size"] == 4096 else "2B"


@dataclass(kw_only=True)
class OmniPackage:
    """The BF16 release keeps one directory per part. The FP8 release is a flat Qwen3.5 checkpoint with an audio directory."""

    scale: Literal["2B", "9B", "35B"]
    language: Path
    image_processor: Path
    visual_files: list[Path]
    audio_config: Path
    audio_weights: Path
    audio_rows: Path | None

    @classmethod
    def read(cls, root: Path) -> "OmniPackage | None":
        if (root / "release.json").is_file():
            scale = json.loads((root / "release.json").read_text())["scale"]
            assets = root / "assets" / scale
            modules = root / "modules"
            runtime = json.loads((assets / "runtime-config.json").read_text())
            return cls(
                scale=scale,
                language=root / "language",
                image_processor=assets / "image_processor",
                visual_files=[modules / runtime["visual_file"]],
                audio_config=assets / "native-omni-config.json",
                audio_weights=modules / AUDIO_FILES[scale],
                audio_rows=(
                    modules / "audio-input-rows3.safetensors" if scale == "9B" else None
                ),
            )
        elif (root / "package-manifest.json").is_file():
            manifest = json.loads((root / "package-manifest.json").read_text())
            if manifest["format"] != "FP8":
                raise ValueError(
                    f"Index-Translate Omni serves BF16 and FP8 packages, not {manifest['format']}"
                )
            else:
                scale = manifest["model"].removesuffix("A3BOMNI")
            index = root / "model.safetensors.index.json"
            if index.is_file():
                weight_map = json.loads(index.read_text())["weight_map"]
                visual_files = sorted(
                    {
                        root / file
                        for name, file in weight_map.items()
                        if name.startswith("model.visual.")
                    }
                )
            else:
                visual_files = [root / "model.safetensors"]
            audio = root / "audio"
            return cls(
                scale=scale,
                language=root,
                image_processor=root,
                visual_files=visual_files,
                audio_config=audio / "native-omni-config.json",
                audio_weights=audio / "audio.safetensors",
                audio_rows=(
                    audio / "audio-input-rows3.safetensors" if scale == "9B" else None
                ),
            )
        else:
            return None
