# SPDX-License-Identifier: Apache-2.0
"""Prepares the pinned checkpoints of the native models beside Qwen3-ASR.

    python provision_models.py <data_root> [--model REPO ...]

Every file is checked against the SHA-256 in model_pins.json. A checkpoint
lands in <data_root>/models/<org>_<name>; a Whisper checkpoint also gets the
tokenizer files of its openai/whisper-* repo in that directory, where Voxt
puts them, and Fun-CosyVoice3 gets its S3 speech tokenizer's checkpoint in
speech_tokenizer/. A GPT-SoVITS model brings the repositories it shares with the
others, which it finds beside it under their own names. The corpus comes from
provision.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from provision import CI_DIRECTORY, download, provision_model


class FileSource(TypedDict):
    revision: str
    files: dict[str, str]


class TokenizerSource(FileSource):
    repo: str
    # Where under the model directory its files go; the model directory itself
    # when absent.
    subdirectory: NotRequired[str]


class ModelPin(FileSource):
    tokenizer: NotRequired[TokenizerSource]
    # Its directory under models/; <org>_<name> when absent.
    directory: NotRequired[str]
    # The other pinned repositories the checkpoint reads.
    components: NotRequired[list[str]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument(
        "--model", action="append", help="repo to provision (default: all pinned)"
    )
    parser.add_argument("--exclude-model", action="append", default=[])
    arguments = parser.parse_args()
    pins: dict[str, ModelPin] = json.loads(
        (CI_DIRECTORY / "model_pins.json").read_text()
    )
    repos = [
        name
        for repo in arguments.model or pins
        for name in (repo, *pins[repo].get("components", []))
    ]
    for repo in dict.fromkeys(repos):
        if repo in arguments.exclude_model:
            continue
        else:
            pass
        pin = pins[repo]
        model_directory = provision_model(arguments.data_root, repo, pin)
        if "tokenizer" in pin:
            tokenizer = pin["tokenizer"]
            for name, digest in tokenizer["files"].items():
                url = f"https://huggingface.co/{tokenizer['repo']}/resolve/{tokenizer['revision']}/{name}"
                destination = model_directory / tokenizer.get("subdirectory", "")
                download(url, destination / name, digest)
        else:
            pass
        print(f"model {repo}: {model_directory}", flush=True)


if __name__ == "__main__":
    main()
