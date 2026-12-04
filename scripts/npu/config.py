# SPDX-License-Identifier: Apache-2.0
"""Read the NPU manifest without importing Omni or accelerator dependencies."""

import argparse
import json
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 source installations
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def read_config(root: Path = ROOT) -> tuple[dict, list[dict]]:
    manifest = tomllib.loads((root / "pyproject_npu.toml").read_text())
    config = manifest["tool"]["sglang-omni"]["npu"]
    version = config["sglang-version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("sglang-version must be a numeric X.Y.Z release")
    base_ref = config["sglang-base-ref"]
    if re.fullmatch(r"v\d+\.\d+\.\d+", base_ref):
        image_tag = base_ref
    elif re.fullmatch(r"[0-9a-f]{40}", base_ref):
        image_tag = "main"
    else:
        raise ValueError("sglang-base-ref must be a release tag or full commit SHA")
    matrix = []
    for device in ("a3", "950"):
        image = config[f"base-image-{device}"]
        match = re.fullmatch(
            rf"[^\s@]+:{re.escape(image_tag)}-cann(\d+\.\d+\.\d+)-{device}"
            r"@sha256:[0-9a-f]{64}",
            image,
        )
        if not match:
            raise ValueError(
                f"base-image-{device} must pin SGLang {image_tag}, {device} and a digest"
            )
        matrix.append({"device": device, "cann": match[1]})
    if matrix[0]["cann"] != matrix[1]["cann"]:
        raise ValueError("A3 and 950 must use the same CANN release")
    matrix.append({"device": "910b", "cann": matrix[0]["cann"]})
    return config, matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--get",
        choices=[
            "sglang-version",
            "sglang-base-ref",
            "kernel-a2-release-url",
            "kernel-a2-sha256",
            "base-image-a3",
            "base-image-950",
        ],
    )
    modes.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    config, matrix = read_config()
    if args.get:
        config_value = config[args.get]
        if args.get == "kernel-a2-sha256" and not re.fullmatch(
            r"[0-9a-f]{64}", config_value
        ):
            raise ValueError("kernel-a2-sha256 must be a SHA-256 digest")
        else:
            print(config_value)
    elif args.matrix:
        print(json.dumps({"include": matrix}))


if __name__ == "__main__":
    main()
