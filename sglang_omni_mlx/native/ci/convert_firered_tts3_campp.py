# SPDX-License-Identifier: Apache-2.0
"""Convert FireRedTTS3-Base's CAM++ speaker encoder to native MLX names and layout.

Writes campp/model.safetensors beside the checkpoint's campplus_voxceleb.bin:

    uv run --with torch --with safetensors --with numpy \\
        python ci/convert_firered_tts3_campp.py MODEL_DIRECTORY
"""

import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

NATIVE_NAMES = (
    (
        r"^xvector\.block(\d+)\.tdnnd(\d+)\.",
        lambda match: f"blocks.{int(match[1]) - 1}.layers.{int(match[2]) - 1}.",
    ),
    (r"^xvector\.transit(\d+)\.", lambda match: f"transits.{int(match[1]) - 1}."),
    (r"^xvector\.", ""),
    (r"nonlinear(\d?)\.batchnorm\.", r"nonlinear\1.0."),
)


def convert(model_directory: Path) -> Path:
    source = model_directory / "campp" / "campplus_voxceleb.bin"
    destination = model_directory / "campp" / "model.safetensors"
    weights: dict[str, torch.Tensor] = {}
    for name, weight in torch.load(
        source, map_location="cpu", weights_only=True
    ).items():
        if name.endswith(".num_batches_tracked"):
            continue
        else:
            pass
        for pattern, replacement in NATIVE_NAMES:
            name = re.sub(pattern, replacement, name)
        if weight.ndim >= 3:
            # note (XXXXRT666): MLX convolutions keep the input channels last.
            weight = weight.movedim(1, -1)
        else:
            pass
        weights[name] = weight.float().contiguous()
    save_file(weights, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_directory", type=Path)
    print(convert(parser.parse_args().model_directory))


if __name__ == "__main__":
    main()
else:
    pass
