# SPDX-License-Identifier: Apache-2.0
"""Convert a SoVITS training checkpoint to sovits/config.json and sovits/model.safetensors."""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.gpt_sovits.sovits.config import (
    VITS_DECODER_VERSIONS,
    SoVITSConfig,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.synthesizer import SoVITSSynthesizer

# note (XXXXRT666): fine-tuned v2Pro, v2ProPlus and V5 LoRA checkpoints replace the zip magic with a two-byte version tag
ZIP_MAGIC = b"PK"
# note (XXXXRT666): fine-tuned checkpoints pickle their config as the training script's hyperparameter class
TRAINING_HYPERPARAMETERS_GLOBAL = "utils.HParams"


class TrainingHyperparameters:
    """Allowlisted stand-in for the pickled training config; nested sections read like dicts."""

    def __getitem__(self, name: str) -> TrainingConfigValue:
        return self.__dict__[name]


TrainingConfigValue = (
    TrainingHyperparameters
    | int
    | float
    | str
    | list[int]
    | list[float]
    | list[list[int]]
    | None
)
ConvertedConfigValue = (
    str
    | int
    | float
    | bool
    | list[str]
    | list[int]
    | list[float]
    | list[list[int]]
    | None
)


@dataclass(kw_only=True)
class TrainingCheckpoint:
    """The parts of a SoVITS training checkpoint that conversion reads."""

    weights: dict[str, torch.Tensor]
    data_config: TrainingHyperparameters | dict[str, TrainingConfigValue]
    model_config: TrainingHyperparameters | dict[str, TrainingConfigValue]
    is_lora: bool


def load_training_checkpoint(checkpoint_path: Path) -> TrainingCheckpoint:
    """Load a pretrained or fine-tuned SoVITS checkpoint without unpickling arbitrary classes."""
    checkpoint_bytes = bytearray(checkpoint_path.read_bytes())
    checkpoint_bytes[: len(ZIP_MAGIC)] = ZIP_MAGIC
    with torch.serialization.safe_globals(
        [(TrainingHyperparameters, TRAINING_HYPERPARAMETERS_GLOBAL)]
    ):
        checkpoint = torch.load(
            io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True
        )
    return TrainingCheckpoint(
        weights=checkpoint["weight"],
        data_config=checkpoint["config"]["data"],
        model_config=checkpoint["config"]["model"],
        is_lora="lora_rank" in checkpoint,
    )


def fold_weight_norm(
    weights: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    checkpoint_path: Path,
) -> dict[str, torch.Tensor]:
    """Pick every expected tensor from weights, folding weight_g and weight_v pairs into one weight."""
    folded: dict[str, torch.Tensor] = {}
    for name, expected_tensor in expected.items():
        if name in weights:
            tensor = weights[name]
        elif f"{name}_v" in weights:
            direction = weights[f"{name}_v"].float()
            magnitude = weights[f"{name}_g"].float()
            norm = torch.linalg.vector_norm(
                direction, dim=tuple(range(1, direction.dim())), keepdim=True
            )
            tensor = direction * (magnitude / norm)
        else:
            raise ValueError(f"{checkpoint_path} has no weights for {name}")
        if tensor.shape != expected_tensor.shape:
            raise ValueError(
                f"{checkpoint_path}: {name} has shape {tuple(tensor.shape)}, expected {tuple(expected_tensor.shape)}"
            )
        else:
            pass
        folded[name] = tensor
    return folded


def write_weights(
    directory: Path,
    weights: dict[str, torch.Tensor],
    config_values: dict[str, ConvertedConfigValue],
) -> None:
    """Write directory/model.safetensors and directory/config.json."""
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.contiguous() for name, tensor in weights.items()},
        directory / "model.safetensors",
        metadata={"format": "pt"},
    )
    (directory / "config.json").write_text(
        json.dumps(config_values, indent=2) + "\n", encoding="utf-8"
    )


def export_sovits_checkpoint(
    checkpoint_path: Path, version: SoVITSVersion, output_directory: Path
) -> None:
    """Write output_directory/sovits with weight norm folded and the training-only posterior encoder dropped."""
    if version not in VITS_DECODER_VERSIONS:
        raise ValueError(f"version {version!r} is not one of {VITS_DECODER_VERSIONS}")
    else:
        pass
    checkpoint = load_training_checkpoint(checkpoint_path)
    data_config = checkpoint.data_config
    model_config = checkpoint.model_config
    weights = checkpoint.weights
    config = SoVITSConfig(
        version=version,
        sampling_rate=data_config["sampling_rate"],
        filter_length=data_config["filter_length"],
        hop_length=data_config["hop_length"],
        win_length=data_config["win_length"],
        inter_channels=model_config["inter_channels"],
        hidden_channels=model_config["hidden_channels"],
        filter_channels=model_config["filter_channels"],
        n_heads=model_config["n_heads"],
        n_layers=model_config["n_layers"],
        kernel_size=model_config["kernel_size"],
        resblock_kernel_sizes=model_config["resblock_kernel_sizes"],
        resblock_dilation_sizes=model_config["resblock_dilation_sizes"],
        upsample_rates=model_config["upsample_rates"],
        upsample_initial_channel=model_config["upsample_initial_channel"],
        upsample_kernel_sizes=model_config["upsample_kernel_sizes"],
        gin_channels=model_config["gin_channels"],
    )
    if model_config["resblock"] != "1":
        raise ValueError(
            f"{checkpoint_path} uses resblock {model_config['resblock']!r}; only '1' is supported"
        )
    elif ("sv_emb.weight" in weights) != config.uses_speaker_embedding:
        raise ValueError(
            f"{checkpoint_path} does not match version {version}: v2Pro and v2ProPlus checkpoints, and only they, hold sv_emb"
        )
    else:
        pass

    with torch.device("meta"):
        expected = SoVITSSynthesizer(config).state_dict()
    write_weights(
        output_directory / "sovits",
        {
            name: tensor.float()
            for name, tensor in fold_weight_norm(
                weights, expected, checkpoint_path
            ).items()
        },
        asdict(config),
    )
