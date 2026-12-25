# SPDX-License-Identifier: Apache-2.0
"""Convert a SoVITS V5 checkpoint and its vocoder to sovits/ and vocoder/ safetensors directories."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from sglang_omni.models.gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.convert import (
    fold_weight_norm,
    load_training_checkpoint,
    write_weights,
)
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import (
    SoVITSV5Config,
    SoVITSV5Synthesizer,
)
from sglang_omni.models.gpt_sovits.sovits_v5.vocoder import VocoderConfig

VOCODER_PREFIX = "vocoder."
WEIGHT_NORM_SUFFIXES = ("", "_g", "_v")
REPORTED_TENSOR_NAMES = 4
# note (XXXXRT666): inference never reads the mel and prior projections, the codebook training statistics or the stored rotary frequencies
UNUSED_CHECKPOINT_TENSORS = frozenset(
    {
        "linear_mel.weight",
        "linear_mel.bias",
        "enc_p.proj.weight",
        "enc_p.proj.bias",
        "quantizer.vq.layers.0._codebook.cluster_size",
        "quantizer.vq.layers.0._codebook.embed_avg",
        "quantizer.vq.layers.0._codebook.inited",
        "cfm.estimator.rotary_embed.inv_freq",
    }
)
# note (XXXXRT666): v5dev and v5turbo share one architecture, so the released files are told apart by the MD5 of their first 8 KiB
RELEASED_CHECKPOINT_HASH_BYTES = 8192
RELEASED_CHECKPOINT_VERSIONS: dict[str, SoVITSVersion] = {
    "c4ce1f839a0d271e41963f9fb16ade76": "v5dev",
    "6bc5cb2a195cc8ec22b2e723cd4d6f47": "v5turbo",
}


def convert_weights(
    weights: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    unused_names: frozenset[str],
    checkpoint_path: Path,
) -> dict[str, torch.Tensor]:
    """Fold the expected tensors out of weights; any other tensor outside unused_names means a different model."""
    read_names = {
        f"{name}{suffix}" for name in expected for suffix in WEIGHT_NORM_SUFFIXES
    }
    unread_names = sorted(weights.keys() - read_names - unused_names)
    if unread_names:
        raise ValueError(
            f"{checkpoint_path} holds {len(unread_names)} tensors the V5 model does not have, so it is not a V5 checkpoint: {unread_names[:REPORTED_TENSOR_NAMES]}"
        )
    else:
        pass
    return fold_weight_norm(weights, expected, checkpoint_path)


def export_sovits_v5_checkpoint(
    checkpoint_path: Path,
    vocoder_path: Path,
    version: SoVITSVersion,
    output_directory: Path,
) -> None:
    """Write output_directory/sovits and output_directory/vocoder: weight norm folded to float32, other tensors in their stored dtype, unused ones dropped."""
    with checkpoint_path.open("rb") as checkpoint_file:
        checkpoint_hash = hashlib.md5(
            checkpoint_file.read(RELEASED_CHECKPOINT_HASH_BYTES),
            usedforsecurity=False,
        ).hexdigest()
    released_version = RELEASED_CHECKPOINT_VERSIONS.get(checkpoint_hash)
    if version not in FLOW_MATCHING_VERSIONS:
        raise ValueError(f"version {version!r} is not one of {FLOW_MATCHING_VERSIONS}")
    elif released_version is not None and released_version != version:
        raise ValueError(
            f"{checkpoint_path} is the released {released_version} checkpoint, not {version}"
        )
    else:
        pass
    checkpoint = load_training_checkpoint(checkpoint_path)
    if checkpoint.is_lora:
        raise ValueError(
            f"{checkpoint_path} is a LoRA fine-tune; merge it into the {version} base checkpoint first"
        )
    else:
        pass
    data_config = checkpoint.data_config
    model_config = checkpoint.model_config
    config = SoVITSV5Config(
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
        gin_channels=model_config["gin_channels"],
    )
    vocoder_config = VocoderConfig()
    vocoder_weights = torch.load(vocoder_path, map_location="cpu", weights_only=True)

    with torch.device("meta"):
        expected = SoVITSV5Synthesizer(config, vocoder_config).state_dict()
    sovits_expected = {
        name: tensor
        for name, tensor in expected.items()
        if not name.startswith(VOCODER_PREFIX)
    }
    vocoder_expected = {
        name.removeprefix(VOCODER_PREFIX): tensor
        for name, tensor in expected.items()
        if name.startswith(VOCODER_PREFIX)
    }
    write_weights(
        output_directory / "sovits",
        convert_weights(
            checkpoint.weights,
            sovits_expected,
            UNUSED_CHECKPOINT_TENSORS,
            checkpoint_path,
        ),
        asdict(config),
    )
    write_weights(
        output_directory / "vocoder",
        convert_weights(vocoder_weights, vocoder_expected, frozenset(), vocoder_path),
        asdict(vocoder_config),
    )
