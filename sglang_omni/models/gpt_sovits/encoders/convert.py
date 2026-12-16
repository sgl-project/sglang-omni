# SPDX-License-Identifier: Apache-2.0
"""Export the BERT, HuBERT and speaker verification checkpoints."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import torch

from sglang_omni.models.gpt_sovits.encoders.speaker_verification import ERes2NetV2Config
from sglang_omni.models.gpt_sovits.sovits.config import (
    SPEAKER_EMBEDDING_VERSIONS,
    SoVITSVersion,
)
from sglang_omni.models.gpt_sovits.sovits.convert import write_weights

# note (XXXXRT666): the text-to-semantic model reads hidden_states[-3] of the 24-layer BERT, the output of layer 22
BERT_USED_LAYERS = 22
SPEAKER_VERIFICATION_CHECKPOINT = "sv/pretrained_eres2netv2w24s4ep4.ckpt"
SPEAKER_VERIFICATION_CONFIG = ERes2NetV2Config(
    base_width=24,
    scale=4,
    expansion=4,
    blocks_per_stage=[3, 4, 6, 3],
    stem_channels=64,
    mel_bins=80,
)


def export_encoder_checkpoints(
    pretrained_directory: Path, sovits_version: SoVITSVersion, output_directory: Path
) -> None:
    """Write bert/, hubert/ and, for v2Pro and v2ProPlus, speaker_verification/."""
    bert_source = pretrained_directory / "chinese-roberta-wwm-ext-large"
    used_prefixes = ("bert.embeddings.",) + tuple(
        f"bert.encoder.layer.{index}." for index in range(BERT_USED_LAYERS)
    )
    bert_state = torch.load(
        bert_source / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    bert_config = json.loads((bert_source / "config.json").read_text(encoding="utf-8"))
    bert_config.pop("_name_or_path", None)
    bert_config["architectures"] = ["BertModel"]
    bert_config["num_hidden_layers"] = BERT_USED_LAYERS
    write_weights(
        output_directory / "bert",
        {
            name.removeprefix("bert."): tensor
            for name, tensor in bert_state.items()
            if name.startswith(used_prefixes) and name != "bert.embeddings.position_ids"
        },
        bert_config,
    )
    shutil.copyfile(
        bert_source / "tokenizer.json", output_directory / "bert" / "tokenizer.json"
    )

    hubert_source = pretrained_directory / "chinese-hubert-base"
    hubert_config = json.loads(
        (hubert_source / "config.json").read_text(encoding="utf-8")
    )
    hubert_config.pop("_name_or_path", None)
    write_weights(
        output_directory / "hubert",
        torch.load(
            hubert_source / "pytorch_model.bin", map_location="cpu", weights_only=True
        ),
        hubert_config,
    )

    if sovits_version in SPEAKER_EMBEDDING_VERSIONS:
        speaker_state = torch.load(
            pretrained_directory / SPEAKER_VERIFICATION_CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )
        # note (XXXXRT666): the embedding head (seg_1) is unused, and the stored batch counters are fp16 infinities
        write_weights(
            output_directory / "speaker_verification",
            {
                name: tensor
                for name, tensor in speaker_state.items()
                if not name.startswith("seg_1.")
                and not name.endswith(".num_batches_tracked")
            },
            dataclasses.asdict(SPEAKER_VERIFICATION_CONFIG),
        )
    else:
        pass
