# SPDX-License-Identifier: Apache-2.0
"""SenseVoiceSmall encoder and greedy CTC decoding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from sglang_omni.modules.sanm import SANMEncoder, sanm_mask_from_lengths

LANGUAGE_IDS = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12}
FIRST_TAG_ID = 24884
VOCAB_SIZE = 25055


@dataclass(frozen=True)
class Utterance:
    features: torch.Tensor
    language: str
    use_itn: bool

    def query_ids(self) -> list[int]:
        # note (Haoyang Ping): The prefix conditions language, emotion, acoustic events and inverse text normalization.
        return [LANGUAGE_IDS[self.language], 1, 2, 14 if self.use_itn else 15]


def collapse_ctc(frame_ids: list[int]) -> list[int]:
    """A blank between repeated labels keeps both occurrences."""
    return [label for label, _ in groupby(frame_ids) if label != 0]


def encoder_key(name: str) -> str:
    if name.startswith("encoder.encoders0.0."):
        return name.replace("encoders0.0.", "layers.0.")
    elif name.startswith(("encoder.encoders.", "encoder.tp_encoders.")):
        _, group, index, suffix = name.split(".", 3)
        offset = 1 if group == "encoders" else 50
        return f"encoder.layers.{int(index) + offset}.{suffix}"
    elif name.startswith("encoder.after_norm."):
        return name.replace("after_norm.", "layers.49.final_layernorm.")
    elif name.startswith("encoder.tp_norm."):
        return name.replace("tp_norm.", "layers.69.final_layernorm.")
    else:
        return name


def convert_weights(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map the two SAN-M stacks to the common encoder without copying QKV."""
    weights = {}
    replacements = {
        "ctc.ctc_lo.": "ctc.",
        "self_attn.linear_out.": "self_attn.o_proj.",
        "self_attn.fsmn_block.": "self_attn.fsmn.conv.",
        "feed_forward.w_1.": "mlp.fc1.",
        "feed_forward.w_2.": "mlp.fc2.",
        "norm1.": "input_layernorm.",
        "norm2.": "post_attention_layernorm.",
    }
    for name, value in state.items():
        name = encoder_key(name)
        if "self_attn.linear_q_k_v." in name:
            for projection, part in zip(("q", "k", "v"), value.chunk(3), strict=True):
                weights[name.replace("linear_q_k_v", f"{projection}_proj")] = part
        else:
            for source, target in replacements.items():
                name = name.replace(source, target)
            weights[name] = value
    return weights


class SenseVoiceSmall(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 560)
        self.encoder = SANMEncoder()
        self.ctc = nn.Linear(self.encoder.output_size(), VOCAB_SIZE)

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device) -> SenseVoiceSmall:
        state = torch.load(
            path / "model.pt", map_location="cpu", weights_only=True, mmap=True
        )
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(convert_weights(state), strict=True, assign=True)
        model.eval().requires_grad_(False).to(device)
        for layer in model.encoder.layers:
            layer.self_attn.stack_qkv()
        return model

    @torch.inference_mode()
    def forward(self, batch: list[Utterance]) -> list[list[int]]:
        lengths = [len(row.features) for row in batch]
        longest = max(lengths)
        order = sorted(range(len(batch)), key=lengths.__getitem__)
        saved_frames, cut = max(
            ((longest - lengths[i]) * k, k) for k, i in enumerate(order, 1)
        )
        if saved_frames < 1024 or saved_frames * 3 < len(batch) * longest:
            return self.encode_batch(batch)
        else:
            result = [[] for _ in batch]
            for group in (order[:cut], order[cut:]):
                rows = self.encode_batch([batch[i] for i in group])
                for i, row in zip(group, rows, strict=True):
                    result[i] = row
            return result

    def encode_batch(self, batch: list[Utterance]) -> list[list[int]]:
        device = self.embed.weight.device
        queries = torch.tensor([row.query_ids() for row in batch], device=device)
        features = pad_sequence([row.features for row in batch], batch_first=True)
        inputs = torch.cat([self.embed(queries), features.to(device)], dim=1)
        lengths = [len(row.features) + queries.shape[1] for row in batch]
        if min(lengths) == inputs.shape[1]:
            mask = None
        else:
            mask = sanm_mask_from_lengths(
                torch.tensor(lengths, device=device),
                inputs.shape[1],
                dtype=inputs.dtype,
                device=device,
            )
        hidden = self.encoder(inputs, mask)
        # note (Haoyang Ping): Avoid projecting padding through the 25k-class CTC head or sending logits to the host.
        valid = torch.cat(
            [row[:length] for row, length in zip(hidden, lengths, strict=True)]
        )
        ids = self.ctc(valid).argmax(-1).cpu()
        return [row.tolist() for row in ids.split(lengths)]
