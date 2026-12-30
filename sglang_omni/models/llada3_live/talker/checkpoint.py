# SPDX-License-Identifier: Apache-2.0
"""Hugging Face checkpoint contract for the 28-layer Talker and 4+15 temporal MTP."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn

from sglang_omni.models.weight_loader import load_safetensors_single

TALKER_LAYERS = 28
TEMPORAL_LAYERS = 19
MAX_CACHE_FRAMES = 8192
MAX_PREFIX_TOKENS = 128
MAX_TEXT_TOKENS = 4096


def keys(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i}_{side}" for i in range(n) for side in ("k", "v")]


TALKER_PAST = keys("talker_past", TALKER_LAYERS)
TALKER_PRESENT = keys("talker_present", TALKER_LAYERS)
MTP_PAST = keys("mtp_past", TEMPORAL_LAYERS)
MTP_PRESENT = keys("mtp_present", TEMPORAL_LAYERS)


def waveform_states() -> list[tuple[str, list[int]]]:
    states = [(name, [1, 16, 72, 64]) for name in keys("past_kv", 8)]
    conv = [(512, 2)] + [(1024, 6)] * 3
    overlap = []
    for i, stride in enumerate((8, 5, 4, 3)):
        channels = 768 >> i
        conv.extend((channels, n) for n in (6, 18, 54))
        overlap.append((f"transconv_overlap_{i}", [1, channels, stride]))
    conv.append((96, 6))
    return (
        states
        + [(f"conv_state_{i}", [1, c, n]) for i, (c, n) in enumerate(conv)]
        + overlap
    )


def signature(stage: str) -> tuple[list[str], list[str]]:
    rope = ["rope_cos", "rope_sin"]
    if stage == "talker":
        return ["input_embeds", "attention_bias"] + rope + TALKER_PAST, [
            "hidden",
            "logits0",
        ] + TALKER_PRESENT
    elif stage != "acoustic":
        raise ValueError(stage)
    else:
        states = [name for name, _ in waveform_states()]
    inputs = [
        "hidden",
        "codec0",
        "detail",
        "inv_temp",
        "sub_gumbel",
        "positions",
        "past_positions",
        "past_valid",
        "cache_position",
        "c2w_attention_bias",
    ]
    outputs = ["feedback", "next_detail", "wav"]
    return (
        inputs + rope + MTP_PAST + ["c2w_" + k for k in states],
        outputs + MTP_PRESENT + ["c2w_new_" + k for k in states],
    )


def require(
    config: Mapping[str, object], **fields: int | float | str | list[int] | list[str]
) -> None:
    for name, value in fields.items():
        if config.get(name) != value:
            raise ValueError(
                f"Unsupported {name}: expected {value}, got {config.get(name)}"
            )
        else:
            pass


class Checkpoint:
    def __init__(self, root: Path) -> None:
        config = self.config = json.loads((root / "config.json").read_text())
        require(
            config,
            model_type="llada3_live_talker",
            architectures=["LLaDA3LiveTalkerForConditionalGeneration"],
            sample_rate=24000,
            samples_per_frame=1920,
        )
        self.talker = config["talker_config"]
        self.speakers = config["speakers"]
        self.mtp = config["mtp_config"]
        self.feedback = config["feedback_codebooks"]
        if not self.speakers or self.feedback not in (2, 16):
            raise ValueError("Expected a speaker table and 2 or 16 feedback codebooks")
        else:
            pass
        require(
            self.mtp,
            backbone_dim=2048,
            dim=1024,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            num_codebooks=16,
            vocab_size=2048,
            shared_layers=4,
            norm_eps=1e-6,
            rope_theta=1e6,
            attention_gate=True,
            residual_stream=True,
        )
        require(
            self.talker,
            num_hidden_layers=28,
            hidden_size=2048,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            rope_theta=1e6,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            codec_eos_token_id=2150,
            vocab_size=3072,
        )
        require(config, tts_pad_token_id=151671)
        require(
            config["decoder_config"],
            num_hidden_layers=8,
            head_dim=64,
            rope_theta=10000,
            num_quantizers=16,
            sliding_window=72,
            upsample_rates=[8, 5, 4, 3],
            upsampling_ratios=[2, 2],
        )
        for file in (
            root / "model.safetensors",
            root / "tokenizer.json",
            root / "tokenizer_config.json",
        ):
            if not file.is_file():
                raise FileNotFoundError(file)
            else:
                pass

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        # note (SolarisAdams): MTP, feedback and the speech decoder are siblings of talker in the checkpoint.
        self.weights = {
            name.removeprefix("talker."): value
            for name, value in load_safetensors_single(root, "").items()
        }

    def select(self, *prefixes: str) -> dict[str, torch.Tensor]:
        # note (SolarisAdams): Keep the large embedding in checkpoint precision. Only its projected rows need FP32.
        return {
            name: value if name == "model.text_embedding.weight" else value.float()
            for name, value in self.weights.items()
            if name.startswith(prefixes)
        }

    def decoder_weights(self) -> dict[str, torch.Tensor]:
        # note (SolarisAdams): Match the BF16 load followed by FP32 export used by the training runtime.
        return {
            k.removeprefix("speech_decoder."): value.bfloat16().float()
            for k, value in self.weights.items()
            if k.startswith("speech_decoder.")
        }

    @torch.inference_mode()
    def conditioning(
        self, embedding: nn.Module
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        ids = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        ).ids
        if len(ids) != 3:
            raise ValueError("Unexpected assistant role tokenization")
        else:
            pass
        role = embedding(torch.tensor([ids]))
        start, end, pad = embedding(
            torch.tensor(
                [[self.config["tts_" + s + "_token_id"] for s in ("bos", "eos", "pad")]]
            )
        ).split(1, 1)
        codec = self.weights["model.codec_embedding.weight"].float()
        tc = self.talker
        result = {
            "pad": pad,
            "eos": end,
            "codec_bos": codec[tc["codec_bos_id"]].reshape(1, 1, -1),
        }
        for speaker, spec in self.speakers.items():
            for lang in ("chinese", "english", "auto"):
                middle = [tc["codec_think_bos_id"]]
                if lang == "auto":
                    control = [tc["codec_nothink_id"]] + middle
                else:
                    control = (
                        [tc["codec_think_id"]]
                        + middle
                        + [tc["codec_language_id"][lang]]
                    )
                control.extend((tc["codec_think_eos_id"], int(spec["id"])))
                header = torch.cat(
                    (
                        role,
                        codec[control][None] + pad,
                        codec[tc["codec_pad_id"]] + start,
                    ),
                    1,
                )
                result[f"header_{speaker.lower()}_{lang}"] = header
        return {k: v.clone().contiguous() for k, v in result.items()}, codec[
            2158
        ].clone()
