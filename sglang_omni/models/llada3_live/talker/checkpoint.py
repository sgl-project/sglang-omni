# SPDX-License-Identifier: Apache-2.0
"""Hugging Face checkpoint contract for the 28-layer Talker and 4+15 temporal MTP."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

from sglang_omni.models.llada3_live.talker.graphs import (
    Acoustic,
    Prefix,
    Talker,
    TextEmbedding,
    WaveDecoder,
)

TALKER_LAYERS = 28
TEMPORAL_LAYERS = 19
MAX_CACHE_FRAMES = 8192
MAX_PREFIX_TOKENS = 128
MAX_TEXT_TOKENS = 4096
STAGES = ("text_embedding", "mtp_prefix", "talker", "acoustic")


def keys(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i}_{side}" for i in range(n) for side in ("k", "v")]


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
    if stage == "text_embedding":
        return ["text_ids"], ["text_values"]
    else:
        pass
    if stage == "mtp_prefix":
        return ["prefix_hidden", "prefix_positions"] + rope, keys(
            "mtp_present", TEMPORAL_LAYERS
        )
    else:
        pass
    if stage == "talker":
        return ["input_embeds", "attention_bias"] + rope + keys(
            "talker_past", TALKER_LAYERS
        ), [
            "hidden",
            "logits0",
        ] + keys(
            "talker_present", TALKER_LAYERS
        )
    else:
        pass
    if stage != "acoustic":
        raise ValueError(stage)
    else:
        pass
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
    outputs = ["full_codec", "feedback", "next_detail", "wav"]
    return (
        inputs
        + rope
        + keys("mtp_past", TEMPORAL_LAYERS)
        + ["c2w_" + k for k in states],
        outputs
        + keys("mtp_present", TEMPORAL_LAYERS)
        + ["c2w_new_" + k for k in states],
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
        self.root = self.tokenizer = Path(root)
        self.weights = self.root / "model.safetensors"
        config = self.config = json.loads((self.root / "config.json").read_text())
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
            self.weights,
            self.tokenizer / "tokenizer.json",
            self.tokenizer / "tokenizer_config.json",
        ):
            if not file.is_file():
                raise FileNotFoundError(file)
            else:
                pass

    def graph(
        self,
        stage: str,
        shared: dict[str, torch.Tensor],
        *,
        classes: dict[str, type[nn.Module]],
    ) -> nn.Module:
        if stage not in STAGES:
            raise ValueError(stage)
        else:
            pass
        selected = {
            "text_embedding": ("model.text_embedding.", "text_projection."),
            "talker": ("codec_head.", "model.layers.", "model.norm."),
            "mtp_prefix": ("mtp.shared.", "mtp.residual.", "mtp.hidden_projection."),
            "acoustic": ("mtp.", "feedback.", "model.codec_embedding."),
        }[stage]
        params = {}
        with safe_open(self.weights, framework="pt") as f:
            for key in f.keys():
                name = key.removeprefix("talker.")
                if name.startswith(selected):
                    if name in shared:
                        params[name] = shared[name]
                    else:
                        value = f.get_tensor(key)
                        params[name] = (
                            value
                            if name == "model.text_embedding.weight"
                            else value.float()
                        )
                        if name.startswith("mtp."):
                            shared[name] = params[name]
                        else:
                            pass
                else:
                    pass
        if stage == "acoustic":
            with safe_open(self.weights, framework="pt") as f:
                # note (SolarisAdams): Match the BF16 load followed by FP32 export used by the training runtime.
                weights = {
                    k.removeprefix("speech_decoder."): f.get_tensor(k)
                    .bfloat16()
                    .float()
                    for k in f.keys()
                    if k.startswith("speech_decoder.")
                }
            return classes.get(stage, Acoustic)(
                params, WaveDecoder(weights), self.feedback
            ).eval()
        else:
            pass
        cls = {
            "text_embedding": TextEmbedding,
            "talker": Talker,
            "mtp_prefix": Prefix,
        }[stage]
        return classes.get(stage, cls)(params).eval()

    @torch.inference_mode()
    def conditioning(
        self, embedding: nn.Module
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        tokenizer = Tokenizer.from_file(str(self.tokenizer / "tokenizer.json"))
        ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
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
        with safe_open(self.weights, framework="pt") as f:
            codec = f.get_tensor("talker.model.codec_embedding.weight").float()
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
