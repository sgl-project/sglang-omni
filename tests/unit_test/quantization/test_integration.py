# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the Omni quantization adapters in model_worker."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from torch import nn

from sglang_omni.models.qwen3_omni.components.talker import Qwen3OmniTalker


def make_model_config(
    architecture: str, quantization_config: object
) -> SimpleNamespace:
    hf_config = SimpleNamespace(
        architectures=[architecture],
        quantization_config=quantization_config,
    )
    return SimpleNamespace(hf_config=hf_config)


class TestApplyOmniQuantizationAdapters:
    """Tests for model_worker._apply_omni_quantization_adapters."""

    def test_auto_round_triggers_stage_normalization(self) -> None:
        from sglang_omni.model_runner import model_worker

        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        model_worker.apply_omni_quantization_adapters(model_config)

        # Stage prefix must be stripped for SGLang's AutoRoundConfig matching.
        assert quant_config["block_name_to_quantize"] == "model.layers"

    def test_fp8_does_not_normalize_block_names(self) -> None:
        from sglang_omni.model_runner import model_worker

        quant_config = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            # An unrelated field that must not be rewritten.
            "block_name_to_quantize": "thinker.model.layers",
        }
        model_config = make_model_config("Qwen3OmniTalker", quant_config)

        model_worker.apply_omni_quantization_adapters(model_config)

        # FP8 does not use stage-local block-name matching; leave it untouched.
        assert quant_config["block_name_to_quantize"] == "thinker.model.layers"

    def test_no_quantization_is_noop(self) -> None:
        from sglang_omni.model_runner import model_worker

        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", None)

        # Must not raise.
        model_worker.apply_omni_quantization_adapters(model_config)

    def test_awq_minicpmo_talker_rewrites_exclusion(self) -> None:
        from sglang_omni.model_runner import model_worker

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["tts", "lm_head"],
        }
        model_config = make_model_config("MiniCPMOTalkerForCausalLM", quant_config)

        model_worker.apply_omni_quantization_adapters(model_config)

        # The stage-root rewrite runs at the adapter entry, whatever the quant
        # method, so the talker's checkpoint-prefix exclusion names its runtime
        # stripped model. decoder root when SGLang builds the AWQ layer
        # dispatch (#4665).
        assert quant_config["modules_to_not_convert"] == ["model", "lm_head"]
        assert quant_config["quant_method"] == "awq"


TALKER_FUSED_LAYERS = (
    "model.layers.0.self_attn.qkv_proj",
    "model.layers.0.mlp.shared_expert.gate_up_proj",
    "code_predictor.model.layers.0.self_attn.qkv_proj",
    "code_predictor.model.layers.0.mlp.gate_up_proj",
)
TALKER_CHECKPOINT_SHARDS = [
    f"talker.{layer}.{shard}"
    for layer, shards in (
        ("model.layers.0.self_attn", ("q_proj", "k_proj", "v_proj")),
        ("model.layers.0.mlp.shared_expert", ("gate_proj", "up_proj")),
        ("code_predictor.model.layers.0.self_attn", ("q_proj", "k_proj", "v_proj")),
        ("code_predictor.model.layers.0.mlp", ("gate_proj", "up_proj")),
    )
    for shard in shards
]
TALKER_EXPERT_SHARDS = [
    f"talker.model.layers.0.mlp.experts.0.{shard}"
    for shard in ("gate_proj", "up_proj", "down_proj")
]


def build_talker_quant_config(ignore: list[str]) -> CompressedTensorsConfig:
    """Builds the talker's W4A16 compressed-tensors config the way SGLang's model loader does."""
    quant_config = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 32,
                    },
                    "input_activations": None,
                }
            },
            "ignore": ignore,
            "packed_modules_mapping": getattr(
                Qwen3OmniTalker, "packed_modules_mapping", {}
            ),
        }
    )
    quant_config.apply_weight_name_mapper(Qwen3OmniTalker.hf_to_sglang_mapper)
    return quant_config


class TestTalkerCompressedTensorsIgnoreList:
    """Talker layers a W4A16 checkpoint keeps in bf16 must load unquantized."""

    @pytest.mark.parametrize(
        "ignore",
        [
            TALKER_CHECKPOINT_SHARDS + TALKER_EXPERT_SHARDS,
            ["re:.*qkv_proj$", "re:.*gate_up_proj$", *TALKER_EXPERT_SHARDS],
            [
                "self_attn.qkv_proj",
                "mlp.shared_expert.gate_up_proj",
                "mlp.gate_up_proj",
                *TALKER_EXPERT_SHARDS,
            ],
        ],
        ids=["checkpoint_shards", "fused_name_regex", "fused_name_suffix"],
    )
    def test_listed_talker_layers_resolve_to_bf16(self, ignore: list[str]) -> None:
        """Shard-name rules left the fused layers W4A16, and a packed mapping broke fused-name rules."""
        quant_config = build_talker_quant_config(ignore)

        for layer_name in TALKER_FUSED_LAYERS:
            assert quant_config.get_scheme_dict(nn.Linear(1, 1), layer_name) is None
        assert (
            quant_config.get_moe_scheme(
                nn.Linear(1, 1), layer_name="model.layers.0.mlp.experts"
            )
            is None
        )
        assert (
            quant_config.get_scheme_dict(
                nn.Linear(1, 1), "model.layers.0.self_attn.o_proj"
            )
            is not None
        )

    def test_fused_name_rule_leaves_the_experts_quantized(self) -> None:
        """A gate_up_proj rule names no expert shard, so the experts keep the W4A16 scheme."""
        quant_config = build_talker_quant_config(["re:.*gate_up_proj$"])

        assert (
            quant_config.get_scheme_dict(
                nn.Linear(1, 1), "model.layers.0.mlp.shared_expert.gate_up_proj"
            )
            is None
        )
        assert (
            quant_config.get_moe_scheme(
                nn.Linear(1, 1), layer_name="model.layers.0.mlp.experts"
            )
            is not None
        )
