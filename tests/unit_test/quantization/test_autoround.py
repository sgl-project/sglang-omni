# SPDX-License-Identifier: Apache-2.0
"""Tests for stage-local checkpoint name normalization (e.g. AutoRound)."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from sglang_omni.quantization import (
    needs_quant_config_normalization,
    normalize_quant_config,
)


def make_model_config(
    architecture: str | None,
    quantization_config: object,
) -> SimpleNamespace:
    """Build a minimal model_config stub for normalization tests."""
    hf_config = SimpleNamespace(
        architectures=[architecture] if architecture is not None else [],
        quantization_config=quantization_config,
    )
    return SimpleNamespace(hf_config=hf_config)


class TestNeedsStageLocalNormalization:
    """Tests for the needs_quant_config_normalization dispatch."""

    def test_true_for_underscore_variant(self) -> None:
        assert needs_quant_config_normalization({"quant_method": "auto_round"})


class TestNormalizeStageLocalCheckpointConfig:
    """Tests for stripping the stage prefix from block names / extra_config."""

    def test_strips_talker_prefix_from_block_names(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "talker.model.layers",
        }
        model_config = make_model_config("Qwen3OmniTalker", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == "model.layers"

    def test_asr_architecture_strips_thinker_prefix(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
        }
        model_config = make_model_config(
            "Qwen3ASRForConditionalGeneration", quant_config
        )

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == "model.layers"

    def test_strips_prefix_from_comma_separated_list(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers,thinker.model.experts",
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == "model.layers,model.experts"

    def test_normalizes_block_name_list_input(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": ["thinker.model.layers", "model.shared"],
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == [
            "model.layers",
            "model.shared",
        ]

    def test_strips_prefix_from_extra_config_keys(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
            "extra_config": {
                r"thinker\.model\.layers\.0": {"bits": 8},
                "thinker.model.layers.1": {"bits": 4},
            },
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["extra_config"] == {
            r"model\.layers\.0": {"bits": 8},
            "model.layers.1": {"bits": 4},
        }

    def test_extra_config_prefix_anchored_at_pattern_start(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
            "extra_config": {
                # leading prefix -> should be stripped
                r"thinker\.model\.layers\.0": {"bits": 8},
                # prefix inside an alternation -> must be preserved
                r"(?:thinker|decoder)\.model\.layers\.1": {"bits": 4},
                # prefix as a substring of another name -> must be preserved
                r"thinker_audio\.model\.layers\.2": {"bits": 4},
            },
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["extra_config"] == {
            r"model\.layers\.0": {"bits": 8},
            r"(?:thinker|decoder)\.model\.layers\.1": {"bits": 4},
            r"thinker_audio\.model\.layers\.2": {"bits": 4},
        }

    def test_strips_prefix_from_leading_wildcard_pattern(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
            "extra_config": {
                r".*thinker\.model\.layers\.\d+\.mlp\.gate.*": {"bits": 8},
            },
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["extra_config"] == {
            r".*model\.layers\.\d+\.mlp\.gate.*": {"bits": 8},
        }

    def test_unknown_architecture_leaves_block_names_unchanged(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
        }
        model_config = make_model_config("SomeOtherForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == "thinker.model.layers"

    def test_normalizes_config_that_lives_only_on_nested_stage_attr(self) -> None:
        quant_config = {
            "quant_method": "auto-round",
            "block_name_to_quantize": "thinker.model.layers",
        }
        thinker_config = SimpleNamespace(quantization_config=quant_config)
        hf_config = SimpleNamespace(
            architectures=["Qwen3OmniThinkerForCausalLM"],
            thinker_config=thinker_config,
        )
        model_config = SimpleNamespace(hf_config=hf_config)

        normalize_quant_config(model_config)

        assert quant_config["block_name_to_quantize"] == "model.layers"
        assert thinker_config.quantization_config["block_name_to_quantize"] == (
            "model.layers"
        )

    def test_missing_block_name_to_quantize_is_noop(self) -> None:
        quant_config = {"quant_method": "auto-round"}
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config == {"quant_method": "auto-round"}

    def test_non_dict_quantization_config_raises(self) -> None:
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", "not-a-dict")
        with pytest.raises(TypeError, match="unsupported type"):
            normalize_quant_config(model_config)


class TestObjectShapedConfig:
    """Object-shaped quant configs are converted and written back."""

    def test_object_quant_config_converted_and_written_back(self) -> None:
        quant_config = SimpleNamespace(
            quant_method="auto-round",
            block_name_to_quantize="thinker.model.layers",
            bits=4,
        )
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert isinstance(model_config.hf_config.quantization_config, dict)
        assert model_config.hf_config.quantization_config["block_name_to_quantize"] == (
            "model.layers"
        )

    def test_object_with_to_dict_converted_and_written_back(self) -> None:
        class HasToDict:
            def __init__(self):
                self.quant_method = "auto-round"
                self.block_name_to_quantize = "thinker.model.layers"
                self.bits = 4

            def to_dict(self):
                return {
                    "quant_method": self.quant_method,
                    "block_name_to_quantize": self.block_name_to_quantize,
                    "bits": self.bits,
                }

        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", HasToDict())

        normalize_quant_config(model_config)

        assert isinstance(model_config.hf_config.quantization_config, dict)
        assert model_config.hf_config.quantization_config["block_name_to_quantize"] == (
            "model.layers"
        )

    def test_object_extra_config_normalized_when_blocks_already_stripped(self) -> None:
        quant_config = SimpleNamespace(
            quant_method="auto-round",
            block_name_to_quantize="model.layers",
            extra_config={r"thinker\.model\.layers\.0": {"bits": 8}},
        )
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert isinstance(model_config.hf_config.quantization_config, dict)
        assert model_config.hf_config.quantization_config["extra_config"] == {
            r"model\.layers\.0": {"bits": 8}
        }


class TestStageModuleExclusions:
    """Tests for rewriting modules_to_not_convert against runtime names."""

    def test_minicpmo_talker_tts_exclusion_becomes_model(self) -> None:
        from sglang_omni.quantization import rewrite_stage_module_exclusions

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["vpm", "apm", "tts", "lm_head"],
        }
        model_config = make_model_config("MiniCPMOTalkerForCausalLM", quant_config)

        assert rewrite_stage_module_exclusions(model_config) is True
        assert quant_config["modules_to_not_convert"] == [
            "vpm",
            "apm",
            "model",
            "lm_head",
        ]

    def test_stage_without_runtime_root_is_unchanged(self) -> None:
        from sglang_omni.quantization import rewrite_stage_module_exclusions

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["tts", "lm_head"],
        }
        model_config = make_model_config("Qwen3OmniTalker", quant_config)

        assert rewrite_stage_module_exclusions(model_config) is False
        assert quant_config["modules_to_not_convert"] == ["tts", "lm_head"]

    def test_dotted_prefix_entry_is_rewritten_too(self) -> None:
        from sglang_omni.quantization import normalize_stage_module_exclusions

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["tts.", "lm_head"],
        }

        assert normalize_stage_module_exclusions(quant_config, "tts.", "model") is True
        assert quant_config["modules_to_not_convert"] == ["model", "lm_head"]

    def test_rewrite_deduplicates_repeated_entries(self) -> None:
        from sglang_omni.quantization import normalize_stage_module_exclusions

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["tts", "model", "lm_head"],
        }

        assert normalize_stage_module_exclusions(quant_config, "tts.", "model") is True
        assert quant_config["modules_to_not_convert"] == ["model", "lm_head"]

    def test_talker_runtime_root_matches_decoder_weight_names(self) -> None:
        """The rewrite maps tts -> the talker decoder's runtime root; pin it.

        _STAGE_RUNTIME_ROOT_BY_ARCH names the root the MiniCPM-o talker's
        decoder layers answer to at quant-dispatch time. The talker's loader
        strips the checkpoint's tts. prefix and feeds model.* weights
        to its Llama decoder, and the Llama layer stack registers the decoder
        layers under that stripped model. root, so the exclusion must name
        it for the dispatch to skip the talker's bf16 decoder. If either the
        loader's strip rule or the layer stack's registration root changes, the
        rewrite silently stops matching and the original all-AWQ talker bug
        returns, so this test pins the mapping to the sources that define it.
        """
        import inspect
        import re

        from sglang_omni.models.minicpm_o.components import sglang_talker
        from sglang_omni.quantization import _STAGE_RUNTIME_ROOT_BY_ARCH

        runtime_root = _STAGE_RUNTIME_ROOT_BY_ARCH["MiniCPMOTalkerForCausalLM"]
        loader_source = inspect.getsource(sglang_talker.MiniCPMOTalkerForCausalLM)
        strip_pattern = re.compile(
            r"stripped\.startswith\(f?[\"']{runtime_root}\.[\"']\)".replace(
                "{runtime_root}", runtime_root
            )
        )
        assert strip_pattern.search(loader_source) is not None, (
            f"the talker loader no longer routes stripped "
            f"'{runtime_root}.*' weights into its decoder; update "
            f"_STAGE_RUNTIME_ROOT_BY_ARCH"
        )

        import sglang.srt.models.llama as sglang_llama

        stack_source = inspect.getsource(sglang_llama.LlamaModel)
        layers_pattern = re.compile(
            rf"prefix=[\"']{re.escape(runtime_root)}\.layers[\"']"
        )
        assert layers_pattern.search(stack_source) is not None, (
            f"the Llama layer stack no longer registers its decoder layers "
            f"under '{runtime_root}.layers'; update _STAGE_RUNTIME_ROOT_BY_ARCH"
        )

    def test_list_without_stage_entry_is_unchanged(self) -> None:
        from sglang_omni.quantization import normalize_stage_module_exclusions

        quant_config = {
            "quant_method": "awq",
            "modules_to_not_convert": ["vpm", "lm_head"],
        }

        assert normalize_stage_module_exclusions(quant_config, "tts.", "model") is False
        assert quant_config["modules_to_not_convert"] == ["vpm", "lm_head"]


class TestNormalizeCompressedTensorsNames:
    """Tests for stripping the stage prefix from compressed-tensors names."""

    def make_config(self, targets: list[str], ignore: list[str]) -> dict:
        return {
            "quant_method": "compressed-tensors",
            "config_groups": {"experts": {"targets": targets}},
            "ignore": ignore,
        }

    def test_compressed_tensors_triggers_normalization(self) -> None:
        assert needs_quant_config_normalization({"quant_method": "compressed-tensors"})

    @pytest.mark.parametrize(
        ("entry", "expected"),
        [
            (
                "thinker.model.layers.0.mlp.experts.0.gate_proj",
                "model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                r"re:thinker\.model\.layers\.\d+\.mlp\.experts\..*",
                r"re:model\.layers\.\d+\.mlp\.experts\..*",
            ),
            (r"re:.*thinker\.model\.layers\..*", r"re:model\.layers\..*"),
            (r"re:^thinker\.model\.layers\..*", r"re:^model\.layers\..*"),
            (r"re:(?:thinker\.)?model\.layers\..*", r"re:model\.layers\..*"),
            (r"re:thinker\.", r"re:.*"),
            (r"re:^thinker\.", r"re:^.*"),
            (r"re:.*thinker\.", r"re:.*"),
            (
                r"re:(?!(?:thinker\.)?model\.layers\.\d+\.mlp\.experts).*",
                r"re:(?!model\.layers\.\d+\.mlp\.experts).*",
            ),
            (r"re:(?!thinker\.model\.layers).*", r"re:(?!model\.layers).*"),
            (r"re:thinker\.model\.[^]|]+", r"re:model\.[^]|]+"),
            (
                r"re:(?!thinker\.model\.[^])]).*",
                r"re:(?!model\.[^])]).*",
            ),
            ("Linear", "Linear"),
        ],
    )
    def test_localizes_thinker_targets_and_ignore(
        self, entry: str, expected: str
    ) -> None:
        quant_config = self.make_config([entry], [entry])
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["config_groups"]["experts"]["targets"] == [expected]
        assert quant_config["ignore"] == [expected]

    def test_other_stage_entries_dropped_for_thinker(self) -> None:
        quant_config = self.make_config(
            [r"re:talker\.model\..*"], ["talker.model.layers.0.mlp"]
        )
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["config_groups"]["experts"]["targets"] == []
        assert quant_config["ignore"] == []

    @pytest.mark.parametrize(
        ("architecture", "entry", "expected"),
        [
            (
                "Qwen3OmniThinkerForCausalLM",
                r"re:thinker\.",
                r"re:.*",
            ),
            (
                "Qwen3OmniThinkerForCausalLM",
                r"re:talker\.",
                None,
            ),
            (
                "Qwen3OmniThinkerForCausalLM",
                r"re:(?!thinker\.).*",
                r"re:(?!.*).*",
            ),
            (
                "Qwen3OmniThinkerForCausalLM",
                r"re:(?!talker\.).*",
                r"re:.*",
            ),
            (
                "Qwen3OmniTalker",
                r"re:talker\.",
                r"re:.*",
            ),
            (
                "Qwen3OmniTalker",
                r"re:thinker\.",
                None,
            ),
            (
                "Qwen3OmniTalker",
                r"re:(?!talker\.).*",
                r"re:(?!.*).*",
            ),
            (
                "Qwen3OmniTalker",
                r"re:(?!thinker\.).*",
                r"re:.*",
            ),
        ],
    )
    def test_bare_stage_prefixes_and_exclusions(
        self, architecture: str, entry: str, expected: str | None
    ) -> None:
        quant_config = self.make_config([entry], [entry])
        model_config = make_model_config(architecture, quant_config)

        normalize_quant_config(model_config)

        localized = [] if expected is None else [expected]
        assert quant_config["config_groups"]["experts"]["targets"] == localized
        assert quant_config["ignore"] == localized

    def test_bare_active_prefix_match_semantics(self) -> None:
        quant_config = self.make_config([r"re:thinker\."], [r"re:(?!thinker\.).*"])
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        (target,) = quant_config["config_groups"]["experts"]["targets"]
        (ignore,) = quant_config["ignore"]
        assert re.match(target[3:], "model.layers.0.mlp.experts.0.gate_proj")
        assert not re.match(ignore[3:], "model.layers.0.mlp.experts.0.gate_proj")

    def test_thinker_only_checkpoint_leaves_talker_unquantized(self) -> None:
        expert = (
            r"(?:thinker\.)?model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj$"
        )
        quant_config = self.make_config([f"re:{expert}"], [f"re:(?!{expert}).*"])
        model_config = make_model_config("Qwen3OmniTalker", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["config_groups"]["experts"]["targets"] == []
        assert quant_config["ignore"] == ["re:.*"]

    def test_talker_backbone_target_excludes_code_predictor(self) -> None:
        quant_config = self.make_config(
            [r"re:.*talker\.model\.layers\.\d+\.self_attn\..*"], []
        )
        model_config = make_model_config("Qwen3OmniTalker", quant_config)

        normalize_quant_config(model_config)

        (target,) = quant_config["config_groups"]["experts"]["targets"]
        assert re.match(target[3:], "model.layers.0.self_attn.qkv_proj")
        assert not re.match(
            target[3:], "code_predictor.model.layers.0.self_attn.qkv_proj"
        )


class TestCompressedTensorsUnsupportedPatternsUnchanged:
    """Regexes outside the supported stage-scoped shapes must not change."""

    @pytest.mark.parametrize(
        "architecture", ["Qwen3OmniThinkerForCausalLM", "Qwen3OmniTalker"]
    )
    @pytest.mark.parametrize(
        "entry",
        [
            "re:talker.*",
            "re:thinker.*",
            r"re:thinker\.a\.x|talker\.b\.y",
            r"re:thinker\.model\.[^]|]|talker\.model",
            r"re:(?:thinker|talker)\.model\..*",
            r"re:.*mlp\.experts.*",
            r"re:model\.layers\.\d+\.mlp\.experts\..*",
            r"re:(?!model\.layers).*",
            r"re:(?!talker\.).*thinker\.model\.layers\.(0|1).*",
            r"re:(?!talker\.model)lm",
            r"re:(?!thinker\.a)(b).*",
            "re:thinker\\.(",
            "Linear",
            "lm_head",
        ],
    )
    def test_pattern_preserved(self, architecture: str, entry: str) -> None:
        quant_config = {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"targets": [entry]}},
            "ignore": [entry],
        }
        model_config = make_model_config(architecture, quant_config)

        normalize_quant_config(model_config)

        assert quant_config["config_groups"]["group_0"]["targets"] == [entry]
        assert quant_config["ignore"] == [entry]

    def test_localized_regexes_stay_valid(self) -> None:
        entries = [
            r"re:thinker\.model\..*",
            r"re:.*thinker\.model\..*",
            r"re:^thinker\.model\..*",
            r"re:(?:thinker\.)?model\..*",
            r"re:(?!(?:thinker\.)?model\.layers).*",
        ]
        quant_config = {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"targets": list(entries)}},
            "ignore": list(entries),
        }
        model_config = make_model_config("Qwen3OmniThinkerForCausalLM", quant_config)

        normalize_quant_config(model_config)

        for entry in quant_config["ignore"]:
            re.compile(entry[3:])
        assert all("thinker" not in entry for entry in quant_config["ignore"])

    def test_non_omni_architecture_is_untouched(self) -> None:
        entry = r"re:thinker\.model\..*"
        quant_config = {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"targets": [entry]}},
            "ignore": ["thinker.lm_head"],
        }
        model_config = make_model_config("Qwen3MoeForCausalLM", quant_config)

        normalize_quant_config(model_config)

        assert quant_config["config_groups"]["group_0"]["targets"] == [entry]
        assert quant_config["ignore"] == ["thinker.lm_head"]
