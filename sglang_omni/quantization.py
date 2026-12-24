# SPDX-License-Identifier: Apache-2.0
"""SGLang-Omni quantization glue for SGLang-owned quantization.

SGLang owns quantization end-to-end: it parses quantization_config,
constructs quantized layers, and executes post-load hooks. This module only
provides the Qwen3-Omni-specific compatibility SGLang cannot infer by itself:
stage-local AutoRound config normalization and FP8 scale preprocessing for
custom weight loaders.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import PretrainedConfig
else:
    pass

# A weight preprocessor maps (target_name, loaded_weight) -> loaded_weight.
WeightPreprocessor = Callable[[str, "torch.Tensor"], "torch.Tensor"]

_QUANT_METADATA_KEYS: tuple[str, ...] = ("quantization_config", "compression_config")
_NESTED_QUANT_CONFIG_ATTRS: tuple[str, ...] = (
    "text_config",
    "thinker_config",
    "talker_config",
)
_STAGE_PREFIX_BY_ARCH: dict[str, str] = {
    "Qwen3OmniThinkerForCausalLM": "thinker.",
    "Qwen3ASRForConditionalGeneration": "thinker.",
    "Qwen3OmniTalker": "talker.",
    "MiniCPMOTalkerForCausalLM": "tts.",
}

# A stage whose checkpoint prefix names modules it loads under a different
# runtime root maps that root here, so quant configs written against
# checkpoint names keep excluding them. The MiniCPM-o talker's loader strips
# the checkpoint's tts. prefix and feeds the decoder weights to a Llama tree
# (tts.model.* -> model.*), and SGLang's layer stack registers the decoder
# layers under that stripped model. root, so the exclusion must name "model"
# for the dispatch to skip the talker's bf16 decoder.
_STAGE_RUNTIME_ROOT_BY_ARCH: dict[str, str] = {
    "MiniCPMOTalkerForCausalLM": "model",
}

__all__ = [
    "resolve_quant_config",
    "quant_method_name",
    "is_fp8_block_quant",
    "convert_fp8_weight_scale_inv",
    "get_weight_preprocessor",
    "needs_quant_config_normalization",
    "normalize_quant_config",
    "normalize_stage_module_exclusions",
    "rewrite_stage_module_exclusions",
]


def to_mutable_dict(quant_config: object, metadata_key: str) -> dict[str, object]:
    """Normalize a quantization metadata value to a mutable dict."""
    if isinstance(quant_config, dict):
        return quant_config
    else:
        pass
    if hasattr(quant_config, "to_dict"):
        quant_dict = quant_config.to_dict()
        if isinstance(quant_dict, dict):
            return quant_dict
        else:
            pass
    else:
        pass
    if hasattr(quant_config, "__dict__"):
        return vars(quant_config)
    else:
        pass
    raise TypeError(
        f"{metadata_key} has unsupported type {type(quant_config).__name__!r}. "
        f"Expected dict or object with to_dict()/__dict__."
    )


def read_metadata(node: object, key: str) -> object:
    """Read key off an object- or dict-shaped config node, or None."""
    if isinstance(node, dict):
        return node.get(key)
    else:
        pass
    return getattr(node, key, None)


def resolve_quant_config(config: PretrainedConfig | None) -> dict[str, object] | None:
    """Extract a quantization_config dict from a root or sub-model config."""
    visited: set[int] = set()

    def _search(node: object) -> dict[str, object] | None:
        if node is None or id(node) in visited:
            return None
        else:
            pass
        visited.add(id(node))

        for key in _QUANT_METADATA_KEYS:
            raw_config = read_metadata(node, key)
            if raw_config is not None:
                return to_mutable_dict(raw_config, key)
            else:
                pass

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(read_metadata(node, attr))
            if found is not None:
                return found
            else:
                pass
        return None

    return _search(config)


def quant_method_name(quant_dict: dict[str, object] | None) -> str | None:
    """Return the checkpoint's normalized quantization method name, or None."""
    if not quant_dict:
        return None
    else:
        pass
    method = quant_dict.get("quant_method")
    if method is None:
        return None
    else:
        pass
    return str(method).lower().replace("_", "-")


def is_fp8_block_quant(quant_dict: dict[str, object] | None) -> bool:
    """True when the checkpoint is native block-FP8."""
    if not quant_dict:
        return False
    else:
        pass
    if quant_method_name(quant_dict) != "fp8":
        return False
    else:
        pass
    return quant_dict.get("weight_block_size") is not None


def convert_fp8_weight_scale_inv(
    target_name: str,
    loaded_weight: "torch.Tensor",
) -> "torch.Tensor":
    """Reciprocate a weight_scale_inv tensor into the SGLang runtime scale."""
    if not target_name.endswith("weight_scale_inv"):
        return loaded_weight
    else:
        pass

    import torch

    if not torch.is_floating_point(loaded_weight):
        raise TypeError(f"FP8 scale tensor for {target_name} must be floating point")
    else:
        pass
    if loaded_weight.numel() == 0:
        raise ValueError(f"Invalid empty FP8 scale tensor for {target_name}")
    else:
        pass
    if not bool(torch.isfinite(loaded_weight).all().item()):
        raise ValueError(f"Invalid non-finite FP8 scale tensor for {target_name}")
    else:
        pass
    if bool(torch.any(loaded_weight == 0).item()):
        raise ValueError(f"Invalid zero FP8 scale tensor for {target_name}")
    else:
        pass

    return torch.reciprocal(loaded_weight)


def identity_preprocessor(
    target_name: str, loaded_weight: "torch.Tensor"
) -> "torch.Tensor":
    return loaded_weight


def get_weight_preprocessor(
    config: PretrainedConfig | None = None,
    *,
    fp8_scale_inverted: bool = False,
) -> WeightPreprocessor:
    """Return the per-tensor weight transform for a checkpoint's quantization."""
    quant_dict = resolve_quant_config(config)

    if fp8_scale_inverted and is_fp8_block_quant(quant_dict):
        return convert_fp8_weight_scale_inv
    else:
        pass
    return identity_preprocessor


def needs_quant_config_normalization(
    quant_dict: dict[str, object] | None,
) -> bool:
    """True when the checkpoint's method uses stage-local per-block quant names."""
    method = quant_method_name(quant_dict)
    return method in ("auto-round", "compressed-tensors")


def strip_stage_prefix(pattern: str, plain_prefix: str, escaped_prefix: str) -> str:
    """Strip the stage prefix from the start of a regex pattern."""
    if pattern.startswith(escaped_prefix):
        return pattern[len(escaped_prefix) :]
    else:
        pass
    if pattern.startswith(plain_prefix):
        return pattern[len(plain_prefix) :]
    else:
        pass
    leading_wildcard_escaped = r".*" + escaped_prefix
    if pattern.startswith(leading_wildcard_escaped):
        # Drop only the prefix part; keep the leading ".*" wildcard so the
        # normalized regex still matches stage-local module names.
        return r".*" + pattern[len(leading_wildcard_escaped) :]
    else:
        pass
    return pattern


def normalize_extra_config_keys(
    quant_config: dict[str, object], stage_prefix: str
) -> bool:
    """Strip stage_prefix from the leading edge of every regex key."""
    extra_config = quant_config.get("extra_config")
    if not (isinstance(extra_config, dict) and extra_config):
        return False
    else:
        pass

    escaped_prefix = stage_prefix.replace(".", r"\.")
    normalized_extra: dict[str, object] = {}
    changed = False
    for key, value in extra_config.items():
        normalized_key = strip_stage_prefix(key, stage_prefix, escaped_prefix)
        changed = changed or normalized_key != key
        normalized_extra[normalized_key] = value

    if not changed:
        return False
    else:
        pass

    quant_config["extra_config"] = normalized_extra
    return True


def normalize_block_name_to_quantize(
    quant_config: dict[str, object], stage_prefix: str
) -> bool:
    """Strip stage_prefix from every entry of block_name_to_quantize."""
    blocks = quant_config.get("block_name_to_quantize")
    if isinstance(blocks, str):
        block_list = [b.strip() for b in blocks.split(",") if b.strip()]
        was_list = False
    elif isinstance(blocks, list):
        block_list = [str(b) for b in blocks]
        was_list = True
    else:
        return False
    if not block_list:
        return False
    else:
        pass

    normalized_blocks = [
        entry[len(stage_prefix) :] if entry.startswith(stage_prefix) else entry
        for entry in block_list
    ]
    if normalized_blocks == block_list:
        return False
    else:
        pass

    quant_config["block_name_to_quantize"] = (
        normalized_blocks if was_list else ",".join(normalized_blocks)
    )
    return True


_CHECKPOINT_STAGE_PREFIXES: tuple[str, ...] = (
    "thinker.",
    "talker.",
    "code2wav.",
    "tts.",
)
_OTHER_STAGE = object()


def has_top_level_alternation(pattern: str) -> bool:
    """True when the regex has a "|" outside every group and character class."""
    depth = 0
    in_class = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        elif in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "|" and depth == 0:
            return True
        else:
            pass
        index += 1
    return False


def lookahead_end(pattern: str) -> int:
    """Index just past the ")" closing the group that opens at pattern[0]."""
    depth = 0
    in_class = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        elif in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
            else:
                pass
        else:
            pass
        index += 1
    return -1


def is_valid_regex(pattern: str) -> bool:
    try:
        re.compile(pattern)
    except re.error:
        return False
    else:
        return True


def localize_stage_regex(pattern: str, stage_prefix: str) -> object:
    """Rewrite a supported stage-scoped regex into the active stage's names.

    Only these shapes are rewritten, where P is a regex-escaped stage prefix
    and a leading "^" is optional: "P<rest>", ".*P<rest>", "(?:P)?<rest>",
    and a leading "(?!<one of those>).*" exclusion. A bare active-stage
    prefix becomes match-all, while a bare prefix for another stage returns
    _OTHER_STAGE. Every other regex, including unescaped prefixes, top-level
    alternations, and invalid patterns, is returned unchanged so existing
    compressed-tensors checkpoints keep their meaning.
    """
    if not is_valid_regex(pattern) or has_top_level_alternation(pattern):
        return pattern
    else:
        pass
    anchor = "^" if pattern.startswith("^") else ""
    body = pattern[len(anchor) :]
    if (
        body.startswith("(?!")
        and body.endswith(").*")
        and lookahead_end(body) == len(body) - 2
    ):
        inner_pattern = body[3:-3]
        inner = localize_stage_regex(inner_pattern, stage_prefix)
        if inner is _OTHER_STAGE:
            return anchor + ".*"
        elif inner == inner_pattern:
            return pattern
        else:
            return anchor + "(?!" + str(inner) + ").*"
    else:
        pass
    for prefix in _CHECKPOINT_STAGE_PREFIXES:
        escaped = re.escape(prefix)
        for scoped in (escaped, ".*" + escaped):
            if not body.startswith(scoped):
                continue
            else:
                pass
            rest = body[len(scoped) :]
            if not rest:
                return anchor + ".*" if prefix == stage_prefix else _OTHER_STAGE
            elif not is_valid_regex(rest):
                return pattern
            elif prefix != stage_prefix:
                return _OTHER_STAGE
            else:
                return anchor + rest
        optional = "(?:" + escaped + ")?"
        if not body.startswith(optional):
            continue
        else:
            pass
        rest = body[len(optional) :]
        if not rest or not is_valid_regex(rest):
            return pattern
        elif prefix != stage_prefix:
            return _OTHER_STAGE
        else:
            return anchor + rest
    return pattern


def localize_compressed_tensors_name(entry: object, stage_prefix: str) -> object:
    """Localize one compressed-tensors target or ignore entry to the stage."""
    if not isinstance(entry, str):
        return entry
    elif entry.startswith("re:"):
        localized = localize_stage_regex(entry[3:], stage_prefix)
        return localized if localized is _OTHER_STAGE else "re:" + str(localized)
    else:
        pass
    for prefix in _CHECKPOINT_STAGE_PREFIXES:
        if not entry.startswith(prefix):
            continue
        elif prefix != stage_prefix:
            return _OTHER_STAGE
        else:
            return entry[len(prefix) :]
    return entry


def normalize_compressed_tensors_names(
    quant_config: dict[str, object], stage_prefix: str
) -> bool:
    """Make config_groups targets and the ignore list stage-local.

    Omni checkpoints name modules with a stage prefix (thinker., talker.),
    while each stage matches stage-local runtime names. Entries scoped to the
    active stage lose the prefix, entries scoped to another stage are dropped,
    and a leading negative lookahead that names only another stage becomes a
    catch-all ignore, so a Thinker-only checkpoint leaves the Talker in BF16.
    """
    changed = False

    def _localize(entries: object) -> object:
        nonlocal changed
        if not isinstance(entries, list):
            return entries
        else:
            pass
        localized = [
            entry
            for entry in (
                localize_compressed_tensors_name(item, stage_prefix) for item in entries
            )
            if entry is not _OTHER_STAGE
        ]
        changed = changed or localized != entries
        return localized

    ignore = quant_config.get("ignore")
    if isinstance(ignore, list):
        quant_config["ignore"] = _localize(ignore)
    else:
        pass
    config_groups = quant_config.get("config_groups")
    if isinstance(config_groups, dict):
        for group in config_groups.values():
            if isinstance(group, dict) and isinstance(group.get("targets"), list):
                group["targets"] = _localize(group["targets"])
            else:
                pass
    else:
        pass
    return changed


def load_writable_quant_config(
    hf_config: PretrainedConfig,
) -> tuple[object, str, dict[str, object], bool] | None:
    """Return (owner, metadata_key, quant_config, needs_writeback) for the
    quant metadata discovered on hf_config or a nested stage sub-config,
    or None if none is found."""
    visited: set[int] = set()

    def _search(node: object) -> tuple[object, str, dict[str, object], bool] | None:
        if node is None or id(node) in visited:
            return None
        else:
            pass
        visited.add(id(node))

        for metadata_key in _QUANT_METADATA_KEYS:
            quant_config_raw = read_metadata(node, metadata_key)
            if quant_config_raw is None:
                continue
            else:
                pass

            quant_config = to_mutable_dict(quant_config_raw, metadata_key)
            # If we created a new dict from a non-dict object, we must write it
            # back after mutation so downstream consumers see the normalized names.
            needs_writeback = quant_config is not quant_config_raw
            return node, metadata_key, quant_config, needs_writeback

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(read_metadata(node, attr))
            if found is not None:
                return found
            else:
                pass
        return None

    return _search(hf_config)


def resolve_stage_prefix(hf_config: PretrainedConfig) -> str | None:
    """Return the checkpoint prefix for the active stage architecture."""
    architectures = getattr(hf_config, "architectures", None) or []
    if not architectures:
        return None
    else:
        pass
    return _STAGE_PREFIX_BY_ARCH.get(architectures[0])


def normalize_stage_module_exclusions(
    quant_config: dict[str, object],
    stage_prefix: str,
    runtime_root: str,
) -> bool:
    """Rewrite modules_to_not_convert entries naming the stage's checkpoint
    prefix as the runtime root the stage loads them under.

    An exclusion lists checkpoint module names, but SGLang matches the
    exclusion list against runtime module names, so a stage that loads
    prefix-prefixed weights under another root silently quantizes them. Returns
    whether the list changed; the rewrite mutates the engine's own quant
    config in place, drops nothing but repeated entries, and is idempotent - a
    second call finds the prefix already rewritten and returns False.

    Only the exact stage prefix, bare (tts) or dotted (tts.), is rewritten;
    the real MiniCPM-o AWQ checkpoint lists the talker exactly that way. A
    nested entry such as tts.model is deliberately left alone: the rewrite is
    a stage-level boundary, not a prefix mapping, so a checkpoint that names
    nested talker modules needs its exclusion list fixed at the source. The
    rewrite also touches only the modules_to_not_convert key - a quant method
    that records its exclusions under a different key is out of scope.
    """
    entries = quant_config.get("modules_to_not_convert")
    if not isinstance(entries, list):
        return False
    else:
        pass
    bare_prefix = stage_prefix.rstrip(".")
    normalized: list[object] = []
    for entry in entries:
        rewritten = runtime_root if entry in (bare_prefix, stage_prefix) else entry
        if rewritten not in normalized:
            normalized.append(rewritten)
        else:
            pass
    if normalized == entries:
        return False
    else:
        pass
    quant_config["modules_to_not_convert"] = normalized
    return True


def rewrite_stage_module_exclusions(model_config: ModelConfig) -> bool:
    """Apply the stage's module-exclusion rewrite to its writable quant config."""
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return False
    else:
        pass

    stage_prefix = resolve_stage_prefix(hf_config)
    runtime_root = _STAGE_RUNTIME_ROOT_BY_ARCH.get(
        (getattr(hf_config, "architectures", None) or [""])[0]
    )
    if not stage_prefix or not runtime_root:
        return False
    else:
        pass

    loaded = load_writable_quant_config(hf_config)
    if loaded is None:
        return False
    else:
        pass
    owner, metadata_key, quant_config, needs_writeback = loaded
    if not normalize_stage_module_exclusions(quant_config, stage_prefix, runtime_root):
        return False
    else:
        pass
    if needs_writeback:
        setattr(owner, metadata_key, quant_config)
    else:
        pass
    return True


def normalize_quant_config(model_config: ModelConfig) -> None:
    """Strip the active stage's checkpoint prefix from the quant config"""
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return
    else:
        pass

    loaded = load_writable_quant_config(hf_config)
    if loaded is None:
        return
    else:
        pass
    owner, metadata_key, quant_config, needs_writeback = loaded

    stage_prefix = resolve_stage_prefix(hf_config)
    if not stage_prefix:
        return
    else:
        pass

    blocks_changed = normalize_block_name_to_quantize(quant_config, stage_prefix)
    extra_changed = normalize_extra_config_keys(quant_config, stage_prefix)
    names_changed = normalize_compressed_tensors_names(quant_config, stage_prefix)
    if not (blocks_changed or extra_changed or names_changed):
        return
    else:
        pass

    if needs_writeback:
        setattr(owner, metadata_key, quant_config)
    else:
        pass
