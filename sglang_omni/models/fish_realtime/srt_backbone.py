# SPDX-License-Identifier: Apache-2.0
"""Load the Fish Thinker text backbone into native SGLang straight from the
original checkpoint, with no on-disk export.

The exported SRT checkpoint produced by ``export_text`` only differs from the
original Fish Realtime Thinker checkpoint in three ways: a flattened
``qwen3_5_moe_text`` config, the ``model.language_model.*`` weight keys renamed
to ``model.*`` and the ``audio_encoder.*`` / ``mtp.*`` tensors dropped. None of
that touches the weight bytes, so it can happen in memory while SGLang streams
the original safetensors.

This module registers, inside the SGLang process (including the spawned
scheduler subprocess, via the ``sglang.srt.plugins`` entry point), a config class
and a model class that do exactly that. Both are inert unless
``FISH_THINKER_SRT_INMEMORY`` is set, so TTS / Drama 3 processes that also carry
``model_type == "fish_omni"`` checkpoints are never affected.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

import torch
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig
from transformers import AutoConfig

from sglang_omni.models.fishaudio_drama3.text_config import (
    checked_text_config,
    fish_text_kwargs,
)

# Per-process switch. create_scheduler sets it before sglang.Engine spawns the
# scheduler subprocess, which inherits os.environ under the "spawn" start method.
ACTIVATION_ENV = "FISH_THINKER_SRT_INMEMORY"

FISH_MODEL_TYPE = "fish_omni"
FISH_TEXT_MODEL_TYPE = "fish_omni_text"
# What the backbone must look like to every SGLang code path that keys on the
# text config: identical to an exported SRT checkpoint.
NATIVE_TEXT_MODEL_TYPE = Qwen3_5MoeTextConfig.model_type  # "qwen3_5_moe_text"
NATIVE_TEXT_ARCH = "Qwen3_5MoeForCausalLM"

_LANGUAGE_MODEL_PREFIX = "model.language_model."

# Top-level Fish fields that are not text-backbone kwargs; dropped before the
# native config init so only Qwen3.5 MoE text fields reach it.
_FISH_TOP_LEVEL_EXTRAS = (
    "audio_encoder_config",
    "audio_decoder_config",
    "audio_pad_token_id",
    "semantic_start_token_id",
    "semantic_end_token_id",
    "fish_schema_version",
    "fish_audio_frontend",
    "transformers_version",
)


class FishThinkerBackboneConfig(Qwen3_5MoeTextConfig):
    """The Fish Thinker's text backbone, read directly from ``model_type``
    ``fish_omni`` but presented to SGLang as a native ``qwen3_5_moe_text``."""

    model_type = FISH_MODEL_TYPE
    # Qwen3_5TextConfig sets base_config_key="text_config", which makes
    # transformers extract the nested text_config sub-dict (bypassing this
    # class). The full Fish config.json must reach __init__, so disable it.
    # (No type annotations here: transformers v5 turns annotated class
    # attributes into kw_only dataclass fields, which rejects mutable defaults.)
    base_config_key = ""

    def __init__(self, text_config: object = None, **kwargs: object) -> None:
        if isinstance(text_config, Mapping):
            raw = dict(text_config)
            declared = raw.get("model_type")
            if declared == FISH_TEXT_MODEL_TYPE:
                flat = fish_text_kwargs(raw)
            elif declared == NATIVE_TEXT_MODEL_TYPE:
                flat = {k: v for k, v in raw.items() if k != "model_type"}
            else:
                raise ValueError(
                    f"text_config.model_type={declared!r}; expected "
                    f"{FISH_TEXT_MODEL_TYPE!r} or {NATIVE_TEXT_MODEL_TYPE!r}"
                )
            # Validate the flattened layout exactly as the exporter does.
            checked_text_config(dict(flat))
            flat.pop("mtp_num_hidden_layers", None)
            top = {
                key: value
                for key, value in kwargs.items()
                if key not in _FISH_TOP_LEVEL_EXTRAS
                and key not in ("model_type", "architectures")
            }
            # Fish repeats eos/pad in both scopes; top-level wins, no dup kwargs.
            super().__init__(**{**flat, **top})
        else:
            # A flat round-trip (e.g. a serialized dict reload).
            kwargs.pop("model_type", None)
            super().__init__(**kwargs)
        self.model_type = NATIVE_TEXT_MODEL_TYPE
        self.architectures = [NATIVE_TEXT_ARCH]
        if getattr(self, "torch_dtype", None) is None:
            self.torch_dtype = torch.bfloat16
        else:
            pass


def remap_fish_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Rename text keys and drop the encoder / MTP tensors, streaming-safe."""
    for name, weight in weights:
        if name.startswith(("audio_encoder.", "mtp.")):
            continue
        elif name.startswith(_LANGUAGE_MODEL_PREFIX):
            yield "model." + name[len(_LANGUAGE_MODEL_PREFIX) :], weight
        else:
            yield name, weight


def native_text_model_cls() -> type:
    from sglang.srt.models.qwen3_5_text import Qwen3_5MoeForCausalLM

    return Qwen3_5MoeForCausalLM


def build_fish_text_model_cls() -> type:
    base = native_text_model_cls()

    class FishThinkerForCausalLM(base):  # type: ignore[valid-type, misc]
        """Native Qwen3.5 MoE backbone that reads original Fish weight names."""

        def load_weights(self, weights):
            return super().load_weights(remap_fish_weights(weights))

    return FishThinkerForCausalLM


def is_fish_thinker_dir(model: object) -> bool:
    if not isinstance(model, str):
        return False
    else:
        pass
    config_path = os.path.join(model, "config.json")
    if not os.path.isfile(config_path):
        return False
    else:
        pass
    try:
        import json

        with open(config_path, encoding="utf-8") as config_file:
            raw = json.load(config_file)
    except (OSError, ValueError):
        return False
    return (
        raw.get("model_type") == FISH_MODEL_TYPE
        and raw.get("audio_decoder_config") is None
        and isinstance(raw.get("audio_encoder_config"), Mapping)
        and isinstance(raw.get("text_config"), Mapping)
    )


def install_get_config_patch() -> None:
    """Force the Fish Thinker directory to resolve to the backbone config.

    The native "hf" parser collapses this checkpoint to its bare text sub-config
    (dropping ``architectures``), so wrap ``get_config`` where every reader binds
    it and rebuild from the original config.json via our class.
    """
    import sglang.srt.configs.model_config as model_config_mod
    import sglang.srt.hf_transformers as hf_pkg
    import sglang.srt.hf_transformers.config as hf_config_mod

    original = hf_config_mod.get_config
    if getattr(original, "fish_patched", False):
        return
    else:
        pass

    def patched_get_config(model, *args, **kwargs):
        config = original(model, *args, **kwargs)
        if not is_fish_thinker_dir(model):
            return config
        else:
            pass
        import json

        with open(os.path.join(model, "config.json"), encoding="utf-8") as config_file:
            raw = json.load(config_file)
        rebuilt = FishThinkerBackboneConfig.from_dict(raw)
        overrides = kwargs.get("model_override_args")
        for key, value in (overrides or {}).items():
            setattr(rebuilt, key, value)
        return rebuilt

    patched_get_config.fish_patched = True
    for module in (hf_config_mod, hf_pkg, model_config_mod):
        if getattr(module, "get_config", None) is not None:
            module.get_config = patched_get_config
        else:
            pass


def register_backbone() -> None:
    from sglang.srt.models.registry import ModelRegistry

    AutoConfig.register(FISH_MODEL_TYPE, FishThinkerBackboneConfig, exist_ok=True)
    # In the Thinker process the only model is this backbone, so swapping the
    # native class for the renaming subclass is safe and keeps every config and
    # architecture based detection on the native qwen3_5_moe_text path.
    ModelRegistry.models[NATIVE_TEXT_ARCH] = build_fish_text_model_cls()
    install_get_config_patch()


def enable_inmemory_fish_backbone() -> None:
    """Activate in-memory loading for this process and its spawned children."""
    os.environ[ACTIVATION_ENV] = "1"
    register_backbone()


def register_fish_thinker_backbone() -> None:
    """SGLang general-plugin entry point; runs early in every SGLang process."""
    if os.environ.get(ACTIVATION_ENV):
        register_backbone()
    else:
        pass
