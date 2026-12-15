# SPDX-License-Identifier: Apache-2.0
"""Hugging Face helper utilities."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, PretrainedConfig
from transformers.initialization import no_init_weights
from transformers.utils.hub import cached_file

from sglang_omni.models.index_translate.constants import (
    ECHO_ARCH,
    OMNI_PIPELINE_ARCH,
    S2ST_ARCH,
)
from sglang_omni.utils.json import JsonValue

_CONFIG_MODEL_TYPE_TO_ARCH = {
    "fish_qwen3_omni": "FishQwen3OmniForCausalLM",
    "moss_tts_delay": "MossTTSDelayModel",
    "moss_tts_delay_with_codec": "MossTTSDelayWithCodec",
    "moss_tts_local": "MossTTSLocalModel",
    "dots_tts": "DotsTTSForConditionalGeneration",
    "qwen3_tts": "Qwen3TTSForConditionalGeneration",
    "voxtral_tts": "VoxtralTTSForConditionalGeneration",
    "zonos2": "Zonos2ForCausalLM",
    "personaplex": "PersonaPlexForCausalLM",
}

_COSYVOICE3_LAYOUT_MARKER = "cosyvoice3.yaml"
_COSYVOICE3_ARCHITECTURE = "FunCosyVoice3SGLangModel"
_AUK_ARCHITECTURE = "AuKForConditionalGeneration"
_AUK_CONFIG_NAMES = ("config.yaml", "config.yml")
_AUK_MODEL_NAMES = frozenset({"auk", "auk-flash"})
_AUK_WEIGHT_MARKERS = ("auk_base.safetensors", "auk_flash.safetensors")
_PERSONAPLEX_ARCHITECTURE = "PersonaPlexForCausalLM"
_PERSONAPLEX_LAYOUT_MARKER = "tokenizer_spm_32k_3.model"
_MIBURI_ARCHITECTURE = "MiburiForGestureGeneration"
MIBURI_DEFAULT_EXPERIMENT = "demoexp_release_gtdm3_goodspk"
_MIBURI_LAYOUT_MARKER = (
    f"experiments/{MIBURI_DEFAULT_EXPERIMENT}/speaker_id_to_index.json"
)
_MING3_DENSE_TTS_ARCHITECTURE = "Ming3DenseTTSForConditionalGeneration"
_MING_OMNI_TTS_ARCHITECTURE = "BailingMMNativeForConditionalGeneration"
ZONOS3_ARCHITECTURE = "Zonos3ForCausalLM"
ZONOS3_LAYOUT_MARKER = "lm/zonos3_mini/params.json"
MAGENTA_RT3_ARCHITECTURE = "MagentaRT3"
MAGENTA_RT3_LAYOUT_MARKER = "resources/musiccoca/spm.model"


def architecture_from_hf_config(hf_config: PretrainedConfig) -> str | None:
    """Prefer HF architectures; fall back to architecture/model_type."""
    archs = getattr(hf_config, "architectures", None)
    if archs:
        for a in archs:
            if a:
                return a
            else:
                pass
    else:
        pass
    arch = getattr(hf_config, "architecture", None)
    if arch:
        return arch
    else:
        pass
    mt = getattr(hf_config, "model_type", None)
    if mt and mt in _CONFIG_MODEL_TYPE_TO_ARCH:
        return _CONFIG_MODEL_TYPE_TO_ARCH[mt]
    else:
        pass
    return None


MROPE_ONLY_KEYS = frozenset({"interleaved", "mrope_interleaved", "mrope_section"})


def drop_mrope_keys(
    rope_parameters: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    """The rope parameters without the keys only MRoPE reads."""
    return {
        key: value
        for key, value in rope_parameters.items()
        if key not in MROPE_ONLY_KEYS
    }


def use_text_rope(config: PretrainedConfig) -> None:
    """Drop the MRoPE-only rope keys so the runtime builds text RoPE."""
    if config.rope_parameters is None:
        pass
    else:
        config.rope_parameters = drop_mrope_keys(config.rope_parameters)


def load_mistral_params_json(
    model_path: str, revision: str | None = None
) -> dict | None:
    """Load Mistral-format ``params.json`` from a local dir or Hugging Face hub id.
    Official Voxtral TTS checkpoints ship without ``config.json``; architecture is
    only indicated by ``model_type`` inside ``params.json`` (see Hub repo files).
    """
    params_path = os.path.join(model_path, "params.json")
    if os.path.isfile(params_path):
        with open(params_path) as f:
            return json.load(f)
    else:
        pass
    if os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        cached = hf_hub_download(
            repo_id=model_path, filename="params.json", revision=revision
        )
        with open(cached) as f:
            return json.load(f)
    except Exception:
        return None


def try_resolve_arch_from_mistral_config(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve architecture from Mistral-format params.json (local or Hub)."""
    params = load_mistral_params_json(model_path, revision=revision)
    if params is None:
        return None
    else:
        pass
    model_type = params.get("model_type", "")
    return _CONFIG_MODEL_TYPE_TO_ARCH.get(model_type)


def load_raw_config(model_path: str, revision: str | None = None) -> dict | None:
    """Read ``config.json`` as plain JSON, from a local dir or a Hub repo id."""
    local_config = os.path.join(model_path, "config.json")
    if os.path.isfile(local_config):
        with open(local_config) as f:
            return json.load(f)
    else:
        pass
    if os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        cached = hf_hub_download(
            repo_id=model_path, filename="config.json", revision=revision
        )
        with open(cached) as f:
            return json.load(f)
    except Exception:
        return None


def try_resolve_arch_from_nemo_config(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve architecture from a NeMo training config (local or Hub).

    Some checkpoints ship the config they were trained with rather than an HF
    one, so there is no ``architectures`` or ``model_type`` to read. A duplex
    speech-to-speech model is recognisable all the same: its config carries
    both a speech-understanding and a speech-generation section.
    """
    raw = load_raw_config(model_path, revision)
    if raw is None:
        return None
    else:
        pass
    model = raw.get("model")
    if not isinstance(model, dict):
        return None
    else:
        pass
    if "stt" in model and "speech_generation" in model:
        return "NemotronVoiceChatForCausalLM"
    else:
        pass
    return None


def try_resolve_ming3_dense_tts(
    model_path: str, revision: str | None = None
) -> str | None:
    """Route Ming-3.0-tts-0.5B away from Ming-Omni-TTS.

    Both checkpoints advertise BailingMMNativeForConditionalGeneration. The
    0.5B checkpoint is the dense Qwen2 layout, marked by model_type dense
    and a ditar section. Ming-Omni-TTS does not have that layout.
    """
    raw = load_raw_config(model_path, revision)
    if not isinstance(raw, dict) or raw.get("model_type") != "dense":
        return None
    else:
        pass
    if "ditar_config" not in raw or "audio_tokenizer_config" not in raw:
        return None
    else:
        pass
    architectures = raw.get("architectures") or []
    if _MING_OMNI_TTS_ARCHITECTURE not in architectures:
        return None
    else:
        pass
    return _MING3_DENSE_TTS_ARCHITECTURE


def try_resolve_arch_from_raw_config(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve architecture by reading raw ``config.json`` as plain JSON.

    This is useful when ``AutoConfig.from_pretrained`` fails (e.g. because the
    model requires ``trust_remote_code=True`` and the custom Python config
    module is unavailable).  We parse the JSON directly to extract
    ``architectures`` or map ``model_type``.
    """
    raw = load_raw_config(model_path, revision)
    if raw is None:
        return None
    else:
        pass

    archs = raw.get("architectures")
    if archs:
        for a in archs:
            if a:
                return a
            else:
                pass
    else:
        pass
    arch = raw.get("architecture")
    if arch:
        return arch
    else:
        pass

    mt = raw.get("model_type")
    if mt and mt in _CONFIG_MODEL_TYPE_TO_ARCH:
        return _CONFIG_MODEL_TYPE_TO_ARCH[mt]
    else:
        pass

    return None


def try_resolve_arch_from_cosyvoice3_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Fun-CosyVoice3 from the official checkpoint layout."""
    marker_path = os.path.join(model_path, _COSYVOICE3_LAYOUT_MARKER)
    if os.path.isfile(marker_path):
        return _COSYVOICE3_ARCHITECTURE
    else:
        pass
    if os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        hf_hub_download(
            repo_id=model_path,
            filename=_COSYVOICE3_LAYOUT_MARKER,
            revision=revision,
        )
    except Exception:
        return None
    return _COSYVOICE3_ARCHITECTURE


def try_resolve_arch_from_personaplex_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve PersonaPlex (and its Moshi base) from the released layout.

    The checkpoint carries no architectures entry; what identifies the family
    is the Moshi text tokenizer shipped alongside model.safetensors.
    """
    if os.path.isfile(os.path.join(model_path, _PERSONAPLEX_LAYOUT_MARKER)):
        return _PERSONAPLEX_ARCHITECTURE
    else:
        pass
    if os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        hf_hub_download(
            repo_id=model_path,
            filename=_PERSONAPLEX_LAYOUT_MARKER,
            revision=revision,
        )
    except (OSError, ValueError):
        return None
    return _PERSONAPLEX_ARCHITECTURE


def try_resolve_arch_from_zonos3_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Zonos3 from its released layout; its params.json names no architecture."""
    if os.path.isfile(os.path.join(model_path, ZONOS3_LAYOUT_MARKER)):
        return ZONOS3_ARCHITECTURE
    elif os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        hf_hub_download(
            repo_id=model_path, filename=ZONOS3_LAYOUT_MARKER, revision=revision
        )
    except (OSError, ValueError):
        return None
    return ZONOS3_ARCHITECTURE


def try_resolve_arch_from_miburi_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve the MIBURI release checkpoints from their layout; they carry no config.json."""
    if os.path.isfile(os.path.join(model_path, _MIBURI_LAYOUT_MARKER)):
        return _MIBURI_ARCHITECTURE
    else:
        pass
    if os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        hf_hub_download(
            repo_id=model_path,
            filename=_MIBURI_LAYOUT_MARKER,
            revision=revision,
        )
    except (OSError, ValueError):
        return None
    return _MIBURI_ARCHITECTURE


def try_resolve_arch_from_index_translate_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve the bilibili Index-Translate family from its checkpoint layout."""
    raw = load_raw_config(model_path, revision)
    if raw is None:
        return None
    else:
        pass
    model_type = raw.get("model_type")
    if model_type == "index_echo_s2tt":
        return ECHO_ARCH
    elif model_type == "dubbing_bridge":
        return S2ST_ARCH
    else:
        pass
    local_path = Path(model_path)
    if (local_path / "split_manifest.json").is_file():
        return OMNI_PIPELINE_ARCH
    else:
        pass
    audio_config = local_path / "audio" / "native-omni-config.json"
    if audio_config.is_file():
        return OMNI_PIPELINE_ARCH
    elif any(local_path.glob("assets/*/native-omni-config.json")):
        return OMNI_PIPELINE_ARCH
    else:
        pass
    return None


def try_resolve_arch_from_magenta_rt3_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Magenta RealTime 3 from its released layout; it carries no config.json."""
    if os.path.isfile(os.path.join(model_path, MAGENTA_RT3_LAYOUT_MARKER)):
        return MAGENTA_RT3_ARCHITECTURE
    elif os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        hf_hub_download(
            repo_id=model_path, filename=MAGENTA_RT3_LAYOUT_MARKER, revision=revision
        )
    except (OSError, ValueError):
        return None
    return MAGENTA_RT3_ARCHITECTURE


def auk_architecture_from_config(path: str) -> str | None:
    """Return the AuK architecture if the file names AuK or AuK-Flash."""
    import yaml

    try:
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(raw, dict):
        return None
    else:
        pass
    model = raw.get("model") if isinstance(raw.get("model"), dict) else raw
    if not isinstance(model, dict):
        return None
    else:
        pass
    name = model.get("name") or raw.get("name")
    if not isinstance(name, str):
        return None
    else:
        pass
    if name.lower() in _AUK_MODEL_NAMES:
        return _AUK_ARCHITECTURE
    else:
        pass
    return None


def try_resolve_arch_from_auk_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve AuK from the released OmegaConf layout."""
    for filename in _AUK_CONFIG_NAMES:
        local = os.path.join(model_path, filename)
        if os.path.isfile(local):
            return auk_architecture_from_config(local)
        else:
            pass
    if os.path.isdir(model_path):
        for marker in _AUK_WEIGHT_MARKERS:
            if os.path.isfile(os.path.join(model_path, marker)):
                return _AUK_ARCHITECTURE
            else:
                pass
        return None
    else:
        pass
    for filename in _AUK_CONFIG_NAMES:
        try:
            cached = hf_hub_download(
                repo_id=model_path, filename=filename, revision=revision
            )
        except Exception:
            continue
        architecture = auk_architecture_from_config(cached)
        if architecture is not None:
            return architecture
        else:
            pass
    return None


@lru_cache(maxsize=8)
def load_hf_config(
    model_path: str,
    *,
    trust_remote_code: bool = True,
    local_files_only: bool = True,
) -> PretrainedConfig:
    """Load the HF config, preferring the local cache."""
    try:
        config_path = cached_file(
            model_path, "config.json", local_files_only=local_files_only
        )
        cfg = AutoConfig.from_pretrained(
            str(Path(config_path).parent),
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
    except Exception:
        cfg = AutoConfig.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
    return cfg


def instantiate_module(
    module_cls: type[nn.Module], config: PretrainedConfig
) -> nn.Module:
    """Instantiate a module without allocating its parameters."""
    with no_init_weights():
        if hasattr(module_cls, "_from_config"):
            return module_cls._from_config(
                config
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        else:
            pass
        return module_cls(config)
