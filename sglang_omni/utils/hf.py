# SPDX-License-Identifier: Apache-2.0
"""Hugging Face helper utilities."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import torch.nn as nn
from huggingface_hub import (
    get_safetensors_metadata,
    hf_hub_download,
    try_to_load_from_cache,
)
from huggingface_hub.errors import (
    HfHubHTTPError,
    NotASafetensorsRepoError,
    SafetensorsParsingError,
)
from safetensors import safe_open
from transformers import AutoConfig, PretrainedConfig
from transformers.initialization import no_init_weights
from transformers.utils.hub import cached_file

from sglang_omni.utils.json import JsonValue

_CONFIG_MODEL_TYPE_TO_ARCH = {
    "index_echo_s2tt": "IndexEchoS2TT",
    "fish_qwen3_omni": "FishQwen3OmniForCausalLM",
    "moss_tts_delay": "MossTTSDelayModel",
    "moss_tts_delay_with_codec": "MossTTSDelayWithCodec",
    "moss_tts_local": "MossTTSLocalModel",
    "dots_tts": "DotsTTSForConditionalGeneration",
    "qwen3_tts": "Qwen3TTSForConditionalGeneration",
    "voxtral_tts": "VoxtralTTSForConditionalGeneration",
    "voxcpm": "voxcpm",
    "voxcpm2": "voxcpm2",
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
MAGENTA_RT3_ARCHITECTURE = "MagentaRT3"
MAGENTA_RT3_LAYOUT_MARKER = "resources/musiccoca/spm.model"
# The language model directory of each released Zonos3 layout.
ZONOS3_LAYOUT_MARKERS = ("lm/zonos3_mini/params.json", "lm/zonos3/params.json")
IRODORI_TTS_V5_ARCHITECTURE = "IrodoriTTSV5"
IRODORI_MODEL_FILE = "model.safetensors"
IRODORI_CONFIG_METADATA_KEY = "config_json"
IRODORI_TEXT_ENCODER_METADATA_KEY = "text_encoder_config_json"
# note (XXXXRT666): v4.1 and older headers have no prefix encoder; this port serves v5 only, as the original code does
IRODORI_V5_CONFIG_KEYS = ("prefix_dim", "prefix_layers", "prefix_patch_size")
STABLE_AUDIO3_ARCHITECTURE = "StableAudio3ForConditionalGeneration"
STABLE_AUDIO3_CONFIG_NAME = "model_config.json"
STABLE_AUDIO3_MODEL_TYPE = "diffusion_cond_inpaint"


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
    """Load Mistral-format params.json from a local dir or Hugging Face hub id.
    Official Voxtral TTS checkpoints ship without config.json; architecture is
    only indicated by model_type inside params.json (see Hub repo files).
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
    """Read config.json as plain JSON, from a local dir or a Hub repo id."""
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
    one, so there is no architectures or model_type to read. A duplex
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


def is_index_translate_omni(model_path: str, revision: str | None) -> bool:
    """The root config names the audio tower or the decoder, so check the release manifests."""
    for filename, field, prefix in (
        ("release.json", "schema", "INDEX_TRANSLATE_OMNI_"),
        ("package-manifest.json", "name", "Index-Translate-omni-"),
    ):
        manifest = cached_file(
            model_path,
            filename,
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if manifest is None:
            continue
        else:
            with open(manifest) as stream:
                return str(json.load(stream).get(field)).startswith(prefix)
    return False


def try_resolve_arch_from_raw_config(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve architecture by reading raw config.json as plain JSON.

    This is useful when AutoConfig.from_pretrained fails (e.g. because the
    model requires trust_remote_code=True and the custom Python config
    module is unavailable).  We parse the JSON directly to extract
    architectures or map model_type.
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
    components = raw.get("components")
    if (
        mt == "dubbing_bridge"
        and isinstance(components, dict)
        and {"stlm_llm", "stlm_ckpt", "cosyvoice3", "mapper"} <= components.keys()
    ):
        return "IndexEchoS2ST"
    elif mt and mt in _CONFIG_MODEL_TYPE_TO_ARCH:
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
    if any(
        os.path.isfile(os.path.join(model_path, marker))
        for marker in ZONOS3_LAYOUT_MARKERS
    ):
        return ZONOS3_ARCHITECTURE
    elif os.path.isdir(model_path):
        return None
    else:
        pass
    for marker in ZONOS3_LAYOUT_MARKERS:
        try:
            hf_hub_download(repo_id=model_path, filename=marker, revision=revision)
        except (OSError, ValueError):
            continue
        return ZONOS3_ARCHITECTURE
    return None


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


def is_irodori_v5_header(metadata: Mapping[str, str]) -> bool:
    raw_config = metadata.get(IRODORI_CONFIG_METADATA_KEY)
    if raw_config is None or IRODORI_TEXT_ENCODER_METADATA_KEY not in metadata:
        return False
    else:
        config = json.loads(raw_config)
    return isinstance(config, dict) and all(
        name in config for name in IRODORI_V5_CONFIG_KEYS
    )


def try_resolve_arch_from_irodori_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Irodori-TTS v5 from its safetensors header; its releases carry no config.json.

    The header comes from a local directory, the Hugging Face cache, or a ranged read of the hub file, never a full download.
    """
    if os.path.isdir(model_path):
        model_file: str | None = os.path.join(model_path, IRODORI_MODEL_FILE)
    else:
        try:
            cached = try_to_load_from_cache(
                model_path, IRODORI_MODEL_FILE, revision=revision
            )
        except ValueError:
            # note (XXXXRT666): a missing local path is not a valid repository id either
            return None
        model_file = cached if isinstance(cached, str) else None
    if model_file is not None and os.path.isfile(model_file):
        with safe_open(model_file, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    elif os.path.isdir(model_path):
        return None
    else:
        try:
            repository = get_safetensors_metadata(model_path, revision=revision)
        except (
            HfHubHTTPError,
            NotASafetensorsRepoError,
            SafetensorsParsingError,
            OSError,
            ValueError,
        ):
            return None
        file_metadata = repository.files_metadata.get(IRODORI_MODEL_FILE)
        if file_metadata is None:
            return None
        else:
            metadata = file_metadata.metadata
    return IRODORI_TTS_V5_ARCHITECTURE if is_irodori_v5_header(metadata) else None


def stable_audio3_architecture_from_config(path: str) -> str | None:
    """Stable Audio 3 is the inpainting diffusion layout whose prompt encoder is T5Gemma."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("model_type") != STABLE_AUDIO3_MODEL_TYPE:
        return None
    else:
        pass
    model = raw.get("model")
    conditioning = model.get("conditioning") if isinstance(model, dict) else None
    conditioners = (
        conditioning.get("configs") if isinstance(conditioning, dict) else None
    )
    if isinstance(conditioners, list) and any(
        isinstance(conditioner, dict) and conditioner.get("type") == "t5gemma"
        for conditioner in conditioners
    ):
        return STABLE_AUDIO3_ARCHITECTURE
    else:
        return None


def try_resolve_arch_from_stable_audio3_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Stable Audio 3 from model_config.json, the only config its checkpoints ship."""
    local = os.path.join(model_path, STABLE_AUDIO3_CONFIG_NAME)
    if os.path.isfile(local):
        return stable_audio3_architecture_from_config(local)
    elif os.path.isdir(model_path):
        return None
    else:
        pass
    try:
        cached = hf_hub_download(
            repo_id=model_path, filename=STABLE_AUDIO3_CONFIG_NAME, revision=revision
        )
    except (OSError, ValueError):
        return None
    return stable_audio3_architecture_from_config(cached)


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
        except Exception:  # noqa: S112  # probe next candidate config filename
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
