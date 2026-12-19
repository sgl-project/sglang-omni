# SPDX-License-Identifier: Apache-2.0
"""Read the v4.1 export header without materializing model weights."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import NotASafetensorsRepoError, SafetensorsParsingError
from safetensors import SafetensorError, safe_open

from sglang_omni.utils.json import JsonValue

ARCHITECTURE: str = "IrodoriTTSForConditionalGeneration"
SAMPLE_RATE_HZ: int = 48000
HOP_LENGTH_SAMPLES: int = 1920
LAYOUT_MARKER: str = "tokenizer/tokenizer_config.json"
TOKENIZER_FILES: tuple[str, ...] = ("tokenizer/tokenizer.json", LAYOUT_MARKER)
REQUIRED_FILES: tuple[str, ...] = ("model.safetensors", *TOKENIZER_FILES)

FlowParameterization = Literal["rf_velocity", "meanflow"]

REQUIRED_CONFIG_VALUES: dict[str, str | int | bool] = {
    "duration_architecture": "token_sum_dual_adarn_zero_no_aux",
    "text_encoder_type": "pretrained",
    "pretrained_projector_type": "residual_mlp",
    "latent_patch_size": 1,
    "use_duration_predictor": True,
    "use_speaker_condition": True,
    "use_caption_condition": True,
    "text_add_bos": True,
    "caption_add_bos": True,
    "text_tokenizer_repo": "sbintuitions/modernbert-ja-310m",
    "duration_caption_pooling": "masked_mean",
}
REQUIRED_CONDITIONING_TENSORS: frozenset[str] = frozenset(
    {
        "caption_encoder.projector.weight",
        "duration_predictor.token_blocks.0.caption_modulation.weight",
    }
)
MEANFLOW_DELTA_TENSORS: frozenset[str] = frozenset(
    {f"delta_cond_module.{layer_index}.weight" for layer_index in (0, 2, 4)}
)


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    latent_dim: int
    model_dim: int
    num_layers: int
    num_heads: int
    mlp_ratio: float
    text_dim: int
    caption_dim: int
    speaker_dim: int
    speaker_layers: int
    speaker_heads: int
    speaker_patch_size: int
    speaker_mlp_ratio: float
    timestep_embed_dim: int
    adaln_rank: int
    norm_eps: float
    duration_hidden_dim: int
    duration_layers: int
    pretrained_projector_hidden_ratio: float
    max_text_len: int
    max_caption_len: int
    ref_max_seconds: float
    flow_parameterization: FlowParameterization = "rf_velocity"


def validate_model_config(model_config: ModelConfig) -> None:
    """Verify dimension, parity, and range invariants on a parsed checkpoint header."""
    positive_ints = (
        model_config.latent_dim,
        model_config.model_dim,
        model_config.num_layers,
        model_config.num_heads,
        model_config.text_dim,
        model_config.caption_dim,
        model_config.speaker_dim,
        model_config.speaker_layers,
        model_config.speaker_heads,
        model_config.speaker_patch_size,
        model_config.timestep_embed_dim,
        model_config.adaln_rank,
        model_config.duration_hidden_dim,
        model_config.duration_layers,
        model_config.max_text_len,
        model_config.max_caption_len,
    )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in positive_ints
    ):
        raise ValueError("Irodori-TTS checkpoint dimensions must be positive integers")
    else:
        pass
    positive_floats = (
        model_config.mlp_ratio,
        model_config.speaker_mlp_ratio,
        model_config.norm_eps,
        model_config.pretrained_projector_hidden_ratio,
        model_config.ref_max_seconds,
    )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
        for value in positive_floats
    ):
        raise ValueError(
            "Irodori-TTS checkpoint ratios and tolerances must be positive numbers"
        )
    else:
        pass
    if (
        model_config.num_heads < 2
        or model_config.model_dim % model_config.num_heads != 0
        or (model_config.model_dim // model_config.num_heads) % 2 != 0
        or model_config.speaker_dim % model_config.speaker_heads != 0
        or (model_config.speaker_dim // model_config.speaker_heads) % 2 != 0
        or model_config.timestep_embed_dim % 2 != 0
        or int(model_config.model_dim * model_config.mlp_ratio) <= 0
        or int(model_config.speaker_dim * model_config.speaker_mlp_ratio) <= 0
        or round(model_config.text_dim * model_config.pretrained_projector_hidden_ratio)
        <= 0
        or round(
            model_config.caption_dim * model_config.pretrained_projector_hidden_ratio
        )
        <= 0
    ):
        raise ValueError(
            "Irodori-TTS checkpoint head or embedding dimensions are invalid"
        )
    else:
        pass


def parse_header(
    metadata: dict[str, str], tensor_names: set[str]
) -> tuple[ModelConfig, dict[str, JsonValue]]:
    try:
        raw_config = json.loads(metadata["config_json"])
        encoder_config = json.loads(metadata["text_encoder_config_json"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid Irodori-TTS checkpoint metadata") from exc
    if not isinstance(raw_config, dict) or not isinstance(encoder_config, dict):
        raise ValueError("Expected Irodori-TTS model and encoder configuration objects")
    else:
        pass
    if encoder_config.get("model_type") != "modernbert" or any(
        raw_config.get(field_name) != expected_value
        for field_name, expected_value in REQUIRED_CONFIG_VALUES.items()
    ):
        raise ValueError("Unsupported Irodori-TTS checkpoint configuration")
    else:
        pass
    raw_flow = raw_config.get("flow_parameterization", "rf_velocity")
    if raw_flow == "rf_velocity":
        flow_parameterization: FlowParameterization = "rf_velocity"
    elif raw_flow == "meanflow":
        flow_parameterization = "meanflow"
    else:
        raise ValueError("Incompatible Irodori-TTS flow or conditioning weights")
    config_kwargs = {
        config_field.name: raw_config[config_field.name]
        for config_field in fields(ModelConfig)
        if config_field.name in raw_config
        and config_field.name != "flow_parameterization"
    }
    try:
        model_config = ModelConfig(
            **config_kwargs, flow_parameterization=flow_parameterization
        )
    except TypeError as exc:
        raise ValueError("Incomplete Irodori-TTS model configuration") from exc
    validate_model_config(model_config)
    expected_delta_tensors = (
        MEANFLOW_DELTA_TENSORS
        if model_config.flow_parameterization == "meanflow"
        else frozenset()
    )
    delta_tensors = {
        tensor_name
        for tensor_name in tensor_names
        if tensor_name.startswith("delta_cond_module.")
    }
    if (
        delta_tensors != expected_delta_tensors
        or not REQUIRED_CONDITIONING_TENSORS <= tensor_names
    ):
        raise ValueError("Incompatible Irodori-TTS flow or conditioning weights")
    else:
        return model_config, encoder_config


def read_header(directory: Path) -> tuple[ModelConfig, dict[str, JsonValue]]:
    with safe_open(directory / "model.safetensors", framework="pt") as weights:
        return parse_header(weights.metadata() or {}, set(weights.keys()))


def snapshot_commit_revision(cached_snapshot: Path, revision: str | None) -> str | None:
    snapshot_name = cached_snapshot.name
    if (
        cached_snapshot.parent.name == "snapshots"
        and len(snapshot_name) == 40
        and all(ch in "0123456789abcdef" for ch in snapshot_name.lower())
    ):
        return snapshot_name
    else:
        return revision


def ensure_snapshot_files(
    model_path: str,
    cached_snapshot: Path,
    filenames: tuple[str, ...],
    snapshot_revision: str | None,
) -> bool:
    for filename in filenames:
        if (cached_snapshot / filename).is_file():
            continue
        else:
            pass
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=model_path,
                    filename=filename,
                    revision=snapshot_revision,
                )
            )
        except (OSError, ValueError):
            return False
        snapshot_root = downloaded.parents[len(Path(filename).parts) - 1]
        if (
            snapshot_root != cached_snapshot
            or (snapshot_root / "config.json").is_file()
        ):
            return False
        else:
            pass
    return True


def local_architecture(directory: Path) -> str | None:
    if (directory / "config.json").is_file() or not all(
        (directory / filename).is_file() for filename in REQUIRED_FILES
    ):
        return None
    else:
        pass
    try:
        read_header(directory)
    except (OSError, SafetensorError, ValueError):
        return None
    return ARCHITECTURE


def cached_weights_architecture(
    model_path: str,
    cached_snapshot: Path,
    revision: str | None = None,
) -> str | None:
    """Validate cached weights locally and fetch only missing tokenizer files when online."""
    if (cached_snapshot / "config.json").is_file():
        return None
    else:
        pass
    try:
        read_header(cached_snapshot)
    except (OSError, SafetensorError, ValueError):
        return None
    snapshot_revision = snapshot_commit_revision(cached_snapshot, revision)
    if not ensure_snapshot_files(
        model_path, cached_snapshot, REQUIRED_FILES, snapshot_revision
    ):
        return None
    else:
        return ARCHITECTURE


def try_resolve_arch_from_irodori_layout(
    model_path: str, revision: str | None = None
) -> str | None:
    """Resolve Irodori-TTS v4.1 from its configless safetensors layout."""
    local_directory = Path(model_path)
    if local_directory.is_dir():
        return local_architecture(local_directory)
    else:
        pass
    try:
        cached_weights = hf_hub_download(
            repo_id=model_path,
            filename="model.safetensors",
            revision=revision,
            local_files_only=True,
        )
    except (OSError, ValueError):
        pass
    else:
        return cached_weights_architecture(
            model_path, Path(cached_weights).parent, revision
        )
    try:
        cached_marker = hf_hub_download(
            repo_id=model_path,
            filename=LAYOUT_MARKER,
            revision=revision,
        )
    except (OSError, ValueError):
        return None
    cached_snapshot = Path(cached_marker).parent.parent
    if (cached_snapshot / "model.safetensors").is_file():
        return cached_weights_architecture(model_path, cached_snapshot, revision)
    elif (cached_snapshot / "config.json").is_file():
        return None
    else:
        pass
    snapshot_revision = snapshot_commit_revision(cached_snapshot, revision)
    if not ensure_snapshot_files(
        model_path, cached_snapshot, TOKENIZER_FILES, snapshot_revision
    ):
        return None
    else:
        pass
    try:
        header = HfApi().parse_safetensors_file_metadata(
            model_path, "model.safetensors", revision=snapshot_revision
        )
        parse_header(header.metadata or {}, set(header.tensors))
    except (
        OSError,
        ValueError,
        NotASafetensorsRepoError,
        SafetensorsParsingError,
    ):
        return None
    return ARCHITECTURE
