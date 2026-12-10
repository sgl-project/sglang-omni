# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses and asset path resolution for native dots TTS."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

TTS_INTERLEAVE_PREFIX = "[\u6d41\u5f0f\u8bed\u97f3\u5408\u6210]"
DOTS_YIELD_TOKEN = "<|audio_gen_yield|>"
TEXT_COND_END_TOKEN = "<|text_cond_end|>"
AUDIO_GEN_START_TOKEN = "<|audio_gen_start|>"
DOTS_SAMPLE_RATE_HZ = 48000
SPEAKER_SAMPLE_RATE_HZ = 16000
FRAMES_PER_PATCH = 2
DEFAULT_SPEECH_DELAY_FRAMES = 2
DEFAULT_SPEAKER_SCALE = 1.5
DEFAULT_GUIDANCE_SCALE = 1.2
DEFAULT_ODE_STEPS = 10
DEFAULT_EOS_THRESHOLD = 0.8
DEFAULT_INITIAL_SILENCE_PATCHES = 2


@dataclass(frozen=True, kw_only=True)
class DotsPatchEncoderConfig:
    num_layers: int
    num_heads: int
    hidden_size: int
    ffn_hidden_size: int
    norm_layer: str
    input_dim: int
    causal: bool
    qkv_bias: bool
    qk_norm: bool
    rotary_bias: bool
    rotary_theta: float


@dataclass(frozen=True, kw_only=True)
class DotsDiTConfig:
    num_layers: int
    num_heads: int
    hidden_size: int
    ffn_hidden_size: int
    modulation: bool
    qkv_bias: bool
    qk_norm: bool
    norm_layer: str
    rotary_bias: bool
    rotary_theta: float


@dataclass(frozen=True, kw_only=True)
class DotsVocoderConfig:
    sample_rate: int
    upsample_rates: tuple[int, ...]
    upsample_kernel_sizes: tuple[int, ...]
    upsample_initial_channel: int
    resblock: str
    resblock_kernel_sizes: tuple[int, ...]
    resblock_dilation_sizes: tuple[tuple[int, ...], ...]
    downsample_rates: tuple[int, ...]
    downsample_channels: tuple[int, ...]
    activation: str
    snake_logscale: bool
    latent_dim: int
    causal: bool
    mi_num_layers: int
    causal_encoder: bool
    use_bias_at_final: bool
    use_tanh_at_final: bool
    num_decoder_lookahead: int
    num_encoder_lookahead: int


@dataclass(frozen=True, kw_only=True)
class DotsLlmConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool


@dataclass(frozen=True, kw_only=True)
class DotsModelConfig:
    latent_dim: int
    patch_size: int
    campplus_embedding_size: int
    xvec_max_audio_seconds: float
    fm_sigma: float
    patch_encoder: DotsPatchEncoderConfig
    dit: DotsDiTConfig
    vocoder: DotsVocoderConfig
    llm: DotsLlmConfig


@dataclass(frozen=True, kw_only=True)
class DotsBundlePaths:
    dots_base_dir: Path
    core_weights_path: Path
    vocoder_weights_path: Path
    speaker_weights_path: Path
    latent_stats_path: Path
    voices_dir: Path | None
    amphionlive_manifest_path: Path | None


def read_int_field(mapping: Mapping[str, object], field_name: str, default: int) -> int:
    value = mapping.get(field_name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {field_name}, got {value!r}")
    else:
        return value


def read_float_field(
    mapping: Mapping[str, object], field_name: str, default: float
) -> float:
    value = mapping.get(field_name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected float for {field_name}, got {value!r}")
    else:
        return float(value)


def read_bool_field(
    mapping: Mapping[str, object], field_name: str, default: bool
) -> bool:
    value = mapping.get(field_name, default)
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool for {field_name}, got {value!r}")
    else:
        return value


def read_str_field(mapping: Mapping[str, object], field_name: str, default: str) -> str:
    value = mapping.get(field_name, default)
    if not isinstance(value, str):
        raise ValueError(f"Expected str for {field_name}, got {value!r}")
    else:
        return value


def read_int_tuple(mapping: Mapping[str, object], field_name: str) -> tuple[int, ...]:
    value = mapping.get(field_name)
    if not isinstance(value, list):
        raise ValueError(f"Expected list of ints for {field_name}, got {value!r}")
    else:
        items: list[int] = []
        for element in value:
            if isinstance(element, bool) or not isinstance(element, int):
                raise ValueError(
                    f"Expected int element in {field_name}, got {element!r}"
                )
            else:
                items.append(element)
        return tuple(items)


def read_nested_int_tuples(
    mapping: Mapping[str, object], field_name: str
) -> tuple[tuple[int, ...], ...]:
    value = mapping.get(field_name)
    if not isinstance(value, list):
        raise ValueError(f"Expected nested int lists for {field_name}, got {value!r}")
    else:
        groups: list[tuple[int, ...]] = []
        for group in value:
            if not isinstance(group, list):
                raise ValueError(f"Expected inner list in {field_name}, got {group!r}")
            else:
                items: list[int] = []
                for element in group:
                    if isinstance(element, bool) or not isinstance(element, int):
                        raise ValueError(
                            f"Expected int element in {field_name}, got {element!r}"
                        )
                    else:
                        items.append(element)
                groups.append(tuple(items))
        return tuple(groups)


def read_section(
    mapping: Mapping[str, object], section_name: str
) -> Mapping[str, object]:
    section = mapping.get(section_name)
    if not isinstance(section, Mapping):
        raise ValueError(f"Missing or invalid config section: {section_name}")
    else:
        return section


def resolve_dots_bundle_paths(model_path: str | Path) -> DotsBundlePaths:
    """Resolve either an exported AmphionLive directory or a standalone dots base directory."""
    root_dir = Path(model_path)
    talker_dir = root_dir / "talker"
    amphionlive_manifest = root_dir / "amphionlive.json"
    if (talker_dir / "dots_base").is_dir():
        dots_base_dir = talker_dir / "dots_base"
        trained_core = talker_dir / "dots_core.safetensors"
        if trained_core.is_file():
            core_weights_path = trained_core
        else:
            core_weights_path = dots_base_dir / "model.safetensors"
        voices_candidate = root_dir / "voices"
        voices_dir = voices_candidate if voices_candidate.is_dir() else None
        manifest_path = amphionlive_manifest if amphionlive_manifest.is_file() else None
    elif (root_dir / "config.json").is_file() and (
        root_dir / "llm_config.json"
    ).is_file():
        dots_base_dir = root_dir
        trained_core = root_dir / "dots_core.safetensors"
        if trained_core.is_file():
            core_weights_path = trained_core
        else:
            core_weights_path = root_dir / "model.safetensors"
        voices_candidate = root_dir / "voices"
        voices_dir = voices_candidate if voices_candidate.is_dir() else None
        manifest_path = amphionlive_manifest if amphionlive_manifest.is_file() else None
    else:
        raise FileNotFoundError(f"Could not locate dots talker assets under {root_dir}")

    vocoder_weights_path = dots_base_dir / "vocoder.safetensors"
    speaker_weights_path = dots_base_dir / "speaker_encoder.safetensors"
    latent_stats_path = dots_base_dir / "latent_stats.pt"
    for required_path in (
        core_weights_path,
        vocoder_weights_path,
        speaker_weights_path,
        latent_stats_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing required talker asset: {required_path}")
        else:
            pass
    return DotsBundlePaths(
        dots_base_dir=dots_base_dir,
        core_weights_path=core_weights_path,
        vocoder_weights_path=vocoder_weights_path,
        speaker_weights_path=speaker_weights_path,
        latent_stats_path=latent_stats_path,
        voices_dir=voices_dir,
        amphionlive_manifest_path=manifest_path,
    )


def load_dots_model_config(dots_base_dir: Path) -> DotsModelConfig:
    """Load DotsModelConfig from config.json and llm_config.json."""
    raw_model = json.loads((dots_base_dir / "config.json").read_text(encoding="utf-8"))
    raw_llm = json.loads(
        (dots_base_dir / "llm_config.json").read_text(encoding="utf-8")
    )
    if not isinstance(raw_model, Mapping) or not isinstance(raw_llm, Mapping):
        raise ValueError(f"Invalid JSON config files under {dots_base_dir}")
    else:
        pass

    patch_section = read_section(raw_model, "PatchEncoder")
    dit_section = read_section(raw_model, "DiT")
    vocoder_section = read_section(raw_model, "vocoder")

    # Trained patch encoder layers omit QK norm and rotary embeddings even if declared in JSON.
    patch_encoder_config = DotsPatchEncoderConfig(
        num_layers=read_int_field(patch_section, "num_layers", 24),
        num_heads=read_int_field(patch_section, "num_heads", 16),
        hidden_size=read_int_field(patch_section, "hidden_size", 1024),
        ffn_hidden_size=read_int_field(patch_section, "ffn_hidden_size", 4096),
        norm_layer=read_str_field(patch_section, "norm_layer", "RMSNorm"),
        input_dim=read_int_field(patch_section, "input_dim", 128),
        causal=read_bool_field(patch_section, "causal", True),
        qkv_bias=False,
        qk_norm=False,
        rotary_bias=False,
        rotary_theta=read_float_field(patch_section, "rotary_theta", 10000.0),
    )

    dit_config = DotsDiTConfig(
        num_layers=read_int_field(dit_section, "num_layers", 18),
        num_heads=read_int_field(dit_section, "num_heads", 16),
        hidden_size=read_int_field(dit_section, "hidden_size", 1024),
        ffn_hidden_size=read_int_field(dit_section, "ffn_hidden_size", 4096),
        modulation=read_bool_field(dit_section, "modulation", True),
        qkv_bias=read_bool_field(dit_section, "qkv_bias", False),
        qk_norm=read_bool_field(dit_section, "qk_norm", True),
        norm_layer=read_str_field(dit_section, "norm_layer", "RMSNorm"),
        rotary_bias=read_bool_field(dit_section, "rotary_bias", True),
        rotary_theta=read_float_field(dit_section, "rotary_theta", 10000.0),
    )

    vocoder_config = DotsVocoderConfig(
        sample_rate=read_int_field(vocoder_section, "sample_rate", DOTS_SAMPLE_RATE_HZ),
        upsample_rates=read_int_tuple(vocoder_section, "upsample_rates"),
        upsample_kernel_sizes=read_int_tuple(vocoder_section, "upsample_kernel_sizes"),
        upsample_initial_channel=read_int_field(
            vocoder_section, "upsample_initial_channel", 1536
        ),
        resblock=read_str_field(vocoder_section, "resblock", "1"),
        resblock_kernel_sizes=read_int_tuple(vocoder_section, "resblock_kernel_sizes"),
        resblock_dilation_sizes=read_nested_int_tuples(
            vocoder_section, "resblock_dilation_sizes"
        ),
        downsample_rates=read_int_tuple(vocoder_section, "downsample_rates"),
        downsample_channels=read_int_tuple(vocoder_section, "downsample_channels"),
        activation=read_str_field(vocoder_section, "activation", "snakebeta"),
        snake_logscale=read_bool_field(vocoder_section, "snake_logscale", True),
        latent_dim=read_int_field(vocoder_section, "latent_dim", 128),
        causal=read_bool_field(vocoder_section, "causal", True),
        mi_num_layers=read_int_field(vocoder_section, "mi_num_layers", 4),
        causal_encoder=read_bool_field(vocoder_section, "causal_encoder", True),
        use_bias_at_final=read_bool_field(vocoder_section, "use_bias_at_final", False),
        use_tanh_at_final=read_bool_field(vocoder_section, "use_tanh_at_final", False),
        num_decoder_lookahead=read_int_field(
            vocoder_section, "num_decoder_lookahead", 2
        ),
        num_encoder_lookahead=read_int_field(
            vocoder_section, "num_encoder_lookahead", 2
        ),
    )

    llm_config = DotsLlmConfig(
        vocab_size=read_int_field(raw_llm, "vocab_size", 151672),
        hidden_size=read_int_field(raw_llm, "hidden_size", 1536),
        intermediate_size=read_int_field(raw_llm, "intermediate_size", 8960),
        num_hidden_layers=read_int_field(raw_llm, "num_hidden_layers", 28),
        num_attention_heads=read_int_field(raw_llm, "num_attention_heads", 12),
        num_key_value_heads=read_int_field(raw_llm, "num_key_value_heads", 2),
        rms_norm_eps=read_float_field(raw_llm, "rms_norm_eps", 1e-6),
        rope_theta=read_float_field(raw_llm, "rope_theta", 1000000.0),
        max_position_embeddings=read_int_field(
            raw_llm, "max_position_embeddings", 131072
        ),
        tie_word_embeddings=read_bool_field(raw_llm, "tie_word_embeddings", True),
    )

    return DotsModelConfig(
        latent_dim=read_int_field(raw_model, "latent_dim", 128),
        patch_size=read_int_field(raw_model, "patch_size", 4),
        campplus_embedding_size=read_int_field(
            raw_model, "campplus_embedding_size", 512
        ),
        xvec_max_audio_seconds=read_float_field(
            raw_model, "xvec_max_audio_seconds", 10.0
        ),
        fm_sigma=read_float_field(raw_model, "fm_sigma", 0.0),
        patch_encoder=patch_encoder_config,
        dit=dit_config,
        vocoder=vocoder_config,
        llm=llm_config,
    )


def load_latent_stats(
    latent_stats_path: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load latent mean and standard deviation tensors onto the target device."""
    raw_stats = torch.load(latent_stats_path, map_location="cpu", weights_only=False)
    if not isinstance(raw_stats, Mapping):
        raise ValueError(f"Expected dict in {latent_stats_path}, got {type(raw_stats)}")
    else:
        pass
    global_mean = torch.as_tensor(raw_stats["mean"], dtype=torch.float32, device=device)
    global_var = torch.as_tensor(raw_stats["var"], dtype=torch.float32, device=device)
    return global_mean, torch.sqrt(global_var)


def load_talker_manifest_flags(
    manifest_path: Path | None,
) -> tuple[bool, int, str]:
    """Read talker_number_words, speech_delay_frames, and yield token from amphionlive.json."""
    if manifest_path is None or not manifest_path.is_file():
        return True, DEFAULT_SPEECH_DELAY_FRAMES, DOTS_YIELD_TOKEN
    else:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, Mapping):
            raise ValueError(f"Invalid manifest JSON at {manifest_path}")
        else:
            return (
                read_bool_field(raw_manifest, "talker_number_words", True),
                read_int_field(
                    raw_manifest, "speech_delay_frames", DEFAULT_SPEECH_DELAY_FRAMES
                ),
                read_str_field(raw_manifest, "dots_yield_token", DOTS_YIELD_TOKEN),
            )
