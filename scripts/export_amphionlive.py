# SPDX-License-Identifier: Apache-2.0
"""Assemble and verify a self-contained AmphionLive-1.0 serving bundle from published HF checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from pydantic import JsonValue
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import AutoTokenizer

from sglang_omni.models.amphionlive.spec import AmphionLiveSpec, FrontendContract

logger = logging.getLogger(__name__)

DEFAULT_TALKER_REPO = "AmphionLive/AmphionLive-1.0-Talker"
DEFAULT_ENCODER_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
DEFAULT_CONTRACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "sglang_omni"
    / "models"
    / "amphionlive"
    / "assets"
    / "frontend_contract_v5_1.json"
)

DEFAULT_ATT_CONTEXT_SIZE: list[int] = [56, 1]
DEFAULT_ENCODER_PRIME_FRAMES = 76
DEFAULT_USER_FRAME_LAG = 1
DEFAULT_YIELD_READOUT = "real"
DEFAULT_YIELD_THRESHOLD = 0.03
DEFAULT_YIELD_WINDOW_FRAMES = 3
DEFAULT_MIN_USER_SPEECH_FRAMES = 3
DEFAULT_YIELD_SPEECH_GRACE_FRAMES = 3
DEFAULT_START_PAD_BIAS = -1.5
DEFAULT_BIAS_WINDOW_FRAMES: list[int] = [10, 38]
DEFAULT_EOS_THRESHOLD = 0.8
DEFAULT_DOTS_YIELD_TOKEN = "<|audio_gen_yield|>"

THINKER_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)
REQUIRED_TALKER_FILES: tuple[str, ...] = (
    "config.json",
    "llm_config.json",
    "model.safetensors",
    "vocoder.safetensors",
    "speaker_encoder.safetensors",
    "latent_stats.pt",
)
ENCODER_IGNORE_PATTERNS: list[str] = [
    "*.nemo",
    "*.gguf",
    "*.png",
    "*.jpg",
    "*.jpeg",
]


def read_json_object(json_path: Path) -> dict[str, JsonValue]:
    loaded: object = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {json_path}")
    else:
        return loaded


def resolve_source_dir(
    source: str,
    *,
    ignore_patterns: list[str] | None = None,
) -> Path:
    """Resolve a local directory path or download a published Hugging Face repo snapshot."""
    candidate = Path(source).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    else:
        logger.info("Downloading Hugging Face snapshot for %s", source)
        downloaded = snapshot_download(
            repo_id=source,
            ignore_patterns=ignore_patterns,
        )
        return Path(downloaded).resolve()


def link_or_copy(source: Path, destination: Path, *, copy_assets: bool) -> None:
    resolved_source = source.resolve()
    resolved_destination = (
        destination.resolve()
        if destination.exists() or destination.is_symlink()
        else destination.parent.resolve() / destination.name
    )
    if resolved_source == resolved_destination:
        raise ValueError(
            f"Refusing in-place overwrite: source {source} and destination "
            f"{destination} resolve to the same path"
        )
    elif resolved_source.is_dir() and resolved_source in resolved_destination.parents:
        raise ValueError(
            f"Refusing nested overwrite: destination {destination} is inside source {source}"
        )
    else:
        pass
    if destination.exists() or destination.is_symlink():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    else:
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    if copy_assets:
        if resolved_source.is_dir():
            shutil.copytree(resolved_source, destination)
        else:
            shutil.copy2(resolved_source, destination)
    else:
        destination.symlink_to(
            resolved_source, target_is_directory=resolved_source.is_dir()
        )


def resolve_backbone_shards(thinker_dir: Path) -> tuple[list[Path], Path | None]:
    """Return backbone safetensors shards and optional shard index from a published HF repo."""
    index_path = thinker_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = read_json_object(index_path)
        raw_weight_map = index_data.get("weight_map")
        if not isinstance(raw_weight_map, Mapping) or not raw_weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        else:
            shard_names = sorted(
                {str(shard_name) for shard_name in raw_weight_map.values()}
            )
            shard_paths = [thinker_dir / shard_name for shard_name in shard_names]
            missing = [path for path in shard_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing backbone shards referenced by {index_path}: {missing}"
                )
            else:
                return shard_paths, index_path
    else:
        single_shard = thinker_dir / "model.safetensors"
        if not single_shard.is_file():
            raise FileNotFoundError(
                f"Expected model.safetensors or model.safetensors.index.json in {thinker_dir}"
            )
        else:
            return [single_shard], None


def merge_duplex_heads(
    thinker_dir: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, JsonValue]]:
    """Merge published heads.safetensors + audio_proj.safetensors and infer head architecture."""
    heads_path = thinker_dir / "heads.safetensors"
    audio_proj_path = thinker_dir / "audio_proj.safetensors"
    for required_path in (heads_path, audio_proj_path):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Published AmphionLive checkpoint missing {required_path.name} in {thinker_dir}"
            )
        else:
            pass

    heads = load_safetensors(str(heads_path))
    audio_proj = load_safetensors(str(audio_proj_path))
    merged: dict[str, torch.Tensor] = dict(heads)
    for key, tensor in audio_proj.items():
        prefixed_key = key if key.startswith("audio_proj.") else f"audio_proj.{key}"
        merged[prefixed_key] = tensor

    encoder_dim = int(merged["audio_proj.norm.weight"].shape[0])
    fusion_dim = int(merged["fusion.norm.weight"].shape[0])
    open_user_norm = "fusion.text_rms" in merged

    fusion_rel_bias_keys = sorted(
        key
        for key in merged
        if key.startswith("fusion.window_transformer.")
        and key.endswith(".relative_bias")
    )
    if fusion_rel_bias_keys:
        fusion_window_frames = 1 + sum(
            int(merged[key].shape[1]) - 1 for key in fusion_rel_bias_keys
        )
    else:
        fusion_window_frames = 37

    yield_layer_indices = sorted(
        {
            int(key.split(".")[2])
            for key in merged
            if key.startswith("audio_yield_head.layers.")
        }
    )
    yield_audio_config: dict[str, JsonValue] | None = None
    yield_audio_banded = False
    if yield_layer_indices:
        yield_audio_dim = int(merged["audio_yield_head.audio_proj.0.weight"].shape[0])
        yield_dim = int(merged["audio_yield_head.audio_proj.1.weight"].shape[0])
        ffn_hidden = int(merged["audio_yield_head.layers.0.linear1.weight"].shape[0])
        yield_rel_bias_keys = sorted(
            key
            for key in merged
            if key.startswith("audio_yield_head.layers.")
            and key.endswith(".relative_bias")
        )
        yield_audio_banded = bool(yield_rel_bias_keys)
        if yield_rel_bias_keys:
            num_heads = int(merged[yield_rel_bias_keys[0]].shape[0])
            yield_window_frames = 1 + sum(
                int(merged[key].shape[1]) - 1 for key in yield_rel_bias_keys
            )
        else:
            num_heads = 8
            yield_window_frames = fusion_window_frames
        yield_audio_config = {
            "audio_dim": yield_audio_dim,
            "dim": yield_dim,
            "window_frames": yield_window_frames,
            "num_layers": len(yield_layer_indices),
            "num_heads": num_heads,
            "ffn_mult": max(1, ffn_hidden // yield_dim),
            "null_hidden": "audio_yield_head.null_hidden" in merged,
        }
    else:
        pass

    inferred: dict[str, JsonValue] = {
        "encoder_dim": encoder_dim,
        "fusion_dim": fusion_dim,
        "fusion_window_frames": fusion_window_frames,
        "open_user_norm": open_user_norm,
        "yield_audio_config": yield_audio_config,
        "yield_audio_banded": yield_audio_banded,
    }
    return merged, inferred


def resolve_special_token_ids(thinker_dir: Path) -> dict[str, int]:
    tokenizer = AutoTokenizer.from_pretrained(str(thinker_dir), local_files_only=True)
    token_ids: dict[str, int] = {}
    for field_name, token_text in (
        ("im_start_id", "<|im_start|>"),
        ("im_end_id", "<|im_end|>"),
        ("tool_open_id", "<tool_call>"),
        ("tool_close_id", "</tool_call>"),
    ):
        token_id = tokenizer.convert_tokens_to_ids(token_text)
        if not isinstance(token_id, int) or token_id < 0:
            raise ValueError(
                f"Tokenizer in {thinker_dir} missing required token {token_text!r}"
            )
        else:
            token_ids[field_name] = int(token_id)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    else:
        pass
    if pad_token_id is None:
        raise ValueError(
            f"Tokenizer in {thinker_dir} defines neither pad_token_id nor eos_token_id"
        )
    else:
        token_ids["pad_id"] = int(pad_token_id)
    return token_ids


def resolve_contract_path(
    contract_override: Path | None,
    expected_sha256: str | None,
) -> tuple[Path, str]:
    contract_path = (
        contract_override.expanduser().resolve()
        if contract_override is not None
        else DEFAULT_CONTRACT_PATH
    )
    if not contract_path.is_file():
        raise FileNotFoundError(f"Frontend contract not found at {contract_path}")
    else:
        pass
    contract = FrontendContract.from_file(contract_path)
    contract_sha = contract.sha256
    if expected_sha256 and contract_sha != expected_sha256:
        raise ValueError(
            f"Frontend contract sha256 mismatch: {contract_sha} != {expected_sha256} "
            f"(from {contract_path})"
        )
    else:
        pass
    return contract_path, contract_sha


def validate_talker_dir(talker_dir: Path) -> None:
    missing = [
        name for name in REQUIRED_TALKER_FILES if not (talker_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Talker directory {talker_dir} missing required files: {missing}"
        )
    else:
        pass


def validate_encoder_dir(encoder_dir: Path) -> None:
    missing = [
        name
        for name in ("config.json", "model.safetensors")
        if not (encoder_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Encoder directory {encoder_dir} missing required files: {missing}"
        )
    else:
        pass


def export_hf_bundle(
    thinker_source: str,
    output_dir: Path,
    *,
    talker_source: str = DEFAULT_TALKER_REPO,
    encoder_source: str = DEFAULT_ENCODER_REPO,
    contract_path: Path | None = None,
    voices_dir: Path | None = None,
    copy_assets: bool = False,
) -> Path:
    """Assemble a self-contained AmphionLive-1.0 serving bundle from published HF repos."""
    thinker_dir = resolve_source_dir(thinker_source)
    talker_dir = resolve_source_dir(talker_source)
    encoder_dir = resolve_source_dir(
        encoder_source, ignore_patterns=ENCODER_IGNORE_PATTERNS
    )

    validate_talker_dir(talker_dir)
    validate_encoder_dir(encoder_dir)

    hf_config = read_json_object(thinker_dir / "config.json")
    duplex_config = read_json_object(thinker_dir / "duplex_config.json")

    model_type = hf_config.get("model_type")
    if model_type not in ("qwen3_5_text", "qwen3"):
        raise ValueError(
            f"Unsupported Thinker model_type {model_type!r} in {thinker_dir / 'config.json'}"
        )
    else:
        pass
    hidden_size = int(hf_config["hidden_size"])
    vocab_size = int(hf_config["vocab_size"])

    shard_paths, index_path = resolve_backbone_shards(thinker_dir)
    merged_heads, inferred_heads = merge_duplex_heads(thinker_dir)
    token_ids = resolve_special_token_ids(thinker_dir)

    raw_expected_sha = duplex_config.get("frontend_contract_sha256")
    expected_sha = raw_expected_sha if isinstance(raw_expected_sha, str) else None
    resolved_contract_path, contract_sha = resolve_contract_path(
        contract_path, expected_sha
    )

    output_dir = output_dir.expanduser().resolve()
    for label, source_dir in (
        ("thinker", thinker_dir),
        ("talker", talker_dir),
        ("encoder", encoder_dir),
    ):
        if output_dir == source_dir:
            raise ValueError(
                f"Output directory {output_dir} must not match {label} source directory"
            )
        else:
            pass
    if voices_dir is not None:
        resolved_voices_check = voices_dir.expanduser().resolve()
        if output_dir == resolved_voices_check:
            raise ValueError(
                f"Output directory {output_dir} must not match voices source directory"
            )
        else:
            pass
    else:
        pass
    output_dir.mkdir(parents=True, exist_ok=True)

    for shard_path in shard_paths:
        link_or_copy(shard_path, output_dir / shard_path.name, copy_assets=copy_assets)
    if index_path is not None:
        link_or_copy(index_path, output_dir / index_path.name, copy_assets=copy_assets)
    else:
        pass

    for filename in THINKER_METADATA_FILES:
        source_file = thinker_dir / filename
        if source_file.is_file():
            link_or_copy(source_file, output_dir / filename, copy_assets=copy_assets)
        else:
            pass

    save_safetensors(
        merged_heads,
        str(output_dir / "duplex_heads.safetensors"),
        metadata={"format": "pt"},
    )
    shutil.copy2(resolved_contract_path, output_dir / "frontend_contract.json")

    link_or_copy(
        talker_dir, output_dir / "talker" / "dots_base", copy_assets=copy_assets
    )
    link_or_copy(encoder_dir, output_dir / "encoder", copy_assets=copy_assets)

    voices_target = output_dir / "voices"
    if voices_dir is not None:
        resolved_voices = voices_dir.expanduser().resolve()
        if not resolved_voices.is_dir():
            raise FileNotFoundError(f"Voices directory not found: {resolved_voices}")
        else:
            link_or_copy(resolved_voices, voices_target, copy_assets=copy_assets)
    else:
        voices_target.mkdir(parents=True, exist_ok=True)

    speech_delay_frames = int(duplex_config.get("speech_delay_frames", 1))
    header_frames = int(duplex_config.get("header_frames", 0))
    talker_number_words = bool(duplex_config.get("talker_number_words", True))
    fused_call_after_reply = bool(duplex_config.get("fused_call_after_reply", True))

    manifest: dict[str, JsonValue] = {
        "format": "amphionlive_export_v1",
        "source_thinker": thinker_source,
        "source_talker": talker_source,
        "source_encoder": encoder_source,
        "model_type": str(model_type),
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        **token_ids,
        "speech_delay_frames": speech_delay_frames,
        "user_frame_lag": DEFAULT_USER_FRAME_LAG,
        "encoder_prime_frames": DEFAULT_ENCODER_PRIME_FRAMES,
        "att_context_size": list(DEFAULT_ATT_CONTEXT_SIZE),
        **inferred_heads,
        "fused_call_after_reply": fused_call_after_reply,
        "header_frames": header_frames,
        "talker_number_words": talker_number_words,
        "dots_yield_token": DEFAULT_DOTS_YIELD_TOKEN,
        "talker_has_trained_weights": True,
        "talker_bridge_enabled": False,
        "talker_bridge_text_scale": 0.0,
        "decode_preset": {
            "yield_readout": DEFAULT_YIELD_READOUT,
            "yield_threshold": DEFAULT_YIELD_THRESHOLD,
            "yield_window": DEFAULT_YIELD_WINDOW_FRAMES,
            "min_user_speech_frames": DEFAULT_MIN_USER_SPEECH_FRAMES,
            "yield_speech_grace_frames": DEFAULT_YIELD_SPEECH_GRACE_FRAMES,
            "start_pad_bias": DEFAULT_START_PAD_BIAS,
            "bias_window": list(DEFAULT_BIAS_WINDOW_FRAMES),
            "eos_threshold": DEFAULT_EOS_THRESHOLD,
        },
        "frontend_contract_sha256": contract_sha,
    }
    (output_dir / "amphionlive.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_dir


def verify_export_directory(export_dir: Path) -> dict[str, JsonValue]:
    """Verify that an exported AmphionLive bundle contains all required serving assets."""
    export_dir = export_dir.expanduser().resolve()
    required_files = (
        "amphionlive.json",
        "config.json",
        "duplex_heads.safetensors",
        "frontend_contract.json",
        "tokenizer.json",
    )
    missing_files = [
        name for name in required_files if not (export_dir / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Export directory {export_dir} missing required files: {missing_files}"
        )
    else:
        pass

    required_dirs = ("encoder", "talker/dots_base")
    missing_dirs = [name for name in required_dirs if not (export_dir / name).is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            f"Export directory {export_dir} missing required directories: {missing_dirs}"
        )
    else:
        pass

    validate_talker_dir(export_dir / "talker" / "dots_base")
    validate_encoder_dir(export_dir / "encoder")

    loaded_spec = AmphionLiveSpec.from_model_dir(export_dir)
    contract = FrontendContract.from_file(export_dir / "frontend_contract.json")
    if (
        loaded_spec.frontend_contract_sha256
        and loaded_spec.frontend_contract_sha256 != contract.sha256
    ):
        raise ValueError(
            "Exported frontend_contract.json sha256 disagrees with amphionlive.json: "
            f"{contract.sha256} != {loaded_spec.frontend_contract_sha256}"
        )
    else:
        pass

    shard_paths, _ = resolve_backbone_shards(export_dir)

    with safe_open(
        str(export_dir / "duplex_heads.safetensors"), framework="pt"
    ) as handle:
        heads_keys = list(handle.keys())
        for tensor_key in heads_keys:
            tensor = handle.get_tensor(tensor_key)
            if not torch.isfinite(tensor).all():
                raise ValueError(
                    f"Non-finite values in duplex_heads tensor {tensor_key}"
                )
            else:
                pass

    voices_dir = export_dir / "voices"
    voice_count = len(list(voices_dir.glob("*.wav"))) if voices_dir.is_dir() else 0

    return {
        "export_dir": str(export_dir),
        "model_type": loaded_spec.model_type,
        "hidden_size": loaded_spec.hidden_size,
        "vocab_size": loaded_spec.vocab_size,
        "shard_count": len(shard_paths),
        "duplex_heads_tensor_count": len(heads_keys),
        "talker_ready": True,
        "encoder_ready": True,
        "voice_wav_count": voice_count,
    }


def parse_cli_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assemble or verify a self-contained AmphionLive-1.0 serving bundle "
            "from published Hugging Face checkpoints."
        )
    )
    parser.add_argument(
        "--thinker",
        type=str,
        default=None,
        help=(
            "Published Thinker HF repo ID (e.g. AmphionLive/AmphionLive-1.0-9B, "
            "AmphionLive/AmphionLive-1.0-9B-FP8, AmphionLive/AmphionLive-1.0-4B, "
            "AmphionLive/AmphionLive-1.0-1.7B) or local directory."
        ),
    )
    parser.add_argument(
        "--talker",
        type=str,
        default=DEFAULT_TALKER_REPO,
        help=f"Published Talker HF repo ID or local directory (default: {DEFAULT_TALKER_REPO}).",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=DEFAULT_ENCODER_REPO,
        help=f"Published Nemotron streaming encoder HF repo ID or local directory (default: {DEFAULT_ENCODER_REPO}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output serving bundle directory.",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=None,
        help="Optional frontend contract JSON override (defaults to bundled v5.1 contract).",
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=None,
        help="Optional directory of 16 kHz mono WAV reference voices.",
    )
    parser.add_argument(
        "--copy-assets",
        action="store_true",
        help="Copy files instead of symlinking from local/cached directories.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing exported bundle directory.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parsed_arguments = parse_cli_arguments()
    if parsed_arguments.verify:
        if parsed_arguments.thinker is not None:
            raise ValueError(
                "--verify is verify-only and cannot be combined with --thinker "
                "(export already verifies the bundle automatically)"
            )
        else:
            pass
        summary = verify_export_directory(parsed_arguments.output)
        print(json.dumps(summary, indent=2))
    else:
        if not parsed_arguments.thinker:
            raise ValueError("--thinker is required unless --verify is set")
        else:
            pass
        export_hf_bundle(
            parsed_arguments.thinker,
            parsed_arguments.output,
            talker_source=parsed_arguments.talker,
            encoder_source=parsed_arguments.encoder,
            contract_path=parsed_arguments.contract,
            voices_dir=parsed_arguments.voices_dir,
            copy_assets=bool(parsed_arguments.copy_assets),
        )
        summary = verify_export_directory(parsed_arguments.output)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
