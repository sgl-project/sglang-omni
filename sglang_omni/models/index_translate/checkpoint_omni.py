# SPDX-License-Identifier: Apache-2.0
"""Build per-component SGLang views for Index-Translate-Omni checkpoints.

The published packages use component manifests rather than a single
Hugging Face checkpoint:

* 2B/9B FP8: root Qwen3.5-VL config with text_config, vision_config and
  quantization_config; root model.safetensors with language and vision
  tensors; audio/audio.safetensors with audio_model.* and connector.*;
  audio/native-omni-config.json; tokenizer and processor files at the root.
* 35B FP8 flat: root model shards plus audio/audio.safetensors; config and
  tokenizer at the package root, with the actual language config possibly in
  language/config.json.
* Config discovery also accepts Qwen3-Omni style root configs with language/
  text configs and image-processor configs under assets/ (as in the 35B BF16
  manifest). Weight support targets the 2B/9B and 35B FP8 flat layouts with
  audio/audio.safetensors.

prepare_split_views writes <model>/sglang_split_view with a normalized
preprocessing view and one filtered view per stage component. Each component
view has its own config.json and model.safetensors.index.json plus symlinks
to the shared source shards; source tensors are never copied.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoTokenizer

from sglang_omni.models.index_translate.constants import (
    OMNI_DENSE_THINKER_ARCH,
    OMNI_MOE_THINKER_ARCH,
    OMNI_VIEW_DIRNAME,
)
from sglang_omni.models.index_translate.omni.audio_input_rows import (
    AUDIO_INPUT_ROWS_FILENAME,
    AUDIO_INPUT_ROWS_METADATA_FILENAME,
    AUDIO_INPUT_ROWS_TENSOR_NAME,
    AUDIO_INPUT_ROWS_TOKEN_NAMES,
)

SPLIT_MANIFEST_NAME = "split_manifest.json"

TOKENIZER_FILE_NAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)
PROCESSOR_FILE_NAMES = (
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)
TEXT_MODEL_TYPES = ("qwen3_5_text", "qwen3_5_moe_text")
VISION_CONFIG_FIELDS = (
    "depth",
    "hidden_size",
    "hidden_act",
    "intermediate_size",
    "num_heads",
    "in_channels",
    "patch_size",
    "spatial_merge_size",
    "temporal_patch_size",
    "out_hidden_size",
    "num_position_embeddings",
    "initializer_range",
    "rope_parameters",
)
MEDIA_TOKEN_ID_FIELDS = (
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
)
REQUIRED_MEDIA_TOKEN_ID_FIELDS = (
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
)


@dataclass(frozen=True)
class SplitViewPaths:
    """Resolved component view paths for one published package."""

    root: Path
    preprocessing: Path
    language: Path
    vision: Path
    audio: Path
    manifest: Path
    thinker_architecture: str
    layout: str


@dataclass(frozen=True)
class ShardCatalog:
    """Tensor names, source shard files and tensor byte sizes."""

    files: dict[str, Path]
    weight_map: dict[str, str]
    tensor_sizes: dict[str, int]
    tensor_dtypes: dict[str, str]


def mapping_field(
    source: Mapping[str, object] | None, key: str
) -> dict[str, object] | None:
    if source is None:
        return None
    else:
        pass
    value = source.get(key)
    if isinstance(value, dict):
        return value
    else:
        return None


def read_json_object(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    else:
        pass
    return data


def write_json_object(path: Path, data: Mapping[str, object]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(data), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(path)


def link_file(source: Path, destination: Path) -> None:
    resolved_source = source.resolve()
    if destination.is_symlink() and Path(os.readlink(destination)) == resolved_source:
        return
    else:
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    if temporary.is_symlink() or temporary.exists():
        temporary.unlink()
    else:
        pass
    temporary.symlink_to(resolved_source)
    temporary.replace(destination)


def read_safetensors_header(path: Path) -> dict[str, dict[str, object]]:
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"{path} is not a safetensors file")
        else:
            pass
        header_length = struct.unpack("<Q", length_bytes)[0]
        header_data = json.loads(handle.read(header_length))
    if not isinstance(header_data, dict):
        raise ValueError(f"{path} has an invalid safetensors header")
    else:
        pass
    header_data.pop("__metadata__", None)
    tensors: dict[str, dict[str, object]] = {}
    for name, metadata in header_data.items():
        if not isinstance(name, str) or not isinstance(metadata, dict):
            raise ValueError(f"{path} has an invalid safetensors tensor entry")
        else:
            pass
        tensors[name] = metadata
    return tensors


def remove_audio_input_rows_view(language_view: Path) -> None:
    metadata_path = language_view / AUDIO_INPUT_ROWS_METADATA_FILENAME
    rows_destination = language_view / AUDIO_INPUT_ROWS_FILENAME
    if metadata_path.exists():
        metadata_path.unlink()
    else:
        pass
    if rows_destination.is_symlink():
        rows_destination.unlink()
    else:
        pass


def write_audio_input_rows_view(
    source_dir: Path,
    view_root: Path,
    language_view: Path,
    language_config: Mapping[str, object],
) -> None:
    source_rows = None
    for relative_path in (
        Path("audio") / AUDIO_INPUT_ROWS_FILENAME,
        Path("modules") / AUDIO_INPUT_ROWS_FILENAME,
    ):
        candidate = source_dir / relative_path
        if candidate.is_file():
            source_rows = candidate
            break
        else:
            pass
    if source_rows is None:
        remove_audio_input_rows_view(language_view)
        return
    else:
        pass
    header = read_safetensors_header(source_rows)
    hidden_size = language_config.get("hidden_size")
    tensor_metadata = header.get(AUDIO_INPUT_ROWS_TENSOR_NAME)
    if set(header) != {AUDIO_INPUT_ROWS_TENSOR_NAME} or not isinstance(
        hidden_size,
        int,
    ):
        remove_audio_input_rows_view(language_view)
        return
    else:
        pass
    if (
        not isinstance(tensor_metadata, Mapping)
        or tensor_metadata.get("dtype") != "BF16"
        or tensor_metadata.get("shape")
        != [len(AUDIO_INPUT_ROWS_TOKEN_NAMES), hidden_size]
    ):
        remove_audio_input_rows_view(language_view)
        return
    else:
        pass
    tokenizer = AutoTokenizer.from_pretrained(
        str(view_root),
        local_files_only=True,
    )
    vocabulary = tokenizer.get_vocab()
    token_ids = [vocabulary.get(name) for name in AUDIO_INPUT_ROWS_TOKEN_NAMES]
    if not all(isinstance(token_id, int) for token_id in token_ids):
        remove_audio_input_rows_view(language_view)
        return
    else:
        pass
    metadata_path = language_view / AUDIO_INPUT_ROWS_METADATA_FILENAME
    rows_destination = language_view / AUDIO_INPUT_ROWS_FILENAME
    link_file(source_rows, rows_destination)
    write_json_object(
        metadata_path,
        {
            "file": AUDIO_INPUT_ROWS_FILENAME,
            "tensor": AUDIO_INPUT_ROWS_TENSOR_NAME,
            "token_ids": token_ids,
            "token_names": list(AUDIO_INPUT_ROWS_TOKEN_NAMES),
        },
    )


def safetensors_tensor_size(metadata: Mapping[str, object]) -> int:
    offsets = metadata.get("data_offsets")
    if (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(isinstance(value, int) for value in offsets)
    ):
        return int(offsets[1]) - int(offsets[0])
    else:
        raise ValueError("safetensors tensor has no valid data_offsets")


def catalog_shards(files: Mapping[str, Path]) -> ShardCatalog:
    weight_map: dict[str, str] = {}
    tensor_sizes: dict[str, int] = {}
    tensor_dtypes: dict[str, str] = {}
    for filename, path in files.items():
        header = read_safetensors_header(path)
        for tensor_name, metadata in header.items():
            if tensor_name in weight_map:
                raise ValueError(
                    f"duplicate tensor {tensor_name} in {filename} and "
                    f"{weight_map[tensor_name]}"
                )
            else:
                pass
            weight_map[tensor_name] = filename
            tensor_sizes[tensor_name] = safetensors_tensor_size(metadata)
            dtype = metadata.get("dtype")
            if isinstance(dtype, str):
                tensor_dtypes[tensor_name] = dtype
            else:
                pass
    return ShardCatalog(
        files=dict(files),
        weight_map=weight_map,
        tensor_sizes=tensor_sizes,
        tensor_dtypes=tensor_dtypes,
    )


def discover_shard_directory(
    directory: Path,
    *,
    default_name: str,
    shard_pattern: str,
) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    else:
        pass
    index_path = directory / f"{default_name}.index.json"
    if index_path.is_file():
        index = read_json_object(index_path)
        weight_map = index.get("weight_map")
        if isinstance(weight_map, dict):
            shard_names = sorted(
                {value for value in weight_map.values() if isinstance(value, str)}
            )
            files = {
                name: directory / name
                for name in shard_names
                if (directory / name).is_file()
            }
            if files:
                return files
            else:
                pass
        else:
            pass
    else:
        pass
    single = directory / default_name
    if single.is_file():
        return {single.name: single}
    else:
        pass
    return {
        path.name: path
        for path in sorted(directory.glob(shard_pattern))
        if path.is_file()
    }


def discover_audio_shards(model_dir: Path) -> dict[str, Path]:
    audio_dir = model_dir / "audio"
    files = discover_shard_directory(
        audio_dir,
        default_name="audio.safetensors",
        shard_pattern="audio-*-of-*.safetensors",
    )
    if files:
        return files
    else:
        pass
    fallback = audio_dir / "model.safetensors"
    if fallback.is_file():
        return {fallback.name: fallback}
    else:
        return {}


def find_vl_config(
    model_dir: Path, root_config: Mapping[str, object]
) -> dict[str, object] | None:
    candidates: list[dict[str, object]] = [dict(root_config)]
    for path in sorted(model_dir.glob("assets/*/image_processor/config.json")):
        if path.is_file():
            candidates.append(read_json_object(path))
        else:
            pass
    for candidate in candidates:
        text_config = mapping_field(candidate, "text_config")
        vision_config = mapping_field(candidate, "vision_config")
        if text_config is not None and vision_config is not None:
            return candidate
        else:
            pass
    return None


def merge_token_ids(
    target: dict[str, int],
    source: Mapping[str, object] | None,
    keys: tuple[str, ...],
) -> None:
    if source is None:
        return
    else:
        pass
    for key in keys:
        value = source.get(key)
        if isinstance(value, int) and key not in target:
            target[key] = value
        else:
            pass


def select_media_token_ids(
    root_config: Mapping[str, object],
    vl_config: Mapping[str, object] | None,
) -> dict[str, int]:
    token_ids: dict[str, int] = {}
    merge_token_ids(token_ids, vl_config, MEDIA_TOKEN_ID_FIELDS)
    merge_token_ids(token_ids, root_config, MEDIA_TOKEN_ID_FIELDS)
    thinker_config = mapping_field(root_config, "thinker_config")
    if thinker_config is not None:
        merge_token_ids(token_ids, thinker_config, MEDIA_TOKEN_ID_FIELDS)
    else:
        pass
    missing = [key for key in REQUIRED_MEDIA_TOKEN_ID_FIELDS if key not in token_ids]
    if missing:
        raise ValueError(
            "Index-Omni package does not declare media special tokens: " f"{missing}"
        )
    else:
        pass
    return token_ids


def select_text_config(
    model_dir: Path,
    root_config: Mapping[str, object],
    vl_config: Mapping[str, object] | None,
) -> dict[str, object]:
    language_config_path = model_dir / "language" / "config.json"
    if language_config_path.is_file():
        candidate = read_json_object(language_config_path)
        model_type = candidate.get("model_type")
        if isinstance(model_type, str) and model_type in TEXT_MODEL_TYPES:
            return candidate
        else:
            pass
    else:
        pass
    if vl_config is not None:
        text_config = mapping_field(vl_config, "text_config")
        if text_config is not None:
            model_type = text_config.get("model_type")
            if isinstance(model_type, str) and model_type in TEXT_MODEL_TYPES:
                return text_config
            else:
                pass
        else:
            pass
    else:
        pass
    root_text_config = mapping_field(root_config, "text_config")
    if root_text_config is not None:
        model_type = root_text_config.get("model_type")
        if isinstance(model_type, str) and model_type in TEXT_MODEL_TYPES:
            return root_text_config
        else:
            pass
    else:
        pass
    root_model_type = root_config.get("model_type")
    if isinstance(root_model_type, str) and root_model_type in TEXT_MODEL_TYPES:
        return dict(root_config)
    else:
        pass
    raise ValueError(
        "Index-Omni package has no Qwen3.5 text config; expected "
        "language/config.json or a text_config in the package config"
    )


def thinker_architecture_for(text_config: Mapping[str, object]) -> str:
    model_type = text_config.get("model_type")
    if isinstance(model_type, str) and model_type == "qwen3_5_moe_text":
        return OMNI_MOE_THINKER_ARCH
    elif isinstance(model_type, str) and model_type == "qwen3_5_text":
        return OMNI_DENSE_THINKER_ARCH
    else:
        num_experts = text_config.get("num_experts")
        if isinstance(num_experts, int) and num_experts > 0:
            return OMNI_MOE_THINKER_ARCH
        else:
            raise ValueError(
                f"unsupported Index-Omni text config model_type={model_type!r}"
            )


def clean_vision_config(
    vision_config: Mapping[str, object],
    *,
    moe: bool,
) -> dict[str, object]:
    source_model_type = vision_config.get("model_type")
    if isinstance(source_model_type, str) and source_model_type in (
        "qwen3_5_vision",
        "qwen3_5_moe_vision",
    ):
        deepstack = vision_config.get("deepstack_visual_indexes")
        if isinstance(deepstack, list) and deepstack:
            raise ValueError(
                "Index-Omni split does not support vision deepstack layers; "
                "remove the deepstack_visual_indexes or extend the split component"
            )
        else:
            pass
    else:
        pass
    cleaned: dict[str, object] = {}
    for key in VISION_CONFIG_FIELDS:
        if key in vision_config:
            cleaned[key] = vision_config[key]
        else:
            pass
    cleaned["model_type"] = "qwen3_5_moe_vision" if moe else "qwen3_5_vision"
    return cleaned


def select_vision_config(
    root_config: Mapping[str, object],
    vl_config: Mapping[str, object] | None,
    text_config: Mapping[str, object],
) -> dict[str, object]:
    source: dict[str, object] | None = None
    if vl_config is not None:
        vision_config = mapping_field(vl_config, "vision_config")
        if vision_config is not None:
            source = vision_config
        else:
            pass
    else:
        pass
    if source is None:
        vision_config = mapping_field(root_config, "vision_config")
        if vision_config is not None:
            source = vision_config
        else:
            pass
    else:
        pass
    if source is None:
        thinker_config = mapping_field(root_config, "thinker_config")
        if thinker_config is not None:
            vision_config = mapping_field(thinker_config, "vision_config")
            if vision_config is not None:
                source = vision_config
            else:
                pass
        else:
            pass
    else:
        pass
    if source is None:
        raise ValueError("Index-Omni package has no vision config")
    else:
        pass
    moe = thinker_architecture_for(text_config) == OMNI_MOE_THINKER_ARCH
    return clean_vision_config(source, moe=moe)


def audio_config_from_native_file(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    else:
        pass
    config = read_json_object(path)
    thinker_config = mapping_field(config, "thinker_config")
    if thinker_config is None:
        return None
    else:
        pass
    audio_config = mapping_field(thinker_config, "audio_config")
    return dict(audio_config) if audio_config is not None else None


def select_audio_config(
    model_dir: Path,
    root_config: Mapping[str, object],
) -> dict[str, object]:
    candidates: list[dict[str, object] | None] = []
    candidates.append(
        audio_config_from_native_file(model_dir / "audio" / "native-omni-config.json")
    )
    thinker_config = mapping_field(root_config, "thinker_config")
    if thinker_config is not None:
        candidates.append(mapping_field(thinker_config, "audio_config"))
    else:
        pass
    for path in sorted(model_dir.glob("assets/*/native-omni-config.json")):
        candidates.append(audio_config_from_native_file(path))
    candidates.append(mapping_field(root_config, "audio_config"))
    for candidate in candidates:
        if candidate is not None and candidate:
            return dict(candidate)
        else:
            pass
    raise ValueError(
        "Index-Omni package has no audio config; expected "
        "audio/native-omni-config.json or a thinker_config.audio_config"
    )


def select_quantization_config(
    model_dir: Path,
    root_config: Mapping[str, object],
    vl_config: Mapping[str, object] | None,
    text_config: Mapping[str, object],
) -> dict[str, object] | None:
    sources: list[Mapping[str, object] | None] = [
        text_config,
        root_config,
        vl_config,
    ]
    root_text_config = mapping_field(root_config, "text_config")
    if root_text_config is not None:
        sources.append(root_text_config)
    else:
        pass
    for source in sources:
        if source is None:
            continue
        else:
            pass
        quantization_config = mapping_field(source, "quantization_config")
        if quantization_config is not None:
            return dict(quantization_config)
        else:
            pass
    for path in (
        model_dir / "language" / "quantization_config.json",
        model_dir / "quantization_config.json",
    ):
        if path.is_file():
            return read_json_object(path)
        else:
            pass
    return None


def normalize_quantization_config(
    quantization_config: Mapping[str, object],
) -> dict[str, object]:
    result = dict(quantization_config)
    ignore = result.get("ignore")
    if isinstance(ignore, list):
        normalized: list[object] = []
        for entry in ignore:
            if isinstance(entry, str):
                mapped = entry
                if mapped.startswith("model.language_model."):
                    mapped = "model." + mapped[len("model.language_model.") :]
                elif mapped.startswith("language_model."):
                    mapped = "model." + mapped[len("language_model.") :]
                else:
                    pass
                if mapped not in normalized:
                    normalized.append(mapped)
                else:
                    pass
            else:
                normalized.append(entry)
        result["ignore"] = normalized
    else:
        pass
    return result


def build_preprocessing_config(
    vl_config: Mapping[str, object] | None,
    text_config: Mapping[str, object],
    vision_config: Mapping[str, object],
    token_ids: Mapping[str, int],
    thinker_architecture: str,
) -> dict[str, object]:
    config = dict(vl_config) if vl_config is not None else {}
    text_copy = dict(text_config)
    text_copy.pop("quantization_config", None)
    moe = thinker_architecture == OMNI_MOE_THINKER_ARCH
    config["model_type"] = "qwen3_5_moe" if moe else "qwen3_5"
    config["architectures"] = [
        (
            "Qwen3_5MoeForConditionalGeneration"
            if moe
            else "Qwen3_5ForConditionalGeneration"
        )
    ]
    config["text_config"] = text_copy
    config["vision_config"] = dict(vision_config)
    config["tie_word_embeddings"] = bool(text_copy.get("tie_word_embeddings", False))
    config.pop("quantization_config", None)
    for key, value in token_ids.items():
        config[key] = value
    return config


def build_language_config(
    text_config: Mapping[str, object],
    quantization_config: Mapping[str, object] | None,
    root_config: Mapping[str, object],
    thinker_architecture: str,
) -> dict[str, object]:
    config = dict(text_config)
    config.pop("quantization_config", None)
    config["architectures"] = [thinker_architecture]
    if quantization_config is not None:
        config["quantization_config"] = normalize_quantization_config(
            quantization_config
        )
    else:
        pass
    dtype = config.get("dtype") or config.get("torch_dtype")
    if not dtype:
        dtype = root_config.get("dtype") or root_config.get("torch_dtype")
    else:
        pass
    if isinstance(dtype, str) and dtype:
        config.setdefault("dtype", dtype)
        config.setdefault("torch_dtype", dtype)
    else:
        pass
    return config


def find_shared_file(model_dir: Path, name: str) -> Path | None:
    directories = [model_dir, model_dir / "language"]
    directories.extend(
        path
        for path in sorted(model_dir.glob("assets/*/image_processor"))
        if path.is_dir()
    )
    for directory in directories:
        candidate = directory / name
        if candidate.is_file():
            return candidate
        else:
            pass
    return None


def is_language_tensor_name(name: str) -> bool:
    if name == "lm_head.weight" or name.startswith("lm_head."):
        return True
    elif name.startswith("model.language_model.") or name.startswith("language_model."):
        return True
    elif name.startswith("model.visual.") or name.startswith("visual."):
        return False
    elif name.startswith("model."):
        return True
    else:
        return False


def is_vision_tensor_name(name: str) -> bool:
    return name.startswith("model.visual.") or name.startswith("visual.")


def is_audio_tensor_name(name: str) -> bool:
    return name.startswith("audio_model.") or name.startswith("connector.")


def write_component_view(
    view_dir: Path,
    config: Mapping[str, object],
    catalog: ShardCatalog,
    tensor_names: list[str],
) -> None:
    view_dir.mkdir(parents=True, exist_ok=True)
    write_json_object(view_dir / "config.json", config)
    weight_map = {
        name: catalog.weight_map[name]
        for name in tensor_names
        if name in catalog.weight_map
    }
    for filename in sorted(set(weight_map.values())):
        link_file(catalog.files[filename], view_dir / filename)
    total_size = sum(catalog.tensor_sizes[name] for name in weight_map)
    write_json_object(
        view_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": weight_map},
    )


def prepared_split_views(source_dir: Path) -> SplitViewPaths | None:
    manifest_path = source_dir / SPLIT_MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    else:
        pass
    manifest = read_json_object(manifest_path)
    thinker_architecture = manifest.get("thinker_architecture")
    layout = manifest.get("layout")
    if not isinstance(thinker_architecture, str) or not isinstance(layout, str):
        return None
    else:
        pass
    language_view = source_dir / "language"
    vision_view = source_dir / "vision"
    audio_view = source_dir / "audio"
    if not (language_view.is_dir() and vision_view.is_dir() and audio_view.is_dir()):
        return None
    else:
        pass
    return SplitViewPaths(
        root=source_dir,
        preprocessing=source_dir,
        language=language_view,
        vision=vision_view,
        audio=audio_view,
        manifest=manifest_path,
        thinker_architecture=thinker_architecture,
        layout=layout,
    )


def prepare_split_views(model_dir: str | os.PathLike[str]) -> SplitViewPaths:
    source_dir = Path(model_dir).resolve()
    prepared = prepared_split_views(source_dir)
    if prepared is not None:
        return prepared
    else:
        pass
    root_config_path = source_dir / "config.json"
    if not root_config_path.is_file():
        raise FileNotFoundError(f"{source_dir} has no config.json")
    else:
        pass
    root_config = read_json_object(root_config_path)
    vl_config = find_vl_config(source_dir, root_config)
    text_config = select_text_config(source_dir, root_config, vl_config)
    thinker_architecture = thinker_architecture_for(text_config)
    vision_config = select_vision_config(root_config, vl_config, text_config)
    audio_config = select_audio_config(source_dir, root_config)
    quantization_config = select_quantization_config(
        source_dir,
        root_config,
        vl_config,
        text_config,
    )
    token_ids = select_media_token_ids(root_config, vl_config)
    preprocessing_config = build_preprocessing_config(
        vl_config,
        text_config,
        vision_config,
        token_ids,
        thinker_architecture,
    )
    language_config = build_language_config(
        text_config,
        quantization_config,
        root_config,
        thinker_architecture,
    )

    root_shards = discover_shard_directory(
        source_dir,
        default_name="model.safetensors",
        shard_pattern="model-*.safetensors",
    )
    root_catalog = catalog_shards(root_shards) if root_shards else None
    layout = "flat_root"
    candidate_language_keys: list[str] = []
    if root_catalog is not None:
        candidate_language_keys = [
            name for name in root_catalog.weight_map if is_language_tensor_name(name)
        ]
    else:
        pass
    if candidate_language_keys and root_catalog is not None:
        language_catalog = root_catalog
        language_keys = candidate_language_keys
    else:
        language_shards = discover_shard_directory(
            source_dir / "language",
            default_name="model.safetensors",
            shard_pattern="model-*.safetensors",
        )
        if not language_shards:
            raise FileNotFoundError(
                f"{source_dir} has no language weights; expected root model shards "
                "or language/model*.safetensors"
            )
        else:
            pass
        language_catalog = catalog_shards(language_shards)
        language_keys = [
            name
            for name in language_catalog.weight_map
            if is_language_tensor_name(name)
        ]
        layout = "language_directory"
    if not language_keys:
        raise ValueError("Index-Omni package has no language tensor weights")
    else:
        pass
    if quantization_config is None:
        fp8_tensors = [
            name
            for name in language_keys
            if language_catalog.tensor_dtypes.get(name, "").startswith("F8")
        ]
        if fp8_tensors:
            raise ValueError(
                "Index-Omni language weights are FP8 but no quantization_config "
                "was found; expected one in the package config or "
                "language/quantization_config.json"
            )
        else:
            pass
    else:
        pass

    candidate_vision_keys: list[str] = []
    if root_catalog is not None:
        candidate_vision_keys = [
            name for name in root_catalog.weight_map if is_vision_tensor_name(name)
        ]
    else:
        pass
    if candidate_vision_keys and root_catalog is not None:
        vision_catalog = root_catalog
        vision_keys = candidate_vision_keys
    else:
        visual_shards = {
            path.name: path
            for path in sorted(source_dir.glob("visual*.safetensors"))
            if path.is_file()
        }
        if not visual_shards:
            raise FileNotFoundError(
                f"{source_dir} has no vision weights; expected model.visual tensors "
                "in the root model shards or visual*.safetensors"
            )
        else:
            pass
        vision_catalog = catalog_shards(visual_shards)
        vision_keys = [
            name for name in vision_catalog.weight_map if is_vision_tensor_name(name)
        ]
    if not vision_keys:
        raise ValueError("Index-Omni package has no vision tensor weights")
    else:
        pass

    audio_shards = discover_audio_shards(source_dir)
    if not audio_shards:
        raise FileNotFoundError(
            f"{source_dir} has no audio weights; expected audio/audio.safetensors"
        )
    else:
        pass
    audio_catalog = catalog_shards(audio_shards)
    audio_keys = [
        name for name in audio_catalog.weight_map if is_audio_tensor_name(name)
    ]
    has_audio_tower = any(name.startswith("audio_model.") for name in audio_keys)
    has_connector = any(name.startswith("connector.") for name in audio_keys)
    if not has_audio_tower or not has_connector:
        raise ValueError(
            "Index-Omni audio shard must contain audio_model.* and connector.* tensors"
        )
    else:
        pass

    view_root = source_dir / OMNI_VIEW_DIRNAME
    language_view = view_root / "language"
    vision_view = view_root / "vision"
    audio_view = view_root / "audio"
    view_root.mkdir(parents=True, exist_ok=True)
    write_json_object(view_root / "config.json", preprocessing_config)
    for name in (*TOKENIZER_FILE_NAMES, *PROCESSOR_FILE_NAMES):
        source = find_shared_file(source_dir, name)
        if source is not None:
            link_file(source, view_root / name)
            link_file(source, language_view / name)
        else:
            pass
    write_component_view(
        language_view, language_config, language_catalog, language_keys
    )
    write_component_view(vision_view, vision_config, vision_catalog, vision_keys)
    write_component_view(audio_view, audio_config, audio_catalog, audio_keys)
    write_audio_input_rows_view(
        source_dir,
        view_root,
        language_view,
        language_config,
    )

    manifest = {
        "source_model_dir": str(source_dir),
        "layout": layout,
        "thinker_architecture": thinker_architecture,
        "text_model_type": text_config.get("model_type"),
        "vision_model_type": vision_config.get("model_type"),
        "audio_model_type": audio_config.get("model_type"),
        "paths": {
            "preprocessing": ".",
            "language": "language",
            "vision": "vision",
            "audio": "audio",
        },
        "weights": {
            "language": {
                "tensors": len(language_keys),
                "shards": sorted(
                    set(language_catalog.weight_map[name] for name in language_keys)
                ),
            },
            "vision": {
                "tensors": len(vision_keys),
                "shards": sorted(
                    set(vision_catalog.weight_map[name] for name in vision_keys)
                ),
            },
            "audio": {
                "tensors": len(audio_keys),
                "shards": sorted(
                    set(audio_catalog.weight_map[name] for name in audio_keys)
                ),
            },
        },
        "has_quantization_config": quantization_config is not None,
    }
    write_json_object(view_root / SPLIT_MANIFEST_NAME, manifest)
    return SplitViewPaths(
        root=view_root,
        preprocessing=view_root,
        language=language_view,
        vision=vision_view,
        audio=audio_view,
        manifest=view_root / SPLIT_MANIFEST_NAME,
        thinker_architecture=thinker_architecture,
        layout=layout,
    )


__all__ = [
    "OMNI_DENSE_THINKER_ARCH",
    "OMNI_MOE_THINKER_ARCH",
    "SplitViewPaths",
    "prepare_split_views",
]
