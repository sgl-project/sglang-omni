# SPDX-License-Identifier: Apache-2.0
"""Build an SGLang-loadable view of an Index-Echo S2TT checkpoint.

The published package is a component manifest, not a Hugging Face checkpoint:

    <model>/
      config.json
      audio_config.json
      audio_tower.safetensors
      connector.safetensors
      llm/
        config.json
        model*.safetensors

SGLang loads one HF config and one weight index from the model root. This
module creates <model>/sglang_view/ with symlinks to the original weight files
and a merged index. Nothing is copied or rewritten, and the published package
stays untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from collections.abc import Mapping
from pathlib import Path

from sglang_omni.models.index_translate.constants import ECHO_ARCH, ECHO_VIEW_DIRNAME
from sglang_omni.utils.json import JsonValue

TOKENIZER_FILE_NAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
)


def read_json_object(path: Path) -> dict[str, JsonValue]:
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    else:
        pass
    return data


def read_safetensors_header(path: Path) -> dict[str, dict[str, JsonValue]]:
    """Return the JSON header of a safetensors file without reading tensors."""
    with path.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header_data: object = json.loads(handle.read(header_length))
    if not isinstance(header_data, dict):
        raise ValueError(f"{path} has an invalid safetensors header")
    else:
        pass
    header_data.pop("__metadata__", None)
    tensors: dict[str, dict[str, JsonValue]] = {}
    for name, metadata in header_data.items():
        if not isinstance(name, str) or not isinstance(metadata, dict):
            raise ValueError(f"{path} has an invalid safetensors tensor entry")
        else:
            pass
        tensors[name] = metadata
    return tensors


def link_file(source: Path, destination: Path) -> None:
    resolved_source = source.resolve()
    if destination.is_symlink() and Path(os.readlink(destination)) == resolved_source:
        return
    else:
        pass
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    else:
        pass
    destination.symlink_to(resolved_source)


def write_json_file(path: Path, data: Mapping[str, JsonValue]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(dict(data), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(path)


def text_weight_files(llm_dir: Path) -> list[Path]:
    index_path = llm_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json_object(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index_path} has no weight_map")
        else:
            pass
        names = sorted({str(value) for value in weight_map.values()})
        return [llm_dir / name for name in names]
    else:
        pass
    single = llm_dir / "model.safetensors"
    if single.is_file():
        return [single]
    else:
        pass
    raise FileNotFoundError(f"no text-decoder weights found under {llm_dir}")


def flatten_text_config(llm_dir: Path) -> dict[str, JsonValue]:
    raw = read_json_object(llm_dir / "config.json")
    nested = raw.get("text_config")
    if isinstance(nested, dict):
        config = dict(nested)
    else:
        config = dict(raw)
    model_type = config.get("model_type")
    if model_type != "qwen3_5_text":
        raise ValueError(
            f"expected a Qwen3.5 text config under {llm_dir}, "
            f"got model_type={model_type!r}"
        )
    else:
        pass
    config["architectures"] = [ECHO_ARCH]
    # Transformers 5 and SGLang read different dtype keys.
    dtype = config.get("dtype") or config.get("torch_dtype")
    if dtype:
        config.setdefault("dtype", dtype)
        config.setdefault("torch_dtype", dtype)
    else:
        pass
    return config


def prepare_sglang_view(model_dir: str | os.PathLike[str]) -> Path:
    """Create or refresh <model>/sglang_view and return its path."""
    source_dir = Path(model_dir).resolve()
    manifest_path = source_dir / "config.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{source_dir} has no config.json")
    else:
        pass
    manifest = read_json_object(manifest_path)
    if manifest.get("model_type") != "index_echo_s2tt":
        raise ValueError(
            f"{source_dir} is not an Index-Echo S2TT checkpoint "
            f"(model_type={manifest.get('model_type')!r})"
        )
    else:
        pass
    components = manifest.get("components")
    if not isinstance(components, dict):
        raise ValueError(f"{manifest_path} has no components manifest")
    else:
        pass
    audio_encoder = components.get("audio_encoder")
    audio_connector = components.get("audio_connector")
    text_decoder = components.get("text_decoder")
    if (
        not isinstance(audio_encoder, dict)
        or not isinstance(audio_connector, dict)
        or not isinstance(text_decoder, dict)
    ):
        raise ValueError(f"{manifest_path} has an incomplete components manifest")
    else:
        pass
    audio_config_name = audio_encoder.get("config")
    audio_weight_name = audio_encoder.get("weights")
    connector_name = audio_connector.get("weights")
    decoder_directory = text_decoder.get("directory")
    if not all(
        isinstance(value, str)
        for value in (
            audio_config_name,
            audio_weight_name,
            connector_name,
            decoder_directory,
        )
    ):
        raise ValueError(f"{manifest_path} has incomplete component paths")
    else:
        pass
    assert isinstance(audio_config_name, str)
    assert isinstance(audio_weight_name, str)
    assert isinstance(connector_name, str)
    assert isinstance(decoder_directory, str)
    llm_dir = source_dir / decoder_directory
    audio_config_path = source_dir / audio_config_name
    audio_weight_path = source_dir / audio_weight_name
    connector_path = source_dir / connector_name
    for path in (audio_config_path, audio_weight_path, connector_path):
        if path.is_file():
            pass
        else:
            raise FileNotFoundError(f"missing checkpoint component: {path}")
    view = source_dir / ECHO_VIEW_DIRNAME
    view.mkdir(exist_ok=True)

    text_config = flatten_text_config(llm_dir)
    write_json_file(view / "config.json", text_config)
    for name in TOKENIZER_FILE_NAMES:
        source = llm_dir / name
        if source.is_file():
            link_file(source, view / name)
        else:
            pass
    shutil.copyfile(audio_config_path, view / audio_config_name)
    link_file(audio_weight_path, view / "audio_tower.safetensors")
    link_file(connector_path, view / "connector.safetensors")

    weight_map: dict[str, JsonValue] = {}
    total_size = 0
    for shard in text_weight_files(llm_dir):
        link_file(shard, view / shard.name)
        for name, metadata in read_safetensors_header(shard).items():
            if name in weight_map:
                raise ValueError(f"duplicate tensor name across components: {name}")
            else:
                pass
            weight_map[name] = shard.name
            total_size += tensor_byte_size(metadata)
    for link_name, source in (
        ("audio_tower.safetensors", audio_weight_path),
        ("connector.safetensors", connector_path),
    ):
        for name, metadata in read_safetensors_header(source).items():
            if name in weight_map:
                raise ValueError(f"duplicate tensor name across components: {name}")
            else:
                pass
            weight_map[name] = link_name
            total_size += tensor_byte_size(metadata)

    write_json_file(
        view / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": weight_map},
    )
    write_json_file(
        view / "index_translate.json",
        {
            "architecture": ECHO_ARCH,
            "source_model_dir": str(source_dir),
            "audio_config": audio_config_name,
            "audio_weights": "audio_tower.safetensors",
            "connector_weights": "connector.safetensors",
            "text_weights": sorted(set(str(value) for value in weight_map.values())),
        },
    )
    return view


def tensor_byte_size(metadata: Mapping[str, JsonValue]) -> int:
    offsets = metadata.get("data_offsets")
    if (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(isinstance(value, int) for value in offsets)
    ):
        return int(offsets[1]) - int(offsets[0])
    else:
        raise ValueError("safetensors tensor has no valid data_offsets")


__all__ = [
    "ECHO_ARCH",
    "flatten_text_config",
    "link_file",
    "prepare_sglang_view",
    "read_json_object",
    "read_safetensors_header",
    "text_weight_files",
    "write_json_file",
]
