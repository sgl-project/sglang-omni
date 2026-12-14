# SPDX-License-Identifier: Apache-2.0
"""Export the Fish Thinker text backbone as a local, native SRT checkpoint."""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from sglang_omni.models.fishaudio_drama3.text_config import (
    checked_text_config,
    fish_text_kwargs,
)

INDEX = "model.safetensors.index.json"
ASSETS = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def local_file(root: Path, name: str) -> Path:
    file = root / name
    if Path(name).name != name or file.is_symlink() or not file.is_file():
        raise ValueError(f"expected a local regular checkpoint file: {name}")
    else:
        pass
    return file


def native_key(name: str) -> str | None:
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    else:
        pass
    if name == "lm_head.weight":
        return name
    else:
        pass
    if name.startswith(("audio_encoder.", "mtp.")):
        return None
    else:
        pass
    raise ValueError(f"unrecognized Fish tensor: {name}")


def text_layout(raw: dict, digest: str) -> tuple[dict, dict]:
    if (
        raw.get("audio_decoder_config") is not None
        or raw.get("audio_encoder_config", {}).get("model_type")
        != "fish_qwen3_audio_encoder"
    ):
        raise ValueError("expected Fish Realtime Thinker, not a TTS checkpoint")
    else:
        pass
    text = raw["text_config"]
    kwargs = fish_text_kwargs(text)
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig(**kwargs))
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    checked_text_config(kwargs)
    kwargs.pop("mtp_num_hidden_layers", None)
    kwargs.update(
        model_type="qwen3_5_moe_text",
        architectures=["Qwen3_5MoeForCausalLM"],
        dtype="bfloat16",
        layer_types=text["layer_types"],
        eos_token_id=raw["eos_token_id"],
        pad_token_id=raw["pad_token_id"],
        fish_source_index_sha256=digest,
    )
    return kwargs, shapes


def repack(
    src: Path, dest: Path | None, names: set[str], shapes: dict
) -> tuple[dict, int]:
    mapped = {}
    ranges = []
    size = 0
    header = {"__metadata__": {"format": "pt"}}
    with (
        safe_open(src, framework="pt", device="cpu") as archive,
        src.open("rb") as stream,
    ):
        if set(archive.keys()) != names:
            raise ValueError(f"index and shard disagree: {src.name}")
        else:
            pass
        (header_len,) = struct.unpack("<Q", stream.read(8))
        entries = json.loads(stream.read(header_len))
        data_start = stream.tell()
        for old in sorted(names, key=lambda k: entries[k]["data_offsets"][0]):
            key = native_key(old)
            if key is None:
                continue
            else:
                pass
            meta = archive.get_slice(old)
            if meta.get_dtype() != "BF16" or shapes.pop(key, None) != tuple(
                meta.get_shape()
            ):
                raise ValueError(f"unexpected text weight dtype, name or shape: {old}")
            else:
                pass
            start, end = entries[old]["data_offsets"]
            header[key] = {**entries[old], "data_offsets": [size, size + end - start]}
            ranges.append((data_start + start, end - start))
            size += end - start
            mapped[key] = src.name
        if dest is not None and mapped:
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            with (dest / src.name).open("xb") as out:
                out.write(struct.pack("<Q", len(encoded)))
                out.write(encoded)
                for offset, remaining in ranges:
                    stream.seek(offset)
                    while remaining:
                        chunk = stream.read(min(8 << 20, remaining))
                        if not chunk:
                            raise ValueError(f"truncated tensor data in {src.name}")
                        else:
                            pass
                        out.write(chunk)
                        remaining -= len(chunk)
        else:
            pass
    return mapped, size


def export_text(source: Path, output: Path | None = None) -> tuple[int, int]:
    source = source.resolve(strict=True)
    if output is not None:
        if output.is_symlink() or output.exists():
            raise FileExistsError(output)
        else:
            pass
        output = output.resolve()
        if output.is_relative_to(source):
            raise ValueError("export outside the original checkpoint directory")
        else:
            pass
    else:
        pass
    assets = [local_file(source, name) for name in ASSETS]
    index = local_file(source, INDEX).read_bytes()
    config, shapes = text_layout(
        json.loads(local_file(source, "config.json").read_bytes()),
        hashlib.sha256(index).hexdigest(),
    )
    by_shard: dict[str, set[str]] = {}
    for name, shard in json.loads(index)["weight_map"].items():
        if not shard.endswith(".safetensors"):
            raise ValueError(f"unexpected shard file: {shard}")
        else:
            pass
        by_shard.setdefault(shard, set()).add(name)
    if set(by_shard) != {p.name for p in source.glob("*.safetensors")}:
        raise ValueError("shard list disagrees with checkpoint index")
    else:
        pass
    target = (
        tempfile.TemporaryDirectory(prefix=".fish-text-", dir=output.parent)
        if output
        else nullcontext(None)
    )
    with target as tmp:
        dest = Path(tmp) if tmp is not None else None
        weight_map = {}
        total = 0
        for shard, names in sorted(by_shard.items()):
            mapped, size = repack(local_file(source, shard), dest, names, shapes)
            weight_map.update(mapped)
            total += size
        if shapes:
            raise ValueError(f"incomplete text weights: missing {next(iter(shapes))}")
        else:
            pass
        if dest is not None:
            for file in assets:
                shutil.copyfile(file, dest / file.name)
            for name, value in (
                ("config.json", config),
                (INDEX, {"metadata": {"total_size": total}, "weight_map": weight_map}),
            ):
                (dest / name).write_text(json.dumps(value, indent=2) + "\n")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            else:
                pass
            dest.rename(output)
        else:
            pass
    return len(weight_map), total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument(
        "--check-only",
        action="store_true",
        help="validate real tensor headers without copying weights",
    )
    args = parser.parse_args()
    count, size = export_text(args.model_path, args.output)
    print(f"{count} BF16 text tensors; {size:,} bytes; {args.output or 'check only'}")
else:
    pass
