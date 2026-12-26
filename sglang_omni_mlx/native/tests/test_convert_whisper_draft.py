# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection for the native Whisper draft converter."""

import json
from importlib import import_module
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
convert = import_module("sglang_omni_mlx.native.ci.convert_whisper_draft").convert

BIAS_NAME = "model.decoder.layer_norm.bias"
WEIGHT_NAME = "model.decoder.layer_norm.weight"
INDEX_NAME = "model.safetensors.index.json"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    dimensions = dict.fromkeys(
        "num_mel_bins max_source_positions d_model encoder_attention_heads "
        "encoder_layers vocab_size max_target_positions decoder_attention_heads "
        "decoder_layers".split(),
        2,
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "whisper", **dimensions})
    )
    return tmp_path


def test_unsharded_default_with_fp16_variant(source: Path) -> None:
    """A second checkpoint variant must not collide with the default weights."""
    destination = source / "native"
    mx.save_safetensors(
        str(source / "model.safetensors"), {BIAS_NAME: mx.array([1.25])}
    )
    mx.save_safetensors(
        str(source / "model.fp16.safetensors"), {BIAS_NAME: mx.array([-2], mx.float16)}
    )

    convert(source, destination)

    weights = mx.load(str(destination / "model.safetensors"))
    assert set(weights) == {"decoder.ln.bias"}
    assert weights["decoder.ln.bias"].dtype == mx.float32
    assert weights["decoder.ln.bias"].tolist() == [1.25]


def test_index_selects_unique_shards(source: Path) -> None:
    first_shard, second_shard = "shard-one.safetensors", "shard-two.safetensors"
    decoder = {BIAS_NAME: mx.array([1]), WEIGHT_NAME: mx.array([2])}
    encoder_bias = "model.encoder.layer_norm.bias"
    mx.save_safetensors(str(source / first_shard), decoder)
    mx.save_safetensors(str(source / second_shard), {encoder_bias: mx.array([3])})
    weight_map = {
        BIAS_NAME: first_shard,
        WEIGHT_NAME: first_shard,
        encoder_bias: second_shard,
    }
    (source / INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}))
    (source / "model.safetensors").touch()
    (source / "model-00001-of-00001.fp16.safetensors").touch()

    convert(source, source / "native")

    weights = mx.load(str(source / "native" / "model.safetensors"))
    assert {name: weight.tolist() for name, weight in weights.items()} == {
        "decoder.ln.bias": [1],
        "decoder.ln.weight": [2],
        "encoder.ln_post.bias": [3],
    }


@pytest.mark.parametrize(
    "filename", ["model.fp16.safetensors", "model-00001-of-00002.safetensors"]
)
def test_unindexed_without_default(source: Path, filename: str) -> None:
    mx.save_safetensors(str(source / filename), {BIAS_NAME: mx.array([1])})

    with pytest.raises(ValueError, match="default safetensors checkpoint") as error:
        convert(source, source / "native")
    assert filename in str(error.value)


def test_duplicate_tensor_in_default_shards(source: Path) -> None:
    for shard_number in (1, 2):
        shard = source / f"model-{shard_number:05d}-of-00002.safetensors"
        mx.save_safetensors(str(shard), {BIAS_NAME: mx.array([1])})

    with pytest.raises(ValueError, match=r"duplicate tensor: decoder\.ln\.bias"):
        convert(source, source / "native")
