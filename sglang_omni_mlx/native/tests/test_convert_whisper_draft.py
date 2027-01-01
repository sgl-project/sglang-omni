# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection for the native Whisper draft converter."""

import json
from pathlib import Path

import mlx.core as mx
import pytest

from sglang_omni_mlx.native.ci.convert_whisper_draft import convert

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
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "whisper", **dimensions})
    )
    return snapshot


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


def test_index_selects_symlinked_shards(source: Path, tmp_path: Path) -> None:
    """Indexed shards of a Hugging Face cache snapshot link to blobs outside it."""
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    weight_map = {
        BIAS_NAME: "model-00001-of-00002.safetensors",
        WEIGHT_NAME: "model-00002-of-00002.safetensors",
    }
    for value, (name, shard) in enumerate(weight_map.items(), start=1):
        mx.save_safetensors(str(blobs / shard), {name: mx.array([value])})
        (source / shard).symlink_to(blobs / shard)
    mx.save_safetensors(
        str(source / "model.fp16.safetensors"), {BIAS_NAME: mx.array([-2], mx.float16)}
    )
    (source / INDEX_NAME).write_text(json.dumps({"weight_map": weight_map}))

    convert(source, source / "native")

    weights = mx.load(str(source / "native" / "model.safetensors"))
    assert {name: weight.tolist() for name, weight in weights.items()} == {
        "decoder.ln.bias": [1],
        "decoder.ln.weight": [2],
    }
