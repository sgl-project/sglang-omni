# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from sglang_omni.models.fish_realtime import export_text as exporter


@pytest.fixture
def fixture_shard(tmp_path, monkeypatch):
    src = tmp_path / "fish"
    src.mkdir()
    for name in exporter.ASSETS:
        (src / name).write_bytes(name.encode())
    (src / "config.json").write_text("{}")
    shard = "model-01.safetensors"
    data = {
        "lm_head.weight": torch.tensor([7.0], dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.tensor(
            [2.0, 3.0], dtype=torch.bfloat16
        ),
        "audio_encoder.proj.weight": torch.zeros(4),
        "mtp.layer.weight": torch.ones(2),
    }
    save_file(data, src / shard)
    (src / exporter.INDEX).write_text(
        json.dumps({"weight_map": {key: shard for key in data}})
    )
    monkeypatch.setattr(
        exporter,
        "text_layout",
        lambda raw, digest: (
            {"fish_source_index_sha256": digest},
            {"lm_head.weight": (1,), "model.norm.weight": (2,)},
        ),
    )
    return src, shard, data


def test_export_preserves_values_and_does_not_touch_source(tmp_path, fixture_shard):
    src, shard, tensors = fixture_shard
    dest = tmp_path / "srt"
    assert exporter.export_text(src) == (2, 6)
    assert exporter.export_text(src, dest) == (2, 6)
    out = load_file(dest / shard)
    index = json.loads((dest / exporter.INDEX).read_text())
    assert (
        set(out) == set(index["weight_map"]) == {"lm_head.weight", "model.norm.weight"}
    )
    assert index["metadata"]["total_size"] == 6
    torch.testing.assert_close(out["lm_head.weight"], tensors["lm_head.weight"])
    torch.testing.assert_close(
        out["model.norm.weight"], tensors["model.language_model.norm.weight"]
    )
    assert load_file(src / shard).keys() == tensors.keys()
    assert (src / "chat_template.jinja").read_bytes() == (
        dest / "chat_template.jinja"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        exporter.export_text(src, dest)


@pytest.mark.parametrize("damage", ["shape", "dtype", "unknown", "missing"])
def test_bad_shard_does_not_publish(tmp_path, fixture_shard, damage):
    src, shard, tensors = fixture_shard
    if damage == "shape":
        tensors["lm_head.weight"] = torch.ones(2, dtype=torch.bfloat16)
    elif damage == "dtype":
        tensors["lm_head.weight"] = tensors["lm_head.weight"].float()
    elif damage == "unknown":
        tensors["unexpected.key"] = torch.ones(1)
    else:
        del tensors["lm_head.weight"]
    save_file(tensors, src / shard)
    (src / exporter.INDEX).write_text(
        json.dumps({"weight_map": {key: shard for key in tensors}})
    )
    dest = tmp_path / "srt"
    with pytest.raises(ValueError):
        exporter.export_text(src, dest)
    assert not dest.exists()
