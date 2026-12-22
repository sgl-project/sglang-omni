# SPDX-License-Identifier: Apache-2.0
"""NVFP4 expert decoding, export compatibility and placement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.zonos3.hf_config import Zonos3Config, checkpoint_weight_bytes
from sglang_omni.models.zonos3.hf_export import training_weights
from sglang_omni.models.zonos3.nvfp4 import dequantize_nvfp4
from sglang_omni.models.zonos3.sglang_model import rank_shard

MATRIX_NAME = "layers.1.feed_forward.experts.gate_up_proj"
EXPORT_NAME = "model.layers.1.mlp.experts.gate_up_proj"
EXPERT_COUNT = 18


def stored_matrix(name: str) -> dict[str, torch.Tensor]:
    """Every E2M1 code in column order, with distinct block and expert scales."""
    packed = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8
    )
    return {
        f"{name}_global_scale": torch.arange(1, EXPERT_COUNT + 1, dtype=torch.float32)
        / 10,
        f"{name}_block_scale": torch.tensor([0.5, 2.0])
        .repeat(EXPERT_COUNT, 3, 1)
        .to(torch.float8_e4m3fn),
        f"{name}_packed": packed.repeat(EXPERT_COUNT, 3, 2),
    }


@pytest.mark.parametrize("name", [MATRIX_NAME, EXPORT_NAME])
def test_interleaved_expert_parts_load_in_column_order(name: str) -> None:
    """Exported packed experts used to fail name translation before their scales arrived."""
    parts = stored_matrix(name)
    norm = torch.ones(4)
    tensors = list(parts.items())
    tensors.insert(1, ("layers.1.ffn_norm.weight", norm))
    loaded = list(training_weights(tensors, torch.device("cpu")))
    assert len(loaded) == 2
    assert loaded[0][0] == "layers.1.ffn_norm.weight"
    assert loaded[0][1] is norm
    assert loaded[1][0] == MATRIX_NAME
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    columns = torch.cat((levels / 2, levels * 2))
    expected = parts[f"{name}_global_scale"][:, None, None] * columns
    torch.testing.assert_close(
        loaded[1][1], expected.expand(-1, 3, -1).bfloat16(), rtol=0, atol=0
    )


def test_partial_expert_reports_missing_scale() -> None:
    parts = stored_matrix(MATRIX_NAME)
    parts.pop(f"{MATRIX_NAME}_block_scale")
    with pytest.raises(ValueError, match="gate_up_proj_block_scale"):
        list(training_weights(parts.items(), torch.device("cpu")))


def test_scale_cannot_broadcast_across_experts() -> None:
    """One global scale must not silently rescale every expert."""
    parts = stored_matrix(MATRIX_NAME)
    with pytest.raises(ValueError, match="NVFP4 tensor shapes"):
        dequantize_nvfp4(
            parts[f"{MATRIX_NAME}_packed"],
            parts[f"{MATRIX_NAME}_block_scale"],
            torch.ones(1),
            torch.device("cpu"),
        )


@pytest.mark.parametrize("sharded", [False, True])
def test_placement_counts_decoded_experts(tmp_path: Path, sharded: bool) -> None:
    """Packed file sizes used to place a two-GPU model on one H100."""
    parts = stored_matrix(MATRIX_NAME)
    parts["layers.1.ffn_norm.weight"] = torch.ones(4)
    loaded_bytes = EXPERT_COUNT * 3 * 32 * 2 + 4 * 4
    if sharded:
        weight_map = {name: f"part-{i}.safetensors" for i, name in enumerate(parts)}
        index = {
            "metadata": {"total_size": sum(tensor.nbytes for tensor in parts.values())},
            "weight_map": weight_map,
        }
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
        assert checkpoint_weight_bytes(tmp_path) is None
        for name, tensor in parts.items():
            save_file({name: tensor}, tmp_path / weight_map[name])
    else:
        path = tmp_path / "model.safetensors"
        save_file(parts, path)
        with path.open("rb") as checkpoint:
            loaded_bytes += 8 + int.from_bytes(checkpoint.read(8), "little")
    assert checkpoint_weight_bytes(tmp_path) == loaded_bytes


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_two_rank_expert_reconstruction() -> None:
    """The TP split preserves both gate and up halves and every down-projection column."""
    generator = torch.Generator().manual_seed(123)
    codes = torch.randint(
        16, (EXPERT_COUNT, 12, 32), generator=generator, dtype=torch.uint8
    )
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    scales = (torch.rand(EXPERT_COUNT, 12, 2, generator=generator) + 0.5).to(
        torch.float8_e4m3fn
    )
    global_scales = torch.rand(EXPERT_COUNT, generator=generator)
    magnitudes = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = magnitudes[(codes % 8).long()] * torch.where(codes >= 8, -1, 1)
    expected = values * (
        scales.float() * global_scales[:, None, None]
    ).repeat_interleave(16, dim=-1)
    decoded = dequantize_nvfp4(packed, scales, global_scales, torch.device("cuda"))
    assert decoded.is_cuda
    config = Zonos3Config()
    for projection in ("gate_up_proj", "down_proj"):
        name = f"layers.1.feed_forward.experts.{projection}"
        shards = [
            rank_shard(name, decoded, config, rank=rank, rank_count=2)
            for rank in range(2)
        ]
        if projection == "gate_up_proj":
            halves = [shard.chunk(2, dim=1) for shard in shards]
            reconstructed = torch.cat(
                [halves[0][0], halves[1][0], halves[0][1], halves[1][1]], dim=1
            )
        else:
            reconstructed = torch.cat(shards, dim=2)
        torch.testing.assert_close(
            reconstructed.cpu(), expected.bfloat16(), rtol=0, atol=0
        )
