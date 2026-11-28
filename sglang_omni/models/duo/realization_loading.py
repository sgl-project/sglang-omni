# SPDX-License-Identifier: Apache-2.0
"""Load the released Duo Realization checkpoint onto the tensor-parallel native backbone.

Ported from the Duo release (inclusionAI/Duo): the checkpoint protocol of its
Realization loader and the native conversion of its SGLang-Omni fork, without TorchTitan or PEFT.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTConfig
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MINIMAX_H3_FP32_PARAM_NAMES,
    MiniMaxH3DiTModel,
    _reorder_grouped_qkv_to_qkv,
)
from torch import nn

from sglang_omni.models.duo.native_dcp import NativeDCPRealization, shard_column
from sglang_omni.models.duo.protocol.codec_spec import spec

ROLE_EMBEDDINGS = "role_embeddings.weight"
DCP_PREFIX = "models.generator."
MERGE_ROWS = 1024
# Note (Junnan Li): The release does not record its position policy; the Duo release deploys Duo-1.0-distill with the new RoPE.
ROPE = "new"


@dataclass(frozen=True, kw_only=True)
class RealizationCheckpoint:
    """The facts of the released checkpoint that loading and the Realization session use."""

    directory: Path
    backbone: Path
    config: dict[str, object]
    rope: str
    sampling_steps: int
    flow_shift: float
    lora_rank: int
    lora_alpha: int
    lora_modules: tuple[str, ...]
    role_embedding: bool
    intent_adapter_weights: dict[str, str]


def read_realization_checkpoint(
    directory: Path, base_directory: Path
) -> RealizationCheckpoint:
    """Read the DMD release's Realization directory; its backbone is in the base release's."""
    manifest = json.loads((directory / "complete.json").read_text())
    if manifest["format"] != "duo-release-dcp-v1":
        raise ValueError("Realization needs the Duo release's DCP checkpoint")
    elif manifest["stage"] != "dmd" or "generator" not in manifest["models"]:
        raise ValueError("Realization supports only the DMD generator checkpoint")
    elif any(
        manifest["identity"]["codec"].get(key) != value
        for key, value in spec("duo_5_17").identity().items()
    ):
        raise ValueError("Realization supports only the duo_5_17 codec")
    else:
        pass
    entry = manifest["models"]["generator"]
    base = entry["base"]
    if entry["mode"] != "lora" or base["format"] != "original_duo":
        raise ValueError(
            "Realization supports only LoRA adapters over the original backbone"
        )
    else:
        pass
    backbone = base_directory / base["path"]
    for name, digest in (
        ("config.json", base["config_sha256"]),
        ("model.safetensors.index.json", base["index_sha256"]),
    ):
        if hashlib.sha256((backbone / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Realization backbone {name} differs from the checkpoint")
        else:
            pass
    return RealizationCheckpoint(
        directory=directory,
        backbone=backbone,
        config={
            key: value
            for key, value in entry["config"].items()
            if not key.startswith("_")
        },
        rope=ROPE,
        sampling_steps=manifest["inference"]["sampling_steps"],
        flow_shift=manifest["inference"]["flow_shift"],
        lora_rank=entry["lora"]["rank"],
        lora_alpha=entry["lora"]["alpha"],
        lora_modules=tuple(entry["lora"]["modules"]),
        role_embedding=entry["role_embedding"],
        intent_adapter_weights=manifest["identity"]["intent"]["adapter_weights"],
    )


@torch.no_grad()
def load_native_realization(
    checkpoint: RealizationCheckpoint, *, device: torch.device
) -> NativeDCPRealization:
    """Call on each tensor-parallel rank after SGLang's model-parallel groups exist."""
    config = MiniMaxH3DiTConfig()
    config.update_model_arch(checkpoint.config)
    config.arch_config.adaln_out_features = 18 * checkpoint.config["hidden_size"]
    config.arch_config.final_adaln_out_features = 2 * checkpoint.config["hidden_size"]
    with torch.device("meta"):
        backbone = MiniMaxH3DiTModel(config, hf_config={})
    weight_map = json.loads(
        (checkpoint.backbone / "model.safetensors.index.json").read_text()
    )["weight_map"]
    if set(weight_map) != set(backbone.state_dict()):
        raise ValueError("Realization backbone keys differ from the native model")
    else:
        pass
    rope_dim = checkpoint.config["rope_freq_dim"]
    # Note (Junnan Li): The Duo release recomputes the frequencies from the config and only compares the shipped copy.
    inv_freq = 1 / (
        checkpoint.config["rope_theta"]
        ** (torch.arange(0, 2 * rope_dim, 2, dtype=torch.float32) / (2 * rope_dim))
    )
    restored = {"rope.inv_freq": inv_freq.to(device)}
    for shard in sorted(set(weight_map.values())):
        with safe_open(
            checkpoint.backbone / shard, framework="pt", device="cpu"
        ) as handle:
            for name in handle.keys():
                value = handle.get_tensor(name)
                module_name, parameter_name = name.rsplit(".", 1)
                if name == "rope.inv_freq":
                    if not torch.equal(value, inv_freq):
                        raise ValueError("Realization backbone RoPE frequencies differ")
                    else:
                        pass
                    continue
                elif name.endswith(".attn.qkv_proj.weight"):
                    value = _reorder_grouped_qkv_to_qkv(
                        value,
                        num_query_groups=checkpoint.config["num_attention_heads"],
                        heads_per_group=1,
                        head_dim=checkpoint.config["attention_head_dim"],
                    )
                else:
                    pass
                # Note (Junnan Li): The Duo release restores BF16 bases with FP32 patch, timestep and output projections.
                value = value.to(
                    torch.float32
                    if name in MINIMAX_H3_FP32_PARAM_NAMES
                    else torch.bfloat16
                )
                layer = backbone.get_submodule(module_name)
                if isinstance(layer, ColumnParallelLinear):
                    if parameter_name == "bias":
                        value = value.chunk(layer.tp_size)[layer.tp_rank].contiguous()
                    else:
                        value = shard_column(value, layer)
                elif (
                    isinstance(layer, RowParallelLinear) and parameter_name == "weight"
                ):
                    value = value.chunk(layer.tp_size, dim=1)[layer.tp_rank]
                    value = value.contiguous()
                else:
                    pass
                restored[name] = value.to(device)
    backbone.load_state_dict(restored, strict=True, assign=True)
    backbone.post_load_weights()

    reader = dcp.FileSystemReader(checkpoint.directory / "dcp")
    stored = {
        key.removeprefix(DCP_PREFIX): metadata.size
        for key, metadata in reader.read_metadata().state_dict_metadata.items()
        if key.startswith(DCP_PREFIX)
    }
    expected = {ROLE_EMBEDDINGS} | {
        f"{module}.lora_{side}.default.weight"
        for module in checkpoint.lora_modules
        for side in ("A", "B")
    }
    if set(stored) != expected:
        raise ValueError("Realization adapter checkpoint keys differ from its manifest")
    else:
        pass
    # Note (Junnan Li): The Duo release restores adapters and role embeddings into FP32 parameters.
    adapters = {
        name: torch.empty(size, dtype=torch.float32) for name, size in stored.items()
    }
    # Note (Junnan Li): Each rank reads the whole adapter checkpoint itself, without collectives across the serving group.
    dcp.load({"models": {"generator": adapters}}, storage_reader=reader, no_dist=True)

    mapping = get_param_names_mapping(backbone.param_names_mapping)
    sources: dict[str, list[tuple[int, str]]] = defaultdict(list)
    fused_counts: dict[str, int] = {}
    for module in checkpoint.lora_modules:
        target, index, count = mapping(f"{module}.weight")
        name = target.removesuffix(".weight")
        sources[name].append((0 if index is None else index, module))
        fused_counts[name] = 1 if count is None else count
    # Note (Junnan Li): PEFT scales the released adapters by alpha / rank.
    scale = checkpoint.lora_alpha / checkpoint.lora_rank
    # Note (Junnan Li): TF32 would round the merged rows differently from the Duo release.
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for name, entries in sources.items():
            modules = [module for _, module in sorted(entries)]
            if len(modules) != fused_counts[name]:
                raise ValueError(f"LoRA must cover every projection fused into {name}")
            else:
                pass
            layer = backbone.get_submodule(name)
            # Note (Junnan Li): The adapters never change while serving, so they are folded into the base rows; the Duo release merges 1,024 rows at a time in FP32, and the same order keeps the BF16 rounding.
            offset = 0
            for module in modules:
                adapter_a = adapters[f"{module}.lora_A.default.weight"]
                adapter_b = adapters[f"{module}.lora_B.default.weight"]
                if name.endswith(".mlp.fc1"):
                    # Note (Junnan Li): The adapters were trained on the Diffusers FC1 rows, value then gate; the native rows are gate then value.
                    value_rows, gate_rows = adapter_b.chunk(2, dim=0)
                    adapter_b = torch.cat((gate_rows, value_rows))
                else:
                    pass
                if isinstance(layer, ColumnParallelLinear) and len(modules) == 1:
                    adapter_b = shard_column(adapter_b, layer)
                elif isinstance(layer, ColumnParallelLinear):
                    adapter_b = adapter_b.chunk(layer.tp_size, dim=0)[layer.tp_rank]
                elif isinstance(layer, RowParallelLinear):
                    adapter_a = adapter_a.chunk(layer.tp_size, dim=1)[layer.tp_rank]
                else:
                    pass
                adapter_a = adapter_a.to(device)
                adapter_b = adapter_b.to(device)
                for start in range(0, adapter_b.shape[0], MERGE_ROWS):
                    stop = min(start + MERGE_ROWS, adapter_b.shape[0])
                    rows = layer.weight[offset + start : offset + stop]
                    merged = rows.float() + (adapter_b[start:stop] @ adapter_a) * scale
                    rows.copy_(merged.to(rows.dtype))
                offset += adapter_b.shape[0]
    finally:
        torch.set_float32_matmul_precision(precision)
    model = NativeDCPRealization(
        backbone,
        nn.Embedding.from_pretrained(adapters[ROLE_EMBEDDINGS], freeze=True),
        role_embedding=checkpoint.role_embedding,
    )
    return model.to(device).eval().requires_grad_(False)
