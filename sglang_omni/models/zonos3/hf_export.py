# SPDX-License-Identifier: Apache-2.0
"""Restore serving tensor names and fused weights from a Hugging Face export."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

import torch

from sglang_omni.models.zonos3.nvfp4 import expert_suffix, plain_expert_weights

EXPORT_PREFIXES = ("model.", "lm_head.", "text_lm_head.")
TOP_LEVEL = {
    "model.depth_queries": "block_attnres_queries",
    "model.embeddings.embed_tokens.weight": "multi_embedder.embedders.2.weight",
    "model.norm.weight": "out_norm.weight",
    "lm_head.weight": "multi_output.weight",
    "text_lm_head.weight": "multi_output_text.weight",
}
AUDIO_EMBEDDINGS = "model.embeddings.embed_audio_tokens.weight"
LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
# export suffix -> training suffix
SINGLE = {
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "linear_attn.conv1d.weight": "attention.conv.weight",
    "linear_attn.norm.weight": "attention.out_weight",
    "linear_attn.A_log": "attention.A_log",
    "linear_attn.dt_bias": "attention.dt_bias",
    "linear_attn.out_proj.weight": "attention.wo.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "self_attn.q_proj.weight": "attention.wq.weight",
    "self_attn.g_proj.weight": "attention.gater.weight",
    "mlp.down_proj.weight": "feed_forward.w_out.weight",
    "mlp.gate.weight": "feed_forward.router.router_linear.weight",
    "mlp.gate.norm.weight": "feed_forward.router.rmsnorm_eda.weight",
    "mlp.gate.balancing_biases": "feed_forward.router.balancing_biases",
    "mlp.fc1_latent_proj.weight": "feed_forward.latent_down.weight",
    "mlp.fc2_latent_proj.weight": "feed_forward.latent_up.weight",
    "mlp.experts.gate_up_proj": "feed_forward.experts.gate_up_proj",
    "mlp.experts.down_proj": "feed_forward.experts.down_proj",
}
# export suffix -> (training suffix, position in the joined tensor, join)
JOINED = {
    "linear_attn.in_proj_qkv.weight": ("attention.in_proj.weight", 0, "cat"),
    "linear_attn.in_proj_z.weight": ("attention.in_proj.weight", 1, "cat"),
    "linear_attn.in_proj_a.weight": ("attention.ab_proj.weight", 0, "cat"),
    "linear_attn.in_proj_b.weight": ("attention.ab_proj.weight", 1, "cat"),
    "self_attn.k_proj.weight": ("attention.wkv.weight", 0, "stack"),
    "self_attn.v_proj.weight": ("attention.wkv.weight", 1, "stack"),
    "mlp.up_proj.weight": ("feed_forward.w_in.weight", 0, "stack"),
    "mlp.gate_proj.weight": ("feed_forward.w_in.weight", 1, "stack"),
}


def is_export_name(name: str) -> bool:
    return name.startswith(EXPORT_PREFIXES)


def training_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    device: torch.device,
    *,
    keep_packed_experts: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """The export's tensors under their training names; a joined tensor is yielded once both halves arrived. NVFP4 experts arrive as the bf16 weights they stand for, or with keep_packed_experts as stored, each name keeping its suffix."""
    halves: dict[str, dict[int, torch.Tensor]] = {}
    for name, tensor in (
        weights if keep_packed_experts else plain_expert_weights(weights, device)
    ):
        match = LAYER.fullmatch(name)
        if not is_export_name(name):
            yield name, tensor
        elif name in TOP_LEVEL:
            yield TOP_LEVEL[name], tensor
        elif name == AUDIO_EMBEDDINGS:
            first, second = tensor.chunk(2)
            yield "multi_embedder.embedders.0.weight", first
            yield "multi_embedder.embedders.1.weight", second
        elif name.startswith("model.refcomp_"):
            yield name.removeprefix("model."), tensor
        elif match is None:
            raise ValueError(f"unknown tensor {name} in the HF export")
        else:
            yield from layer_weight(
                match.group(1), match.group(2), name, tensor, halves
            )
    if halves:
        raise ValueError(f"HF export is missing one half of {sorted(halves)}")
    else:
        pass


def layer_weight(
    layer: str,
    suffix: str,
    name: str,
    tensor: torch.Tensor,
    halves: dict[str, dict[int, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """One layer tensor under its training name; the first half of a joined pair waits in halves."""
    prefix = f"layers.{layer}."
    packed_suffix = expert_suffix(name)
    if packed_suffix is not None:
        yield prefix + SINGLE[
            suffix.removesuffix(packed_suffix)
        ] + packed_suffix, tensor
    elif suffix == "self_attn.temperature":
        yield prefix + "attention.temp", tensor.reshape(1, -1, 1)
    elif suffix in SINGLE:
        yield prefix + SINGLE[suffix], tensor
    elif suffix in JOINED:
        target, position, join = JOINED[suffix]
        target = prefix + target
        halves.setdefault(target, {})[position] = tensor
        if len(halves[target]) == 2:
            pair = halves.pop(target)
            combine = torch.cat if join == "cat" else torch.stack
            yield target, combine([pair[0], pair[1]])
        else:
            pass
    else:
        raise ValueError(f"unknown tensor {name} in the HF export")
