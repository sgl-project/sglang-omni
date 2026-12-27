# SPDX-License-Identifier: Apache-2.0
"""Estimate SenseNova editing attention and cache memory."""

import torch

from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import Qwen3MLP


def estimate_it2i_prefix_memory_bytes(
    model: NEOChatModel,
    token_lengths: list[int],
    output_size_pixels: tuple[int, int],
    reference_sizes_pixels: list[tuple[int, int]],
) -> int:
    """Estimate the peak bytes of the edit prefix and its expanded caches."""
    embedding = model.language_model.get_input_embeddings().weight
    element_bytes = embedding.element_size()
    # note (Wes): The FP32 mask promotes scores, which coexist with softmax output and its dtype conversion.
    attention_element_bytes = (
        max(element_bytes, torch.float32.itemsize)
        + torch.float32.itemsize
        + (element_bytes if embedding.dtype != torch.float32 else 0)
    )
    first_layer = model.language_model.model.layers[0]
    attention = first_layer.self_attn
    attention_heads = attention.q_proj.out_features // attention.head_dim
    # note (Richard Wang): Hidden states, rotated and repeated query and key copies stay live at the attention peak.
    hidden_state_bytes_per_token = 4 * embedding.shape[1] * element_bytes
    attention_activation_bytes_per_token = (
        hidden_state_bytes_per_token
        + (
            9 * attention.q_proj.out_features // 2
            + 3 * attention.k_proj.out_features // 2
        )
        * element_bytes
    )
    mlp = first_layer.mlp
    if (
        isinstance(mlp, Qwen3MLP)
        and mlp.is_layerwise_offloaded
        and mlp.can_use_npu_fused_mlp(embedding)
    ):
        # note (Wes): Streamed gate and up weights can be empty placeholders until the layer runs.
        gate_up_bytes_per_token = 2 * mlp.intermediate_size * element_bytes
        packed_weight_bytes = mlp.hidden_size * gate_up_bytes_per_token
        mlp_activation_bytes_per_token = (
            hidden_state_bytes_per_token + gate_up_bytes_per_token
        )
        down_projection_bytes_per_token = (
            mlp.intermediate_size + mlp.hidden_size
        ) * element_bytes
    else:
        packed_weight_bytes = 0
        mlp_activation_bytes_per_token = 0
        down_projection_bytes_per_token = 0

    def mlp_peak_bytes(token_count: int) -> int:
        # note (Wes): The gate/up result stays live through the down projection, but the packed weights are released first.
        return token_count * mlp_activation_bytes_per_token + max(
            packed_weight_bytes, token_count * down_projection_bytes_per_token
        )

    layer_cache_bytes_per_token = [
        (layer.self_attn.k_proj.out_features + layer.self_attn.v_proj.out_features)
        * element_bytes
        for layer in model.language_model.model.layers
    ]
    cache_bytes_per_token = sum(layer_cache_bytes_per_token)
    image_patch_size_pixels = model.patch_size * int(1 / model.downsample_ratio)
    reference_pixels = sum(
        width_pixels * height_pixels
        for width_pixels, height_pixels in reference_sizes_pixels
    )
    reference_tokens = reference_pixels // image_patch_size_pixels**2
    vision_embeddings = model.vision_model.embeddings
    # note (Wes): Reference patches, their concatenation and embeddings remain live through all prefix forwards.
    reference_memory_bytes = (
        2
        * 3
        * reference_pixels
        * vision_embeddings.patch_embedding.weight.element_size()
        + reference_tokens
        * vision_embeddings.dense_embedding.out_channels
        * vision_embeddings.dense_embedding.weight.element_size()
    )
    prefix_cache_bytes = 0
    peak_prefix_bytes = 0
    for token_count in token_lengths:
        prefix_cache_bytes += token_count * cache_bytes_per_token
        attention_bytes = (
            token_count**2 * attention_heads * attention_element_bytes
            + token_count * attention_activation_bytes_per_token
        )
        peak_prefix_bytes = max(
            peak_prefix_bytes,
            reference_memory_bytes
            + prefix_cache_bytes
            + token_count**2 * torch.float32.itemsize
            + max(attention_bytes, mlp_peak_bytes(token_count)),
        )
    output_rows = output_size_pixels[1] // image_patch_size_pixels
    output_columns = output_size_pixels[0] // image_patch_size_pixels
    output_tokens = output_rows * output_columns
    # note (Wes): Expanded flash caches coexist with the original prefix caches.
    expanded_cache_bytes = 0
    for token_count in token_lengths:
        expanded_cache_bytes += (token_count + output_tokens) * cache_bytes_per_token
        # note (Richard Wang): Expansion holds contiguous copies of one layer's prefix keys and values.
        peak_prefix_bytes = max(
            peak_prefix_bytes,
            prefix_cache_bytes
            + expanded_cache_bytes
            + token_count * max(layer_cache_bytes_per_token),
        )
    # note (Wes): Denoising packs one layer at a time while all expanded caches are live.
    peak_prefix_bytes = max(
        peak_prefix_bytes,
        prefix_cache_bytes + expanded_cache_bytes + mlp_peak_bytes(output_tokens),
    )
    # note (Richard Wang): Each prefix keeps its output position indexes and cache length until denoising ends.
    prefix_index_bytes = (
        model._build_t2i_image_indexes(
            output_rows,
            output_columns,
            torch.zeros(1, dtype=torch.long, device="meta"),
            device="meta",
        ).nbytes
        + torch.int64.itemsize
    )
    return peak_prefix_bytes + len(token_lengths) * prefix_index_bytes
