# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o vision encoding with a SigLIP tower and perceiver resampler."""

from __future__ import annotations

import re

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import PretrainedConfig

from sglang_omni.models.minicpm_o.components.canvas_vision import (
    INSERT_LAYER_ID,
    CanvasPatchMerger,
    WindowMergeBlock,
    run_tower_with_insert,
)
from sglang_omni.models.minicpm_o.components.vision_insert_merger import (
    WINDOW_KERNEL,
    image_patch_offsets,
    merge_window_patches,
    normalize_window_kernel,
)
from sglang_omni.models.minicpm_o.hf_config import (
    MiniCPMOConfig,
    is_qwen3_5_moe_backbone,
)
from sglang_omni.models.weight_loader import (
    load_weights_by_prefix,
    resolve_dtype,
    resolve_model_path,
)
from sglang_omni.platforms import current_platform

STACKED_QKV = [
    ("self_attn.qkv_proj", "self_attn.q_proj", "q"),
    ("self_attn.qkv_proj", "self_attn.k_proj", "k"),
    ("self_attn.qkv_proj", "self_attn.v_proj", "v"),
]

VIT_MERGER_PREFIX = "vit_merger."
DEAD_VIT_MERGER_PREFIXES = ("mlp.", "layer_norm2.")
RESAMPLER_MLP_RENAMES = (
    (re.compile(r"^(mlp\.\d+)\.mlp\.0\."), r"\1.linear_1."),
    (re.compile(r"^(mlp\.\d+)\.mlp\.2\."), r"\1.linear_2."),
)


def vision_config_object(config: PretrainedConfig) -> PretrainedConfig:
    vision_config = config.vision_config
    if isinstance(vision_config, dict):
        return PretrainedConfig.from_dict(vision_config)
    else:
        pass
    return vision_config


def vision_insert_layer_id(config: PretrainedConfig) -> int:
    """Return the tower layer after which the inserted window merge runs."""
    layer_id = getattr(config, "insert_layer_id", None)
    if layer_id is None:
        vision_config = config.vision_config
        if isinstance(vision_config, dict):
            layer_id = vision_config.get("insert_layer_id")
        else:
            layer_id = getattr(vision_config, "insert_layer_id", None)
    else:
        pass
    return int(layer_id if layer_id is not None else INSERT_LAYER_ID)


def split_vit_merger_weights(
    weights: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split vpm weights into tower weights and the inline window merger weights."""
    tower_weights: dict[str, torch.Tensor] = {}
    merger_weights: dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        if name.startswith(VIT_MERGER_PREFIX):
            merger_weights[name[len(VIT_MERGER_PREFIX) :]] = tensor
        else:
            tower_weights[name] = tensor
    return tower_weights, merger_weights


def drop_dead_vit_merger_weights(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Drop the old checkpoint's unused second norm and MLP from the merger weights."""
    return {
        name: tensor
        for name, tensor in weights.items()
        if not name.startswith(DEAD_VIT_MERGER_PREFIXES)
    }


def remap_resampler_weights(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map the old resampler mlp.0/mlp.2 keys onto the final linear_1/linear_2 names."""
    remapped: dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        for pattern, replacement in RESAMPLER_MLP_RENAMES:
            name = pattern.sub(replacement, name)
        remapped[name] = tensor
    return remapped


def load_window_merger_weights(
    model_dir: str, inline_merger_weights: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Return the window merger weights from the vpm group or the old top-level keys."""
    weights = inline_merger_weights
    if not weights:
        weights = load_weights_by_prefix(model_dir, prefix=(VIT_MERGER_PREFIX,))
    else:
        pass
    return drop_dead_vit_merger_weights(weights)


def canvas_merge_kernel(vision_config: PretrainedConfig) -> tuple[int, int]:
    """Return the checkpoint's vision window kernel, refusing sizes the canvas path cannot price."""
    kernel = normalize_window_kernel(getattr(vision_config, "window_kernel_size", None))
    if kernel != WINDOW_KERNEL:
        raise ValueError(
            "MiniCPM-o vision window_kernel_size "
            f"{kernel[0]}x{kernel[1]} is not supported; the canvas path implements "
            "a 2x2 window merge only"
        )
    else:
        pass
    return kernel


def canvas_merge_grid(
    downsample_mode: str,
    tgt_sizes: torch.Tensor,
    merge_kernel: tuple[int, int] = WINDOW_KERNEL,
) -> torch.Tensor:
    """Return the patch grid the final window merge consumes for one downsample mode."""
    kernel_h, kernel_w = normalize_window_kernel(merge_kernel)
    if downsample_mode == "4x":
        return tgt_sizes
    elif downsample_mode == "16x":
        divisor = torch.tensor(
            [kernel_h, kernel_w], dtype=tgt_sizes.dtype, device=tgt_sizes.device
        )
        return tgt_sizes // divisor
    else:
        raise ValueError(
            f"downsample_mode must be '16x' or '4x', got {downsample_mode!r}"
        )


def init_sglang_tp() -> None:
    """Reuse a TP=1 context or initialize one for standalone vision encoding."""
    import os

    from sglang.srt.distributed import parallel_state
    from sglang.srt.runtime_context import (
        SpawnRanks,
        get_parallel,
        get_server_args,
        publish,
    )
    from sglang.srt.server_args import ServerArgs

    if parallel_state.model_parallel_is_initialized():
        tp_size = get_parallel().tp_size
        if tp_size != 1:
            raise RuntimeError(
                "MiniCPM-o image encoder requires tp_size=1 but the process "
                f"already initialized tp_size={tp_size}"
            )
        else:
            pass
        return
    else:
        pass

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        from sglang_omni.utils.port_claim import claim_tcp_port

        os.environ["MASTER_PORT"] = str(claim_tcp_port())
    else:
        pass

    # note (MayDomine): an unpublished runtime context raises ValueError.
    try:
        get_server_args()
    except ValueError:
        publish(
            ServerArgs(model_path="dummy"),
            role="scheduler",
            ranks=SpawnRanks(world_rank=0),
        )

    parallel_state.init_distributed_environment(
        backend=current_platform.get_torch_distributed_backend_str(),
        world_size=1,
        rank=0,
        local_rank=0,
    )
    parallel_state.initialize_model_parallel()


def load_srt_weights(module: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    """Map checkpoint projections onto fused vision-attention parameters."""
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params_dict = dict(module.named_parameters())
    loaded = set()
    for name, tensor in weights.items():
        name = name.replace("self_attn.out_proj", "self_attn.proj")
        for param_name, weight_name, shard_id in STACKED_QKV:
            if weight_name not in name:
                continue
            else:
                pass
            target = name.replace(weight_name, param_name)
            if target not in params_dict:
                continue
            else:
                pass
            param = params_dict[target]
            param.weight_loader(param, tensor, shard_id)
            loaded.add(target)
            break
        else:
            if name not in params_dict:
                raise KeyError(f"unexpected checkpoint weight: {name}")
            else:
                pass
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, tensor)
            loaded.add(name)
    missing = set(params_dict) - loaded
    if missing:
        raise KeyError(f"checkpoint missing weights for: {sorted(missing)[:8]}")
    else:
        pass


class MiniCPMOImageEncoder(nn.Module):
    """Encode variable-resolution image slices into fixed-length embeddings."""

    # Partially constructed instances (tests build them without __init__) keep the
    # checkpoint default.
    downsample_mode = "16x"
    final_merge_kernel = WINDOW_KERNEL

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
        downsample_mode: str = "16x",
    ) -> None:
        super().__init__()
        if downsample_mode not in ("16x", "4x"):
            raise ValueError(
                f"downsample_mode must be '16x' or '4x', got {downsample_mode!r}"
            )
        else:
            pass
        self.downsample_mode = downsample_mode
        torch_dtype = resolve_dtype(dtype)
        model_dir = str(resolve_model_path(model_path))
        config = MiniCPMOConfig.from_pretrained(model_dir)
        # note (MayDomine): The hybrid thinker places image tokens on a canvas and needs the
        # patch grid the connector reduced, which only this stage still holds.
        self.emits_canvas_grid = is_qwen3_5_moe_backbone(config)
        self.device = torch.device(device)
        self.dtype = torch_dtype

        init_sglang_tp()
        from sglang.srt.models.idefics2 import Idefics2VisionTransformer
        from sglang.srt.models.minicpmv import Resampler2_5

        vision_config = vision_config_object(config)
        self.final_merge_kernel = canvas_merge_kernel(vision_config)
        vpm = Idefics2VisionTransformer(vision_config)
        if getattr(config, "drop_vision_last_layer", False):
            vpm.encoder.layers = vpm.encoder.layers[:-1]
        else:
            pass
        vpm_weights = load_weights_by_prefix(model_dir, prefix=("vpm.",))
        tower_weights, inline_merger_weights = split_vit_merger_weights(vpm_weights)
        load_srt_weights(vpm, tower_weights)
        self.vpm = vpm

        embed_dim = config.hidden_size
        if self.emits_canvas_grid:
            # note (MayDomine): The hybrid tower merges patches inside the stack and finishes
            # with a plain 2x2 downsample, so it has no perceiver resampler to load.
            # 4x skips the in-tower merger, mirroring the checkpoint's use_vit_merger=False
            # path: one 2x2 merge at the end leaves four times as many tokens as 16x.
            if self.downsample_mode == "16x":
                self.canvas_block = WindowMergeBlock(vision_config)
                load_srt_weights(
                    self.canvas_block,
                    load_window_merger_weights(model_dir, inline_merger_weights),
                )
                self.insert_layer_id = vision_insert_layer_id(config)
            else:
                self.canvas_block = None
                self.insert_layer_id = 0
            self.canvas_merger = CanvasPatchMerger(
                vision_config.hidden_size, embed_dim, self.final_merge_kernel
            )
            load_srt_weights(
                self.canvas_merger,
                remap_resampler_weights(
                    load_weights_by_prefix(model_dir, prefix=("resampler.",))
                ),
            )
            self.resampler = None
        else:
            resampler = Resampler2_5(
                num_queries=config.query_num,
                embed_dim=embed_dim,
                num_heads=embed_dim // 128,
                kv_dim=vision_config.hidden_size,
            )
            load_srt_weights(
                resampler, load_weights_by_prefix(model_dir, prefix=("resampler.",))
            )
            self.resampler = resampler
            self.canvas_block = None
            self.canvas_merger = None
            self.insert_layer_id = 0

        self.eval()
        self.to(device=self.device, dtype=torch_dtype)
        if self.resampler is not None:
            # note (MayDomine): rebuild the positional cache in fp32 after the bf16 cast.
            self.resampler._set_2d_pos_cache(
                self.resampler.max_size, device=device
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        else:
            pass

        self.vision_batch_size = int(getattr(config, "vision_batch_size", 16))

    def run_vpm(
        self,
        pixel_values: torch.Tensor,
        patch_attn_mask: torch.Tensor,
        tgt_sizes: torch.Tensor,
        patch_counts_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Pack patches using CPU masks and sizes, then restore resampler padding."""
        from sglang.srt.layers.attention.vision import prepare_vision_attention_metadata

        embeds = self.vpm.embeddings(
            pixel_values=pixel_values,
            patch_attention_mask=patch_attn_mask,
            tgt_sizes=tgt_sizes,
        )
        valid = patch_attn_mask[:, 0, :].to(embeds.device)
        packed = embeds[valid].unsqueeze(0)

        cu_seqlens = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32),
                torch.cumsum(patch_counts_cpu.to(torch.int32), dim=0),
            ]
        ).to(embeds.device)
        packed = self.vpm.encoder(
            packed,
            cu_seqlens=cu_seqlens,
            forward_metadata=prepare_vision_attention_metadata(
                cu_seqlens,
                device=embeds.device,
                max_seqlen=int(patch_counts_cpu.max()),
            ),
        )
        packed = self.vpm.post_layernorm(packed)

        out = torch.zeros_like(embeds)
        out[valid] = packed.squeeze(0)
        return out

    def run_canvas_vpm(
        self,
        pixel_values: torch.Tensor,
        patch_attn_mask: torch.Tensor,
        tgt_sizes: torch.Tensor,
        patch_counts_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Run the hybrid tower and return one row per language token, in slice order."""
        embeds = self.vpm.embeddings(
            pixel_values=pixel_values,
            patch_attention_mask=patch_attn_mask,
            tgt_sizes=tgt_sizes,
        )
        valid = patch_attn_mask[:, 0, :].to(embeds.device)
        packed = embeds[valid].unsqueeze(0)
        device_sizes = tgt_sizes.to(embeds.device)
        offsets = image_patch_offsets(device_sizes)
        packed = run_tower_with_insert(
            self.vpm.encoder.layers,
            packed,
            device_sizes,
            offsets,
            self.canvas_block,
            self.insert_layer_id,
        )
        packed = self.vpm.post_layernorm(packed)
        merge_sizes = canvas_merge_grid(
            self.downsample_mode, device_sizes, self.final_merge_kernel
        )
        rows, _ = merge_window_patches(
            packed,
            merge_sizes,
            image_patch_offsets(merge_sizes),
            self.final_merge_kernel,
        )
        return self.canvas_merger(rows)

    @torch.no_grad()
    def forward(
        self,
        *,
        pixel_values: list[torch.Tensor] | None = None,
        tgt_sizes: torch.Tensor | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        """Return (num_slices * query_num, hidden) embeddings in slice order."""
        if not pixel_values or tgt_sizes is None:
            return {}
        else:
            pass
        tgt_sizes_cpu = tgt_sizes.to("cpu", dtype=torch.int32)

        all_pixel_values = [
            v.to(self.device, dtype=self.dtype).flatten(end_dim=1).permute(1, 0)
            for v in pixel_values
        ]
        all_pixel_values = pad_sequence(
            all_pixel_values, batch_first=True, padding_value=0.0
        )
        batch_size, sequence_length, _ = all_pixel_values.shape
        all_pixel_values = all_pixel_values.permute(0, 2, 1).reshape(
            batch_size, 3, -1, sequence_length
        )

        # note (cuzmi): position IDs and resampler shapes consume host metadata.
        patch_counts_cpu = tgt_sizes_cpu[:, 0] * tgt_sizes_cpu[:, 1]
        max_patches = int(patch_counts_cpu.max())
        patch_range = torch.arange(max_patches, device="cpu")
        patch_attn_mask = (patch_range[None, :] < patch_counts_cpu[:, None]).unsqueeze(
            1
        )

        chunk = self.vision_batch_size
        # note (MayDomine): 4x has no in-tower block but still uses the hybrid
        # canvas path, so the emitted grid decides the branch, not the block.
        if self.canvas_block is not None or self.emits_canvas_grid:
            pieces = []
            for start in range(0, batch_size, chunk):
                end = start + chunk
                pieces.append(
                    self.run_canvas_vpm(
                        all_pixel_values[start:end],
                        patch_attn_mask[start:end],
                        tgt_sizes_cpu[start:end],
                        patch_counts_cpu[start:end],
                    )
                )
            image_embeds = torch.cat(pieces, dim=0)
            encoded = {"image_embeds": image_embeds}
            if self.emits_canvas_grid:
                # note (MayDomine): Report the grid the tower left, before the
                # final merge: full for 4x, halved for 16x.
                encoded["tgt_sizes"] = canvas_merge_grid(
                    self.downsample_mode, tgt_sizes_cpu
                ).to(torch.int32)
            else:
                pass
            return encoded
        else:
            pass

        if batch_size > chunk:
            hs = []
            for start in range(0, batch_size, chunk):
                end = start + chunk
                hs.append(
                    self.run_vpm(
                        all_pixel_values[start:end],
                        patch_attn_mask[start:end],
                        tgt_sizes_cpu[start:end],
                        patch_counts_cpu[start:end],
                    )
                )
            vision_embedding = torch.vstack(hs)
        else:
            vision_embedding = self.run_vpm(
                all_pixel_values, patch_attn_mask, tgt_sizes_cpu, patch_counts_cpu
            )

        # note (MayDomine): chunk the resampler too to bound video attention memory.
        if batch_size > chunk:
            resampled = []
            for start in range(0, batch_size, chunk):
                end = start + chunk
                chunk_tgt_sizes = tgt_sizes_cpu[start:end]
                chunk_patch_counts = patch_counts_cpu[start:end]
                chunk_max_patches = int(chunk_patch_counts.max())
                resampled.append(
                    self.resampler(
                        vision_embedding[start:end, :chunk_max_patches],
                        chunk_tgt_sizes,
                    )
                )
            vision_embedding = torch.cat(resampled, dim=0)
        else:
            vision_embedding = self.resampler(vision_embedding, tgt_sizes_cpu)

        return {"image_embeds": vision_embedding.flatten(0, 1)}
