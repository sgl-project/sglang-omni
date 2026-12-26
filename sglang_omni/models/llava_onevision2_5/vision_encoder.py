# SPDX-License-Identifier: Apache-2.0
"""The LLaVA-OneVision-2.5 vision encoder; module names follow the checkpoint."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import accumulate, chain, islice
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional
from transformers.models.qwen2_vl.modeling_qwen2_vl import PatchMerger
from transformers.models.siglip.modeling_siglip import SiglipMLP

from sglang_omni.models.llava_onevision2_5.device_turn import DeviceTurn
from sglang_omni.models.llava_onevision2_5.hf_config import (
    LlavaOnevision25Config,
    OnevisionEncoderConfig,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    FrameGrid,
    ProgressCheck,
    VisualInput,
)
from sglang_omni.models.weight_loader import load_module
from sglang_omni.utils.device import has_device_streams

# note (Yanchuan): on a shared device the language model waits for one turn of the encoder. A larger turn gives waiting videos a faster first token, a smaller one lets running answers go on.
MAX_PATCHES_PER_TURN = 12288
# note (Yanchuan): a pass takes about 4 ms on an H100 however small its picture is, and a turn full of video frames about 30 ms.
MAX_PASSES_PER_TURN = 8


def always_go_on() -> None:
    """The progress check of work that nothing ends early."""


class EncoderAttention(nn.Module):
    def __init__(self, config: OnevisionEncoderConfig) -> None:
        super().__init__()
        self.head_count = config.num_attention_heads
        self.head_size = config.hidden_size // config.num_attention_heads
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosines: torch.Tensor,
        signed_sines: torch.Tensor,
    ) -> torch.Tensor:
        """Attend within each frame of hidden_states, shaped [frames, patches, hidden]; signed_sines are negative for the first element of every pair."""
        frame_count, patch_count, hidden_size = hidden_states.shape
        queries_keys_values = (
            self.qkv(hidden_states)
            .reshape(frame_count, patch_count, 3, self.head_count, self.head_size)
            .permute(2, 0, 3, 1, 4)
        )
        queries_and_keys = queries_keys_values[:2]
        # note (Yanchuan): the weights were trained with neighbouring pairs turned although each element of a pair has its own angle; keep it.
        partners = queries_and_keys.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
        # note (Yanchuan): the angles are float32, and so are the products and their sum; only the result is rounded.
        queries, keys = (queries_and_keys * cosines + partners * signed_sines).to(
            queries_keys_values.dtype
        )
        attended = functional.scaled_dot_product_attention(
            queries, keys, queries_keys_values[2]
        )
        return self.proj(
            attended.transpose(1, 2).reshape(frame_count, patch_count, hidden_size)
        )


class EncoderLayer(nn.Module):
    def __init__(self, config: OnevisionEncoderConfig) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = EncoderAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cosines: torch.Tensor,
        signed_sines: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.layer_norm1(hidden_states), cosines, signed_sines
        )
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class OnevisionEncoder(nn.Module):
    def __init__(
        self,
        config: OnevisionEncoderConfig,
        *,
        max_patches_per_forward: int = 32768,
    ) -> None:
        super().__init__()
        self.max_patches_per_forward = max_patches_per_forward
        self.num_channels = config.num_channels
        self.patch_size = config.patch_size
        self.rope_theta = config.rope_theta
        self.head_size = config.hidden_size // config.num_attention_heads
        # note (Yanchuan): the rotary angles split half a head into time, row and column as 4:6:6
        assert self.head_size % 32 == 0, "the head size must be a multiple of 32"
        self.embeddings = nn.ModuleDict(
            {
                "patch_embedding": nn.Conv2d(
                    config.num_channels,
                    config.hidden_size,
                    kernel_size=config.patch_size,
                    stride=config.patch_size,
                    bias=False,
                )
            }
        )
        self.layernorm_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.encoder = nn.ModuleDict(
            {
                "layers": nn.ModuleList(
                    EncoderLayer(config) for _ in range(config.num_hidden_layers)
                )
            }
        )
        self.merger = PatchMerger(
            config.out_hidden_size, config.hidden_size, config.spatial_merge_size
        )
        # note (Yanchuan): the merger has a fixed epsilon, which is the one of both checkpoints.
        self.merger.ln_q.eps = config.layer_norm_eps

    def encode_pass(
        self, patches: torch.Tensor, cosines: torch.Tensor, signed_sines: torch.Tensor
    ) -> torch.Tensor:
        """The [frames, merged tokens, out_hidden_size] features of frames that have the same number of patches."""
        frame_count, _, patch_count, _ = cosines.shape
        weight = self.embeddings["patch_embedding"].weight
        patches = patches.to(device=weight.device, dtype=weight.dtype)
        hidden_states = self.embeddings["patch_embedding"](
            patches.view(-1, self.num_channels, self.patch_size, self.patch_size)
        ).view(frame_count, patch_count, -1)
        hidden_states = self.layernorm_pre(hidden_states)
        for layer in self.encoder["layers"]:
            hidden_states = layer(hidden_states, cosines, signed_sines)
        # note (Yanchuan): every nine consecutive patches are one merged token.
        return self.merger(hidden_states).unflatten(0, (frame_count, -1))

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_positions: torch.Tensor,
        frame_grids: list[FrameGrid],
        *,
        device_turn: DeviceTurn | None = None,
        check_progress: ProgressCheck = always_go_on,
    ) -> list[torch.Tensor]:
        """One [merged tokens, out_hidden_size] tensor per frame, in input order. With a shared device_turn, every group of passes waits for its turn and for its own end. check_progress runs before a group is prepared and once more when its turn has come."""
        is_shared = device_turn is not None and device_turn.is_shared
        if is_shared:
            turn = device_turn.lock
            patch_limit = min(self.max_patches_per_forward, MAX_PATCHES_PER_TURN)
            max_passes = MAX_PASSES_PER_TURN
        else:
            turn = nullcontext()
            patch_limit = self.max_patches_per_forward
            max_passes = 1
        device = self.embeddings["patch_embedding"].weight.device
        patch_counts = [grid.patch_rows * grid.patch_columns for grid in frame_grids]
        frame_pixels = pixel_values.split(patch_counts)
        patch_starts = [0, *accumulate(patch_counts)]
        frame_positions = patch_positions.split(patch_counts)
        frame_indices_by_patch_count: dict[int, list[int]] = {}
        for frame_index, patch_count in enumerate(patch_counts):
            frame_indices_by_patch_count.setdefault(patch_count, []).append(frame_index)
        angle_sizes = [share * (self.head_size // 32) for share in (4, 6, 6)]
        inverse_frequencies = [
            1.0
            / self.rope_theta
            ** (torch.arange(size, dtype=torch.float32, device=device) / size)
            for size in angle_sizes
        ]
        # note (Yanchuan): a pass takes frames of one patch count, and a group is passes that share a turn, so pictures of many sizes do not wait for a turn each.
        groups: list[list[list[int]]] = []
        group_patch_count = 0
        for patch_count, frame_indices in frame_indices_by_patch_count.items():
            # note (Yanchuan): a frame larger than the limit runs alone
            frames_per_forward = max(1, patch_limit // patch_count)
            for start in range(0, len(frame_indices), frames_per_forward):
                batch_indices = frame_indices[start : start + frames_per_forward]
                pass_patch_count = patch_count * len(batch_indices)
                if (
                    groups
                    and len(groups[-1]) < max_passes
                    and group_patch_count + pass_patch_count <= patch_limit
                ):
                    groups[-1].append(batch_indices)
                    group_patch_count += pass_patch_count
                else:
                    groups.append([batch_indices])
                    group_patch_count = pass_patch_count
        frame_features: dict[int, torch.Tensor] = {}
        for group in groups:
            check_progress()
            # note (Yanchuan): all of this happens before the turn, because a plain lock lets the language model in only if there is work between two turns.
            pass_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for batch_indices in group:
                positions = torch.stack([frame_positions[i] for i in batch_indices]).to(
                    device
                )
                angles = torch.cat(
                    [
                        positions[..., axis, None].float() * inverse_frequencies[axis]
                        for axis in range(3)
                    ],
                    dim=-1,
                )
                # note (Yanchuan): [frames, 1 head, patches, head size]
                angles = torch.cat([angles, angles], dim=-1).unsqueeze(1)
                signed_sines = angles.sin()
                signed_sines[..., ::2].neg_()
                first_index, last_index = batch_indices[0], batch_indices[-1]
                if last_index - first_index + 1 == len(batch_indices):
                    # note (Yanchuan): the frames of a video follow each other, so nothing has to be joined.
                    patches = pixel_values[
                        patch_starts[first_index] : patch_starts[last_index + 1]
                    ]
                else:
                    patches = torch.cat([frame_pixels[i] for i in batch_indices])
                pass_inputs.append((patches, angles.cos(), signed_sines))
            with turn:
                check_progress()
                for batch_indices, inputs in zip(group, pass_inputs, strict=True):
                    frame_features.update(
                        zip(batch_indices, self.encode_pass(*inputs).unbind(0))
                    )
                if is_shared and has_device_streams(device):
                    # note (Yanchuan): the calls above only queued the work, and the turn is for the time it runs.
                    torch.get_device_module(device).current_stream(device).synchronize()
                else:
                    pass
        return [frame_features[i] for i in range(len(frame_grids))]


def load_vision_encoder(
    checkpoint_directory: Path, *, device: torch.device, dtype: torch.dtype
) -> OnevisionEncoder:
    """Build the encoder and read only the vision weights of the checkpoint."""
    config = LlavaOnevision25Config.from_pretrained(checkpoint_directory)
    encoder = load_module(
        OnevisionEncoder(config.vision_config),
        str(checkpoint_directory),
        prefix="model.visual.",
        device=device,
        dtype=dtype,
        local_files_only=True,
    )
    # note (Yanchuan): a caller outside inference mode would otherwise keep the graph of every layer.
    return encoder.requires_grad_(False)


def encode_visuals(
    encoder: OnevisionEncoder,
    visuals_by_request: list[list[VisualInput]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    device_turn: DeviceTurn | None = None,
    check_progress: ProgressCheck = always_go_on,
) -> list[list[torch.Tensor]]:
    """Encode the visuals of several requests together; returns, for each request, one CPU tensor per frame in input order."""
    visuals = list(chain.from_iterable(visuals_by_request))
    # note (Yanchuan): a single call that moves and converts would convert on this thread, which has one torch thread once the engine is loaded, so the device converts instead, one visual at a time to hold only one float32 copy.
    if len(visuals) == 1:
        pixel_values = visuals[0].pixel_values.to(device).to(dtype)
    else:
        pixel_values = torch.cat(
            [visual.pixel_values.to(device).to(dtype) for visual in visuals]
        )
    with torch.inference_mode():
        features = iter(
            encoder(
                pixel_values,
                torch.cat([visual.patch_positions for visual in visuals]),
                [grid for visual in visuals for grid in visual.frame_grids],
                device_turn=device_turn,
                check_progress=check_progress,
            )
        )
    check_progress()
    embeddings_by_request: list[list[torch.Tensor]] = []
    for request_visuals in visuals_by_request:
        frame_count = sum(len(visual.frame_grids) for visual in request_visuals)
        request_features = list(islice(features, frame_count))
        # note (Yanchuan): one transfer per request. Its frames then share memory with each other and with no other request, which could otherwise not be freed while this one runs.
        if len(request_features) == 1:
            # note (Yanchuan): on a CPU, a plain move would hand out a view of the whole batch.
            packed = request_features[0].to("cpu", copy=True)
        else:
            packed = torch.cat(request_features).to("cpu")
        embeddings_by_request.append(
            list(packed.split([len(features) for features in request_features]))
        )
    return embeddings_by_request
