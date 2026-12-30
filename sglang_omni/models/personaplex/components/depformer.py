# SPDX-License-Identifier: Apache-2.0
"""The depth transformer: one frame's 8 agent codebooks, one step each.

Every step has its own projection, gating and output head (weights_per_step
in the reference); the norms are shared. Attention runs over the steps of the
same frame only, so each layer's K/V cache is one buffer sized to the frame's
steps, written in place and re-made every frame.
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional

from sglang_omni.models.personaplex.architecture import (
    AUDIO_CARD,
    DEPFORMER,
    TEXT_CARD,
    DepformerSpec,
)
from sglang_omni.models.personaplex.components.depformer_kernels import (
    SUPPORTED_DTYPES,
    fused_rms_norm_f32,
    fused_silu_gate,
)
from sglang_omni.models.personaplex.sampling import AudioTokenSampler
from sglang_omni.platforms import current_platform


def rms_norm_f32(x: torch.Tensor, alpha: torch.Tensor, eps: float) -> torch.Tensor:
    """x * alpha / sqrt(eps + mean(x²)) computed in float32, as the checkpoint
    was trained (rms_norm_f32: eps inside the root, not the usual outside)."""
    x_f32 = x.float()
    variance = eps + x_f32.pow(2).mean(dim=-1, keepdim=True)
    return (x_f32 * (alpha.float() * torch.rsqrt(variance))).to(x.dtype)


def silu_gate(gate_up: torch.Tensor) -> torch.Tensor:
    """Round SiLU to the projection dtype before multiplying by the up projection."""
    gate, up = gate_up.chunk(2, dim=-1)
    return functional.silu(gate) * up


def packed_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply by a weight in the layout of SGLang's AMX kernels."""
    return torch.ops.sgl_kernel.weight_packed_linear(x, weight, None, True)


class DepformerLayer(nn.Module):
    def __init__(self, spec: DepformerSpec) -> None:
        super().__init__()
        self.spec = spec
        self.linear = functional.linear
        self.can_fuse_pointwise: bool = (
            current_platform.is_cuda()
            and spec.dim == DEPFORMER.dim
            and spec.ffn_hidden == DEPFORMER.ffn_hidden
        )
        dim, steps, ffn = spec.dim, spec.steps, spec.ffn_hidden
        self.in_proj_weight = nn.Parameter(torch.empty(steps, 3 * dim, dim))
        self.out_proj_weight = nn.Parameter(torch.empty(steps, dim, dim))
        self.norm1_alpha = nn.Parameter(torch.ones(dim))
        self.norm2_alpha = nn.Parameter(torch.ones(dim))
        self.gate_in_weight = nn.Parameter(torch.empty(steps, 2 * ffn, dim))
        self.gate_out_weight = nn.Parameter(torch.empty(steps, dim, ffn))

    def step(
        self, x_BD: torch.Tensor, step: int, cache_2BHSD: torch.Tensor
    ) -> torch.Tensor:
        """One step; cache_2BHSD holds this frame's keys and values, slot per step."""
        spec = self.spec
        can_fuse_pointwise = (
            self.can_fuse_pointwise and x_BD.is_cuda and x_BD.dtype in SUPPORTED_DTYPES
        )
        normalize_hidden_states = (
            fused_rms_norm_f32 if can_fuse_pointwise else rms_norm_f32
        )
        activate_gate = fused_silu_gate if can_fuse_pointwise else silu_gate
        h = normalize_hidden_states(x_BD, self.norm1_alpha, spec.rms_norm_eps)
        qkv = self.linear(h, self.in_proj_weight[step])
        q, k, v = rearrange(qkv, "b (p h d) -> p b h d", p=3, h=spec.num_heads)
        cache_2BHSD[0, :, :, step] = k
        cache_2BHSD[1, :, :, step] = v
        attn = functional.scaled_dot_product_attention(
            q[:, :, None],
            cache_2BHSD[0, :, :, : step + 1],
            cache_2BHSD[1, :, :, : step + 1],
        )
        x_BD = x_BD + self.linear(
            rearrange(attn, "b h 1 d -> b (h d)"), self.out_proj_weight[step]
        )

        h = normalize_hidden_states(x_BD, self.norm2_alpha, spec.rms_norm_eps)
        gate_up = self.linear(h, self.gate_in_weight[step])
        return x_BD + self.linear(activate_gate(gate_up), self.gate_out_weight[step])


class Depformer(nn.Module):
    def __init__(self, spec: DepformerSpec = DEPFORMER) -> None:
        super().__init__()
        self.spec = spec
        self.linear = functional.linear
        # Note (edwardzh): Shared temporal input lets projections run before sampling.
        self.depformer_in_weight = nn.Parameter(
            torch.empty(spec.steps, spec.dim, spec.input_dim)
        )
        self.depformer_text_emb = nn.Embedding(TEXT_CARD + 1, spec.dim)
        # Note (wilsonzheng0327): The last codebook is never an input.
        self.depformer_emb = nn.ModuleList(
            nn.Embedding(AUDIO_CARD + 1, spec.dim) for _ in range(spec.steps - 1)
        )
        self.layers = nn.ModuleList(
            DepformerLayer(spec) for _ in range(spec.num_layers)
        )
        self.linears = nn.ModuleList(
            nn.Linear(spec.dim, AUDIO_CARD, bias=False) for _ in range(spec.steps)
        )

    def create_key_value_caches(
        self, hidden_states: torch.Tensor
    ) -> list[torch.Tensor]:
        return [
            hidden_states.new_empty(
                2,
                hidden_states.shape[0],
                self.spec.num_heads,
                self.spec.steps,
                self.spec.head_dim,
            )
            for _ in self.layers
        ]

    @torch.inference_mode()
    def warmup_pointwise(self) -> None:
        """Compile the inference kernels for all batch sizes before accepting requests."""
        hidden_states_dtype = self.depformer_in_weight.dtype
        if (
            self.depformer_in_weight.is_cuda
            and hidden_states_dtype in SUPPORTED_DTYPES
            and any(layer.can_fuse_pointwise for layer in self.layers)
        ):
            normalization_weights = {
                alpha.dtype: alpha
                for layer in self.layers
                for alpha in (layer.norm1_alpha, layer.norm2_alpha)
            }
            for alpha in normalization_weights.values():
                for batch_size in (1, 4, 8, 16):
                    hidden_states = torch.zeros(
                        batch_size,
                        self.spec.dim,
                        device=self.depformer_in_weight.device,
                        dtype=hidden_states_dtype,
                    )
                    fused_rms_norm_f32(hidden_states, alpha, self.spec.rms_norm_eps)
            fused_silu_gate(
                torch.zeros(
                    1,
                    2 * self.spec.ffn_hidden,
                    device=self.depformer_in_weight.device,
                    dtype=hidden_states_dtype,
                )
            )
        else:
            pass

    def generate(
        self,
        text_token_B: torch.Tensor,
        transformer_out_BD: torch.Tensor,
        forced_BK: torch.Tensor,
        sample: AudioTokenSampler,
        *,
        key_value_caches: list[torch.Tensor] | None = None,
        output_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Spell out one frame of agent codes.

        Args:
            text_token_B: the frame's sampled text token.
            transformer_out_BD: the temporal transformer's normalised output.
            forced_BK: [B, steps] codes to keep instead of sampling, -1
                where the step is free. A forced code still conditions the
                steps after it, as teacher forcing does in the reference.
            sample: [B, card] float logits → [B] ids.
            key_value_caches: Preallocated per-layer caches reused during generation.
            output_codes: Preallocated [B, steps] result overwritten by this call.
        """
        spec = self.spec
        caches = (
            self.create_key_value_caches(transformer_out_BD)
            if key_value_caches is None
            else key_value_caches
        )
        step_inputs_BSD = self.linear(
            transformer_out_BD, self.depformer_in_weight.flatten(0, 1)
        ).unflatten(-1, (spec.steps, spec.dim))
        previous = text_token_B
        codes = []
        for step in range(spec.steps):
            token_emb = (
                self.depformer_text_emb(previous)
                if step == 0
                else self.depformer_emb[step - 1](previous)
            )
            x = step_inputs_BSD[:, step] + token_emb
            for layer, cache in zip(self.layers, caches, strict=True):
                x = layer.step(x, step, cache)
            sampled = sample(self.linear(x, self.linears[step].weight).float())
            forced = forced_BK[:, step]
            previous = torch.where(forced >= 0, forced, sampled)
            codes.append(previous)
        if output_codes is None:
            return torch.stack(codes, dim=1)
        else:
            return torch.stack(codes, dim=1, out=output_codes)

    @torch.no_grad()
    def pack_weights(self) -> None:
        """Repack the loaded weights in place for SGLang's AMX kernels.

        Unpacked, PyTorch reorders every weight again on every step.
        """
        stacked_weights = [self.depformer_in_weight]
        for layer in self.layers:
            stacked_weights += [
                layer.in_proj_weight,
                layer.out_proj_weight,
                layer.gate_in_weight,
                layer.gate_out_weight,
            ]
        step_weights = [linear.weight for linear in self.linears]
        for stacked_weight in stacked_weights:
            step_weights += stacked_weight.unbind(0)
        for weight in step_weights:
            weight.copy_(torch.ops.sgl_kernel.convert_weight_packed(weight))
        for module in (self, *self.layers):
            module.linear = packed_linear

    def load_reference_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load depformer* / linears.* tensors in the checkpoint's names.

        Per-step tensors are stacked along a leading step axis; a checkpoint
        with more steps than we run (16 vs 8) simply has its tail ignored.
        """
        spec = self.spec
        state: dict[str, torch.Tensor] = {
            "depformer_in_weight": torch.stack(
                [weights[f"depformer_in.{step}.weight"] for step in range(spec.steps)]
            )
        }
        for step in range(spec.steps):
            state[f"linears.{step}.weight"] = weights[f"linears.{step}.weight"]
        for step in range(spec.steps - 1):
            state[f"depformer_emb.{step}.weight"] = weights[
                f"depformer_emb.{step}.weight"
            ]
        state["depformer_text_emb.weight"] = weights["depformer_text_emb.weight"]
        for index in range(spec.num_layers):
            source = f"depformer.layers.{index}"
            target = f"layers.{index}"
            in_proj = weights[f"{source}.self_attn.in_proj_weight"]
            out_proj = weights[f"{source}.self_attn.out_proj.weight"]
            state[f"{target}.in_proj_weight"] = in_proj.view(
                -1, 3 * spec.dim, spec.dim
            )[: spec.steps]
            state[f"{target}.out_proj_weight"] = out_proj.view(-1, spec.dim, spec.dim)[
                : spec.steps
            ]
            state[f"{target}.norm1_alpha"] = weights[f"{source}.norm1.alpha"].reshape(
                -1
            )
            state[f"{target}.norm2_alpha"] = weights[f"{source}.norm2.alpha"].reshape(
                -1
            )
            state[f"{target}.gate_in_weight"] = torch.stack(
                [
                    weights[f"{source}.gating.{s}.linear_in.weight"]
                    for s in range(spec.steps)
                ]
            )
            state[f"{target}.gate_out_weight"] = torch.stack(
                [
                    weights[f"{source}.gating.{s}.linear_out.weight"]
                    for s in range(spec.steps)
                ]
            )
        self.load_state_dict(state, strict=True)
        if (
            current_platform.is_cpu()
            and self.depformer_in_weight.dtype == torch.bfloat16
        ):
            self.pack_weights()
        else:
            pass


__all__ = [
    "Depformer",
    "DepformerLayer",
    "packed_linear",
    "rms_norm_f32",
    "silu_gate",
]
