# SPDX-License-Identifier: Apache-2.0
"""MTP on SGLang SRT kernels with bounded, stage-local CUDA graphs."""

import torch
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from torch.nn import functional as F

from sglang_omni.models.llada3_live.talker.graphs import Acoustic, Talker, WaveDecoder


class SRTLayers:
    """SRT BF16 decode layers. Keep residuals, RoPE and waveform synthesis in FP32."""

    def prepare_srt(self) -> None:
        self.act = SiluAndMul()
        self.norms = torch.nn.ModuleDict()
        for key, value in list(self.named_buffers(recurse=False)):
            name = key.replace("__", ".")
            if not name.endswith(".weight"):
                continue
            else:
                pass
            if value.ndim == 1:
                norm = RMSNorm(value.numel(), eps=1e-6)
                norm.weight = torch.nn.Parameter(value.bfloat16(), requires_grad=False)
                self.norms[key] = norm
                delattr(self, key)
            elif "gate_proj.weight" in name or name.endswith(".gate.weight"):
                other = key.replace("gate_proj", "up_proj").replace(
                    "__gate__", "__up__"
                )
                setattr(self, key, torch.cat((value, getattr(self, other))).bfloat16())
                delattr(self, other)
            elif (
                value.ndim == 2
                and "embedding" not in name
                and "up_proj" not in name
                and not name.endswith(".up.weight")
            ):
                setattr(self, key, value.bfloat16())
            else:
                pass

    def norm(self, x: torch.Tensor, name: str, eps: float = 1e-6) -> torch.Tensor:
        norm = self.norms[(name + ".weight").replace(".", "__")]
        return norm(x.reshape(-1, x.size(-1)).contiguous().bfloat16()).view_as(x)

    def linear(self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
        w = self[name + ".weight"]
        return F.linear(x.to(w.dtype), w).float()

    def gated(self, x: torch.Tensor, gate: str, up: str) -> torch.Tensor:
        return self.act(F.linear(x.bfloat16(), self[gate + ".weight"]))

    def prepare_mask(
        self, mask: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if mask.size(-2) != 1:
            return mask
        else:
            pass
        b = mask.size(0)
        # note (SolarisAdams): The scheduler left-pads KV. Compact valid positions for each request into SRT's page-size-one index vector without any host synchronization.
        valid = mask if mask.dtype == torch.bool else mask == 0
        valid = valid.reshape(b, -1)
        indptr = F.pad(valid.int().sum(1).cumsum(0, dtype=torch.int32), (1, 0))
        indices = torch.argsort(
            valid.flatten().int(), descending=True, stable=True
        ).int()
        return indptr, indices

    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        dim: int,
        groups: int,
    ) -> torch.Tensor:
        if q.size(2) != 1:
            return super().attention(q.float(), k.float(), v.float(), mask, dim, groups)
        else:
            pass
        b, heads, _, _ = q.shape
        indptr, indices = mask
        query = q.squeeze(2).contiguous().bfloat16()

        def tokens(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(-1, x.size(1), dim).contiguous().bfloat16()

        out = torch.empty_like(query)
        splits = 4
        scratch = torch.empty(
            (b, heads, splits, dim), device=q.device, dtype=torch.float32
        )
        lse = torch.empty((b, heads, splits), device=q.device, dtype=torch.float32)
        count = torch.full((b,), splits, device=q.device, dtype=torch.int32)
        decode_attention_fwd(
            query,
            tokens(k),
            tokens(v),
            out,
            indptr,
            indices,
            scratch,
            lse,
            count,
            splits,
            dim**-0.5,
            1.0,
            1.0,
        )
        return out.view(b, 1, -1)


class SRTTalker(SRTLayers, Talker):
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        super().__init__(tensors)
        self.prepare_srt()

    def forward(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        hidden, logits, *kv = super().forward(x, bias, cos, sin, *past)
        return hidden.float(), logits, *kv


class SRTAcoustic(SRTLayers, Acoustic):
    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        decoder: WaveDecoder,
        feedback_codebooks: int,
    ) -> None:
        super().__init__(tensors, decoder, feedback_codebooks)
        self.prepare_srt()


def srt_classes(device: torch.device) -> dict[str, type[torch.nn.Module]]:
    if torch.device(device).type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("SGLang MTP requires a BF16-capable NVIDIA GPU")
    else:
        pass
    return {"talker": SRTTalker, "acoustic": SRTAcoustic}
