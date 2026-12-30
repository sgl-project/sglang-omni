# SPDX-License-Identifier: Apache-2.0
"""Temporal MTP 16-codebook inference. Eager and SGLang share the four stage definitions."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Weights(nn.Module):
    """Expose named safetensors as graph initializers without a training model."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name.replace(".", "__"), value)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.get_buffer(name.replace(".", "__"))

    def linear(self, x: torch.Tensor, name: str, bias: bool = False) -> torch.Tensor:
        return F.linear(
            x, self[name + ".weight"], self[name + ".bias"] if bias else None
        )

    def norm(self, x: torch.Tensor, name: str, eps: float = 1e-6) -> torch.Tensor:
        return (
            x
            * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
            * self[name + ".weight"]
        )

    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        dim: int,
        groups: int,
    ) -> torch.Tensor:
        return attend(q, k, v, mask, dim, groups)

    def prepare_mask(
        self, mask: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return mask

    def gated(self, x: torch.Tensor, gate: str, up: str) -> torch.Tensor:
        return F.silu(self.linear(x, gate)) * self.linear(x, up)

    def transformer(
        self,
        x: torch.Tensor,
        prefix: str,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bias: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv: tuple[torch.Tensor, ...],
        *,
        decoder: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Pre-norm transformer shared by the Talker and waveform decoder."""
        b, t = x.shape[:2]
        dim, heads, eps = (64, 16, 1e-5) if decoder else (128, 8, 1e-6)
        attn = prefix + ".self_attn."
        z = self.norm(x, prefix + ".input_layernorm", eps)
        q = self.linear(z, attn + "q_proj").reshape(b, t, 16, dim)
        k = self.linear(z, attn + "k_proj").reshape(b, t, heads, dim)
        v = self.linear(z, attn + "v_proj").reshape(b, t, heads, dim).transpose(1, 2)
        if not decoder:
            q, k = self.norm(q, attn + "q_norm"), self.norm(k, attn + "k_norm")
        else:
            pass
        q = rotate(q.transpose(1, 2), cos, sin, dim // 2)
        k = rotate(k.transpose(1, 2), cos, sin, dim // 2)
        k = torch.cat((kv[0], k), 2)
        v = torch.cat((kv[1], v), 2)
        if decoder:
            k, v = k[:, :, -72:], v[:, :, -72:]
        else:
            pass
        z = self.linear(
            self.attention(q, k, v, bias, dim, 16 // heads), attn + "o_proj"
        )
        if decoder:
            z = z * self[prefix + ".self_attn_layer_scale.scale"]
        else:
            pass
        x = x + z
        z = self.norm(x, prefix + ".post_attention_layernorm", eps)
        mlp = prefix + ".mlp."
        z = self.linear(
            self.gated(z, mlp + "gate_proj", mlp + "up_proj"),
            mlp + "down_proj",
        )
        if decoder:
            z = z * self[prefix + ".mlp_layer_scale.scale"]
        else:
            pass
        return x + z, k, v


def rotate(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, half: int
) -> torch.Tensor:
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    dim: int,
    groups: int,
) -> torch.Tensor:
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    else:
        pass
    scores = (q @ k.transpose(-1, -2)) * (dim**-0.5)
    out = (scores + bias).softmax(-1) @ v
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], 16 * dim)


class TextEmbedding(Weights):
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(ids, self["model.text_embedding.weight"]).float()
        return self.linear(
            F.silu(self.linear(x, "text_projection.linear_fc1", True)),
            "text_projection.linear_fc2",
            True,
        )


class Talker(Weights):
    def forward(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # note (SolarisAdams): All three position tracks are identical for audio-only text synthesis.
        cos, sin = cos[:, :1], sin[:, :1]
        seq = x.shape[1]
        offsets = torch.arange(seq, device=x.device) + past[0].shape[2]
        blocked = (
            torch.arange(bias.shape[-1], device=x.device)[None, :] > offsets[:, None]
        )
        bias = self.prepare_mask(bias + blocked.to(x.dtype) * -1e4)
        cache = []
        for i in range(28):
            x, k, v = self.transformer(
                x, f"model.layers.{i}", cos, sin, bias, past[2 * i : 2 * i + 2]
            )
            cache.extend((k, v))
        x = self.norm(x, "model.norm")
        return x, self.linear(x, "codec_head"), *cache


def temporal_rotate(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)


class Temporal(Weights):
    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        dim: int,
        groups: int,
    ) -> torch.Tensor:
        z = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(groups, 1),
            v.repeat_interleave(groups, 1),
            attn_mask=mask,
        )
        return z.transpose(1, 2).reshape(q.shape[0], q.shape[2], 16 * dim)

    def layer(
        self,
        h: torch.Tensor,
        idx: int,
        code: torch.Tensor | None,
        extra: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        past: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        p = f"mtp.shared.{idx}." if idx < 4 else f"mtp.residual.{idx - 4}."
        e = (
            torch.zeros_like(h)
            if code is None
            else F.embedding(code, self[p + "embedding.weight"])
        )
        if extra is not None:
            e = e + extra
        else:
            pass
        h = h + self.linear(
            torch.cat((self.norm(e, p + "e_norm"), self.norm(h, p + "h_norm")), -1),
            p + "merge",
        )
        b, t = h.shape[:2]
        a = p + "attn."
        q, k, v, g = self.linear(self.norm(h, p + "attn_norm"), a + "qkvg").split(
            (2048, 1024, 1024, 2048), -1
        )
        q = self.norm(q.reshape(b, t, 16, 128), a + "q_norm").transpose(1, 2)
        k = self.norm(k.reshape(b, t, 8, 128), a + "k_norm").transpose(1, 2)
        v = v.reshape(b, t, 8, 128).transpose(1, 2)
        q, k = temporal_rotate(q, cos, sin), temporal_rotate(k, cos, sin)
        if past:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        else:
            pass
        z = self.attention(q, k, v, mask, 128, 2)
        h = h + self.linear(z * g.sigmoid(), a + "out")
        z = self.norm(h, p + "ffn_norm")
        h = h + self.linear(self.gated(z, p + "gate", p + "up"), p + "down")
        return h, k, v


class Prefix(Temporal):
    def forward(
        self,
        hidden: torch.Tensor,
        pos: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h = self.linear(hidden, "mtp.hidden_projection")
        mask = (pos[:, None, :] <= pos[:, :, None])[:, None]
        cache = []
        for i in range(19):
            h, k, v = self.layer(h, i, None, None, cos[:, None], sin[:, None], mask, ())
            cache.extend((k, v))
        return tuple(cache)


class Acoustic(Temporal):
    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        decoder: WaveDecoder,
        feedback_codebooks: int,
    ) -> None:
        super().__init__(tensors)
        self.decoder = decoder
        self.feedback_codebooks = feedback_codebooks

    def forward(
        self,
        hidden: torch.Tensor,
        codec0: torch.Tensor,
        detail: torch.Tensor,
        inv_temp: torch.Tensor,
        gumbel: torch.Tensor,
        pos: torch.Tensor,
        previous: torch.Tensor,
        valid: torch.Tensor,
        frame: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h = self.linear(hidden, "mtp.hidden_projection")
        extra = self.linear(detail, "mtp.detail_projection")
        visible = (previous <= pos) & valid
        mask = torch.cat((visible, torch.ones_like(pos, dtype=torch.bool)), 1)[
            :, None, None
        ]
        mask = self.prepare_mask(mask)
        cache = []
        codes = [codec0]
        main = torch.zeros_like(detail)
        side = torch.zeros_like(detail)
        for i in range(19):
            h, k, v = self.layer(
                h,
                i,
                codes[-1],
                extra if i == 0 else None,
                cos[:, None],
                sin[:, None],
                mask,
                past[2 * i : 2 * i + 2],
            )
            cache.extend((k, v))
            if i >= 4:
                j = i - 4
                z = self.norm(h, f"mtp.residual.{j}.final_norm")
                values, ids = self.linear(z, f"mtp.heads.{j}").topk(50, -1)
                pick = (values * inv_temp.unsqueeze(-1) + gumbel[:, j : j + 1]).argmax(
                    -1, keepdim=True
                )
                code = ids.gather(-1, pick).squeeze(-1)
                codes.append(code)
                emb = F.embedding(code, self[f"feedback.embeddings.{j}.weight"])
                if j + 1 < self.feedback_codebooks:
                    main = main + emb
                else:
                    side = side + emb
            else:
                pass
        full = torch.stack(codes, -1)
        feedback = F.embedding(codec0, self["model.codec_embedding.weight"]) + main
        wave, *state = self.decoder(full, frame, bias, past[38:])
        return full, feedback, side, wave, *cache, *state


class WaveDecoder(Weights):
    """One causal 12.5 Hz frame. All KV, conv and overlap state belongs to the caller."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        tensors = dict(tensors)
        for part, n in (("rvq_first", 1), ("rvq_rest", 15)):
            p = "quantizer." + part + ".vq.layers."
            tables = []
            for i in range(n):
                key = p + str(i) + "._codebook."
                count = tensors.pop(key + "cluster_usage").clamp_min(1e-5)
                tables.append(tensors.pop(key + "embedding_sum") / count[:, None])
            tensors[part] = torch.cat(tables)
        # note (SolarisAdams): Replace strided ConvTranspose with a zero-inserted convolution.
        transposed = [f"upsample.{i}.0.conv.weight" for i in range(2)]
        transposed.extend(f"decoder.{i}.block.1.conv.weight" for i in range(1, 5))
        for key in transposed:
            tensors[key] = tensors[key].transpose(0, 1).flip(-1).contiguous()
        super().__init__(tensors)
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, 64, 2).float() / 64))
        self.register_buffer("offsets", torch.arange(15) * 2048)

    def conv(
        self, x: torch.Tensor, p: str, dilation: int = 1, groups: int = 1
    ) -> torch.Tensor:
        return F.conv1d(
            x, self[p + ".weight"], self[p + ".bias"], dilation=dilation, groups=groups
        )

    def upsample(self, x: torch.Tensor, p: str, rate: int) -> torch.Tensor:
        weight = self[p + ".weight"]
        up = F.pad(x.unsqueeze(-1), (0, rate - 1)).flatten(-2)[:, :, : 1 - rate]
        return F.conv1d(up, weight, self[p + ".bias"], padding=weight.shape[-1] - 1)

    def snake(self, x: torch.Tensor, p: str) -> torch.Tensor:
        a = self[p + ".alpha"].exp()[None, :, None]
        b = (-self[p + ".beta"]).exp()[None, :, None]
        return x + (x * a).sin().square() * b

    def forward(
        self,
        codes: torch.Tensor,
        frame: torch.Tensor,
        bias: torch.Tensor,
        states: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        first = F.embedding(codes[:, :, 0], self["rvq_first"])
        rest = F.embedding(codes[:, :, 1:] + self.offsets, self["rvq_rest"]).sum(2)
        x = F.conv1d(
            first.transpose(1, 2), self["quantizer.rvq_first.output_proj.weight"]
        )
        x = x + F.conv1d(
            rest.transpose(1, 2), self["quantizer.rvq_rest.output_proj.weight"]
        )
        kv, convs, overlaps = [], [], []

        def causal(
            value: torch.Tensor, p: str, dilation: int = 1, groups: int = 1
        ) -> torch.Tensor:
            old = states[16 + len(convs)]
            joined = torch.cat((old, value), -1)
            convs.append(joined[:, :, -old.shape[-1] :])
            return self.conv(joined, p, dilation, groups)

        x = causal(x, "pre_conv.conv").transpose(1, 2)
        x = self.linear(x, "pre_transformer.input_proj", True)
        angle = frame[:, :, None] * self.freq
        angle = torch.cat((angle, angle), -1)[:, None]
        cos, sin = angle.cos(), angle.sin()
        for i in range(8):
            x, k, v = self.transformer(
                x,
                f"pre_transformer.layers.{i}",
                cos,
                sin,
                bias,
                states[2 * i : 2 * i + 2],
                decoder=True,
            )
            kv.extend((k, v))
        x = self.norm(x, "pre_transformer.norm", 1e-5)
        x = self.linear(x, "pre_transformer.output_proj", True).transpose(1, 2)
        for i in range(2):
            p = f"upsample.{i}."
            x = self.upsample(x, p + "0.conv", 2)
            p += "1."
            z = causal(x, p + "dwconv.conv", groups=1024).transpose(1, 2)
            z = F.layer_norm(
                z, (1024,), self[p + "norm.weight"], self[p + "norm.bias"], 1e-6
            )
            z = self.linear(
                F.gelu(self.linear(z, p + "pwconv1", True)), p + "pwconv2", True
            )
            x = x + (z * self[p + "gamma"]).transpose(1, 2)
        x = causal(x, "decoder.0.conv")
        for i, rate in enumerate((8, 5, 4, 3)):
            p = f"decoder.{i + 1}.block."
            x = self.upsample(self.snake(x, p + "0"), p + "1.conv", rate)
            # note (SolarisAdams): Overlap carries samples from the preceding frame without a second bias.
            overlaps.append(x[:, :, -rate:] - self[p + "1.conv.bias"][None, :, None])
            x = torch.cat((x[:, :, :rate] + states[33 + i], x[:, :, rate:-rate]), -1)
            for j, dilation in enumerate((1, 3, 9)):
                r = p + str(j + 2) + "."
                z = causal(self.snake(x, r + "act1"), r + "conv1.conv", dilation)
                x = x + self.conv(self.snake(z, r + "act2"), r + "conv2.conv")
        wave = causal(self.snake(x, "decoder.5"), "decoder.6.conv")
        return wave.flatten(1).clamp(-1, 1), *kv, *convs, *overlaps
