# SPDX-License-Identifier: LicenseRef-AVTR-1-Community
# The AVTR-1 motion model, written from a specification of the network the AVTR-1 checkpoint (Goodsize, AVTR-1 Community License) carries.
# This file is a Derivative of AVTR-1 under that license; see LICENSE-AVTR-1 in this directory.

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

MOTION_FEATURES = 42
CHUNK_FRAMES = 5
PAST_FRAMES = 75
FUTURE_FRAMES = 5
AUDIO_FRAMES = PAST_FRAMES + CHUNK_FRAMES + FUTURE_FRAMES
LATENT_DIM = 512
NUM_LAYERS = 18
NUM_HEADS = 8
HEAD_DIM = LATENT_DIM // NUM_HEADS
AUDIO_DIM = 1024
KEYPOINT_CONDITION_FEATURES = 3 + 63 + 63
# Note (Junnan Li): the last five frames of the motion history are attended apart from the seventy before them.
PAST_CONTEXT_FRAMES = PAST_FRAMES - CHUNK_FRAMES
FINAL_GROUP_SIZES = (36, 109, 219, 148)
ROUTES = 4


class QueryKeyNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_weight = nn.Parameter(torch.zeros(NUM_HEADS, 1, HEAD_DIM))
        self.k_weight = nn.Parameter(torch.zeros(NUM_HEADS, 1, HEAD_DIM))


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + 1e-6)).to(
        x.dtype
    ) * (1 + weight)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-second, first], dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, *, use_gate: bool) -> None:
        super().__init__()
        self.to_q = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.to_k = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.to_v = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.to_gate = nn.Linear(LATENT_DIM, LATENT_DIM) if use_gate else None
        self.proj = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.norm = QueryKeyNorm()

    def heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (NUM_HEADS, HEAD_DIM)).transpose(1, 2)

    def keys_values(
        self, context: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = context.shape[1]
        keys = rms_norm(self.heads(self.to_k(context)), self.norm.k_weight)
        return rotate(keys, cos[:length], sin[:length]), self.heads(self.to_v(context))

    def attend(
        self,
        x: torch.Tensor,
        keys_values: tuple[torch.Tensor, torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        length = x.shape[1]
        queries = rms_norm(self.heads(self.to_q(x)), self.norm.q_weight)
        queries = rotate(queries, cos[:length], sin[:length])
        keys, values = keys_values
        out = F.scaled_dot_product_attention(queries, keys, values).transpose(1, 2)
        if self.to_gate is not None:
            out = out * torch.sigmoid(self.to_gate(x)).unflatten(
                -1, (NUM_HEADS, HEAD_DIM)
            )
        else:
            pass
        return self.proj(out.flatten(2))

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        return self.attend(x, self.keys_values(x, cos, sin), cos, sin)


class AdaptiveNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adaln_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(LATENT_DIM, 2 * LATENT_DIM, bias=False)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        scale, shift = self.adaln_proj(time_embedding)[:, None].chunk(2, dim=-1)
        return (1 + scale) * F.layer_norm(x, (LATENT_DIM,)) + shift


class SinusoidalEmbedding(nn.Module):
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = LATENT_DIM // 2
        frequencies = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * (-math.log(10000) / (half - 1))
        )
        phase = (t.squeeze(-1) * 1000)[..., None] * frequencies
        return torch.cat([phase.sin(), phase.cos()], dim=-1)


class AudioEncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = Attention(use_gate=True)
        self.linear1 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.linear2 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.norm1 = nn.LayerNorm(LATENT_DIM)
        self.norm2 = nn.LayerNorm(LATENT_DIM)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), cos, sin)
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class AudioEncoder(nn.ModuleList):
    def __init__(self) -> None:
        super().__init__(
            [
                nn.LayerNorm(LATENT_DIM, elementwise_affine=False),
                AudioEncoderLayer(),
                AudioEncoderLayer(),
                nn.LayerNorm(LATENT_DIM, elementwise_affine=False),
            ]
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        first, *layers, last = self
        x = first(x)
        for layer in layers:
            x = layer(x, cos, sin)
        return last(x)


class AudioFusionGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_x = nn.Linear(AUDIO_DIM, LATENT_DIM)
        self.proj_y = nn.Linear(AUDIO_DIM, LATENT_DIM)
        self.ln_x = nn.LayerNorm(LATENT_DIM)
        self.ln_y = nn.LayerNorm(LATENT_DIM)
        self.gate = nn.Sequential(
            nn.Linear(2 * LATENT_DIM, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        speech, listen = audio.split(AUDIO_DIM, dim=-1)
        speech = self.ln_x(self.proj_x(speech))
        listen = self.ln_y(self.proj_y(listen))
        gate = torch.sigmoid(self.gate(torch.cat([speech, listen], dim=-1)))
        return speech * gate, listen * (1 - gate)


@dataclass(frozen=True)
class Conditions:
    """A chunk's conditions as the decoder layers read them, the keys and values of each layer's cross-attentions computed once for the chunk's four solver steps."""

    kp: torch.Tensor
    # Note (Junnan Li): per layer, the keys and values of the past, last-past, own-speech and other-speech cross-attentions.
    keys_values: list[tuple[tuple[torch.Tensor, torch.Tensor], ...]]


class DecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = Attention(use_gate=True)
        self.kp_cross = nn.Sequential(nn.GELU(), nn.Linear(LATENT_DIM, LATENT_DIM))
        self.multihead_attn_past = Attention(use_gate=False)
        self.multihead_attn_last_past = Attention(use_gate=False)
        self.multihead_attn_audio_self = Attention(use_gate=False)
        self.multihead_attn_audio_other = Attention(use_gate=False)
        self.linear1 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.linear2 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.adaln1 = AdaptiveNorm()
        self.adaln2 = AdaptiveNorm()
        self.adaln3 = AdaptiveNorm()

    def condition_keys_values(
        self,
        past_context: torch.Tensor,
        past_last: torch.Tensor,
        audio_self: torch.Tensor,
        audio_other: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return (
            self.multihead_attn_past.keys_values(past_context, cos, sin),
            self.multihead_attn_last_past.keys_values(past_last, cos, sin),
            self.multihead_attn_audio_self.keys_values(audio_self, cos, sin),
            self.multihead_attn_audio_other.keys_values(audio_other, cos, sin),
        )

    def forward(
        self,
        x: torch.Tensor,
        time_embedding: torch.Tensor,
        kp: torch.Tensor,
        keys_values: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """x holds the four guidance routes of a batch route after route: the motion history alone, with the own speech, with the other speech, with the identity; a route reads only its own condition, so the conditions it masks out are not computed."""
        batch = x.shape[0] // ROUTES
        x = x + self.self_attn(self.adaln1(x, time_embedding), cos, sin)
        modulated = self.adaln2(x, time_embedding)
        past_kv, last_kv, self_kv, other_kv = keys_values
        past = self.multihead_attn_last_past.attend(
            modulated, tuple(t.repeat(ROUTES, 1, 1, 1) for t in last_kv), cos, sin
        ) + self.multihead_attn_past.attend(
            modulated, tuple(t.repeat(ROUTES, 1, 1, 1) for t in past_kv), cos, sin
        )
        routes = past.split(batch)
        own = self.multihead_attn_audio_self.attend(
            modulated[batch : 2 * batch], self_kv, cos, sin
        )
        other = self.multihead_attn_audio_other.attend(
            modulated[2 * batch : 3 * batch], other_kv, cos, sin
        )
        x = x + torch.cat(
            [
                routes[0],
                routes[1] + own,
                routes[2] + other,
                routes[3] + self.kp_cross(kp),
            ]
        )
        return x + self.linear2(F.gelu(self.linear1(self.adaln3(x, time_embedding))))


class DecoderStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stack = nn.ModuleList(DecoderLayer() for _ in range(NUM_LAYERS))


class Rope(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.zeros(HEAD_DIM // 2), persistent=True)


class FinalLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight", torch.zeros(MOTION_FEATURES, LATENT_DIM))
        self.register_buffer("bias", torch.zeros(MOTION_FEATURES))
        # Note (Junnan Li): a block-diagonal matrix whose block for each group holds 1 / (frames * group size), so a chunk's squares summed over its frames become each group's mean square.
        self.register_buffer("rms_proj", torch.zeros(LATENT_DIM, LATENT_DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Note (Junnan Li): the squares of a chunk summed leave the range of fp16.
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            rms = (x.square().sum(dim=1) @ self.rms_proj).sqrt() + 1e-8
            return F.linear(x / rms[:, None], self.weight, self.bias)


class SplitLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight", torch.zeros(LATENT_DIM, LATENT_DIM))
        self.register_buffer("bias", torch.zeros(LATENT_DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class GestureDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rope = Rope()
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.Mish(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )
        self.quality_embed = nn.Sequential(
            SinusoidalEmbedding(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )
        self.input_projection = nn.Linear(MOTION_FEATURES, LATENT_DIM)
        self.cond_encoder_self = AudioEncoder()
        self.cond_encoder_other = AudioEncoder()
        self.audio_fusion_gate = AudioFusionGate()
        self.canon_projection = nn.Sequential(
            nn.Linear(KEYPOINT_CONDITION_FEATURES, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )
        self.seqTransDecoder = DecoderStack()
        self.split_layer = SplitLayer()
        self.last_layer = FinalLayer()

    def rotary(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            AUDIO_FRAMES, device=self.rope.inv_freq.device, dtype=torch.float32
        )
        phase = torch.outer(positions, self.rope.inv_freq)
        phase = torch.cat([phase, phase], dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def encode(
        self,
        past_motion: torch.Tensor,
        audio_features_window: torch.Tensor,
        keypoint_condition: torch.Tensor,
    ) -> Conditions:
        cos, sin = self.rotary(past_motion.dtype)
        audio_self, audio_other = self.audio_fusion_gate(audio_features_window)
        audio_self = self.cond_encoder_self(audio_self, cos, sin)
        audio_other = self.cond_encoder_other(audio_other, cos, sin)
        kp = F.layer_norm(self.canon_projection(keypoint_condition), (LATENT_DIM,))
        # Note (Junnan Li): every past chunk is clean at inference, so each of the fifteen chunks embeds quality 1.
        past_times = past_motion.new_ones(
            past_motion.shape[0], PAST_FRAMES // CHUNK_FRAMES, 1
        )
        past = F.layer_norm(
            self.input_projection(past_motion), (LATENT_DIM,)
        ) + self.quality_embed(past_times).repeat_interleave(CHUNK_FRAMES, dim=1)
        past_context, past_last = past.split([PAST_CONTEXT_FRAMES, CHUNK_FRAMES], dim=1)
        return Conditions(
            kp=kp,
            keys_values=[
                layer.condition_keys_values(
                    past_context, past_last, audio_self, audio_other, cos, sin
                )
                for layer in self.seqTransDecoder.stack
            ],
        )

    def velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        conditions: Conditions,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        """The velocity at x and time t, guided in the latent space before the final layer; guidance holds the own-speech, other-speech and identity weights, each broadcast to the hidden states."""
        cos, sin = self.rotary(x.dtype)
        batch = x.shape[0]
        time_embedding = self.time_mlp(t).repeat(ROUTES, 1)
        hidden_states = self.input_projection(x).repeat(ROUTES, 1, 1)
        for layer, keys_values in zip(
            self.seqTransDecoder.stack, conditions.keys_values
        ):
            hidden_states = layer(
                hidden_states, time_embedding, conditions.kp, keys_values, cos, sin
            )
        past, own, other, kp = self.split_layer(hidden_states[:, -CHUNK_FRAMES:]).split(
            batch
        )
        guided = (
            past
            + guidance[0] * (own - past)
            + guidance[1] * (other - past)
            + guidance[2] * (kp - past)
        )
        return self.last_layer(guided)


class AvtrMotionModel(nn.Module):
    """The AVTR-1 checkpoint: the gesture decoder and the statistics its motion is normalized with."""

    def __init__(self) -> None:
        super().__init__()
        self.model = GestureDecoder()
        self.register_buffer("motion_offset", torch.zeros(MOTION_FEATURES))
        self.register_buffer("motion_scale", torch.ones(MOTION_FEATURES))
        self.register_buffer("offset_so3", torch.zeros(3))
        self.register_buffer("scale_so3", torch.ones(3))
        self.register_buffer("offset_kp", torch.zeros(21, 3))
        self.register_buffer("scale_kp", torch.ones(21, 3))
        self.register_buffer("offset_exp", torch.zeros(21, 3))
        self.register_buffer("scale_exp", torch.ones(21, 3))
        self.register_buffer(
            "lipsync_coords", torch.zeros(MOTION_FEATURES - 3, dtype=torch.long)
        )

    def load_checkpoint(self, state_dict: dict[str, torch.Tensor]) -> None:
        # Note (Junnan Li): every attention keeps a copy of the one RoPE frequency table, and the condition dropout is training only.
        kept = {
            name: tensor
            for name, tensor in state_dict.items()
            if not name.endswith(".rotary.inv_freq") and ".cond_dropout." not in name
        }
        for name, tensor in state_dict.items():
            if name.endswith(".rotary.inv_freq") and not torch.equal(
                tensor, state_dict["model.rope.inv_freq"]
            ):
                raise ValueError(f"{name} differs from model.rope.inv_freq")
            else:
                pass
        self.load_state_dict(kept, strict=True)

    @torch.inference_mode()
    def sample(
        self,
        noise: torch.Tensor,
        past_motion: torch.Tensor,
        audio_features_window: torch.Tensor,
        keypoint_condition: torch.Tensor,
        guidance: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """A chunk's normalized motion: Euler steps of the flow from noise at t = 0 to motion at t = 1, the conditions encoded once."""
        conditions = self.model.encode(
            past_motion, audio_features_window, keypoint_condition
        )
        times = torch.linspace(0, 1, steps + 1, device=noise.device)
        x = noise
        for step in range(steps):
            t = times[step].expand(noise.shape[0], 1)
            x = x + (times[step + 1] - times[step]) * self.model.velocity(
                x, t, conditions, guidance
            )
        return x


def truncated_normal(
    uniform: torch.Tensor, low: torch.Tensor | None, high: torch.Tensor | float
) -> torch.Tensor:
    """Truncated standard normals by the inverse CDF: per coordinate on [low, high] when the bounds are tensors, on [-high, high] when high is the scalar truncation."""
    if isinstance(high, torch.Tensor):
        low_cdf = 0.5 * (1 + torch.erf(low / math.sqrt(2)))
        width = (0.5 * (1 + torch.erf(high / math.sqrt(2))) - low_cdf).clamp(min=1e-8)
    else:
        # Note (Junnan Li): the scalar bounds of a cold start take the lower CDF as one minus the upper and leave the width unclamped, as the official sampler does.
        high_cdf = 0.5 * (1 + math.erf(high / math.sqrt(2)))
        low_cdf = 1 - high_cdf
        width = high_cdf - low_cdf
    u = (low_cdf + uniform * width).clamp(1e-6, 1 - 1e-6)
    return math.sqrt(2) * torch.erfinv(2 * u - 1)


def chunk_noise(
    previous: torch.Tensor | None,
    generator: torch.Generator,
    *,
    alpha: float,
    truncation: float,
    device: torch.device,
) -> torch.Tensor:
    """A chunk's starting noise, frame after frame an AR(1) chain of normals truncated to [-truncation, truncation] that continues from the previous chunk's last frame."""
    carry = alpha / math.sqrt(1 + alpha * alpha)
    sigma = 1 / math.sqrt(1 + alpha * alpha)
    frames = []
    for _ in range(CHUNK_FRAMES):
        uniform = torch.rand(
            (1, MOTION_FEATURES),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        if previous is None:
            frame = truncated_normal(uniform, None, truncation)
        else:
            mean = carry * previous
            frame = mean + sigma * truncated_normal(
                uniform,
                (-truncation - mean) / sigma,
                (truncation - mean) / sigma,
            )
        frames.append(frame)
        previous = frame
    return torch.stack(frames, dim=1)


def rotvec_to_rotmat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = rotvec.norm(dim=-1, keepdim=True)
    small = angle < 1e-8
    axis = rotvec / torch.where(small, torch.ones_like(angle), angle)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).unflatten(
        -1, (3, 3)
    )
    sin = angle.sin()[..., None]
    cos = angle.cos()[..., None]
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return eye + sin * skew + (1 - cos) * skew @ skew


def rotmat_to_rotvec(rotmat: torch.Tensor) -> torch.Tensor:
    # Note (Junnan Li): through the unit quaternion, which stays accurate near both zero and pi.
    m = rotmat.double()
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    candidates = torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], trace], dim=-1)
    choice = candidates.argmax(dim=-1)
    quaternions = []
    for index in range(4):
        if index == 3:
            w = (1 + trace).clamp(min=0).sqrt() / 2
            x = (m[..., 2, 1] - m[..., 1, 2]) / (4 * w)
            y = (m[..., 0, 2] - m[..., 2, 0]) / (4 * w)
            z = (m[..., 1, 0] - m[..., 0, 1]) / (4 * w)
        else:
            i, j, k = index, (index + 1) % 3, (index + 2) % 3
            q = [None, None, None]
            q[i] = (1 + 2 * m[..., i, i] - trace).clamp(min=0).sqrt() / 2
            q[j] = (m[..., j, i] + m[..., i, j]) / (4 * q[i])
            q[k] = (m[..., k, i] + m[..., i, k]) / (4 * q[i])
            w = (m[..., k, j] - m[..., j, k]) / (4 * q[i])
            x, y, z = q
        quaternions.append(torch.stack([x, y, z, w], dim=-1))
    quaternion = torch.stack(quaternions, dim=-2).gather(
        -2, choice[..., None, None].expand(*choice.shape, 1, 4)
    )[..., 0, :]
    quaternion = torch.where(quaternion[..., 3:] < 0, -quaternion, quaternion)
    vector = quaternion[..., :3]
    sin_half = vector.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sin_half, quaternion[..., 3:])
    scale = torch.where(
        sin_half < 1e-12, 2 / quaternion[..., 3:], angle / sin_half.clamp(min=1e-12)
    )
    return (vector * scale).to(rotmat.dtype)


__all__ = [
    "AUDIO_DIM",
    "AUDIO_FRAMES",
    "AvtrMotionModel",
    "CHUNK_FRAMES",
    "KEYPOINT_CONDITION_FEATURES",
    "MOTION_FEATURES",
    "PAST_FRAMES",
    "chunk_noise",
    "rotmat_to_rotvec",
    "rotvec_to_rotmat",
]
