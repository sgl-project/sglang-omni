# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Xiangyue-Zhang/StreamTalk (MIT).

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.streamtalk.rotation import (
    SMPLX_NUM_JOINTS,
    normalize_rotation_6d,
)

POSE_6D_FEATURES = 6 * SMPLX_NUM_JOINTS
TRANSLATION_FEATURES = 3
MOTION_FEATURES = POSE_6D_FEATURES + TRANSLATION_FEATURES
EXPRESSION_FEATURES = 100
WAVLM_FEATURES = 1024
NUM_PERSONS = 31
FLOW_STEPS = 10
# Note (Junnan Li): The release's refining pass reruns the second half of the flow from the first pass's state after step 5, with the key pose added to the prompt.
REFINE_FROM_STEP = 5
# Note (Junnan Li): The release retrieves the key pose for one of a window's last 8 frames.
KEY_POSE_FRAMES = 8
HAND_JOINTS = tuple(range(25, 55))
# Note (Junnan Li): The body branch reads the upper body, the lower body and the face joints in this order, as the release's BEAT2 joint tables list them.
BODY_JOINTS = (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21) + (
    0, 1, 2, 4, 5, 7, 8, 10, 11,
) + (22, 23, 24)  # fmt: skip


def joint_columns(joints: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor([6 * joint + offset for joint in joints for offset in range(6)])


class SinusoidalPositions(nn.Module):
    """Adds the interleaved sine and cosine positions of the release's PositionalEncoding1D, in the input's dtype."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.cache: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        key = (values.shape[1], values.dtype, values.device)
        if key not in self.cache:
            inverse_frequency = 1.0 / (
                10000
                ** (
                    torch.arange(0, self.channels, 2, device=values.device).float()
                    / self.channels
                )
            )
            positions = torch.arange(values.shape[1], device=values.device).float()
            phase = torch.einsum("i,j->ij", positions, inverse_frequency)
            table = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2, -1)
            self.cache[key] = table.to(values.dtype)
        else:
            pass
        return values + self.cache[key]


class StyleEmbedding(nn.Module):
    def __init__(self, num_persons: int, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_persons, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim)
        )

    def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
        return self.mlp(one_hot)


class ExpressionModel(nn.Module):
    """The release's SimpleSpeechModel: 100 FLAME expression coefficients per frame from the WavLM features and the speaker."""

    def __init__(self, feature_dim: int = 512, num_layers: int = 4) -> None:
        super().__init__()
        self.pos_enc = SinusoidalPositions(feature_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=2 * feature_dim,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.audio_feature_map = nn.Linear(WAVLM_FEATURES + 64, feature_dim)
        self.vertice_map_r = nn.Linear(feature_dim, EXPRESSION_FEATURES)
        self.style_embed = StyleEmbedding(NUM_PERSONS, 64)

    def forward(
        self, audio_features: torch.Tensor, speaker: torch.Tensor
    ) -> torch.Tensor:
        one_hot = F.one_hot(speaker, num_classes=NUM_PERSONS).float()
        style = (
            self.style_embed(one_hot)
            .unsqueeze(1)
            .expand(-1, audio_features.shape[1], -1)
        )
        hidden = self.audio_feature_map(torch.cat([audio_features, style], dim=-1))
        hidden = self.pos_enc(hidden)
        return self.vertice_map_r(self.transformer_decoder(hidden, hidden))


class DiTBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size * 9))
        self.attn = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.ln_poses_prompt = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.ff_poses_prompt = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.cross_attn = nn.MultiheadAttention(hidden_size, 8, batch_first=True)

    def forward(
        self,
        hidden: torch.Tensor,
        time_embedding: torch.Tensor,
        prompt: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        gate1, scale1, shift1, gate2, scale2, shift2, gate3, scale3, shift3 = self.mlp(
            time_embedding
        ).chunk(9, dim=-1)
        normalized_prompt = self.ln_poses_prompt(prompt)
        normalized_prompt = normalized_prompt * (
            1 + scale3.unsqueeze(1)
        ) + shift3.unsqueeze(1)
        prompt = self.ff_poses_prompt(normalized_prompt) * gate3.unsqueeze(1) + prompt
        hidden = (
            self.cross_attn(hidden, prompt, prompt, key_padding_mask=prompt_mask)[0]
            + hidden
        )
        residual = hidden
        hidden = hidden * (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        hidden = self.attn(hidden, hidden, hidden)[0] * gate1.unsqueeze(1) + residual
        hidden = self.ln1(hidden)
        residual = hidden
        hidden = hidden * (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        hidden = self.ff(hidden) * gate2.unsqueeze(1) + residual
        return self.ln2(hidden)


class PartFusion(nn.Module):
    def __init__(self, feature_size: int, hidden_size: int = 512) -> None:
        super().__init__()
        self.in_prj = nn.Linear(feature_size, hidden_size)
        self.out_prj = nn.Linear(hidden_size, feature_size)
        self.atten = nn.MultiheadAttention(hidden_size, 8, batch_first=True)

    def forward(
        self, hand: torch.Tensor, body: torch.Tensor, translation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frames = hand.shape[1]
        joined = torch.cat([hand, body, translation], dim=1)
        hidden = self.in_prj(joined)
        hidden = self.out_prj(self.atten(hidden, hidden, hidden)[0]) + joined
        return (
            hidden[:, :frames],
            hidden[:, frames : 2 * frames],
            hidden[:, 2 * frames :],
        )


class MotionGenerator(nn.Module):
    """The release's part-aware DiT (DiffusionDITNetPartsFixedExpressions2PostNormInteraction2) and its flow-matching samplers."""

    def __init__(self, hidden_size: int = 384, num_layers: int = 6) -> None:
        super().__init__()
        hand_features = 6 * len(HAND_JOINTS)
        body_features = 6 * len(BODY_JOINTS)
        conditioned_features = MOTION_FEATURES + EXPRESSION_FEATURES
        self.pos_enc = SinusoidalPositions(hidden_size)
        self.in_hand = nn.Linear(hand_features, hidden_size)
        self.in_body = nn.Linear(body_features, hidden_size)
        self.in_trans = nn.Linear(TRANSLATION_FEATURES, hidden_size)
        self.in_x_hand = nn.Linear(conditioned_features, hidden_size)
        self.in_x_body = nn.Linear(conditioned_features, hidden_size)
        self.in_x_trans = nn.Linear(conditioned_features, hidden_size)
        self.hand_fuse = nn.Linear(hidden_size * 3, hidden_size)
        self.body_fuse = nn.Linear(hidden_size * 3, hidden_size)
        self.trans_fuse = nn.Linear(hidden_size * 2, hidden_size)
        self.transformer_hand = nn.ModuleList(
            [DiTBlock(hidden_size) for _ in range(num_layers)]
        )
        self.transformer_body = nn.ModuleList(
            [DiTBlock(hidden_size) for _ in range(num_layers)]
        )
        self.transformer_trans = nn.ModuleList(
            [DiTBlock(hidden_size) for _ in range(num_layers)]
        )
        self.fusion_blocks = nn.ModuleList(
            [PartFusion(hidden_size) for _ in range(num_layers - 1)]
        )
        self.hand = nn.Linear(hidden_size, hand_features)
        self.body = nn.Linear(hidden_size, body_features)
        self.trans = nn.Linear(hidden_size, TRANSLATION_FEATURES)
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size - 64),
        )
        self.style_embed = StyleEmbedding(NUM_PERSONS, 64)
        self.seed_prj_hand = nn.Linear(hand_features, hidden_size)
        self.seed_prj_body = nn.Linear(body_features, hidden_size)
        self.seed_prj_trans = nn.Linear(TRANSLATION_FEATURES, hidden_size)
        self.hubert_prj = nn.Sequential(
            nn.Linear(WAVLM_FEATURES, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.register_buffer(
            "hand_columns", joint_columns(HAND_JOINTS), persistent=False
        )
        self.register_buffer(
            "body_columns", joint_columns(BODY_JOINTS), persistent=False
        )

    def forward(
        self,
        motion: torch.Tensor,
        time_steps: torch.Tensor,
        *,
        speaker: torch.Tensor,
        pose_prompt: torch.Tensor,
        prompt_mask: torch.Tensor,
        translation_prompt: torch.Tensor,
        translation_mask: torch.Tensor,
        audio_features: torch.Tensor,
        expressions: torch.Tensor,
    ) -> torch.Tensor:
        translation_columns = slice(POSE_6D_FEATURES, MOTION_FEATURES)
        hand = self.in_hand(motion[..., self.hand_columns])
        body = self.in_body(motion[..., self.body_columns])
        translation = self.in_trans(motion[..., translation_columns])
        conditioned = torch.cat([motion, expressions], dim=-1)
        audio = self.hubert_prj(audio_features)
        hand = self.hand_fuse(
            torch.cat([hand, self.in_x_hand(conditioned), audio], dim=-1)
        )
        body = self.body_fuse(
            torch.cat([body, self.in_x_body(conditioned), audio], dim=-1)
        )
        translation = self.trans_fuse(
            torch.cat([translation, self.in_x_trans(conditioned)], dim=-1)
        )
        one_hot = F.one_hot(speaker, num_classes=NUM_PERSONS).float()
        time_embedding = torch.cat(
            [self.time_embed(time_steps.reshape(-1, 1)), self.style_embed(one_hot)],
            dim=-1,
        )
        hand_prompt = self.pos_enc(
            self.seed_prj_hand(pose_prompt[..., self.hand_columns])
        )
        body_prompt = self.pos_enc(
            self.seed_prj_body(pose_prompt[..., self.body_columns])
        )
        translation_prompt = self.pos_enc(self.seed_prj_trans(translation_prompt))
        hand, body, translation = self.pos_enc(
            torch.cat([hand, body, translation], dim=1)
        ).chunk(3, dim=1)
        for index, (hand_block, body_block, translation_block) in enumerate(
            zip(self.transformer_hand, self.transformer_body, self.transformer_trans)
        ):
            hand = hand_block(hand, time_embedding, hand_prompt, prompt_mask)
            body = body_block(body, time_embedding, body_prompt, prompt_mask)
            translation = translation_block(
                translation, time_embedding, translation_prompt, translation_mask
            )
            if index < len(self.fusion_blocks):
                hand, body, translation = self.fusion_blocks[index](
                    hand, body, translation
                )
            else:
                pass
        hand = self.hand(hand)
        output = torch.zeros(motion.shape, dtype=hand.dtype, device=hand.device)
        output[..., self.hand_columns] = hand
        output[..., self.body_columns] = self.body(body)
        output[..., translation_columns] = self.trans(translation)
        return output

    def guided(
        self,
        motion: torch.Tensor,
        time_steps: torch.Tensor,
        cfg_scale: float,
        conditions: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # Note (Junnan Li): The unconditional half silences the WavLM features and takes the expressions predicted for speaker 0, and keeps the speaker of the style embedding.
        expressions_uncond = conditions["expressions_uncond"]
        conditioned = {
            name: value
            for name, value in conditions.items()
            if name != "expressions_uncond"
        }
        if cfg_scale == 1.0:
            return self.forward(motion, time_steps, **conditioned)
        elif cfg_scale == 0.0:
            return self.forward(
                motion,
                time_steps,
                **{
                    **conditioned,
                    "audio_features": torch.zeros_like(conditioned["audio_features"]),
                    "expressions": expressions_uncond,
                },
            )
        else:
            paired = {
                name: torch.cat((value, value), dim=0)
                for name, value in conditioned.items()
            }
            paired["audio_features"] = torch.cat(
                (
                    torch.zeros_like(conditioned["audio_features"]),
                    conditioned["audio_features"],
                ),
                dim=0,
            )
            paired["expressions"] = torch.cat(
                (expressions_uncond, conditioned["expressions"]), dim=0
            )
            unconditional, conditional = self.forward(
                torch.cat((motion, motion), dim=0),
                torch.cat((time_steps, time_steps), dim=0),
                **paired,
            ).chunk(2, dim=0)
            return unconditional + cfg_scale * (conditional - unconditional)

    def flow(
        self,
        noise: torch.Tensor,
        start: torch.Tensor,
        first_step: int,
        cfg_scale: float,
        conditions: dict[str, torch.Tensor],
    ) -> list[torch.Tensor]:
        """The states after each step from first_step on, starting at start: the whole flow from the noise, or the refining pass from a halfway state."""
        batch = noise.shape[0]
        time_steps = torch.linspace(0, 1, steps=FLOW_STEPS + 1, device=noise.device)
        state = start
        states = [state]
        for step in range(first_step, FLOW_STEPS):
            step_start = time_steps[step].expand(batch)
            step_end = time_steps[step + 1].expand(batch)
            predicted = self.guided(state, step_start, cfg_scale, conditions)
            predicted = torch.cat(
                [
                    normalize_rotation_6d(predicted[..., :POSE_6D_FEATURES]),
                    predicted[..., POSE_6D_FEATURES:],
                ],
                dim=-1,
            )
            state = (
                noise * (1 - step_end[:, None, None])
                + predicted * step_end[:, None, None]
            )
            states.append(state)
        return states


def load_release_weights(
    module: nn.Module, state_dict: dict[str, torch.Tensor]
) -> None:
    # Note (Junnan Li): The release saved the positional encodings' inverse frequencies, which SinusoidalPositions computes.
    module.load_state_dict(
        {
            name: value
            for name, value in state_dict.items()
            if not name.endswith("pos_enc.penc.inv_freq")
        },
        strict=True,
    )


__all__ = [
    "EXPRESSION_FEATURES",
    "ExpressionModel",
    "KEY_POSE_FRAMES",
    "MOTION_FEATURES",
    "MotionGenerator",
    "POSE_6D_FEATURES",
    "REFINE_FROM_STEP",
    "load_release_weights",
]
