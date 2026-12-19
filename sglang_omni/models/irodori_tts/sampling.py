# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Aratako. Adapted from Irodori-TTS; see LICENSE for the MIT notice.
"""Whole-utterance Euler sampling with request-local conditioning projections."""

import math
import secrets
from decimal import Decimal

import torch
from torch import Tensor

from sglang_omni.models.irodori_tts.checkpoint import HOP_LENGTH_SAMPLES, SAMPLE_RATE_HZ
from sglang_omni.models.irodori_tts.config import SamplingOptions, duration_frame_bounds
from sglang_omni.models.irodori_tts.layers import rotary_frequencies
from sglang_omni.models.irodori_tts.model import IrodoriModel

DEFAULT_MEANFLOW_STEPS: int = 4
DEFAULT_RECTIFIED_FLOW_STEPS: int = 40
RECTIFIED_FLOW_MAX_TIMESTEP: float = 0.999
CFG_MIN_TIMESTEP: float = 0.5


def target_length(
    options: SamplingOptions,
    model: IrodoriModel,
    condition_states: dict[str, Tensor],
    min_seconds: float,
    max_seconds: float,
) -> tuple[int, int]:
    if options.seconds is not None:
        clamped_seconds = max(min_seconds, min(max_seconds, options.seconds))
        sample_count = max(1, int(Decimal(str(clamped_seconds)) * SAMPLE_RATE_HZ))
        return math.ceil(sample_count / HOP_LENGTH_SAMPLES), sample_count
    else:
        log_frames = model.duration_predictor(condition_states)
        predicted_frames = log_frames.expm1().item()
        if not math.isfinite(log_frames.item()) or not math.isfinite(predicted_frames):
            raise RuntimeError("Irodori-TTS predicted a non-finite duration")
        else:
            pass
        min_frame_count, max_frame_count = duration_frame_bounds(
            min_seconds, max_seconds
        )
        frame_count = min(
            max_frame_count,
            max(min_frame_count, round(predicted_frames * options.duration_scale)),
        )
        return frame_count, frame_count * HOP_LENGTH_SAMPLES


def sample(
    model: IrodoriModel,
    condition_states: dict[str, Tensor],
    frame_count: int,
    options: SamplingOptions,
    seed: int | None,
    *,
    max_num_steps: int,
) -> Tensor:
    options.validate_step_budget(max_num_steps)
    model_config = model.model_config
    device = condition_states["text"].device
    delta_cond_module = model.delta_cond_module
    is_meanflow = delta_cond_module is not None
    default_steps = (
        DEFAULT_MEANFLOW_STEPS if is_meanflow else DEFAULT_RECTIFIED_FLOW_STEPS
    )
    step_count = options.num_steps or min(default_steps, max_num_steps)
    generator = torch.Generator(device=device).manual_seed(
        secrets.randbits(63) if seed is None else seed
    )
    latent = torch.randn(
        (1, frame_count, model_config.latent_dim),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    schedule = (
        torch.linspace(1, 0, step_count + 1, device=device, dtype=torch.float32)
        if is_meanflow
        else (
            1 - torch.linspace(0, 1, step_count + 1, device=device, dtype=torch.float32)
        )
        * RECTIFIED_FLOW_MAX_TIMESTEP
    )
    intervals = schedule[:-1] - schedule[1:]
    timestep_modulations = model.cond_module(model.time_embedding(schedule[:-1]))
    if delta_cond_module is not None:
        timestep_modulations = timestep_modulations + delta_cond_module(
            model.time_embedding(intervals)
        )
    else:
        pass
    context_cache = [
        block.attention.project_context(condition_states) for block in model.blocks
    ]
    frequencies = rotary_frequencies(
        model_config.model_dim // model_config.num_heads, frame_count, device
    )
    guidance_scales = {
        "text": options.cfg_scale_text,
        "speaker": options.cfg_scale_speaker,
        "caption": options.cfg_scale_caption,
    }
    guided_conditions = [
        name
        for name in condition_states
        if not is_meanflow and guidance_scales[name] > 0
    ]
    if guided_conditions:
        segment_lengths = {
            "latent": frame_count,
            **{
                name: state_tensor.shape[1]
                for name, state_tensor in condition_states.items()
            },
        }
        branch_masks = torch.tensor(
            [
                [name != dropped for name in segment_lengths]
                for dropped in [None, *guided_conditions]
            ],
            device=device,
        )
        attention_mask: Tensor | None = torch.cat(
            [
                branch_masks[:, index : index + 1].expand(-1, segment_length)
                for index, segment_length in enumerate(segment_lengths.values())
            ],
            dim=1,
        )[:, None, None, :]
    else:
        attention_mask = None
    for step_index in range(step_count):
        if (
            attention_mask is not None
            and RECTIFIED_FLOW_MAX_TIMESTEP * (1.0 - step_index / step_count)
            >= CFG_MIN_TIMESTEP
        ):
            velocities = model(
                latent.expand(len(guided_conditions) + 1, -1, -1),
                timestep_modulations[step_index],
                frequencies,
                context_cache,
                attention_mask,
            ).split(1, dim=0)
            velocity = velocities[0]
            for condition_name, dropped_velocity in zip(
                guided_conditions, velocities[1:], strict=True
            ):
                velocity = velocity + guidance_scales[condition_name] * (
                    velocities[0] - dropped_velocity
                )
        else:
            velocity = model(
                latent,
                timestep_modulations[step_index],
                frequencies,
                context_cache,
                None,
            )
        latent = latent - velocity * intervals[step_index]
    return latent
