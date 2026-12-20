# SPDX-License-Identifier: Apache-2.0
"""Conditional flow matching: Euler integration of the DiT velocity from noise to SoVITS V5 mel frames."""

from __future__ import annotations

import torch
from torch import nn

from sglang_omni.models.gpt_sovits.sovits.decoder import frame_mask, padded_lengths
from sglang_omni.models.gpt_sovits.sovits.synthesizer import sample_noise
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import (
    BlockCache,
    BlockCacheConfig,
)
from sglang_omni.models.gpt_sovits.sovits_v5.dit import (
    DiffusionTransformer,
    DiTBlockGraph,
    StepModulations,
    compute_rotary_phases,
)
from sglang_omni.models.gpt_sovits.sovits_v5.mel import MEL_CHANNELS

# note (XXXXRT666): smaller guidance rates are treated as no guidance, so no unconditional pass runs
MIN_GUIDANCE_RATE = 1e-5


class ConditionalFlowMatching(nn.Module):
    """Flow-matching sampler around the DiT velocity estimator."""

    def __init__(self) -> None:
        super().__init__()
        self.estimator = DiffusionTransformer()
        self.default_modulations: StepModulations | None = None
        self.block_graphs: dict[int, list[DiTBlockGraph]] = {}
        self.cache_graphs: dict[
            tuple[int, int], dict[int, tuple[DiTBlockGraph, DiTBlockGraph]]
        ] = {}

    def sample(
        self,
        conditioning: torch.Tensor,
        prompt_mel: torch.Tensor,
        *,
        flow_steps: int,
        guidance_rate: float,
        temperature: float,
        frame_lengths: list[int],
        generators: list[torch.Generator | None],
        block_cache_config: BlockCacheConfig,
    ) -> torch.Tensor:
        """Mel [batch, mel, frames] float32 for conditioning [batch, frames, 512] that starts with the prompt.

        Each frame length includes the prompt. The prompt frames stay zero throughout integration.
        """
        batch, frames, _ = conditioning.shape
        prompt_frames = prompt_mel.shape[-1]
        assert prompt_frames <= frames, (prompt_frames, frames)
        device = conditioning.device
        estimator_dtype = self.estimator.proj_out.weight.dtype
        is_guided = guidance_rate > MIN_GUIDANCE_RATE
        mel = (
            sample_noise(MEL_CHANNELS, frame_lengths, generators, device) * temperature
        )
        mel[..., :prompt_frames] = 0
        valid_frames = padded_lengths(frame_lengths, device)
        mask = frame_mask(valid_frames, frames)
        valid_mask = mask.transpose(1, 2) if mask is not None else None
        padded_prompt_mel = torch.zeros(
            (batch, frames, MEL_CHANNELS), device=device, dtype=estimator_dtype
        )
        padded_prompt_mel[:, :prompt_frames] = prompt_mel.transpose(1, 2)
        projected_condition = self.estimator.project_condition(
            padded_prompt_mel,
            conditioning.to(estimator_dtype),
            with_unconditional=is_guided,
            valid_mask=valid_mask,
        )
        if is_guided and valid_frames is not None and valid_mask is not None:
            valid_frames = valid_frames.repeat(2)
            valid_mask = valid_mask.repeat(2, 1, 1)
        else:
            pass
        rows = projected_condition.shape[0]
        capacity = rows if rows in self.block_graphs else 1 << (rows - 1).bit_length()
        graph = next(
            (
                candidate
                for candidate in self.block_graphs.get(capacity, ())
                if frames <= candidate.hidden_states.shape[1]
            ),
            None,
        )
        rotary_phases = (
            graph.rotary_phases[:frames]
            if graph is not None
            else compute_rotary_phases(frames, device)
        )
        modulations = self.default_modulations
        if modulations is None or modulations.blocks.shape[0] != flow_steps:
            modulations = self.estimator.step_modulations(flow_steps, device)
        else:
            pass
        # note (XXXXRT666): the stage resolves V5dev graph caching before capture. Other graph models keep full replay under auto.
        front_block_count = (
            0
            if graph is not None and block_cache_config.mode == "auto"
            else block_cache_config.front_block_count(flow_steps)
        )
        parts = (
            self.cache_graphs.get((front_block_count, graph.hidden_states.shape[1]), {})
            if graph is not None
            else {}
        )
        block_cache = (
            BlockCache(
                block_cache_config,
                front_block_count=front_block_count,
                branch_count=rows,
                front_replay=parts[capacity][0].replay if parts else None,
                middle_replays=tuple(
                    (size, pair[1].replay) for size, pair in parts.items()
                ),
            )
            if front_block_count > 0
            else None
        )
        step_size = 1 / flow_steps
        # note (XXXXRT666): the noise is drawn as [batch, mel, frames] for seeded reproducibility, then integrated as [batch, frames, mel] so the DiT input needs no transpose
        mel = mel.transpose(1, 2).contiguous()
        use_full_step_graph = (
            block_cache is None and graph is not None and graph.is_full_step
        )
        if use_full_step_graph:
            assert graph is not None
            graph.prepare_step(projected_condition, valid_frames, valid_mask)
        else:
            pass
        for step in range(flow_steps):
            velocity = self.estimator(
                mel.to(estimator_dtype),
                modulations.blocks[step],
                modulations.final[step],
                projected_condition,
                rotary_phases,
                block_cache,
                graph,
                valid_mask,
                valid_frames,
                condition_prepared=use_full_step_graph,
            ).float()
            if is_guided:
                conditional_velocity, unconditional_velocity = velocity.chunk(2)
                # note (XXXXRT666): lerp past 1 extrapolates: conditional + (conditional - unconditional) * guidance_rate
                velocity = torch.lerp(
                    unconditional_velocity, conditional_velocity, 1 + guidance_rate
                )
            else:
                pass
            mel.add_(velocity, alpha=step_size)
            mel[:, :prompt_frames] = 0
        if valid_mask is not None:
            mel *= valid_mask[:batch]
        else:
            pass
        return mel.transpose(1, 2)
