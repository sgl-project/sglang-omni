# SPDX-License-Identifier: Apache-2.0
"""One Duo Realization session on a tensor-parallel rank: its causal KV, the DMD sampler and the block window.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/pipelines/streaming.py.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
)

from sglang_omni.models.duo.block_spec import (
    AUDIO_LATENTS_PER_BLOCK,
    VIDEO_LATENTS_PER_BLOCK,
)
from sglang_omni.models.duo.native_dcp import CachedTimestepModel, NativeDCPRealization
from sglang_omni.models.duo.native_execution import KVCache
from sglang_omni.models.duo.realization_loading import (
    RealizationCheckpoint,
    load_native_realization,
)
from sglang_omni.models.duo.realization_sequence import (
    RealizationSequence,
    block_seed,
    block_sequence,
    reference_sequence,
)

# Note (Junnan Li): The Duo release's DMD scheduler indexes its flow-matching table of 1,000 training timesteps.
TRAIN_TIMESTEPS = 1000
# Note (Junnan Li): Realization's clock runs from noise at 0 to clean media at 1.
CLEAN_TIME = 1.0
# Note (Junnan Li): The workspace is first sized for the KV window and the widest block appended to it: the 2,218 media rows of a 768x576 block and the plan rows of a 128-token reply fit in 4,096. The Duo release sizes it 131,072 for any window; a block that does not fit grows it.
WORKSPACE_BLOCK_TOKENS = 4096


def rollout_grid(
    steps: int, *, shift: float, device: torch.device | str
) -> torch.Tensor:
    """The clean fraction of each denoising step."""
    u = torch.linspace(1.0, 0.0, TRAIN_TIMESTEPS + 1, device=device)[:-1]
    sigma = shift * u / (1 + (shift - 1) * u)
    indices = torch.arange(steps, device=device) * TRAIN_TIMESTEPS // steps
    return (1 - sigma)[indices]


@dataclass(kw_only=True)
class RealizationBlock:
    """One block's conditioning from Intent; the reference latent and shared rows open the session."""

    plan_h50: torch.Tensor
    reset_kv: bool
    reference: torch.Tensor | None = None
    shared_h50: torch.Tensor | None = None


class RealizationSession:
    """One conversation's causal KV and the generated blocks its window keeps; a block that fails closes the session on its rank."""

    def __init__(
        self,
        model: NativeDCPRealization,
        schedule: torch.Tensor,
        *,
        seed: int,
        sample_id: str,
        window_tokens: int,
        reference_window_chunks: int,
        device: torch.device,
    ) -> None:
        self.model = CachedTimestepModel(model, schedule)
        self.schedule = schedule
        self.seed = seed
        self.sample_id = sample_id
        self.window_tokens = window_tokens
        self.reference_window_chunks = reference_window_chunks
        self.device = device
        self.kv: KVCache | None = None
        self.shared_h50: torch.Tensor | None = None
        self.latent_size: tuple[int, int] = (0, 0)
        self.prefix_rows = 0
        self.window_first_block = 0
        self.pending_commit: (
            tuple[RealizationSequence, tuple[torch.Tensor, torch.Tensor]] | None
        ) = None
        self.cuda_timings: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}

    def window_start(self, block: int, plan_rows: int, media_rows: int) -> int:
        """The first block whose clean KV this block attends to, under both the token window and the block window."""
        available_rows = self.window_tokens - self.prefix_rows - plan_rows - media_rows
        if available_rows < 0:
            raise ValueError(
                "Realization window cannot fit reference, shared, plan and one media block"
            )
        else:
            return max(
                self.window_first_block,
                block - available_rows // media_rows,
                block + 1 - self.reference_window_chunks,
                0,
            )

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(self.device))
        try:
            yield
        finally:
            end.record(torch.cuda.current_stream(self.device))
            self.cuda_timings[name] = (start, end)

    def generate(
        self, block: int, conditioning: RealizationBlock
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """Denoise a block and return its latents; commit_pending writes its clean KV before the next block."""
        # Note (Junnan Li): Only a session's first block prefills the cache; later blocks report zero so every rank reply carries every stage timing.
        metrics: dict[str, object] = {"cache_prefill_seconds": 0.0}
        self.cuda_timings.clear()
        if self.kv is None:
            self.shared_h50 = conditioning.shared_h50.to(self.device)
            self.latent_size = tuple(conditioning.reference.shape[-2:])
            prefix = reference_sequence(
                conditioning.reference, self.shared_h50, self.device
            )
            self.prefix_rows = len(prefix.video_indices) + len(self.shared_h50)
            with self.measure("cache_prefill_seconds"):
                _, self.kv = self.model(
                    prefix,
                    torch.full((2,), CLEAN_TIME, device=self.device),
                    commit=True,
                )
        else:
            pass
        current = block_sequence(
            block,
            self.shared_h50,
            conditioning.plan_h50,
            *self.latent_size,
            self.device,
        )
        first_block = (
            block
            if conditioning.reset_kv
            else self.window_start(
                block,
                len(current.text_indices),
                len(current.video_indices) + len(current.audio_indices),
            )
        )
        previous = self.kv
        started = time.monotonic()
        self.kv = previous.evict(first_block)
        self.window_first_block = first_block
        metrics.update(
            realization_kv_reset=conditioning.reset_kv,
            media_window_start_block=first_block,
            denoise_cache_rows=self.kv.length,
            cache_evict_seconds=time.monotonic() - started,
            cache_evicted_block_ids=sorted(
                {
                    group.block
                    for group in previous.groups
                    if group.kind == "clean" and group.block < first_block
                }
            ),
            cache_evicted_rows=previous.length - self.kv.length,
        )
        with self.measure("denoise_seconds"):
            times = torch.full((2,), CLEAN_TIME, device=self.device)
            generator = torch.Generator(device=self.device).manual_seed(
                block_seed(self.seed, self.sample_id, block)
            )
            values = tuple(
                torch.randn(
                    value.shape,
                    device=value.device,
                    dtype=torch.float32,
                    generator=generator,
                )
                for value in (current.video, current.audio)
            )
            finite_predictions: list[torch.Tensor] = []
            for step, clean_fraction in enumerate(self.schedule):
                times[1:] = clean_fraction
                prediction, _ = self.model(
                    current.with_media(*values), times, cache=self.kv
                )
                finite_predictions.extend(
                    torch.isfinite(value).all() for value in prediction
                )
                values = tuple(
                    value + (1 - clean_fraction) * velocity.float()
                    for value, velocity in zip(values, prediction)
                )
                if step + 1 < len(self.schedule):
                    values = tuple(
                        value * self.schedule[step + 1]
                        + torch.randn(
                            value.shape,
                            device=value.device,
                            dtype=value.dtype,
                            generator=generator,
                        )
                        * (1 - self.schedule[step + 1])
                        for value in values
                    )
                else:
                    pass
            # Note (Junnan Li): An invalid prediction must fail before its clean KV can be committed.
            finite = torch.stack(
                [
                    *finite_predictions,
                    *(torch.isfinite(value).all() for value in values),
                ]
            )
            if not bool(finite.all()):
                raise FloatingPointError("Nonfinite Realization prediction or latent")
            else:
                pass
        height, width = self.latent_size
        video = (
            values[0]
            .reshape(VIDEO_LATENTS_PER_BLOCK, height // 2, width // 2, 24, 2, 2)
            .permute(3, 0, 1, 4, 2, 5)
            .reshape(24, VIDEO_LATENTS_PER_BLOCK, height, width)
        )
        audio = values[1].reshape(2, AUDIO_LATENTS_PER_BLOCK, 32).permute(0, 2, 1)
        video, audio = video.cpu().contiguous(), audio.cpu().contiguous()
        metrics.update(
            {
                name: start.elapsed_time(end) / 1000
                for name, (start, end) in self.cuda_timings.items()
            }
        )
        self.pending_commit = (current, values)
        return video, audio, metrics

    def commit_pending(self) -> None:
        """Write the clean KV of the block generate returned."""
        current, values = self.pending_commit
        self.pending_commit = None
        clean = replace(
            current.with_media(*values),
            groups=tuple(
                replace(group, kind="clean") if group.kind == "noisy" else group
                for group in current.groups
            ),
            time_ids=torch.zeros_like(current.time_ids),
        )
        _, self.kv = self.model(
            clean,
            torch.full((2,), CLEAN_TIME, device=self.device),
            cache=self.kv,
            commit=True,
        )


class RealizationRank:
    """The Realization model of one tensor-parallel rank and the sessions it serves."""

    def __init__(
        self,
        checkpoint: RealizationCheckpoint,
        *,
        device: torch.device,
        tp_size: int,
        rendezvous: str,
        kv_window_tokens: int,
        reference_window_chunks: int,
    ) -> None:
        self.device = device
        self.kv_window_tokens = kv_window_tokens
        self.reference_window_chunks = reference_window_chunks
        maybe_init_distributed_environment_and_model_parallel(
            tp_size=tp_size,
            sp_size=1,
            ulysses_degree=1,
            ring_degree=1,
            distributed_init_method=rendezvous,
        )
        self.model = load_native_realization(checkpoint, device=device)
        self.model.kv_workspace_tokens = kv_window_tokens + WORKSPACE_BLOCK_TOKENS
        self.model.clear_execution_cache()
        torch.cuda.empty_cache()
        self.schedule = rollout_grid(
            checkpoint.sampling_steps, shift=checkpoint.flow_shift, device=device
        )
        self.sessions: dict[str, RealizationSession] = {}

    def open(self, session_id: str, seed: int, sample_id: str) -> None:
        self.sessions[session_id] = RealizationSession(
            self.model,
            self.schedule,
            seed=seed,
            sample_id=sample_id,
            window_tokens=self.kv_window_tokens,
            reference_window_chunks=self.reference_window_chunks,
            device=self.device,
        )

    @torch.inference_mode()
    def append(
        self, session_id: str, block: int, conditioning: RealizationBlock
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """The block's video latent [24, 5, H, W] and audio latent [2, 32, 29], on the CPU."""
        return self.sessions[session_id].generate(block, conditioning)

    @torch.inference_mode()
    def commit(self, session_id: str) -> None:
        self.sessions[session_id].commit_pending()

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        if not self.sessions:
            self.model.clear_execution_cache()
        else:
            pass

    def usage(self, session_id: str) -> tuple[int, int]:
        """KV tokens and bytes the session holds on this rank."""
        session = self.sessions.get(session_id)
        if session is None or session.kv is None:
            return 0, 0
        else:
            return session.kv.length, session.kv.nbytes
