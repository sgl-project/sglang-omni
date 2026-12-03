# SPDX-License-Identifier: Apache-2.0
"""One Duo Realization session on a tensor-parallel rank: its causal KV, the DMD sampler and the block window.

Ported from the Duo release (inclusionAI/Duo).
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
)

from sglang_omni.models.duo.block_spec import (
    BLOCK_MS,
    FRAMES_PER_BLOCK,
    FRAMES_PER_SECOND,
    OUTPUT_SAMPLE_RATE_HZ,
)
from sglang_omni.models.duo.native_dcp import CachedTimestepModel, NativeDCPRealization
from sglang_omni.models.duo.protocol import intent_conditioning
from sglang_omni.models.duo.protocol.budget import (
    ROLLING_MEDIA_CACHE_POLICY,
    budget_index,
    cost,
)
from sglang_omni.models.duo.protocol.media_session import (
    BudgetMediaSession,
    condition,
    shared_condition,
)
from sglang_omni.models.duo.protocol.schedulers import add_noise, rollout_grid, to_x0
from sglang_omni.models.duo.protocol.sequence import RealizationSequence, block_seed
from sglang_omni.models.duo.realization_loading import (
    RealizationCheckpoint,
    load_native_realization,
)

logger = logging.getLogger(__name__)

DECODE_MODE = "duo_5_17"
# Note (Junnan Li): The Realization workspace holds its KV window and the widest block appended to it: 2,218 media rows and at most max_new_tokens plan rows fit in 4,096.
WORKSPACE_BLOCK_TOKENS = 4096


@dataclass(kw_only=True)
class RealizationArguments:
    """The settings the ported Duo protocol reads by name."""

    stage: str
    steps: int
    flow_shift: float
    height: int
    width: int
    rope: str = ""
    seed: int = 0


@dataclass(kw_only=True)
class RealizationBlock:
    """One block's conditioning from Intent; the reference latent and shared rows open the session."""

    plan_h50: torch.Tensor
    reset_kv: bool
    reference: torch.Tensor | None = None
    shared_h50: torch.Tensor | None = None
    description_tokens: int = 0


class RealizationMediaSession(BudgetMediaSession):
    def __init__(
        self,
        model: NativeDCPRealization,
        features: dict[str, object],
        arguments: RealizationArguments,
        device: torch.device,
        *,
        window_tokens: int,
        reference_window_chunks: int,
    ) -> None:
        self.window_tokens = window_tokens
        self.reference_window_chunks = reference_window_chunks
        schedule = rollout_grid(
            arguments.steps, shift=arguments.flow_shift, device=device
        )
        super().__init__(
            CachedTimestepModel(model, schedule), features, arguments, device
        )
        self.cuda_timings: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self.pending_kv_reset = False
        self.pending_commit: (
            tuple[RealizationSequence, tuple[torch.Tensor, torch.Tensor]] | None
        ) = None

    def window_start(self, block: int) -> int:
        current = self.index["blocks"][block]
        media_tokens = current["video_rows"] + current["stereo_audio_rows"]
        plan_tokens = current["packed_rows"] - 2 * media_tokens
        available_tokens = (
            self.window_tokens - self.index["shared_rows"] - plan_tokens - media_tokens
        )
        if available_tokens < 0:
            raise ValueError(
                "Realization window cannot fit reference, shared, plan and one media block"
            )
        else:
            return max(
                self.start,
                block - available_tokens // media_tokens,
                (
                    block + 1 - self.reference_window_chunks
                    if self.reference_window_chunks
                    else 0
                ),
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

    def initialize(self, part: dict[str, object]) -> None:
        full = self.sequence(part)
        prefix = full.select(lambda group: group["kind"] in ("reference", "shared"))
        prefix = replace(
            prefix,
            refiner_text=prefix.refiner_text[:, : len(self.shared["h50"])],
            refiner_groups=tuple(
                group for group in prefix.refiner_groups if group["kind"] == "shared"
            ),
        )
        with self.measure("cache_prefill_seconds"):
            _, self.kv = self.model(
                prefix,
                torch.full((2,), self.clean_time, device=self.device),
                commit=True,
            )

    def current(
        self, part: dict[str, object], metrics: dict[str, object]
    ) -> RealizationSequence:
        if self.failed or part["block"] != self.next_block:
            raise ValueError("Invalid/noncontiguous media cache session")
        else:
            pass
        block = part["block"]
        start = block if self.pending_kv_reset else self.window_start(block)
        if self.kv is None:
            self.initialize(part)
        else:
            pass
        previous = self.kv
        evicted = {
            group["block"]
            for group in previous.groups
            if group["kind"] == "clean" and group["block"] < start
        }
        started = time.monotonic()
        self.kv = previous.evict(start)
        self.start = start
        metrics.update(
            realization_kv_reset=self.pending_kv_reset,
            denoise_cache_rows=self.kv.length,
            cache_evict_seconds=time.monotonic() - started,
            cache_evicted_blocks=len(evicted),
            cache_evicted_block_ids=sorted(evicted),
            cache_evicted_rows=previous.length - self.kv.length,
        )
        self.pending_kv_reset = False
        return self.sequence(part).select(
            lambda group: group["kind"] in ("text", "noisy")
        )

    def commit(
        self, sequence: RealizationSequence, values: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        clean = replace(
            sequence.with_media(*values),
            groups=tuple(
                dict(group, kind="clean") if group["kind"] == "noisy" else group
                for group in sequence.groups
            ),
            time_ids=torch.zeros_like(sequence.time_ids),
        )
        with self.measure("cache_commit_seconds"):
            _, self.kv = self.model(
                clean,
                torch.full((2,), self.clean_time, device=self.device),
                cache=self.kv,
                commit=True,
            )
        self.next_block += 1

    def sample_dmd(
        self, sequence: RealizationSequence, block: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current = sequence.select(
            lambda group: group["block"] == block and group["kind"] in ("text", "noisy")
        )
        times = torch.full(
            (len(sequence.seeds) + 1,), self.clean_time, device=sequence.device
        )
        schedule = rollout_grid(
            self.args.steps, shift=self.args.flow_shift, device=sequence.device
        )
        generator = torch.Generator(device=sequence.device).manual_seed(
            block_seed(self.args.seed, self.observations["sample_id"], block)
        )
        state = tuple(
            torch.randn(
                value.shape,
                device=value.device,
                dtype=torch.float32,
                generator=generator,
            )
            for value in (current.video, current.audio)
        )
        finite_predictions: list[torch.Tensor] = []
        for step in range(self.args.steps):
            times[1:] = schedule[step]
            prediction, _ = self.model(current.with_media(*state), times, cache=self.kv)
            finite_predictions.extend(
                torch.isfinite(value).all() for value in prediction
            )
            state = tuple(
                to_x0(value, velocity.float(), schedule[step])
                for value, velocity in zip(state, prediction)
            )
            if step + 1 < self.args.steps:
                state = tuple(
                    add_noise(
                        value,
                        torch.randn(
                            value.shape,
                            device=value.device,
                            dtype=value.dtype,
                            generator=generator,
                        ),
                        schedule[step + 1],
                    )
                    for value in state
                )
            else:
                pass
        # Note (Junnan Li): An invalid prediction must fail before its clean KV can be committed.
        finite = torch.stack(
            [*finite_predictions, *(torch.isfinite(value).all() for value in state)]
        )
        if not bool(finite.all()):
            raise FloatingPointError("Nonfinite Realization prediction or latent")
        else:
            return state

    @torch.no_grad()
    def generate(
        self, features: dict[str, object], block: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        """Denoise a block and return its latent; commit_pending writes its clean KV before the next block."""
        part = condition(features, block)
        part["position"] = self.position(block)
        # Note (Junnan Li): Only a session's first block prefills the cache; later blocks report zero so every rank reply carries every stage timing.
        metrics: dict[str, object] = {"cache_prefill_seconds": 0.0}
        self.cuda_timings.clear()
        try:
            current = self.current(part, metrics)
            with self.measure("denoise_seconds"):
                values = self.sample_dmd(current, block)
            height, width = self.observations["reference"].shape[-2:]
            video = (
                values[0]
                .reshape(self.geometry.latents, height // 2, width // 2, 24, 2, 2)
                .permute(3, 0, 1, 4, 2, 5)
                .reshape(24, self.geometry.latents, height, width)
            )
            audio = (
                values[1].reshape(2, self.geometry.audio_latents, 32).permute(0, 2, 1)
            )
            latent = dict(
                video=video.cpu().contiguous(), audio=audio.cpu().contiguous()
            )
            metrics.update(
                {
                    name: start.elapsed_time(end) / 1000
                    for name, (start, end) in self.cuda_timings.items()
                }
            )
        except BaseException:
            self.failed = True
            self.kv = None
            raise
        metrics.update(
            denoising_steps=self.args.steps,
            flow_shift=self.args.flow_shift,
            media_cache_policy=ROLLING_MEDIA_CACHE_POLICY,
            current_rows=current.length,
            h50_rows=current.refiner_text.shape[1],
            media_window_start_block=self.start,
            training_equivalent_rows=cost(self.index, self.start, block + 1)[
                "padded_rows"
            ],
        )
        self.pending_commit = (current, values)
        return latent, metrics

    @torch.no_grad()
    def commit_pending(self) -> float:
        """Write the clean KV of the block generate returned; the seconds the forward took on the GPU."""
        current, values = self.pending_commit
        self.pending_commit = None
        try:
            self.commit(current, values)
            start, end = self.cuda_timings["cache_commit_seconds"]
            end.synchronize()
        except BaseException:
            self.failed = True
            self.kv = None
            raise
        return start.elapsed_time(end) / 1000


@dataclass(kw_only=True)
class RankSession:
    seed: int
    features: dict[str, object]
    session: RealizationMediaSession | None = None


class RealizationRank:
    """The Realization model of one tensor-parallel rank and the sessions it serves."""

    def __init__(
        self,
        checkpoint: RealizationCheckpoint,
        arguments: RealizationArguments,
        *,
        device: torch.device,
        tp_size: int,
        rendezvous: str,
        kv_window_tokens: int,
        reference_window_chunks: int,
    ) -> None:
        self.arguments = arguments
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
        self.arguments.rope = checkpoint.rope
        self.model = load_native_realization(checkpoint, device=device)
        self.model.kv_workspace_tokens = kv_window_tokens + WORKSPACE_BLOCK_TOKENS
        self.model.clear_execution_cache()
        torch.cuda.empty_cache()
        self.sessions: dict[str, RankSession] = {}

    def open(self, session_id: str, seed: int, sample_id: str) -> None:
        self.sessions[session_id] = RankSession(
            seed=seed,
            features={
                "sample_id": sample_id,
                "codec": {"mode": DECODE_MODE},
                "protocol": intent_conditioning.PROTOCOL,
                "blocks": [],
                "text_groups": [],
            },
        )

    @torch.inference_mode()
    def append(
        self, session_id: str, block: int, conditioning: RealizationBlock
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """The block's video latent [24, 5, H, W] and audio latent [2, 32, 29], on the CPU."""
        state = self.sessions[session_id]
        features = state.features
        if state.session is None:
            features["reference"] = conditioning.reference
            features["h50"] = conditioning.shared_h50
            features["text_groups"] = [
                dict(
                    start=0,
                    end=conditioning.description_tokens,
                    role="system",
                    block=-1,
                    phase=-1,
                    section="assistant_description",
                ),
                dict(
                    start=conditioning.description_tokens,
                    end=conditioning.shared_h50.shape[0],
                    role="system",
                    block=-1,
                    phase=-1,
                    section="speech_cue",
                ),
            ]
            state.session = RealizationMediaSession(
                self.model,
                features,
                replace(self.arguments, seed=state.seed),
                self.device,
                window_tokens=self.kv_window_tokens,
                reference_window_chunks=self.reference_window_chunks,
            )
            state.session.shared = shared_condition(features)
        else:
            pass
        start = features["h50"].shape[0]
        features["h50"] = torch.cat((features["h50"], conditioning.plan_h50))
        features["text_groups"].append(
            dict(
                start=start,
                end=start + conditioning.plan_h50.shape[0],
                role="assistant",
                block=block,
                phase=0,
                section="assistant_plan",
            )
        )
        features["blocks"].append(
            dict(
                block_id=block,
                start_ms=block * BLOCK_MS,
                end_ms=block * BLOCK_MS + BLOCK_MS,
                frame_start=FRAMES_PER_BLOCK * block,
                frame_stop=FRAMES_PER_BLOCK * (block + 1),
                audio_start_sample=round(
                    block * FRAMES_PER_BLOCK / FRAMES_PER_SECOND * OUTPUT_SAMPLE_RATE_HZ
                ),
                audio_stop_sample=round(
                    (block + 1)
                    * FRAMES_PER_BLOCK
                    / FRAMES_PER_SECOND
                    * OUTPUT_SAMPLE_RATE_HZ
                ),
            )
        )
        state.session.index = budget_index(
            features, self.arguments.height, self.arguments.width, DECODE_MODE
        )
        state.session.pending_kv_reset = conditioning.reset_kv
        latent, metrics = state.session.generate(features, block)
        return latent["video"], latent["audio"], metrics

    @torch.inference_mode()
    def commit(self, session_id: str) -> float:
        return self.sessions[session_id].session.commit_pending()

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        if not self.sessions:
            self.model.clear_execution_cache()
        else:
            pass

    def usage(self, session_id: str) -> tuple[int, int]:
        """KV tokens and bytes the session holds on this rank."""
        state = self.sessions.get(session_id)
        if state is None or state.session is None or state.session.kv is None:
            return 0, 0
        else:
            return state.session.kv.length, state.session.kv.nbytes
