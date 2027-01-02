"""dots.tts-specific continuous-latent head for an SGLang Qwen2 backbone."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from einops import rearrange
from torch import nn

from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.latent_statistics import LatentNormalizer
from sglang_omni.models.dots_tts.tail import (
    STAGING_SLOTS,
    DotsTtsAcousticTail,
    DotsTtsTailSpec,
    PinnedHostRing,
    fuse_dit_for_inference,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cuda_staging import PinnedTransferSlot

if TYPE_CHECKING:
    from dots_tts.modules.backbone.dit_inference import DiTSolver, DiTSolverState
    from dots_tts.modules.backbone.encoder_inference import (
        SemanticEncoderDecodeState,
        SemanticEncoderInference,
    )

else:
    pass

DECODE_STREAM_DEVICE_TYPES = frozenset({"cuda", "xpu"})
XPU_GRAPH_MAX_BATCH = 1


@dataclass(eq=False)
class DotsBatchedEosHandle:
    flags: torch.Tensor
    transfer: PinnedTransferSlot | None


@dataclass
class DotsFlowState:
    fm_sequence: torch.Tensor
    fm_cfg_sequence: torch.Tensor
    fm_null_g_cond: torch.Tensor
    fm_capacity: int
    g_cond: torch.Tensor | None
    rng_state: torch.Tensor | None = None
    fm_seq_len: int = 0
    patch_encoder_state: SemanticEncoderDecodeState | None = None
    dit_state: DiTSolverState | None = None
    prompt_patches: torch.Tensor | None = None
    drop_regenerated_prompt_patch: bool = False
    suppress_first_eos_check: bool = False
    decoded_patches: int = 0
    slot: int | None = None
    all_mods: torch.Tensor | None = None


@dataclass(frozen=True)
class DotsFlowStep:
    latent_patch: torch.Tensor
    feedback_embedding: torch.Tensor
    finished: bool
    emit: bool


class DotsTTSFlowHead(nn.Module):
    """Patch encoder, Flow/MeanFlow DiT and EOS head from the dots model."""

    LENGTH_BUCKETS = (64, 128, 256, 512)

    def __init__(
        self,
        config_dict: Mapping[str, object],
        *,
        llm_hidden_size: int,
        latent_stats_path: str,
        optimize: bool,
    ) -> None:
        super().__init__()
        import_dots_tts()
        from dots_tts.models.dots_tts.config import ModelConfig
        from dots_tts.modules.backbone.dit import DiT
        from dots_tts.modules.backbone.encoder import VAESemanticEncoder

        config = ModelConfig.model_validate(config_dict)
        self.config = config
        self.fm_hidden_size = int(config.DiT.hidden_size)
        self.hidden_patch_size = 1
        self.latent_patch_size = int(config.patch_size)
        self.latent_dim = int(config.latent_dim)
        self.optimize = bool(optimize)
        self.mode: Literal["meanflow", "flow_matching"] = (
            "meanflow"
            if config.meanflow is not None and config.meanflow.enabled
            else "flow_matching"
        )
        dit_mode = (
            "meanflow"
            if self.mode == "meanflow" and config.meanflow.use_duration_embedding
            else "flow_matching"
        )
        self.patch_encoder = VAESemanticEncoder(
            in_dim=self.latent_dim, out_dim=int(llm_hidden_size), config=config
        )
        self.hidden_proj = nn.Linear(int(llm_hidden_size), self.fm_hidden_size)
        self.latent_proj = nn.Linear(self.latent_dim, self.fm_hidden_size)
        self.coordinate_proj = nn.Linear(self.latent_dim, self.fm_hidden_size)
        self.xvec_proj = nn.Sequential(
            nn.Linear(int(config.campplus_embedding_size), self.fm_hidden_size),
            nn.LayerNorm(self.fm_hidden_size),
        )
        self.velocity_field_predictor = DiT(
            in_dim=self.fm_hidden_size,
            out_dim=self.latent_dim,
            transformer_config=config.DiT,
            mode=dit_mode,
        )
        self.eos_proj = nn.Sequential(
            nn.Linear(int(llm_hidden_size), int(llm_hidden_size)),
            nn.SiLU(),
            nn.Linear(int(llm_hidden_size), 2),
        )
        self.io = LatentNormalizer(Path(latent_stats_path))
        self.patch_inference: SemanticEncoderInference | None = None
        self.dit_solver: DiTSolver | None = None
        self.tail: DotsTtsAcousticTail | None = None
        self.batched_nfe: int | None = None
        self.eos_pinned: torch.Tensor | None = None
        self.eos_event: torch.cuda.Event | torch.xpu.Event | None = None
        self.eos_transfers: list[PinnedTransferSlot] = []
        self.pending_eos: list[DotsBatchedEosHandle] = []

    def bucket(self, requested: int) -> int:
        if requested <= 0:
            raise ValueError("dots.tts max audio patch count must be positive")
        else:
            pass
        for bucket in self.LENGTH_BUCKETS:
            if requested <= bucket:
                return bucket
            else:
                pass
        raise ValueError(
            f"dots.tts supports at most {self.LENGTH_BUCKETS[-1]} audio patches"
        )

    def patch_encoder_inference(self) -> SemanticEncoderInference:
        if self.patch_inference is None:
            import_dots_tts()
            from dots_tts.modules.backbone.encoder_inference import (
                SemanticEncoderInference,
            )

            self.patch_inference = SemanticEncoderInference(self.patch_encoder)
        else:
            pass
        return self.patch_inference

    def solver(self) -> DiTSolver:
        if self.dit_solver is None:
            import_dots_tts()
            from dots_tts.modules.backbone.dit_inference import (
                DiTInferenceContext,
                DiTSolver,
            )
            from dots_tts.modules.backbone.layers import RotaryEmbedding

            device_type = next(self.parameters()).device.type
            # note (yao-matrix): CUDA already disables rotary autocast in dots.tts.
            if device_type not in ("cpu", "cuda"):
                for module in self.modules():
                    if isinstance(module, RotaryEmbedding):
                        module.forward = torch.autocast(
                            device_type=device_type, enabled=False
                        )(module.forward)
                    else:
                        pass
            else:
                pass
            self.dit_solver = DiTSolver(
                DiTInferenceContext.from_core(self),
                optimize=self.optimize,
                bucket_resolver=self.bucket,
                meanflow=self.mode == "meanflow",
            )
        else:
            pass
        return self.dit_solver

    @property
    def is_batched(self) -> bool:
        return self.tail is not None

    @property
    def batched_tail(self) -> DotsTtsAcousticTail | None:
        return self.tail

    def init_batched_tail(
        self,
        *,
        num_slots: int,
        nfe: int,
        max_audio_patches: int,
        optimize: bool = False,
        dit_patch_capacity: int | None = None,
    ) -> None:
        parameter = next(self.parameters())
        self.tail = DotsTtsAcousticTail(
            dit=fuse_dit_for_inference(self),
            coordinate_proj=self.coordinate_proj,
            latent_proj=self.latent_proj,
            patch_encoder=self.patch_encoder,
            spec=DotsTtsTailSpec(
                nfe=int(nfe),
                patch_capacity=int(max_audio_patches) + 1,
                num_slots=int(num_slots),
                hidden_patch_size=self.hidden_patch_size,
                latent_patch_size=self.latent_patch_size,
                latent_dim=self.latent_dim,
                fm_hidden_size=self.fm_hidden_size,
                mode=self.mode,
                dit_patch_capacity=dit_patch_capacity,
                max_graph_batch=(
                    XPU_GRAPH_MAX_BATCH if parameter.device.type == "xpu" else None
                ),
            ),
            device=parameter.device,
            dtype=parameter.dtype,
            optimize=optimize,
            null_hidden_row=self.hidden_proj.bias,
        )
        self.batched_nfe = int(nfe)
        self.eos_threshold_ring = PinnedHostRing(
            num_slots, torch.float32, parameter.device
        )
        self.guidance_scale_ring = PinnedHostRing(
            num_slots, parameter.dtype, parameter.device
        )
        self.prepare_batched_eos_staging(int(num_slots), parameter.device)

    def validate_request(
        self,
        *,
        num_steps: int,
        ode_method: str,
        prompt_patch_count: int | None = None,
        total_span_count: int | None = None,
    ) -> None:
        if not self.is_batched:
            return
        else:
            pass
        if int(num_steps) != self.batched_nfe:
            raise ValueError(
                f"dots.tts num_steps is fixed for continuous batching: requested={num_steps} engine={self.batched_nfe}"
            )
        else:
            pass
        if str(ode_method) != "euler":
            raise ValueError("dots.tts continuous batching currently requires euler")
        else:
            pass
        if prompt_patch_count is not None and int(prompt_patch_count) <= 0:
            raise ValueError(
                "dots.tts continuous batching requires reference audio with its transcript"
            )
        else:
            pass
        max_spans = int(self.tail.spec.patch_capacity)
        if total_span_count is not None and int(total_span_count) > max_spans:
            raise ValueError(
                f"dots.tts request needs {total_span_count} audio spans but the engine tail fits {max_spans}; raise the latent_engine max_generate_length or lower the request limit"
            )
        else:
            pass

    @torch.inference_mode()
    def new_batched_request(
        self,
        *,
        prompt_latents: torch.Tensor | None,
        speaker_embedding: torch.Tensor | None,
        speaker_scale: float,
        rng: int | torch.Tensor | None,
    ) -> tuple[DotsFlowState, torch.Tensor | None]:
        """Initialize a tail slot. Only streaming units start without audio history."""
        assert self.tail is not None
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        slot = self.tail.acquire_slot()
        try:
            self.tail.initialize_slot_rng(slot, rng)
            speaker_conditioning = None
            if speaker_embedding is not None:
                speaker_embedding = speaker_embedding.to(device=device, dtype=dtype)
                speaker_conditioning = self.xvec_proj(
                    speaker_embedding * float(speaker_scale)
                )
            else:
                pass
            slot_modulations = self.tail.build_slot_modulations(speaker_conditioning)
            empty = parameter.new_empty(0)
            has_prompt = prompt_latents is not None
            if has_prompt:
                prompt_latents = prompt_latents.to(device=device, dtype=dtype)
                prompt_embeddings = self.tail.encode_prompt_patches(
                    slot, self.patch_encoder_input(prompt_latents)
                ).unsqueeze(0)
                prompt_patches = rearrange(
                    self.io.normalize(prompt_latents).to(dtype=dtype),
                    "b (s p) d -> b s p d",
                    p=self.latent_patch_size,
                )
            else:
                prompt_embeddings = None
                prompt_patches = empty.reshape(
                    1, 0, self.latent_patch_size, self.latent_dim
                )
                self.tail.seed_fm_history(
                    slot,
                    fm_rows=empty.reshape(0, self.fm_hidden_size),
                    all_mods=slot_modulations,
                )
            return (
                DotsFlowState(
                    fm_sequence=empty,
                    fm_cfg_sequence=empty,
                    fm_null_g_cond=empty,
                    fm_capacity=0,
                    g_cond=speaker_conditioning,
                    prompt_patches=prompt_patches,
                    drop_regenerated_prompt_patch=has_prompt,
                    suppress_first_eos_check=has_prompt,
                    slot=slot,
                    all_mods=slot_modulations,
                ),
                prompt_embeddings,
            )
        except BaseException:
            self.tail.release_slot(slot)
            raise

    @torch.inference_mode()
    def new_request(
        self,
        *,
        max_audio_patch_count: int,
        prompt_latents: torch.Tensor | None,
        speaker_embedding: torch.Tensor | None,
        speaker_scale: float,
        rng: int | torch.Tensor | None,
    ) -> tuple[DotsFlowState, torch.Tensor | None]:
        if self.is_batched:
            if prompt_latents is None or prompt_latents.numel() == 0:
                raise ValueError(
                    "dots.tts continuous batching requires reference audio"
                )
            else:
                pass
            return self.new_batched_request(
                prompt_latents=prompt_latents,
                speaker_embedding=speaker_embedding,
                speaker_scale=speaker_scale,
                rng=rng,
            )
        else:
            pass
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype
        capacity_patches = (
            self.bucket(max_audio_patch_count)
            if self.optimize
            else int(max_audio_patch_count)
        )
        fm_capacity = capacity_patches * (
            self.hidden_patch_size + self.latent_patch_size
        )
        g_cond = None
        if speaker_embedding is not None:
            speaker_embedding = speaker_embedding.to(device=device, dtype=dtype)
            g_cond = self.xvec_proj(speaker_embedding * float(speaker_scale))
        else:
            pass
        rng_state = None
        if isinstance(rng, torch.Tensor):
            rng_state = rng.detach().cpu().clone()
        elif rng is not None:
            rng_state = torch.Generator(device=device).manual_seed(int(rng)).get_state()
        else:
            pass
        state = DotsFlowState(
            fm_sequence=torch.zeros(
                (1, fm_capacity, self.fm_hidden_size), device=device, dtype=dtype
            ),
            fm_cfg_sequence=torch.zeros(
                (1, fm_capacity, self.fm_hidden_size), device=device, dtype=dtype
            ),
            fm_null_g_cond=torch.zeros(
                (1, self.fm_hidden_size), device=device, dtype=dtype
            ),
            fm_capacity=fm_capacity,
            g_cond=g_cond,
            rng_state=rng_state,
        )
        if prompt_latents is None or prompt_latents.numel() == 0:
            return (state, None)
        else:
            pass
        prompt_latents = prompt_latents.to(device=device, dtype=dtype)
        patch_input = self.patch_encoder_input(prompt_latents)
        (
            prompt_embeddings,
            state.patch_encoder_state,
        ) = self.patch_encoder_inference().prefill_with_state(
            patch_input,
            None,
            optimize=self.optimize,
            bucket_resolver=self.bucket,
            dtype=dtype,
        )
        state.prompt_patches = rearrange(
            self.io.normalize(prompt_latents).to(dtype=dtype),
            "b (s p) d -> b s p d",
            p=self.latent_patch_size,
        )
        state.drop_regenerated_prompt_patch = True
        state.suppress_first_eos_check = True
        return (state, prompt_embeddings)

    @torch.inference_mode()
    def replay_feedback(
        self, state: DotsFlowState, decoded_latent_patches: list[torch.Tensor]
    ) -> torch.Tensor:
        assert decoded_latent_patches
        rows = []
        for patch in decoded_latent_patches:
            normalized = self.io.normalize(patch.to(device=state.fm_sequence.device))
            patch_input = self.patch_encoder_input(normalized, already_normalized=True)
            if state.slot is None:
                (
                    feedback,
                    state.patch_encoder_state,
                ) = self.patch_encoder_inference().decode_patch_with_state(
                    patch_input,
                    state.patch_encoder_state,
                    optimize=self.optimize,
                    bucket_resolver=self.bucket,
                    dtype=state.fm_sequence.dtype,
                )
            else:
                feedback = self.tail.encode_feedback([state.slot], patch_input)
            rows.append(feedback.reshape(-1, feedback.shape[-1])[-1])
        return torch.stack(rows)

    @torch.inference_mode()
    def initialize_history(
        self,
        state: DotsFlowState,
        *,
        hidden_states: torch.Tensor,
        prompt_span_positions: torch.Tensor,
        audio_span_token_ids: set[int],
        generation_schedule: torch.Tensor,
        prefill_end: int,
        decoded_latent_patches: list[torch.Tensor],
    ) -> None:
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(0)
        else:
            pass
        decoded_count = len(decoded_latent_patches)
        assert hidden_states.shape[:2] == (1, int(prefill_end) + decoded_count)
        if state.slot is not None:
            prompt_patches = state.prompt_patches
            if prompt_patches is None or state.all_mods is None:
                raise RuntimeError("dots.tts batched prompt state is incomplete")
            else:
                pass
            if prompt_span_positions.numel() != prompt_patches.size(1) or bool(
                torch.any(prompt_span_positions <= 0)
            ):
                raise RuntimeError("dots.tts prompt spans do not match prompt latents")
            else:
                pass
            if not prompt_span_positions.numel() and not decoded_count:
                return
            else:
                pass
            positions = prompt_span_positions.to(
                device=hidden_states.device, dtype=torch.long
            )
            hidden_rows = self.hidden_proj(hidden_states[0, positions - 1])
            latent_rows = self.latent_proj(prompt_patches[0])
            prompt_fm_rows = torch.cat(
                [hidden_rows[:, None], latent_rows], dim=1
            ).reshape(-1, self.fm_hidden_size)
            if not decoded_count:
                self.tail.seed_fm_history(
                    state.slot, fm_rows=prompt_fm_rows, all_mods=state.all_mods
                )
                return
            else:
                pass
            fm_parts = [prompt_fm_rows]
            conditioning_hidden = hidden_states[
                0, prefill_end - 1 : prefill_end - 1 + decoded_count
            ]
            normalized = self.io.normalize(
                torch.cat(
                    [
                        patch.to(device=hidden_states.device)
                        for patch in decoded_latent_patches
                    ],
                    dim=1,
                )
            ).to(dtype=state.fm_sequence.dtype)
            decoded_patches = normalized.reshape(
                decoded_count, self.latent_patch_size, self.latent_dim
            )
            decoded_hidden_rows = self.hidden_proj(conditioning_hidden)
            decoded_latent_rows = self.latent_proj(decoded_patches)
            fm_parts.append(
                torch.cat(
                    [decoded_hidden_rows[:, None], decoded_latent_rows], dim=1
                ).reshape(-1, self.fm_hidden_size)
            )
            self.tail.seed_fm_history(
                state.slot, fm_rows=torch.cat(fm_parts, dim=0), all_mods=state.all_mods
            )
            state.drop_regenerated_prompt_patch = False
            state.suppress_first_eos_check = False
            state.decoded_patches = decoded_count
            return
        else:
            pass
        prompt_patches = state.prompt_patches
        cursor = 0
        for prompt_index, span_position in enumerate(
            prompt_span_positions.detach().cpu().tolist()
        ):
            if span_position > cursor:
                self.append_hidden(
                    state, hidden_states[:, span_position - 1 : span_position]
                )
            else:
                pass
            if prompt_patches is None:
                raise RuntimeError("dots.tts prompt spans require prompt latents")
            else:
                pass
            self.append_history(state, prompt_patches[:, prompt_index])
            next_position = span_position + 1
            if (
                next_position < generation_schedule.shape[1]
                and int(generation_schedule[0, next_position]) in audio_span_token_ids
            ):
                self.append_hidden(
                    state, hidden_states[:, span_position : span_position + 1]
                )
            else:
                pass
            cursor = next_position
        if prefill_end > cursor:
            self.append_hidden(state, hidden_states[:, prefill_end - 1 : prefill_end])
        else:
            pass
        for patch_index, patch in enumerate(decoded_latent_patches):
            self.append_history(
                state,
                self.io.normalize(patch.to(device=hidden_states.device)).to(
                    dtype=state.fm_sequence.dtype
                ),
            )
            next_hidden_position = prefill_end + patch_index
            self.append_hidden(
                state, hidden_states[:, next_hidden_position : next_hidden_position + 1]
            )
        if decoded_count:
            state.drop_regenerated_prompt_patch = False
            state.suppress_first_eos_check = False
            state.decoded_patches = decoded_count
        else:
            pass

    @torch.inference_mode()
    def append_hidden(self, state: DotsFlowState, hidden_states: torch.Tensor) -> None:
        hidden = hidden_states[:, -self.hidden_patch_size :]
        projected = self.hidden_proj(hidden)
        null_projected = self.hidden_proj.bias.view(1, 1, -1).expand_as(projected)
        start, end = self.reserve(state, projected.shape[1])
        state.fm_sequence[:, start:end].copy_(projected)
        state.fm_cfg_sequence[:, start:end].copy_(null_projected)
        state.fm_seq_len = end

    @torch.inference_mode()
    def decode_next(
        self,
        state: DotsFlowState,
        *,
        hidden_states: torch.Tensor,
        num_steps: int,
        ode_method: str,
        guidance_scale: float,
        eos_threshold: float,
    ) -> DotsFlowStep:
        should_check_eos = not (
            state.suppress_first_eos_check and state.decoded_patches == 0
        )
        eos_hit: torch.Tensor | None = None
        if should_check_eos:
            eos_hit = (
                self.eos_proj(hidden_states)
                .softmax(dim=-1)[:, -1, 1]
                .gt(float(eos_threshold))
                .reshape(())
            )
            if eos_hit.device.type == "cuda":
                if self.eos_pinned is None:
                    self.eos_pinned = torch.zeros((), dtype=torch.bool, pin_memory=True)
                else:
                    pass
                self.eos_pinned.copy_(eos_hit, non_blocking=True)
            else:
                pass
        else:
            pass

        if state.dit_state is None:
            import_dots_tts()
            from dots_tts.modules.backbone.dit_inference import DiTSolverState

            state.dit_state = DiTSolverState()
        else:
            pass
        solver = self.solver()
        dtype = state.fm_sequence.dtype
        device_type = state.fm_sequence.device.type
        with (
            self.request_rng(state),
            torch.autocast(
                device_type=device_type,
                dtype=dtype,
                enabled=device_type != "cpu"
                and dtype in {torch.float16, torch.bfloat16},
            ),
        ):
            normalized_patch = solver.decode_next(
                state.dit_state,
                sequence=state.fm_sequence,
                cfg_sequence=state.fm_cfg_sequence,
                fm_seq_len=state.fm_seq_len,
                null_g_cond=state.fm_null_g_cond,
                g_cond=state.g_cond,
                nfe=int(num_steps),
                ode_method=str(ode_method),
                guidance_scale=float(guidance_scale),
            )
        self.append_history(state, normalized_patch)
        latent_patch = self.io.denormalize(normalized_patch)
        emit = not state.drop_regenerated_prompt_patch
        # note (0xtoward): The vocoder can read the patch on another stream as soon as the EOS check returns.
        if latent_patch.device.type in DECODE_STREAM_DEVICE_TYPES and (
            emit or should_check_eos
        ):
            if self.eos_event is None:
                self.eos_event = torch.get_device_module(latent_patch.device).Event()
            else:
                pass
            self.eos_event.record()
            ready = self.eos_event
        else:
            ready = None
        (
            feedback,
            state.patch_encoder_state,
        ) = self.patch_encoder_inference().decode_patch_with_state(
            self.patch_encoder_input(normalized_patch, already_normalized=True),
            state.patch_encoder_state,
            optimize=self.optimize,
            bucket_resolver=self.bucket,
            dtype=state.fm_sequence.dtype,
        )
        if ready is not None:
            ready.synchronize()
        else:
            pass
        if eos_hit is None:
            finished = False
        elif eos_hit.device.type == "cuda":
            finished = bool(self.eos_pinned.item())
        else:
            finished = bool(eos_hit.item())
        state.drop_regenerated_prompt_patch = False
        state.decoded_patches += 1
        return DotsFlowStep(
            latent_patch=latent_patch,
            feedback_embedding=feedback,
            finished=finished,
            emit=emit,
        )

    def decode_batch(
        self,
        states: list[DotsFlowState],
        *,
        hidden_states: torch.Tensor,
        num_steps: list[int],
        ode_methods: list[str],
        guidance_scales: list[float],
        eos_thresholds: list[float],
        append_hidden: bool,
        check_eos: list[bool] | None = None,
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> list[DotsFlowStep]:
        steps, _ = self.decode_batch_with_eos(
            states,
            hidden_states=hidden_states,
            num_steps=num_steps,
            ode_methods=ode_methods,
            guidance_scales=guidance_scales,
            eos_thresholds=eos_thresholds,
            append_hidden=append_hidden,
            check_eos=check_eos,
            preroll_patches=preroll_patches,
        )
        return steps

    @torch.inference_mode()
    def decode_batch_with_eos(
        self,
        states: list[DotsFlowState],
        *,
        hidden_states: torch.Tensor,
        num_steps: list[int],
        ode_methods: list[str],
        guidance_scales: list[float],
        eos_thresholds: list[float],
        append_hidden: bool,
        check_eos: list[bool] | None = None,
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> tuple[list[DotsFlowStep], DotsBatchedEosHandle | None]:
        if not self.is_batched:
            if len(states) != 1:
                raise RuntimeError("dots.tts single-stream tail received a batch")
            else:
                pass
            hidden = hidden_states[:1]
            if hidden.ndim == 2:
                hidden = hidden.unsqueeze(1)
            else:
                pass
            if append_hidden:
                self.append_hidden(states[0], hidden)
            else:
                pass
            step = self.decode_next(
                states[0],
                hidden_states=hidden,
                num_steps=num_steps[0],
                ode_method=ode_methods[0],
                guidance_scale=guidance_scales[0],
                eos_threshold=eos_thresholds[0],
            )
            return [step], None
        else:
            pass
        if len(self.pending_eos) == STAGING_SLOTS:
            raise RuntimeError(
                "dots.tts batched EOS staging overwritten before resolve_batched_eos"
            )
        else:
            pass
        for steps, method in zip(num_steps, ode_methods, strict=True):
            self.validate_request(num_steps=steps, ode_method=method)
        hidden = hidden_states[:, -1] if hidden_states.ndim == 3 else hidden_states
        logits = self.eos_proj(hidden)
        if check_eos is not None:
            # note (bianyutong): Incremental replies compare the full-precision EOS probability.
            logits = logits.float()
        else:
            pass
        probabilities = logits.softmax(dim=-1)[:, 1]
        effective_thresholds = [
            (
                2.0
                if (state.suppress_first_eos_check and state.decoded_patches == 0)
                or (check_eos is not None and not check_eos[row])
                else float(threshold)
            )
            for row, (state, threshold) in enumerate(
                zip(states, eos_thresholds, strict=True)
            )
        ]
        thresholds = self.eos_threshold_ring.upload(effective_thresholds).to(
            probabilities.dtype
        )
        eos_hits = probabilities.gt(thresholds)
        slots = [state.slot for state in states]
        if any((slot is None for slot in slots)):
            raise RuntimeError("dots.tts batched request is missing its tail slot")
        else:
            pass
        normalized = self.sample_patches(
            slots,
            hidden_states=hidden,
            guidance_scales=guidance_scales,
            preroll_patches=preroll_patches,
        )
        latent_patches, feedback = self.encode_patches(slots, normalized)
        self.tail.note_decode_cycle()
        results = []
        for row, state in enumerate(states):
            emit = not state.drop_regenerated_prompt_patch
            state.drop_regenerated_prompt_patch = False
            state.decoded_patches += 1
            results.append(
                DotsFlowStep(
                    latent_patch=latent_patches[row : row + 1],
                    feedback_embedding=feedback[row],
                    finished=False,
                    emit=emit,
                )
            )
        return results, self.stage_batched_eos(eos_hits)

    @torch.inference_mode()
    def sample_patches(
        self,
        slots: list[int],
        *,
        hidden_states: torch.Tensor,
        guidance_scales: list[float],
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Sample patches and advance the history with the accepted latents."""
        assert self.tail is not None
        hidden = hidden_states[:, -1] if hidden_states.ndim == 3 else hidden_states
        if self.mode == "flow_matching":
            guidance_tensor = self.guidance_scale_ring.upload(guidance_scales).to(
                hidden.dtype
            )
        else:
            guidance_tensor = None
        return self.tail.sample_patches(
            slots,
            fm_hidden_rows=self.hidden_proj(hidden),
            preroll_patches=preroll_patches,
            guidance_scales=guidance_tensor,
        )

    @torch.inference_mode()
    def encode_patches(
        self, slots: list[int], normalized_patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return denormalized latents and feedback embeddings."""
        assert self.tail is not None
        latent_patches = self.io.denormalize(normalized_patches)
        encoder_input = (
            normalized_patches
            if self.patch_encoder.expects_normalized_input
            else latent_patches
        )
        feedback = self.tail.encode_feedback(
            slots, encoder_input.to(dtype=next(self.patch_encoder.parameters()).dtype)
        )
        return latent_patches, feedback

    @property
    def has_pending_batched_eos(self) -> bool:
        return bool(self.pending_eos)

    def retire_batched_eos(self, handle: DotsBatchedEosHandle) -> None:
        if handle not in self.pending_eos:
            return
        else:
            self.pending_eos.remove(handle)
        if handle.transfer is not None and not handle.transfer.query():
            handle.transfer.synchronize()
        else:
            pass

    def resolve_batched_eos(
        self, handle: DotsBatchedEosHandle | None = None
    ) -> list[bool]:
        if not self.pending_eos:
            return []
        elif handle is None:
            handle = self.pending_eos[0]
        elif handle not in self.pending_eos:
            return []
        else:
            pass
        self.retire_batched_eos(handle)
        return handle.flags.tolist()

    def prepare_batched_eos_staging(self, capacity: int, device: torch.device) -> None:
        while self.pending_eos:
            self.retire_batched_eos(self.pending_eos[-1])
        self.eos_transfers = (
            [
                PinnedTransferSlot(device, torch.bool, initial_capacity=capacity)
                for _ in range(STAGING_SLOTS)
            ]
            if device.type == "cuda" and current_platform.is_cuda()
            else []
        )

    def stage_batched_eos(self, eos_hits: torch.Tensor) -> DotsBatchedEosHandle | None:
        if eos_hits.ndim != 1:
            raise RuntimeError(
                f"dots.tts batched EOS flags must be rank-1, got {tuple(eos_hits.shape)}"
            )
        elif not eos_hits.numel():
            return None
        elif len(self.pending_eos) == STAGING_SLOTS:
            raise RuntimeError(
                "dots.tts batched EOS staging overwritten before resolve_batched_eos"
            )
        else:
            pass
        if self.eos_transfers:
            transfer = next(
                slot
                for slot in self.eos_transfers
                if all(slot is not handle.transfer for handle in self.pending_eos)
            )
            transfer.ensure_capacity(eos_hits.numel())
            flags = transfer.view(eos_hits.numel())
            flags.copy_(eos_hits, non_blocking=True)
            transfer.record(None)
        else:
            transfer = None
            flags = eos_hits.to(device="cpu", dtype=torch.bool, copy=True)
        handle = DotsBatchedEosHandle(flags, transfer)
        self.pending_eos.append(handle)
        return handle

    def release_request(self, state: DotsFlowState | None) -> None:
        if state is not None and state.slot is not None and (self.tail is not None):
            slot, state.slot = (state.slot, None)
            self.tail.release_slot(slot)
        else:
            pass

    def suspend_request(self, state: DotsFlowState) -> torch.Tensor | None:
        if state.slot is not None:
            rng_state = self.tail.slot_rng_state(state.slot)
            self.release_request(state)
            return rng_state
        else:
            pass
        return None if state.rng_state is None else state.rng_state.clone()

    @contextmanager
    def request_rng(self, state: DotsFlowState) -> Iterator[None]:
        if state.rng_state is None:
            yield
            return
        else:
            pass
        device = state.fm_sequence.device
        if device.type == "cpu":
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(state.rng_state)
                try:
                    yield
                finally:
                    state.rng_state = torch.get_rng_state()
            return
        else:
            pass
        # Accelerator generators (CUDA, XPU, ...) keep their own Philox state;
        # route through the device module so the state lands on that generator.
        device_module = torch.get_device_module(device)
        device_index = (
            device.index if device.index is not None else device_module.current_device()
        )
        with torch.random.fork_rng(devices=[device_index], device_type=device.type):
            device_module.set_rng_state(state.rng_state, device_index)
            try:
                yield
            finally:
                state.rng_state = device_module.get_rng_state(device_index)

    def patch_encoder_input(
        self, latents: torch.Tensor, *, already_normalized: bool = False
    ) -> torch.Tensor:
        if self.patch_encoder.expects_normalized_input:
            value = latents if already_normalized else self.io.normalize(latents)
        else:
            value = self.io.denormalize(latents) if already_normalized else latents
        return value.to(dtype=next(self.patch_encoder.parameters()).dtype)

    def append_history(self, state: DotsFlowState, latent_patch: torch.Tensor) -> None:
        projected = self.latent_proj(latent_patch)
        start, end = self.reserve(state, projected.shape[1])
        state.fm_sequence[:, start:end].copy_(projected)
        state.fm_cfg_sequence[:, start:end].copy_(projected)
        state.fm_seq_len = end

    @staticmethod
    def reserve(state: DotsFlowState, length: int) -> tuple[int, int]:
        start = int(state.fm_seq_len)
        end = start + int(length)
        if end > state.fm_capacity:
            raise RuntimeError(
                f"dots.tts flow history exceeded capacity ({end}>{state.fm_capacity})"
            )
        else:
            pass
        return (start, end)


__all__ = ["DotsFlowState", "DotsFlowStep", "DotsTTSFlowHead"]
