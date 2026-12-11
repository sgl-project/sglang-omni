# SPDX-License-Identifier: Apache-2.0
"""Map dots.tts pipeline state onto SGLang's native request lifecycle."""

from __future__ import annotations

import collections
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.dots_tts.payload_types import (
    DotsTTSState,
    load_dots_tts_state,
    store_dots_tts_state,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.types import RequestOutput

if TYPE_CHECKING:
    from sglang_omni.models.dots_tts.flow_head import DotsFlowState
else:
    pass


@dataclass(frozen=True)
class DotsFlowResume:
    rng_state: torch.Tensor | None


@dataclass
class DotsTTSSGLangRequestData(SGLangARRequestData):
    state: DotsTTSState = field(default_factory=DotsTTSState)
    generation_schedule: torch.Tensor | None = None
    span_positions: torch.Tensor | None = None
    prompt_span_positions: torch.Tensor | None = None
    prefill_end: int = 0
    flow_state: DotsFlowState | DotsFlowResume | None = None
    latest_latent_patch: torch.Tensor | None = None
    latent_patches: list[torch.Tensor] = field(default_factory=list)
    decoded_latent_patches: list[torch.Tensor] = field(default_factory=list)
    stream_metadata: dict[str, object] | None = None
    chunk_id: int = 0
    control_token_id: int = 0
    engine_start_s: float = 0.0
    is_incremental_session: bool = False
    session_id: str = ""
    max_audio_patches: int = 500
    check_eos: bool = False
    preroll_patches: tuple[torch.Tensor, ...] = ()
    session_patch_index: int = 0
    release_flow_on_finish: bool = False
    eos_reached: bool = False
    eos_probs: list[float] = field(default_factory=list)
    latest_patch_is_preroll: bool = False
    emitted_preroll_flags: list[bool] = field(default_factory=list)
    record_raw_latents: bool = False
    raw_latent_patches: list[torch.Tensor] = field(default_factory=list)
    pending_noise_patches: collections.deque[torch.Tensor] = field(
        default_factory=collections.deque
    )


def build_sglang_dots_tts_request(
    payload: StagePayload,
) -> DotsTTSSGLangRequestData:
    state = load_dots_tts_state(payload)
    schedule = state.generation_schedule
    if schedule is None:
        raise RuntimeError("dots.tts preprocessing did not build a generation schedule")
    else:
        pass
    if schedule.ndim == 1:
        schedule = schedule.unsqueeze(0)
    else:
        pass
    audio_ids = {int(value) for value in state.audio_span_token_ids}
    if not audio_ids:
        raise RuntimeError("dots.tts preprocessing did not resolve audio span ids")
    else:
        pass
    schedule_row = schedule[0]
    span_positions = torch.nonzero(
        torch.isin(schedule_row, torch.tensor(sorted(audio_ids))), as_tuple=False
    ).squeeze(-1)
    prompt_frames = 0 if state.prompt_latents is None else state.prompt_latents.shape[1]
    prompt_patch_count = 0
    if state.prompt_latents is not None:
        configured_patch_size = int(state.latent_patch_size)
        if configured_patch_size <= 0:
            raise RuntimeError("dots.tts state is missing latent_patch_size")
        else:
            pass
        if prompt_frames % configured_patch_size:
            raise ValueError("dots.tts prompt latents are not patch aligned")
        else:
            pass
        prompt_patch_count = prompt_frames // configured_patch_size
    else:
        pass
    if span_positions.numel() <= prompt_patch_count:
        raise ValueError(
            "dots.tts generation schedule has no audio span after prompt prefill"
        )
    else:
        pass
    prefill_end = int(span_positions[prompt_patch_count].item())
    remaining_spans = int(span_positions.numel()) - prompt_patch_count
    discarded_patch_count = int(prompt_patch_count > 0)
    if remaining_spans <= discarded_patch_count:
        raise ValueError(
            "dots.tts prompt prefill requires one regenerated prompt patch "
            "and at least one payload patch"
        )
    else:
        pass
    generation_budget = remaining_spans
    if state.max_new_tokens is not None:
        generation_budget = min(
            generation_budget,
            int(state.max_new_tokens) + discarded_patch_count,
        )
    else:
        pass
    input_ids = schedule[0, :prefill_end].to(dtype=torch.long).tolist()
    control_token_id = int(schedule[0, span_positions[prompt_patch_count]])

    sampling_params = SamplingParams(
        max_new_tokens=generation_budget,
        temperature=0.0,
        stop_token_ids=[],
    )
    sampling_params.normalize(None)
    sampling_params.verify(int(state.vocab_size))
    req = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=input_ids,
        sampling_params=sampling_params,
        eos_token_ids=set(),
        vocab_size=int(state.vocab_size),
    )
    req.tokenizer = None
    req._input_embeds_are_projected = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    return DotsTTSSGLangRequestData(
        state=state,
        stage_payload=payload,
        req=req,
        output_ids=req.output_ids,
        input_ids=schedule[:, :prefill_end],
        generation_schedule=schedule,
        span_positions=span_positions,
        prompt_span_positions=span_positions[:prompt_patch_count],
        prefill_end=prefill_end,
        max_new_tokens=generation_budget,
        input_embeds_are_projected=True,
        control_token_id=control_token_id,
        engine_start_s=time.perf_counter(),
        stream_metadata={
            "modality": "audio_latents",
            "stream": bool(state.stream),
        },
    )


def build_incremental_dots_tts_request(
    payload: StagePayload,
    *,
    session_id: str,
    input_ids: list[int],
    vocab_size: int,
    control_token_id: int,
    max_new_tokens: int,
    state: DotsTTSState,
    max_audio_patches: int = 500,
    check_eos: bool = False,
    preroll_patches: tuple[torch.Tensor, ...] = (),
    release_flow_on_finish: bool = False,
    record_raw_latents: bool = False,
    noise_patches: tuple[torch.Tensor, ...] = (),
) -> DotsTTSSGLangRequestData:
    """Build one continuation unit of a streaming session that shares a flow slot."""
    sampling_params = SamplingParams(
        max_new_tokens=int(max_new_tokens),
        temperature=0.0,
        stop_token_ids=[],
    )
    sampling_params.normalize(None)
    sampling_params.verify(int(vocab_size))
    request = Req(
        rid=payload.request_id,
        origin_input_text="",
        origin_input_ids=list(input_ids),
        sampling_params=sampling_params,
        eos_token_ids=set(),
        vocab_size=int(vocab_size),
    )
    request.tokenizer = None
    request._input_embeds_are_projected = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    request._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    return DotsTTSSGLangRequestData(
        state=state,
        stage_payload=payload,
        req=request,
        output_ids=request.output_ids,
        input_ids=torch.tensor([list(input_ids)], dtype=torch.long),
        max_new_tokens=int(max_new_tokens),
        input_embeds_are_projected=True,
        control_token_id=int(control_token_id),
        engine_start_s=time.perf_counter(),
        stream_metadata={"modality": "audio_latents", "stream": True},
        is_incremental_session=True,
        session_id=session_id,
        max_audio_patches=int(max_audio_patches),
        check_eos=bool(check_eos),
        preroll_patches=tuple(preroll_patches),
        release_flow_on_finish=bool(release_flow_on_finish),
        record_raw_latents=bool(record_raw_latents),
        pending_noise_patches=collections.deque(noise_patches),
    )


def build_stream_output(
    request_id: str,
    data: DotsTTSSGLangRequestData,
    req_output: RequestOutput,
) -> Iterator[OutgoingMessage]:
    del req_output
    latent = data.latest_latent_patch
    data.latest_latent_patch = None
    if latent is None or not data.state.stream:
        return
    else:
        pass
    metadata = dict(data.stream_metadata or {})
    metadata["chunk_id"] = data.chunk_id
    data.chunk_id += 1
    yield OutgoingMessage(
        request_id=request_id,
        type="stream",
        target="vocoder",
        data=latent,
        metadata=metadata,
    )


def apply_latent_result(data: DotsTTSSGLangRequestData) -> StagePayload:
    state = data.state
    if not data.latent_patches:
        raise RuntimeError("dots.tts generated no payload latent patches")
    else:
        pass
    state.generated_latents = torch.cat(data.latent_patches, dim=1)
    state.prompt_tokens = int(data.input_ids.numel())
    state.completion_tokens = len(data.latent_patches)
    state.engine_time_s = time.perf_counter() - data.engine_start_s
    state.finish_reason = data.finish_reason
    return store_dots_tts_state(data.stage_payload, state)


__all__ = [
    "DotsTTSSGLangRequestData",
    "apply_latent_result",
    "build_incremental_dots_tts_request",
    "build_sglang_dots_tts_request",
    "build_stream_output",
]
