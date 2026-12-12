# SPDX-License-Identifier: Apache-2.0
"""Stage 2 streaming Talker on the shared dots.tts engine, with a pluggable Flash TTS backend."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Literal, TypedDict

from sglang_omni.models.amphionlive.flash_talker import PluggableFlashTalkerBackend
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    JsonObject,
    require_float,
    require_int,
)
from sglang_omni.models.amphionlive.talker_async import (
    DEFAULT_RUN_AHEAD_MS,
    AsyncTalkerBackend,
)
from sglang_omni.models.amphionlive.talker_utils import (
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_ODE_STEPS,
    DEFAULT_SPEECH_DELAY_FRAMES,
    DOTS_SAMPLE_RATE_HZ,
    PATCH_DURATION_MS,
    PCM16_SAMPLE_BYTES,
    TalkerFrameInput,
    TalkerStepOutput,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import INTERRUPT, control_type
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

DEFAULT_MAX_STATE_BYTES_PER_SESSION = 4 << 30
MIN_ASYNC_TALKER_CONCURRENCY = 4
TalkerBackend = AsyncTalkerBackend | PluggableFlashTalkerBackend


def session_key_for(session_identity: SessionIdentity) -> str:
    return f"{session_identity.id}:{session_identity.open_index}"


def parse_talker_frame_input(raw_data: object, fallback_eos: bool) -> TalkerFrameInput:
    """Narrow Stage 1 payload dictionary into a concrete TalkerFrameInput."""
    if not isinstance(raw_data, Mapping):
        return TalkerFrameInput(frame_index=0, eos=fallback_eos)
    else:
        pass
    frame_index_val = raw_data.get("frame_index", 0)
    frame_index = (
        frame_index_val
        if isinstance(frame_index_val, int) and not isinstance(frame_index_val, bool)
        else 0
    )
    eos_val = raw_data.get("eos", fallback_eos)
    eos = eos_val if isinstance(eos_val, bool) else fallback_eos
    reply_id_val = raw_data.get("reply_id")
    reply_id = (
        reply_id_val
        if isinstance(reply_id_val, int) and not isinstance(reply_id_val, bool)
        else None
    )
    reply_started_val = raw_data.get("reply_started", False)
    reply_started = reply_started_val if isinstance(reply_started_val, bool) else False
    reply_forced_val = raw_data.get("reply_forced", False)
    reply_forced = reply_forced_val if isinstance(reply_forced_val, bool) else False
    delay_val = raw_data.get("speech_delay_frames", DEFAULT_SPEECH_DELAY_FRAMES)
    speech_delay_frames = (
        delay_val
        if isinstance(delay_val, int) and not isinstance(delay_val, bool)
        else DEFAULT_SPEECH_DELAY_FRAMES
    )
    delta_raw = raw_data.get("reply_text_delta")
    if not isinstance(delta_raw, str):
        alt_delta = raw_data.get("text_delta", "")
        reply_text_delta = alt_delta if isinstance(alt_delta, str) else ""
    else:
        reply_text_delta = delta_raw
    reply_text_val = raw_data.get("reply_text", "")
    reply_text = reply_text_val if isinstance(reply_text_val, str) else ""
    reply_finished_val = raw_data.get("reply_finished", False)
    reply_finished = (
        reply_finished_val if isinstance(reply_finished_val, bool) else False
    )
    done_reason_val = raw_data.get("reply_done_reason")
    reply_done_reason = done_reason_val if isinstance(done_reason_val, str) else None
    prev_finished_val = raw_data.get("previous_reply_finished", False)
    previous_reply_finished = (
        prev_finished_val if isinstance(prev_finished_val, bool) else False
    )
    prev_id_val = raw_data.get("previous_reply_id")
    previous_reply_id = (
        prev_id_val
        if isinstance(prev_id_val, int) and not isinstance(prev_id_val, bool)
        else None
    )
    prev_text_val = raw_data.get("previous_reply_text", "")
    previous_reply_text = prev_text_val if isinstance(prev_text_val, str) else ""
    prev_reason_val = raw_data.get("previous_reply_done_reason")
    previous_reply_done_reason = (
        prev_reason_val if isinstance(prev_reason_val, str) else None
    )
    yield_fired_val = raw_data.get("yield_fired", False)
    yield_fired = yield_fired_val if isinstance(yield_fired_val, bool) else False
    yield_prob_val = raw_data.get("yield_prob", 0.0)
    yield_prob = (
        float(yield_prob_val)
        if isinstance(yield_prob_val, (int, float))
        and not isinstance(yield_prob_val, bool)
        else 0.0
    )

    tool_calls_raw = raw_data.get("tool_calls")
    tool_calls: list[JsonObject] = []
    if isinstance(tool_calls_raw, list):
        for entry in tool_calls_raw:
            if isinstance(entry, Mapping):
                tool_calls.append(dict(entry))
            else:
                pass
    else:
        single_call = raw_data.get("tool_call")
        if isinstance(single_call, Mapping):
            tool_calls.append(dict(single_call))
        else:
            pass

    timings_raw = raw_data.get("micro_timings")
    upstream_timings: dict[str, float] = {}
    if isinstance(timings_raw, Mapping):
        for key, value in timings_raw.items():
            if (
                isinstance(key, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                upstream_timings[key] = float(value)
            else:
                pass
    else:
        pass

    return TalkerFrameInput(
        frame_index=frame_index,
        eos=eos,
        reply_id=reply_id,
        reply_started=reply_started,
        reply_forced=reply_forced,
        speech_delay_frames=speech_delay_frames,
        reply_text_delta=reply_text_delta,
        reply_text=reply_text,
        reply_finished=reply_finished,
        reply_done_reason=reply_done_reason,
        previous_reply_finished=previous_reply_finished,
        previous_reply_id=previous_reply_id,
        previous_reply_text=previous_reply_text,
        previous_reply_done_reason=previous_reply_done_reason,
        yield_fired=yield_fired,
        yield_prob=yield_prob,
        tool_calls=tool_calls,
        upstream_micro_timings=upstream_timings,
    )


@dataclass(kw_only=True)
class TalkerReplyLifecycle:
    """Tracks active reply text and tail drain status across 80 ms frames."""

    active_reply_id: int | None = None
    active_reply_text: str = ""
    active_reply_has_text: bool = False
    pending_finish_reason: str | None = None

    def reset(self) -> None:
        self.active_reply_id = None
        self.active_reply_text = ""
        self.active_reply_has_text = False
        self.pending_finish_reason = None


class TalkerStepPayload(TypedDict):
    frame_index: int
    reply_id: int | None
    reply_started: bool
    reply_forced: bool
    text_delta: str
    reply_text: str
    reply_finished: bool
    reply_done_reason: str | None
    previous_reply_finished: bool
    previous_reply_id: int | None
    previous_reply_text: str
    previous_reply_done_reason: str | None
    yield_fired: bool
    yield_prob: float
    tool_calls: list[JsonObject]
    talker_speaking: bool
    pcm_patches: list[bytes]
    output_sample_rate_hz: int
    micro_timings: dict[str, float]


class TalkerHooks(SessionHooks):
    """SGLang-Omni SessionHooks driving Stage 2 Talker; appends of different sessions may run concurrently."""

    def __init__(
        self, backend: TalkerBackend, *, default_voice: str = "serena"
    ) -> None:
        self.backend = backend
        self.default_voice = default_voice
        self.lifecycles: dict[str, TalkerReplyLifecycle] = {}
        self.lifecycles_lock = threading.Lock()

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        params = request.params
        voice_param = params.get("voice")
        voice = (
            voice_param
            if isinstance(voice_param, str) and voice_param
            else self.default_voice
        )
        sample_param = params.get("voice_sample_pcm16")
        if isinstance(sample_param, (bytes, str)):
            voice_sample: bytes | str | None = sample_param
        else:
            voice_sample = None
        decode = params.get("decode")
        if decode is not None and not isinstance(decode, Mapping):
            raise ValueError("decode session parameter must be a mapping")
        elif decode is not None and decode.get("eos_threshold") is not None:
            eos_threshold = require_float(decode, "eos_threshold")
        elif params.get("eos_threshold") is not None:
            eos_threshold = require_float(params, "eos_threshold")
        else:
            eos_threshold = None
        if eos_threshold is not None and not 0.0 <= eos_threshold <= 1.0:
            raise ValueError("eos_threshold must be in [0, 1]")
        else:
            pass
        session_key = session_key_for(session_identity)
        self.backend.open_session(
            session_key,
            voice,
            voice_sample,
            eos_threshold=eos_threshold,
            seed=(
                require_int(params, "seed") if params.get("seed") is not None else None
            ),
        )
        with self.lifecycles_lock:
            self.lifecycles[session_key] = TalkerReplyLifecycle()

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        session_append = SessionAppend(chunk=chunk, payload=payload, context=context)
        if isinstance(self.backend, AsyncTalkerBackend):
            session_key = session_key_for(context.session_identity)
            frame_input = parse_talker_frame_input(payload.data, chunk.eos)
            step_output = self.backend.step_session(
                session_key, frame_input, cancel_event=context.cancelled
            )
            return self.emit_step_output(
                session_append, session_key, frame_input, step_output
            )
        else:
            return self.append_batch([session_append])[0]

    def build_output_dict(
        self,
        session_key: str,
        frame_input: TalkerFrameInput,
        step_output: TalkerStepOutput,
    ) -> TalkerStepPayload:
        with self.lifecycles_lock:
            lifecycle = self.lifecycles.setdefault(session_key, TalkerReplyLifecycle())
        merged_timings = dict(frame_input.upstream_micro_timings)
        merged_timings.update(step_output.micro_timings)

        prev_finished = frame_input.previous_reply_finished
        prev_reply_id = frame_input.previous_reply_id
        prev_reply_text = frame_input.previous_reply_text
        prev_done_reason = frame_input.previous_reply_done_reason
        out_pcm_patches = step_output.pcm_patches

        if frame_input.yield_fired:
            out_reply_id = (
                frame_input.reply_id
                if frame_input.reply_id is not None
                else lifecycle.active_reply_id
            )
            out_reply_text = (
                frame_input.reply_text
                if frame_input.reply_text
                else lifecycle.active_reply_text
            )
            out_reply_finished = True
            out_done_reason: str | None = "yield"
            out_pcm_patches = []
            out_talker_speaking = False
            lifecycle.reset()
        else:
            if frame_input.reply_started and frame_input.reply_id is not None:
                if (
                    lifecycle.active_reply_id is not None
                    and lifecycle.active_reply_id != frame_input.reply_id
                ):
                    prev_finished = True
                    prev_reply_id = lifecycle.active_reply_id
                    prev_reply_text = (
                        frame_input.previous_reply_text
                        if frame_input.previous_reply_text
                        else lifecycle.active_reply_text
                    )
                    prev_done_reason = (
                        frame_input.previous_reply_done_reason
                        or lifecycle.pending_finish_reason
                        or "cut"
                    )
                else:
                    pass
                lifecycle.active_reply_id = frame_input.reply_id
                initial_text = (
                    frame_input.reply_text
                    if frame_input.reply_text
                    else frame_input.reply_text_delta
                )
                lifecycle.active_reply_text = initial_text
                lifecycle.active_reply_has_text = bool(initial_text.strip())
                lifecycle.pending_finish_reason = None
            elif frame_input.reply_id is not None:
                if lifecycle.active_reply_id is None:
                    lifecycle.active_reply_id = frame_input.reply_id
                else:
                    pass
                if lifecycle.active_reply_id == frame_input.reply_id:
                    if frame_input.reply_text:
                        lifecycle.active_reply_text = frame_input.reply_text
                    elif frame_input.reply_text_delta:
                        lifecycle.active_reply_text += frame_input.reply_text_delta
                    else:
                        pass
                    if lifecycle.active_reply_text.strip():
                        lifecycle.active_reply_has_text = True
                    else:
                        pass
                else:
                    pass
            else:
                pass

            if frame_input.reply_finished:
                lifecycle.pending_finish_reason = frame_input.reply_done_reason or "eos"
            else:
                pass

            backend_finished_active = (
                step_output.reply_done_reason is not None
                and lifecycle.active_reply_id is not None
                and (
                    step_output.reply_done_reply_id is None
                    or step_output.reply_done_reply_id == lifecycle.active_reply_id
                )
            )
            if backend_finished_active:
                out_reply_id = lifecycle.active_reply_id
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = step_output.reply_done_reason
                out_talker_speaking = (
                    False if frame_input.eos else bool(step_output.talker_speaking)
                )
                lifecycle.reset()
            elif frame_input.reply_finished and not lifecycle.active_reply_has_text:
                out_reply_id = (
                    lifecycle.active_reply_id
                    if lifecycle.active_reply_id is not None
                    else frame_input.reply_id
                )
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = frame_input.reply_done_reason or "eos"
                out_talker_speaking = False
                lifecycle.reset()
            elif frame_input.eos and lifecycle.active_reply_id is not None:
                out_reply_id = lifecycle.active_reply_id
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = (
                    step_output.reply_done_reason
                    or lifecycle.pending_finish_reason
                    or "session_end"
                )
                out_talker_speaking = False
                lifecycle.reset()
            else:
                out_reply_id = (
                    frame_input.reply_id
                    if frame_input.reply_id is not None
                    else lifecycle.active_reply_id
                )
                out_reply_text = (
                    frame_input.reply_text
                    if frame_input.reply_text
                    else lifecycle.active_reply_text
                )
                out_reply_finished = False
                out_done_reason = None
                out_talker_speaking = (
                    False
                    if frame_input.eos
                    else bool(
                        lifecycle.active_reply_id is not None
                        or step_output.talker_speaking
                    )
                )

        return {
            "frame_index": frame_input.frame_index,
            "reply_id": out_reply_id,
            "reply_started": frame_input.reply_started,
            "reply_forced": frame_input.reply_forced,
            "text_delta": frame_input.reply_text_delta,
            "reply_text": out_reply_text,
            "reply_finished": out_reply_finished,
            "reply_done_reason": out_done_reason,
            "previous_reply_finished": prev_finished,
            "previous_reply_id": prev_reply_id,
            "previous_reply_text": prev_reply_text,
            "previous_reply_done_reason": prev_done_reason,
            "yield_fired": frame_input.yield_fired,
            "yield_prob": frame_input.yield_prob,
            "tool_calls": frame_input.tool_calls,
            "talker_speaking": out_talker_speaking,
            "pcm_patches": out_pcm_patches,
            "output_sample_rate_hz": self.backend.output_sample_rate_hz,
            "micro_timings": merged_timings,
        }

    def emit_step_output(
        self,
        session_append: SessionAppend,
        session_key: str,
        frame_input: TalkerFrameInput,
        step_output: TalkerStepOutput,
    ) -> StagePayload:
        output_dict = self.build_output_dict(session_key, frame_input, step_output)
        session_append.payload.data = output_dict
        total_pcm_bytes = sum(len(patch) for patch in output_dict["pcm_patches"])
        if total_pcm_bytes > 0:
            duration_ms = (
                total_pcm_bytes
                * 1000.0
                / (PCM16_SAMPLE_BYTES * self.backend.output_sample_rate_hz)
            )
        else:
            duration_ms = float(FRAME_DURATION_MS)
        session_append.context.emit(
            TimedChunk(
                "audio",
                session_append.chunk.t_start_ms,
                duration_ms,
                session_append.chunk.seq,
                output_dict,
                format=AMPHIONLIVE_OUTPUT_FORMAT,
                eos=frame_input.eos,
                turn=session_append.chunk.turn,
            )
        )
        return session_append.payload

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        parsed_inputs: list[tuple[str, TalkerFrameInput]] = []
        for session_append in appends:
            session_key = session_key_for(session_append.context.session_identity)
            frame_input = parse_talker_frame_input(
                session_append.payload.data, session_append.chunk.eos
            )
            parsed_inputs.append((session_key, frame_input))

        assert isinstance(self.backend, PluggableFlashTalkerBackend)
        step_outputs = self.backend.step_sessions(parsed_inputs)
        return [
            self.emit_step_output(session_append, session_key, frame_input, step_output)
            for session_append, (session_key, frame_input), step_output in zip(
                appends, parsed_inputs, step_outputs, strict=True
            )
        ]

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            session_key = session_key_for(session_identity)
            self.backend.abort_session(session_key)
            with self.lifecycles_lock:
                self.lifecycles.pop(session_key, None)
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session_key = session_key_for(session_identity)
        with self.lifecycles_lock:
            self.lifecycles.pop(session_key, None)
        self.backend.close_session(session_key)

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return ResourceUsage(
            bytes=self.backend.usage_bytes(session_key_for(session_identity))
        )


class BatchedTalkerHooks(TalkerHooks, BatchedSessionHooks):
    """TalkerHooks that step every ready session in one backend call."""

    gather_window_ms: float = 0.0


class TalkerSessionScheduler(SessionScheduler):
    def __init__(
        self,
        session_hooks: TalkerHooks,
        *,
        max_open_sessions: int,
        max_concurrency: int,
        max_state_bytes_per_session: int,
    ) -> None:
        self.talker_backend: TalkerBackend = session_hooks.backend
        super().__init__(
            session_hooks,
            max_open_sessions=max_open_sessions,
            max_concurrency=max_concurrency,
            max_state_bytes_per_session=max_state_bytes_per_session,
        )

    def release_sessions_on_scheduler_stop(self) -> None:
        release_failed = False
        try:
            super().release_sessions_on_scheduler_stop()
        except BaseException:
            release_failed = True
            raise
        finally:
            try:
                self.talker_backend.shutdown()
            except BaseException:
                if release_failed:
                    logger.exception(
                        "Talker backend shutdown also failed after session cleanup"
                    )
                else:
                    raise


def create_talker_scheduler(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int = 8,
    talker_backend: Literal["native_dots", "flash_tts"] = "native_dots",
    flash_tts_model_path: str | None = None,
    ode_steps: int = DEFAULT_ODE_STEPS,
    output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
    default_voice: str = "serena",
    enable_cuda_graph: bool = True,
    lead_trim_ms: int = PATCH_DURATION_MS,
    max_state_bytes_per_session: int = DEFAULT_MAX_STATE_BYTES_PER_SESSION,
    eos_threshold: float = DEFAULT_EOS_THRESHOLD,
    seed: int | None = None,
    run_ahead_ms: int = DEFAULT_RUN_AHEAD_MS,
    warmup_on_start: bool = True,
    total_gpu_memory_fraction: float | None = None,
) -> TalkerSessionScheduler:
    """Create the Stage 2 SessionScheduler for AmphionLive Talker."""
    if talker_backend == "native_dots":
        native_talker = import_module("sglang_omni.models.amphionlive.native_talker")
        native_backend = native_talker.NativeDotsTalkerBackend(
            model_path=model_path,
            device=resolve_concrete_device(device, gpu_id),
            dtype=resolve_dtype(dtype),
            max_open_sessions=max_open_sessions,
            ode_steps=ode_steps,
            output_sample_rate_hz=output_sample_rate_hz,
            default_voice=default_voice,
            enable_cuda_graph=enable_cuda_graph,
            lead_trim_ms=lead_trim_ms,
            seed=seed,
            eos_threshold=eos_threshold,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )
        native_synthesis = AsyncTalkerBackend(
            native_backend,
            run_ahead_ms=run_ahead_ms,
            cuda_device=native_backend.device,
        )
        if warmup_on_start:
            try:
                native_synthesis.warmup()
            except BaseException:
                try:
                    native_synthesis.shutdown()
                except BaseException:
                    logger.exception("Talker backend shutdown also failed after warmup")
                raise
        else:
            pass
        backend: TalkerBackend = native_synthesis
    elif talker_backend == "flash_tts":
        backend = PluggableFlashTalkerBackend(
            flash_tts_model_path=flash_tts_model_path,
            output_sample_rate_hz=output_sample_rate_hz,
            default_voice=default_voice,
        )
    else:
        raise ValueError(f"Unsupported talker_backend: {talker_backend!r}")
    if isinstance(backend, AsyncTalkerBackend):
        hooks = TalkerHooks(backend, default_voice=default_voice)
        max_concurrency = max(MIN_ASYNC_TALKER_CONCURRENCY, max_open_sessions)
    else:
        hooks = BatchedTalkerHooks(backend, default_voice=default_voice)
        max_concurrency = 1
    return TalkerSessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=max_concurrency,
        max_state_bytes_per_session=max_state_bytes_per_session,
    )
