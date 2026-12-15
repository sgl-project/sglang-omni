# SPDX-License-Identifier: Apache-2.0
"""AmphionLive streaming session lifecycle and frame payloads."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import copy

import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.config import DEFAULT_COALESCE_MS
from sglang_omni.models.amphionlive.frame_payloads import (
    FRAME_DURATION_MS,
    MAX_SPEECH_GRACE_FRAMES,
    TALKER_SPEAKING_CONTROL_TYPE,
)
from sglang_omni.models.amphionlive.fusion import (
    DuplexHeads,
    validate_null_logit_penalty,
)
from sglang_omni.models.amphionlive.json_fields import (
    optional_bool,
    optional_float,
    optional_int,
)
from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.prompt_layout import (
    SUPPORTED_SESSION_MODES,
    SessionMode,
    SessionPromptLayout,
)
from sglang_omni.models.amphionlive.prompt_profiles import (
    SUPPORTED_PROMPT_LANGUAGES,
    PromptLanguage,
)
from sglang_omni.models.amphionlive.session_requests import (
    FrameCheckpoint,
    SessionRequestsMixin,
)
from sglang_omni.models.amphionlive.session_results import SessionResultsMixin
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_backbone import AmphionLiveBackboneModel
from sglang_omni.models.amphionlive.thinker_state import (
    DEFAULT_MAX_TOOL_TOKENS,
    DEFAULT_REPLAY_MAX_FRAMES,
    DEFAULT_VOICE_RMS_THRESHOLD,
    AmphionLiveSessionState,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.utils.json import JsonValue

FRAME_DURATION_SECONDS = FRAME_DURATION_MS / 1000.0
FRAME_ROUNDING_EPSILON = 1e-9
TALKER_SPEAKING_CONTROL_FORMAT = "session"


def seconds_to_frame_count(duration_seconds: float) -> int:
    """Convert a non-negative duration in seconds to an 80 ms frame count."""
    if duration_seconds <= 0.0:
        return 0
    else:
        return math.ceil(
            float(duration_seconds) / FRAME_DURATION_SECONDS - FRAME_ROUNDING_EPSILON
        )


def parse_session_mode(raw_mode: JsonValue) -> SessionMode:
    if raw_mode is None:
        return "qa"
    elif raw_mode == "qa":
        return "qa"
    elif raw_mode == "delegation":
        return "delegation"
    else:
        raise ValueError(
            f"mode must be one of {SUPPORTED_SESSION_MODES}, got {raw_mode!r}"
        )


def parse_prompt_language(raw_language: JsonValue) -> PromptLanguage:
    if raw_language is None:
        return "en"
    elif raw_language == "en":
        return "en"
    elif raw_language == "zh":
        return "zh"
    else:
        raise ValueError(
            f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}, got {raw_language!r}"
        )


class AmphionLiveThinkerAdapter(
    SessionRequestsMixin, SessionResultsMixin, ARSessionAdapter
):
    """ARSessionAdapter driving AmphionLive 80 ms frame units over SGLang sessions."""

    def __init__(
        self,
        model: AmphionLiveBackboneModel,
        heads: DuplexHeads,
        *,
        spec: AmphionLiveSpec,
        layout: SessionPromptLayout,
        tokenizer: PreTrainedTokenizerBase,
        context_length: int,
        default_idle_pause: bool,
        prefill_coalesce_wait_ms: float = DEFAULT_COALESCE_MS,
    ) -> None:
        self.model: AmphionLiveBackboneModel = model
        self.heads: DuplexHeads = heads
        self.spec: AmphionLiveSpec = spec
        self.layout: SessionPromptLayout = layout
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.context_length: int = context_length
        self.default_idle_pause: bool = default_idle_pause
        self.prefill_coalesce_wait_ms: float = max(0.0, float(prefill_coalesce_wait_ms))
        self.scheduler: OmniScheduler[AmphionLiveUnitRequestData] | None = None
        self.fusion_history_frames: int = max(0, spec.fusion_window_frames - 1)
        self.placeholder_token_id: int = 1 if tokenizer.bos_token_id == 0 else 0
        self.states: dict[SessionIdentity, AmphionLiveSessionState] = {}
        self.checkpoints: dict[SessionIdentity, FrameCheckpoint] = {}

    def bind_scheduler(
        self, scheduler: OmniScheduler[AmphionLiveUnitRequestData]
    ) -> None:
        """Attach the live OmniScheduler so prefill coalescing tracks active sessions."""
        self.scheduler = scheduler
        self.sync_coalesce_target()

    def sync_coalesce_target(self) -> None:
        """Coalesce prefills only when multiple sessions are active."""
        if self.scheduler is None or self.prefill_coalesce_wait_ms <= 0.0:
            return
        else:
            active_sessions = sum(
                1
                for session_state in self.states.values()
                if not session_state.is_idle_paused
            )
            self.scheduler.prefill_coalesce_requests = (
                active_sessions if active_sessions > 1 else 0
            )

    def open(
        self, session_identity: SessionIdentity, request: OmniRequest
    ) -> TimedChunk | None:
        session_parameters: Mapping[str, JsonValue] = (
            request.params if isinstance(request.params, Mapping) else {}
        )
        mode = parse_session_mode(session_parameters.get("mode"))
        language = parse_prompt_language(session_parameters.get("prompt_language"))
        raw_system_ids = session_parameters.get("system_ids")
        if raw_system_ids is not None:
            if not isinstance(raw_system_ids, list) or not all(
                isinstance(token_id, int) and not isinstance(token_id, bool)
                for token_id in raw_system_ids
            ):
                raise ValueError("system_ids must be a list of integer token IDs")
            elif not raw_system_ids:
                raise ValueError("system_ids must not be empty")
            elif any(
                not 0 <= token_id < self.spec.vocab_size for token_id in raw_system_ids
            ):
                raise ValueError(f"system_ids must be in [0, {self.spec.vocab_size})")
            else:
                system_ids = list(raw_system_ids)
        else:
            system_ids = self.layout.system_token_ids(
                mode, language, session_parameters.get("instructions")
            )

        raw_decode = session_parameters.get("decode")
        if raw_decode is None:
            decode_overrides: Mapping[str, JsonValue] = {}
        elif isinstance(raw_decode, Mapping):
            decode_overrides = raw_decode
        else:
            raise ValueError("decode session parameter must be a mapping")
        decode_preset = self.spec.decode_preset.with_overrides(decode_overrides)
        if not 0 <= decode_preset.yield_speech_grace_frames <= MAX_SPEECH_GRACE_FRAMES:
            raise ValueError(
                f"yield_speech_grace_frames must be between 0 and {MAX_SPEECH_GRACE_FRAMES}"
            )
        else:
            pass
        apply_bias_window = (
            "bias_window" not in decode_overrides
            or decode_overrides["bias_window"] is not None
        )
        idle_pause = optional_bool(
            session_parameters, "idle_pause", self.default_idle_pause
        )
        replay_barge_in = optional_bool(decode_overrides, "replay_barge_in", True)
        replay_max_frames = max(
            1,
            optional_int(
                decode_overrides, "replay_max_frames", DEFAULT_REPLAY_MAX_FRAMES
            ),
        )
        max_tool_tokens = max(
            1,
            optional_int(decode_overrides, "max_tool_tokens", DEFAULT_MAX_TOOL_TOKENS),
        )
        voice_rms_threshold = optional_float(
            decode_overrides, "voice_rms", DEFAULT_VOICE_RMS_THRESHOLD
        )
        null_logit_penalty = validate_null_logit_penalty(
            optional_float(decode_overrides, "yield_null_logit_penalty", 0.0)
        )
        force_reply_frames = seconds_to_frame_count(
            optional_float(decode_overrides, "force_reply_after", 0.0)
        )
        force_min_speech_blocks = max(
            1,
            seconds_to_frame_count(
                optional_float(decode_overrides, "force_min_speech", 0.4)
            ),
        )
        force_result_frames = seconds_to_frame_count(
            optional_float(decode_overrides, "force_result_after", 0.0)
        )
        force_yield_blocks = seconds_to_frame_count(
            optional_float(decode_overrides, "force_yield_after", 0.0)
        )

        self.states[session_identity] = AmphionLiveSessionState(
            mode=mode,
            decode_preset=decode_preset,
            system_ids=system_ids,
            prev_token_id=self.spec.pad_token_id,
            idle_pause=idle_pause,
            replay_barge_in=replay_barge_in,
            replay_max_frames=replay_max_frames,
            max_tool_tokens=max_tool_tokens,
            voice_rms_threshold=voice_rms_threshold,
            yield_null_logit_penalty=null_logit_penalty,
            force_reply_frames=force_reply_frames,
            force_min_speech_blocks=force_min_speech_blocks,
            force_result_frames=force_result_frames,
            force_yield_blocks=force_yield_blocks,
            apply_bias_window=apply_bias_window,
        )
        self.checkpoints[session_identity] = FrameCheckpoint(
            saved=copy(self.states[session_identity])
        )
        self.sync_coalesce_target()
        if system_ids and self.spec.is_hybrid_backbone:
            chunk = TimedChunk("text", 0.0, 0.0, -1, b"")
            self.states[session_identity].opening_chunk = chunk
            return chunk
        else:
            pass
        return None

    def close(self, session_identity: SessionIdentity) -> None:
        self.checkpoints.pop(session_identity, None)
        self.states.pop(session_identity, None)
        self.sync_coalesce_target()

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Apply session control events such as Stage 2 Talker speaking transitions."""
        state = self.states.get(session_identity)
        if state is None:
            return
        elif (
            event.format == TALKER_SPEAKING_CONTROL_FORMAT
            and isinstance(event.payload, Mapping)
            and event.payload.get("type") == TALKER_SPEAKING_CONTROL_TYPE
        ):
            raw_speaking = event.payload.get("talker_speaking")
            if isinstance(raw_speaking, bool):
                raw_reply_id = event.payload.get("reply_id")
                if isinstance(raw_reply_id, int) and not isinstance(raw_reply_id, bool):
                    reply_id: int | None = raw_reply_id
                else:
                    reply_id = None
                state.update_talker_speaking(raw_speaking, reply_id=reply_id)
            else:
                pass
        else:
            pass

    def extract_payload_mapping(
        self, payload: StagePayload
    ) -> Mapping[str, JsonValue | torch.Tensor]:
        if not isinstance(payload.data, Mapping):
            raise ValueError("Thinker stage payload.data must be a mapping")
        else:
            return payload.data

    def extract_micro_timings(
        self, payload_mapping: Mapping[str, JsonValue | torch.Tensor]
    ) -> dict[str, float]:
        raw_timings = payload_mapping.get("micro_timings")
        if not isinstance(raw_timings, Mapping):
            return {}
        else:
            timings: dict[str, float] = {}
            for metric_name, metric_value in raw_timings.items():
                if (
                    isinstance(metric_name, str)
                    and isinstance(metric_value, (int, float))
                    and not isinstance(metric_value, bool)
                ):
                    timings[metric_name] = float(metric_value)
                else:
                    pass
            return timings

    def extract_vad_flags(
        self,
        state: AmphionLiveSessionState,
        payload_mapping: Mapping[str, JsonValue | torch.Tensor],
    ) -> tuple[bool, bool]:
        block_rms = optional_float(payload_mapping, "block_rms", 0.0)
        energy_speech = block_rms >= state.voice_rms_threshold
        is_listening = optional_bool(
            payload_mapping, "is_listening_speech", energy_speech
        )
        is_talking_over = optional_bool(
            payload_mapping, "is_talking_over_speech", energy_speech
        )
        return is_listening, is_talking_over
