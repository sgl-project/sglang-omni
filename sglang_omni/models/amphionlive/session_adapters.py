# SPDX-License-Identifier: Apache-2.0
"""AmphionLive streaming session lifecycle and frame payloads."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy

from pydantic import BaseModel
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.config import (
    DEFAULT_IDLE_PAUSE,
    DEFAULT_MODE,
    DEFAULT_PROMPT_LANGUAGE,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    MAX_SPEECH_GRACE_FRAMES,
    TALKER_SPEAKING_CONTROL_TYPE,
    PerceptionFramePayload,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.json_fields import read_bool
from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.prompt_layout import (
    SessionMode,
    SessionPromptLayout,
)
from sglang_omni.models.amphionlive.prompt_profiles import PromptLanguage
from sglang_omni.models.amphionlive.session_requests import (
    FrameCheckpoint,
    SessionRequestsMixin,
)
from sglang_omni.models.amphionlive.session_results import SessionResultsMixin
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_backbone import AmphionLiveBackboneModel
from sglang_omni.models.amphionlive.thinker_state import AmphionLiveSessionState
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import SESSION_CONTROL
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.utils.json import JsonValue


class SessionPromptOptions(BaseModel):
    mode: SessionMode | None = None
    prompt_language: PromptLanguage | None = None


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
        prefill_coalesce_wait_ms: float,
    ) -> None:
        self.model: AmphionLiveBackboneModel = model
        self.heads: DuplexHeads = heads
        self.spec: AmphionLiveSpec = spec
        self.layout: SessionPromptLayout = layout
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.context_length: int = context_length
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
        prompt_options = SessionPromptOptions.model_validate(session_parameters)
        mode = prompt_options.mode or DEFAULT_MODE
        language = prompt_options.prompt_language or DEFAULT_PROMPT_LANGUAGE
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
        replay_barge_in = read_bool(decode_overrides, "replay_barge_in", True)

        self.states[session_identity] = AmphionLiveSessionState(
            decode_preset=decode_preset,
            system_ids=system_ids,
            previous_token_id=self.spec.pad_token_id,
            idle_pause=read_bool(session_parameters, "idle_pause", DEFAULT_IDLE_PAUSE),
            replay_barge_in=replay_barge_in,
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
            event.format == SESSION_CONTROL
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

    def extract_payload_mapping(self, payload: StagePayload) -> PerceptionFramePayload:
        if not isinstance(payload.data, Mapping):
            raise ValueError("Thinker stage payload.data must be a mapping")
        else:
            return payload.data
