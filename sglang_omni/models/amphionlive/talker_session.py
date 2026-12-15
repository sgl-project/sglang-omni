# SPDX-License-Identifier: Apache-2.0
"""Map Thinker frames to native, reply-scoped dots session requests."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.frame_payloads import (
    FRAME_DURATION_MS,
    ThinkerFramePayload,
)
from sglang_omni.models.amphionlive.json_fields import require_float, require_int
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES
from sglang_omni.models.amphionlive.talker_runner import (
    SpeechReply,
    SpeechRequest,
    SpeechRunner,
)
from sglang_omni.models.amphionlive.talker_utils import (
    AUDIO_GEN_START_TOKEN,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_SPEAKER_SCALE,
    FRAMES_PER_PATCH,
    TEXT_COND_END_TOKEN,
    TTS_INTERLEAVE_PREFIX,
)
from sglang_omni.models.amphionlive.talker_voice import AmphionLiveVoiceCache
from sglang_omni.models.dots_tts.payload_types import DotsTTSState
from sglang_omni.models.dots_tts.request_builders import build_native_request
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import INTERRUPT, control_type
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
    SessionUnit,
)

RUN_AHEAD_FRAMES = round(1000 / FRAME_DURATION_MS)
DRAIN_TIMEOUT_SECONDS = 15.0


@dataclass
class SpeechSession:
    state: DotsTTSState
    reply: SpeechReply | None = None
    tokens: list[int] = field(default_factory=list)
    patch_budget: int = 0


class SpeechAdapter(ARSessionAdapter):
    """Preserve native KV, stable text and flow history between 80 ms appends."""

    def __init__(
        self,
        runner: SpeechRunner,
        tokenizer: PreTrainedTokenizerBase,
        voices: AmphionLiveVoiceCache,
        silence: tuple[torch.Tensor, ...],
        *,
        use_number_words: bool,
        default_voice: str,
        eos_threshold: float,
        ode_steps: int,
    ) -> None:
        self.runner = runner
        self.tokenizer = tokenizer
        self.voices = voices
        self.silence = silence
        self.use_number_words = use_number_words
        self.default_voice = default_voice
        self.eos_threshold = eos_threshold
        self.ode_steps = ode_steps
        self.sessions: dict[SessionIdentity, SpeechSession] = {}
        self.prefix = tokenizer.encode(TTS_INTERLEAVE_PREFIX, add_special_tokens=False)
        vocab = tokenizer.get_vocab()
        self.end = vocab[TEXT_COND_END_TOKEN]
        self.control_id = vocab.get(AUDIO_GEN_START_TOKEN, self.end)

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        params = request.params
        decode = params.get("decode")
        if decode is not None and not isinstance(decode, Mapping):
            raise ValueError("decode session parameter must be a mapping")
        elif decode is not None and decode.get("eos_threshold") is not None:
            threshold = require_float(decode, "eos_threshold")
        elif params.get("eos_threshold") is not None:
            threshold = require_float(params, "eos_threshold")
        else:
            threshold = self.eos_threshold
        if not 0 <= threshold <= 1:
            raise ValueError("eos_threshold must be in [0, 1]")
        else:
            pass
        state = DotsTTSState(
            stream=True,
            speaker_embedding=self.voices.get_speaker_embedding(
                params.get("voice") or self.default_voice,
                params.get("voice_sample_pcm16"),
            ),
            speaker_scale=DEFAULT_SPEAKER_SCALE,
            guidance_scale=DEFAULT_GUIDANCE_SCALE,
            eos_threshold=threshold,
            num_steps=self.ode_steps,
            seed=(
                require_int(params, "seed") if params.get("seed") is not None else None
            ),
        )
        self.sessions[session_identity] = SpeechSession(state)

    def release(self, session: SpeechSession) -> None:
        if session.reply is not None:
            self.runner.model.flow.release_request(session.reply.flow)
            session.reply = None
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session = self.sessions.pop(session_identity, None)
        if session is not None:
            self.release(session)
        else:
            pass

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        session = self.sessions[session_identity]
        if (
            control_type(event) == INTERRUPT
            and session.reply is not None
            and event.turn in (None, session.reply.reply_id)
        ):
            self.release(session)
        else:
            pass

    def on_abort(self, session_identity: SessionIdentity, unit: SessionUnit) -> None:
        self.release(self.sessions[session_identity])

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        frame: ThinkerFramePayload = chunk.payload
        session = self.sessions[session_identity]
        if (
            frame["yield_fired"]
            or frame["previous_reply_finished"]
            or frame["reply_started"]
        ):
            self.release(session)
        else:
            pass
        if frame["reply_started"] and not frame["yield_fired"]:
            session.reply = SpeechReply(
                frame["reply_id"], frame["frame_index"] + frame["speech_delay_frames"]
            )
        else:
            pass
        reply = session.reply
        if reply is None:
            return ARSessionPreparation(bypass_generation=True)
        else:
            text = reply.text
        if frame["reply_id"] == reply.reply_id:
            updated = frame["reply_text"] or text.text + frame["reply_text_delta"]
            text.is_token_cache_dirty |= updated != text.text or frame["reply_finished"]
            text.text = updated
            text.text_finished |= frame["reply_finished"]
        else:
            pass
        if chunk.eos:
            text.text_finished = True
            text.is_token_cache_dirty = True
        else:
            pass
        if text.text_finished and not text.pushed_tokens and not text.text.strip():
            self.release(session)
            return ARSessionPreparation(bypass_generation=True)
        elif (
            not chunk.eos
            and frame["frame_index"] + RUN_AHEAD_FRAMES < reply.next_patch_frame
        ):
            return ARSessionPreparation(bypass_generation=True)
        else:
            pass
        reply.next_patch_frame = max(reply.next_patch_frame, frame["frame_index"])
        text.refresh_turn_tokens(self.tokenizer, self.use_number_words)
        remaining = DEFAULT_MAX_PATCHES - reply.patches
        budget = (
            remaining
            if chunk.eos
            else min(remaining, 1 + max(0, len(self.silence) - reply.patches))
        )
        tokens = text.take_tokens(budget)
        if text.text_finished and len(tokens) < budget and not reply.text_end_sent:
            tokens.append(self.end)
            reply.text_end_sent = True
        else:
            pass
        session.tokens = tokens
        session.patch_budget = (
            budget if chunk.eos else max(len(tokens), int(reply.text_end_sent))
        )
        return ARSessionPreparation(
            reset_history=frame["reply_started"],
            bypass_generation=not session.patch_budget,
        )

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> SpeechRequest:
        session = self.sessions[session_identity]
        reply = session.reply
        assert reply is not None
        tokens = session.tokens
        prompt = ([] if reply.patches else self.prefix) + tokens[:1]
        # note (yutong): Each text token after the first needs one forced transition from feedback.
        steps = session.patch_budget + max(0, len(tokens) - 1)
        req = build_native_request(
            payload.request_id,
            prompt,
            self.runner.model.config.llm_config.vocab_size,
            steps,
        )
        return SpeechRequest(
            state=session.state,
            stage_payload=payload,
            req=req,
            output_ids=req.output_ids,
            input_ids=torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=steps,
            input_embeds_are_projected=True,
            control_token_id=self.control_id,
            reply=reply,
            text_ids=tokens,
            silence=self.silence,
            deadline=time.monotonic() + DRAIN_TIMEOUT_SECONDS if chunk.eos else None,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SpeechRequest
    ) -> StagePayload:
        reply = request_data.reply
        if reply.reason is not None:
            self.release(self.sessions[session_identity])
        elif reply.patches > len(self.silence) or reply.text_end_sent:
            reply.next_patch_frame += FRAMES_PER_PATCH
        else:
            pass
        return request_data.stage_payload
