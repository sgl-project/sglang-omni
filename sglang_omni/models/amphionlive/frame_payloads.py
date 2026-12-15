# SPDX-License-Identifier: Apache-2.0
"""Audio frame constants and payloads shared by AmphionLive stages."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

import torch

INPUT_SAMPLE_RATE_HZ = 16000
OUTPUT_SAMPLE_RATE_HZ = 48000
MAX_SPEECH_GRACE_FRAMES = 20
FRAME_DURATION_MS = 80
FRAME_SAMPLES = 1280
PCM16_BYTES_PER_SAMPLE = 2
PCM16_AMPLITUDE_SCALE = 32768.0

AMPHIONLIVE_INSERT_FORMAT = "amphionlive_insert"
AMPHIONLIVE_OUTPUT_FORMAT = "amphionlive"
TALKER_SPEAKING_CONTROL_TYPE = "amphionlive.talker_speaking"

ReplyDoneReason = Literal[
    "eos",
    "yield",
    "next_reply",
    "session_end",
    "cut",
    "max_patches",
    "eos_drain_timeout",
]


InsertRole = Literal["user", "tool"]


class InsertPayload(TypedDict):
    role: InsertRole
    text: str
    spoken: str | None


class PerceptionFramePayload(TypedDict):
    encoder_frame: torch.Tensor | None
    block_rms: float
    speech_prob: float | None
    is_listening_speech: bool
    is_talking_over_speech: bool
    frame_index: int
    insert: InsertPayload | None
    eos: bool
    micro_timings: dict[str, float]
    talker_speaking: NotRequired[bool]
    talker_speaking_reply_id: NotRequired[int | None]


class ToolCallPayload(TypedDict):
    name: str
    arguments: dict[str, str]
    text: str
    delegate_mode: NotRequired[str]


class AmphionLiveFramePayload(TypedDict):
    frame_index: int
    reply_id: int | None
    reply_started: bool
    reply_forced: bool
    reply_text_delta: str
    reply_text: str
    reply_finished: bool
    reply_done_reason: ReplyDoneReason | None
    previous_reply_finished: bool
    previous_reply_id: int | None
    previous_reply_text: str
    previous_reply_done_reason: ReplyDoneReason | None
    yield_fired: bool
    yield_prob: float
    tool_calls: list[ToolCallPayload]
    micro_timings: dict[str, float]


class ToolRejectionPayload(TypedDict):
    tool_output_rejected: Literal[True]


class ThinkerFramePayload(AmphionLiveFramePayload):
    eos: bool
    speech_delay_frames: int
    reply_token_id: int | None


class TalkerStepPayload(AmphionLiveFramePayload):
    source_seq: int
    talker_speaking: bool
    pcm_patches: list[bytes]
    output_sample_rate_hz: int
