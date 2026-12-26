# SPDX-License-Identifier: Apache-2.0
"""Options of the Sophon-Realtime turn-taking policy, and the turn question it asks the speech server."""

from __future__ import annotations

import logging
from typing import ClassVar, Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sglang_omni.models.sophon_realtime.session_audio import (
    INPUT_SAMPLE_RATE_HZ,
    audio_part,
)
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    bearer_headers,
    probe_openai_service,
)

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "zh"
SYSTEM_PROMPTS = {
    "zh": (
        "你是智子（Sophon），AI降临派（Adventists AI）训练的 Sophon 系列模型，能听、能看，也能说。"
        "你会直接听到用户的语音，你的回复会被直接合成为语音说出来。请像真人对话一样，用自然的口语一两句话回应用户，"
        "注意用户的情绪。只写要说出口的话，不要写括号说明、表情或格式符号；数字、日期、金额、"
        "符号和英文缩写都直接写成口语念法。需要时可以用声音标签表现笑声、咳嗽和重读。"
    ),
    "en": (
        "You are Sophon, a model of the Sophon series trained by Adventists AI (AI降临派); you can hear, see and "
        "speak. You hear the user's speech directly, and your reply will be spoken aloud. Respond the way a person "
        "would in conversation, in one or two natural spoken sentences, paying attention to the user's emotion. "
        "Write only the words to be spoken: no parenthetical notes, emoji or formatting; write numbers and symbols "
        "the way they are read aloud. When it fits, you may use sound tags for laughter, coughs and emphasis."
    ),
}


class HistoryText(BaseModel):
    """One text message of the history a Session starts with."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    text: str


class SophonPolicyConfig(ComponentConfig):
    """The turn-taking policy; base_url is the Sophon-Realtime server's /v1."""

    session_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "system_prompt",
            "language",
            "voice",
            "temperature",
            "top_p",
            "checks",
            "thresholds",
            "fallback_s",
            "ignore_short",
            "spec_at_s",
            "spec_min_speech_s",
            "min_release_s",
            "min_release_after_s",
            "merge_window_s",
            "bc_resume",
            "bc_threshold",
            "bc_window_s",
            "periodic_s",
            "periodic_min_speech_s",
            "periodic_threshold",
            "periodic_dynamic_range",
            "barge_in",
            "history",
            "assistant_audio",
        }
    )

    kind: Literal["sophon_policy"] = "sophon_policy"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str = "sophon-realtime"
    api_key_env: str = "OPENAI_API_KEY"
    # Empty: the default prompt of the language
    system_prompt: str = ""
    language: str = DEFAULT_LANGUAGE
    voice: str = ""
    max_tokens: int = Field(default=120, gt=0)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
    checks: tuple[float, ...] = (0.2, 0.35, 0.5, 0.8, 1.3, 2.0)
    thresholds: tuple[float, ...] = (0.95, 0.85, 0.7, 0.5, 0.35, 0.25)
    fallback_s: float = Field(default=2.0, gt=0)
    # At the fallback, a short back-channel or hesitation gets no reply
    ignore_short: bool = False
    # A draft starts this far into a pause; 0 disables drafts
    spec_at_s: float = Field(default=0.05, ge=0)
    spec_min_speech_s: float = Field(default=0.3, ge=0)
    # Minimum pause before speaking once judged finished, after min_release_after_s of user speech
    min_release_s: float = Field(default=0.0, ge=0)
    min_release_after_s: float = Field(default=1.0, ge=0)
    merge_window_s: float = Field(default=2.0, ge=0)
    # A back-channel over a reply that was just cut continues that reply
    bc_resume: bool = True
    bc_threshold: float = Field(default=0.5, ge=0, le=1)
    bc_window_s: float = Field(default=4.0, ge=0)
    # Noisy input: ask every periodic_s while speech goes on; 0 disables
    periodic_s: float = Field(default=0.0, ge=0)
    periodic_min_speech_s: float = Field(default=1.0, ge=0)
    periodic_threshold: float = Field(default=0.9, ge=0, le=1)
    periodic_dynamic_range: float = Field(default=4.0, ge=0)
    # Noise floor = minimum frame RMS of the last 2 s
    vad_min_statistics: bool = False
    max_utterance_s: float = Field(default=60.0, gt=0)
    # What stops a reply that is playing: the energy onset, or the speech start of a VAD node read on vad:session.
    # A merge within merge_window_s always stops it.
    barge_in: Literal["energy", "vad"] = "energy"
    history_turns: int = Field(default=8, ge=0)
    history_seconds: float = Field(default=120.0, ge=0)
    # Text history at the start of the Session
    history: list[HistoryText] = Field(default_factory=list)
    # Replies heard whole go into the history as their audio
    assistant_audio: bool = True

    @model_validator(mode="after")
    def check_checkpoints(self) -> SophonPolicyConfig:
        if not self.checks or len(self.checks) != len(self.thresholds):
            raise ValueError(
                "checks and thresholds must be non-empty and of equal length"
            )
        elif any(
            later <= earlier for earlier, later in zip(self.checks, self.checks[1:])
        ):
            raise ValueError("checks must be increasing")
        else:
            return self


def turn_question_body(
    model: str, samples: np.ndarray, language: str, assistant_said: str
) -> dict[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": [audio_part(samples)]}],
        "max_tokens": 1,
        "modalities": ["text"],
        "stage_params": {
            "thinker": {
                "turn_question": True,
                "language": language,
                "assistant_said": assistant_said,
            }
        },
    }


async def probe_sophon_policy(config: ComponentConfig) -> None:
    """The server answers, and its first turn question, with cold kernels, is paid for before the first Session."""
    await probe_openai_service(config)
    assert isinstance(config, SophonPolicyConfig)
    body = turn_question_body(
        config.model, np.zeros(INPUT_SAMPLE_RATE_HZ, np.float32), "en", ""
    )
    async with httpx.AsyncClient(
        timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
    ) as client:
        for _ in range(2):
            try:
                response = await client.post(
                    f"{config.base_url}/chat/completions", json=body
                )
                response.raise_for_status()
            except httpx.HTTPError as error:
                logger.warning(f"turn question warm-up failed: {error!r}")
