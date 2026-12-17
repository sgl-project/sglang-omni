# SPDX-License-Identifier: Apache-2.0
"""How a full-duplex Sophon-Realtime session reaches the model: the turn question and streamed replies through the server's own pipeline."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, Message, SamplingParams
from sglang_omni.models.sophon_realtime.history import ChatMessage
from sglang_omni.models.sophon_realtime.session_audio import (
    SPEECH_SAMPLE_RATE_HZ,
    audio_part,
)


@dataclass(frozen=True, kw_only=True)
class ReplyRequest:
    """One spoken reply: the conversation it hears and how it is sampled and voiced."""

    messages: list[ChatMessage]
    language: str
    voice: str | None
    max_tokens: int
    temperature: float
    top_p: float
    assistant_prefix: str = ""


@dataclass(frozen=True, kw_only=True)
class ReplyPiece:
    """Reply text written so far, or 24 kHz reply audio."""

    text: str = ""
    audio: np.ndarray | None = None


class SophonBackend(Protocol):
    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, state: str
    ) -> list[float]: ...

    def speak(
        self, request: ReplyRequest, request_id: str
    ) -> AsyncIterator[ReplyPiece]: ...

    async def abort(self, request_id: str) -> None: ...


class ClientBackend:
    """The Sophon-Realtime speech pipeline of this server, through its in-process client."""

    def __init__(self, client: Client, model: str) -> None:
        self.client = client
        self.model = model

    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, state: str
    ) -> list[float]:
        """The action question for the assistant's state (idle or speaking) on the user's side; P(option) in option order."""
        request = GenerateRequest(
            model=self.model,
            messages=[Message(role="user", content=[audio_part(samples)])],
            sampling=SamplingParams(max_new_tokens=1),
            stage_params={
                "thinker": {
                    "turn_question": state,
                    "language": language,
                    "assistant_said": assistant_said,
                }
            },
            output_modalities=["text"],
            stream=False,
        )
        text = ""
        async for chunk in self.client.generate(request, request_id=uuid.uuid4().hex):
            text = chunk.text or text
        probabilities = json.loads(text).get("probs") if text else None
        if not isinstance(probabilities, list):
            raise ValueError(f"the action question gave no probabilities: {text!r}")
        else:
            return [float(p) for p in probabilities]

    async def speak(
        self, request: ReplyRequest, request_id: str
    ) -> AsyncIterator[ReplyPiece]:
        thinker: dict[str, object] = {"language": request.language}
        if request.assistant_prefix:
            thinker["assistant_prefix"] = request.assistant_prefix
        else:
            pass
        generate_request = GenerateRequest(
            model=self.model,
            messages=[
                Message(role=str(message["role"]), content=message["content"])
                for message in request.messages
            ],
            sampling=SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                max_new_tokens=request.max_tokens,
            ),
            max_tokens=request.max_tokens,
            stage_params={
                "thinker": thinker,
                "talker": {"language": request.language, "voice": request.voice},
            },
            output_modalities=["text", "audio"],
            stream=True,
        )
        async for chunk in self.client.generate(
            generate_request, request_id=request_id
        ):
            if chunk.modality == "audio" and chunk.audio_data is not None:
                samples = np.asarray(chunk.audio_data, dtype=np.float32).reshape(-1)
                if chunk.sample_rate not in (None, SPEECH_SAMPLE_RATE_HZ):
                    raise ValueError(f"reply audio at {chunk.sample_rate} Hz")
                else:
                    yield ReplyPiece(audio=samples)
            elif (
                chunk.modality == "text" and chunk.text and chunk.finish_reason is None
            ):
                yield ReplyPiece(text=chunk.text)
            else:
                pass

    async def abort(self, request_id: str) -> None:
        await self.client.abort(request_id)
