# SPDX-License-Identifier: Apache-2.0
"""How Sophon-Realtime v2 reaches its model: one DuplexJev weight answers the turn question, thinks and speaks, and the talker says each written segment. All of them are requests to this server's own pipeline, through its in-process client."""

from __future__ import annotations

import base64
import io
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import soundfile

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, Message, SamplingParams

INPUT_SAMPLE_RATE_HZ = 16000
SPEECH_SAMPLE_RATE_HZ = 24000
THINK_END = "</think>"
PNG_SIGNATURE = b"\x89PNG"
# Past exchanges a reply hears
HISTORY_TURNS = 4


@dataclass(frozen=True)
class Piece:
    """Text a request wrote; is_end marks the model ending its text (not a token limit, not an abort)."""

    text: str = ""
    is_end: bool = False


@dataclass(kw_only=True)
class Exchange:
    """One past turn: what the user said (16 kHz speech, or typed text) and what the assistant said."""

    user: np.ndarray | str
    assistant: str


@dataclass(kw_only=True)
class Conversation:
    """What a reply hears: the instructions of its speaker and its thinker, the past exchanges and the user's turn."""

    instructions: str
    thinker_instructions: str
    history: list[Exchange] = field(default_factory=list)
    user: np.ndarray | str = ""
    # A picture shown with the user's turn (PNG or JPEG bytes)
    image: bytes | None = None
    language: str = "en"
    # The client's tools, in the chat template's form; the thinker may call them
    tools: list[dict[str, object]] = field(default_factory=list)


class Brain(Protocol):
    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, version: int
    ) -> list[float]: ...

    def think(
        self, conversation: Conversation, max_tokens: int
    ) -> AsyncIterator[Piece]: ...

    async def close_thought(self, conversation: Conversation, thought: str) -> str: ...

    def think_with_tools(
        self,
        conversation: Conversation,
        instructions: str,
        rounds: list[dict[str, str]],
        max_tokens: int,
        thinking: bool,
    ) -> AsyncIterator[Piece]: ...

    def write(
        self, conversation: Conversation, reasoning: str, said: str, max_tokens: int
    ) -> AsyncIterator[Piece]: ...

    def say(
        self, text: str, voice: str, language: str
    ) -> AsyncIterator[np.ndarray]: ...


def wav_base64(samples: np.ndarray) -> str:
    buffer = io.BytesIO()
    soundfile.write(
        buffer,
        np.clip(samples, -1.0, 1.0),
        INPUT_SAMPLE_RATE_HZ,
        format="WAV",
        subtype="PCM_16",
    )
    return base64.b64encode(buffer.getvalue()).decode()


def image_part(image: bytes) -> dict[str, object]:
    media_type = "image/png" if image.startswith(PNG_SIGNATURE) else "image/jpeg"
    url = f"data:{media_type};base64," + base64.b64encode(image).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def user_content(
    user: np.ndarray | str, image: bytes | None = None
) -> list[dict[str, object]]:
    """The user's turn: the picture first, then what they said or typed."""
    parts = [image_part(image)] if image else []
    if isinstance(user, str):
        parts.append({"type": "text", "text": user})
    else:
        parts.append(
            {
                "type": "input_audio",
                "input_audio": {"data": wav_base64(user), "format": "wav"},
            }
        )
    return parts


def chat_messages(instructions: str, conversation: Conversation) -> list[Message]:
    """The system prompt, the last HISTORY_TURNS exchanges and the user's turn."""
    messages = [Message(role="system", content=instructions)] if instructions else []
    for exchange in conversation.history[-HISTORY_TURNS:]:
        messages.append(Message(role="user", content=user_content(exchange.user)))
        messages.append(Message(role="assistant", content=exchange.assistant))
    messages.append(
        Message(
            role="user", content=user_content(conversation.user, conversation.image)
        )
    )
    return messages


class ClientBrain:
    """The Sophon-Realtime v2 pipeline of this server, through its in-process client."""

    def __init__(self, client: Client, model: str) -> None:
        self.client = client
        self.model = model

    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, version: int
    ) -> list[float]:
        """P(option) in option order: finished, not finished, backchannel, hesitating (and, version 3, only conditions, side talk)."""
        request = GenerateRequest(
            model=self.model,
            messages=[Message(role="user", content=user_content(samples))],
            sampling=SamplingParams(max_new_tokens=1),
            stage_params={
                "thinker": {
                    "turn_question": True,
                    "turn_question_version": version,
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
            raise ValueError(f"the turn question gave no probabilities: {text!r}")
        else:
            return [float(p) for p in probabilities]

    async def stream_text(
        self, messages: list[Message], thinker: dict[str, object], max_tokens: int
    ) -> AsyncIterator[Piece]:
        """Text pieces of one greedy thinker request; the request is aborted when the caller stops reading."""
        request_id = uuid.uuid4().hex
        request = GenerateRequest(
            model=self.model,
            messages=messages,
            sampling=SamplingParams(temperature=0.0, max_new_tokens=max_tokens),
            max_tokens=max_tokens,
            stage_params={"thinker": thinker},
            output_modalities=["text"],
            stream=True,
        )
        is_finished = False
        try:
            async for chunk in self.client.generate(request, request_id=request_id):
                if chunk.finish_reason is not None:
                    # The result repeats the streamed text.
                    yield Piece(is_end=chunk.finish_reason == "stop")
                elif chunk.modality == "text" and chunk.text:
                    yield Piece(text=chunk.text)
                else:
                    pass
            is_finished = True
        finally:
            if not is_finished:
                await self.client.abort(request_id)
            else:
                pass

    def think(
        self, conversation: Conversation, max_tokens: int
    ) -> AsyncIterator[Piece]:
        """The thought, as it is written; it ends at </think>."""
        return self.stream_text(
            chat_messages(conversation.thinker_instructions, conversation),
            {"enable_thinking": True, "stop": [THINK_END]},
            max_tokens,
        )

    async def close_thought(self, conversation: Conversation, thought: str) -> str:
        """The thought ran out of budget: the line that commits to an answer, inside the still-open think block."""
        line = ""
        async for piece in self.stream_text(
            chat_messages(conversation.thinker_instructions, conversation),
            {
                "enable_thinking": True,
                "assistant_reasoning": thought,
                "reasoning_open": True,
                "stop": ["\n", THINK_END],
            },
            24,
        ):
            line += piece.text
        return line.split(THINK_END)[0].strip()

    def think_with_tools(
        self,
        conversation: Conversation,
        instructions: str,
        rounds: list[dict[str, str]],
        max_tokens: int,
        thinking: bool,
    ) -> AsyncIterator[Piece]:
        """The thought and what follows it (a tool call or a conclusion), with the tools in the system prompt and the calls made so far after the user's turn; without thinking, the call or the conclusion at once."""
        messages = chat_messages(instructions, conversation) + [
            Message(role=message["role"], content=message["content"])
            for message in rounds
        ]
        return self.stream_text(
            messages,
            {"enable_thinking": thinking, "tools": conversation.tools},
            max_tokens,
        )

    def write(
        self, conversation: Conversation, reasoning: str, said: str, max_tokens: int
    ) -> AsyncIterator[Piece]:
        """The speaker: the reply goes on from what was said, with the thought so far in its think block."""
        return self.stream_text(
            chat_messages(conversation.instructions, conversation),
            {"assistant_reasoning": reasoning, "assistant_prefix": said},
            max_tokens,
        )

    async def say(
        self, text: str, voice: str, language: str
    ) -> AsyncIterator[np.ndarray]:
        """24 kHz speech of this text in the voice."""
        request_id = uuid.uuid4().hex
        request = GenerateRequest(
            model=self.model,
            messages=[Message(role="user", content=text)],
            stage_params={
                "talker": {"text": text, "voice": voice, "language": language}
            },
            output_modalities=["audio"],
            stream=True,
        )
        is_finished = False
        try:
            async for chunk in self.client.generate(request, request_id=request_id):
                if chunk.modality == "audio" and chunk.audio_data is not None:
                    if chunk.sample_rate not in (None, SPEECH_SAMPLE_RATE_HZ):
                        raise ValueError(f"speech at {chunk.sample_rate} Hz")
                    else:
                        yield np.asarray(chunk.audio_data, dtype=np.float32).reshape(-1)
                else:
                    pass
            is_finished = True
        finally:
            if not is_finished:
                await self.client.abort(request_id)
            else:
                pass
