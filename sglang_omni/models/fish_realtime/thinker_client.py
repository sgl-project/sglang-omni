# SPDX-License-Identifier: Apache-2.0
"""Chat completion requests from the Fish dialog to an OpenAI-compatible Thinker endpoint."""

import asyncio
import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

import httpx

from sglang_omni.audio.wav import pcm16_wav
from sglang_omni.models.fish_realtime.config import FishDialogConfig
from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ

MAX_REPLY_CHARACTERS = 65536
UNSPEAKABLE_TAGS = ("think", "tool", "function", "parameter")


class InputAudio(TypedDict):
    format: Literal["wav"]
    data: str


class InputAudioPart(TypedDict):
    type: Literal["input_audio"]
    input_audio: InputAudio


class ThinkerMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str | list[InputAudioPart]


@dataclass(kw_only=True)
class Exchange:
    wav_base64: str
    answer: str = ""

    def user_message(self) -> ThinkerMessage:
        return {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"format": "wav", "data": self.wav_base64},
                }
            ],
        }


def encode_wav_base64(utterance_pcm: bytearray) -> str:
    return base64.b64encode(
        pcm16_wav(bytes(utterance_pcm), SESSION_INPUT_SAMPLE_RATE_HZ)
    ).decode("ascii")


def spoken_reply(choice: Mapping[str, object]) -> str:
    """Return final assistant text without reasoning or tool markup."""
    message = choice["message"]
    if (
        not isinstance(message, Mapping)
        or message.get("role", "assistant") != "assistant"
    ):
        raise ValueError("expected an assistant message from Fish Thinker")
    elif (
        choice.get("finish_reason") not in ("stop", "length")
        or message.get("tool_calls")
        or message.get("function_call")
        or message.get("content") is None
    ):
        return ""
    else:
        pass
    text = message["content"]
    if not isinstance(text, str) or len(text) > MAX_REPLY_CHARACTERS:
        raise ValueError("invalid Fish reply")
    else:
        pass
    # note (wenyao): the Thinker may prefill <think> or return already parsed text.
    final = text.rpartition("</think>")[2]
    lowered = final.lower()
    if "<|" in lowered or any(
        prefix + tag in lowered for prefix in ("<", "</") for tag in UNSPEAKABLE_TAGS
    ):
        return ""
    else:
        return final.strip()


async def request_reply(
    client: httpx.AsyncClient, config: FishDialogConfig, messages: list[ThinkerMessage]
) -> tuple[str, bool]:
    """Return the spoken reply, and True when the Thinker cut it at max_tokens."""
    async with asyncio.timeout(config.timeout_s):
        response = await client.post(
            config.base_url.rstrip("/") + "/chat/completions",
            json={
                "model": config.model,
                "messages": messages,
                "stream": False,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
            },
        )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    return spoken_reply(choice), choice.get("finish_reason") == "length"
