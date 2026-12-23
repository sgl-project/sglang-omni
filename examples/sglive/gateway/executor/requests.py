"""The parts of a Chat Completions request."""

from __future__ import annotations

import base64
import hashlib
import json
import os

from gateway.executor.options import NOTES
from gateway.executor.prompts import SYSTEM_PROMPT

# The notes on a dense page and the switch after them do not fit in 300.
LINE_MAX_TOKENS = 600 if NOTES else 300
REASONING_TOKENS = 2000


def executor_headers(key_variable: str = "EXECUTOR_API_KEY") -> dict[str, str]:
    """Attach credentials per request because the router also uses its client for ASR."""
    key = os.environ.get(key_variable, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def with_reasoning(body: dict, reasoning: str | None) -> dict:
    """Replace the thinking switch with an effort level; any thinking shares max_tokens, so that grows."""
    if reasoning:
        body.pop("chat_template_kwargs", None)
        body["reasoning_effort"] = reasoning
        if reasoning != "none":
            body["max_tokens"] += REASONING_TOKENS
    return body


LineImages = str | tuple[str, str, str]


def line_body(
    model: str,
    image: LineImages,
    text: str,
    system: str = SYSTEM_PROMPT,
    max_tokens: int = LINE_MAX_TOKENS,
) -> dict:
    """The request of one line-style step."""
    images = [image] if isinstance(image, str) else image
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    *[
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in images
                    ],
                    {"type": "text", "text": text},
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }


def data_url(shot: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(shot).decode()


def request_key(body: dict) -> bytes:
    return hashlib.sha1(json.dumps(body["messages"]).encode()).digest()


def sse_payload(line: str) -> str:
    return line[5:].strip() if line.startswith("data:") else ""
