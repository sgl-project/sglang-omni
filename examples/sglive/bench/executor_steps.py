"""Read the screenshot executor's line requests and summarize local model timings."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from statistics import median

JPEG_PREFIX = "data:image/jpeg;base64,"


@dataclass(frozen=True)
class Step:
    """One single-screen request with the original prompts and generation limit."""

    system: str
    text: str
    screenshot: bytes
    max_tokens: int


def read_step(line: str) -> Step:
    """Accept only the single-image, greedy line format, without fetching URLs."""
    body = json.loads(line)
    system, user = body["messages"]
    image, prompt = user["content"]
    if (
        system["role"] != "system"
        or user["role"] != "user"
        or image["type"] != "image_url"
        or prompt["type"] != "text"
        or body["temperature"] != 0
        or body["chat_template_kwargs"]["enable_thinking"] is not False
        or body["max_tokens"] < 1
    ):
        raise ValueError("Expected a greedy, non-thinking screenshot step")
    url: str = image["image_url"]["url"]
    if not url.startswith(JPEG_PREFIX):
        raise ValueError("Expected an inline JPEG screenshot")
    return Step(
        system["content"],
        prompt["text"],
        base64.b64decode(url.removeprefix(JPEG_PREFIX), validate=True),
        body["max_tokens"],
    )


@dataclass(frozen=True)
class Timing:
    """Non-overlapping elapsed times for one model call, in milliseconds."""

    vision_ms: float
    prefill_ms: float
    decode_ms: float
    prompt_tokens: int
    generated_tokens: int
    hit_limit: bool

    @property
    def total_ms(self) -> float:
        return self.vision_ms + self.prefill_ms + self.decode_ms


def summarize(samples: list[Timing]) -> dict[str, float]:
    """Weight the shares by elapsed time and take the median of whole steps."""
    elapsed_ms = sum(sample.total_ms for sample in samples)
    return {
        "steps": len(samples),
        "step_p50_ms": median(sample.total_ms for sample in samples),
        "vision_pct": 100 * sum(s.vision_ms for s in samples) / elapsed_ms,
        "prefill_pct": 100 * sum(s.prefill_ms for s in samples) / elapsed_ms,
        "decode_pct": 100 * sum(s.decode_ms for s in samples) / elapsed_ms,
        "limit_hits": sum(sample.hit_limit for sample in samples),
    }
