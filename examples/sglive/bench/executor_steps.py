"""Validate single-screen executor requests and summarize local model timings."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from statistics import median

JPEG_PREFIX = "data:image/jpeg;base64,"


@dataclass(frozen=True)
class Step:
    """One line request with its original prompts and generation limit."""

    model: str
    system: str
    text: str
    screenshot: bytes
    max_tokens: int


def read_step(line: str) -> Step:
    """Accept only single-image, greedy requests. Never fetch an image URL."""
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
        or type(body["max_tokens"]) is not int
        or body["max_tokens"] < 1
    ):
        raise ValueError("Expected a greedy, non-thinking screenshot step")
    elif not image["image_url"]["url"].startswith(JPEG_PREFIX):
        raise ValueError("Expected an inline JPEG screenshot")
    else:
        encoded = image["image_url"]["url"].removeprefix(JPEG_PREFIX)
        return Step(
            model=body["model"],
            system=system["content"],
            text=prompt["text"],
            screenshot=base64.b64decode(encoded, validate=True),
            max_tokens=body["max_tokens"],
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
    vision_calls: int = 1

    @property
    def total_ms(self) -> float:
        return self.vision_ms + self.prefill_ms + self.decode_ms


def aggregate(
    records: list[dict], prompt_tokens: int, generated_tokens: int, hit_limit: bool
) -> Timing:
    """Subtract nested vision time once, including when the prompt spans chunks."""
    vision_ms = prefill_ms = decode_ms = 0.0
    prefills = decodes = vision_calls = 0
    for record in records:
        elapsed = record["elapsed_ms"]
        vision = record["vision_ms"]
        if not 0 <= vision <= elapsed:
            raise ValueError("Invalid nested vision interval")
        elif record["mode"] == "EXTEND" and not decodes:
            prefills += 1
            vision_ms += vision
            vision_calls += record["vision_calls"]
            prefill_ms += elapsed - vision
        elif record["mode"] == "DECODE" and not vision:
            decodes += 1
            decode_ms += elapsed
        else:
            raise ValueError("Expected prefill chunks followed by ordinary decode")
    if not prefills or decodes + 1 != generated_tokens:
        raise ValueError(
            f"Incomplete step: {prefills} prefills, {decodes} decodes, "
            f"{generated_tokens} output tokens. Disable overlap and speculative decoding."
        )
    else:
        return Timing(
            vision_ms=vision_ms,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            hit_limit=hit_limit,
            vision_calls=vision_calls,
        )


def summarize(samples: list[Timing]) -> dict[str, float]:
    """Weight the shares by elapsed time. Take medians over whole calls."""
    elapsed_ms = sum(sample.total_ms for sample in samples)
    if elapsed_ms <= 0:
        raise ValueError("Expected at least one timed executor step")
    else:
        return {
            "steps": len(samples),
            "step_p50_ms": median(sample.total_ms for sample in samples),
            "vision_pct": 100 * sum(s.vision_ms for s in samples) / elapsed_ms,
            "prefill_pct": 100 * sum(s.prefill_ms for s in samples) / elapsed_ms,
            "decode_pct": 100 * sum(s.decode_ms for s in samples) / elapsed_ms,
            "without_vision": sum(sample.vision_calls == 0 for sample in samples),
            "limit_hits": sum(sample.hit_limit for sample in samples),
        }
