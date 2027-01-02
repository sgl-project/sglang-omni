# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""The controls of one Magenta RealTime 3 stream, validated and resolved to what the model reads."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import torch
from pydantic import TypeAdapter, ValidationError

from sglang_omni.models.magenta_rt3.architecture import (
    DEFAULT_SAMPLING_SEED,
    DEFAULT_STYLE_RVQ_LEVELS,
    FRAMES_PER_SECOND,
    MASKED_TOKEN,
    MRT3_BASE,
    ROLE_NAMES,
)
from sglang_omni.models.magenta_rt3.components.musiccoca import MusicCoCa
from sglang_omni.serve.realtime.schema import MagentaRT3SamplingConfig

MAGENTA_RT3_SAMPLING = TypeAdapter(MagentaRT3SamplingConfig)
# Note (Junnan Li): Every official Python caller, the CLI and the docs map text prompts into the audio embedding space.
USE_TEXT_MAPPER = True
# Note (Junnan Li): The official mapper noise seed.
MAPPER_SEED = 0
# Note (Junnan Li): 768 float32 values per prompt, so the cache holds at most 3 MiB.
MAX_CACHED_TEXT_PROMPTS = 1024


@dataclass(frozen=True, kw_only=True)
class StylePrompt:
    """One weighted style source: a text, or the embedding of an audio example."""

    weight: float
    text: str | None = None
    embedding: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class MagentaRT3Controls:
    """Every per-stream input of the model; style_tokens are already masked past the style levels."""

    temperature: float = MRT3_BASE.temperature
    top_k: int = MRT3_BASE.top_k
    seed: int = DEFAULT_SAMPLING_SEED
    style_tokens: tuple[int, ...] = (MASKED_TOKEN,) * MRT3_BASE.style_tokens
    role: int = MASKED_TOKEN
    style_guidance_scale: float = MRT3_BASE.style_guidance_scale
    audio_guidance_scale: float = MRT3_BASE.audio_guidance_scale
    role_guidance_scale: float = MRT3_BASE.role_guidance_scale
    distance_alpha: float = MRT3_BASE.distance_weighting_alpha
    forced_silence: bool = False
    forced_silence_frames: int = 0

    def to_dict(self) -> dict[str, float | int | bool | list[int]]:
        values = asdict(self)
        values["style_tokens"] = list(self.style_tokens)
        return values

    @classmethod
    def from_dict(
        cls, values: Mapping[str, float | int | bool | list[int]]
    ) -> MagentaRT3Controls:
        return cls(**{**values, "style_tokens": tuple(values["style_tokens"])})


@dataclass(frozen=True, kw_only=True)
class ControlRequest:
    """Validated controls whose style is still a prompt: raw tokens, or weighted prompts to encode."""

    controls: MagentaRT3Controls
    style_tokens: tuple[int, ...] | None
    style_prompts: tuple[StylePrompt, ...]
    style_levels: int

    def with_audio_prompt(self, embedding: torch.Tensor) -> ControlRequest:
        if self.style_tokens is not None:
            raise ValueError("set style_tokens or style prompts, not both")
        else:
            pass
        return replace(
            self,
            style_prompts=self.style_prompts
            + (StylePrompt(weight=1.0, embedding=embedding),),
        )

    def resolve(self, style_resolver: StyleResolver) -> MagentaRT3Controls:
        """The model inputs, with prompts encoded and style levels past style_levels masked."""
        if self.style_prompts:
            style_tokens = style_resolver.mix(self.style_prompts)
        elif self.style_tokens is not None:
            style_tokens = self.style_tokens
        else:
            style_tokens = self.controls.style_tokens
        return replace(
            self.controls,
            style_tokens=style_tokens[: self.style_levels]
            + (MASKED_TOKEN,) * (MRT3_BASE.style_tokens - self.style_levels),
        )


class StyleResolver:
    """Encodes style prompts with MusicCoCa and mixes them into 12 style tokens."""

    def __init__(
        self,
        musiccoca: MusicCoCa,
        *,
        device_stream: torch.Stream | None = None,
    ) -> None:
        self.musiccoca = musiccoca
        self.device_stream = device_stream
        self.text_embedding = lru_cache(maxsize=MAX_CACHED_TEXT_PROMPTS)(
            self.embed_text
        )

    def stream_context(self) -> AbstractContextManager[None]:
        if self.device_stream is None:
            return nullcontext()
        else:
            return torch.get_device_module(self.device_stream.device).stream(
                self.device_stream
            )

    def embed_text(self, text: str) -> torch.Tensor:
        with self.stream_context():
            return self.musiccoca.embed_text(
                [text], use_mapper=USE_TEXT_MAPPER, seed=MAPPER_SEED
            )[0]

    def embed_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """A 16 kHz mono waveform → its style embedding."""
        with self.stream_context():
            return self.musiccoca.embed_audio(waveform)

    def mix(self, prompts: tuple[StylePrompt, ...]) -> tuple[int, ...]:
        """The weighted average of the prompts' embeddings, quantized to style tokens."""
        total_weight = sum(prompt.weight for prompt in prompts)
        with self.stream_context():
            mixed = sum(
                (prompt.weight / total_weight)
                * (
                    self.text_embedding(prompt.text)
                    if prompt.embedding is None
                    else prompt.embedding
                )
                for prompt in prompts
            )
            return tuple(self.musiccoca.tokenize(mixed).tolist())


def parse_controls(
    sampling: Mapping[str, object],
    model_controls: Mapping[str, object],
    *,
    style_text: str | None,
) -> ControlRequest:
    """Generic sampling (temperature, top_k, seed), the model's own controls and a text style prompt over the defaults.

    Raises ValueError for a value outside the model's ranges.
    """
    try:
        controls = MAGENTA_RT3_SAMPLING.validate_python(dict(model_controls))
    except ValidationError as exc:
        raise ValueError(f"invalid Magenta RT3 control: {exc}") from exc
    defaults = MagentaRT3Controls()
    temperature = float(sampling.get("temperature", defaults.temperature))
    top_k = int(sampling.get("top_k", defaults.top_k))
    seed = int(sampling.get("seed", defaults.seed))
    if temperature < 0:
        raise ValueError(f"temperature must be at least 0, got {temperature}")
    elif top_k != -1 and not 1 <= top_k <= MRT3_BASE.codebook_size:
        raise ValueError(
            f"top_k must be -1 or in [1, {MRT3_BASE.codebook_size}], got {top_k}"
        )
    elif not 0 <= seed < 2**63:
        raise ValueError(f"seed must be in [0, 2**63), got {seed}")
    else:
        pass
    top_k = MRT3_BASE.codebook_size if top_k == -1 else top_k
    style_prompts = tuple(
        StylePrompt(text=prompt["text"], weight=prompt.get("weight", 1.0))
        for prompt in controls.get("style_prompts", [])
    )
    if style_text:
        style_prompts += (StylePrompt(text=style_text, weight=1.0),)
    else:
        pass
    role = controls.get("role")
    style_tokens = controls.get("style_tokens")
    if style_tokens is not None and style_prompts:
        raise ValueError("set style_tokens or style prompts, not both")
    else:
        pass
    return ControlRequest(
        controls=MagentaRT3Controls(
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            role=MASKED_TOKEN if role is None else ROLE_NAMES.index(role),
            style_guidance_scale=controls.get(
                "style_guidance_scale", defaults.style_guidance_scale
            ),
            audio_guidance_scale=controls.get(
                "audio_guidance_scale", defaults.audio_guidance_scale
            ),
            role_guidance_scale=controls.get(
                "role_guidance_scale", defaults.role_guidance_scale
            ),
            distance_alpha=controls.get("distance_alpha", defaults.distance_alpha),
            forced_silence=controls.get("forced_silence", defaults.forced_silence),
            forced_silence_frames=round(
                controls.get("forced_silence_s", 0.0) * FRAMES_PER_SECOND
            ),
        ),
        style_tokens=None if style_tokens is None else tuple(style_tokens),
        style_prompts=style_prompts,
        style_levels=controls.get("style_rvq_levels", DEFAULT_STYLE_RVQ_LEVELS),
    )


__all__ = [
    "MAGENTA_RT3_SAMPLING",
    "ControlRequest",
    "MagentaRT3Controls",
    "StylePrompt",
    "StyleResolver",
    "parse_controls",
]
