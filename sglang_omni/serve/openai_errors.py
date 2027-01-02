# SPDX-License-Identifier: Apache-2.0
"""Shared OpenAI-compatible API error classification helpers."""

from __future__ import annotations

import re

from sglang_omni.admission import QueueFullError

# A request ID that a live, retired or aborting request still holds; the caller can send again with another ID.
REQUEST_ID_CONFLICT = re.compile(r"^Request .+ already exists$", re.DOTALL)

_BAD_REQUEST_MARKERS = (
    "Invalid Index-Translate request.",
    "Unsupported language:",
    "repetition_penalty must be in (0, 2]",
    "beam_width",
    "keyterms cannot extend a prompt",
    "return_word_timestamps",
    "beam_search_diversity_rate",
    "beam_search_diversity_mode",
    "beam_search_length_penalty",
    "beam_search_early_stopping",
    "longer than the model's context length",
    "Requested token count exceeds the model's maximum context length",
    "Request has no prompt tokens",
    "CFG request group requires ",
    "speculative decoding reserve",
    "Speculative decoding does not support",
    "out-of-vocabulary token id",
    "accepts audio up to",
    "requires at least two valid mel frames",
    "must contain exactly one <|audio|> token",
    "could not decode the uploaded audio",
    "use_audio_in_video requires every video in a multi-video request",
    "Embedded audio stream decoded no samples:",
    "Invalid media data while extracting embedded audio from",
    "Invalid media data while decoding video path=",
    "Video request exceeds the server budget:",
    "Qwen3-Omni requires all videos in a request to have the same sampled FPS",
    "video_fps must be positive and finite",
    "video_max_frames must be positive",
    "Video pixel budgets must be positive",
    "Video minimum pixel budget exceeds maximum budget",
    "Video input has invalid duration or frame rate",
    "MiniCPM-o video stack_frames currently supports only 1",
    "MiniCPM-o video inputs must be",
    "MiniCPM-o video inputs must have shape",
    "MiniCPM-o video frames must have",
    "MiniCPM-o speech output does not stream",
    "speech input must be nonempty text",
    "speech requests require the speech pipeline",
    "speech input has no speakable tokens",
    "video_url requires a media URL",
    "chat content part",
    "max_new_tokens must be",
    "Fun-ASR Apple currently requires temperature=0",
    "Nemotron 3.5 ASR supports greedy RNN-T decoding only; temperature must be 0",
    "Nemotron 3.5 ASR does not support a text prompt",
    "supports only greedy decoding",
    "Audar-TTS temperature must be non-negative",
    "Audar-TTS top_p must be in (0, 1]",
    "Audar-TTS repetition_penalty must be positive",
    "Audar-TTS reference audio must be 5-15 seconds",
    "Fun-CosyVoice3 reference audio must be at least 45 ms",
    "CosyVoice3 reference audio exceeds 30 seconds",
    "supported for speech token extraction",
    "exceeds the maximum allowed length",
    "sequence exceeds max_length",
    "multimodal_train_inputs",
    "disallowed special token",
    "stop strings are allowed",
    "stop_regex patterns are allowed",
    "AuK speech requires",
    "AuK gen_seconds must be",
    "AuK seed must be",
    "AuK requires a natural-language",
    "AuK accepts at most one",
    "AuK expected a",
    "AuK references must be",
    "PersonaPlex request needs",
    "PersonaPlex needs at least one 80 ms frame",
    "PersonaPlex seed must be",
    "PersonaPlex audio_temperature must be",
    "PersonaPlex audio_top_k must be",
    "PersonaPlex stop must be",
    "PersonaPlex stop_token_ids must be",
    "PersonaPlex sampling parameters must be",
    "PersonaPlex takes one caller recording",
    "Unsupported PersonaPlex audio input",
    "Moshi takes no ",
    "Drama 3 request:",
    "Zonos3 request:",
    "Ming 3 ASR request:",
    "YuE2 request:",
    "Magenta RT3 request:",
    "GPT-SoVITS request:",
    "GLM-TTS request:",
    "Irodori-TTS request:",
    "; packaged voices:",
    "Native generation request ",
    "Native chat request rejected: ",
    "Invalid UMM request: ",
)
_BAD_REQUEST_PATTERNS = (
    re.compile(
        r"\bAuK (?:nfe|cfg_strength|sway_sampling_coef|max_seconds) is a server-level setting"
    ),
    re.compile(r"^Could not decode .+ audio input$"),
    re.compile(r"""^Unknown language=(['"]).+\1\. Supported values: \[[^]]+\]$"""),
    re.compile(r"^Request\s+\S+\s+exceeds the maximum number of tokens:"),
    re.compile(r"Request requires more tokens than the \S+ KV cache can hold"),
    re.compile(r"^Request\s+\S+\s+requires too many SWA KV tokens for"),
    REQUEST_ID_CONFLICT,
    re.compile(r"^seed must be an integer, got \w+$"),
    re.compile(r"^Request integer exceeds the MessagePack range$"),
    re.compile(r"^sampling_seed must be in \[-2\*\*63, 2\*\*63 - 1\], got -?\d+\.$"),
    re.compile(r"^stop_regex is \d+ bytes, over the \d+-byte limit"),
    re.compile(r"^Media URL returned HTTP 404: "),
    re.compile(r"^S2-Pro top_k must be -1 or between 1 and \d+; got -?\d+$"),
    re.compile(
        r"^Qwen3-TTS (?:Base|CustomVoice|VoiceDesign) "
        r"(?:checkpoint does not support|does not accept) "
    ),
    re.compile(
        r"^Qwen3-TTS (?:Base|VoiceDesign) requires "
        r"(?:ref_audio|reference audio|non-empty ref_text|instructions)\b"
    ),
    re.compile(r"^Qwen3-TTS task_type must be one of "),
    re.compile(r"^Unsupported Qwen3-TTS CustomVoice speaker "),
    re.compile(
        r"^voxcpm2? (?:ref_text requires reference audio|accepts at most one reference audio)$"
    ),
    re.compile(r"^ref_continuation requires VoxCPM2, reference audio and ref_text$"),
    re.compile(r"^VoxCPM min_len must be >= 0 and below max_new_tokens$"),
    re.compile(r"^VoxCPM inference_timesteps plus one must fit in int64$"),
    re.compile(
        r"^VoxCPM (?:temperature|cfg_value) must be non-negative and finite in FP32$"
    ),
    re.compile(r"^VoxCPM prompt is too long: \d+ > \d+$"),
    re.compile(r"^VoxCPM prompt plus max_new_tokens exceeds model context: "),
)


def is_bad_request_error(exc: BaseException) -> bool:
    message = str(exc)
    return any(marker in message for marker in _BAD_REQUEST_MARKERS) or any(
        pattern.search(message) is not None for pattern in _BAD_REQUEST_PATTERNS
    )


def generation_error_status_code(exc: BaseException) -> int:
    """Map a failure to 503 for a full queue, 409 for a request ID in use, 400 for another caller error, else 500."""
    if QueueFullError.matches(exc):
        return 503
    elif REQUEST_ID_CONFLICT.search(str(exc)) is not None:
        return 409
    elif is_bad_request_error(exc):
        return 400
    else:
        return 500
