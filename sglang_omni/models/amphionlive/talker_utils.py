# SPDX-License-Identifier: Apache-2.0
"""Talker asset resolution, voice reference decoding, lead trimming, and spoken number normalization."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from sglang_omni.models.amphionlive.spec import (
    PCM16_BYTES_PER_SAMPLE,
    DecodePresetSpec,
    JsonObject,
)
from sglang_omni.scheduling.dots_tts.hf_config import (
    DotsTTSCheckpointPaths,
    resolve_dots_tts_checkpoint_paths,
)
from sglang_omni.utils.audio import ResampleOptions, cached_resample

TTS_INTERLEAVE_PREFIX = "[\u6d41\u5f0f\u8bed\u97f3\u5408\u6210]"
DOTS_YIELD_TOKEN = "<|audio_gen_yield|>"
TEXT_COND_END_TOKEN = "<|text_cond_end|>"
AUDIO_GEN_START_TOKEN = "<|audio_gen_start|>"
DOTS_SAMPLE_RATE_HZ = 48000
SPEAKER_SAMPLE_RATE_HZ = 16000
FRAMES_PER_PATCH = 2
DEFAULT_SPEECH_DELAY_FRAMES = 2
DEFAULT_SPEAKER_SCALE = 1.5
DEFAULT_GUIDANCE_SCALE = 1.2
DEFAULT_ODE_STEPS = 10
DEFAULT_EOS_THRESHOLD = DecodePresetSpec.eos_threshold
PCM16_OUTPUT_SCALE = 32767.0
PCM16_SAMPLE_BYTES = PCM16_BYTES_PER_SAMPLE
PATCH_DURATION_MS = 160
DEFAULT_INITIAL_SILENCE_PATCHES = 2
VOICE_FILENAME_SUFFIXES: tuple[str, ...] = (
    "_en_ref_16k",
    "_zh_ref_16k",
    "_ref_16k",
    "_ref",
    "",
)
VOICE_CLONE_MIN_SECONDS = 1.5
VOICE_CLONE_MAX_SECONDS = 12.0
VOICE_CLONE_MIN_RMS = 0.005
LEAD_SILENCE_THRESHOLD = 0.002
LEAD_PREROLL_DIVISOR = 50
PCM16_INPUT_SCALE = 32768.0
HIGH_QUALITY_RESAMPLE_OPTIONS: ResampleOptions = {
    "lowpass_filter_width": 64,
    "rolloff": 0.95,
    "resampling_method": "sinc_interp_kaiser",
}

CJK_PATTERN = re.compile(r"[\u3400-\u9fff]")
NUMBER_PATTERN = re.compile(
    r"(?P<cur>[$\u20ac\u00a3\u00a5])?(?P<num>\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<scale> (?:thousand|million|billion|trillion)\b)?"
    r"(?:(?P<time>:\d{2})|(?P<ord>st|nd|rd|th)\b|(?P<pct>\s?%)|(?P<deg>\s?\u00b0\s?[CF])\b)?"
)
RANGE_PATTERN = re.compile(r"\s?[-\u2013~]\s?(?=[$\u20ac\u00a3\u00a5]?\d)")
GROWING_TAIL_PATTERN = re.compile(
    r"(?:[$\u20ac\u00a3\u00a5]?\d[\d,.:]*(?:\s?[-\u2013~]\s?[$\u20ac\u00a3\u00a5]?[\d,.:]*)?(?:\s?\u00b0\s?[CF]?)?|[$\u20ac\u00a3\u00a5])$"
)
SCALE_TAIL_PATTERN = re.compile(r"[$\u20ac\u00a3\u00a5]?\d[\d,.]* ([a-z]{0,9})$")
SCALE_WORDS = ("thousand", "million", "billion", "trillion")

EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
EN_SCALES = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (1000, "thousand"),
)
EN_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
EN_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "\u20ac": ("euro", "euros", "cent", "cents"),
    "\u00a3": ("pound", "pounds", "penny", "pence"),
    "\u00a5": ("yuan", "yuan", "fen", "fen"),
}
ZH_DIGITS = "\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d"
ZH_CURRENCIES = {
    "$": "\u7f8e\u5143",
    "\u20ac": "\u6b27\u5143",
    "\u00a3": "\u82f1\u9551",
    "\u00a5": "\u5143",
}
ZH_TWO_CLASSIFIERS = "\u4e2a\u53ea\u4ef6\u4f4d\u6761\u6b21\u5929\u5e74\u6708\u5c81\u672c\u53f0\u5f20\u8f86"


def high_quality_resample(
    waveform: torch.Tensor, orig_sample_rate: int, target_sample_rate: int
) -> torch.Tensor:
    if orig_sample_rate == target_sample_rate:
        return waveform
    else:
        return cached_resample(
            waveform,
            orig_sample_rate,
            target_sample_rate,
            HIGH_QUALITY_RESAMPLE_OPTIONS,
        )


def waveform_to_pcm16_bytes(
    waveform: torch.Tensor,
    *,
    source_sample_rate_hz: int,
    target_sample_rate_hz: int,
) -> bytes:
    mono = waveform.reshape(-1).detach().float().cpu()
    if mono.numel() == 0:
        return b""
    else:
        pass
    if source_sample_rate_hz != target_sample_rate_hz:
        mono = high_quality_resample(
            mono.unsqueeze(0), source_sample_rate_hz, target_sample_rate_hz
        )[0]
    else:
        pass
    clipped = mono.clamp(-1.0, 1.0).numpy()
    return (clipped * PCM16_OUTPUT_SCALE).astype("<i2").tobytes()


@dataclass(kw_only=True)
class TalkerFrameInput:
    """Per-frame payload arriving from Stage 1 Thinker."""

    frame_index: int
    eos: bool = False
    reply_id: int | None = None
    reply_started: bool = False
    reply_forced: bool = False
    speech_delay_frames: int = DEFAULT_SPEECH_DELAY_FRAMES
    reply_text_delta: str = ""
    reply_text: str = ""
    reply_finished: bool = False
    reply_done_reason: str | None = None
    previous_reply_finished: bool = False
    previous_reply_id: int | None = None
    previous_reply_text: str = ""
    previous_reply_done_reason: str | None = None
    yield_fired: bool = False
    yield_prob: float = 0.0
    tool_calls: list[JsonObject] = field(default_factory=list)
    upstream_micro_timings: dict[str, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class TalkerStepOutput:
    """Audio patches, reply lifecycle status, and micro timings emitted by TalkerBackend."""

    pcm_patches: list[bytes] = field(default_factory=list)
    reply_done_reason: str | None = None
    reply_done_reply_id: int | None = None
    talker_speaking: bool = False
    playout_end_frame: int | None = None
    micro_timings: dict[str, float] = field(default_factory=dict)


def load_talker_manifest_flags(
    manifest_path: Path | None,
) -> tuple[bool, int, str]:
    """Read talker_number_words, speech_delay_frames, and yield token from amphionlive.json."""
    if manifest_path is None or not manifest_path.is_file():
        return True, DEFAULT_SPEECH_DELAY_FRAMES, DOTS_YIELD_TOKEN
    else:
        pass
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, Mapping):
        raise ValueError(f"Invalid manifest JSON at {manifest_path}")
    else:
        pass
    use_number_words = raw_manifest.get("talker_number_words", True)
    speech_delay_frames = raw_manifest.get(
        "speech_delay_frames", DEFAULT_SPEECH_DELAY_FRAMES
    )
    yield_token_text = raw_manifest.get("dots_yield_token", DOTS_YIELD_TOKEN)
    if not isinstance(use_number_words, bool):
        raise ValueError(
            f"Expected bool for talker_number_words, got {use_number_words!r}"
        )
    elif isinstance(speech_delay_frames, bool) or not isinstance(
        speech_delay_frames, int
    ):
        raise ValueError(
            f"Expected integer for speech_delay_frames, got {speech_delay_frames!r}"
        )
    elif not isinstance(yield_token_text, str):
        raise ValueError(f"Expected str for dots_yield_token, got {yield_token_text!r}")
    else:
        return use_number_words, speech_delay_frames, yield_token_text


def resolve_amphionlive_talker_assets(
    model_path: str | Path,
) -> tuple[Path, Path | None, Path | None, DotsTTSCheckpointPaths]:
    """Locate the bundle and validate its checkpoint files."""
    root_dir = Path(model_path)
    if (root_dir / "talker" / "dots_base").is_dir():
        talker_dir = root_dir / "talker"
    else:
        talker_dir = root_dir
    voices_dir = (root_dir / "voices") if (root_dir / "voices").is_dir() else None
    manifest_path = (
        (root_dir / "amphionlive.json")
        if (root_dir / "amphionlive.json").is_file()
        else None
    )
    paths = resolve_dots_tts_checkpoint_paths(talker_dir)
    core_weights_path = paths.core_weights_path or paths.base_dir / "model.safetensors"
    for required_path in (
        core_weights_path,
        paths.vocoder_weights_path,
        paths.speaker_weights_path,
        paths.latent_stats_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing required talker asset: {required_path}")
        else:
            pass
    return talker_dir, voices_dir, manifest_path, paths


def resolve_amphionlive_talker_dir(
    model_path: str | Path,
) -> tuple[Path, Path | None, Path | None]:
    talker_dir, voices_dir, manifest_path, _ = resolve_amphionlive_talker_assets(
        model_path
    )
    return talker_dir, voices_dir, manifest_path


def resolve_voice_path(voice_name_or_path: str, voices_dir: Path | None) -> Path:
    direct_path = Path(voice_name_or_path)
    if direct_path.is_file():
        return direct_path
    else:
        pass
    if voices_dir is None or not voices_dir.is_dir():
        raise FileNotFoundError(
            f"Voice {voice_name_or_path!r} not found and no voices_dir configured"
        )
    else:
        pass
    normalized = voice_name_or_path.strip().lower()
    for voice_stem in dict.fromkeys((normalized, voice_name_or_path.strip())):
        for suffix in VOICE_FILENAME_SUFFIXES:
            filename = f"{voice_stem}{suffix}.wav" if suffix else f"{voice_stem}.wav"
            candidate = voices_dir / filename
            if candidate.is_file():
                return candidate
            else:
                pass
    exact_path = voices_dir / voice_name_or_path
    if exact_path.is_file():
        return exact_path
    else:
        pass
    raise FileNotFoundError(f"Unknown voice {voice_name_or_path!r} in {voices_dir}")


def load_reference_waveform_16k(audio_path: Path) -> torch.Tensor:
    audio_array, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(audio_array.mean(axis=1)).contiguous()
    return high_quality_resample(
        mono.unsqueeze(0), int(sample_rate), SPEAKER_SAMPLE_RATE_HZ
    )[0]


def decode_voice_clone_pcm16(
    voice_sample: bytes | str,
) -> tuple[torch.Tensor, str]:
    """Validate raw or base64 16 kHz mono PCM16 voice clone sample and return (waveform_16k, sha256)."""
    if isinstance(voice_sample, str):
        try:
            raw_bytes = base64.b64decode(voice_sample, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("voice_sample is not valid base64") from exc
    else:
        raw_bytes = voice_sample
    if len(raw_bytes) == 0 or len(raw_bytes) % 2 != 0:
        raise ValueError("voice_sample must contain complete 16-bit PCM samples")
    else:
        pass
    pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / PCM16_INPUT_SCALE
    duration_seconds = len(pcm) / SPEAKER_SAMPLE_RATE_HZ
    if not VOICE_CLONE_MIN_SECONDS <= duration_seconds <= VOICE_CLONE_MAX_SECONDS:
        raise ValueError(
            f"Voice sample duration {duration_seconds:.2f}s outside "
            f"[{VOICE_CLONE_MIN_SECONDS}, {VOICE_CLONE_MAX_SECONDS}]s"
        )
    else:
        pass
    rms = float(np.sqrt(np.mean(pcm**2)))
    if rms < VOICE_CLONE_MIN_RMS:
        raise ValueError(f"Voice sample is too quiet (rms={rms:.5f})")
    else:
        pass
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return torch.from_numpy(pcm.copy()), digest


@dataclass(kw_only=True)
class LeadSilenceTrimmer:
    """Drops up to budget_samples of near-silence before a reply's first voiced sample."""

    budget_samples: int
    sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ
    trimmed_samples: int = 0
    is_voiced: bool = False

    def trim(self, waveform: torch.Tensor) -> torch.Tensor | None:
        if self.budget_samples <= 0 or self.is_voiced:
            return waveform
        else:
            pass
        remaining_budget = self.budget_samples - self.trimmed_samples
        loud_indices = (waveform.abs() > LEAD_SILENCE_THRESHOLD).nonzero(as_tuple=False)
        if loud_indices.numel() == 0 and waveform.numel() <= remaining_budget:
            self.trimmed_samples += waveform.numel()
            return None
        else:
            pass
        if loud_indices.numel() > 0:
            first_loud = int(loud_indices[0, 0].item())
            preroll = self.sample_rate_hz // LEAD_PREROLL_DIVISOR
            cut_samples = max(0, min(first_loud - preroll, remaining_budget))
        else:
            cut_samples = 0
        self.trimmed_samples += cut_samples
        self.is_voiced = True
        return waveform[cut_samples:]


def english_int_to_words(number: int) -> str:
    if number < 20:
        return EN_ONES[number]
    elif number < 100:
        remainder = number % 10
        if remainder == 0:
            return EN_TENS[number // 10]
        else:
            return f"{EN_TENS[number // 10]}-{EN_ONES[remainder]}"
    elif number < 1000:
        remainder = number % 100
        if remainder == 0:
            return f"{EN_ONES[number // 100]} hundred"
        else:
            return f"{EN_ONES[number // 100]} hundred {english_int_to_words(remainder)}"
    else:
        for scale_value, scale_name in EN_SCALES:
            if number >= scale_value:
                remainder = number % scale_value
                prefix = f"{english_int_to_words(number // scale_value)} {scale_name}"
                if remainder == 0:
                    return prefix
                else:
                    return f"{prefix} {english_int_to_words(remainder)}"
            else:
                pass
        raise ValueError(f"Unsupported integer magnitude: {number}")


def english_year_to_words(year: int) -> str:
    if 2000 <= year <= 2009:
        if year == 2000:
            return "two thousand"
        else:
            return f"two thousand {EN_ONES[year - 2000]}"
    else:
        high_pair, low_pair = divmod(year, 100)
        high_words = english_int_to_words(high_pair)
        if low_pair == 0:
            return f"{high_words} hundred"
        elif low_pair < 10:
            return f"{high_words} oh {EN_ONES[low_pair]}"
        else:
            return f"{high_words} {english_int_to_words(low_pair)}"


def english_ordinal_to_words(number: int) -> str:
    words = english_int_to_words(number)
    head, _, last = words.rpartition(" ")
    last_head, dash, last_tail = last.rpartition("-")
    base_word = last_tail if dash else last
    irregular = EN_ORDINALS.get(base_word)
    if irregular is not None:
        ordinal_word = irregular
    elif base_word.endswith("y"):
        ordinal_word = f"{base_word[:-1]}ieth"
    else:
        ordinal_word = f"{base_word}th"
    final_last = f"{last_head}-{ordinal_word}" if dash else ordinal_word
    if head:
        return f"{head} {final_last}"
    else:
        return final_last


def english_digits_to_words(digits: str) -> str:
    return " ".join(EN_ONES[int(char)] for char in digits)


def english_number_to_words(raw_number: str, *, allow_year: bool) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if len(whole) > 15:
        return english_digits_to_words(whole)
    else:
        pass
    if (
        allow_year
        and not fraction
        and "," not in raw_number
        and len(whole) == 4
        and 1100 <= int(whole) <= 2099
    ):
        words = english_year_to_words(int(whole))
    else:
        words = english_int_to_words(int(whole))
    if fraction:
        return f"{words} point {english_digits_to_words(fraction)}"
    else:
        return words


def chinese_chunk_below_10k(chunk: int) -> str:
    units = ("", "\u5341", "\u767e", "\u5343")
    output = ""
    pending_zero = False
    for power in range(3, -1, -1):
        digit = (chunk // (10**power)) % 10
        if digit != 0:
            if pending_zero and output:
                output += "\u96f6"
            else:
                pass
            output += ZH_DIGITS[digit] + units[power]
            pending_zero = False
        else:
            pending_zero = True
    return output


def chinese_int_to_words(number: int) -> str:
    if number == 0:
        return "\u96f6"
    else:
        pass
    parts: list[str] = []
    big_units = ("", "\u4e07", "\u4ebf", "\u4e07\u4ebf")
    unit_index = 0
    remaining = number
    lower_chunk_needs_zero = False
    while remaining > 0:
        remaining, chunk = divmod(remaining, 10000)
        if chunk != 0:
            chunk_text = chinese_chunk_below_10k(chunk)
            if parts and lower_chunk_needs_zero:
                parts.append("\u96f6")
            else:
                pass
            parts.append(chunk_text + big_units[unit_index])
        else:
            pass
        lower_chunk_needs_zero = chunk < 1000
        unit_index += 1
    text = "".join(reversed(parts))
    if text.startswith("\u4e00\u5341"):
        return text[1:]
    else:
        return text


def chinese_number_to_words(raw_number: str, following_text: str) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if following_text.startswith("\u5e74") and len(whole) == 4 and not fraction:
        return "".join(ZH_DIGITS[int(char)] for char in whole)
    else:
        pass
    if len(whole) > 12 or (
        len(whole) == 11
        and whole.startswith("1")
        and whole[1] in "3456789"
        and not fraction
        and "," not in raw_number
    ):
        return "".join(ZH_DIGITS[int(char)] for char in whole)
    else:
        pass
    words = chinese_int_to_words(int(whole))
    if (
        whole == "2"
        and not fraction
        and bool(following_text[:1])
        and following_text[:1] in ZH_TWO_CLASSIFIERS
    ):
        words = "\u4e24"
    else:
        pass
    if fraction:
        frac_words = "".join(ZH_DIGITS[int(char)] for char in fraction)
        return f"{words}\u70b9{frac_words}"
    else:
        return words


def format_matched_number(
    match: re.Match[str], full_text: str, is_chinese: bool
) -> str:
    currency = match.group("cur")
    raw_number = match.group("num")
    following_text = full_text[match.end() : match.end() + 2]
    if is_chinese:
        words = chinese_number_to_words(raw_number, following_text)
        if match.group("pct"):
            return f"\u767e\u5206\u4e4b{words}"
        elif match.group("time"):
            minutes = int(match.group("time")[1:])
            if minutes == 0:
                return f"{words}\u70b9"
            elif minutes < 10:
                return f"{words}\u70b9\u96f6{chinese_int_to_words(minutes)}\u5206"
            else:
                return f"{words}\u70b9{chinese_int_to_words(minutes)}\u5206"
        elif match.group("deg"):
            unit = (
                "\u6444\u6c0f\u5ea6"
                if match.group("deg").strip().endswith("C")
                else "\u534e\u6c0f\u5ea6"
            )
            return f"{words}{unit}"
        else:
            suffix = ZH_CURRENCIES[currency] if currency else ""
            return f"{words}{suffix}"
    else:
        if match.group("time"):
            hours = int(raw_number.replace(",", "").split(".")[0])
            minutes = int(match.group("time")[1:])
            hour_words = english_int_to_words(hours)
            if minutes == 0:
                return hour_words
            elif minutes < 10:
                return f"{hour_words} oh {EN_ONES[minutes]}"
            else:
                return f"{hour_words} {english_int_to_words(minutes)}"
        elif match.group("ord"):
            return english_ordinal_to_words(int(raw_number.replace(",", "")))
        else:
            pass
        scale = match.group("scale") or ""
        if currency and scale:
            num_words = english_number_to_words(raw_number, allow_year=False)
            return f"{num_words}{scale} {EN_CURRENCIES[currency][1]}"
        elif currency:
            one_unit, many_unit, sub_one, sub_many = EN_CURRENCIES[currency]
            whole, _, fraction = raw_number.replace(",", "").partition(".")
            unit = one_unit if whole == "1" else many_unit
            words = f"{english_int_to_words(int(whole))} {unit}"
            if fraction and len(fraction) == 2 and int(fraction) != 0:
                sub_unit = sub_one if fraction == "01" else sub_many
                words = f"{words} and {english_int_to_words(int(fraction))} {sub_unit}"
            else:
                pass
            return words
        else:
            allow_year = not match.group("pct") and not match.group("deg") and not scale
            words = english_number_to_words(raw_number, allow_year=allow_year) + scale
            if match.group("pct"):
                return f"{words} percent"
            elif match.group("deg"):
                unit = (
                    "Celsius"
                    if match.group("deg").strip().endswith("C")
                    else "Fahrenheit"
                )
                return f"{words} degrees {unit}"
            else:
                return words


def spoken_number_words(text: str) -> tuple[str, list[int]]:
    """Convert numbers to spoken words and map each output character to its source end offset."""
    is_chinese = bool(CJK_PATTERN.search(text))
    output_chars: list[str] = []
    source_ends: list[int] = []
    cursor = 0
    matches = list(NUMBER_PATTERN.finditer(text))
    for match_index, match in enumerate(matches):
        if match.start() < cursor:
            continue
        else:
            pass
        glued_left = (
            match.start() > 0 and text[match.start() - 1].isalpha() and not is_chinese
        )
        glued_right = (
            match.end() < len(text)
            and text[match.end()].isalpha()
            and not is_chinese
            and not match.group("ord")
        )
        if glued_left or glued_right:
            continue
        else:
            pass
        for char_index in range(cursor, match.start()):
            output_chars.append(text[char_index])
            source_ends.append(char_index + 1)
        words = format_matched_number(match, text, is_chinese)
        span_end = match.end()
        next_match = (
            matches[match_index + 1] if match_index + 1 < len(matches) else None
        )
        range_gap = RANGE_PATTERN.match(text, span_end)
        if (
            next_match is not None
            and range_gap is not None
            and range_gap.end() == next_match.start()
        ):
            connector = "\u5230" if is_chinese else " to "
            words = f"{words}{connector}{format_matched_number(next_match, text, is_chinese)}"
            span_end = next_match.end()
        else:
            pass
        if not is_chinese and output_chars and output_chars[-1].isdigit():
            words = f" {words}"
        else:
            pass
        output_chars.extend(words)
        source_ends.extend([span_end] * len(words))
        cursor = span_end
    for char_index in range(cursor, len(text)):
        output_chars.append(text[char_index])
        source_ends.append(char_index + 1)
    return "".join(output_chars), source_ends


def stable_text_length(text: str, finished: bool = False) -> int:
    """Return the prefix length of streaming text safe to normalize without trailing-number ambiguity."""
    if finished:
        return len(text)
    else:
        pass
    grow_match = GROWING_TAIL_PATTERN.search(text)
    if grow_match is not None:
        return grow_match.start()
    else:
        pass
    scale_match = SCALE_TAIL_PATTERN.search(text)
    if scale_match is not None and any(
        word.startswith(scale_match.group(1)) for word in SCALE_WORDS
    ):
        return scale_match.start()
    else:
        return len(text)
