# SPDX-License-Identifier: Apache-2.0
"""MiniMax Music 3 prompt construction."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
else:
    pass

SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<|audio_cfg|>": 151654,
    "<|audio_start|>": 151669,
    "<|audio_end|>": 151670,
    "<|caption_start|>": 151671,
    "<|caption_end|>": 151672,
    "<|lyrics_start|>": 151673,
    "<|lyrics_end|>": 151674,
}
AUDIO_CODE_OFFSET = 151675

_SPECIAL_TAG_RE = re.compile(r"<\|([^|]*)\|>")
_LEADING_TAGS_RE = re.compile(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")
HORIZONTAL_RULE_LINE_PATTERN = re.compile(r"[^\S\n]*[-*_]{3,}")


def strip_nested_bold_markers(line: str) -> str:
    """Peel nested double-asterisk bold pairs in linear time matching repeated regex passes."""

    if "**" not in line:
        return line
    else:
        pass
    star_counts: list[int] = []
    text_segments: list[str] = []
    index = 0
    line_length = len(line)
    while True:
        star_start = index
        while index < line_length and line[index] == "*":
            index += 1
        star_counts.append(index - star_start)
        if index >= line_length:
            break
        else:
            pass
        text_start = index
        while index < line_length and line[index] != "*":
            index += 1
        text_segments.append(line[text_start:index])

    segment_count = len(text_segments)
    if segment_count == 0:
        return line
    else:
        pass

    previous_star = [position - 1 for position in range(segment_count + 1)]
    next_star = [position + 1 for position in range(segment_count + 1)]
    next_star[segment_count] = -1
    alive_stars = [True] * (segment_count + 1)

    active_left_indices = [
        position
        for position in range(segment_count)
        if star_counts[position] >= 2 and star_counts[position + 1] >= 2
    ]
    # note (0xtoward): Each pass processes surviving pairs left-to-right so shared star runs peel in the same order as repeated regex substitution while total work stays O(n).
    while active_left_indices:
        next_active_indices: list[int] = []
        queued_indices: set[int] = set()
        for left_index in active_left_indices:
            if not alive_stars[left_index]:
                continue
            else:
                pass
            right_index = next_star[left_index]
            if (
                right_index == -1
                or star_counts[left_index] < 2
                or star_counts[right_index] < 2
            ):
                continue
            else:
                pass
            star_counts[left_index] -= 2
            star_counts[right_index] -= 2

            left_boundary = left_index
            if left_index > 0 and star_counts[left_index] == 0:
                neighbor_left = previous_star[left_index]
                alive_stars[left_index] = False
                next_star[neighbor_left] = right_index
                previous_star[right_index] = neighbor_left
                left_boundary = neighbor_left
            else:
                pass

            right_boundary = right_index
            if right_index < segment_count and star_counts[right_index] == 0:
                neighbor_right = next_star[right_index]
                alive_stars[right_index] = False
                next_star[left_boundary] = neighbor_right
                previous_star[neighbor_right] = left_boundary
                right_boundary = neighbor_right
            else:
                pass

            if (
                star_counts[left_boundary] >= 2
                and star_counts[right_boundary] >= 2
                and left_boundary not in queued_indices
            ):
                queued_indices.add(left_boundary)
                next_active_indices.append(left_boundary)
            else:
                pass
        active_left_indices = next_active_indices

    output_parts: list[str] = []
    for position in range(segment_count):
        if star_counts[position]:
            output_parts.append("*" * star_counts[position])
        else:
            pass
        output_parts.append(text_segments[position])
    if star_counts[segment_count]:
        output_parts.append("*" * star_counts[segment_count])
    else:
        pass
    return "".join(output_parts)


def strip_horizontal_rules(lines: list[str]) -> str:
    """Drop horizontal-rule lines and surrounding blank-line runs in a single linear pass."""

    line_count = len(lines)
    kept_lines: list[str] = []
    index = 0
    while index < line_count:
        blank_start = index
        while index < line_count and lines[index] == "":
            index += 1
        if (
            index < line_count
            and HORIZONTAL_RULE_LINE_PATTERN.fullmatch(lines[index]) is not None
        ):
            while True:
                index += 1
                trailing_blank_start = index
                while index < line_count and lines[index] == "":
                    index += 1
                if (
                    index < line_count
                    and index > trailing_blank_start
                    and HORIZONTAL_RULE_LINE_PATTERN.fullmatch(lines[index]) is not None
                ):
                    continue
                else:
                    kept_lines.append("")
                    break
        else:
            kept_lines.extend(lines[blank_start:index])
            if index < line_count:
                kept_lines.append(lines[index])
                index += 1
            else:
                pass
    return "\n".join(kept_lines)


def strip_markdown_residuals(text: str) -> str:
    """Deterministically strip Markdown syntax left after optional HTML parsing."""

    if not text:
        return text
    else:
        pass
    lines_out: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line:
            lines_out.append("")
            continue
        else:
            pass
        line = raw_line
        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
        line = re.sub(r"^\s*[*+-]\s+", "", line)
        line = re.sub(r"^\s*\*\s+", "", line)
        line = strip_nested_bold_markers(line)
        line = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line)
        lines_out.append(line.rstrip())
    return strip_horizontal_rules(lines_out)


def remove_markdown_format(text: str) -> str:
    """Remove the Markdown forms accepted by the model input contract."""

    return strip_markdown_residuals(text).replace("• ", "").replace("    ", "")


def clean_caption(caption: str) -> str:
    """Apply source order: special tokens -> markdown -> newline collapse."""

    def _special(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        parts = inner.split(None, 1)
        return f"{parts[0]} is {parts[1]}" if len(parts) == 2 else inner

    text = _SPECIAL_TAG_RE.sub(_special, caption)
    text = remove_markdown_format(text)
    # The source uses {2,}, not {3,}; this affects blank-line token positions.
    return re.sub(r"\n{2,}", "\n", text)


def strip_text_after_leading_tags(text: str) -> str:
    """Keep only consecutive structural tags at the start of a line."""

    if not text:
        return text
    else:
        pass
    output: list[str] = []
    for line in text.split("\n"):
        match = _LEADING_TAGS_RE.match(line)
        output.append(match.group(1).strip() if match else line)
    return "\n".join(output)


def lowercase_bracketed_tags(text: str) -> str:
    """Lowercase non-empty bracketed tags in a single linear pass."""
    if "[" not in text or "]" not in text:
        return text
    else:
        pass
    output_parts: list[str] = []
    cursor = 0
    text_length = len(text)
    while cursor < text_length:
        open_index = text.find("[", cursor)
        if open_index == -1:
            output_parts.append(text[cursor:])
            break
        else:
            pass
        close_index = text.find("]", open_index + 1)
        if close_index == -1:
            output_parts.append(text[cursor:])
            break
        else:
            pass
        if close_index == open_index + 1:
            output_parts.append(text[cursor : open_index + 1])
            cursor = open_index + 1
        else:
            output_parts.append(text[cursor : open_index + 1])
            output_parts.append(text[open_index + 1 : close_index].lower())
            output_parts.append("]")
            cursor = close_index + 1
    return "".join(output_parts)


def normalize_lyrics(lyrics: str) -> str:
    """Apply source _normalize_lyrics_text byte-for-byte for strings."""
    text = strip_text_after_leading_tags(lyrics)
    text = text.replace("] ", "]\n")
    text = text.replace(" [", "\n[")
    text = text.replace(" ^ ", "\n")
    text = lowercase_bracketed_tags(text)
    text = f"[start]\n{text}"
    return text


def build_prompt(caption: str, lyrics: str) -> str:
    return (
        "<|im_start|><|caption_start|>"
        f"{clean_caption(caption)}"
        "<|caption_end|><|lyrics_start|>"
        f"{normalize_lyrics(lyrics)}"
        "<|lyrics_end|><|im_end|><|audio_start|>"
    )


def validate_tokenizer_ids(tokenizer: "PreTrainedTokenizerBase") -> None:
    """Fail fast when a tokenizer is not the supported music tokenizer."""

    for token, expected in SPECIAL_TOKEN_IDS.items():
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id != expected:
            raise ValueError(
                f"MiniMax Music 3 tokenizer mismatch for {token}: "
                f"expected {expected}, got {token_id}"
            )
        else:
            pass


__all__ = [
    "AUDIO_CODE_OFFSET",
    "SPECIAL_TOKEN_IDS",
    "build_prompt",
    "clean_caption",
    "normalize_lyrics",
    "validate_tokenizer_ids",
]
