# SPDX-License-Identifier: Apache-2.0
"""GLM-TTS text and prompt assembly without executing checkpoint Python."""

from __future__ import annotations

import json
import re
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

from sglang_omni.models.glm_tts.constants import (
    BEGIN_OF_AUDIO,
    END_OF_AUDIO,
    SPEECH_TOKEN_COUNT,
    SPEECH_TOKEN_START,
)

# note (Haoyang Ping): The split pattern is part of the GLM4Tokenizer checkpoint format.
TEXT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def load_text_tokenizer(model_dir: str) -> tiktoken.Encoding:
    directory = Path(model_dir) / "vq32k-phoneme-tokenizer"
    tokenizer_config = json.loads((directory / "tokenizer_config.json").read_text())
    added = tokenizer_config["added_tokens_decoder"]
    expected = {
        END_OF_AUDIO: "<|user|>",
        BEGIN_OF_AUDIO: "<|begin_of_audio|>",
        SPEECH_TOKEN_START: "<|audio_0|>",
        SPEECH_TOKEN_START + SPEECH_TOKEN_COUNT - 1: "<|audio_32767|>",
    }
    for token_id, token in expected.items():
        if added.get(str(token_id), {}).get("content") != token:
            raise ValueError(f"Expected GLM-TTS token {token} at index {token_id}")
        else:
            pass
    return tiktoken.Encoding(
        name="glm_tts",
        pat_str=TEXT_PATTERN,
        mergeable_ranks=load_tiktoken_bpe(str(directory / "tokenizer.model")),
        special_tokens={},
    )


def normalize_sentence(text: str) -> str:
    """Match terminal punctuation for plain, already verbalized sentences."""
    sentence = " ".join(text.lower().split())
    if not sentence:
        raise ValueError(
            "GLM-TTS request: text and reference transcript must be nonempty"
        )
    else:
        pass
    chinese = re.search(r"[\u4e00-\u9fff]", sentence) is not None
    if chinese:
        sentence = re.sub(r"(?!(?<=\d),(?=\d))[,:：;；、]", "，", sentence)
        sentence = re.sub(r"(?!(?<=\d)\.(?=\d))[.…]", "。", sentence)
    else:
        sentence = sentence.replace("’", "'")
        sentence = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", sentence)
        sentence = re.sub(
            r"(?!(?<=\d)[.,](?=\d))([.,!?;:])\s*", r"\1 ", sentence
        ).strip()
    sentence = re.sub(r"(?<![a-z0-9.,!?;:]) | (?![a-z0-9])", "", sentence)
    sentence = re.sub(
        r"[。？！；：、.?!;:，,]+(?=[。？！；：、.?!;:，,])", "", sentence
    )
    sentence = sentence.replace("！", "。").replace("!", ".")
    if sentence.endswith(("?", "？")):
        return sentence
    else:
        return sentence.rstrip(".,!;:。，！；：") + ("。" if chinese else ".")


SEGMENT_TOKENS = 64
MAX_TARGET_TOKENS = 512


def split_target(tokenizer: tiktoken.Encoding, text: str) -> list[list[int]]:
    """Prefer sentence and word boundaries without splitting UTF-8 characters."""
    normalized = normalize_sentence(text)
    ids = tokenizer.encode_ordinary(normalized)
    if len(ids) > MAX_TARGET_TOKENS:
        raise ValueError(
            f"GLM-TTS request: input exceeds {MAX_TARGET_TOKENS} target tokens"
        )
    elif len(ids) <= SEGMENT_TOKENS:
        return [ids]
    else:
        pass

    segments = []
    while len(ids) > SEGMENT_TOKENS:
        # note (Haoyang Ping): Leave space for terminal punctuation at a forced word boundary.
        prefix = tokenizer.decode(ids[: SEGMENT_TOKENS - 1], errors="ignore")
        boundaries = [
            match.end()
            for match in re.finditer(r"[。！？!?]|(?<!\d)\.|\.(?!\d)", prefix)
        ]
        if boundaries and boundaries[-1] >= len(prefix) // 2:
            end = boundaries[-1]
        else:
            end = max(prefix.rfind(" "), prefix.rfind("，") + 1, prefix.rfind(", ") + 1)
            if end < len(prefix) // 2:
                end = len(prefix)
            else:
                pass
        part = tokenizer.encode_ordinary(normalize_sentence(normalized[:end]))
        while len(part) > SEGMENT_TOKENS:
            end -= 1
            part = tokenizer.encode_ordinary(normalize_sentence(normalized[:end]))
        segments.append(part)
        normalized = normalized[end:].lstrip()
        ids = tokenizer.encode_ordinary(normalized)
    segments.append(ids)
    return segments


def encode_prompt(
    tokenizer: tiktoken.Encoding,
    transcript: str,
    text: str,
    prompt_tokens: list[int],
) -> list[tuple[list[int], int]]:
    """Retain the space in the first BPE call. Only target tokens set duration."""
    if not prompt_tokens or not all(
        0 <= token < SPEECH_TOKEN_COUNT for token in prompt_tokens
    ):
        raise ValueError("Expected a nonempty GLM-TTS speech prompt in [0, 32768)")
    else:
        pass
    prefix = tokenizer.encode_ordinary(normalize_sentence(transcript) + " ")
    suffix = [BEGIN_OF_AUDIO, *(token + SPEECH_TOKEN_START for token in prompt_tokens)]
    return [
        (prefix + target + suffix, len(target))
        for target in split_target(tokenizer, text)
    ]
