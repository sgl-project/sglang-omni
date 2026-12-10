# SPDX-License-Identifier: Apache-2.0
"""Request preprocessing for Cohere ASR v2: language hints and decoder prompt ids."""

from __future__ import annotations

from typing import Literal

from transformers import PreTrainedTokenizerBase

TranscriptMode = Literal["verbatim", "clean"]

# Copied from prompt_slots in the checkpoint's processor_config.json.
SUPPORTED_LANGUAGES = frozenset(
    ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
)
AUTO_LANGUAGE_TOKEN = "<|unklang|>"
PROMPT_PREFIX_TOKENS = ("▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>")


def resolve_language(language: str | None) -> str | None:
    """Return the prompt language code, or None to let the model detect it."""
    if language is None:
        return None
    else:
        pass
    code = language.strip().casefold().replace("_", "-").split("-")[0]
    if code == "cn":
        code = "zh"
    else:
        pass
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language!r}. Use one of "
            f"{', '.join(sorted(SUPPORTED_LANGUAGES))}, or omit it to detect the language."
        )
    else:
        pass
    return code


def build_decoder_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    language: str | None,
    transcript_mode: TranscriptMode,
) -> list[int]:
    """Token ids the decoder starts from, ending with the language token."""
    language_token = AUTO_LANGUAGE_TOKEN if language is None else f"<|{language}|>"
    prompt_tokens = [*PROMPT_PREFIX_TOKENS, f"<|{transcript_mode}|>", language_token]
    prompt_ids = tokenizer.convert_tokens_to_ids(prompt_tokens)
    assert tokenizer.unk_token_id not in prompt_ids, (prompt_tokens, prompt_ids)
    return prompt_ids
