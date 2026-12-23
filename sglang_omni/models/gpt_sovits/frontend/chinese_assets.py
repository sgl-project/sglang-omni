# SPDX-License-Identifier: Apache-2.0
"""Converts the Chinese frontend data into checkpoint assets: the G2PW model and pronunciation tables."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import BertConfig

from sglang_omni.models.gpt_sovits.frontend.chinese import (
    PINYIN_TO_PHONES_FILE,
    POLYPHONIC_WORDS_FILE,
)
from sglang_omni.models.gpt_sovits.frontend.g2pw import (
    BOPOMOFO_SYLLABLES_FILE,
    MONOPHONIC_CHARACTERS_FILE,
    POLYPHONIC_CHARACTERS_FILE,
)
from sglang_omni.models.gpt_sovits.frontend.g2pw_model import G2PWModel

G2PW_TABLE_FILES = (
    POLYPHONIC_CHARACTERS_FILE,
    MONOPHONIC_CHARACTERS_FILE,
    BOPOMOFO_SYLLABLES_FILE,
)


def export_chinese_assets(
    gpt_sovits_directory: Path, g2pw_directory: Path, output_directory: Path
) -> None:
    """Writes output_directory/g2pw and the Chinese tables under output_directory/frontend.

    gpt_sovits_directory is the GPT_SoVITS source directory holding text/; g2pw_directory holds the PyTorch G2PW checkpoint with its tokenizer and character tables.
    """
    g2pw_output_directory = output_directory / "g2pw"
    frontend_output_directory = output_directory / "frontend"
    g2pw_output_directory.mkdir(parents=True, exist_ok=True)
    frontend_output_directory.mkdir(parents=True, exist_ok=True)

    weights: dict[str, torch.Tensor] = torch.load(
        g2pw_directory / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    save_file(
        {name: tensor.contiguous() for name, tensor in weights.items()},
        g2pw_output_directory / "model.safetensors",
    )
    config = BertConfig.from_json_file(g2pw_directory / "config.json")
    config.architectures = [G2PWModel.__name__]
    config.num_pronunciation_labels = weights["classifier.weight"].shape[0]
    config.num_characters = weights["char_descriptor.weight"].shape[0]
    config.num_part_of_speech_tags = weights["pos_classifier.weight"].shape[0]
    config.save_pretrained(g2pw_output_directory)

    for file_name in ("tokenizer.json", *G2PW_TABLE_FILES):
        shutil.copyfile(g2pw_directory / file_name, g2pw_output_directory / file_name)

    text_directory = gpt_sovits_directory / "text"
    pinyin_lines = (text_directory / "opencpop-strict.txt").read_text(encoding="utf-8")
    pinyin_to_phones = {
        pinyin: phones.split(" ")
        for pinyin, phones in (
            line.strip().split("\t") for line in pinyin_lines.splitlines()
        )
    }
    (frontend_output_directory / PINYIN_TO_PHONES_FILE).write_text(
        json.dumps(pinyin_to_phones, ensure_ascii=False), encoding="utf-8"
    )

    polyphonic_words: dict[str, list[str]] = {}
    for file_name in ("polyphonic.rep", "polyphonic-fix.rep"):
        dictionary_text = (text_directory / "g2pw" / file_name).read_text(
            encoding="utf-8"
        )
        for line in dictionary_text.splitlines():
            word, pinyins_literal = line.split(":")
            pinyins: object = ast.literal_eval(pinyins_literal.strip())
            if (
                isinstance(pinyins, list)
                and all(isinstance(pinyin, str) for pinyin in pinyins)
                and len(pinyins) == len(word.strip())
            ):
                polyphonic_words[word.strip()] = pinyins
            else:
                raise ValueError(
                    f"{file_name}: {line!r} is not one pinyin per character"
                )
    (frontend_output_directory / POLYPHONIC_WORDS_FILE).write_text(
        json.dumps(polyphonic_words, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
