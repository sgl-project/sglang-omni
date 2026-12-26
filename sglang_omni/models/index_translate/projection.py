# SPDX-License-Identifier: Apache-2.0
"""Language-specific text normalization and the Echo Hidden2CV projection."""

import difflib
import json
import re
from pathlib import Path
from typing import Literal

import inflect
import torch
from cosyvoice.utils.frontend_utils import (
    contains_chinese,
    remove_bracket,
    replace_blank,
    replace_corner_mark,
    spell_out_number,
)
from pyopenjtalk import OpenJTalk
from safetensors.torch import load_file
from torch import nn
from wetext import Normalizer

from sglang_omni.models.fun_cosyvoice3.utils import CosyVoice3Tokenizer

Span = tuple[int, int]
SPEECH_METADATA = re.compile(
    r"<\|[^|]*\|>|[(\[]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s*[)\]]"
)


def korean_number(match: re.Match[str]) -> str:
    """Read digits with the explicit leading one used by the trained bridge."""
    digits = match[1].replace(",", "").lstrip("0")
    names = "영일이삼사오육칠팔구"
    units = ("", "만", "억", "조")
    if len(digits) > 4 * len(units):
        return "".join(names[int(digit)] for digit in digits)
    else:
        pass
    parts = []
    for index, end in enumerate(range(len(digits), 0, -4)):
        group = digits[max(0, end - 4) : end].zfill(4)
        spoken = "".join(
            names[int(digit)] + unit
            for digit, unit in zip(group, ("천", "백", "십", ""), strict=True)
            if digit != "0"
        )
        if spoken:
            parts.append(spoken + units[index])
        else:
            pass
    return "".join(reversed(parts)) or names[0]


def original_positions(
    normalized: str, original: str, language: Literal["ja", "ko"]
) -> list[int]:
    """The bridge clamps Japanese character spans and interpolates Korean numerals."""
    positions = [0] * (len(normalized) + 1)
    for _, left, right, start, end in difflib.SequenceMatcher(
        a=normalized, b=original, autojunk=False
    ).get_opcodes():
        for index in range(left, right):
            if language == "ja":
                positions[index] = min(start + index - left, end)
            else:
                positions[index] = start + (index - left) * (end - start) // (
                    right - left
                )
    positions[-1] = len(original)
    return positions


def overlapping(source: list[Span], target: Span) -> list[int]:
    left, right = target
    matches = [
        i for i, (start, end) in enumerate(source) if start < right and end > left
    ]
    return matches or [min(range(len(source)), key=lambda i: abs(source[i][0] - left))]


class Hidden2CV(nn.Module):
    def __init__(self, root: Path) -> None:
        super().__init__()
        config = json.loads((root / "bridge/mapper_config.json").read_text())
        weights = load_file(root / "bridge/mapper.safetensors")
        self.languages: list[str] = config["langs"]
        hidden_size = config["d_h"]
        speech_size = weights["e_proj.weight"].shape[0]
        self.lang_emb = nn.Embedding(config["n_lang"], speech_size)
        self.h_norm = nn.LayerNorm(hidden_size)
        self.h_proj = nn.Linear(hidden_size, speech_size)
        self.e_norm = nn.LayerNorm(speech_size)
        self.e_proj = nn.Linear(speech_size, speech_size)
        self.pos = nn.Parameter(torch.empty(1, config["max_len"], speech_size))
        layer = nn.TransformerEncoderLayer(
            speech_size,
            config["n_head"],
            config["d_ff"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config["n_layer"], enable_nested_tensor=False
        )
        self.out = nn.Linear(speech_size, speech_size)
        self.load_state_dict(weights, assign=True)

    def forward(
        self, hidden: torch.Tensor, embeddings: torch.Tensor, language: str
    ) -> torch.Tensor:
        language_id = self.languages.index(language)
        states = self.h_proj(self.h_norm(hidden)) + self.e_proj(self.e_norm(embeddings))
        states = (
            states.unsqueeze(0)
            + self.pos[:, : len(embeddings)]
            + self.lang_emb.weight[language_id]
        )
        return embeddings + self.out(self.encoder(states)[0])


class SpeechProjection:
    def __init__(self, root: Path, device: str) -> None:
        self.mapper = Hidden2CV(root).to(device).eval().requires_grad_(False)
        self.tokenizer = CosyVoice3Tokenizer(
            str(root / "cosyvoice3/CosyVoice-BlankEN")
        ).tokenizer
        self.embedding: torch.Tensor = torch.load(
            root / "cosyvoice3/llm.pt", map_location="cpu", mmap=True, weights_only=True
        )["llm.model.model.embed_tokens.weight"]
        self.number_reader = inflect.engine()
        self.normalizers = {
            language: Normalizer(
                tagger_path=str(directory / "tagger.fst"),
                verbalizer_path=str(directory / "verbalizer.fst"),
                lang=language,
            )
            for language, directory in (
                ("en", root / "wetext_en_tn"),
                ("zh", root / "wetext_repo/zh/tn"),
            )
        }
        dictionary = root / "code/ja_ext/pyopenjtalk/open_jtalk_dic_utf_8-1.11"
        self.japanese = OpenJTalk(dn_mecab=bytes(dictionary))

    def japanese_words(self, original: str) -> tuple[str, list[Span], list[Span]]:
        words = self.japanese.run_frontend(original)
        tiled = "".join(word["string"] for word in words)
        positions = original_positions(tiled, original, "ja")
        sounds: list[str] = []
        spans: list[Span] = []
        readings: list[Span] = []
        offset = cursor = 0
        for word in words:
            end = offset + len(word["string"])
            start, stop = positions[offset], positions[end]
            offset = end
            pronunciation = word["pron"].replace("’", "").replace("'", "")
            if not pronunciation:
                continue
            elif pronunciation in "、。！？":
                if sounds:
                    sounds[-1] += pronunciation
                    spans[-1] = (spans[-1][0], max(spans[-1][1], stop))
                    cursor += len(pronunciation)
                    readings[-1] = (readings[-1][0], cursor - 1)
                else:
                    pass
            else:
                sounds.append(pronunciation)
                spans.append((start, max(start + 1, stop)))
                readings.append((cursor, cursor + len(pronunciation)))
                cursor += len(pronunciation) + 1
        if not sounds:
            raise ValueError("Japanese translation has no pronounceable words")
        else:
            return " ".join(sounds), spans, readings

    def normalize(self, text: str, language: str) -> str:
        if language not in ("en", "es", "zh"):
            return text
        else:
            text = " ".join(SPEECH_METADATA.sub(" ", text).split())
        chinese = language != "en" and contains_chinese(text)
        if re.search(r"\d", text):
            normalizer = self.normalizers["zh" if chinese else "en"]
            # Some telephone numbers have no accepting path in the FST.
            tagged = normalizer.tag(text)
            if tagged:
                text = normalizer.verbalize(tagged)
            else:
                pass
        else:
            pass
        if chinese:
            text = replace_corner_mark(replace_blank(text.replace("\n", "").strip()))
            text = remove_bracket(text.replace(".", "。").replace(" - ", "，"))
            return re.sub(r"(?<![，,、])[，,、]+$", "。", text)
        else:
            return spell_out_number(" ".join(text.split()), self.number_reader)

    @torch.inference_mode()
    def project(
        self, text: str, language: str, hidden: torch.Tensor, spans: list[Span]
    ) -> torch.Tensor:
        if language == "ja":
            spoken, words, readings = self.japanese_words(text)
        elif language == "ko":
            spoken = re.sub(r"(\d[\d,]*)\s*", korean_number, text)
        else:
            spoken = text
        encoded = self.tokenizer(
            spoken, add_special_tokens=False, return_offsets_mapping=True
        )
        target_spans = encoded.offset_mapping
        if not target_spans or len(target_spans) > self.mapper.pos.shape[1]:
            raise ValueError(
                "Dubbing requires a nonempty translation within the projection limit"
            )
        elif language == "ja":
            mapped = []
            for span in target_spans:
                matches = overlapping(readings, span)
                mapped.append((words[matches[0]][0], words[matches[-1]][1]))
            target_spans = mapped
        elif language == "ko" and text != spoken:
            positions = original_positions(spoken, text, "ko")
            target_spans = [
                (positions[start], positions[end]) for start, end in target_spans
            ]
        else:
            pass
        pooling = torch.zeros((len(target_spans), len(spans)))
        for index, span in enumerate(target_spans):
            matches = overlapping(spans, span)
            pooling[index, matches] = 1.0 / len(matches)
        aligned = pooling.to(hidden.device) @ hidden.float()
        embeddings = self.embedding[encoded.input_ids].to(hidden.device)
        return self.mapper(aligned, embeddings.float(), language).cpu()
