# SPDX-License-Identifier: Apache-2.0
"""Per-character pinyin for Chinese sentences, with polyphones resolved by the G2PW model."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from opencc import OpenCC
from pypinyin import Style, pinyin
from pypinyin.seg.mmseg import seg as phrase_segmenter
from tokenizers import Tokenizer

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.encoders.bert_graph import (
    FastChineseBertTokenizer,
    host_int64_tensor,
)
from sglang_omni.models.gpt_sovits.frontend.g2pw_model import G2PWModel
from sglang_omni.models.gpt_sovits.frontend.symbols import PUNCTUATION

POLYPHONIC_CHARACTERS_FILE = "POLYPHONIC_CHARS.txt"
MONOPHONIC_CHARACTERS_FILE = "MONOPHONIC_CHARS.txt"
BOPOMOFO_SYLLABLES_FILE = "bopomofo_to_pinyin_wo_tune_dict.json"
# note (XXXXRT666): characters left to the dictionaries and tone sandhi rather than to the model.
NON_POLYPHONIC_CHARACTERS = frozenset("一不和咋嗲剖差攢倒難奔勁拗肖瘙誒泊听噢")
NON_MONOPHONIC_CHARACTERS = frozenset("似攢")
# note (XXXXRT666): the padded token budget allows four full contexts or more short contexts in one frontend forward.
MAX_PADDED_CONTEXTS = 4


def context_batches(lengths: list[int], max_context_tokens: int) -> Iterator[list[int]]:
    """Keep input order when the batch fits, otherwise group similar lengths to limit padding."""
    token_budget = MAX_PADDED_CONTEXTS * max_context_tokens
    indices = list(range(len(lengths)))
    if len(indices) * max(lengths) <= token_budget:
        yield indices
    else:
        indices.sort(key=lengths.__getitem__, reverse=True)
        start = 0
        while start < len(indices):
            stop = start + token_budget // lengths[indices[start]]
            yield indices[start:stop]
            start = stop


@dataclass(kw_only=True)
class PolyphoneQuery:
    sentence_index: int
    character_index: int
    context: str


def read_character_table(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    return [
        (character, bopomofo)
        for character, bopomofo in (line.split("\t") for line in lines)
    ]


def bopomofo_to_pinyin(bopomofo: str, bopomofo_syllables: dict[str, str]) -> str | None:
    tone = bopomofo[-1]
    assert tone in "12345", bopomofo
    syllable = bopomofo_syllables.get(bopomofo[:-1])
    return syllable + tone if syllable else None


@lru_cache(maxsize=65536)
def phrase_tone3_pinyins(phrase: str) -> tuple[str, ...]:
    """Cached tone-3 pinyin readings for one pypinyin phrase segment."""
    return tuple(
        readings[0]
        for readings in pinyin(
            phrase,
            style=Style.TONE3,
            neutral_tone_with_five=True,
            errors=list,
        )
    )


def lookup_dictionary_pinyins(
    sentence: str, character_indices: set[int]
) -> dict[int, str]:
    """Segment sentence with pypinyin mmseg and convert only the phrases covering character_indices."""
    resolved: dict[int, str] = {}
    offset = 0
    for phrase in phrase_segmenter.cut(sentence):
        end = offset + len(phrase)
        if any(offset <= index < end for index in character_indices):
            readings = phrase_tone3_pinyins(phrase)
            for index in character_indices:
                if offset <= index < end:
                    resolved[index] = readings[index - offset]
                else:
                    pass
        else:
            pass
        offset = end
    return resolved


class G2PWPredictor:
    """G2PW model with its tokenizer and character tables, loaded from a checkpoint's g2pw directory."""

    def __init__(
        self,
        *,
        model: G2PWModel,
        tokenizer: Tokenizer,
        simplified_to_traditional: OpenCC,
        polyphonic_characters: frozenset[str],
        monophonic_pinyins: dict[str, str | None],
        character_ids: dict[str, int],
        character_label_masks: torch.Tensor,
        label_pinyins: list[str | None],
        device: torch.device,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.fast_tokenizer: FastChineseBertTokenizer | None = (
            FastChineseBertTokenizer(tokenizer)
            if isinstance(tokenizer, Tokenizer)
            else None
        )
        self.simplified_to_traditional = simplified_to_traditional
        self.polyphonic_characters = polyphonic_characters
        self.monophonic_pinyins = monophonic_pinyins
        self.character_ids = character_ids
        self.character_label_masks = character_label_masks
        self.label_pinyins = label_pinyins
        self.device = device

    @classmethod
    def from_directory(
        cls, directory: Path, *, device: torch.device, dtype: torch.dtype
    ) -> G2PWPredictor:
        model = G2PWModel.from_pretrained(directory, dtype=dtype).to(device).eval()
        model.enable_fast_encoder()
        polyphonic_entries = read_character_table(
            directory / POLYPHONIC_CHARACTERS_FILE
        )
        monophonic_entries = read_character_table(
            directory / MONOPHONIC_CHARACTERS_FILE
        )
        bopomofo_syllables: dict[str, str] = json.loads(
            (directory / BOPOMOFO_SYLLABLES_FILE).read_text(encoding="utf-8")
        )
        labels = sorted({bopomofo for _, bopomofo in polyphonic_entries})
        label_ids = {label: label_id for label_id, label in enumerate(labels)}
        characters = sorted({character for character, _ in polyphonic_entries})
        character_ids = {
            character: character_id for character_id, character in enumerate(characters)
        }
        assert (len(characters), len(labels)) == (
            model.config.num_characters,
            model.config.num_pronunciation_labels,
        )
        character_label_masks = torch.zeros(
            (len(characters), len(labels)), dtype=torch.bool
        )
        for character, bopomofo in polyphonic_entries:
            character_label_masks[character_ids[character], label_ids[bopomofo]] = True

        return cls(
            model=model,
            tokenizer=Tokenizer.from_file(str(directory / "tokenizer.json")),
            simplified_to_traditional=OpenCC("s2tw"),
            polyphonic_characters=frozenset(characters) - NON_POLYPHONIC_CHARACTERS,
            monophonic_pinyins={
                character: bopomofo_to_pinyin(bopomofo, bopomofo_syllables)
                for character, bopomofo in monophonic_entries
                if character not in NON_MONOPHONIC_CHARACTERS
            },
            character_ids=character_ids,
            character_label_masks=character_label_masks.to(device),
            label_pinyins=[
                bopomofo_to_pinyin(label, bopomofo_syllables) for label in labels
            ],
            device=device,
        )

    def predict(self, sentences: list[str]) -> list[list[str | None]]:
        """Returns each character's pinyin with tone number; None where a label has no pinyin."""
        unique_sentences = list(dict.fromkeys(sentences))
        if len(unique_sentences) > 1 and all(
            "\n" not in sentence for sentence in unique_sentences
        ):
            converted_list = self.simplified_to_traditional.convert(
                "\n".join(unique_sentences)
            ).split("\n")
            traditional_by_sentence = dict(
                zip(unique_sentences, converted_list, strict=True)
            )
        else:
            traditional_by_sentence = {
                sentence: self.simplified_to_traditional.convert(sentence)
                for sentence in unique_sentences
            }

        results: list[list[str | None]] = []
        queries: list[PolyphoneQuery] = []
        dictionary_pinyins: dict[str, dict[int, str]] = {}
        for sentence_index, sentence in enumerate(sentences):
            traditional_sentence = traditional_by_sentence[sentence]
            assert len(traditional_sentence) == len(sentence), sentence
            sentence_pinyins: list[str | None] = []
            unresolved_indices: list[int] = []
            for character_index, character in enumerate(traditional_sentence):
                if character in self.polyphonic_characters:
                    queries.append(
                        PolyphoneQuery(
                            sentence_index=sentence_index,
                            character_index=character_index,
                            context=traditional_sentence,
                        )
                    )
                    sentence_pinyins.append(None)
                elif character in self.monophonic_pinyins:
                    sentence_pinyins.append(self.monophonic_pinyins[character])
                elif character in PUNCTUATION:
                    sentence_pinyins.append(character)
                else:
                    unresolved_indices.append(character_index)
                    sentence_pinyins.append(None)
            if unresolved_indices:
                # note (XXXXRT666): the dictionary needs phrase context only for characters missing from both tables.
                if sentence not in dictionary_pinyins:
                    dictionary_pinyins[sentence] = lookup_dictionary_pinyins(
                        sentence, set(unresolved_indices)
                    )
                else:
                    pass
                resolved = dictionary_pinyins[sentence]
                for character_index in unresolved_indices:
                    sentence_pinyins[character_index] = resolved[character_index]
            else:
                pass
            results.append(sentence_pinyins)

        if queries:
            for query, label_id in zip(queries, self.predict_labels(queries)):
                label_pinyin = self.label_pinyins[label_id]
                results[query.sentence_index][query.character_index] = label_pinyin
        else:
            pass
        return results

    def predict_labels(self, queries: list[PolyphoneQuery]) -> list[int]:
        """Encode each distinct context once and restore the query order after batching."""
        contexts = list(dict.fromkeys(query.context for query in queries))
        max_context_tokens = self.model.config.max_position_embeddings
        queries_by_context: dict[str, list[tuple[int, int]]] = {}
        for query_index, query in enumerate(queries):
            queries_by_context.setdefault(query.context, []).append(
                (query_index, query.character_index)
            )

        labels = [0] * len(queries)
        if self.model.fast_encoder is not None:
            if self.fast_tokenizer is not None:
                token_rows, is_direct = self.fast_tokenizer.encode_ids_batch(contexts)
            else:
                token_rows = [
                    self.tokenizer.encode(context).ids for context in contexts
                ]
                is_direct = [False] * len(contexts)
            lengths = [len(row) for row in token_rows]
            if max(lengths) > max_context_tokens:
                raise ValueError(
                    f"Chinese sentence of {max(lengths)} tokens exceeds the G2PW limit of {max_context_tokens}"
                )
            else:
                pass
            with torch.inference_mode(), CUDNN_ATTENTION_OFF:
                flat_hidden_states, row_offsets = self.model.fast_encoder.encode_packed(
                    token_rows
                )
                query_indices: list[int] = []
                flat_positions: list[int] = []
                character_ids: list[int] = []
                for context_index, context in enumerate(contexts):
                    row_offset = row_offsets[context_index]
                    direct = is_direct[context_index]
                    encoding = None if direct else self.tokenizer.encode(context)
                    for query_index, character_index in queries_by_context[context]:
                        if direct:
                            token_position = character_index + 1
                        else:
                            assert encoding is not None
                            resolved_position = encoding.char_to_token(character_index)
                            assert resolved_position is not None, (
                                context,
                                character_index,
                            )
                            token_position = resolved_position
                        query_indices.append(query_index)
                        flat_positions.append(row_offset + token_position)
                        character_ids.append(
                            self.character_ids[context[character_index]]
                        )
                packed_query_inputs = (
                    host_int64_tensor(flat_positions + character_ids)
                    .view(2, -1)
                    .to(self.device, non_blocking=True)
                )
                query_position_tensor, query_character_ids = packed_query_inputs.unbind(
                    0
                )
                label_ids = self.model.classify_hidden_states(
                    flat_hidden_states.index_select(0, query_position_tensor),
                    query_character_ids,
                    self.character_label_masks[query_character_ids],
                )
            for index, label in zip(query_indices, label_ids.tolist(), strict=True):
                labels[index] = label
            return labels
        else:
            pass

        if isinstance(self.tokenizer, Tokenizer):
            encodings = self.tokenizer.encode_batch(contexts)
        else:
            encodings = [self.tokenizer.encode(context) for context in contexts]
        lengths = [len(encoding.ids) for encoding in encodings]
        if max(lengths) > max_context_tokens:
            raise ValueError(
                f"Chinese sentence of {max(lengths)} tokens exceeds the G2PW limit of {max_context_tokens}"
            )
        else:
            pass

        for indices in context_batches(lengths, max_context_tokens):
            width = max(lengths[index] for index in indices)
            input_ids = torch.zeros((len(indices), width), dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            query_indices = []
            text_indices = []
            token_positions = []
            character_ids = []
            for row, index in enumerate(indices):
                context = contexts[index]
                encoding = encodings[index]
                input_ids[row, : lengths[index]] = torch.tensor(encoding.ids)
                attention_mask[row, : lengths[index]] = True
                for query_index, character_index in queries_by_context[context]:
                    token_position = encoding.char_to_token(character_index)
                    assert token_position is not None, (context, character_index)
                    query_indices.append(query_index)
                    text_indices.append(row)
                    token_positions.append(token_position)
                    character_ids.append(self.character_ids[context[character_index]])
            query_character_ids = torch.tensor(character_ids, device=self.device)
            with torch.inference_mode(), CUDNN_ATTENTION_OFF:
                label_ids = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                    text_indices=torch.tensor(text_indices, device=self.device),
                    query_token_positions=torch.tensor(
                        token_positions, device=self.device
                    ),
                    query_character_ids=query_character_ids,
                    candidate_label_masks=self.character_label_masks[
                        query_character_ids
                    ],
                )
            for index, label in zip(query_indices, label_ids.tolist(), strict=True):
                labels[index] = label
        return labels
