# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2013 Matthew Honnibal (averaged perceptron part-of-speech tagger).
# Copyright (c) 2016 Grant Jenks (word segmentation).
# Copyright (c) 2019 Kyubyong Park and Jongseok Kim (grapheme-to-phoneme network).
"""Statistical English models: part-of-speech tagger, word segmenter and out-of-vocabulary phoneme predictor."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

TAGGER_START_CONTEXT = ("-START-", "-START2-")
TAGGER_END_CONTEXT = ("-END-", "-END2-")

# note (XXXXRT666): total word count of the corpus the unigram and bigram counts come from.
WORD_CORPUS_SIZE = 1024908267229.0
# note (XXXXRT666): an unknown word of n letters gets this count over the corpus size times 10 to the n.
UNKNOWN_WORD_COUNT = 10.0
MAX_SEGMENT_CHARACTERS = 24
SEGMENTATION_CHUNK_CHARACTERS = 250
SEGMENTATION_CARRIED_WORDS = 5
SEGMENTABLE_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")
SENTENCE_START_WORD = "<s>"

GRAPHEMES = ("<pad>", "<unk>", "</s>", *"abcdefghijklmnopqrstuvwxyz")
GRAPHEME_TO_ID = {grapheme: index for index, grapheme in enumerate(GRAPHEMES)}
PHONEMES = (
    "<pad>", "<unk>", "<s>", "</s>",
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
    "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2",
    "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0",
    "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
    "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2", "V",
    "W", "Y", "Z", "ZH",
)  # fmt: skip
PREDICTOR_HIDDEN_SIZE = 256
MAX_PREDICTED_PHONEMES = 20


def normalize_tagger_word(word: str) -> str:
    if "-" in word and word[0] != "-":
        return "!HYPHEN"
    elif word.isdigit() and len(word) == 4:
        return "!YEAR"
    elif word[:1].isdigit():
        return "!DIGITS"
    else:
        return word.lower()


class PerceptronPartOfSpeechTagger:
    """Greedy averaged-perceptron tagger producing Penn Treebank tags."""

    def __init__(self, model_path: Path) -> None:
        model = json.loads(model_path.read_text(encoding="utf-8"))
        self.feature_weights: dict[str, dict[str, float]] = model["feature_weights"]
        self.tag_dictionary: dict[str, str] = model["tag_dictionary"]
        self.tags: list[str] = model["tags"]

    def tag(self, words: list[str]) -> list[str]:
        context = [
            *TAGGER_START_CONTEXT,
            *(normalize_tagger_word(word) for word in words),
            *TAGGER_END_CONTEXT,
        ]
        previous_tag, second_previous_tag = TAGGER_START_CONTEXT
        tags: list[str] = []
        for index, word in enumerate(words):
            tag = self.tag_dictionary.get(word)
            if tag is None:
                position = index + len(TAGGER_START_CONTEXT)
                features = (
                    "bias",
                    f"i suffix {word[-3:]}",
                    f"i pref1 {word[:1]}",
                    f"i-1 tag {previous_tag}",
                    f"i-2 tag {second_previous_tag}",
                    f"i tag+i-2 tag {previous_tag} {second_previous_tag}",
                    f"i word {context[position]}",
                    f"i-1 tag+i word {previous_tag} {context[position]}",
                    f"i-1 word {context[position - 1]}",
                    f"i-1 suffix {context[position - 1][-3:]}",
                    f"i-2 word {context[position - 2]}",
                    f"i+1 word {context[position + 1]}",
                    f"i+1 suffix {context[position + 1][-3:]}",
                    f"i+2 word {context[position + 2]}",
                )
                scores: dict[str, float] = {}
                for feature in features:
                    for candidate, weight in self.feature_weights.get(
                        feature, {}
                    ).items():
                        scores[candidate] = scores.get(candidate, 0.0) + weight
                tag = max(
                    self.tags,
                    key=lambda candidate: (scores.get(candidate, 0.0), candidate),
                )
            else:
                pass
            tags.append(tag)
            second_previous_tag, previous_tag = previous_tag, tag
        return tags


def read_word_counts(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as count_file:
        return {
            word: float(count)
            for word, count in (line.split("\t") for line in count_file)
        }


class WordSegmenter:
    """Splits run-together English words by unigram and bigram likelihood."""

    def __init__(self, *, unigram_path: Path, bigram_path: Path) -> None:
        self.unigram_counts = read_word_counts(unigram_path)
        self.bigram_counts = read_word_counts(bigram_path)

    def unigram_probability(self, word: str) -> float:
        count = self.unigram_counts.get(word)
        if count is None:
            return UNKNOWN_WORD_COUNT / (WORD_CORPUS_SIZE * 10 ** len(word))
        else:
            return count / WORD_CORPUS_SIZE

    def conditional_probability(self, word: str, previous_word: str) -> float:
        bigram_count = self.bigram_counts.get(f"{previous_word} {word}")
        if bigram_count is not None and previous_word in self.unigram_counts:
            return (
                bigram_count
                / WORD_CORPUS_SIZE
                / self.unigram_probability(previous_word)
            )
        else:
            return self.unigram_probability(word)

    def segment(self, text: str) -> list[str]:
        """Most likely word sequence for the letters and digits of text."""
        best_segmentations: dict[tuple[str, str], tuple[float, list[str]]] = {}

        def search(remaining_text: str, previous_word: str) -> tuple[float, list[str]]:
            if remaining_text == "":
                return 0.0, []
            else:
                pass
            candidates: list[tuple[float, list[str]]] = []
            for length in range(
                1, min(len(remaining_text), MAX_SEGMENT_CHARACTERS) + 1
            ):
                prefix, suffix = remaining_text[:length], remaining_text[length:]
                prefix_score = math.log10(
                    self.conditional_probability(prefix, previous_word)
                )
                if (suffix, prefix) not in best_segmentations:
                    best_segmentations[(suffix, prefix)] = search(suffix, prefix)
                else:
                    pass
                suffix_score, suffix_words = best_segmentations[(suffix, prefix)]
                candidates.append(
                    (prefix_score + suffix_score, [prefix, *suffix_words])
                )
            return max(candidates)

        cleaned_text = "".join(
            character
            for character in text.lower()
            if character in SEGMENTABLE_CHARACTERS
        )
        words: list[str] = []
        carried_text = ""
        for offset in range(0, len(cleaned_text), SEGMENTATION_CHUNK_CHARACTERS):
            chunk = cleaned_text[offset : offset + SEGMENTATION_CHUNK_CHARACTERS]
            _, chunk_words = search(carried_text + chunk, SENTENCE_START_WORD)
            carried_text = "".join(chunk_words[-SEGMENTATION_CARRIED_WORDS:])
            words.extend(chunk_words[:-SEGMENTATION_CARRIED_WORDS])
        _, carried_words = search(carried_text, SENTENCE_START_WORD)
        return [*words, *carried_words]


class OutOfVocabularyPredictor(nn.Module):
    """GRU encoder-decoder that spells an unknown lowercase word as ARPAbet phonemes."""

    def __init__(self) -> None:
        super().__init__()
        self.grapheme_embedding = nn.Embedding(len(GRAPHEMES), PREDICTOR_HIDDEN_SIZE)
        self.encoder = nn.GRU(
            PREDICTOR_HIDDEN_SIZE, PREDICTOR_HIDDEN_SIZE, batch_first=True
        )
        self.phoneme_embedding = nn.Embedding(len(PHONEMES), PREDICTOR_HIDDEN_SIZE)
        self.decoder = nn.GRUCell(PREDICTOR_HIDDEN_SIZE, PREDICTOR_HIDDEN_SIZE)
        self.classifier = nn.Linear(PREDICTOR_HIDDEN_SIZE, len(PHONEMES))

    @torch.inference_mode()
    def predict(self, word: str) -> list[str]:
        grapheme_ids = [
            GRAPHEME_TO_ID.get(character, GRAPHEME_TO_ID["<unk>"]) for character in word
        ]
        grapheme_ids.append(GRAPHEME_TO_ID["</s>"])
        _, final_hidden_states = self.encoder(
            self.grapheme_embedding(torch.tensor([grapheme_ids]))
        )
        hidden_state = final_hidden_states[0]
        phoneme_id = PHONEMES.index("<s>")
        phonemes: list[str] = []
        for _ in range(MAX_PREDICTED_PHONEMES):
            hidden_state = self.decoder(
                self.phoneme_embedding(torch.tensor([phoneme_id])), hidden_state
            )
            phoneme_id = int(self.classifier(hidden_state).argmax())
            if PHONEMES[phoneme_id] == "</s>":
                break
            else:
                phonemes.append(PHONEMES[phoneme_id])
        return phonemes
