# SPDX-License-Identifier: Apache-2.0
"""Chinese text to phones: normalization, segmentation, G2PW pinyin, tone sandhi and erhua."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import jieba_fast
import numpy as np
from jieba_fast.posseg import (
    POSTokenizer,
    char_state_tab_P,
    emit_P,
    re_eng,
    re_han_detail,
    re_han_internal,
    re_num,
    re_skip_detail,
    re_skip_internal,
    start_P,
    trans_P,
)
from jieba_fast.posseg.viterbi import MIN_FLOAT, MIN_INF
from opencc import OpenCC
from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials

from sglang_omni.models.gpt_sovits.frontend.chinese_normalization import (
    normalize_chinese_sentences,
)
from sglang_omni.models.gpt_sovits.frontend.g2pw import G2PWPredictor
from sglang_omni.models.gpt_sovits.frontend.symbols import (
    CONSECUTIVE_PUNCTUATION_PATTERN,
    PUNCTUATION,
    PUNCTUATION_CLASS,
)
from sglang_omni.models.gpt_sovits.frontend.tone_sandhi import (
    TaggedWord,
    ToneSandhi,
    merge_for_tone_sandhi,
)

PINYIN_TO_PHONES_FILE = "chinese_pinyin_to_phones.json"
POLYPHONIC_WORDS_FILE = "chinese_polyphonic_words.json"

PUNCTUATION_REPLACEMENTS = {
    "：": ",",
    "；": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "·": ",",
    "、": ",",
    "...": "…",
    "$": ".",
    "~": "…",
    "～": "…",
}
PUNCTUATION_REPLACEMENT_PATTERN = re.compile(
    "|".join(re.escape(mark) for mark in PUNCTUATION_REPLACEMENTS)
)
NON_CHINESE_PATTERN = re.compile(rf"[^\u4e00-\u9fa5{PUNCTUATION_CLASS}]+")
SENTENCE_SPLIT_PATTERN = re.compile(rf"(?<=[{PUNCTUATION_CLASS}])")

MUST_ERHUA_WORDS = frozenset(
    "小院儿 胡同儿 范儿 老汉儿 撒欢儿 寻老礼儿 妥妥儿 媳妇儿".split()
)
NOT_ERHUA_WORDS = frozenset(
    (
        "虐儿 为儿 护儿 瞒儿 救儿 替儿 有儿 一儿 我儿 俺儿 妻儿 拐儿 聋儿 乞儿 患儿 "
        "幼儿 孤儿 婴儿 婴幼儿 连体儿 脑瘫儿 流浪儿 体弱儿 混血儿 蜜雪儿 舫儿 祖儿 美儿 "
        "应采儿 可儿 侄儿 孙儿 侄孙儿 女儿 男儿 红孩儿 花儿 虫儿 马儿 鸟儿 猪儿 猫儿 "
        "狗儿 少儿"
    ).split()
)
NO_ERHUA_PARTS_OF_SPEECH = frozenset({"a", "j", "nr"})
# note (XXXXRT666): final spellings after an initial (uei -> ui) and zero-initial syllable spellings (i -> yi).
ABBREVIATED_FINALS = {"uei": "ui", "iou": "iu", "uen": "un"}
ZERO_INITIAL_SYLLABLES = {"ing": "ying", "i": "yi", "in": "yin", "u": "wu"}
ZERO_INITIAL_PREFIXES = {"v": "yu", "e": "e", "i": "y", "u": "w"}
HMM_VITERBI_CACHE_LIMIT = 8192


@lru_cache(maxsize=4096)
def cached_initial_for_pinyin(syllable: str) -> str:
    return to_initials(syllable)


@lru_cache(maxsize=4096)
def cached_final_for_pinyin(syllable: str) -> str:
    return to_finals_tone3(syllable, neutral_tone_with_five=True)


class FastChinesePOSTokenizer:
    """Exact jieba_fast POS tagger using a vectorized NumPy HMM Viterbi pass for out-of-vocabulary spans."""

    def __init__(self, word_tokenizer: jieba_fast.Tokenizer) -> None:
        self.word_tokenizer = word_tokenizer
        base_tokenizer = POSTokenizer(word_tokenizer)
        self.word_tag_table: dict[str, str] = base_tokenizer.word_tag_tab
        # note (XXXXRT666): descending state order makes numpy argmax break ties toward the larger state tuple, matching Python max.
        self.states_descending: tuple[tuple[str, str], ...] = tuple(
            sorted(trans_P.keys(), reverse=True)
        )
        state_count = len(self.states_descending)
        state_to_index = {
            state: index for index, state in enumerate(self.states_descending)
        }
        self.all_state_indices = np.arange(state_count, dtype=np.int32)
        self.start_probabilities = np.array(
            [start_P[state] for state in self.states_descending], dtype=np.float64
        )
        self.transition_matrix = np.full(
            (state_count, state_count), MIN_INF, dtype=np.float64
        )
        self.has_outgoing_transitions = np.zeros(state_count, dtype=bool)
        self.transition_mask = np.zeros((state_count, state_count), dtype=bool)
        for source_state, outgoing in trans_P.items():
            source_index = state_to_index[source_state]
            if outgoing:
                self.has_outgoing_transitions[source_index] = True
                for target_state, probability in outgoing.items():
                    target_index = state_to_index[target_state]
                    self.transition_matrix[source_index, target_index] = probability
                    self.transition_mask[source_index, target_index] = True
            else:
                pass
        self.character_state_indices: dict[str, np.ndarray] = {
            character: np.array(
                sorted(state_to_index[state] for state in states), dtype=np.int32
            )
            for character, states in char_state_tab_P.items()
        }
        self.character_emissions: dict[str, dict[int, float]] = {}
        for state, character_probabilities in emit_P.items():
            state_index = state_to_index[state]
            for character, probability in character_probabilities.items():
                entry = self.character_emissions.get(character)
                if entry is None:
                    self.character_emissions[character] = {state_index: probability}
                else:
                    entry[state_index] = probability
        self.emission_vector_cache: dict[str, np.ndarray] = {}
        self.hmm_span_cache: dict[str, tuple[TaggedWord, ...]] = {}

    def emission_vector(self, character: str) -> np.ndarray:
        cached = self.emission_vector_cache.get(character)
        if cached is not None:
            return cached
        else:
            pass
        vector = np.full(len(self.states_descending), MIN_FLOAT, dtype=np.float64)
        sparse = self.character_emissions.get(character)
        if sparse is not None:
            for state_index, probability in sparse.items():
                vector[state_index] = probability
        else:
            pass
        if len(self.emission_vector_cache) < HMM_VITERBI_CACHE_LIMIT:
            self.emission_vector_cache[character] = vector
        else:
            pass
        return vector

    def cut_hmm_block(self, characters: str) -> tuple[TaggedWord, ...]:
        cached = self.hmm_span_cache.get(characters)
        if cached is not None:
            return cached
        else:
            pass
        length = len(characters)
        first_character = characters[0]
        previous_indices = self.character_state_indices.get(
            first_character, self.all_state_indices
        )
        previous_scores = (
            self.start_probabilities[previous_indices]
            + self.emission_vector(first_character)[previous_indices]
        )
        backpointers: list[np.ndarray | None] = [None] * length
        state_sets: list[np.ndarray] = [previous_indices]
        for step in range(1, length):
            character = characters[step]
            outgoing_mask = self.has_outgoing_transitions[previous_indices]
            valid_previous = previous_indices[outgoing_mask]
            valid_scores = previous_scores[outgoing_mask]
            reachable_mask = self.transition_mask[valid_previous].any(axis=0)
            candidate_indices = self.character_state_indices.get(
                character, self.all_state_indices
            )
            observed_indices = candidate_indices[reachable_mask[candidate_indices]]
            if observed_indices.size == 0:
                observed_indices = np.flatnonzero(reachable_mask)
                if observed_indices.size == 0:
                    observed_indices = self.all_state_indices
                else:
                    pass
            else:
                pass
            sub_transitions = self.transition_matrix[
                np.ix_(valid_previous, observed_indices)
            ]
            emission_values = self.emission_vector(character)[observed_indices]
            scores = (valid_scores[:, None] + sub_transitions) + emission_values[
                None, :
            ]
            best_positions = scores.argmax(axis=0)
            previous_scores = scores[best_positions, np.arange(observed_indices.size)]
            backpointers[step] = valid_previous[best_positions]
            previous_indices = observed_indices
            state_sets.append(observed_indices)

        current_position = int(previous_scores.argmax())
        route: list[tuple[str, str]] = [("", "")] * length
        for step in range(length - 1, 0, -1):
            route[step] = self.states_descending[
                int(state_sets[step][current_position])
            ]
            step_backpointers = backpointers[step]
            assert step_backpointers is not None
            previous_state_id = int(step_backpointers[current_position])
            current_position = int(
                np.searchsorted(state_sets[step - 1], previous_state_id)
            )
        route[0] = self.states_descending[int(state_sets[0][current_position])]

        words: list[TaggedWord] = []
        begin = 0
        next_index = 0
        for index, character in enumerate(characters):
            position_tag, part_of_speech = route[index]
            if position_tag == "B":
                begin = index
            elif position_tag == "E":
                words.append(TaggedWord(characters[begin : index + 1], part_of_speech))
                next_index = index + 1
            elif position_tag == "S":
                words.append(TaggedWord(character, part_of_speech))
                next_index = index + 1
            else:
                pass
        if next_index < length:
            words.append(TaggedWord(characters[next_index:], route[next_index][1]))
        else:
            pass
        result = tuple(words)
        if len(self.hmm_span_cache) < HMM_VITERBI_CACHE_LIMIT:
            self.hmm_span_cache[characters] = result
        else:
            pass
        return result

    def cut_detail(self, span: str, output: list[TaggedWord]) -> None:
        for block in re_han_detail.split(span):
            if re_han_detail.match(block):
                output.extend(self.cut_hmm_block(block))
            else:
                for token in re_skip_detail.split(block):
                    if not token:
                        continue
                    elif re_num.match(token):
                        output.append(TaggedWord(token, "m"))
                    elif re_eng.match(token):
                        output.append(TaggedWord(token, "eng"))
                    else:
                        output.append(TaggedWord(token, "x"))

    def cut_dag(self, block: str, output: list[TaggedWord]) -> None:
        route: list[int] = []
        jieba_fast._jieba_fast_functions._get_DAG_and_calc(  # noqa: SLF001  # leading-underscore: jieba_fast C extension
            self.word_tokenizer.FREQ, block, route, float(self.word_tokenizer.total)
        )
        word_tag_table = self.word_tag_table
        word_frequencies = self.word_tokenizer.FREQ
        position = 0
        length = len(block)
        buffer = ""
        while position < length:
            end = route[position] + 1
            token = block[position:end]
            if end - position == 1:
                buffer += token
            else:
                if buffer:
                    if len(buffer) == 1:
                        output.append(
                            TaggedWord(buffer, word_tag_table.get(buffer, "x"))
                        )
                    elif not word_frequencies.get(buffer):
                        self.cut_detail(buffer, output)
                    else:
                        for character in buffer:
                            output.append(
                                TaggedWord(
                                    character, word_tag_table.get(character, "x")
                                )
                            )
                    buffer = ""
                else:
                    pass
                output.append(TaggedWord(token, word_tag_table.get(token, "x")))
            position = end
        if buffer:
            if len(buffer) == 1:
                output.append(TaggedWord(buffer, word_tag_table.get(buffer, "x")))
            elif not word_frequencies.get(buffer):
                self.cut_detail(buffer, output)
            else:
                for character in buffer:
                    output.append(
                        TaggedWord(character, word_tag_table.get(character, "x"))
                    )
        else:
            pass

    def cut_tagged_words(self, sentence: str) -> list[TaggedWord]:
        output: list[TaggedWord] = []
        for block in re_han_internal.split(sentence):
            if re_han_internal.match(block):
                self.cut_dag(block, output)
            else:
                for token in re_skip_internal.split(block):
                    if re_skip_internal.match(token):
                        output.append(TaggedWord(token, "x"))
                    else:
                        for character in token:
                            if re_num.match(character):
                                output.append(TaggedWord(character, "m"))
                            elif re_eng.match(token):
                                output.append(TaggedWord(character, "eng"))
                            else:
                                output.append(TaggedWord(character, "x"))
        return output


def merge_erhua(word: str, part_of_speech: str, finals: list[str]) -> list[str]:
    """Gives a word-final 儿 the tone of the syllable before it."""
    last_index = len(finals) - 1
    if finals and word[last_index] == "儿" and finals[last_index] == "er1":
        finals[last_index] = "er2"
    else:
        pass
    allows_erhua = word in MUST_ERHUA_WORDS or (
        word not in NOT_ERHUA_WORDS and part_of_speech not in NO_ERHUA_PARTS_OF_SPEECH
    )
    if (
        allows_erhua
        and len(finals) == len(word) > 1
        and word[-1] == "儿"
        and finals[-1] in {"er2", "er5"}
        and word[-2:] not in NOT_ERHUA_WORDS
    ):
        finals[-1] = "er" + finals[-2][-1]
    else:
        pass
    return finals


class ChineseGraphemeToPhoneme:
    """Normalizes Chinese text and converts it to phones with per-character phone counts."""

    def __init__(self, *, asset_dir: Path, g2pw: G2PWPredictor) -> None:
        self.g2pw = g2pw
        self.traditional_to_simplified = OpenCC("t2s")
        self.pinyin_to_phones: dict[str, list[str]] = json.loads(
            (asset_dir / PINYIN_TO_PHONES_FILE).read_text(encoding="utf-8")
        )
        self.polyphonic_words: dict[str, list[str]] = json.loads(
            (asset_dir / POLYPHONIC_WORDS_FILE).read_text(encoding="utf-8")
        )
        # note (XXXXRT666): initialize() writes a cache file into the temp dir and logs to stderr.
        word_tokenizer = jieba_fast.Tokenizer()
        word_tokenizer.FREQ, word_tokenizer.total = word_tokenizer.gen_pfdict(
            word_tokenizer.get_dict_file()
        )
        word_tokenizer.initialized = True
        self.part_of_speech_tokenizer = FastChinesePOSTokenizer(word_tokenizer)
        self.tone_sandhi = ToneSandhi(word_tokenizer=word_tokenizer)

    def normalize(self, text: str) -> str:
        """Returns the text read out in Chinese characters plus the phone punctuation marks."""
        normalized_text = ""
        for sentence in normalize_chinese_sentences(
            text, self.traditional_to_simplified
        ):
            sentence = sentence.replace("嗯", "恩").replace("呣", "母")
            sentence = PUNCTUATION_REPLACEMENT_PATTERN.sub(
                lambda match: PUNCTUATION_REPLACEMENTS[match.group()], sentence
            )
            normalized_text += NON_CHINESE_PATTERN.sub("", sentence)
        # note (XXXXRT666): repeated punctuation makes synthesis leak reference audio into the output.
        return CONSECUTIVE_PUNCTUATION_PATTERN.sub(r"\1", normalized_text)

    def to_phones_batch(self, normalized_texts: list[str]) -> list[list[str]]:
        """Predict all contexts together, keeping word boundaries and tone changes local to each context."""
        contexts = [
            (index, segment)
            for index, normalized_text in enumerate(normalized_texts)
            for segment in SENTENCE_SPLIT_PATTERN.split(normalized_text)
            if segment
        ]
        pinyins = self.g2pw.predict([segment for _, segment in contexts])
        results: list[list[str]] = [[] for _ in normalized_texts]
        dictionary_finals: dict[str, list[str]] = {}
        # note (XXXXRT666): reuse tone changes within this batch only when the text and every predicted reading agree.
        segment_phones: dict[tuple[str, tuple[str | None, ...]], list[str]] = {}
        for (index, segment), segment_pinyins in zip(contexts, pinyins, strict=True):
            pronunciation = (segment, tuple(segment_pinyins))
            if pronunciation in segment_phones:
                results[index].extend(segment_phones[pronunciation])
                continue
            else:
                phones: list[str] = []
            initials: list[str] = []
            finals: list[str] = []
            tagged_words = self.part_of_speech_tokenizer.cut_tagged_words(segment)
            word_start = 0
            for word, part_of_speech in merge_for_tone_sandhi(
                tagged_words, dictionary_finals
            ):
                word_end = word_start + len(word)
                if word in self.polyphonic_words:
                    word_pinyins = list(self.polyphonic_words[word])
                else:
                    word_pinyins = [
                        (
                            self.polyphonic_words[character][0]
                            if character in self.polyphonic_words
                            else pinyin
                        )
                        for character, pinyin in zip(
                            word, segment_pinyins[word_start:word_end]
                        )
                    ]
                word_start = word_end
                word_initials: list[str] = []
                word_finals: list[str] = []
                for pinyin in word_pinyins:
                    if pinyin is None:
                        raise ValueError(f"No pinyin for a character of {word!r}")
                    elif pinyin[0].isalpha():
                        word_initials.append(cached_initial_for_pinyin(pinyin))
                        word_finals.append(cached_final_for_pinyin(pinyin))
                    else:
                        word_initials.append(pinyin)
                        word_finals.append(pinyin)
                word_finals = self.tone_sandhi.modified_tone(
                    word, part_of_speech, word_finals
                )
                initials += word_initials
                if word[-1] == "儿":
                    finals += merge_erhua(word, part_of_speech, word_finals)
                else:
                    finals += word_finals

            for initial, final in zip(initials, finals):
                if initial == final and initial in PUNCTUATION:
                    phones.append(initial)
                elif initial == final:
                    raise ValueError(f"Unexpected {initial!r} in {segment!r}")
                else:
                    phones += self.syllable_to_phones(initial, final)
            segment_phones[pronunciation] = phones
            results[index].extend(phones)
        return results

    def syllable_to_phones(self, initial: str, final: str) -> list[str]:
        """Maps a pinyin initial and toned final to the phone initial and toned phone final."""
        tone = final[-1]
        syllable = initial + final[:-1]
        if initial:
            syllable = initial + ABBREVIATED_FINALS.get(final[:-1], final[:-1])
        elif syllable in ZERO_INITIAL_SYLLABLES:
            syllable = ZERO_INITIAL_SYLLABLES[syllable]
        elif syllable[0] in ZERO_INITIAL_PREFIXES:
            syllable = ZERO_INITIAL_PREFIXES[syllable[0]] + syllable[1:]
        else:
            pass
        if tone not in "12345" or syllable not in self.pinyin_to_phones:
            raise ValueError(f"Unsupported pinyin {initial + final!r}")
        else:
            phone_initial, phone_final = self.pinyin_to_phones[syllable]
            return [phone_initial, phone_final + tone]
