# SPDX-License-Identifier: Apache-2.0
"""Writes the dictionaries of jieba_fast, pypinyin and OpenCC as the text files gpt_sovits_server reads."""

from __future__ import annotations

import argparse
import ast
import json
import struct
from collections.abc import Iterable
from pathlib import Path

OCD2_HEADER = b"OPENCC_MARISA_0.2.5"
MARISA_HEADER = b"We love Marisa.\x00"
# note (XXXXRT666): the log probability jieba gives a character its models have not seen in a state.
UNSEEN_LOG_PROBABILITY = -3.14e100
WORD_POSITIONS = "BEMS"
# note (XXXXRT666): a state of jieba's tagger, a position in a word and the word's part of speech.
TagState = tuple[str, str]


def read_literal(path: Path, name: str) -> ast.expr:
    """Returns the expression a Python source file assigns to name, without running the file."""
    for statement in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            return statement.value
        else:
            pass
    raise ValueError(f"{path} assigns no {name}")


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_words(jieba_directory: Path, output: Path) -> None:
    """Writes the summed frequency of all entries, then word, frequency and tag by code point."""
    entries: dict[str, tuple[int, str]] = {}
    total_frequency = 0
    dictionary = (jieba_directory / "dict.txt").read_text(encoding="utf-8")
    for line in dictionary.splitlines():
        word, frequency, part_of_speech = line.strip().split(" ")
        entries[word] = (int(frequency), part_of_speech)
        total_frequency += int(frequency)
    write_lines(
        output,
        [
            f"{total_frequency}",
            *(
                f"{word} {frequency} {part_of_speech}"
                for word, (frequency, part_of_speech) in sorted(entries.items())
            ),
        ],
    )


def write_word_model(model_directory: Path, output: Path) -> None:
    """Writes start, transition and per-character emission log probabilities, each in BEMS order."""
    starts: dict[str, float] = ast.literal_eval(
        read_literal(model_directory / "prob_start.py", "P")
    )
    transitions: dict[str, dict[str, float]] = ast.literal_eval(
        read_literal(model_directory / "prob_trans.py", "P")
    )
    emissions: dict[str, dict[str, float]] = ast.literal_eval(
        read_literal(model_directory / "prob_emit.py", "P")
    )
    rows = [
        [starts[position] for position in WORD_POSITIONS],
        *(
            [
                transitions[source].get(target, UNSEEN_LOG_PROBABILITY)
                for target in WORD_POSITIONS
            ]
            for source in WORD_POSITIONS
        ),
    ]
    lines = [" ".join(map(repr, row)) for row in rows]
    for character in sorted(set().union(*emissions.values())):
        probabilities = " ".join(
            repr(emissions[position].get(character, UNSEEN_LOG_PROBABILITY))
            for position in WORD_POSITIONS
        )
        lines.append(f"{character} {probabilities}")
    write_lines(output, lines)


def write_tag_model(model_directory: Path, output: Path) -> None:
    """Writes the states, largest first, then what each character emits.

    A state is its word position, tag, start log probability and the states before it. A
    character has the states jieba lists for it, then the other states that emit it.
    """
    starts: dict[TagState, float] = ast.literal_eval(
        read_literal(model_directory / "prob_start.py", "P")
    )
    transitions: dict[TagState, dict[TagState, float]] = ast.literal_eval(
        read_literal(model_directory / "prob_trans.py", "P")
    )
    emissions: dict[TagState, dict[str, float]] = ast.literal_eval(
        read_literal(model_directory / "prob_emit.py", "P")
    )
    listed_states: dict[str, tuple[TagState, ...]] = ast.literal_eval(
        read_literal(model_directory / "char_state_tab.py", "P")
    )
    states = sorted(transitions, reverse=True)
    state_indices = {state: index for index, state in enumerate(states)}

    lines = [f"{len(states)}"]
    for state in states:
        sources = [
            f"{state_indices[source]} {transitions[source][state]!r}"
            for source in states
            if state in transitions[source]
        ]
        position, part_of_speech = state
        lines.append(
            " ".join(
                [position, part_of_speech, repr(starts[state]), f"{len(sources)}"]
                + sources
            )
        )

    emissions_by_character: dict[str, dict[int, float]] = {
        character: {} for character in listed_states
    }
    for state, probabilities in emissions.items():
        for character, probability in probabilities.items():
            emissions_by_character.setdefault(character, {})[
                state_indices[state]
            ] = probability
    for character, probabilities in sorted(emissions_by_character.items()):
        listed = sorted(
            state_indices[state] for state in listed_states.get(character, ())
        )
        others = sorted(set(probabilities) - set(listed))
        lines.append(
            " ".join(
                [character, f"{len(listed)}", f"{len(others)}"]
                + [
                    f"{state} {probabilities.get(state, UNSEEN_LOG_PROBABILITY)!r}"
                    for state in listed + others
                ]
            )
        )
    write_lines(output, lines)


def numbered_syllable(toned_syllable: str, tone_marks: dict[str, str]) -> str:
    """Moves a syllable's tone mark to a digit at its end, 5 for the neutral tone."""
    syllable = toned_syllable
    # note (XXXXRT666): longer marks first, since some are a letter and a combining accent.
    for mark in sorted(tone_marks, key=len, reverse=True):
        syllable = syllable.replace(mark, tone_marks[mark])
    tones = [character for character in syllable if character.isdigit()]
    letters = "".join(character for character in syllable if not character.isdigit())
    if len(tones) > 1:
        raise ValueError(f"{toned_syllable} has {len(tones)} tones")
    else:
        return letters + (tones[0] if tones else "5")


def write_pinyin(pypinyin_directory: Path, output_directory: Path) -> None:
    """Writes the first reading of every character and of every phrase's characters."""
    tone_marks: dict[str, str] = ast.literal_eval(
        read_literal(pypinyin_directory / "phonetic_symbol.py", "phonetic_symbol")
    )
    characters: dict[str, str] = json.loads(
        (pypinyin_directory / "pinyin_dict.json").read_text(encoding="utf-8")
    )
    phrases: dict[str, list[list[str]]] = json.loads(
        (pypinyin_directory / "phrases_dict.json").read_text(encoding="utf-8")
    )
    write_lines(
        output_directory / "pinyin_characters.txt",
        (
            f"{character} {numbered_syllable(readings.split(',')[0], tone_marks)}"
            for character, readings in sorted(
                (chr(int(code_point)), readings)
                for code_point, readings in characters.items()
            )
        ),
    )
    lines = []
    for phrase, readings in sorted(phrases.items()):
        if len(phrase) != len(readings):
            raise ValueError(f"{phrase} has {len(readings)} readings")
        else:
            lines.append(
                " ".join(
                    [phrase]
                    + [
                        numbered_syllable(character_readings[0], tone_marks)
                        for character_readings in readings
                    ]
                )
            )
    write_lines(output_directory / "pinyin_phrases.txt", lines)


class BinaryReader:
    """Reads the little-endian fields of an OpenCC dictionary file in order."""

    def __init__(self, contents: bytes) -> None:
        self.contents = contents
        self.offset = 0

    def take(self, size: int) -> bytes:
        taken = self.contents[self.offset : self.offset + size]
        if len(taken) != size:
            raise ValueError("The dictionary ends early")
        else:
            self.offset += size
            return taken

    def integers(self, layout: str) -> tuple[int, ...]:
        return struct.unpack(f"<{layout}", self.take(struct.calcsize(f"<{layout}")))

    def padded_bytes(self) -> bytes:
        """A length in 8 bytes, then as many bytes, padded to a multiple of 8."""
        (size,) = self.integers("Q")
        taken = self.take(size)
        self.take(-size % 8)
        return taken

    def flags(self) -> str:
        """A bit vector as a string of 0 and 1, without its rank and select indexes."""
        units = self.padded_bytes()
        size, _ = self.integers("II")
        for _ in range(3):
            self.padded_bytes()
        bits = format(int.from_bytes(units, "little"), "b")[::-1]
        return bits.ljust(size, "0")[:size]


def read_marisa_nodes(reader: BinaryReader) -> tuple[list[int], list[bytes], str]:
    """Reads one marisa trie level: each node's parent and label, and which nodes end a key."""
    louds = reader.flags()
    terminal_flags = reader.flags()
    link_flags = reader.flags()
    bases = reader.padded_bytes()
    extra_units = int.from_bytes(reader.padded_bytes(), "little")
    extra_width, extra_mask, _ = reader.integers("IIQ")
    tail = reader.padded_bytes()
    tail_end_flags = reader.flags()

    # note (XXXXRT666): a linked label is a path of the next level, read from its node up to the root.
    linked_labels: list[bytes] = []
    if "1" in link_flags and not tail:
        next_parents, next_labels, _ = read_marisa_nodes(reader)
        for parent, label in zip(next_parents, next_labels):
            linked_labels.append(label + linked_labels[parent] if parent >= 0 else b"")
    else:
        pass
    reader.padded_bytes()
    reader.integers("II")

    labels: list[bytes] = []
    link_count = 0
    for base, is_link in zip(bases, link_flags):
        if is_link == "0":
            labels.append(bytes([base]))
        else:
            extra = (extra_units >> (extra_width * link_count)) & extra_mask
            link = base | extra << 8
            link_count += 1
            if linked_labels:
                labels.append(linked_labels[link])
            elif tail_end_flags:
                labels.append(tail[link : tail_end_flags.index("1", link) + 1])
            else:
                labels.append(tail[link : tail.index(0, link)])

    # note (XXXXRT666): louds lists the children of every node in breadth-first order, one 1 each and a closing 0.
    parents = [-1]
    parent = 0
    for flag in louds[2:]:
        if flag == "1":
            parents.append(parent)
        else:
            parent += 1
    return parents, labels, terminal_flags


def read_opencc_dictionary(path: Path) -> dict[str, str]:
    """Reads an OpenCC ocd2 dictionary: a marisa trie of the keys, then the values by key id."""
    reader = BinaryReader(path.read_bytes())
    if reader.take(len(OCD2_HEADER)) != OCD2_HEADER:
        raise ValueError(f"{path} is not an ocd2 dictionary")
    elif reader.take(len(MARISA_HEADER)) != MARISA_HEADER:
        raise ValueError(f"{path} holds no marisa trie")
    else:
        parents, labels, terminal_flags = read_marisa_nodes(reader)
    paths: list[bytes] = []
    for parent, label in zip(parents, labels):
        paths.append(paths[parent] + label if parent >= 0 else b"")
    keys = [node_path for node_path, flag in zip(paths, terminal_flags) if flag == "1"]

    entry_count, values_size = reader.integers("II")
    if entry_count != len(keys):
        raise ValueError(f"{path} has {len(keys)} keys and {entry_count} values")
    else:
        values = reader.take(values_size)
    entries: dict[str, str] = {}
    offset = 0
    for key in keys:
        (value_count,) = reader.integers("H")
        sizes = reader.integers(f"{value_count}H")
        # note (XXXXRT666): the first value is the one OpenCC converts to; each is stored with a closing zero.
        first_value = values[offset : offset + sizes[0] - 1]
        entries[key.decode("utf-8")] = first_value.decode("utf-8")
        offset += sum(sizes)
    return entries


def write_conversion(
    opencc_directory: Path, dictionary_names: Iterable[str], output: Path
) -> None:
    """Writes what text converts to under the named dictionaries, the first one deciding repeated keys."""
    conversions: dict[str, str] = {}
    for name in dictionary_names:
        for source, target in read_opencc_dictionary(
            opencc_directory / f"{name}.ocd2"
        ).items():
            if len(source) != len(target) or " " in source + target:
                raise ValueError(f"{name} converts {source!r} to {target!r}")
            else:
                conversions.setdefault(source, target)
    write_lines(
        output, (f"{source} {target}" for source, target in sorted(conversions.items()))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jieba", type=Path, required=True, help="the jieba_fast package directory"
    )
    parser.add_argument(
        "--pypinyin", type=Path, required=True, help="the pypinyin package directory"
    )
    parser.add_argument(
        "--opencc",
        type=Path,
        required=True,
        help="the directory of OpenCC's ocd2 files",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="the directory to write"
    )
    arguments = parser.parse_args()
    output: Path = arguments.output
    output.mkdir(parents=True, exist_ok=True)

    write_words(arguments.jieba, output / "words.txt")
    write_word_model(arguments.jieba / "finalseg", output / "word_model.txt")
    write_tag_model(arguments.jieba / "posseg", output / "tag_model.txt")
    write_pinyin(arguments.pypinyin, output)
    # note (XXXXRT666): the dictionaries of OpenCC's t2s and s2tw configurations. Phrases and characters share a file, as the longest match wins.
    write_conversion(
        arguments.opencc,
        ["CJK_Compatibility_Ideographs"],
        output / "unified_characters.txt",
    )
    write_conversion(
        arguments.opencc,
        ["TSPhrases", "TSCharactersExt", "TSCharacters"],
        output / "simplified.txt",
    )
    write_conversion(
        arguments.opencc,
        ["STPhrases", "STPhrases_GeneratedFromRegionalPhrases", "STCharacters"],
        output / "traditional.txt",
    )
    write_conversion(
        arguments.opencc,
        ["TWVariantsPhrases", "TWVariants"],
        output / "taiwan_variants.txt",
    )


if __name__ == "__main__":
    main()
