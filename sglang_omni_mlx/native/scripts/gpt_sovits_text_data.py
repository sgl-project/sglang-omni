# SPDX-License-Identifier: Apache-2.0
"""Writes the dictionaries of jieba_fast and pypinyin as the text files gpt_sovits_server reads."""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Iterable
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jieba", type=Path, required=True, help="the jieba_fast package directory"
    )
    parser.add_argument(
        "--pypinyin", type=Path, required=True, help="the pypinyin package directory"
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


if __name__ == "__main__":
    main()
