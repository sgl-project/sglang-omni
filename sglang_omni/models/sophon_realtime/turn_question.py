# SPDX-License-Identifier: Apache-2.0
"""The turn question: how Sophon-Realtime decides whether the user has finished.

At a pause the thinker hears the user's uncommitted utterance and answers a four-option question with one letter: finished, not finished, back-channel or hesitating. The options are shuffled with the fixed seed the model was trained with, and the answer is read from the logprobs of the option letters.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping

OPTION_LETTERS = "ABCDEFGHIJ"
FINISHED, NOT_FINISHED, BACKCHANNEL, HESITATING = range(4)
QUESTION_ID = "turn"
MAX_SAID_CHARACTERS = 300

QUESTIONS = {
    "zh": (
        "用户现在处于什么话轮状态？",
        [
            "话说完了，可以接话",
            "句子没说完，还在继续",
            "简短附和，不是要接话",
            "还在组织语言，或要求先等一下",
        ],
    ),
    "en": (
        "Has the user finished speaking?",
        [
            "finished, the assistant can reply",
            "not finished, still talking",
            "just a backchannel, not taking the turn",
            "hesitating or asking to wait",
        ],
    ),
}
TEMPLATES = {
    "en": (
        "Question: {question}",
        "Options:",
        "Answer with only the letter of the correct option.",
        "The user said: <|audio|>",
        'The assistant had just said: "{said}"',
    ),
    "zh": (
        "问题：{question}",
        "选项：",
        "请只回答正确选项的字母。",
        "用户说：<|audio|>",
        "助手刚才说的是：“{said}”",
    ),
}


def option_order(question_id: str, options: list[str], seed: int = 0) -> list[int]:
    """Deterministic shuffle of the options: display position i shows option order[i]."""
    shuffle_key = "\x1f".join([question_id, "\x1e".join(options), str(seed)]).encode()
    generator = random.Random(
        int.from_bytes(hashlib.blake2b(shuffle_key, digest_size=8).digest(), "big")
    )
    order = list(range(len(options)))
    generator.shuffle(order)
    return order


def turn_question(language: str, assistant_said: str) -> tuple[str, list[int]]:
    """The question text, with one audio placeholder for the user's utterance, and its option order."""
    language = language if language in QUESTIONS else "en"
    question, options = QUESTIONS[language]
    question_line, options_line, instruction_line, user_line, said_line = TEMPLATES[
        language
    ]
    order = option_order(QUESTION_ID, options)
    said = " ".join(assistant_said.split())[-MAX_SAID_CHARACTERS:]
    lines = [question_line.format(question=question), "", options_line]
    lines += [
        f"{OPTION_LETTERS[position]}. {options[option]}"
        for position, option in enumerate(order)
    ]
    lines += ["", instruction_line]
    said_text = said_line.format(said=said) + "\n\n" if said else ""
    return said_text + user_line + "\n\n" + "\n".join(lines), order


def answer_probabilities(
    top_logprobs: Mapping[str, float], order: list[int]
) -> list[float]:
    """P(option) in option order, not display order, from the logprobs of the first answer token."""
    best_logprobs: dict[str, float] = {}
    for token, logprob in top_logprobs.items():
        letter = token.strip()
        if (
            letter
            and math.isfinite(logprob)
            and logprob > best_logprobs.get(letter, -math.inf)
        ):
            best_logprobs[letter] = logprob
        else:
            pass
    letters = [OPTION_LETTERS[position] for position in range(len(order))]
    present = [best_logprobs[letter] for letter in letters if letter in best_logprobs]
    if not present:
        raise ValueError("no option letter among the top logprobs")
    else:
        pass
    highest = max(present)
    weights = [
        math.exp(best_logprobs[letter] - highest) if letter in best_logprobs else 0.0
        for letter in letters
    ]
    total = sum(weights)
    probabilities = [0.0] * len(order)
    for position, option in enumerate(order):
        probabilities[option] = weights[position] / total
    return probabilities
