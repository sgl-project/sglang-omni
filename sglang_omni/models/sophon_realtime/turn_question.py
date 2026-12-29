# SPDX-License-Identifier: Apache-2.0
"""The turn question: how Sophon-Realtime decides whether the user has finished.

At a pause the thinker hears the user's uncommitted utterance and answers a four-option question with one letter: finished, not finished, back-channel or hesitating. The options are shuffled with the fixed seed the model was trained with, and the answer is read from the logprobs of the option letters.

The action question tells the thinker the assistant's state and asks what it should do next: while idle, take the turn or keep waiting; while speaking, keep talking or stop and listen. Its wording is one the thinker was trained with.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping

OPTION_LETTERS = "ABCDEFGHIJ"
FINISHED, NOT_FINISHED, BACKCHANNEL, HESITATING = range(4)
QUESTION_ID = "turn"
ACTION_QUESTION_ID = "action"
MAX_SAID_CHARACTERS = 300
# Options of the action question, in option order
TAKE_TURN, KEEP_WAITING = range(2)
KEEP_TALKING, STOP_AND_LISTEN = range(2)
IDLE, SPEAKING = "idle", "speaking"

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
ACTION_QUESTIONS = {
    ("zh", IDLE): (
        "系统状态：助手空闲。根据这段音频，助手现在要接话吗？",
        ["要，现在回应", "不要，再等等"],
    ),
    ("zh", SPEAKING): (
        "系统状态：助手说话中。听到这段音频后，助手下一步？",
        ["保持讲话", "立即停止讲话并倾听"],
    ),
    ("en", IDLE): (
        "System state: assistant idle. Based on this audio, should the assistant take the turn now?",
        ["yes, reply now", "no, wait longer"],
    ),
    ("en", SPEAKING): (
        "System state: assistant speaking. After hearing this audio, the assistant should:",
        ["carry on speaking", "stop speaking right away and listen"],
    ),
}
HISTORY_LINES = {
    "zh": ("对话历史：", "助手：{said}"),
    "en": ("Conversation so far:", "Assistant: {said}"),
}
# The six-option question of Sophon-Realtime v2 (turn_question_version 3): adds "only the conditions so far" and "talking to someone else"
QUESTIONS_V3 = {
    "zh": (
        "用户现在处于什么话轮状态？注意：用户在出题、交代条件或描述情况时，句与句之间会停顿。如果用户只说了条件或背景，还没有说出要问的问题或要你做的事（比如“……吗”“多少”“哪个”“怎么办”“帮我……”），就是还没说完。",
        [
            "话说完了，可以接话",
            "句子没说完，还在继续",
            "简短附和，不是要接话",
            "还在组织语言，或要求先等一下",
            "只说了条件或背景，要问的问题或要你做的事还没说出来",
            "在跟别人说话，或者是背景里的人声 / 电视声，不是对助手说的",
        ],
    ),
    "en": (
        "Has the user finished speaking? Note: when the user is setting up a question, giving conditions or describing a situation, they pause between sentences; the user has finished only once the actual question or request has been said.",
        [
            "finished, the assistant can reply",
            "not finished, still talking",
            "just a backchannel, not taking the turn",
            "hesitating or asking to wait",
            "finished a sentence, but has not yet asked the question or made the request; will go on",
            "talking to someone else, or background voices / TV; not speaking to the assistant",
        ],
    ),
}
CONDITIONS_ONLY, SIDE_TALK = 4, 5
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


def turn_question(
    language: str, assistant_said: str, version: int = 1
) -> tuple[str, list[int]]:
    """The question text, with one audio placeholder for the user's utterance, and its option order."""
    questions = QUESTIONS_V3 if version == 3 else QUESTIONS
    language = language if language in questions else "en"
    question, options = questions[language]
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


def action_question(
    language: str, state: str, assistant_said: str
) -> tuple[str, list[int]]:
    """The action question for the assistant's state, with one audio placeholder for what the user's side sent, and its option order."""
    language = language if language in QUESTIONS else "en"
    question, options = ACTION_QUESTIONS[(language, state)]
    _, options_line, instruction_line, user_line, _ = TEMPLATES[language]
    history_line, said_line = HISTORY_LINES[language]
    order = option_order(ACTION_QUESTION_ID, options)
    said = " ".join(assistant_said.split())[-MAX_SAID_CHARACTERS:]
    history = f"{history_line}\n{said_line.format(said=said)}\n\n" if said else ""
    lines = [question, "", options_line]
    lines += [
        f"{OPTION_LETTERS[position]}. {options[option]}"
        for position, option in enumerate(order)
    ]
    lines += ["", instruction_line]
    return history + user_line + "\n\n" + "\n".join(lines), order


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
