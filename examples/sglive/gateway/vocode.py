"""Explicit user commands for the Vocode process owned by this bar's supervisor."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

# Keep the user's words intact. Do not let a router, page or polished text
# synthesize a submission. A bare mention of Vocode is not a command.
SUBMIT = re.compile(
    r"(?:交给\s*vo\s*code\s*后台执行|让\s*vo\s*code\s*在后台执行|"
    r"delegate to vocode\b|vocode[,，]?\s+run in (?:the )?background\b)"
    r"[\s:：,，]*(?P<text>.*)",
    re.I | re.S,
)
CONTROL = re.compile(
    r"(?:(?P<cancel>取消|停止)\s*vo\s*code\s*(?:后台)?任务|"
    r"(?:查询|查看)?\s*vo\s*code\s*(?:后台)?(?:任务)?(?:进度|状态)|"
    r"(?P<stop>cancel) vocode task|vocode (?:task )?status)"
    r"(?:\s*#?(?P<number>[1-9][0-9]{0,8}))?[。.!！?？]*",
    re.I,
)


# Speech recognition sometimes splits the product name or spells out the
# number. Only normalize the command prefix, never the task description.
SPOKEN_NAME = re.compile(
    r"^(?P<prefix>交给|让|查询|查看|取消|停止|delegate to |cancel |)\s*"
    r"(?:v\s*code|voice\s+code|vo\s+code|vocusode)(?=\s|[,，]|后台|在后台|进度|状态|任务)",
    re.I,
)
NUMBERS = {
    word: str(index)
    for names in (
        "一二三四五六七八九",
        "one two three four five six seven eight nine".split(),
    )
    for index, word in enumerate(names, 1)
}
SPOKEN_NUMBER = re.compile(r"(?P<number>" + "|".join(NUMBERS) + r")[。.!！?？]*$", re.I)


def spoken_command(words: str) -> str:
    words = re.sub(r"^嗯[，。,.\s]+", "", words)
    words = SPOKEN_NAME.sub(r"\g<prefix>Vocode", words)
    if SUBMIT.fullmatch(words):
        return words
    else:
        pass
    number = SPOKEN_NUMBER.search(words)
    if number:
        words = words[: number.start()] + NUMBERS[number["number"].lower()]
    else:
        pass
    # Ambiguous short names are accepted only for a numbered cancellation.
    words = re.sub(
        r"^取消\s*vocal\s*的任务(?=\s*[1-9])", "取消 Vocode 任务", words, flags=re.I
    )
    return re.sub(
        r"^cancel voco task (?=[1-9])", "cancel vocode task ", words, flags=re.I
    )


class Vocode:
    def __init__(self, send: Callable[[dict[str, str | int | bool]], None]) -> None:
        self.send = send
        self.number = 0

    def delegate_to_vocode(self, text: str) -> None:
        self.number += 1
        self.send(
            {
                "event": "vocode",
                "tool": "delegate_to_vocode",
                "number": self.number,
                "text": text,
            }
        )

    def get_task_status(self, number: int) -> None:
        self.send({"event": "vocode", "tool": "get_task_status", "number": number})

    def cancel_task(self, number: int) -> None:
        self.send({"event": "vocode", "tool": "cancel_task", "number": number})

    def command(
        self, words: str, *, spoken: bool = False
    ) -> Callable[[], None] | str | None:
        words = words.strip()
        if spoken:
            words = spoken_command(words)
        else:
            pass
        submit = SUBMIT.fullmatch(words)
        control = CONTROL.fullmatch(words)
        if submit:
            text = submit["text"].strip()
            # The supervisor reads complete lines up to 2048 bytes. Never run
            # a truncated request or fall through to the screen executor.
            if (
                text.strip("，,。.:：!?！？ ").lower()
                in ("", "生成", "生成一份", "写", "写一份", "generate", "write")
                or len(json.dumps(text)) > 1850
            ):
                if re.search(r"[一-鿿]", words):
                    return "请说出简短、完整的 Vocode 任务"
                else:
                    return "Give Vocode a short, complete task."
            return lambda: self.delegate_to_vocode(text)
        elif control:
            number = int(control["number"] or 0)
            if control["cancel"] or control["stop"]:
                return lambda: self.cancel_task(number)
            else:
                return lambda: self.get_task_status(number)
        else:
            return None
