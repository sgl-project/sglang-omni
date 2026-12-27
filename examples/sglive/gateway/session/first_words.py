"""Judges the beginning of a sentence while the user still speaks, so that side talk need not hold a task until its end."""

from __future__ import annotations

import math
import re

import httpx
from gateway.router import is_surely_side_talk
from gateway.session.listen_ahead import AsrPartials
from gateway.session.options import (
    EXECUTOR_MODEL,
    EXECUTOR_REASONING,
    EXECUTOR_URL,
    VOCABULARY,
)
from gateway.session.phrases import OWN_NAME, is_stop
from playwright.async_api import Error as PlaywrightError

# About three Chinese or two English words of speech.
FIRST_WORDS_EVERY_S = 0.6
# Transcribing all of a long sentence again takes longer than FIRST_WORDS_EVERY_S, and a late transcript holds the task.
FIRST_WORDS_LONGEST_S = 3.0


class FirstWords:
    """Takes the transcripts of the speech so far. The whole sentence is judged again when it is over."""

    def __init__(self, gateway) -> None:
        self.gateway = gateway
        self.sources: list[AsrPartials] = []
        gateway.samples.setdefault("partial_asr_ms", [])

    def miss(self) -> None:
        """The newest speech was not heard or not judged in time, so earlier words no longer let the task go on."""
        gateway = self.gateway
        if (
            gateway.locked_task() is not None
            and gateway.may_go_on()
            and gateway.executor.may_act.steps_left == math.inf
        ):
            gateway.executor.may_act.side_talk(False)
        else:
            pass

    def hear_noise(self) -> None:
        """Nobody has said a word so far, so the task goes on, as it does when the whole sound has no words."""
        gateway = self.gateway
        if gateway.locked_task() is not None and gateway.may_go_on():
            gateway.executor.may_act.side_talk(True)
        else:
            pass

    async def hear(self, text: str, is_final: bool) -> None:
        gateway = self.gateway
        locked = gateway.locked_task()
        if locked is None or not gateway.may_go_on():
            return
        else:
            pass
        try:
            # Note (Jiaxin Deng): the model once took a stop followed by side talk for side talk as a whole.
            may_be_stop = re.search(OWN_NAME, text, re.IGNORECASE) or any(
                is_stop(part.strip()) for part in re.split(r"[^\w\s']+", text)
            )
            is_certain = not may_be_stop and await is_surely_side_talk(
                gateway.http,
                EXECUTOR_URL,
                EXECUTOR_MODEL,
                text,
                gateway.task_words,
                gateway.task_actions,
                await gateway.tabs.describe(),
                VOCABULARY,
                EXECUTOR_REASONING,
            )
        except (httpx.HTTPError, ValueError, PlaywrightError):
            is_certain = False
        if gateway.locked_task() is locked and gateway.may_go_on():
            gateway.executor.may_act.side_talk(is_certain)
        else:
            pass
