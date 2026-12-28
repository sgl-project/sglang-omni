# SPDX-License-Identifier: Apache-2.0
"""The text of one LLaVA-OneVision-2.5 answer on its way to the speaker, without the time that the model likes to write first."""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER = re.compile(r"\d+(?:\.\d*)?")
WRITTEN_TIME = re.compile(r"\A\s*At \d+(?:\.\d+)? seconds?:")


@dataclass(kw_only=True)
class Answer:
    """An answer of the model that is or may be spoken; text is what the speaker has not been sent yet."""

    number: int
    opening: str = ""
    has_spoken_text: bool = False
    text: str = ""
    is_ended: bool = False
    is_truncated: bool = False

    def write(self, text: str) -> None:
        """Take the next text of the answer, and hold it back while it may still be the time of the step, which the model likes to write first."""
        if self.has_spoken_text:
            self.text += text
        else:
            self.opening += text
            # note (Yanchuan): with 0 for its number, a time that is still being written is the start of this text.
            shape = NUMBER.sub("0", self.opening.lstrip())
            may_be_time = "At 0 seconds:".startswith(shape)
            if may_be_time and (self.is_truncated or not self.is_ended):
                pass
            else:
                # note (Yanchuan): the speaker reads the chunks that are published, so the time is missing there too.
                self.text = WRITTEN_TIME.sub("", self.opening).lstrip()
                self.has_spoken_text = bool(self.text)
                self.opening = "" if self.has_spoken_text else self.opening
