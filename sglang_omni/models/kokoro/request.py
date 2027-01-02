# SPDX-License-Identifier: Apache-2.0
"""Speech API settings for Kokoro."""

import re

from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import bad_request
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
)

# note (Haoyang Ping): cn2an leaves longer numbers unspoken and num2words raises an overflow.
MANDARIN_INTEGER_DIGITS = 16
ENGLISH_INTEGER_DIGITS = 306


class KokoroSpeechRequestValidator(SpeechRequestValidator):
    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        updates = super().prepare_generation_updates(request)
        if request.voice.strip().casefold().startswith("z"):
            pronounceable = r"[\u4e00-\u9fff0-9\uff10-\uff19]"
            language = "Mandarin"
            max_digits = MANDARIN_INTEGER_DIGITS
        else:
            pronounceable = r"[A-Za-z0-9\uff10-\uff19]"
            language = "English"
            max_digits = ENGLISH_INTEGER_DIGITS
        if any(
            not re.search(pronounceable, line)
            for line in request.input.splitlines()
            if line.strip()
        ):
            raise bad_request(
                f"Each non-empty line needs {language} text or digits for this voice",
                param="input",
            )
        elif any(
            len(number) > max_digits
            for number in re.findall(r"\d+", request.input.replace(",", ""))
        ):
            raise bad_request(
                f"Kokoro {language} supports integers up to {max_digits} digits",
                param="input",
            )
        else:
            return updates

    def resolve_encode_speed(self, request: CreateSpeechRequest) -> float:
        """Kokoro adjusts phoneme durations before synthesis. Do not resample for speed."""
        return 1.0
