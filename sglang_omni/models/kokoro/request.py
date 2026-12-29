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
            pronounceable = r"[\u4e00-\u9fff0-9]"
            language = "Mandarin"
            max_digits = MANDARIN_INTEGER_DIGITS
        else:
            pronounceable = r"[A-Za-z0-9]"
            language = "English"
            max_digits = ENGLISH_INTEGER_DIGITS
        if not re.search(pronounceable, request.input):
            raise bad_request(
                f"This voice requires {language} text or digits", param="input"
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
