# SPDX-License-Identifier: Apache-2.0

AUDIO_LIMIT_SECONDS = 300
MAX_DUBBING_SPEECH_TOKENS = 1500
DENSE_OMNI_SCALES = ("2B", "9B")


class IndexRequestError(ValueError):
    """Client errors cross the scheduling boundary as text."""

    def __str__(self) -> str:
        return f"Invalid Index-Translate request. {super().__str__()}"
