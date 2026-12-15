# SPDX-License-Identifier: Apache-2.0

AUDIO_LIMIT_SECONDS = 300
ASR_WINDOW_SECONDS = 60


class IndexRequestError(ValueError):
    """Client errors cross the scheduling boundary as text."""

    def __str__(self) -> str:
        return f"Invalid Index-Translate request. {super().__str__()}"
