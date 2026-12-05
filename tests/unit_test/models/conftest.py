# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the model package tests."""

from tests.unit_test.fixtures.cascade_backends import backend_requests  # noqa: F401
from tests.unit_test.fixtures.cascade_backends import (  # noqa: F401
    backends,
    realtime_transcription_server,
    tentative_tts_gate,
    tentative_tts_second_gate,
    transcription_session_server,
)
