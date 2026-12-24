# SPDX-License-Identifier: Apache-2.0
"""Wire formats and close reasons of shared realtime sessions."""

G711_SAMPLE_RATE_HZ = 8000
G711_OUTPUT_PCM_SAMPLE_RATES_HZ = (16000, 24000)
G711_AUDIO_FORMATS = {
    "audio/pcma": "g711_alaw",
    "audio/pcmu": "g711_ulaw",
}

CLOSE_REASON_CLIENT_CLOSED = "client_closed"
CLOSE_REASON_DISCONNECT = "disconnect"
CLOSE_REASON_SESSION_UPDATE_TIMEOUT = "session_update_timeout"
CLOSE_REASON_IDLE_TIMEOUT = "idle_timeout"
CLOSE_REASON_INTERNAL = "internal"
CLOSE_REASON_CLEANUP_TIMEOUT = "cleanup_timeout"
CLOSE_REASON_SESSION_IDLE_TIMEOUT = "session_idle_timeout"
CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED = "output_budget_exhausted"
CLOSE_REASON_CONTEXT_LIMIT = "context_limit"
CLOSE_REASON_SESSION_OPEN_TIMEOUT = "session_open_timeout"
