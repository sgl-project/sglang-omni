"""Shared Thinker interface without loading the HF model or a checkpoint."""

from .duplex_protocol import ATTRIBUTES, DelegationStream, DuplexProtocol
from .system_prompt import resolve_system_prompt, session_prompt

__all__ = [
    "ATTRIBUTES",
    "DelegationStream",
    "DuplexProtocol",
    "resolve_system_prompt",
    "session_prompt",
]
