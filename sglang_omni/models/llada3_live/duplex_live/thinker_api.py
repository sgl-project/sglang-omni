"""Shared Thinker interface without loading the HF model or a checkpoint."""

from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import (
    ATTRIBUTES,
    DelegationStream,
    DuplexProtocol,
)
from sglang_omni.models.llada3_live.duplex_live.system_prompt import (
    resolve_system_prompt,
    session_prompt,
)

__all__ = [
    "ATTRIBUTES",
    "DelegationStream",
    "DuplexProtocol",
    "resolve_system_prompt",
    "session_prompt",
]
