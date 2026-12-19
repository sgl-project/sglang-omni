# SPDX-License-Identifier: Apache-2.0
"""Request seed validation and per-row sampling seeds."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
SAMPLING_SEED_MASK = 0x7FFFFFFF


def new_random_sampling_seed() -> int:
    """A fresh random seed in the masked range (for rows the caller left unseeded)."""
    return int.from_bytes(os.urandom(4), "little") & SAMPLING_SEED_MASK


def derive_sampling_seed(
    namespace: str, public_seed: object, label: str | None = None
) -> int:
    """Derive a stable child seed in the masked range from public request state."""
    parts = [namespace, str(public_seed)]
    if label is not None:
        parts.append(label)
    else:
        pass
    digest = hashlib.blake2b(":".join(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & SAMPLING_SEED_MASK


def validate_request_seed(raw_seed: object) -> int | None:
    """Validate an optional integer seed without altering its value."""
    if raw_seed is None:
        return None
    elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError(f"seed must be an integer, got {type(raw_seed).__name__}")
    else:
        return int(raw_seed)


def normalize_request_seed(raw_seed: object) -> int | None:
    """Keep the low 31 bits of an integer seed at the sampler boundary."""
    seed = validate_request_seed(raw_seed)
    if seed is None:
        return None
    else:
        return seed & SAMPLING_SEED_MASK


def resolve_request_seed(parameters: Mapping[str, object]) -> int | None:
    """Prefer an explicit seed, including zero, over the sampling_seed alias without altering signed int64 values."""
    seed = parameters.get("seed")
    resolved = validate_request_seed(
        seed if seed is not None else parameters.get("sampling_seed")
    )
    if resolved is not None and not INT64_MIN <= resolved <= INT64_MAX:
        raise ValueError(
            f"sampling_seed must be in [-2**63, 2**63 - 1], got {resolved}."
        )
    else:
        pass
    return resolved


def resolve_row_seed(public_seed: int | None) -> int:
    """Use a fresh random draw only for an unseeded row."""
    seed = normalize_request_seed(public_seed)
    if seed is None:
        return new_random_sampling_seed()
    else:
        return seed


__all__ = [
    "INT64_MAX",
    "INT64_MIN",
    "SAMPLING_SEED_MASK",
    "derive_sampling_seed",
    "new_random_sampling_seed",
    "normalize_request_seed",
    "resolve_request_seed",
    "validate_request_seed",
    "resolve_row_seed",
]
