# SPDX-License-Identifier: Apache-2.0
"""Tests for the shared sampling-seed helpers."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from sglang_omni.sampling.seed import (
    derive_sampling_seed,
    normalize_request_seed,
    resolve_request_seed,
    resolve_row_seed,
)


@pytest.mark.parametrize(
    ("seed", "expected"),
    [(None, None), (0, 0), (-1, 2**31 - 1), (2**31, 0), (2**64 + 7, 7)],
)
def test_normalize_request_seed(seed: int | None, expected: int | None) -> None:
    assert normalize_request_seed(seed) == expected


@pytest.mark.parametrize("seed", [True, "42", 1.5])
def test_rejects_non_integer_seeds(seed: bool | str | float) -> None:
    with pytest.raises(ValueError, match="seed must be an integer"):
        normalize_request_seed(seed)


def test_resolve_row_seed_modes() -> None:
    assert resolve_row_seed(42) == 42
    assert resolve_row_seed(0xFFFFFFFF) == 2**31 - 1
    with patch("os.urandom", side_effect=[b"\xff" * 4, b"\x00" * 4]):
        assert resolve_row_seed(None) == 2**31 - 1
        assert resolve_row_seed(None) == 0


def test_derive_sampling_seed_is_stable_and_namespaced() -> None:
    first = derive_sampling_seed("qwen3-tts", 123456, "semantic")
    assert first == 709979716
    assert derive_sampling_seed("qwen3-tts", 123456, "semantic") == first
    assert derive_sampling_seed("qwen3-tts", 123456, "subtalker") != first
    assert derive_sampling_seed("moss-tts", 123456) != first


def test_resolve_request_seed_prefers_explicit_zero_and_preserves_int64() -> None:
    assert resolve_request_seed({"seed": 0, "sampling_seed": 9}) == 0
    assert resolve_request_seed({"seed": None, "sampling_seed": 9}) == 9
    assert resolve_request_seed({"seed": 2**31 + 7}) == 2**31 + 7
    assert resolve_request_seed({"sampling_seed": -1}) == -1
    assert resolve_request_seed({"seed": 2**63 - 1}) == 2**63 - 1
    assert resolve_request_seed({"seed": -(2**63)}) == -(2**63)
    assert resolve_request_seed({}) is None
    with pytest.raises(
        ValueError, match=r"sampling_seed must be in \[-2\*\*63, 2\*\*63 - 1\]"
    ):
        resolve_request_seed({"sampling_seed": 2**63 + 42})
