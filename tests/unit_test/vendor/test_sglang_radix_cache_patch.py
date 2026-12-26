# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from array import array

import pytest
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.cache.prefix_identity import (
    EMPTY_MEDIA_PREFIX,
    MediaPrefixIdentity,
)

from sglang_omni.vendor.sglang.radix_cache import (
    KNOWN_KEY_FIELDS,
    slice_key,
    slice_with_media_identity,
)

SLICES = [slice(0, 3), slice(2, None), slice(None), slice(4, 2), slice(9, 12), 1, -1]


@pytest.mark.parametrize("is_bigram", [False, True])
@pytest.mark.parametrize("limit", [None, 4])
@pytest.mark.parametrize(
    "media_identity",
    [EMPTY_MEDIA_PREFIX, MediaPrefixIdentity(((1, bytes(32)),))],
    ids=["no-media", "media"],
)
@pytest.mark.parametrize("index", SLICES, ids=str)
def test_a_directly_built_slice_equals_the_upstream_slice(
    is_bigram: bool,
    limit: int | None,
    media_identity: MediaPrefixIdentity,
    index: int | slice,
) -> None:
    """A field that differed would let a request match another request's cached prefix, or miss its own."""
    key = RadixKey(
        array("q", [5, 6, 7, 8, 9, 10]),
        "audio-fingerprint",
        is_bigram,
        limit,
        "engine-salt",
        "request-salt",
        media_identity,
    )

    built = slice_key(key, index)
    expected = slice_with_media_identity(key, index)

    assert [getattr(built, field) for field in KNOWN_KEY_FIELDS] == [
        getattr(expected, field) for field in KNOWN_KEY_FIELDS
    ]
