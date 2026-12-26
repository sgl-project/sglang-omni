"""Vendor wrapper for sglang.srt.mem_cache.radix_cache.

Patches applied to RadixKey by slice_keys_directly:
  - A slice of a key without media identity is built field by field. No omni model has a media identity: SGLang gives one to three vision language architectures only.
"""

from __future__ import annotations

import functools
from array import array

from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

KNOWN_KEY_FIELDS = (
    "token_ids",
    "extra_key",
    "cache_salt",
    "request_cache_salt",
    "is_bigram",
    "limit",
    "media_identity",
)

slice_with_media_identity = RadixKey.__getitem__


def slice_key(self: RadixKey, index: int | slice) -> RadixKey:
    if self.media_identity is not EMPTY_MEDIA_PREFIX or isinstance(index, int):
        return slice_with_media_identity(self, index)
    else:
        start, stop, step = index.indices(len(self))
        if step != 1:
            raise ValueError("RadixKey slice step must be 1")
        else:
            key = RadixKey.__new__(RadixKey)
        if not self.is_bigram:
            key.token_ids = self.token_ids[start:stop]
        elif stop > start:
            # note (ratish): bigrams share their boundary token, so a slice of them holds one raw token more.
            key.token_ids = self.token_ids[start : stop + 1]
        else:
            key.token_ids = array("q")
        key.extra_key = self.extra_key
        key.cache_salt = self.cache_salt
        key.request_cache_salt = self.request_cache_salt
        key.is_bigram = self.is_bigram
        key.limit = None
        key.media_identity = EMPTY_MEDIA_PREFIX
        return key


@functools.cache
def slice_keys_directly() -> None:
    """Make every radix key of the process slice itself without the media identity, once per process."""
    if RadixKey.__slots__ != KNOWN_KEY_FIELDS:
        # note (ratish): a field this module does not copy would be lost in every slice.
        raise RuntimeError(f"RadixKey has other fields: {RadixKey.__slots__}")
    else:
        RadixKey.__getitem__ = slice_key
