"""Vendor wrapper for sglang.srt.mem_cache.radix_cache.

Patches applied to RadixKey by slice_keys_without_media:
  - A slice of a key without media identity does not slice the identity. No omni model has one: SGLang gives it to one to three vision language architectures only.
"""

from __future__ import annotations

import functools
from array import array

from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

slice_with_media_identity = RadixKey.__getitem__


def slice_key(self: RadixKey, index: int | slice) -> RadixKey:
    if self.media_identity is not EMPTY_MEDIA_PREFIX or isinstance(index, int):
        return slice_with_media_identity(self, index)
    else:
        start, stop, step = index.indices(len(self))
        if step != 1:
            raise ValueError("RadixKey slice step must be 1")
        elif not self.is_bigram:
            token_ids = self.token_ids[start:stop]
        elif stop > start:
            # note (ratish): bigrams share their boundary token, so a slice of them holds one raw token more.
            token_ids = self.token_ids[start : stop + 1]
        else:
            token_ids = array("q")
        return RadixKey(
            token_ids,
            self.extra_key,
            is_bigram=self.is_bigram,
            cache_salt=self.cache_salt,
            request_cache_salt=self.request_cache_salt,
        )


@functools.cache
def slice_keys_without_media() -> None:
    """Make every radix key slice itself without the media identity it does not have."""
    RadixKey.__getitem__ = slice_key
