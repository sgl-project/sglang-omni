"""Vendor wrapper for sglang.srt.managers.req.

Patches applied to Req:
  - bind_multimodal_cache_namespace keeps the plain cache salt of a request without media, and does not search its prompt for pad ids. Omni attaches media after it builds the request, and select_decode_path gives every request the plain salt.
"""

from __future__ import annotations

from sglang.srt.managers.req import Req
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX

bind_namespace_of_media = Req.bind_multimodal_cache_namespace


def bind_cache_namespace(self: Req, *, cache_page_size: int = 0) -> None:
    if self.multimodal_inputs is None:
        self.mm_cache_proof = None
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        self.cache_salt = (
            self._plain_cache_salt()  # noqa: leading-underscore  # upstream spelling
        )
    else:
        bind_namespace_of_media(self, cache_page_size=cache_page_size)


Req.bind_multimodal_cache_namespace = bind_cache_namespace

__all__ = ["Req"]
