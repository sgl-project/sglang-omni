# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from array import array

import pytest
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.utils.audio import audio_item_identity
from sglang_omni.vendor.sglang.req import Req, bind_namespace_of_media


def build_request(token_ids: list[int], cache_salt: str | None = None) -> Req:
    return Req(
        rid="request",
        origin_input_text="",
        origin_input_ids=array("q", token_ids),
        sampling_params=SamplingParams(),
        vocab_size=100,
        cache_salt=cache_salt,
    )


@pytest.mark.parametrize("cache_salt", [None, "tenant", "sglang-mm-v1:tenant"])
def test_a_request_without_media_keeps_the_salt_of_a_text_prompt(
    cache_salt: str | None,
) -> None:
    """Audio requests get their media after they are built, and would not share a text prefix under another salt."""
    text = build_request([7, 8], cache_salt)
    padded = build_request([7, MM_PAD_SHIFT_VALUE + 5], cache_salt)
    bind_namespace_of_media(text)

    assert padded.cache_salt == text.cache_salt
    assert padded.mm_cache_proof is None
    assert padded.media_prefix_identity == text.media_prefix_identity


def test_a_request_with_media_keeps_the_namespace_of_its_media() -> None:
    """Two media under one salt would let a request reuse the other's keys and values."""
    item = MultimodalDataItem(modality=Modality.AUDIO)
    item.set_identity(audio_item_identity("clip"))
    request = build_request([7, MM_PAD_SHIFT_VALUE + 5])
    plain_salt = request.cache_salt
    request.multimodal_inputs = MultimodalInputs(mm_items=[item])

    request.bind_multimodal_cache_namespace()
    bound_salt = request.cache_salt
    bind_namespace_of_media(request)

    assert bound_salt == request.cache_salt
    assert bound_salt != plain_salt
