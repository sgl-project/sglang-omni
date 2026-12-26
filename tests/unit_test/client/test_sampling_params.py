# SPDX-License-Identifier: Apache-2.0
"""The client sampling params keep the positional order callers already build against."""

from __future__ import annotations

import dataclasses

from sglang_omni.client.types import SamplingParams

# The order as of the release that introduced presence_penalty. A field added anywhere but the
# end shifts every slot after it, so a caller's stop list would silently land on another field.
POSITIONAL_ORDER = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "epsilon_cutoff",
    "repetition_penalty",
    "stop",
    "stop_token_ids",
    "seed",
    "max_new_tokens",
)


def test_a_new_field_goes_after_the_established_positional_slots() -> None:
    """Red when a field is inserted in the middle, which would resolve a caller's argument to the wrong name."""
    names = [field.name for field in dataclasses.fields(SamplingParams)]

    assert tuple(names[: len(POSITIONAL_ORDER)]) == POSITIONAL_ORDER


def test_positional_construction_still_fills_the_same_fields() -> None:
    """A caller that passes seven positional values still gets the seventh into stop."""
    params = SamplingParams(0.7, 0.9, 50, 0.0, None, 1.1, ["</s>"])

    assert params.stop == ["</s>"]
    assert params.presence_penalty is None
