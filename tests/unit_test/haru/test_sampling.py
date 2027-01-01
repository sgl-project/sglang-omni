# SPDX-License-Identifier: Apache-2.0
"""Test the Haru text stream's repetition penalty."""

from sglang_omni.models.haru.sampling import DryState

PAD = 100


def test_only_tokens_that_extend_a_repeat_are_penalized_and_pads_do_not_break_it() -> (
    None
):
    dry_state = DryState({PAD})
    for token in (1, 2, 3, 9, 2, 4, 1, PAD, 2):
        dry_state.update(token)

    # 1, 2 repeats before 3, but only 2 repeats before 4.
    assert set(dry_state.penalties) == {3, 4}
    assert dry_state.penalties[3] > dry_state.penalties[4] > 0
