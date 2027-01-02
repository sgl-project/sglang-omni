# SPDX-License-Identifier: Apache-2.0
"""Test the Haru text stream's repetition penalty."""

import pytest
import torch

from sglang_omni.models.haru.sampling import DryState, apply_dry_batch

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


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
@pytest.mark.parametrize("has_penalties", [False, True])
def test_sparse_dry_matches_per_row_subtraction(
    device: str, has_penalties: bool
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    else:
        pass
    first = DryState(set())
    second = DryState(set())
    if has_penalties:
        first.penalties = {2: 0.8, 5: 1.4}
        second.penalties = {2: 2.1, 7: 0.5}
    else:
        pass
    states = [None, DryState(set()), first, second]
    logits = torch.arange(40, device=device, dtype=torch.float32).reshape(4, 10)
    expected = logits.clone()
    for row, state in zip(expected, states, strict=True):
        if state is not None and state.penalties:
            token_ids = torch.tensor(list(state.penalties), device=device)
            row[token_ids] -= torch.tensor(
                list(state.penalties.values()), device=device, dtype=row.dtype
            )
        else:
            pass
    apply_dry_batch(logits, states)
    assert torch.equal(logits, expected)
