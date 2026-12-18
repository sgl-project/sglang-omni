# SPDX-License-Identifier: Apache-2.0
import pytest

from benchmarks.benchmarker.asr_comparison import compare


def request(sample, hypothesis, wer):
    return dict(
        id=sample,
        repeat=1,
        is_success=True,
        ref_norm="a b",
        hyp_norm=hypothesis,
        wer=wer,
    )


def test_pair_by_id_not_completion_order():
    first = request(1, "a", 0.5)
    second = request(2, "a b", 0)
    before = [first, second, request(3, "a", 0.5), request(4, "a", 0.5)]
    after = [
        request(4, "b", 0.5),
        before[2],
        request(2, "a", 0.5),
        request(1, "a b", 0),
    ]
    assert compare(before, after, "same", "same") == dict(
        total=4, improved=1, worsened=1, unchanged=1, changed_equal_error=1
    )


def test_reject_unpaired_observations():
    row = request(1, "a", 0.5)
    with pytest.raises(ValueError, match="input mismatch"):
        compare([row], [row], "before", "after")
    with pytest.raises(ValueError, match="duplicate"):
        compare([row, row], [row], "same", "same")
    with pytest.raises(ValueError, match="unmatched"):
        compare([row], [dict(row, repeat=2)], "same", "same")


def test_failed_requests_are_not_improvements():
    row = request(1, "a", 0.5)
    failed = dict(row, is_success=False, wer=None)
    assert compare([row], [failed], "same", "same") == dict(total=1, unscored=1)
