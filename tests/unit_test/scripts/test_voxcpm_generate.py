# SPDX-License-Identifier: Apache-2.0
"""Dataset boundary checks for the maintained VoxCPM generator."""

import pytest

from scripts.voxcpm_generate import EvaluationSample


@pytest.mark.parametrize(
    "row",
    [
        None,
        {"sample_id": 3, "target_text": "text"},
        {"sample_id": "id", "target_text": "text", "ref_text": "ref", "ref_audio": {}},
        {
            "sample_id": "id",
            "target_text": "text",
            "ref_text": "ref",
            "ref_audio": {"bytes": "not bytes"},
        },
    ],
)
def test_malformed_dataset_row_is_rejected(row: object) -> None:
    """Malformed identities or reference audio must not reach model execution."""
    with pytest.raises(ValueError):
        EvaluationSample(row)


def test_dataset_reference_bytes_and_text_are_preserved() -> None:
    """Parsing must not normalize text or alter the encoded reference audio."""
    sample = EvaluationSample(
        {
            "sample_id": "id",
            "target_text": " Mixed CASE! ",
            "ref_text": "Reference.",
            "ref_audio": {"bytes": b"encoded audio"},
        }
    )
    assert sample.sample_id == "id"
    assert sample.target_text == " Mixed CASE! "
    assert sample.reference_text == "Reference."
    assert sample.reference_bytes == b"encoded audio"
