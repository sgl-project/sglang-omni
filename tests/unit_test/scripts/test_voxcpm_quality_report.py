# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.voxcpm_quality_report import paired_quality_report, quality_matrix_report


@pytest.mark.parametrize("defect", [None, "missing", "wrong_cell"])
def test_quality_matrix_requires_all_declared_cells(
    tmp_path: Path, defect: str | None
) -> None:
    """A partial or mislabeled score tree must not look like a complete quality run."""
    for version in ("v1", "v15", "v2"):
        modes = (
            ("text", "continuation", "isolated")
            if version == "v2"
            else ("text", "continuation")
        )
        for language in ("en", "zh"):
            for mode in modes:
                for metric in ("asr",) if mode == "text" else ("asr", "similarity"):
                    path = (
                        tmp_path / version / language / mode / f"{metric}-scores.jsonl"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    records = [
                        {
                            "sample_id": "sample",
                            "index": 8,
                            "version": version,
                            "language": language,
                            "mode": mode,
                            "metric": metric,
                            "implementation": implementation,
                            "status": "success",
                            "errors": 0,
                            "reference_units": 10,
                            "reference_normalized": "same",
                            "similarity": 0.8,
                        }
                        for implementation in ("official", "omni")
                    ]
                    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    target = tmp_path / "v1/en/text/asr-scores.jsonl"
    if defect == "missing":
        target.unlink()
    elif defect == "wrong_cell":
        target.write_text(
            target.read_text().replace('"version": "v1"', '"version": "v2"')
        )
    else:
        pass
    matrix = quality_matrix_report(
        tmp_path, english_pairs=1, chinese_pairs=1, replicates=10
    )
    assert matrix.expected_cells == 22
    assert len(matrix.results) == (22 if defect is None else 21)
    assert bool(matrix.problems) == (defect is not None)
    assert matrix.acceptance_complete is False


@pytest.mark.parametrize("metric", ["asr", "similarity", "negative_cosine"])
def test_paired_quality_uses_declared_units_and_limits(
    tmp_path: Path, metric: str
) -> None:
    """ASR differences use percentage points, while similarity uses the 0–1 scale."""
    records = []
    for implementation in ("official", "omni"):
        record = {
            "sample_id": "sample",
            "version": "v2",
            "language": "en",
            "mode": "continuation",
            "index": 8,
            "implementation": implementation,
            "metric": "asr" if metric == "asr" else "similarity",
            "status": "success",
        }
        if metric == "asr":
            record.update(
                errors=0 if implementation == "official" else 1,
                reference_units=100,
                reference_normalized="same reference",
            )
        elif metric == "negative_cosine":
            record["similarity"] = -0.02 if implementation == "official" else -0.04
        else:
            record["similarity"] = 0.8 if implementation == "official" else 0.78
        records.append(record)
    score_file = tmp_path / "scores.jsonl"
    score_file.write_text("".join(json.dumps(record) + "\n" for record in records))
    result = paired_quality_report(score_file, expected_pairs=1, replicates=10)
    assert result.difference == pytest.approx(1.0 if metric == "asr" else -0.02)
    assert not result.point_within_limit
    assert not result.interval_within_limit
    assert not result.acceptance_complete
    assert json.loads(json.dumps(asdict(result)))["interval_within_limit"] is False


@pytest.mark.parametrize(
    "defect",
    [
        "duplicate",
        "missing",
        "failed",
        "identity",
        "reference",
        "missing_reference",
        "empty_reference",
        "coverage",
        "version",
        "language",
        "mode",
    ],
)
def test_paired_quality_rejects_incomplete_or_inconsistent_scores(
    tmp_path: Path, defect: str
) -> None:
    """Bad score pairs must fail explicitly instead of shrinking the evaluated set."""
    official = {
        "sample_id": "sample",
        "version": "v2",
        "language": "en",
        "mode": "continuation",
        "index": 8,
        "implementation": "official",
        "metric": "asr",
        "status": "success",
        "errors": 0,
        "reference_units": 10,
        "reference_normalized": "same reference",
    }
    omni = dict(official, implementation="omni")
    records = [official, omni]
    if defect == "duplicate":
        records.append(omni)
    elif defect == "missing":
        records.pop()
    elif defect == "failed":
        omni["status"] = "failed"
    elif defect == "identity":
        omni["sample_id"] = "different"
    elif defect == "reference":
        omni["reference_units"] = 11
    elif defect == "missing_reference":
        official.pop("reference_normalized")
        omni.pop("reference_normalized")
    elif defect == "empty_reference":
        official["reference_normalized"] = " "
        omni["reference_normalized"] = " "
    elif defect == "coverage":
        official["index"] = 9
        omni["index"] = 9
    elif defect == "version":
        omni["version"] = "v1"
    elif defect == "language":
        omni["language"] = "zh"
    elif defect == "mode":
        omni["mode"] = "text"
    else:
        pass
    score_file = tmp_path / "scores.jsonl"
    score_file.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError):
        paired_quality_report(score_file, expected_pairs=1, replicates=10)
