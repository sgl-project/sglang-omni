# SPDX-License-Identifier: Apache-2.0
"""Recompute frozen paired VoxCPM quality statistics without rescoring audio."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ScoreRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    sample_id: str
    version: Literal["v1", "v15", "v2"]
    language: Literal["en", "zh"]
    mode: Literal["text", "continuation", "isolated"]
    index: int
    implementation: Literal["official", "omni"]
    metric: Literal["asr", "similarity"]
    status: Literal["success"]
    errors: int | None = Field(default=None, ge=0)
    reference_units: int | None = Field(default=None, gt=0)
    reference_normalized: str | None = None
    similarity: float | None = Field(default=None, ge=-1, le=1)


@dataclass(kw_only=True)
class QualityResult:
    sample_pairs: int
    metric: str
    replicates: int
    bootstrap_seed: int
    difference: float
    ci95: tuple[float, float]
    threshold: float
    point_within_limit: bool
    interval_within_limit: bool
    acceptance_complete: bool = False


def paired_quality_report(
    score_file: Path,
    *,
    expected_pairs: int,
    first_index: int = 8,
    replicates: int = 10000,
    bootstrap_seed: int = 20261119,
    expected_cell: tuple[str, str, str, str] | None = None,
) -> QualityResult:
    if expected_pairs < 1 or replicates < 1 or first_index < 0:
        raise ValueError(
            "pair/replicate counts must be positive and first index nonnegative"
        )
    else:
        pass
    pairs: dict[int, dict[str, ScoreRecord]] = {}
    cell_identity: tuple[str, str, str] | None = None
    for line_number, line in enumerate(
        score_file.read_bytes().splitlines(keepends=True), 1
    ):
        if not line.endswith(b"\n"):
            raise ValueError(f"Truncated score record at line {line_number}")
        else:
            pass
        score = ScoreRecord.model_validate_json(line)
        identity = (score.version, score.language, score.mode)
        if expected_cell is not None and (*identity, score.metric) != expected_cell:
            raise ValueError("Score record does not match the expected matrix cell")
        else:
            pass
        if cell_identity is None:
            cell_identity = identity
        elif cell_identity != identity:
            raise ValueError("Mixed version/language/mode cells in score file")
        else:
            pass
        if score.mode == "isolated" and score.version != "v2":
            raise ValueError("Isolated reference is only a declared VoxCPM2 mode")
        elif score.metric == "similarity" and score.mode == "text":
            raise ValueError(
                "Text-only cells have no declared speaker-reference metric"
            )
        else:
            pass
        pair = pairs.setdefault(score.index, {})
        if score.implementation in pair:
            raise ValueError(
                f"Duplicate scored index/implementation at line {line_number}"
            )
        else:
            pair[score.implementation] = score
    if set(pairs) != set(range(first_index, first_index + expected_pairs)):
        raise ValueError("Score indices do not match the frozen expected coverage")
    else:
        pass
    ordered_pairs = list(pairs.values())
    metric: str | None = None
    sample_ids: set[str] = set()
    official_values: list[tuple[float, int]] = []
    omni_values: list[tuple[float, int]] = []
    for pair in ordered_pairs:
        if set(pair) != {"official", "omni"}:
            raise ValueError("Unpaired scoring records")
        else:
            pass
        official = pair["official"]
        omni = pair["omni"]
        if official.sample_id != omni.sample_id or official.sample_id in sample_ids:
            raise ValueError("Mismatched or duplicate paired sample identities")
        else:
            sample_ids.add(official.sample_id)
        if metric is None:
            metric = official.metric
        else:
            pass
        if official.metric != metric or omni.metric != metric:
            raise ValueError("Mixed metrics in score file")
        elif metric == "asr":
            if (
                official.reference_normalized is None
                or not official.reference_normalized.strip()
                or omni.reference_normalized is None
                or not omni.reference_normalized.strip()
            ):
                raise ValueError("Missing or empty ASR reference text")
            else:
                pass
            if (
                official.reference_units != omni.reference_units
                or official.reference_normalized != omni.reference_normalized
            ):
                raise ValueError("Paired ASR references differ")
            else:
                pass
            if (
                official.errors is None
                or omni.errors is None
                or official.reference_units is None
                or omni.reference_units is None
            ):
                raise ValueError("Missing ASR counts")
            else:
                official_values.append((official.errors, official.reference_units))
                omni_values.append((omni.errors, omni.reference_units))
        else:
            if official.similarity is None or omni.similarity is None:
                raise ValueError("Missing speaker similarity")
            else:
                official_values.append((official.similarity, 1))
                omni_values.append((omni.similarity, 1))
    official_array = np.asarray(official_values, dtype=np.float64)
    omni_array = np.asarray(omni_values, dtype=np.float64)
    scale = 100.0 if metric == "asr" else 1.0
    threshold = 0.5 if metric == "asr" else -0.01
    official_total = official_array.sum(axis=0)
    omni_total = omni_array.sum(axis=0)
    difference = float(
        (omni_total[0] / omni_total[1] - official_total[0] / official_total[1]) * scale
    )
    generator = np.random.default_rng(bootstrap_seed)
    differences: list[float] = []
    for _ in range(replicates):
        indices = generator.integers(0, expected_pairs, expected_pairs)
        official_total = official_array[indices].sum(axis=0)
        omni_total = omni_array[indices].sum(axis=0)
        differences.append(
            float(
                (omni_total[0] / omni_total[1] - official_total[0] / official_total[1])
                * scale
            )
        )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return QualityResult(
        sample_pairs=expected_pairs,
        metric=str(metric),
        replicates=replicates,
        bootstrap_seed=bootstrap_seed,
        difference=difference,
        ci95=(float(lower), float(upper)),
        threshold=threshold,
        point_within_limit=(
            difference <= threshold if metric == "asr" else difference >= threshold
        ),
        interval_within_limit=bool(
            upper <= threshold if metric == "asr" else lower >= threshold
        ),
    )


@dataclass(kw_only=True)
class QualityMatrix:
    results: dict[str, QualityResult]
    problems: list[str]
    expected_cells: int = 22
    acceptance_complete: bool = False


def quality_matrix_report(
    score_root: Path,
    *,
    streaming: bool = False,
    replicates: int = 10000,
    english_pairs: int = 1080,
    chinese_pairs: int = 2012,
) -> QualityMatrix:
    matrix = QualityMatrix(results={}, problems=[])
    for version in ("v1", "v15", "v2"):
        modes = (
            ("text", "continuation", "isolated")
            if version == "v2"
            else ("text", "continuation")
        )
        for language, count in (("en", english_pairs), ("zh", chinese_pairs)):
            for mode in modes:
                metrics = ("asr",) if mode == "text" else ("asr", "similarity")
                for metric in metrics:
                    cell = f"{version}/{language}/{mode}/{metric}"
                    score_file = (
                        score_root
                        / version
                        / language
                        / mode
                        / f"{metric}-scores.jsonl"
                    )
                    try:
                        matrix.results[cell] = paired_quality_report(
                            score_file,
                            expected_pairs=32 if streaming else count,
                            replicates=replicates,
                            expected_cell=(version, language, mode, metric),
                        )
                    except (OSError, ValueError) as error:
                        matrix.problems.append(
                            f"{cell}: {type(error).__name__}: {error}"
                        )
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_file", type=Path, nargs="?")
    parser.add_argument("--expected-pairs", type=int)
    parser.add_argument("--score-root", type=Path)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.score_root is not None:
        if arguments.score_file is not None or arguments.expected_pairs is not None:
            parser.error(
                "matrix mode cannot be combined with a score file or expected pairs"
            )
        else:
            pass
        matrix = quality_matrix_report(
            arguments.score_root, streaming=arguments.streaming
        )
        arguments.output.write_text(json.dumps(asdict(matrix), indent=2) + "\n")
        print(json.dumps(asdict(matrix), indent=2))
        return int(
            bool(matrix.problems)
            or len(matrix.results) != matrix.expected_cells
            or any(
                not result.point_within_limit or not result.interval_within_limit
                for result in matrix.results.values()
            )
        )
    elif (
        arguments.score_file is None
        or arguments.expected_pairs is None
        or arguments.streaming
    ):
        parser.error(
            "single-cell mode requires a score file and expected pairs without --streaming"
        )
    else:
        pass
    result = paired_quality_report(
        arguments.score_file, expected_pairs=arguments.expected_pairs
    )
    arguments.output.write_text(json.dumps(asdict(result), indent=2) + "\n")
    print(json.dumps(asdict(result), indent=2))
    return int(not result.point_within_limit or not result.interval_within_limit)


if __name__ == "__main__":
    raise SystemExit(main())
