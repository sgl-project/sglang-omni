"""Export a frozen replay dataset as a workbook for people to read.

The workbook is generated from the case files and their manifest; nothing
reads it back. openpyxl is needed only for this export and is imported
when the export runs, so the benchmark itself does not depend on it.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.replay import (
    ReplayCase,
    dataset_fingerprint,
    load_cases,
    manifest_path,
)

SPLIT_NAMES = {"calibration": "dev", "held_out": "holdout"}
ORIGIN_NAMES = {
    "human_review": "Historical human review",
    "automated_review": "Historical automated review",
    "review_reply": "Review reply",
    "adjudicated_finding": "Benchmark adjudication of a reviewer finding",
    "regression_probe": "Regression probe",
    "control_verification": "Control verification",
    "integrity_review": "Ground-truth integrity review",
}


def label_origin(defect: ReplayDefect) -> str:
    """The recorded origin, or the one the label id implies for older labels."""
    if defect.origin is not None:
        return ORIGIN_NAMES[defect.origin]
    elif defect.defect_id.startswith("f"):
        return ORIGIN_NAMES["adjudicated_finding"]
    elif defect.defect_id.startswith("p"):
        return ORIGIN_NAMES["regression_probe"]
    elif defect.defect_id.startswith("c"):
        return ORIGIN_NAMES["human_review"]
    else:
        return "Original trial"


def summary_rows(
    cases: list[ReplayCase],
    manifest: dict[str, object],
    excluded: list[dict[str, object]],
) -> list[tuple[str, object]]:
    defects = [d for c in cases for d in c.defects]
    return [
        ("Benchmark Version", manifest.get("version", "unversioned")),
        (
            "Dataset Fingerprint",
            str(manifest.get("cases_sha256") or dataset_fingerprint(cases))[:12],
        ),
        ("Frozen At", manifest.get("frozen_at", "not frozen")),
        ("Annotation Protocol", manifest.get("annotation_protocol", "")),
        ("Scoring Protocol", manifest.get("scoring_protocol", "")),
        ("Total Cases", len(cases)),
        ("Unique PRs", len({c.pull_request_number for c in cases})),
        ("Dev Cases", sum(c.split == "calibration" for c in cases)),
        ("Holdout Cases", sum(c.split == "held_out" for c in cases)),
        ("Defect-bearing Cases", sum(bool(c.defects) for c in cases)),
        ("Cases Without Defect Labels", sum(not c.defects for c in cases)),
        ("Total Defect Labels", len(defects)),
        ("Total Nit Labels", sum(len(c.nits) for c in cases)),
        (
            "Skip Labels",
            sum(1 for c in cases for d in c.labeled_defects if d.kind == "skip"),
        ),
        (
            "Defects With Additional Anchors",
            sum(bool(d.additional_anchors) for d in defects),
        ),
        ("Excluded Cases", len(excluded)),
    ]


def export_workbook(
    cases_path: Path,
    output: Path,
    excluded_path: Path | None = None,
    history_paths: list[Path] | None = None,
) -> int:
    """Write Summary, Cases, Ground Truth, Adjudication History and Excluded sheets."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
    except ImportError as error:
        raise RuntimeError(
            "export-xlsx needs openpyxl: pip install openpyxl"
        ) from error
    cases = load_cases(cases_path)
    manifest_file = manifest_path(cases_path)
    manifest: dict[str, object] = (
        json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest_file.exists()
        else {}
    )
    if manifest and manifest.get("cases_sha256") != dataset_fingerprint(cases):
        raise ValueError(
            "the cases do not match their manifest; freeze before exporting"
        )
    else:
        pass
    excluded: list[dict[str, object]] = (
        json.loads(excluded_path.read_text(encoding="utf-8")) if excluded_path else []
    )
    history: list[dict[str, object]] = []
    for path in history_paths or []:
        history.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    workbook = Workbook()
    workbook.remove(workbook.active)

    def sheet(title: str, header: list[str], rows: list[list[object]]) -> None:
        worksheet = workbook.create_sheet(title)
        worksheet.append(header)
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
        for row in rows:
            worksheet.append(row)
        for row in worksheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        worksheet.freeze_panes = "B2"
        worksheet.auto_filter.ref = worksheet.dimensions

    ordered = sorted(cases, key=lambda c: (c.pull_request_number, c.sample_id))
    sheet(
        "Summary",
        ["Field", "Value"],
        [list(row) for row in summary_rows(cases, manifest, excluded)],
    )
    sheet(
        "Cases",
        [
            "Sample ID",
            "PR Number",
            "Base SHA",
            "Head SHA",
            "Dev / Holdout",
            "Tags",
            "Defect Count",
            "Nit Count",
            "Review Cutoff",
        ],
        [
            [
                c.sample_id,
                c.pull_request_number,
                c.base_commit_sha,
                c.head_commit_sha,
                SPLIT_NAMES[c.split],
                ", ".join(c.tags),
                len(c.defects),
                len(c.nits),
                c.review_cutoff_time.isoformat(),
            ]
            for c in ordered
        ],
    )
    sheet(
        "Ground Truth",
        [
            "Sample ID",
            "Label ID",
            "Kind",
            "Rule",
            "File",
            "Start Line",
            "End Line",
            "Additional Anchors",
            "Note",
            "Origin",
            "Source",
        ],
        [
            [
                c.sample_id,
                d.defect_id,
                d.kind,
                d.rule_id or "",
                d.file_path,
                d.line_start,
                d.line_end,
                "; ".join(
                    f"{a.file_path}:{a.line_start}-{a.line_end}"
                    for a in d.additional_anchors
                ),
                d.note,
                label_origin(d),
                d.source,
            ]
            for c in ordered
            for d in c.labeled_defects
        ],
    )
    sheet(
        "Adjudication History",
        sorted({key for entry in history for key in entry}) or ["(no history given)"],
        [
            [
                (
                    json.dumps(entry.get(key), ensure_ascii=False)
                    if isinstance(entry.get(key), (dict, list))
                    else entry.get(key)
                )
                for key in sorted({k for e in history for k in e})
            ]
            for entry in history
        ],
    )
    sheet(
        "Excluded",
        ["Sample ID", "PR Number", "Status", "Reason"],
        [
            [
                e.get("sample_id"),
                e.get("pull_request_number"),
                e.get("status"),
                e.get("reason"),
            ]
            for e in excluded
        ],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    return len(cases)
