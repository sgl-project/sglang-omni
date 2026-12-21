# SPDX-License-Identifier: Apache-2.0
"""Where evidence and labels come from, kept apart from who reported a finding.

- Evidence source: what a finding rests on (a repository file, a CI run, a
  package manifest, a CLI schema, the deterministic audit's output). A model
  finding that cites the audit's output is still the model's finding.
- Label source: where a ground-truth label comes from and how it was
  decided. One label may have several sources: every reviewer run and
  person that found the same defect is kept, and the label still counts once.

Saved reports do not record evidence sources; they are read when a report
has them (evidence_refs on a finding) and reported as not recorded
otherwise, never reconstructed.

A label source can be written in the private benchmark's adjudication
notation (human:<reviewer>, comment:<review comment id>,
reviewer:<version>/<run id>, several separated by ";").
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from scripts.docs_review.replay import ReplayCase

EvidenceKind = Literal[
    "repository_file",
    "pull_request_text",
    "ci_run",
    "package_manifest",
    "cli_schema",
    "deterministic_audit",
    "other_tool",
]
LabelSourceType = Literal[
    "historical_human_review",
    "independent_human_adjudication",
    "ai_assisted_human_adjudication",
    "reviewer_discovered_candidate",
    "multi_agent_blind_review",
    "other_verified",
]
AdjudicationStatus = Literal["final", "proposed", "pending", "rejected"]
PROVENANCE_SCHEMA = "label-sources/1"


class EvidenceRef(BaseModel):
    """One piece of evidence a finding or a label rests on.

    commit_sha pins repository content; captured_at is when an external
    record (a CI run, a published package) was read; tool names what produced
    it, and policy_version the audit policy when the kind is
    deterministic_audit.
    """

    kind: EvidenceKind
    ref: str = Field(min_length=1)
    commit_sha: str | None = None
    captured_at: datetime | None = None
    fingerprint: str | None = None
    tool: str | None = None
    policy_version: str | None = None


class LabelSource(BaseModel):
    """One way a label was found or decided."""

    source_type: LabelSourceType
    ref: str = ""
    reviewer_version: str | None = None
    model_version: str | None = None
    run_id: str | None = None
    finding_id: str | None = None
    finding_source: (
        Literal["model_reviewer", "deterministic_audit", "unknown"] | None
    ) = None
    policy_version: str | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)
    adjudication_status: AdjudicationStatus = "pending"
    decided_by: str = ""
    decided_at: datetime | None = None


class LabelProvenance(BaseModel):
    """Every source of one label of one case revision, oldest first."""

    sample_id: str
    head_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    defect_id: str
    sources: list[LabelSource] = Field(min_length=1)


def evidence_problems(
    case: ReplayCase, merge_base: str | None, ref: EvidenceRef
) -> list[str]:
    """Why a piece of evidence could not have been available to a review at the case's cutoff."""
    problems: list[str] = []
    pinned = {case.base_commit_sha, case.head_commit_sha} | (
        {merge_base} if merge_base else set()
    )
    if ref.captured_at is not None and ref.captured_at > case.review_cutoff_time:
        problems.append(
            f"{ref.kind} {ref.ref} was read at {ref.captured_at.isoformat()}, after "
            f"the cutoff {case.review_cutoff_time.isoformat()}"
        )
    else:
        pass
    if ref.kind in ("repository_file", "cli_schema", "package_manifest"):
        if ref.commit_sha is None:
            problems.append(f"{ref.kind} {ref.ref} names no commit")
        elif ref.commit_sha not in pinned:
            problems.append(
                f"{ref.kind} {ref.ref} is read at {ref.commit_sha[:9]}, not at the "
                "case's base, head or merge base"
            )
        else:
            pass
    elif ref.kind == "ci_run" and ref.captured_at is None:
        problems.append(
            f"ci_run {ref.ref} has no captured_at, so its cutoff cannot be checked"
        )
    elif ref.kind == "deterministic_audit" and not ref.policy_version:
        problems.append(f"deterministic_audit {ref.ref} names no policy version")
    else:
        pass
    return problems


EvidenceRecord = list[EvidenceRef] | Literal["not_recorded"]


def evidence_of_report(raw_report: dict[str, object]) -> list[EvidenceRecord]:
    """The evidence sources of every finding of a raw report.json: its evidence_refs, or not_recorded."""
    findings = raw_report.get("findings")
    if not isinstance(findings, list):
        raise ValueError("the report has no findings list")
    else:
        pass
    adapter = TypeAdapter(list[EvidenceRef])
    records: list[EvidenceRecord] = []
    for finding in findings:
        refs = finding.get("evidence_refs") if isinstance(finding, dict) else None
        if refs is None:
            records.append("not_recorded")
        else:
            records.append(adapter.validate_python(refs))
    return records


def to_adjudication_notation(source: LabelSource) -> str:
    """The private benchmark's finding_source notation for one source."""
    if source.source_type == "reviewer_discovered_candidate":
        return f"reviewer:{source.reviewer_version or 'unknown'}/{source.run_id or 'unknown'}"
    elif source.source_type == "historical_human_review" and source.ref:
        return f"comment:{source.ref}"
    else:
        return f"human:{source.decided_by or source.ref or 'unknown'}"


def from_adjudication_notation(text: str) -> list[LabelSource]:
    """Label sources from the private benchmark's finding_source column; every part is kept."""
    sources: list[LabelSource] = []
    for part in (piece.strip() for piece in text.split(";")):
        if not part:
            continue
        else:
            kind, _, value = part.partition(":")
        if kind == "reviewer":
            version, _, run_id = value.partition("/")
            sources.append(
                LabelSource(
                    source_type="reviewer_discovered_candidate",
                    reviewer_version=version or None,
                    run_id=run_id or None,
                )
            )
        elif kind == "comment":
            sources.append(
                LabelSource(source_type="historical_human_review", ref=value)
            )
        elif kind == "human":
            sources.append(
                LabelSource(
                    source_type="independent_human_adjudication", decided_by=value
                )
            )
        else:
            raise ValueError(f"unknown label source {part!r}")
    return sources


def self_discovered_labels(
    provenance: list[LabelProvenance],
    reviewer_version: str | None,
    run_id: str | None,
) -> list[tuple[str, str]]:
    """Labels a reviewer run found itself, which must stay out of that run's held-out score.

    A label counts as the run's own when its only sources are that reviewer
    version or that run; a label that a person or another source also found
    is kept.
    """
    own: list[tuple[str, str]] = []
    for record in provenance:
        is_own = [
            source.source_type == "reviewer_discovered_candidate"
            and (
                (run_id is not None and source.run_id == run_id)
                or (
                    reviewer_version is not None
                    and source.reviewer_version == reviewer_version
                )
            )
            for source in record.sources
        ]
        if all(is_own):
            own.append((record.sample_id, record.defect_id))
        else:
            pass
    return own


def load_label_provenance(path: Path, cases: list[ReplayCase]) -> list[LabelProvenance]:
    """label_sources.json, checked against the cases: every entry names a label that exists."""
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != PROVENANCE_SCHEMA:
        raise ValueError(f"{path}: expected schema_version {PROVENANCE_SCHEMA}")
    else:
        records = TypeAdapter(list[LabelProvenance]).validate_python(raw.get("labels"))
    labels = {
        (case.sample_id, case.head_commit_sha, defect.defect_id)
        for case in cases
        for defect in case.labeled_defects
    }
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        key = (record.sample_id, record.head_commit_sha, record.defect_id)
        if key not in labels:
            raise ValueError(
                f"{path}: {record.sample_id} {record.defect_id} is not a label of the cases"
            )
        elif key in seen:
            raise ValueError(
                f"{path}: {record.sample_id} {record.defect_id} is listed twice"
            )
        else:
            seen.add(key)
    return records
