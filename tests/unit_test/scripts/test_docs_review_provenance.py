# SPDX-License-Identifier: Apache-2.0
"""The provenance of evidence and labels; synthetic data only."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.matching import ReplayDefect
from scripts.docs_review.provenance import (
    EvidenceRef,
    LabelProvenance,
    LabelSource,
    evidence_of_report,
    evidence_problems,
    from_adjudication_notation,
    load_label_provenance,
    self_discovered_labels,
    to_adjudication_notation,
)
from scripts.docs_review.replay import ReplayCase
from tests.unit_test.scripts.test_docs_review_views import (
    HEAD,
    audit_pe,
    make_case,
    make_report,
    model,
)

PERSON = LabelSource(
    source_type="independent_human_adjudication",
    adjudication_status="final",
    decided_by="annotator-a",
)


def provenance_case() -> ReplayCase:
    return make_case("s").model_copy(
        update={
            "labeled_defects": [
                ReplayDefect(
                    defect_id="d1", file_path="docs/a.md", line_start=1, line_end=1
                )
            ]
        }
    )


@pytest.mark.parametrize(
    "ref, problem",
    [
        (
            EvidenceRef(
                kind="ci_run",
                ref="run 1",
                captured_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
            ),
            "after the cutoff",
        ),
        (EvidenceRef(kind="ci_run", ref="run 1"), "no captured_at"),
        (
            EvidenceRef(kind="cli_schema", ref="serve --help", commit_sha="c" * 40),
            "not at the case's base",
        ),
        (EvidenceRef(kind="package_manifest", ref="pyproject.toml"), "names no commit"),
        (EvidenceRef(kind="deterministic_audit", ref="audit"), "no policy version"),
    ],
    ids=[
        "CI read after the cutoff",
        "CI without a time",
        "schema of another commit",
        "manifest without a commit",
        "audit without a policy",
    ],
)
def test_evidence_a_historical_review_could_not_have_had_is_named(
    ref: EvidenceRef, problem: str
) -> None:
    problems = evidence_problems(provenance_case(), None, ref)

    assert any(problem in p for p in problems)


def test_evidence_pinned_to_the_case_and_read_before_the_cutoff_passes() -> None:
    case = provenance_case()
    refs = [
        EvidenceRef(
            kind="cli_schema", ref="serve --help", commit_sha=case.head_commit_sha
        ),
        EvidenceRef(
            kind="ci_run",
            ref="run 1",
            captured_at=datetime(2026, 11, 30, tzinfo=timezone.utc),
        ),
        EvidenceRef(
            kind="deterministic_audit", ref="audit", policy_version="2026-12-14.1"
        ),
    ]

    assert [evidence_problems(case, None, ref) for ref in refs] == [[], [], []]


def test_a_report_without_evidence_refs_is_not_recorded_never_filled_in() -> None:
    raw = json.loads(
        make_report([audit_pe(), model("OTHER", 9, "x y z w")]).model_dump_json()
    )
    raw["findings"][1]["evidence_refs"] = [
        {"kind": "deterministic_audit", "ref": "audit", "policy_version": "p"}
    ]

    records = evidence_of_report(raw)

    assert records[0] == "not_recorded"
    assert records[1][0].kind == "deterministic_audit"


def test_the_adjudication_notation_round_trips_and_keeps_every_source() -> None:
    sources = from_adjudication_notation(
        "comment:1000000001; reviewer:v-test/run-test-1; human:annotator-a"
    )

    assert [s.source_type for s in sources] == [
        "historical_human_review",
        "reviewer_discovered_candidate",
        "independent_human_adjudication",
    ]
    assert [to_adjudication_notation(s) for s in sources] == [
        "comment:1000000001",
        "reviewer:v-test/run-test-1",
        "human:annotator-a",
    ]
    with pytest.raises(ValueError, match="unknown label source"):
        from_adjudication_notation("guess:1")


def test_labels_found_only_by_the_evaluated_run_are_named() -> None:
    own = LabelSource(
        source_type="reviewer_discovered_candidate", reviewer_version="v", run_id="r1"
    )
    records = [
        LabelProvenance(
            sample_id="s", head_commit_sha=HEAD, defect_id="only-run", sources=[own]
        ),
        LabelProvenance(
            sample_id="s",
            head_commit_sha=HEAD,
            defect_id="also-human",
            sources=[own, PERSON],
        ),
    ]

    assert self_discovered_labels(records, None, "r1") == [("s", "only-run")]
    assert self_discovered_labels(records, None, "r2") == []


def test_label_provenance_must_name_labels_that_exist(tmp_path: Path) -> None:
    case = provenance_case()
    path = tmp_path / "label_sources.json"
    entry = {
        "sample_id": "s",
        "head_commit_sha": case.head_commit_sha,
        "defect_id": "d1",
        "sources": [PERSON.model_dump(mode="json")],
    }
    path.write_text(
        json.dumps({"schema_version": "label-sources/1", "labels": [entry]}),
        encoding="utf-8",
    )
    assert len(load_label_provenance(path, [case])) == 1

    entry["defect_id"] = "gone"
    path.write_text(
        json.dumps({"schema_version": "label-sources/1", "labels": [entry]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a label of the cases"):
        load_label_provenance(path, [case])


@pytest.mark.parametrize(
    "source",
    [
        LabelSource(
            source_type="ai_assisted_human_adjudication",
            decided_by="annotator-a",
            adjudication_status="final",
        ),
        LabelSource(source_type="multi_agent_blind_review", decided_by="blind-run-7"),
        LabelSource(source_type="other_verified", decided_by="annotator-b"),
        LabelSource(source_type="historical_human_review"),
        LabelSource(source_type="independent_human_adjudication"),
    ],
    ids=[
        "AI-assisted adjudication",
        "multi-agent review",
        "other verified",
        "comment without an id",
        "person without a name",
    ],
)
def test_a_source_the_notation_cannot_hold_is_refused_not_rewritten(
    source: LabelSource,
) -> None:
    # Written as human:, each would read back as an independent person's decision.
    with pytest.raises(ValueError, match="cannot be written"):
        to_adjudication_notation(source)


def test_a_reviewer_version_with_a_slash_reads_back_whole() -> None:
    source = LabelSource(
        source_type="reviewer_discovered_candidate",
        reviewer_version="v1.2/rc1",
        run_id="run-9",
    )

    text = to_adjudication_notation(source)
    (back,) = from_adjudication_notation(text)

    assert text == "reviewer:v1.2/rc1/run-9"
    assert (back.reviewer_version, back.run_id) == ("v1.2/rc1", "run-9")
    # A missing part stays missing instead of reading back as "unknown".
    (no_run,) = from_adjudication_notation(
        to_adjudication_notation(source.model_copy(update={"run_id": None}))
    )
    assert (no_run.reviewer_version, no_run.run_id) == ("v1.2/rc1", None)
    # Without a slash the whole value is still the version.
    assert from_adjudication_notation("reviewer:v-test")[0].reviewer_version == "v-test"
    # A run id with a slash could not be told apart from the version.
    with pytest.raises(ValueError, match="would not read back"):
        to_adjudication_notation(source.model_copy(update={"run_id": "a/b"}))


def test_a_time_without_a_zone_is_not_guessed_to_be_utc() -> None:
    ref = EvidenceRef(kind="ci_run", ref="run 1", captured_at=datetime(2026, 12, 2))

    with pytest.raises(ValueError, match="time zone"):
        evidence_problems(provenance_case(), None, ref)


def test_an_abbreviated_commit_of_the_case_is_pinned() -> None:
    case = provenance_case()

    def problems(commit_sha: str) -> list[str]:
        return evidence_problems(
            case,
            None,
            EvidenceRef(kind="cli_schema", ref="serve --help", commit_sha=commit_sha),
        )

    assert problems(case.head_commit_sha[:9]) == []
    assert problems(case.base_commit_sha[:7].upper()) == []
    # Too short to name one commit, or not one of the case's commits.
    assert problems(case.head_commit_sha[:6]) != []
    assert problems("c" * 9) != []


@pytest.mark.parametrize(
    "field", ["adjudication_status", "finding_id", "model_version"]
)
def test_notation_rejects_missing_metadata_on_an_otherwise_supported_source(field):
    source = LabelSource(
        source_type="independent_human_adjudication", decided_by="annotator"
    )
    metadata = "final" if field == "adjudication_status" else "recorded"
    with pytest.raises(ValueError, match="would not read back"):
        to_adjudication_notation(source.model_copy(update={field: metadata}))
