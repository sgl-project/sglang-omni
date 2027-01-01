# SPDX-License-Identifier: Apache-2.0
"""Finding sources and the evaluation views, on synthetic saved runs only."""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.docs_review import matching as matching_module
from scripts.docs_review import sources as source_module
from scripts.docs_review.adjudicate import Judgement
from scripts.docs_review.audit_labels import AuditLabel, AuditLabelSet
from scripts.docs_review.collect import review_input_sha256
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    MatchQuestion,
    ReplayDefect,
    ScoringProtocol,
    finding_key,
    load_match_decisions,
)
from scripts.docs_review.models import Finding, ModelSettings, Report, ReviewChanges
from scripts.docs_review.provenance import LabelSource
from scripts.docs_review.replay import (
    ReplayCase,
    build_request,
    rescore_run,
    score_report,
    write_match_files,
)
from scripts.docs_review.sources import (
    AuditRerun,
    SourceRecords,
    recover_by_marker,
    recover_case_sources,
    recover_run_sources,
)
from scripts.docs_review.views import (
    PENDING_KINDS,
    DuplicateGroup,
    DuplicateQuestion,
    PendingQuestion,
    ViewCase,
    ViewFigures,
    check_same_denominators,
    load_duplicate_groups,
    render_views,
    resolve_scoring_protocol,
    score_view_case,
    score_views,
)
from scripts.review_docs import main
from tests.unit_test.fixtures.docs_review_views import (
    BASE,
    GUIDE,
    HEAD,
    PORT_CLAIM,
    PORT_NOTE,
    THRESHOLDS,
    audit_cc,
    audit_pe,
    figure,
    finding,
    make_case,
    make_report,
    model,
    port_label,
    write_run,
)


def counts(f: ViewFigures) -> tuple[int | None, int | None, int | None]:
    return (f.true_positive_count, f.false_positive_count, f.false_negative_count)


# Sources


def test_the_audit_prefix_and_the_model_findings_are_told_apart() -> None:
    findings = [
        audit_cc(),
        audit_pe(),
        model("PERFORMANCE_EVIDENCE", 9, "No benchmark backs the 2x claim."),
    ]

    records = recover_by_marker(findings)

    assert [r.finding_source for r in records] == [
        "deterministic_audit",
        "deterministic_audit",
        "model_reviewer",
    ]
    assert {r.method for r in records} == {"marker"}
    # The rule id alone could not have told the two PERFORMANCE_EVIDENCE apart.
    assert records[1].rule_id == records[2].rule_id


@pytest.mark.parametrize(
    "findings",
    [
        # An audit-shaped finding after a model finding is not in the prefix.
        [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
        # A leading introduced finding under a rule the audit never reports.
        [finding("DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="introduced")],
        # A marker neither part of the reviewer writes.
        [finding("DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="worsened")],
    ],
    ids=[
        "introduced after a model finding",
        "introduced under a model rule",
        "other marker",
    ],
)
def test_a_finding_the_marker_cannot_place_is_unknown(findings: list[Finding]) -> None:
    records = recover_by_marker(findings)

    assert records[-1].finding_source == "unknown"
    assert records[-1].method is None
    assert records[-1].reason


def test_a_native_source_field_wins_and_evidence_does_not_change_it(
    tmp_path: Path,
) -> None:
    raw = json.loads(
        make_report(
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
        ).model_dump_json()
    )
    raw["findings"][0]["finding_source"] = "deterministic_audit"
    # A model finding whose evidence came from the audit tool is still the model's.
    raw["findings"][1]["finding_source"] = "model_reviewer"
    raw["findings"][1]["evidence_refs"] = [{"kind": "deterministic_audit"}]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    case = recover_case_sources("s", path)

    assert [(f.finding_source, f.method) for f in case.findings] == [
        ("deterministic_audit", "native"),
        ("model_reviewer", "native"),
    ]


def raw_report(
    findings: list[Finding], natives: list[str | None], complete: bool = True
) -> dict[str, object]:
    """A saved report whose findings carry these finding_source fields; None leaves one out."""
    raw = json.loads(make_report(findings, complete=complete).model_dump_json())
    for item, native in zip(raw["findings"], natives, strict=True):
        if native is not None:
            item["finding_source"] = native
        else:
            pass
    return raw


def write_with_natives(
    tmp_path: Path, findings: list[Finding], natives: list[str | None]
) -> Path:
    """A saved report whose findings carry these finding_source fields; None leaves one out."""
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw_report(findings, natives)), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "findings, natives, expected",
    [
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["model_reviewer", None],
            [("model_reviewer", "native"), ("model_reviewer", "marker")],
        ),
        (
            [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
            ["model_reviewer", None],
            [("model_reviewer", "native"), ("unknown", None)],
        ),
        (
            [audit_cc(), audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["deterministic_audit", None, None],
            [
                ("deterministic_audit", "native"),
                ("deterministic_audit", "marker"),
                ("model_reviewer", "marker"),
            ],
        ),
    ],
    ids=[
        "an audit-shaped model finding keeps its field",
        "after a native model finding the audit's run is over",
        "a native audit finding continues the audit's run",
    ],
)
def test_only_findings_without_a_native_source_are_placed_by_the_marker(
    tmp_path: Path,
    findings: list[Finding],
    natives: list[str | None],
    expected: list[tuple[str, str | None]],
) -> None:
    """One finding without a source field once sent the whole report to the marker, which relabeled an explicit model finding as the audit's."""
    case = recover_case_sources("s", write_with_natives(tmp_path, findings, natives))

    assert [(r.finding_source, r.method) for r in case.findings] == expected


@pytest.mark.parametrize(
    "findings, natives, rerun_findings, status, execution",
    [
        (
            [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
            ["model_reviewer", "deterministic_audit"],
            [audit_pe()],
            "matched",
            {"executed_with_findings": 1},
        ),
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["deterministic_audit", "model_reviewer"],
            [],
            "differs",
            {"unconfirmed": 1},
        ),
    ],
    ids=["audit findings after the model's", "the re-run differs"],
)
def test_an_audit_rerun_never_overrides_native_sources(
    tmp_path: Path,
    findings: list[Finding],
    natives: list[str],
    rerun_findings: list[Finding],
    status: str,
    execution: dict[str, int],
) -> None:
    """The re-run was compared with the leading findings, not those attributed to the audit, and a differing re-run made native model findings unknown."""
    case = make_case("s")
    run = tmp_path / "run"
    write_run(run, [(case, make_report([]))])
    (run / "s/report.json").write_bytes(
        write_with_natives(tmp_path, findings, natives).read_bytes()
    )
    sources = recover_run_sources(
        run,
        ["s"],
        audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
            findings=rerun_findings, input_hash_check="matched"
        ),
    )

    assert sources.cases[0].audit_rerun == status
    assert [f.finding_source for f in sources.cases[0].findings] == natives
    result = score_views(
        [case],
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=sources,
        audit_labels=sample_audit_labels([case]),
        allow_partial_audit=True,
    )
    # The model's finding is scored either way; only the audit's execution depends on the re-run.
    assert counts(figure(result.figures, "model_only", "held_out")) == (1, 0, 0)
    assert result.audit_execution == execution


def test_an_unrecognized_native_source_is_unknown(tmp_path: Path) -> None:
    raw = json.loads(make_report([audit_pe()]).model_dump_json())
    raw["findings"][0]["source"] = "someone"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    [record] = recover_case_sources("s", path).findings

    assert record.finding_source == "unknown"


@pytest.mark.parametrize(
    "rerun, status, method, source",
    [
        (
            AuditRerun(findings=[audit_pe()], input_hash_check="matched"),
            "matched",
            "audit_rerun",
            "deterministic_audit",
        ),
        (
            AuditRerun(findings=[audit_pe()]),
            "prefix_matched",
            "marker",
            "deterministic_audit",
        ),
        (
            AuditRerun(findings=[], input_hash_check="matched"),
            "differs",
            None,
            "unknown",
        ),
        (
            AuditRerun(reason="policy differs"),
            "not_comparable",
            "marker",
            "deterministic_audit",
        ),
    ],
    ids=[
        "reproduced",
        "reproduced without a hash check",
        "not reproduced",
        "not comparable",
    ],
)
def test_the_audit_rerun_confirms_or_withdraws_the_marker(
    tmp_path: Path,
    rerun: AuditRerun,
    status: str,
    method: str | None,
    source: str,
) -> None:
    path = tmp_path / "report.json"
    path.write_text(
        make_report(
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
        ).model_dump_json(),
        encoding="utf-8",
    )

    case = recover_case_sources("s", path, lambda report: rerun)

    assert case.audit_rerun == status
    assert (case.findings[0].method, case.findings[0].finding_source) == (
        method,
        source,
    )


def test_recovering_sources_never_changes_the_saved_report(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_pe()]))])
    before = hashlib.sha256((run / "s/report.json").read_bytes()).hexdigest()

    records = recover_run_sources(run, ["s"])
    score_views([case], run, THRESHOLDS, LINES_V1, source_records=records)

    assert hashlib.sha256((run / "s/report.json").read_bytes()).hexdigest() == before
    assert records.cases[0].report_sha256 == before
    assert records.run_id == "synthetic-run"


def test_source_records_of_another_report_are_refused(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_pe()]))])
    records = recover_run_sources(run, ["s"])
    (run / "s/report.json").write_text(
        make_report([audit_pe(), audit_cc()]).model_dump_json(), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="report_sha256 differs"):
        score_views([case], run, THRESHOLDS, LINES_V1, source_records=records)


def test_a_case_missing_from_the_source_records_is_unknown_not_guessed(
    tmp_path: Path,
) -> None:
    case = make_case("s")
    run = write_run(
        tmp_path / "run",
        [(case, make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]))],
    )

    result = score_views(
        [case], run, THRESHOLDS, LINES_V1, source_records=SourceRecords()
    )

    model_only = figure(result.figures, "model_only", "held_out")
    assert model_only.unknown_source_finding_count == 1
    # The case leaves model_only as a whole: its label is no miss of the model.
    assert counts(model_only) == (0, 0, 0)
    assert (model_only.effective_case_count, model_only.excluded_by_reason) == (
        0,
        {"unknown source": 1},
    )
    assert result.cases[0]["views"]["model_only"] == {  # type: ignore[index]
        "excluded": "unknown source: 1 findings could not be attributed",
        "unknown_source": [finding_key(model("DOCS_MATCH_CODE", 5, PORT_CLAIM))],
    }
    # legacy scores every finding whatever its source, as the published figures did.
    assert counts(figure(result.figures, "legacy", "held_out")) == (1, 0, 0)


# Views


def test_legacy_equals_rescore_and_the_views_split_the_sources(tmp_path: Path) -> None:
    hit = make_case("hit")
    clean = make_case("clean", labels=[], split="calibration")
    reports: list[tuple[ReplayCase, Report | dict[str, object]]] = [
        (
            hit,
            make_report(
                [audit_cc(), audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
            ),
        ),
        (
            clean,
            make_report(
                [audit_pe(), model("PERFORMANCE_EVIDENCE", 9, "No benchmark backs it.")]
            ),
        ),
    ]
    run = write_run(tmp_path / "run", reports)

    for scoring in (LINES_V1, EVIDENCE_V2):
        rescored = rescore_run(
            [hit, clean],
            run,
            tmp_path / f"rescored-{scoring}",
            THRESHOLDS,
            scoring=scoring,
        )
        views = score_views([hit, clean], run, THRESHOLDS, scoring)
        legacy = figure(views.figures, "legacy", "total")
        assert counts(legacy) == (
            rescored.evaluation.true_positive_count,
            rescored.evaluation.false_positive_count,
            rescored.evaluation.false_negative_count,
        )
    views = score_views([hit, clean], run, THRESHOLDS, LINES_V1)
    assert counts(figure(views.figures, "legacy", "total")) == (1, 3, 0)
    # The model's own PERFORMANCE_EVIDENCE stays a false positive; the audit's two leave.
    assert counts(figure(views.figures, "model_only", "total")) == (1, 1, 0)
    assert figure(views.figures, "model_only", "total").out_of_scope_finding_count == 3


def test_audit_only_reports_counts_and_no_metric_without_audit_labels(
    tmp_path: Path,
) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_cc(), audit_pe()]))])

    audit = figure(
        score_views([case], run, THRESHOLDS, LINES_V1).figures, "audit_only", "held_out"
    )

    assert counts(audit) == (None, None, None)
    for value in (
        audit.precision,
        audit.recall,
        audit.f1,
        audit.false_positives_per_case,
    ):
        assert value.value == "not_computable"
        assert "audit" in value.reason
    assert audit.finding_count_by_source == {"deterministic_audit": 2}


def test_checklist_findings_are_out_of_scope_or_pending_never_false_positives(
    tmp_path: Path,
) -> None:
    case = make_case("s")
    model_checklist = model(
        "CONTRIBUTOR_CHECKLIST",
        3,
        "The pull request misses the CONTRIBUTING.md checklist.",
    )
    run = write_run(
        tmp_path / "run", [(case, make_report([audit_cc(), model_checklist]))]
    )

    views = score_views([case], run, THRESHOLDS, LINES_V1)

    f = figure(views.figures, "model_only", "held_out")
    assert counts(f) == (0, 0, 1)
    assert (f.out_of_scope_finding_count, f.pending_scope_finding_count) == (1, 1)
    # legacy ignores both by the case's ignored_rule_ids, as before.
    assert counts(figure(views.figures, "legacy", "held_out")) == (0, 0, 1)


def test_two_sources_on_one_defect_count_once(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(
        tmp_path / "run",
        [
            (
                case,
                make_report(
                    [
                        model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
                        model(
                            "API_CONTRACT",
                            5,
                            "Port 8000 in the guide, 8080 in the server.",
                        ),
                    ]
                ),
            )
        ],
    )

    views = score_views([case], run, THRESHOLDS, LINES_V1)

    assert counts(figure(views.figures, "model_only", "held_out")) == (1, 0, 0)


@pytest.mark.parametrize("reverse_labels", [False, True])
@pytest.mark.parametrize("scoring", [EVIDENCE_V2, LINES_V1])
def test_conflicting_duplicate_credit_needs_one_defect(
    tmp_path: Path, reverse_labels: bool, scoring: ScoringProtocol
) -> None:
    """A confirmed group could receive credit for every distinct defect it touched."""
    host = port_label().model_copy(
        update={"defect_id": "host", "line_start": 6, "line_end": 6}
    )
    labels = [host, port_label()] if reverse_labels else [port_label(), host]
    case = make_case("s", labels)
    port, repeated = [model("DOCS_MATCH_CODE", line, PORT_CLAIM) for line in (5, 6)]
    third = model("DOCS_MATCH_CODE", 5, PORT_CLAIM + " Correct this.")
    members = [port, repeated, third]
    group = DuplicateGroup(
        group_id="port-group",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=[finding_key(finding) for finding in members],
        status="confirmed",
        decided_by="reviewer",
    )
    for index, findings in enumerate(itertools.permutations(members)):
        run = write_run(tmp_path / str(index), [(case, make_report(list(findings)))])
        result = score_views([case], run, THRESHOLDS, scoring, duplicate_groups=[group])
        assert counts(figure(result.figures, "model_only", "held_out")) == (0, 1, 2)
        assert counts(figure(result.figures, "legacy", "held_out")) == (2, 0, 0)
        assert {question.finding_id for question in result.model_only_questions} == set(
            group.finding_ids
        )
        for question in result.model_only_questions:
            assert question.ambiguity == "duplicate_conflict"
            assert {label.defect_id for label in question.labels} == {"port", "host"}
            assert question.group == group
            assert question.match.defect_id in {"port", "host"}
        for status in ("candidate", "rejected"):
            separate = score_views(
                [case],
                run,
                THRESHOLDS,
                scoring,
                duplicate_groups=[group.model_copy(update={"status": status})],
            )
            assert counts(figure(separate.figures, "model_only", "held_out")) == (
                2,
                0,
                0,
            )
            assert not separate.model_only_questions
    if scoring == EVIDENCE_V2:
        answers = tmp_path / "decisions.json"
        answers.write_text(
            json.dumps(
                [
                    question.model_dump(mode="json")
                    | {"decision": "port", "decided_by": "reviewer"}
                    for question in result.model_only_questions
                ]
            ),
            encoding="utf-8",
        )
        resolved = score_views(
            [case],
            run,
            THRESHOLDS,
            scoring,
            duplicate_groups=[group],
            decisions=load_match_decisions([answers]),
        )
        assert counts(figure(resolved.figures, "model_only", "held_out")) == (1, 0, 1)
        assert not resolved.model_only_questions
    else:
        pass


def test_only_conflicting_model_credits_wait(tmp_path: Path) -> None:
    """A repeat may compete with an independent hit, while nits and other sources give no second credit."""
    host = port_label().model_copy(
        update={"defect_id": "host", "line_start": 6, "line_end": 6}
    )
    case = make_case("s", [port_label(), host])
    port, repeated = [model("DOCS_MATCH_CODE", line, PORT_CLAIM) for line in (5, 6)]
    independent = model("DOCS_MATCH_CODE", 5, PORT_NOTE)
    group = DuplicateGroup(
        group_id="port",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=[finding_key(port), finding_key(repeated)],
        status="confirmed",
        decided_by="reviewer",
    )
    run = write_run(
        tmp_path / "mixed", [(case, make_report([port, repeated, independent]))]
    )
    result = score_views([case], run, THRESHOLDS, EVIDENCE_V2, duplicate_groups=[group])
    assert counts(figure(result.figures, "model_only", "held_out")) == (1, 1, 1)
    assert {question.finding_id for question in result.model_only_questions} == set(
        group.finding_ids
    )

    for other in (
        group.model_copy(
            update={
                "group_id": "another",
                "finding_ids": [finding_key(port), finding_key(independent)],
            }
        ),
        group.model_copy(update={"finding_ids": [finding_key(independent), "absent"]}),
    ):
        with pytest.raises(
            ValueError, match="overlapping confirmed groups|conflicting declarations"
        ):
            score_views(
                [case], run, THRESHOLDS, EVIDENCE_V2, duplicate_groups=[other, group]
            )

    linked = [
        group.model_copy(update={"group_id": member, "finding_ids": [member, "absent"]})
        for member in group.finding_ids
    ]
    with pytest.raises(ValueError, match="overlapping confirmed groups"):
        score_views([case], run, THRESHOLDS, EVIDENCE_V2, duplicate_groups=linked)
    mixed = make_report([port, repeated]).model_dump(mode="json")
    mixed["findings"][1]["finding_source"] = "deterministic_audit"
    audit_run = write_run(tmp_path / "audit", [(case, mixed)])
    nit = case.model_copy(
        update={
            "labeled_defects": [port_label(), host.model_copy(update={"kind": "nit"})]
        }
    )
    exact = write_run(tmp_path / "exact", [(case, make_report([port, port]))])
    for sample, saved in ((case, audit_run), (nit, run), (case, exact)):
        result = score_views(
            [sample], saved, THRESHOLDS, EVIDENCE_V2, duplicate_groups=[group]
        )
        assert figure(result.figures, "model_only", "held_out").true_positive_count == 1
        assert not result.model_only_questions


@pytest.mark.parametrize(
    "source,execution,precision",
    [
        ("unknown", "failed", "not_computable"),
        ("model_reviewer", "failed", 0.5),
        ("deterministic_audit", "executed_with_findings", 1.0),
        (None, "executed_with_findings", 1.0),
    ],
)
@pytest.mark.parametrize("with_sources", [False, True])
def test_rescore_keeps_raw_report_and_views(
    tmp_path: Path,
    source: str | None,
    execution: str,
    precision: float | str,
    with_sources: bool,
) -> None:
    """Rescoring discarded native sources and audit failures and admitted an excluded case."""
    case = make_case("s")
    hit = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    findings = [hit] if source == "unknown" else [audit_pe(), hit]
    raw = make_report(findings).model_dump(mode="json")
    if source:
        raw["findings"][0]["finding_source"] = source
    else:
        pass
    if execution == "failed":
        raw["audit_execution"] = execution
    else:
        pass
    raw["future_metadata"] = {"notes": ["判断", "café"]}
    original = write_run(tmp_path / "original", [(case, raw)])
    report = Path("s/report.json")
    evidence = json.dumps(raw, ensure_ascii=False).encode(
        "utf-8-sig" if with_sources else "utf-8"
    )
    (original / report).write_bytes(evidence)
    sources = recover_run_sources(original, ["s"]) if with_sources else None
    before = score_views([case], original, THRESHOLDS, EVIDENCE_V2, sources)
    figures = figure(before.figures, "model_only", "held_out")
    assert figures.effective_case_count == (0 if source == "unknown" else 1)
    assert figures.precision.value == precision
    assert before.audit_execution == {execution: 1}
    assert (
        figure(before.figures, "audit_only", "held_out").precision.value
        == "not_computable"
    )
    run = original
    for name in ("first", "second"):
        output = tmp_path / name
        rescore_run([case], run, output, THRESHOLDS, scoring=EVIDENCE_V2)
        assert (
            (output / report).read_bytes()
            == (original / report).read_bytes()
            == evidence
        )
        after = score_views([case], output, THRESHOLDS, EVIDENCE_V2, sources)
        assert after.cases == before.cases
        assert after.figures == before.figures
        assert after.case_coverage == before.case_coverage
        assert after.common_sample == before.common_sample
        assert after.source_records == before.source_records
        assert after.audit_execution == before.audit_execution
        assert after.model_only_questions == before.model_only_questions
        run = output
    if sources:
        (run / report).write_bytes(evidence + b" ")
        with pytest.raises(ValueError, match="report_sha256 differs"):
            score_views([case], run, THRESHOLDS, EVIDENCE_V2, sources)
    else:
        pass


def test_rescore_keeps_verified_empty_audit_and_decisions(tmp_path: Path) -> None:
    """A source sidecar bound to the original bytes must also verify the rescored report."""
    case = make_case("s")
    port = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    other = model("DOCS_MATCH_CODE", 5, "This uses the passive voice.")
    run = write_run(tmp_path / "original", [(case, make_report([port, other]))])
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    rows[0]["judgements"] = {
        finding_key(other): {
            "verdict": "same_defect",
            "defect_id": "old",
            "reason": "old label",
        }
    }
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    decisions = {("s", HEAD): {finding_key(port): "port"}}
    groups = [
        DuplicateGroup(
            group_id="port",
            sample_id="s",
            head_commit_sha=HEAD,
            finding_ids=[finding_key(port), finding_key(other)],
            status="confirmed",
            decided_by="reviewer",
        )
    ]
    sources = recover_run_sources(
        run,
        ["s"],
        lambda sample_id: lambda report: AuditRerun(
            findings=[], input_hash_check="matched"
        ),
    )
    before = score_views(
        [case], run, THRESHOLDS, EVIDENCE_V2, sources, decisions, groups
    )
    assert before.audit_execution == {"executed_without_findings": 1}
    assert before.model_only_questions
    output = tmp_path / "rescored"
    rescore_run(
        [case], run, output, THRESHOLDS, scoring=EVIDENCE_V2, decisions=decisions
    )
    after = score_views(
        [case], output, THRESHOLDS, EVIDENCE_V2, sources, decisions, groups
    )
    assert after.cases == before.cases
    assert after.figures == before.figures
    assert after.model_only_questions == before.model_only_questions
    assert after.audit_execution == before.audit_execution


@pytest.mark.parametrize("relative", ["s/report.md", "cases.json", "coverage.json"])
def test_rescore_refuses_derived_aliases_before_writing(
    tmp_path: Path, relative: str
) -> None:
    """A linked derived output could overwrite the source report or an answer file."""
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    original = run / "s/report.json"
    evidence = original.read_bytes()
    output = tmp_path / "out"
    target = output / relative
    target.parent.mkdir(parents=True)
    target.hardlink_to(original)
    with pytest.raises(ValueError, match="linked output"):
        rescore_run([case], run, output, THRESHOLDS)
    assert original.read_bytes() == evidence
    assert not (output / "s/report.json").exists()
    target.unlink()
    target.write_bytes(b"[]")
    with pytest.raises(ValueError, match="match decision"):
        rescore_run([case], run, output, THRESHOLDS, decision_files=[target])
    assert target.read_bytes() == b"[]"


@pytest.mark.parametrize("recorded", [None, "changed"])
def test_rescore_keeps_excluded_report_evidence(
    tmp_path: Path, recorded: str | None
) -> None:
    """An unscored report became a missing report and lost its audit observation."""
    case = make_case("s")
    raw = make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]).model_dump(mode="json")
    raw["audit_execution"] = "failed"
    raw["findings"][0]["finding_source"] = "unknown"
    run = write_run(tmp_path / "original", [(case, raw)])
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    rows[0]["input_sha256"] = recorded
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    before = score_views([case], run, THRESHOLDS, EVIDENCE_V2)
    for name in ("first", "second"):
        output = tmp_path / name
        result = rescore_run([case], run, output, THRESHOLDS)
        assert result.results == []
        assert json.loads((output / "cases.json").read_text(encoding="utf-8")) == []
        after = score_views([case], output, THRESHOLDS, EVIDENCE_V2)
        assert after.figures == before.figures
        assert after.case_coverage == before.case_coverage
        assert after.unverified_inputs == before.unverified_inputs
        assert after.fresh_replay_required == before.fresh_replay_required
        assert after.audit_execution == before.audit_execution
        assert not after.without_output
        assert (output / "s/report.json").read_bytes() == (
            run / "s/report.json"
        ).read_bytes()
        run = output


def test_rescore_api_keeps_answered_questions(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "original", [(case, make_report([]))])
    answers = run / "undecided.json"
    answers.write_bytes(b'[{"note": "review in progress"}]')
    with pytest.raises(ValueError, match="holds answers"):
        rescore_run([case], run, run, THRESHOLDS)
    assert answers.read_bytes() == b'[{"note": "review in progress"}]'


def test_rescore_never_replaces_raw_evidence(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    original = run / "s/report.json"
    saved = original.read_bytes()
    output = tmp_path / "another"
    target = output / "s/report.json"
    target.parent.mkdir(parents=True)
    target.hardlink_to(original)
    modified = original.stat().st_mtime_ns
    for directory in (output, output / ".." / "run"):
        rescore_run([case], run, directory, THRESHOLDS)
        assert original.read_bytes() == saved
        assert original.stat().st_mtime_ns == modified
    target.unlink()
    target.write_bytes(b"other saved evidence")
    with pytest.raises(ValueError, match="different report"):
        rescore_run([case], run, output, THRESHOLDS)
    assert target.read_bytes() == b"other saved evidence"


def duplicate_fixture(tmp_path: Path) -> tuple[ReplayCase, Path, list[str]]:
    case = make_case("s", labels=[])
    pe = audit_pe(line=3)
    claims = model("CLAIMS_HAVE_EVIDENCE", 3, "The 2x speedup has no benchmark.")
    run = write_run(tmp_path / "run", [(case, make_report([pe, claims]))])
    return case, run, [finding_key(pe), finding_key(claims)]


def test_a_confirmed_group_counts_one_false_positive_and_legacy_merges_nothing(
    tmp_path: Path,
) -> None:
    case, run, ids = duplicate_fixture(tmp_path)
    group = DuplicateGroup(
        group_id="g1",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=ids,
        status="confirmed",
        decided_by="a person",
    )

    views = score_views([case], run, THRESHOLDS, LINES_V1, duplicate_groups=[group])

    assert counts(figure(views.figures, "legacy", "held_out")) == (0, 2, 0)
    # The audit finding is out of the technical scope, so nothing is left to merge there.
    assert counts(figure(views.figures, "model_only", "held_out")) == (0, 1, 0)


def test_two_model_findings_in_a_confirmed_group_count_once(tmp_path: Path) -> None:
    case = make_case("s", labels=[])
    first = model("CLAIMS_HAVE_EVIDENCE", 3, "The 2x speedup has no benchmark.")
    second = model("OTHER", 3, "The speedup claim is unsupported.")
    run = write_run(tmp_path / "run", [(case, make_report([first, second]))])
    ids = [finding_key(first), finding_key(second)]

    def run_with(status: str) -> ViewFigures:
        group = DuplicateGroup(
            group_id="g",
            sample_id="s",
            head_commit_sha=HEAD,
            finding_ids=ids,
            status=status,  # type: ignore[arg-type]
            decided_by="a person",
        )
        views = score_views([case], run, THRESHOLDS, LINES_V1, duplicate_groups=[group])
        return figure(views.figures, "model_only", "held_out")

    confirmed, candidate = run_with("confirmed"), run_with("candidate")
    assert (counts(confirmed), confirmed.merged_duplicate_count) == ((0, 1, 0), 1)
    assert (counts(candidate), candidate.merged_duplicate_count) == ((0, 2, 0), 0)


def test_candidate_duplicates_across_sources_are_listed_not_merged(
    tmp_path: Path,
) -> None:
    case, run, ids = duplicate_fixture(tmp_path)

    views = score_views([case], run, THRESHOLDS, LINES_V1)

    assert views.cases[0]["duplicate_candidates"] == [ids]
    assert figure(views.figures, "legacy", "held_out").merged_duplicate_count == 0


FLAG_NOTE = "The --stage-arg flag does not exist in the command line parser."
FLAG_CLAIM = "No --stage-arg flag exists; the command line parser rejects it."


def guide_label(defect_id: str, line: int, note: str, **update: object) -> ReplayDefect:
    return port_label().model_copy(
        update={
            "defect_id": defect_id,
            "line_start": line,
            "line_end": line,
            "note": note,
            **update,
        }
    )


PORT_AND_FLAG = [port_label(), guide_label("flag", 12, FLAG_NOTE)]
# A person decided that the flag finding reports flag-old; then flag-old changed.
FLAG_OLD = guide_label("flag-old", 14, FLAG_NOTE)
STALE_GROUP_FINDINGS = (
    model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
    model("DOCS_MATCH_CODE", 20, FLAG_CLAIM),
    model("OTHER", 40, "Unrelated wording about caching layers and eviction."),
)


@pytest.mark.parametrize(
    ("now", "reason", "expected"),
    [
        pytest.param(
            PORT_AND_FLAG,
            "label flag-old is not in the case",
            [
                ((1, 2, 1), 1, 0),
                ((1, 2, 1), 1, 0),
                ((1, 1, 1), 1, 1),
                ((1, 1, 1), 1, 1),
            ],
            id="label deleted",
        ),
        pytest.param(
            [*PORT_AND_FLAG, FLAG_OLD.model_copy(update={"kind": "skip"})],
            "label flag-old is now skip",
            [
                ((1, 2, 1), 1, 0),
                ((1, 2, 1), 1, 0),
                ((1, 1, 1), 1, 1),
                ((1, 1, 1), 1, 1),
            ],
            id="label now skip",
        ),
        pytest.param(
            [
                *PORT_AND_FLAG,
                guide_label("flag-new", 50, "Another problem.", replaces=["flag-old"]),
            ],
            "label flag-old was replaced by flag-new",
            [
                ((1, 2, 2), 1, 0),
                ((1, 2, 2), 1, 0),
                ((1, 1, 2), 1, 1),
                ((1, 1, 2), 1, 1),
            ],
            id="label replaced",
        ),
        pytest.param(
            [*PORT_AND_FLAG, FLAG_OLD.model_copy(update={"kind": "nit"})],
            None,
            [
                ((1, 1, 1), 0, 0),
                ((1, 1, 1), 0, 0),
                ((1, 0, 1), 0, 1),
                ((1, 0, 1), 0, 1),
            ],
            id="label now nit",
        ),
        pytest.param(
            [*PORT_AND_FLAG, FLAG_OLD],
            None,
            [
                ((2, 1, 1), 0, 0),
                ((0, 2, 3), 1, 0),
                ((2, 0, 1), 0, 1),
                ((2, 0, 1), 0, 1),
            ],
            id="label kept",
        ),
    ],
)
def test_a_confirmed_group_never_merges_away_a_finding_whose_decision_is_stale(
    tmp_path: Path,
    now: list[ReplayDefect],
    reason: str | None,
    expected: list[tuple[tuple[int, int, int], int, int]],
) -> None:
    """A confirmed duplicate group used to drop a member whose person's decision had gone stale, so a false positive nobody had decided again vanished from model_only with no record.

    The expected rows are: no group, a group with the caught port finding, a group with another false positive after the flag finding, and the same group with the flag finding last in the report.
    """
    port, flag, other = STALE_GROUP_FINDINGS
    ids = {
        name: finding_key(f)
        for name, f in zip(("port", "flag", "other"), (port, flag, other))
    }
    case = make_case("s", labels=now)
    decided = make_case("s", labels=[*PORT_AND_FLAG, FLAG_OLD])
    in_order = write_run(
        tmp_path / "in_order", [(decided, make_report([port, flag, other]))]
    )
    flag_last = write_run(
        tmp_path / "flag_last", [(decided, make_report([port, other, flag]))]
    )
    decisions = {("s", HEAD): {ids["flag"]: "flag-old"}}

    def group(*names: str) -> list[DuplicateGroup]:
        return [
            DuplicateGroup(
                group_id="g",
                sample_id="s",
                head_commit_sha=HEAD,
                finding_ids=[ids[name] for name in names],
                status="confirmed",
                decided_by="maintainer",
            )
        ]

    scored = [
        score_views(
            [case],
            run,
            THRESHOLDS,
            EVIDENCE_V2,
            decisions=decisions,
            duplicate_groups=groups,
        )
        for run, groups in (
            (in_order, []),
            (in_order, group("port", "flag")),
            (in_order, group("flag", "other")),
            (flag_last, group("flag", "other")),
        )
    ]

    model_only = [figure(views.figures, "model_only", "held_out") for views in scored]
    assert [
        (counts(f), f.undecided_finding_count, f.merged_duplicate_count)
        for f in model_only
    ] == expected
    # legacy never merges, so it shows what the groups do to model_only.
    assert {counts(figure(v.figures, "legacy", "held_out")) for v in scored} == {
        expected[0][0]
    }
    listed = (
        []
        if reason is None
        else [
            {
                "sample_id": "s",
                "head_commit_sha": HEAD,
                "finding_id": ids["flag"],
                "decision": "flag-old",
                "stale_reason": reason,
            }
        ]
    )
    assert all(views.stale_match_decisions == listed for views in scored)
    if reason is not None:
        assert "1 match decisions are stale" in render_views(scored[1])
    else:
        assert "match decisions are stale" not in render_views(scored[1])


def test_views_list_stale_decisions_as_rescore_does(tmp_path: Path) -> None:
    """views.json used to say nothing of a decision on a label the case no longer scores, which rescore lists."""
    port, flag, other = STALE_GROUP_FINDINGS
    decided = make_case("s", labels=[*PORT_AND_FLAG, FLAG_OLD])
    case = make_case("s", labels=PORT_AND_FLAG)
    run = write_run(tmp_path / "run", [(decided, make_report([port, flag, other]))])
    decisions = {("s", HEAD): {finding_key(flag): "flag-old"}}

    views = score_views([case], run, THRESHOLDS, EVIDENCE_V2, decisions=decisions)
    rescore_run(
        [case],
        run,
        tmp_path / "rescored",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decisions,
    )

    coverage = json.loads(
        (tmp_path / "rescored/coverage.json").read_text(encoding="utf-8")
    )
    assert views.stale_match_decisions == coverage["stale_match_decisions"]
    assert len(views.stale_match_decisions) == 1


def test_views_list_every_stale_decision_rescore_lists_whatever_model_only_scores(
    tmp_path: Path,
) -> None:
    """views.json must list the stale decisions of every finding rescore scores, also those on an audit finding model_only leaves out of scope and in a case model_only excludes."""
    port, flag, _ = STALE_GROUP_FINDINGS
    audit = audit_pe()
    unattributed = finding("OTHER", 60, "Another remark.", relation="worsened")
    cases = [make_case(name, labels=PORT_AND_FLAG) for name in ("s", "u")]
    run = write_run(
        tmp_path / "run",
        [
            (
                make_case("s", labels=[*PORT_AND_FLAG, FLAG_OLD]),
                make_report([audit, port, flag]),
            ),
            (
                make_case("u", labels=[*PORT_AND_FLAG, FLAG_OLD]),
                make_report([flag, unattributed]),
            ),
        ],
    )
    decisions = {
        ("s", HEAD): {finding_key(audit): "flag-old", finding_key(flag): "flag-old"},
        ("u", HEAD): {finding_key(flag): "flag-old"},
    }

    views = score_views(cases, run, THRESHOLDS, EVIDENCE_V2, decisions=decisions)
    rescore_run(
        cases,
        run,
        tmp_path / "rescored",
        THRESHOLDS,
        scoring=EVIDENCE_V2,
        decisions=decisions,
    )

    coverage = json.loads(
        (tmp_path / "rescored/coverage.json").read_text(encoding="utf-8")
    )
    assert views.stale_match_decisions == coverage["stale_match_decisions"]
    assert sorted(
        (entry["sample_id"], entry["finding_id"])
        for entry in views.stale_match_decisions
    ) == sorted(
        [("s", finding_key(audit)), ("s", finding_key(flag)), ("u", finding_key(flag))]
    )


def test_audit_only_keeps_a_case_with_a_finding_of_unknown_source(
    tmp_path: Path,
) -> None:
    """Only model_only leaves a case with a finding of unknown source out as a whole; audit_only scores the audit's findings of that case as it always did."""
    case = make_case("s")
    audit = audit_pe()
    run = write_run(
        tmp_path / "run",
        [
            (
                case,
                raw_report(
                    [
                        audit,
                        model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
                        model("OTHER", 60, "Unrelated remark."),
                    ],
                    [None, None, "someone"],
                ),
            )
        ],
    )

    result = score_views([case], run, THRESHOLDS, LINES_V1)

    views = result.cases[0]["views"]  # type: ignore[index]
    assert set(views["model_only"]) == {"excluded", "unknown_source"}
    assert (views["audit_only"]["matched"], views["audit_only"]["missed"]) == (
        [],
        ["port"],
    )
    assert views["audit_only"]["false_positive_ids"] == [finding_key(audit)]
    audit_only = figure(result.figures, "audit_only", "held_out")
    assert audit_only.excluded_by_reason == {"no audit labels": 1}


GROUP_MEMBERS = {
    "caught": model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
    # Decided as flag-old, a label the case no longer has.
    "stale": model("DOCS_MATCH_CODE", 20, FLAG_CLAIM),
    # On the port label's line, worded unlike its note: the rule leaves it to a person.
    "undecided": model(
        "DOCS_MATCH_CODE", 5, "The heading on this line uses title case."
    ),
    "false positive": model(
        "OTHER", 40, "Unrelated wording about caching layers and eviction."
    ),
    "another false positive": model(
        "OTHER", 41, "Unrelated wording about logging levels and rotation."
    ),
}


def group_row(
    case: ReplayCase, run: Path, members: tuple[str, ...]
) -> dict[str, object]:
    """The model_only row of the case with these members of GROUP_MEMBERS in one confirmed group, apart from the hash of the findings in report order."""
    keys = {name: finding_key(f) for name, f in GROUP_MEMBERS.items()}
    group = DuplicateGroup(
        group_id="g",
        sample_id=case.sample_id,
        head_commit_sha=HEAD,
        finding_ids=[keys[name] for name in members],
        status="confirmed",
        decided_by="maintainer",
    )
    views = score_views(
        [case],
        run,
        THRESHOLDS,
        EVIDENCE_V2,
        decisions={(case.sample_id, HEAD): {keys["stale"]: "flag-old"}},
        duplicate_groups=[group],
    )
    row = views.cases[0]["views"]["model_only"]  # type: ignore[index]
    return {
        "matched": row["matched"],
        "false_positive_ids": sorted(row["false_positive_ids"]),
        "undecided_ids": sorted(row["undecided_ids"]),
        "credited_counts": (
            row["matched_if_credited_count"],
            row["extra_if_credited_count"],
        ),
        "merged_duplicates": row["merged_duplicates"],
    }


def test_the_member_that_stands_for_a_confirmed_group_does_not_follow_report_order(
    tmp_path: Path,
) -> None:
    """The first member in report order stood for a confirmed group, so a group of an undecided finding and a false positive kept the undecided match and its credit in one report order and dropped them in the other."""
    undecided, false_positive = (
        GROUP_MEMBERS["undecided"],
        GROUP_MEMBERS["false positive"],
    )
    case = make_case("s")
    rows = [
        group_row(
            case,
            write_run(tmp_path / name, [(case, make_report(findings))]),
            ("undecided", "false positive"),
        )
        for name, findings in (
            ("undecided first", [undecided, false_positive]),
            ("false positive first", [false_positive, undecided]),
        )
    ]

    # The group counts once, as the undecided match it holds, in either order.
    assert (
        rows[0]
        == rows[1]
        == {
            "matched": [],
            "false_positive_ids": [finding_key(undecided)],
            "undecided_ids": [finding_key(undecided)],
            "credited_counts": (1, 0),
            "merged_duplicates": {finding_key(false_positive): finding_key(undecided)},
        }
    )


def test_no_confirmed_group_scores_by_report_order_on_every_small_group(
    tmp_path: Path,
) -> None:
    """Every group of two or more of five findings (caught, stale, undecided, two false positives), in three report orders: the model_only row is the same in each, and no credited or stale member is merged away."""
    case = make_case("s", labels=PORT_AND_FLAG)
    names = list(GROUP_MEMBERS)
    keys = {name: finding_key(f) for name, f in GROUP_MEMBERS.items()}
    runs = [
        write_run(
            tmp_path / str(index),
            [(case, make_report([GROUP_MEMBERS[name] for name in order]))],
        )
        for index, order in enumerate((names, names[::-1], [*names[2:], *names[:2]]))
    ]

    for size in range(2, len(names) + 1):
        for members in itertools.combinations(names, size):
            rows = [group_row(case, run, members) for run in runs]

            assert rows[0] == rows[1] == rows[2], members
            merged = rows[0]["merged_duplicates"]
            assert isinstance(merged, dict)
            assert not {keys["caught"], keys["stale"]} & set(merged), members
            assert set(merged.values()) <= {keys[name] for name in members}
            # The group counts once: a credited or a stale member stands for it, else an undecided one, else one false positive; a stale member always counts.
            false_positive_ids = rows[0]["false_positive_ids"]
            assert isinstance(false_positive_ids, list)
            left = {name for name in members if keys[name] in false_positive_ids}
            if "caught" in members or "stale" in members:
                assert left == {"stale"} & set(members), members
            elif "undecided" in members:
                assert left == {"undecided"}, members
            else:
                assert len(left) == 1, members


FLAG_LABEL = guide_label("flag", 12, FLAG_NOTE)
# flag-old changed meaning: flag-new replaces it on other lines, worded otherwise.
FLAG_NEW = guide_label(
    "flag-new",
    30,
    "Readers are told to pass an option that the program does not offer.",
    replaces=["flag-old"],
)
HEADING_NIT = guide_label(
    "heading", 7, "The heading on this line uses title case.", kind="nit"
)
PENDING_FINDINGS = {
    "caught": model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
    # On a label's line, worded unlike it: the rule leaves each to a person.
    "on the flag line": model(
        "DOCS_MATCH_CODE", 12, "This paragraph repeats the previous one word for word."
    ),
    "on the port line": model(
        "DOCS_MATCH_CODE", 5, "This sentence uses the passive voice twice."
    ),
    "neutral": model("DOCS_MATCH_CODE", 7, "The heading on this line uses title case."),
    # Decided as flag-old; no label lies on its line or shares its wording.
    "stale": model(
        "DOCS_MATCH_CODE", 20, "Unrelated wording about logging levels and rotation."
    ),
    "false positive": model(
        "OTHER", 40, "Unrelated wording about caching layers and eviction."
    ),
}
PENDING_IDS = {name: finding_key(f) for name, f in PENDING_FINDINGS.items()}
# The audit's findings lead a report, marked introduced under an audit rule; model_only leaves them out.
AUDIT_FINDINGS = {
    # Worded as the port label's note: scored with the model's findings, it takes port.
    "audit on port": finding(
        "PERFORMANCE_EVIDENCE", 5, PORT_NOTE, relation="introduced"
    ),
    # On the flag label's line, worded unlike it: rescore asks about it.
    "audit on the flag line": finding(
        "PERFORMANCE_EVIDENCE",
        12,
        "The changelog entry for this release is missing.",
        relation="introduced",
    ),
}
# Model findings whose question depends on whether the audit's findings are scored with them.
AUDIT_SHAPED_FINDINGS = {
    # On the port and the flag lines, worded like port less strongly than the audit's finding.
    "spanning port and flag": model(
        "DOCS_MATCH_CODE", 5, "The launch command shows port 8000 for the server."
    ).model_copy(update={"line_end": 12}),
    # Worded like port, on a line no label covers.
    "port words elsewhere": model(
        "DOCS_MATCH_CODE",
        9,
        "The guide says port 8000 while the server listens on port 8080.",
    ),
    # On the flag and the flag-new lines, worded like flag-new less strongly than its note.
    "spanning flag and flag-new": model(
        "DOCS_MATCH_CODE", 12, "Readers pass an option the tool lacks."
    ).model_copy(update={"line_end": 30}),
}
# The audit's findings that rescore asks about, or whose verdict it lists, and whose answer can take a label from a model finding.
CHAINED_AUDIT_FINDINGS = {
    # On the port and the flag lines, worded like both.
    "audit on port and flag": finding(
        "PERFORMANCE_EVIDENCE",
        5,
        f"{PORT_NOTE} Also {FLAG_NOTE}",
        relation="introduced",
    ).model_copy(update={"line_end": 12}),
    # Worded as the note of flag-new, on its line; decided as flag-old, the label flag-new replaced.
    "audit decided as a retired label": finding(
        "PERFORMANCE_EVIDENCE", 30, FLAG_NEW.note, relation="introduced"
    ),
    # On no label's line, with a saved verdict on a deleted label.
    "audit with a stale verdict": finding(
        "PERFORMANCE_EVIDENCE",
        41,
        "The release notes skip the migration step.",
        relation="introduced",
    ),
}


@pytest.fixture
def remembered_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    """The words of a text depend on the text alone, so the exhaustive walks reuse them instead of reading every claim and note again."""
    monkeypatch.setattr(
        matching_module,
        "content_words",
        functools.lru_cache(maxsize=None)(matching_module.content_words),
    )


def test_views_count_what_still_waits_for_a_person_on_each_case(
    tmp_path: Path,
) -> None:
    """views took the credited counts after a confirmed group merged an undecided member away, gave a stale decision no credit for the label that replaced its own, and said nothing of the merged-away member, of a saved verdict on a label the case no longer scores, of a finding the rule credits that rescore asks about because the audit's finding took its label there, or of a question rescore asks about the audit's finding or a stale verdict it lists on one, so the gate read fewer matches to decide and less credit than deciding them could give, and took as settled what an answer could still change."""
    labels = [port_label(), FLAG_LABEL, FLAG_NEW]
    findings = {
        **PENDING_FINDINGS,
        **AUDIT_FINDINGS,
        **AUDIT_SHAPED_FINDINGS,
        **CHAINED_AUDIT_FINDINGS,
    }
    reports = {
        "undecided": ["caught", "on the flag line"],
        "merged": ["caught", "on the flag line"],
        "stale decision": ["false positive"],
        "retired label": ["caught", "stale"],
        "stale verdict": ["false positive"],
        "decided verdict": ["false positive"],
        "verdict on an undecided match": ["on the flag line"],
        "rule match rescore asks about": ["audit on port", "spanning port and flag"],
        "audit finding rescore asks about": ["audit on the flag line", "caught"],
        "stale verdict on the audit's finding": [
            "audit with a stale verdict",
            "caught",
        ],
        "nothing pending": ["caught"],
    }
    cases = [make_case(name, labels=labels) for name in reports]
    run = write_run(
        tmp_path / "run",
        [
            (case, make_report([findings[n] for n in reports[case.sample_id]]))
            for case in cases
        ],
    )
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    for row in rows:
        # A verdict saved before the anchor label was deleted.
        verdict = {
            "verdict": "same_defect",
            "defect_id": "anchor",
            "reason": "the same broken anchor",
        }
        if row["sample_id"] in ("stale verdict", "decided verdict"):
            row["judgements"] = {PENDING_IDS["false positive"]: verdict}
        elif row["sample_id"] == "verdict on an undecided match":
            row["judgements"] = {PENDING_IDS["on the flag line"]: verdict}
        elif row["sample_id"] == "stale verdict on the audit's finding":
            row["judgements"] = {
                finding_key(
                    CHAINED_AUDIT_FINDINGS["audit with a stale verdict"]
                ): verdict
            }
        else:
            pass
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    decisions = {
        ("stale decision", HEAD): {PENDING_IDS["false positive"]: "anchor"},
        ("retired label", HEAD): {PENDING_IDS["stale"]: "flag-old"},
        ("decided verdict", HEAD): {PENDING_IDS["false positive"]: "none"},
    }
    group = DuplicateGroup(
        group_id="g",
        sample_id="merged",
        head_commit_sha=HEAD,
        finding_ids=[PENDING_IDS["caught"], PENDING_IDS["on the flag line"]],
        status="confirmed",
        decided_by="maintainer",
    )

    views = score_views(
        cases,
        run,
        THRESHOLDS,
        EVIDENCE_V2,
        decisions=decisions,
        duplicate_groups=[group],
    )

    nothing = dict.fromkeys(PENDING_KINDS, 0)
    by_case = {row["sample_id"]: row["views"] for row in views.cases}  # type: ignore[index]
    model_only = {name: scored["model_only"] for name, scored in by_case.items()}
    assert {
        name: (
            row.get("pending_adjudication"),
            (row["matched_if_credited_count"], row["extra_if_credited_count"]),
        )
        for name, row in model_only.items()
    } == {
        "undecided": (nothing | {"undecided": 1}, (2, 0)),
        # The merged-away member still offers the flag label it lies on.
        "merged": (nothing | {"merged_undecided": 1}, (2, 0)),
        "stale decision": (nothing | {"stale_decision": 1}, (0, 0)),
        # Its question shows flag-new, the label that replaced the one it was decided as.
        "retired label": (nothing | {"retired_label": 1}, (2, 0)),
        "stale verdict": (nothing | {"stale_judgement": 1}, (0, 1)),
        # A person's decision on the finding sets the verdict aside: nothing is left for anyone.
        "decided verdict": (None, (0, 1)),
        # Deciding the match settles its verdict too, so the finding counts once.
        "verdict on an undecided match": (nothing | {"undecided": 1}, (1, 0)),
        # The rule credits it to port here; scored with the audit's finding, it is undecided.
        "rule match rescore asks about": (nothing | {"legacy_undecided": 1}, (1, 0)),
        # rescore asks about the audit's finding, and an answer there can take a label from a model finding.
        "audit finding rescore asks about": (nothing | {"audit_undecided": 1}, (1, 0)),
        "stale verdict on the audit's finding": (
            nothing | {"audit_stale_judgement": 1},
            (1, 0),
        ),
        "nothing pending": (None, (1, 0)),
    }
    assert model_only["merged"]["undecided_ids"] == []
    assert model_only["merged"]["merged_duplicates"] == {
        PENDING_IDS["on the flag line"]: PENDING_IDS["caught"]
    }
    # Each waiting finding has its question, with the labels a person may answer.
    assert {name: row.get("pending_findings") for name, row in model_only.items()} == {
        "undecided": {PENDING_IDS["on the flag line"]: "undecided"},
        "merged": {PENDING_IDS["on the flag line"]: "merged_undecided"},
        "stale decision": {PENDING_IDS["false positive"]: "stale_decision"},
        "retired label": {PENDING_IDS["stale"]: "retired_label"},
        "stale verdict": {PENDING_IDS["false positive"]: "stale_judgement"},
        "decided verdict": None,
        "verdict on an undecided match": {PENDING_IDS["on the flag line"]: "undecided"},
        "rule match rescore asks about": {
            finding_key(
                AUDIT_SHAPED_FINDINGS["spanning port and flag"]
            ): "legacy_undecided"
        },
        "audit finding rescore asks about": {
            finding_key(AUDIT_FINDINGS["audit on the flag line"]): "audit_undecided"
        },
        "stale verdict on the audit's finding": {
            finding_key(
                CHAINED_AUDIT_FINDINGS["audit with a stale verdict"]
            ): "audit_stale_judgement"
        },
        "nothing pending": None,
    }
    assert [
        (
            question.sample_id,
            question.pending_kind,
            question.ambiguity,
            [label.defect_id for label in question.labels],
            question.stale_reason,
        )
        for question in views.model_only_questions
    ] == [
        ("undecided", "undecided", "lines_only", ["flag"], ""),
        ("merged", "merged_undecided", "lines_only", ["flag"], ""),
        (
            "stale decision",
            "stale_decision",
            "stale_decision",
            [],
            "label anchor is not in the case",
        ),
        (
            "retired label",
            "retired_label",
            "stale_decision",
            ["flag-new"],
            "label flag-old was replaced by flag-new",
        ),
        (
            "stale verdict",
            "stale_judgement",
            "stale_judgement",
            [],
            "label anchor is not in the case",
        ),
        ("verdict on an undecided match", "undecided", "lines_only", ["flag"], ""),
        (
            "rule match rescore asks about",
            "legacy_undecided",
            "several_labels",
            ["flag", "port"],
            "",
        ),
        (
            "audit finding rescore asks about",
            "audit_undecided",
            "lines_only",
            ["flag"],
            "",
        ),
        (
            "stale verdict on the audit's finding",
            "audit_stale_judgement",
            "stale_judgement",
            [],
            "label anchor is not in the case",
        ),
    ]
    assert "model_only_questions" not in views.model_dump()
    # Only model_only, the gate's view, records it.
    assert not any(
        "pending_adjudication" in scored[view]
        for scored in by_case.values()
        for view in ("legacy", "audit_only")
    )
    held_out = figure(views.figures, "model_only", "held_out")
    assert held_out.pending_adjudication == dict.fromkeys(nothing, 1) | {"undecided": 2}
    assert figure(views.figures, "legacy", "held_out").pending_adjudication == {}
    assert (
        "9 findings on the cases model_only scores still wait for a person (2 "
        "undecided matches, 1 undecided matches a confirmed group merged away, 1 "
        "stale decisions, 1 decisions on a retired label, 1 stale verdicts, 1 "
        "matches the rule credits that rescore asks about, 1 findings the view "
        "leaves out that rescore asks about, 1 stale verdicts on findings the view "
        "leaves out)"
    ) in render_views(views)
    # A run with nothing pending writes views.json without the record.
    quiet = score_views([cases[-1]], run, THRESHOLDS, EVIDENCE_V2)
    assert "pending_adjudication" not in quiet.model_dump_json()
    assert "still wait for a person" not in render_views(quiet)


def model_only_case(
    case: ReplayCase,
    report: Report,
    decisions: dict[str, str],
    groups: list[DuplicateGroup],
) -> tuple[tuple[int, int], tuple[int, int], list[PendingQuestion]]:
    """The strict and the credited counts (caught, false positives) of one case in model_only, and the questions about what waits for a person."""
    scored = score_view_case(
        "model_only",
        case,
        report,
        recover_by_marker(report.findings),
        EVIDENCE_V2,
        decisions,
        groups,
    )
    assert scored.result is not None
    return (
        (len(scored.result.matched), len(scored.result.extra)),
        (
            scored.result.matched_if_credited_count,
            scored.result.extra_if_credited_count,
        ),
        scored.waiting,
    )


def asked_by_rescore(
    case: ReplayCase, report: Report, decisions: dict[str, str], output: Path
) -> list[MatchQuestion]:
    """The questions rescore asks about the case in undecided.json, with the labels each one shows."""
    output.mkdir()
    write_match_files(
        [score_report(case, report, EVIDENCE_V2, False, decisions)], output
    )
    return [
        MatchQuestion.model_validate(question)
        for question in json.loads((output / "undecided.json").read_text("utf-8"))
    ]


def assert_answer_bounds(
    strict: tuple[int, int],
    credited: tuple[int, int],
    after: tuple[int, int],
    waiting: list[PendingQuestion],
    merged: bool,
) -> None:
    """A new conflict can withdraw an earlier hit and add one undecided group."""
    disputed = [
        question.match.defect_id
        for question in waiting
        if isinstance(question, DuplicateQuestion)
    ]
    if disputed:
        assert len(set(disputed)) >= 2
        assert after[1] >= 1
        assert after[0] <= credited[0] - 1
    else:
        assert strict[0] <= after[0] <= credited[0]
        assert merged or after[1] <= strict[1]
    assert credited[1] <= after[1]


def test_credited_counts_bound_every_decision_on_every_small_group(
    tmp_path: Path,
) -> None:
    """Exhaustive over the model findings a case can hold of PENDING_FINDINGS, with no audit finding, and every confirmed group of two or more of them: the questions views writes for model_only are those rescore asks about the case, and every way of answering all of them, each with no label or a label its question shows, unless it creates a duplicate conflict, catches between the strict and the credited count and leaves the false positives between the credited and the strict count. No two findings of this domain compete for one label; when they do, an answer under a confirmed group can raise the false positives above the strict count."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    stale_decision = {PENDING_IDS["stale"]: "flag-old"}
    names = list(PENDING_FINDINGS)
    subsets = [
        present
        for size in range(1, len(names) + 1)
        for present in itertools.combinations(names, size)
    ]
    seen: set[str] = set()
    for index, present in enumerate(subsets):
        report = make_report([PENDING_FINDINGS[name] for name in present])
        asked = asked_by_rescore(case, report, stale_decision, tmp_path / str(index))
        groupings: list[list[DuplicateGroup]] = [[]] + [
            [
                DuplicateGroup(
                    group_id="g",
                    sample_id="s",
                    head_commit_sha=HEAD,
                    finding_ids=[PENDING_IDS[name] for name in members],
                    status="confirmed",
                    decided_by="maintainer",
                )
            ]
            for members_size in range(2, len(present) + 1)
            for members in itertools.combinations(present, members_size)
        ]
        for groups in groupings:
            state = (present, [group.finding_ids for group in groups])
            strict, credited, waiting = model_only_case(
                case, report, stale_decision, groups
            )

            # One source of questions: without an audit finding, model_only asks what rescore asks.
            assert [
                MatchQuestion.model_validate(dict(question)) for question in waiting
            ] == asked, state
            assert waiting or credited == strict, state
            seen.update(question.pending_kind for question in waiting)
            for answers in itertools.product(
                *(["none", *(l.defect_id for l in q.labels)] for q in asked)
            ):
                decided, _, remaining = model_only_case(
                    case,
                    report,
                    stale_decision | {q.finding_id: a for q, a in zip(asked, answers)},
                    groups,
                )
                assert_answer_bounds(strict, credited, decided, remaining, False)
    # The domain reaches every kind a decision can resolve, a merged-away member included.
    assert seen == {"undecided", "merged_undecided", "retired_label"}


# The questions about matches the rule left to a person, whose answers the credited counts bound for one round.
UNDECIDED_MATCH_KINDS = {
    "undecided",
    "merged_undecided",
    "stale_decision",
    "retired_label",
}


def model_only_counts(
    case: ReplayCase,
    report: Report,
    decisions: dict[str, str],
    groups: list[DuplicateGroup],
    judgements: dict[str, Judgement],
) -> tuple[tuple[int, int, int, int], ViewCase]:
    """The counts of one case the gate reads in model_only (caught, false positives, and both if every undecided match were credited), with the case as views scored it."""
    scored = score_view_case(
        "model_only",
        case,
        report,
        recover_by_marker(report.findings),
        EVIDENCE_V2,
        decisions,
        groups,
        judgements=judgements,
    )
    assert scored.result is not None
    return (
        len(scored.result.matched),
        len(scored.result.extra),
        scored.result.matched_if_credited_count,
        scored.result.extra_if_credited_count,
    ), scored


MODEL_SUBSET_PARTITIONS = 4


@pytest.mark.docs_review_exhaustive
@pytest.mark.parametrize("partition", range(MODEL_SUBSET_PARTITIONS))
def test_model_only_asks_every_question_whose_answer_can_move_it_on_every_small_case(
    tmp_path: Path, remembered_wording: None, partition: int
) -> None:
    """rescore asks its questions from the scoring of every finding, the audit's included, while model_only counted as waiting only what its own scoring left undecided, so answering a question rescore asked could move model_only counts the gate had taken as settled, and a finding model_only alone left undecided waited with no question at all. A question rescore asked about the audit's finding, and a stale verdict it listed on one, did not wait either, so answering it could take a label from a model finding the gate had taken as settled.

    Exhaustive over up to three model findings of a case, up to two audit findings, a decision on a retired and on a deleted label, saved verdicts on labels the case no longer has, and every confirmed group of two or more model findings: model_only asks every question rescore asks, about any finding, as rescore asks it, and waits on every stale verdict rescore lists; an answer about a finding model_only leaves out leaves the model_only counts as they are; a finding the rule credits that rescore asks about has an answer that moves them; and one round of answers to the questions about undecided matches unless it creates a duplicate conflict, catches between the strict and the credited count and leaves the false positives at the credited count or above, and at the strict count or below when no group merged a member away.
    """
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    scope = {
        name: PENDING_FINDINGS[name]
        for name in ("caught", "on the flag line", "stale", "false positive")
    } | AUDIT_SHAPED_FINDINGS
    audit_findings = AUDIT_FINDINGS | CHAINED_AUDIT_FINDINGS
    ids = {name: finding_key(f) for name, f in (scope | audit_findings).items()}
    decided = {
        ids["stale"]: "flag-old",
        ids["false positive"]: "anchor",
        ids["audit decided as a retired label"]: "flag-old",
    }
    judgements = {
        ids["port words elsewhere"]: Judgement(
            verdict="same_defect", defect_id="flag-old", reason="the same flag"
        ),
        **{
            ids[name]: Judgement(
                verdict="same_defect", defect_id="anchor", reason="the same anchor"
            )
            for name in ("audit on the flag line", "audit with a stale verdict")
        },
    }
    labels = ["none", *(label.defect_id for label in case.labeled_defects)]
    audit_subsets = [
        audit
        for size in range(3)
        for audit in itertools.combinations(audit_findings, size)
    ]
    model_subsets = [
        present
        for size in range(1, 4)
        for present in itertools.combinations(scope, size)
    ]
    # Stride across sizes so each worker gets a share of the expensive triples.
    partition_subsets = model_subsets[partition::MODEL_SUBSET_PARTITIONS]
    seen: set[str] = set()
    for index, (audit, present) in enumerate(
        itertools.product(audit_subsets, partition_subsets)
    ):
        report = make_report(
            [
                *(audit_findings[name] for name in audit),
                *(scope[name] for name in present),
            ]
        )
        asked = asked_by_rescore(case, report, decided, tmp_path / str(index))
        listed = replace(
            score_report(case, report, EVIDENCE_V2, False, decided),
            judgements=judgements,
        ).stale_judgements()
        groupings: list[list[DuplicateGroup]] = [[]] + [
            [
                DuplicateGroup(
                    group_id="g",
                    sample_id="s",
                    head_commit_sha=HEAD,
                    finding_ids=[ids[name] for name in members],
                    status="confirmed",
                    decided_by="maintainer",
                )
            ]
            for members_size in range(2, len(present) + 1)
            for members in itertools.combinations(present, members_size)
        ]
        for groups in groupings:
            state = (audit, present, [group.finding_ids for group in groups])
            counts, scored = model_only_counts(
                case, report, decided, groups, judgements
            )
            waiting = {question.finding_id: question for question in scored.waiting}
            seen.update(question.pending_kind for question in scored.waiting)

            assert sum(scored.pending.values()) == len(waiting), state
            assert waiting or counts[2:] == counts[:2], state
            asked_ids = {question.finding_id for question in asked}
            assert [
                MatchQuestion.model_validate(dict(question))
                for question in scored.waiting
                if question.finding_id in asked_ids
            ] == asked, state
            assert {
                str(entry["finding_id"])
                for entry in listed
                if entry["reason_code"] == "target_invalid"
            } <= set(waiting), state
            for question in scored.waiting:
                is_left_out = question.pending_kind in (
                    "audit_undecided",
                    "audit_stale_judgement",
                )
                if question.pending_kind != "legacy_undecided" and not is_left_out:
                    continue
                else:
                    moved = {
                        model_only_counts(
                            case,
                            report,
                            decided | {question.finding_id: answer},
                            groups,
                            judgements,
                        )[0]
                        for answer in (
                            labels
                            if is_left_out
                            else ["none", *(l.defect_id for l in question.labels)]
                        )
                    }
                if is_left_out:
                    # It decides a finding model_only does not score, so it can only make one of the view's findings wait.
                    assert moved == {counts}, (state, question.finding_id)
                else:
                    assert moved != {counts}, (state, question.finding_id)
            bounded = [
                question
                for question in scored.waiting
                if question.pending_kind in UNDECIDED_MATCH_KINDS
            ]
            for answers in itertools.product(
                *(["none", *(l.defect_id for l in q.labels)] for q in bounded)
            ):
                after, rescored = model_only_counts(
                    case,
                    report,
                    decided | {q.finding_id: a for q, a in zip(bounded, answers)},
                    groups,
                    judgements,
                )
                assert_answer_bounds(
                    counts[:2],
                    counts[2:],
                    after[:2],
                    rescored.waiting,
                    bool(scored.merged),
                )
    # The domain reaches every kind of wait.
    assert seen == set(PENDING_KINDS)


@pytest.mark.parametrize("rule_scored", [True, False])
def test_a_model_finding_under_a_process_rule_takes_part_in_what_rescore_asks(
    tmp_path: Path, rule_scored: bool
) -> None:
    """model_only leaves out the model's findings under a process rule, but on a case that scores the rule, rescore scores them with every other finding: one worded as a label's note takes that label there, so rescore asks about a model finding the rule credits with it in model_only, which must wait. Every test case used to ignore the rule, so leaving such findings out of what decides the questions went unseen."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL])
    if rule_scored:
        case = case.model_copy(update={"ignored_rule_ids": []})
    else:
        pass
    spanning = AUDIT_SHAPED_FINDINGS["spanning port and flag"]
    report = make_report([model("CONTRIBUTOR_CHECKLIST", 5, PORT_NOTE), spanning])

    asked = asked_by_rescore(case, report, {}, tmp_path / "rescore")
    counts, scored = model_only_counts(case, report, {}, [], {})

    # model_only credits port by the rule either way; only the scoring of every finding differs.
    assert counts == (1, 0, 1, 0)
    if rule_scored:
        assert [
            (q.finding_id, q.ambiguity, [l.defect_id for l in q.labels]) for q in asked
        ] == [(finding_key(spanning), "several_labels", ["flag", "port"])]
        assert [q.pending_kind for q in scored.waiting] == ["legacy_undecided"]
    else:
        assert (asked, scored.waiting) == ([], [])
    assert [MatchQuestion.model_validate(dict(q)) for q in scored.waiting] == asked


def test_a_question_about_a_left_out_finding_shows_what_replaced_a_retired_label(
    tmp_path: Path,
) -> None:
    """A question about an audit finding on no label's line, decided as a retired label or with a saved verdict on one, must show the label that replaced it, as rescore's question does; every earlier test gave such a finding a replacing label that was also a candidate of the finding, so a question that dropped the replacing labels went unseen."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL, FLAG_NEW])
    decided = finding(
        "PERFORMANCE_EVIDENCE",
        43,
        "The upgrade guide omits the database migration.",
        relation="introduced",
    )
    judged = finding(
        "PERFORMANCE_EVIDENCE",
        44,
        "The quick start skips the environment variables.",
        relation="introduced",
    )
    report = make_report([decided, judged, PENDING_FINDINGS["caught"]])
    decisions = {finding_key(decided): "flag-old"}
    judgements = {
        finding_key(judged): Judgement(
            verdict="same_defect", defect_id="flag-old", reason="saved"
        )
    }

    asked = asked_by_rescore(case, report, decisions, tmp_path / "rescore")
    counts, scored = model_only_counts(case, report, decisions, [], judgements)

    replaced = "label flag-old was replaced by flag-new"
    assert counts == (1, 0, 1, 0)
    assert [
        (
            q.finding_id,
            q.pending_kind,
            q.ambiguity,
            [l.defect_id for l in q.labels],
            q.stale_reason,
        )
        for q in scored.waiting
    ] == [
        (
            finding_key(decided),
            "audit_undecided",
            "stale_decision",
            ["flag-new"],
            replaced,
        ),
        (
            finding_key(judged),
            "audit_stale_judgement",
            "stale_judgement",
            ["flag-new"],
            replaced,
        ),
    ]
    # The question about the decided finding is rescore's, field for field.
    assert [MatchQuestion.model_validate(dict(scored.waiting[0]))] == asked


@pytest.mark.docs_review_exhaustive
def test_no_answer_moves_a_case_with_nothing_waiting_on_every_small_case(
    remembered_wording: None,
) -> None:
    """A question rescore asked about the audit's finding, or a saved verdict it listed as stale on one, never waited in model_only, so answering it could take a label from a model finding and leave that finding undecided, and answering that in turn reversed a verdict the gate had given with nothing waiting.

    Exhaustive over three findings of a case at most, up to two of the model's and up to two of the audit's, every confirmed group of the model's, and every sequence of up to three answers, each to a finding a file asks about (model_only_undecided.json, undecided.json of rescore, or a verdict rescore lists as stale) and naming no label, any label of the case, the retired flag-old or a label the case does not have: at every state reached, every finding rescore asks about or lists waits in model_only. A case with nothing waiting therefore leaves no question in any file, so no answer is left that could move its counts or make anything wait; a decision on a finding nobody asks about is a person overriding the rule, as ever.
    """
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    model_findings = {
        name: PENDING_FINDINGS[name] for name in ("caught", "on the flag line", "stale")
    } | AUDIT_SHAPED_FINDINGS
    audit_findings = AUDIT_FINDINGS | CHAINED_AUDIT_FINDINGS
    ids = {
        name: finding_key(f) for name, f in (model_findings | audit_findings).items()
    }
    decided = {
        ids["stale"]: "flag-old",
        ids["audit decided as a retired label"]: "flag-old",
    }
    judgements = {
        ids["port words elsewhere"]: Judgement(
            verdict="same_defect", defect_id="flag-old", reason="the same flag"
        ),
        **{
            ids[name]: Judgement(
                verdict="same_defect", defect_id="anchor", reason="the same anchor"
            )
            for name in ("audit on the flag line", "audit with a stale verdict")
        },
    }
    answers = [
        "none",
        *(label.defect_id for label in case.labeled_defects),
        "flag-old",
        "anchor",
    ]
    states = [
        (audit, present)
        for audit_size in range(3)
        for audit in itertools.combinations(audit_findings, audit_size)
        for size in (1, 2)
        if audit_size + size <= 3
        for present in itertools.combinations(model_findings, size)
    ]
    seen: set[str] = set()
    settled_after: set[int] = set()
    for audit, present in states:
        report = make_report(
            [
                *(audit_findings[name] for name in audit),
                *(model_findings[name] for name in present),
            ]
        )
        groupings: list[list[DuplicateGroup]] = [[]]
        if len(present) == 2:
            groupings.append(
                [
                    DuplicateGroup(
                        group_id="g",
                        sample_id="s",
                        head_commit_sha=HEAD,
                        finding_ids=[ids[name] for name in present],
                        status="confirmed",
                        decided_by="maintainer",
                    )
                ]
            )
        else:
            pass
        for groups in groupings:
            # Breadth first: the decision sets reached by each number of answers.
            reached: list[dict[str, str]] = [decided]
            visited: set[frozenset[tuple[str, str]]] = set()
            for answer_count in range(4):
                following: list[dict[str, str]] = []
                for decisions in reached:
                    if frozenset(decisions.items()) in visited:
                        continue
                    else:
                        visited.add(frozenset(decisions.items()))
                    state = (audit, present, len(groups), decisions)
                    _, scored = model_only_counts(
                        case, report, decisions, groups, judgements
                    )
                    every_finding = score_report(
                        case, report, EVIDENCE_V2, False, decisions
                    )
                    asked = {
                        record.finding_id
                        for record in every_finding.match_records
                        if record.ambiguity is not None
                    }
                    listed = {
                        str(entry["finding_id"])
                        for entry in replace(
                            every_finding, judgements=judgements
                        ).stale_judgements()
                        if entry["reason_code"] == "target_invalid"
                    }
                    waiting = {question.finding_id for question in scored.waiting}
                    seen.update(question.pending_kind for question in scored.waiting)

                    assert asked | listed <= waiting, state
                    if not waiting:
                        settled_after.add(answer_count)
                    elif answer_count < 3:
                        following.extend(
                            decisions | {finding_id: answer}
                            for finding_id in sorted(waiting)
                            for answer in answers
                        )
                    else:
                        pass
                reached = following
    assert seen == set(PENDING_KINDS)
    # Some cases have nothing waiting before any answer, others only after one, two or three.
    assert settled_after == {0, 1, 2, 3}


def answers_of(question: PendingQuestion) -> list[str]:
    """The answers a question offers: no label, or a label it shows."""
    return ["none", *dict.fromkeys(label.defect_id for label in question.labels)]


@pytest.mark.docs_review_exhaustive
def test_a_question_about_a_left_out_finding_holds_back_exactly_where_answers_can_reach_on_every_small_case(
    remembered_wording: None,
) -> None:
    """Every question about a finding model_only leaves out held the gate back, also where no answer could carry to a model finding in any compared run; answered once, it changed nothing. A first rule that let such questions decide missed answers that only one run's saved verdict offers.

    Exhaustive over two runs of one case that share up to two of the audit's findings, as the audit is deterministic, and hold up to one model finding each and their own saved verdicts (each run holds, or does not hold, a verdict on the retired flag-old for every audit finding), under the gate's rule: what waits on the model's findings always holds back, and a question about a left-out finding only where some run marks left_out_reaches_view. A case that rule settles is followed through every sequence of up to three answers, each to a finding either run asks about, with no label or a label its question shows, and applied to both runs, as one decision file is: no reached state changes either run's counts. Some cases settle only because of the rule, and on some cases a run marks, a reached state changes some run's counts or makes one of its findings wait; on others the runs try answers that no question offers there, and the case waits all the same.
    """
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    model_pool = {"caught": PENDING_FINDINGS["caught"]} | {
        name: AUDIT_SHAPED_FINDINGS[name]
        for name in ("spanning port and flag", "spanning flag and flag-new")
    }
    audit_findings = AUDIT_FINDINGS | CHAINED_AUDIT_FINDINGS
    ids = {name: finding_key(f) for name, f in (model_pool | audit_findings).items()}
    decided = {ids["audit decided as a retired label"]: "flag-old"}
    judgements = {
        ids["audit with a stale verdict"]: Judgement(
            verdict="same_defect", defect_id="anchor", reason="the same anchor"
        )
    }
    left_out_kinds = ("audit_undecided", "audit_stale_judgement")
    outcome = Counter()
    for audit_size in range(3):
        for audit in itertools.combinations(audit_findings, audit_size):
            shared = [audit_findings[name] for name in audit]
            # A run: its model finding, if any, and whether it holds its own verdicts; the rule reads every run alike, so each pair of runs is taken once.
            for first, second in itertools.combinations_with_replacement(
                list(itertools.product([None, *model_pool], (False, True))), 2
            ):
                reports = [
                    (
                        make_report([*shared, *([model_pool[name]] if name else [])]),
                        judgements
                        | (
                            {
                                ids[audit_name]: Judgement(
                                    verdict="same_defect",
                                    defect_id="flag-old",
                                    reason="judged before flag-new replaced it",
                                )
                                for audit_name in audit
                            }
                            if held
                            else {}
                        ),
                    )
                    for name, held in (first, second)
                ]

                def scored(decisions: dict[str, str]) -> list[ViewCase]:
                    return [
                        model_only_counts(case, report, decisions, [], verdicts)[1]
                        for report, verdicts in reports
                    ]

                def counts(runs: list[ViewCase]) -> list[tuple[int, int, int, int]]:
                    return [
                        (
                            len(run.result.matched),
                            len(run.result.extra),
                            run.result.matched_if_credited_count,
                            run.result.extra_if_credited_count,
                        )
                        for run in runs
                        if run.result is not None
                    ]

                runs = scored(decided)
                reached = any(run.left_out_reaches_view for run in runs)
                own = [
                    q
                    for run in runs
                    for q in run.waiting
                    if q.pending_kind not in left_out_kinds
                ]
                left_out = [
                    q
                    for run in runs
                    for q in run.waiting
                    if q.pending_kind in left_out_kinds
                ]
                settled = not own and not (left_out and reached)
                if not settled and not reached:
                    continue
                else:
                    initial = counts(runs)
                # Breadth first: one decision applies to both runs.
                frontier = [decided]
                visited: set[frozenset[tuple[str, str]]] = set()
                moved = False
                for answer_count in range(4):
                    following: list[dict[str, str]] = []
                    for decisions in frontier:
                        if frozenset(decisions.items()) in visited:
                            continue
                        else:
                            visited.add(frozenset(decisions.items()))
                        now = scored(decisions)
                        own_now = {
                            q.finding_id
                            for run in now
                            for q in run.waiting
                            if q.pending_kind not in left_out_kinds
                        }
                        moved = moved or counts(now) != initial or bool(own_now)
                        assert not (settled and counts(now) != initial), (
                            audit,
                            first,
                            second,
                            decisions,
                        )
                        # What any run's question about a finding offers: runs with their own verdicts offer different labels.
                        offered: dict[str, set[str]] = {}
                        for run in now:
                            for q in run.waiting:
                                offered.setdefault(q.finding_id, set()).update(
                                    answers_of(q)
                                )
                        if answer_count < 3:
                            following.extend(
                                decisions | {finding_id: answer}
                                for finding_id, answers in offered.items()
                                for answer in sorted(answers)
                            )
                        else:
                            pass
                    frontier = following
                if settled:
                    outcome["settled only by the rule" if left_out else "settled"] += 1
                else:
                    # Marked: some answers reach the view, or the runs try an answer no question offers yet, which keeps the case waiting.
                    outcome["marked and reached" if moved else "marked"] += 1
    assert outcome["settled only by the rule"] > 0
    assert outcome["marked and reached"] > 0


def model_only_scoring(
    case: ReplayCase,
    report: Report,
    decisions: dict[str, str],
    groups: list[DuplicateGroup],
    judgements: dict[str, Judgement],
    natives: list[str | None] | None = None,
) -> tuple[object, ...] | str:
    """What model_only makes of a case: every finding's record, the caught, missed and false-positive findings, the credited counts and the merged findings; or why it leaves the case out."""
    scored = score_view_case(
        "model_only",
        case,
        report,
        source_module.recover_sources(
            report.findings, natives or [None] * len(report.findings)  # type: ignore[arg-type]
        ),
        EVIDENCE_V2,
        decisions,
        groups,
        judgements=judgements,
    )
    if scored.result is None:
        return scored.excluded
    else:
        return (
            [record.model_dump() for record in scored.result.match_records],
            scored.result.matched,
            scored.result.missed,
            [finding_key(f) for f in scored.result.extra],
            scored.result.matched_if_credited_count,
            scored.result.extra_if_credited_count,
            scored.merged,
        )


def confirmed(*finding_ids: str) -> DuplicateGroup:
    return DuplicateGroup(
        group_id="+".join(finding_ids),
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=list(finding_ids),
        status="confirmed",
        decided_by="maintainer",
    )


@pytest.mark.docs_review_exhaustive
def test_model_only_never_depends_on_the_audit_on_every_small_case(
    remembered_wording: None,
) -> None:
    """Exhaustive over cases of one or two model findings, with and without a confirmed group of the two, and up to two of the audit's: with the model's findings held fixed, one more audit finding, a decision on an audit finding (no label, any label of the case, the retired flag-old), a saved verdict on one, the audit's findings in the other order, and a confirmed group that adds an audit member to the model's findings change nothing model_only scores, while an audit finding whose source becomes unknown, or that follows the model's findings, still leaves the case out of model_only as a whole."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    model_findings = {
        name: PENDING_FINDINGS[name] for name in ("caught", "on the flag line")
    } | AUDIT_SHAPED_FINDINGS
    audit_findings = AUDIT_FINDINGS | CHAINED_AUDIT_FINDINGS
    answers = ["none", *(label.defect_id for label in case.labeled_defects), "flag-old"]
    verdicts = [
        Judgement(verdict="same_defect", defect_id=label, reason="the same")
        for label in ("anchor", "flag-old")
    ]
    unknown = "unknown source"
    compared = 0
    for size in (1, 2):
        for present in itertools.combinations(model_findings, size):
            model_part = [model_findings[name] for name in present]
            model_ids = [finding_key(f) for f in model_part]
            groupings = [[], [confirmed(*model_ids)]] if size == 2 else [[]]
            for groups, audit_size in itertools.product(groupings, (0, 1, 2)):
                for audit in itertools.combinations(audit_findings, audit_size):
                    audit_part = [audit_findings[name] for name in audit]
                    report = make_report([*audit_part, *model_part])
                    before = model_only_scoring(case, report, {}, groups, {})
                    after = [
                        model_only_scoring(
                            case,
                            make_report([*audit_part, f, *model_part]),
                            {},
                            groups,
                            {},
                        )
                        for name, f in audit_findings.items()
                        if name not in audit and audit_size < 2
                    ]
                    for f in audit_part:
                        audit_id = finding_key(f)
                        after += [
                            model_only_scoring(case, report, {audit_id: a}, groups, {})
                            for a in answers
                        ]
                        after += [
                            model_only_scoring(case, report, {}, groups, {audit_id: v})
                            for v in verdicts
                        ]
                        after.append(
                            model_only_scoring(
                                case,
                                report,
                                {},
                                [*groups, confirmed(audit_id, model_ids[0])],
                                {},
                            )
                        )
                        if size == 2:
                            # Against the same group without the audit's member.
                            assert model_only_scoring(
                                case, report, {}, [confirmed(audit_id, *model_ids)], {}
                            ) == model_only_scoring(
                                case, report, {}, [confirmed(*model_ids)], {}
                            ), (
                                present,
                                audit,
                            )
                            compared += 1
                        else:
                            pass
                    if audit_size == 2:
                        after.append(
                            model_only_scoring(
                                case,
                                make_report([*reversed(audit_part), *model_part]),
                                {},
                                groups,
                                {},
                            )
                        )
                    else:
                        pass
                    assert isinstance(before, tuple), (present, audit)
                    assert all(scored == before for scored in after), (present, audit)
                    compared += len(after)
                    for index in range(audit_size):
                        natives: list[str | None] = [None] * len(report.findings)
                        natives[index] = "unknown"
                        # A native source other than the audit's also ends the audit's leading run, so a later audit finding is unknown too.
                        assert str(
                            model_only_scoring(case, report, {}, groups, {}, natives)
                        ).startswith(unknown)
                    if audit_part:
                        assert (
                            model_only_scoring(
                                case,
                                make_report([*model_part, *audit_part]),
                                {},
                                groups,
                                {},
                            )
                            == f"{unknown}: {audit_size} findings could not be attributed"
                        )
                    else:
                        pass
    assert compared == 7000


@pytest.mark.parametrize("recorded", ["failed", "not_executed", "skipped"])
def test_the_audits_execution_record_never_moves_model_only(
    tmp_path: Path, recorded: str
) -> None:
    """A report's record of how the audit ran changes what audit_only can score and nothing model_only scores or waits on, the audit's findings still in the report."""
    case = make_case("e", labels=[port_label(), FLAG_LABEL])
    # The model's finding on the port line, worded unlike port, waits in model_only whatever the audit did.
    report = make_report(
        [
            AUDIT_FINDINGS["audit on the flag line"],
            AUDIT_SHAPED_FINDINGS["spanning port and flag"],
            PENDING_FINDINGS["on the port line"],
        ]
    )
    raw = json.loads(report.model_dump_json())
    raw["audit_execution"] = recorded
    plain = score_views(
        [case], write_run(tmp_path / "plain", [(case, report)]), THRESHOLDS, EVIDENCE_V2
    )
    with_record = score_views(
        [case], write_run(tmp_path / "recorded", [(case, raw)]), THRESHOLDS, EVIDENCE_V2
    )

    assert (
        with_record.cases[0]["views"]["model_only"]  # type: ignore[index]
        == plain.cases[0]["views"]["model_only"]  # type: ignore[index]
    )
    assert "pending_findings" in plain.cases[0]["views"]["model_only"]  # type: ignore[index, operator]
    assert plain.audit_execution == {"executed_with_findings": 1}
    assert with_record.audit_execution != plain.audit_execution


@pytest.mark.parametrize(
    "members",
    [
        ("caught", "stale", "false positive"),
        ("neutral", "stale", "on the flag line"),
        ("stale", "on the flag line", "false positive"),
        ("on the flag line", "on the port line", "false positive"),
        ("on the flag line", "on the port line"),
        ("false positive", "neutral"),
    ],
)
def test_a_group_stands_as_its_credited_then_stale_then_undecided_then_smallest_member(
    members: tuple[str, ...],
) -> None:
    """Which member stands for a confirmed group follows one order: a credited member (caught or neutral), then one whose decision is stale, then an undecided one, then any; the smallest finding id among equals. A stale member is never merged away."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL, HEADING_NIT, FLAG_NEW])
    report = make_report([PENDING_FINDINGS[name] for name in members])
    group = DuplicateGroup(
        group_id="g",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=[PENDING_IDS[name] for name in members],
        status="confirmed",
        decided_by="maintainer",
    )

    scored = score_view_case(
        "model_only",
        case,
        report,
        recover_by_marker(report.findings),
        EVIDENCE_V2,
        {PENDING_IDS["stale"]: "flag-old"},
        [group],
    )

    rank = {
        "caught": 0,
        "neutral": 0,
        "stale": 1,
        "on the flag line": 2,
        "on the port line": 2,
        "false positive": 3,
    }
    stands = min(members, key=lambda name: (rank[name], PENDING_IDS[name]))
    assert scored.merged == {
        PENDING_IDS[name]: PENDING_IDS[stands]
        for name in members
        if name != stands and name != "stale" and rank[name] > 0
    }


def test_a_stale_verdict_on_a_merged_away_member_still_waits() -> None:
    """A false positive a confirmed group merged away still carries its saved verdict on a label the case no longer has: decided for a label, it can conflict with another member, so it waits for a person like any other stale verdict."""
    case = make_case("s", labels=[port_label(), FLAG_LABEL])
    report = make_report(
        [PENDING_FINDINGS["caught"], PENDING_FINDINGS["false positive"]]
    )
    group = DuplicateGroup(
        group_id="g",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=[PENDING_IDS["caught"], PENDING_IDS["false positive"]],
        status="confirmed",
        decided_by="maintainer",
    )
    verdict = Judgement(verdict="same_defect", defect_id="anchor", reason="an anchor")

    def scored(decisions: dict[str, str]) -> ViewCase:
        return score_view_case(
            "model_only",
            case,
            report,
            recover_by_marker(report.findings),
            EVIDENCE_V2,
            decisions,
            [group],
            judgements={PENDING_IDS["false positive"]: verdict},
        )

    merged, decided = scored({}), scored({PENDING_IDS["false positive"]: "flag"})

    assert merged.merged == {PENDING_IDS["false positive"]: PENDING_IDS["caught"]}
    assert [(q.finding_id, q.pending_kind) for q in merged.waiting] == [
        (PENDING_IDS["false positive"], "stale_judgement")
    ]
    assert decided.result is not None
    assert (decided.merged, decided.result.matched) == ({}, [])
    assert {question.finding_id for question in decided.waiting} == set(
        group.finding_ids
    )
    disputed = next(
        question
        for question in decided.waiting
        if question.finding_id == PENDING_IDS["false positive"]
    )
    assert isinstance(disputed, DuplicateQuestion)
    assert disputed.previous_decision == "flag"
    assert disputed.judgement == verdict
    resolved = scored({PENDING_IDS["false positive"]: "port"})
    assert resolved.result is not None
    assert (resolved.result.matched, resolved.waiting) == (["port"], [])


def test_a_confirmed_group_needs_a_person(tmp_path: Path) -> None:
    path = tmp_path / "groups.json"
    path.write_text(
        json.dumps(
            [
                {
                    "group_id": "g",
                    "sample_id": "s",
                    "head_commit_sha": HEAD,
                    "finding_ids": ["a", "b"],
                    "status": "confirmed",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="names no decided_by"):
        load_duplicate_groups(path)


def test_denominators_are_the_same_in_every_view_and_metrics_say_when_they_cannot_exist(
    tmp_path: Path,
) -> None:
    hit = make_case("hit")
    failed = make_case("failed")
    clean = make_case("clean", labels=[])
    run = write_run(
        tmp_path / "run",
        [
            (hit, make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)])),
            (failed, make_report([], complete=False)),
            (clean, make_report([])),
        ],
    )

    views = score_views([hit, failed, clean], run, THRESHOLDS, LINES_V1)

    for view in ("legacy", "model_only", "audit_only"):
        f = figure(views.figures, view, "held_out")
        assert (f.case_count, f.complete_case_count) == (3, 2)
        assert f.completion_rate.value == round(2 / 3, 6)
    model_only = figure(views.figures, "model_only", "held_out")
    assert model_only.false_positives_per_case.value == 0.0
    assert model_only.precision.value == 1.0
    empty = figure(views.figures, "model_only", "calibration")
    assert empty.case_count == 0
    assert empty.precision.value == "not_computable"
    assert empty.recall.value == "not_computable"
    assert empty.f1.value == "not_computable"
    assert "n/c" in render_views(views)


def test_a_report_from_before_sources_existed_is_scored_from_its_markers(
    tmp_path: Path,
) -> None:
    # The fields of a v1.2 report, with no source field anywhere.
    case = make_case("s")
    raw = json.loads(
        make_report(
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]
        ).model_dump_json()
    )
    assert "finding_source" not in raw["findings"][0]
    run = write_run(tmp_path / "run", [(case, raw)])

    views = score_views([case], run, THRESHOLDS, LINES_V1)

    assert views.source_records == {
        "provided": False,
        "method": "marker, recovered while scoring",
    }
    assert counts(figure(views.figures, "model_only", "held_out")) == (1, 0, 0)
    assert counts(figure(views.figures, "legacy", "held_out")) == (1, 1, 0)


def test_views_use_only_reports_of_the_same_input(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_pe()]))])
    changed = case.model_copy(update={"title": "Another title"})

    views = score_views([changed], run, THRESHOLDS, LINES_V1)

    assert views.fresh_replay_required == {
        "s": "the title or the text visible to the reviewer changed"
    }
    assert figure(views.figures, "legacy", "held_out").case_count == 0


# Inputs a view refuses


def test_views_refuse_match_decisions_that_lines_v1_would_ignore(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = make_case("s")
    claim = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    run = write_run(tmp_path / "run", [(case, make_report([claim]))])
    decisions = {("s", HEAD): {finding_key(claim): "port"}}

    # lines-v1 never leaves a match to a person: a decision would be announced, not used.
    with pytest.raises(ValueError, match="need the evidence-v2 scoring"):
        score_views([case], run, THRESHOLDS, LINES_V1, decisions=decisions)
    assert (
        score_views(
            [case], run, THRESHOLDS, EVIDENCE_V2, decisions=decisions
        ).match_decisions_count
        == 1
    )

    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8")
    question = MatchQuestion(
        sample_id="s",
        head_commit_sha=HEAD,
        finding_id=finding_key(claim),
        rule_id=claim.rule_id,
        file_path=claim.file_path,
        line_start=5,
        line_end=5,
        quote=claim.quote,
        claim=claim.claim,
        ambiguity="lines_only",
        labels=[port_label()],
        decision="port",
        decided_by="maintainer",
    )
    decided = tmp_path / "decided.json"
    decided.write_text(json.dumps([question.model_dump(mode="json")]), encoding="utf-8")
    arguments = [
        "--cases",
        str(cases_file),
        "--run",
        str(run),
        "--scoring",
        "lines-v1",
        "--match-decisions",
        str(decided),
    ]
    capsys.readouterr()

    # The same refusal and exit code as rescore.
    assert (
        main(["views", *arguments, "--output-directory", str(tmp_path / "views")]) == 1
    )
    assert main(["rescore", *arguments, "--output-directory", str(tmp_path / "r")]) == 1
    assert capsys.readouterr().err.count("need the evidence-v2 scoring") == 2


def test_views_refuse_a_run_that_lists_a_case_twice(tmp_path: Path) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_pe()]))])
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    (run / "cases.json").write_text(json.dumps(rows + rows), encoding="utf-8")

    # As rescore: which of the two rows is the run's own cannot be told.
    with pytest.raises(ValueError, match="repeats a sample id"):
        score_views([case], run, THRESHOLDS, LINES_V1)


def test_duplicate_groups_saved_with_a_byte_order_mark_are_read(
    tmp_path: Path,
) -> None:
    group = DuplicateGroup(
        group_id="g",
        sample_id="s",
        head_commit_sha=HEAD,
        finding_ids=["x", "y"],
        status="confirmed",
        decided_by="maintainer",
    )
    path = tmp_path / "groups.json"
    # Notepad and Excel on Windows save UTF-8 with a byte order mark.
    path.write_text(json.dumps([group.model_dump(mode="json")]), encoding="utf-8-sig")

    assert load_duplicate_groups(path) == [group]


# audit_only on the whole declared sample and the audit's execution.


def sample_audit_labels(cases: list[ReplayCase]) -> AuditLabelSet:
    return AuditLabelSet(
        sampling="Synthetic cases with two applicable rules each",
        sample=[(case.sample_id, case.head_commit_sha) for case in cases],
        labels=[
            AuditLabel(
                sample_id=case.sample_id,
                head_commit_sha=case.head_commit_sha,
                rule_id=rule,
                expectation="should_trigger",
                policy_version="2026-12-14.1",
                status="final",
                sources=[
                    LabelSource(
                        source_type="independent_human_adjudication",
                        adjudication_status="final",
                        decided_by=person,
                    )
                    for person in ("annotator-a", "annotator-b")
                ],
            )
            for case in cases
            for rule in ("CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE")
        ],
    )


@pytest.mark.parametrize("allow_partial", [False, True])
@pytest.mark.parametrize("problem", ["no_report", "no_source", "empty_differs"])
def test_audit_sample_retains_unscorable_cases(
    tmp_path: Path, problem: str, allow_partial: bool
) -> None:
    """A missing observation must neither disappear nor count as two false negatives."""
    known, missing = make_case("known"), make_case("missing")
    reports = [(known, make_report([audit_cc(), audit_pe()]))]
    if problem == "no_source":
        reports.append((missing, make_report([audit_cc(), audit_pe()])))
    elif problem == "empty_differs":
        reports.append((missing, make_report([])))
    run = write_run(tmp_path / "run", reports)
    sources = recover_run_sources(
        run,
        ["known", "missing"] if problem == "empty_differs" else ["known"],
        audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
            findings=[audit_cc(), audit_pe()], input_hash_check="matched"
        ),
    )
    if problem == "empty_differs":
        assert sources.cases[-1].audit_rerun == "differs"
    cases = [known, missing]
    result = score_views(
        cases,
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=sources,
        audit_labels=sample_audit_labels(cases),
        allow_partial_audit=allow_partial,
    )
    for split in ("held_out", "total"):
        audit = figure(result.figures, "audit_only", split)
        if allow_partial:
            assert counts(audit) == (2, 0, 0)
            assert "partial" in render_views(result).lower()
        else:
            assert audit.recall.value == "not_computable"
        detail = audit.audit_detail
        assert detail is not None
        assert detail["sampled_case_count"] == 2
        assert detail["expected_label_count"] == 4
        assert detail.get("partial") is allow_partial
        assert len(detail["missing_labels"]) == 2
        assert all("missing" in item for item in detail["missing_labels"])


@pytest.mark.parametrize("evidence", ["verified_positive", "verified_empty", "absent"])
def test_audit_evidence_is_independent_of_model_completion(
    tmp_path: Path, evidence: str
) -> None:
    """Model failure must not erase a verified audit, including one with zero findings."""
    case = make_case("failed_model")
    findings = [audit_cc(), audit_pe()] if evidence == "verified_positive" else []
    run = write_run(tmp_path / "run", [(case, make_report(findings, complete=False))])
    if evidence == "absent":
        sources = recover_run_sources(run, [])
    else:
        sources = recover_run_sources(
            run,
            [case.sample_id],
            audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
                findings=findings, input_hash_check="matched"
            ),
        )
        assert sources.cases[0].audit_rerun == "matched"
    result = score_views(
        [case],
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=sources,
        audit_labels=sample_audit_labels([case]),
    )
    assert figure(result.figures, "model_only", "held_out").complete_case_count == 0
    audit = figure(result.figures, "audit_only", "held_out")
    if evidence == "absent":
        assert audit.recall.value == "not_computable"
    elif evidence == "verified_positive":
        assert counts(audit) == (2, 0, 0)
    else:
        assert counts(audit) == (0, 0, 2)


def verified_sources(run: Path, sample_ids: list[str]) -> SourceRecords:
    """Source records whose audit re-run reproduced each report's audit findings on the same input."""
    reruns = {
        sample_id: [
            f
            for f in Report.model_validate_json(
                (run / sample_id / "report.json").read_text(encoding="utf-8")
            ).findings
            if f.change_relation == "introduced"
        ]
        for sample_id in sample_ids
    }
    return recover_run_sources(
        run,
        sample_ids,
        audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
            findings=reruns[sample_id], input_hash_check="matched"
        ),
    )


def test_a_missing_report_is_excluded_with_its_reason_and_partial_shows_coverage(
    tmp_path: Path,
) -> None:
    # One sampled case has no report in the run.
    known, absent = make_case("known"), make_case("absent")
    run = write_run(tmp_path / "run", [(known, make_report([audit_cc(), audit_pe()]))])
    cases = [known, absent]

    result = score_views(
        cases,
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=verified_sources(run, ["known"]),
        audit_labels=sample_audit_labels(cases),
        allow_partial_audit=True,
    )

    audit = figure(result.figures, "audit_only", "held_out")
    assert (audit.declared_case_count, audit.effective_case_count) == (2, 1)
    assert audit.excluded_by_reason == {"no report": 1}
    assert audit.effective_coverage.value == 0.5
    detail = audit.audit_detail
    assert detail is not None
    assert detail["partial"] is True
    assert (detail["declared_label_count"], detail["valid_label_count"]) == (4, 2)
    assert detail["missing_label_count"] == 2 and detail["coverage"] == 0.5
    assert detail["missing_by_reason"] == {"no report": 2}
    assert detail["missing_labels"] == [
        "absent CONTRIBUTOR_CHECKLIST: missing (no report: the run has no report)",
        "absent PERFORMANCE_EVIDENCE: missing (no report: the run has no report)",
    ]
    # The technical views count the same declared case as excluded for the same reason.
    legacy = figure(result.figures, "legacy", "held_out")
    assert (legacy.declared_case_count, legacy.effective_case_count) == (2, 1)
    assert legacy.excluded_by_reason == {"no report": 1}
    assert result.case_coverage["held_out"] == {
        "declared": 2,
        "with_report": 1,
        "scored": 1,
        "model_complete": 1,
    }
    assert "audit_only (partial)" in render_views(result)


def test_views_md_reports_audit_execution_apart_from_labels_that_are_not_final(
    tmp_path: Path,
) -> None:
    """views.md once showed audit_only as fully covered (1/1, coverage 1.00, none excluded) while none of its labels was final."""
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_cc(), audit_pe()]))])
    labels = sample_audit_labels([case])
    proposed = labels.model_copy(
        update={
            "labels": [
                label.model_copy(update={"status": "proposed"})
                for label in labels.labels
            ]
        }
    )

    text = render_views(
        score_views(
            [case],
            run,
            THRESHOLDS,
            LINES_V1,
            source_records=verified_sources(run, ["s"]),
            audit_labels=proposed,
        )
    )

    assert "| audit_only | held_out | 1/1 | 1.00 | none |" not in text
    [row] = [
        line for line in text.splitlines() if line.startswith("| held_out | 1 of 1")
    ]
    assert "1 of 1 sampled cases (executed_with_findings 1) | none | 0 of 2 |" in row
    assert (
        "not computable: 2 of 2 sampled case-rule labels are missing (label not final)"
        in row
    )


def test_without_a_valid_label_a_partial_audit_is_still_not_computable(
    tmp_path: Path,
) -> None:
    case = make_case("quiet")
    run = write_run(tmp_path / "run", [(case, make_report([]))])

    audit = figure(
        score_views(
            [case],
            run,
            THRESHOLDS,
            LINES_V1,
            audit_labels=sample_audit_labels([case]),
            allow_partial_audit=True,
        ).figures,
        "audit_only",
        "held_out",
    )

    # An empty report with no verified re-run does not prove the audit ran.
    assert audit.recall.value == "not_computable"
    assert "no valid label" in audit.recall.reason
    assert counts(audit) == (None, None, None)
    assert audit.audit_detail is not None
    assert audit.audit_detail["missing_by_reason"] == {"audit execution unconfirmed": 2}


def test_a_report_written_without_collecting_the_change_shows_the_audit_did_not_run(
    tmp_path: Path,
) -> None:
    # A generic replay error alone does not identify the stage that failed.
    case = make_case("failed")
    raw = json.loads(make_report([], complete=False).model_dump_json())
    raw.update(
        policy_version="",
        review_input_sha256="",
        prompt_version="",
        audit_execution="not_executed",
    )
    run = write_run(tmp_path / "run", [(case, raw)])

    result = score_views(
        [case],
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=recover_run_sources(run, [case.sample_id]),
        audit_labels=sample_audit_labels([case]),
        allow_partial_audit=True,
    )

    audit = figure(result.figures, "audit_only", "held_out")
    assert audit.audit_detail is not None
    assert audit.audit_detail["execution_states"] == {"not_executed": 1}
    assert audit.audit_detail["missing_by_reason"] == {"audit not executed": 2}
    assert result.audit_execution == {"not_executed": 1}


@pytest.mark.parametrize("recorded", ["error", "skipped", "FAILED", "executed"])
def test_an_unknown_audit_execution_value_leaves_the_audit_unconfirmed(
    tmp_path: Path, recorded: str
) -> None:
    case = make_case("odd")
    raw = json.loads(make_report([]).model_dump_json())
    raw["audit_execution"] = recorded
    run = write_run(tmp_path / "run", [(case, raw)])
    sources = recover_run_sources(
        run,
        [case.sample_id],
        audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
            findings=[], input_hash_check="matched"
        ),
    )

    result = score_views(
        [case],
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=sources,
        audit_labels=sample_audit_labels([case]),
        allow_partial_audit=True,
    )

    assert result.audit_execution == {"unconfirmed": 1}
    audit = figure(result.figures, "audit_only", "held_out")
    assert audit.audit_detail is not None
    assert audit.audit_detail["valid_label_count"] == 0


def test_a_label_judged_under_another_policy_version_is_missing(
    tmp_path: Path,
) -> None:
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, make_report([audit_cc(), audit_pe()]))])
    labels = sample_audit_labels([case])
    labels.labels[0] = labels.labels[0].model_copy(update={"policy_version": "R0"})

    audit = figure(
        score_views(
            [case],
            run,
            THRESHOLDS,
            LINES_V1,
            source_records=verified_sources(run, ["s"]),
            audit_labels=labels,
            allow_partial_audit=True,
        ).figures,
        "audit_only",
        "held_out",
    )

    # The audit ran 2026-12-14.1; a label judged under R0 is not scored against it.
    assert counts(audit) == (1, 0, 0)
    assert audit.audit_detail is not None
    assert audit.audit_detail["missing_by_reason"] == {"policy version mismatch": 1}


def test_views_may_differ_in_effective_cases_but_never_in_the_cases_they_saw(
    tmp_path: Path,
) -> None:
    # The same raw sample, a smaller effective sample in audit_only.
    verified, unconfirmed = make_case("verified"), make_case("unconfirmed")
    run = write_run(
        tmp_path / "run",
        [
            (verified, make_report([audit_cc(), audit_pe()])),
            (unconfirmed, make_report([])),
        ],
    )
    cases = [verified, unconfirmed]

    result = score_views(
        cases,
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=verified_sources(run, ["verified"]),
        audit_labels=sample_audit_labels(cases),
        allow_partial_audit=True,
    )

    for view in ("legacy", "model_only", "audit_only"):
        f = figure(result.figures, view, "held_out")
        assert (f.case_count, f.complete_case_count) == (2, 2)
    assert figure(result.figures, "legacy", "held_out").effective_case_count == 2
    audit = figure(result.figures, "audit_only", "held_out")
    assert audit.effective_case_count == 1
    assert audit.excluded_by_reason == {"audit execution unconfirmed": 1}


@pytest.mark.parametrize(
    "other",
    [("other", HEAD), ("verified", "c" * 40)],
    ids=["same counts, another case", "same case, another head"],
)
def test_equal_counts_of_other_cases_are_not_the_same_denominator(
    tmp_path: Path, other: tuple[str, str]
) -> None:
    # The counts agree, the cases do not.
    case = make_case("verified")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    figures = score_views([case], run, THRESHOLDS, LINES_V1).figures
    held_out = [f for f in figures if f.split == "held_out"]
    ours = (frozenset({("verified", HEAD)}), frozenset({("verified", HEAD)}))
    theirs = (frozenset({other}), frozenset({other}))

    check_same_denominators(held_out, {("legacy", "held_out"): ours})
    with pytest.raises(ValueError, match="different cases on held_out"):
        check_same_denominators(
            held_out,
            {("legacy", "held_out"): ours, ("model_only", "held_out"): theirs},
        )


def test_no_common_effective_case_leaves_the_comparison_not_computable(
    tmp_path: Path,
) -> None:
    # Every model review failed, so no technical view scores any case.
    case = make_case("failed")
    run = write_run(tmp_path / "run", [(case, make_report([], complete=False))])

    result = score_views([case], run, THRESHOLDS, LINES_V1)

    [held_out] = [c for c in result.common_sample if c.split == "held_out"]
    assert (held_out.declared_case_count, held_out.common_case_count) == (1, 0)
    assert held_out.coverage.value == 0.0
    for view in ("legacy", "model_only"):
        assert held_out.figures[view]["precision"]["value"] == "not_computable"
        assert held_out.figures[view]["true_positive_count"] is None
    assert any("cannot be compared" in w for w in held_out.warnings)


def test_the_common_sample_repeats_the_views_when_they_scored_the_same_cases(
    tmp_path: Path,
) -> None:
    hit = make_case("hit")
    run = write_run(
        tmp_path / "run",
        [(hit, make_report([audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)]))],
    )

    result = score_views([hit], run, THRESHOLDS, LINES_V1)

    [total] = [c for c in result.common_sample if c.split == "total"]
    assert total.common_case_count == 1 and total.coverage.value == 1.0
    for view in ("legacy", "model_only"):
        f = figure(result.figures, view, "total")
        common = total.figures[view]
        assert (
            common["true_positive_count"],
            common["false_positive_count"],
            common["false_negative_count"],
        ) == counts(f)


# A case model_only cannot attribute leaves the view as a whole

UNRELATED_CLAIM = "Unrelated wording about caching layers."


def test_model_only_excludes_the_entire_unknown_case(tmp_path: Path) -> None:
    """model_only used to count the label of a case whose findings it could not attribute as a miss of the model."""
    known, unknown = make_case("known"), make_case("unknown")
    run = write_run(
        tmp_path / "run",
        [
            (known, make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)])),
            (unknown, make_report([audit_pe()])),
        ],
    )
    sources = recover_run_sources(run, ["known"])
    result = score_views(
        [known, unknown], run, THRESHOLDS, LINES_V1, source_records=sources
    )
    assert counts(figure(result.figures, "legacy", "held_out")) == (1, 1, 1)
    assert counts(figure(result.figures, "model_only", "held_out")) == (1, 0, 0)


def test_model_only_reports_the_excluded_unknown_case(tmp_path: Path) -> None:
    """The excluded case is counted with its reason, the views do not refuse the run, and the common sample shrinks to the case both views score."""
    known, unknown = make_case("known"), make_case("unknown")
    run = write_run(
        tmp_path / "run",
        [
            (known, make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)])),
            (unknown, make_report([audit_pe()])),
        ],
    )
    result = score_views(
        [known, unknown],
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=recover_run_sources(run, ["known"]),
    )

    model_only = figure(result.figures, "model_only", "held_out")
    # The run-level denominators stay the same in every view.
    assert (model_only.case_count, model_only.complete_case_count) == (2, 2)
    # The view's own effective sample leaves the unknown case out, with its reason.
    assert (model_only.declared_case_count, model_only.effective_case_count) == (2, 1)
    assert model_only.excluded_case_count == 1
    assert model_only.excluded_by_reason == {"unknown source": 1}
    assert model_only.effective_coverage.value == 0.5
    # Its labels and findings are in no figure, and one case divides the false positives.
    assert model_only.false_positives_per_case.value == 0.0
    assert model_only.scored_finding_count == 1
    # legacy scores unknown findings, so it keeps both cases.
    legacy = figure(result.figures, "legacy", "held_out")
    assert (legacy.effective_case_count, legacy.excluded_by_reason) == (2, {})
    # Compared on common cases, the technical views share only the known case.
    [held_out] = [c for c in result.common_sample if c.split == "held_out"]
    assert held_out.common_case_count == 1
    assert held_out.coverage.value == 0.5
    assert held_out.figures["legacy"]["true_positive_count"] == 1
    assert held_out.figures["legacy"]["false_negative_count"] == 0
    assert held_out.figures["legacy"]["effective_case_count"] == 2


@pytest.mark.parametrize(
    "findings, natives, rerun, model_only_counts, excluded, legacy_counts",
    [
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            [None, None],
            None,
            (1, 0, 0),
            {},
            (1, 1, 0),
        ),
        (
            [
                model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
                model("OTHER", 40, UNRELATED_CLAIM),
            ],
            [None, "someone"],
            None,
            (0, 0, 0),
            {"unknown source": 1},
            (1, 1, 0),
        ),
        (
            [model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["someone"],
            None,
            (0, 0, 0),
            {"unknown source": 1},
            (1, 0, 0),
        ),
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["deterministic_audit", None],
            None,
            (1, 0, 0),
            {},
            (1, 1, 0),
        ),
        (
            [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
            ["model_reviewer", None],
            None,
            (0, 0, 0),
            {"unknown source": 1},
            (1, 1, 0),
        ),
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            [None, None],
            [],
            (0, 0, 0),
            {"unknown source": 1},
            (1, 1, 0),
        ),
        ([], [], [], (0, 0, 1), {}, (0, 0, 1)),
    ],
    ids=[
        "all known",
        "mixed known and unknown",
        "all unknown",
        "partial native sources that the marker completes",
        "partial native sources the marker cannot complete",
        "the audit re-run does not reproduce the report",
        "an empty report whose audit re-run is verified",
    ],
)
def test_a_case_leaves_model_only_exactly_when_a_finding_has_no_known_source(
    tmp_path: Path,
    findings: list[Finding],
    natives: list[str | None],
    rerun: list[Finding] | None,
    model_only_counts: tuple[int, int, int],
    excluded: dict[str, int],
    legacy_counts: tuple[int, int, int],
) -> None:
    """model_only once scored the attributable findings of such a case and counted its labels as misses; legacy must stay as it was."""
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, raw_report(findings, natives))])
    sources = recover_run_sources(
        run,
        ["s"],
        audit_rerun_for=(
            None
            if rerun is None
            else lambda sample_id: lambda report: AuditRerun(
                findings=rerun, input_hash_check="matched"
            )
        ),
    )

    result = score_views([case], run, THRESHOLDS, LINES_V1, source_records=sources)

    model_only = figure(result.figures, "model_only", "held_out")
    assert counts(model_only) == model_only_counts
    assert model_only.excluded_by_reason == excluded
    assert model_only.effective_case_count == (0 if excluded else 1)
    assert (model_only.case_count, model_only.complete_case_count) == (1, 1)
    row = result.cases[0]["views"]["model_only"]  # type: ignore[index]
    assert ("excluded" in row) is bool(excluded)
    assert ("matched" in row) is not bool(excluded)
    assert counts(figure(result.figures, "legacy", "held_out")) == legacy_counts
    if not findings:
        # An empty report proves nothing alone; the verified re-run does, and it is scored.
        assert result.audit_execution == {"executed_without_findings": 1}
    else:
        pass


@pytest.mark.parametrize(
    "findings, natives",
    [
        (
            [
                model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
                model("OTHER", 40, UNRELATED_CLAIM),
            ],
            [None, "someone"],
        ),
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["model_reviewer", None],
        ),
        (
            [model("DOCS_MATCH_CODE", 5, PORT_CLAIM), audit_pe()],
            ["model_reviewer", "deterministic_audit"],
        ),
        (
            [finding("DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="pre_existing")],
            ["model_reviewer"],
        ),
        (
            [audit_pe(), model("DOCS_MATCH_CODE", 5, PORT_CLAIM)],
            ["deterministic_audit", None],
        ),
    ],
    ids=[
        "an unrecognized native source",
        "an audit-shaped finding that is the model's",
        "an audit finding after the model's",
        "a model finding with another marker",
        "native fields that agree with the marker",
    ],
)
def test_views_read_a_finding_source_field_with_or_without_source_records(
    tmp_path: Path, findings: list[Finding], natives: list[str | None]
) -> None:
    """Without source records views placed every finding by the marker and ignored the finding's own source field, so model_only excluded a case or scored a model finding as the audit's depending on whether --sources was given."""
    case = make_case("s")
    run = write_run(tmp_path / "run", [(case, raw_report(findings, natives))])

    without = score_views([case], run, THRESHOLDS, EVIDENCE_V2)
    recorded = score_views(
        [case],
        run,
        THRESHOLDS,
        EVIDENCE_V2,
        source_records=recover_run_sources(run, ["s"]),
    )

    assert without.figures == recorded.figures
    assert without.cases == recorded.cases
    assert without.source_records["method"] == (
        "native source fields, else the marker, recovered while scoring"
    )


def test_the_views_command_scores_native_sources_alike_with_and_without_sources(
    tmp_path: Path,
) -> None:
    """views without --sources excluded a case whose model finding names its own source and counted a model false positive of the audit's shape as the audit's; with --sources the same run scored both cases."""
    first, second = make_case("case-a"), make_case("case-b")
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([c.model_dump(mode="json") for c in (first, second)]),
        encoding="utf-8",
    )
    run = write_run(
        tmp_path / "run",
        [
            (
                first,
                raw_report(
                    [
                        finding(
                            "DOCS_MATCH_CODE", 5, PORT_CLAIM, relation="pre_existing"
                        )
                    ],
                    ["model_reviewer"],
                ),
            ),
            (
                second,
                raw_report(
                    [
                        finding(
                            "PERFORMANCE_EVIDENCE",
                            30,
                            "The page promises a 3x speedup that no benchmark supports.",
                            relation="introduced",
                        ),
                        model("DOCS_MATCH_CODE", 5, PORT_CLAIM),
                    ],
                    ["model_reviewer", "model_reviewer"],
                ),
            ),
        ],
    )
    sources = tmp_path / "sources.json"
    command = ["--cases", str(cases_file), "--run", str(run)]
    assert main(["sources", *command, "--output", str(sources)]) == 0
    saved = {}
    for name, extra in (("without", []), ("with", ["--sources", str(sources)])):
        output = tmp_path / f"views-{name}"
        arguments = [*command, "--scoring", "evidence-v2", "--output-directory"]
        assert main(["views", *arguments, str(output), *extra]) == 0
        saved[name] = json.loads((output / "views.json").read_text(encoding="utf-8"))

    for views in saved.values():
        total = next(
            f
            for f in views["figures"]
            if (f["view"], f["split"]) == ("model_only", "total")
        )
        assert (
            total["true_positive_count"],
            total["false_positive_count"],
            total["false_negative_count"],
            total["effective_case_count"],
        ) == (2, 1, 0, 2)
    assert saved["without"]["cases"] == saved["with"]["cases"]


def test_no_effective_case_leaves_model_only_not_computable_over_the_whole_split(
    tmp_path: Path,
) -> None:
    """With every case of a split excluded, failed or without a report, model_only must report nothing it cannot support and keep every dataset case declared."""
    unknown, failed, absent = (
        make_case("unknown"),
        make_case("failed"),
        make_case("absent"),
    )
    run = write_run(
        tmp_path / "run",
        [
            (unknown, raw_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)], ["x"])),
            (failed, make_report([], complete=False)),
        ],
    )
    cases = [unknown, failed, absent]

    result = score_views(
        cases,
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=recover_run_sources(run, ["unknown", "failed"]),
    )

    model_only = figure(result.figures, "model_only", "held_out")
    assert counts(model_only) == (0, 0, 0)
    assert (model_only.declared_case_count, model_only.effective_case_count) == (3, 0)
    assert model_only.excluded_by_reason == {
        "incomplete review": 1,
        "no report": 1,
        "unknown source": 1,
    }
    assert model_only.effective_coverage.value == 0.0
    for value in (
        model_only.precision,
        model_only.recall,
        model_only.f1,
        model_only.false_positives_per_case,
    ):
        assert value.value == "not_computable" and value.reason
    assert model_only.false_positives_per_case.reason == "no effective cases"
    legacy = figure(result.figures, "legacy", "held_out")
    assert (legacy.declared_case_count, legacy.effective_case_count) == (3, 1)
    assert legacy.excluded_by_reason == {"incomplete review": 1, "no report": 1}
    assert counts(legacy) == (1, 0, 0)
    [held_out] = [c for c in result.common_sample if c.split == "held_out"]
    assert (held_out.declared_case_count, held_out.common_case_count) == (3, 0)
    assert held_out.figures["model_only"]["true_positive_count"] is None
    text = render_views(result)
    assert (
        "| model_only | held_out | 0/3 | 0.00 | incomplete review 1, no report 1, "
        "unknown source 1 |" in text
    )
    assert (
        "1 findings of unknown source are left out of this view, and with them 1 complete cases as a whole"
        in text
    )


def test_views_json_and_views_md_name_the_excluded_case(tmp_path: Path) -> None:
    """views.json and views.md must say which case model_only left out and why, against the whole split."""
    known, unknown = make_case("known"), make_case("unknown")
    run = write_run(
        tmp_path / "run",
        [
            (known, make_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)])),
            (unknown, raw_report([model("DOCS_MATCH_CODE", 5, PORT_CLAIM)], ["x"])),
        ],
    )
    sources = tmp_path / "finding_sources.json"
    sources.write_text(
        recover_run_sources(run, ["known", "unknown"]).model_dump_json(),
        encoding="utf-8",
    )
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([c.model_dump(mode="json") for c in (known, unknown)]),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "views",
                "--cases",
                str(cases_file),
                "--run",
                str(run),
                "--sources",
                str(sources),
                "--output-directory",
                str(tmp_path / "views"),
            ]
        )
        == 0
    )

    saved = json.loads((tmp_path / "views" / "views.json").read_text(encoding="utf-8"))
    model_only = next(
        f
        for f in saved["figures"]
        if (f["view"], f["split"]) == ("model_only", "held_out")
    )
    assert {
        name: model_only[name]
        for name in (
            "declared_case_count",
            "effective_case_count",
            "excluded_case_count",
            "excluded_by_reason",
        )
    } == {
        "declared_case_count": 2,
        "effective_case_count": 1,
        "excluded_case_count": 1,
        "excluded_by_reason": {"unknown source": 1},
    }
    assert model_only["effective_coverage"]["value"] == 0.5
    rows = {row["sample_id"]: row["views"]["model_only"] for row in saved["cases"]}
    assert rows["unknown"]["excluded"].startswith("unknown source: 1 findings")
    assert "excluded" not in rows["known"]
    text = (tmp_path / "views" / "views.md").read_text(encoding="utf-8")
    assert "| model_only | held_out | 1/2 | 0.50 | unknown source 1 |" in text
    assert "| legacy | held_out | 2/2 | 1.00 | none |" in text
    assert "| held_out | 1/2 | 0.50 |" in text


# Each case of the property test: (labeled, hit, false positive, unknown finding, complete).
CASE_STATES = list(itertools.product((False, True), repeat=5))


def state_report(state: tuple[bool, bool, bool, bool, bool]) -> dict[str, object]:
    labeled, hit, false_positive, unknown, complete = state
    findings: list[Finding] = []
    natives: list[str | None] = []
    if hit:
        findings.append(model("DOCS_MATCH_CODE", 5, PORT_CLAIM))
        natives.append(None)
    else:
        pass
    if false_positive:
        findings.append(model("OTHER", 40, UNRELATED_CLAIM))
        natives.append(None)
    else:
        pass
    if unknown:
        findings.append(model("OTHER", 60, "Another unrelated remark on logging."))
        natives.append("someone")
    else:
        pass
    return raw_report(findings, natives, complete=complete)


def reference_figures(
    states: list[tuple[bool, bool, bool, bool, bool]], view: str
) -> dict[str, object]:
    """Counted from the states alone, without the scoring code."""
    tp = fp = fn = effective = 0
    reasons: dict[str, int] = {}
    for labeled, hit, false_positive, unknown, complete in states:
        if not complete:
            reasons["incomplete review"] = reasons.get("incomplete review", 0) + 1
            continue
        elif view == "model_only" and unknown:
            reasons["unknown source"] = reasons.get("unknown source", 0) + 1
            continue
        else:
            effective += 1
        tp += labeled and hit
        fn += labeled and not hit
        fp += false_positive + (hit and not labeled) + (view == "legacy" and unknown)
    return {
        "counts": (tp, fp, fn),
        "effective": effective,
        "reasons": dict(sorted(reasons.items())),
        "false_positives_per_case": (
            round(fp / effective, 6) if effective else "not_computable"
        ),
    }


@pytest.mark.parametrize(
    "first, second",
    list(itertools.combinations_with_replacement(CASE_STATES, 2)),
)
def test_excluded_cases_never_reach_a_figure_on_every_pair_of_small_cases(
    tmp_path: Path,
    first: tuple[bool, bool, bool, bool, bool],
    second: tuple[bool, bool, bool, bool, bool],
) -> None:
    """Every pair of cases from a small domain: model_only counts exactly the complete cases without an unknown finding, legacy every complete case."""
    states = [first, second]
    cases = [
        make_case(name, labels=[port_label()] if state[0] else [])
        for name, state in zip(("one", "two"), states)
    ]
    run = write_run(
        tmp_path / "run",
        [(case, state_report(state)) for case, state in zip(cases, states)],
    )

    result = score_views(
        cases,
        run,
        THRESHOLDS,
        LINES_V1,
        source_records=recover_run_sources(run, ["one", "two"]),
    )

    effective_by_view = {}
    for view in ("legacy", "model_only"):
        expected = reference_figures(states, view)
        f = figure(result.figures, view, "held_out")
        assert counts(f) == expected["counts"]
        assert f.effective_case_count == expected["effective"]
        assert f.excluded_by_reason == expected["reasons"]
        assert f.false_positives_per_case.value == expected["false_positives_per_case"]
        assert (f.case_count, f.complete_case_count) == (2, sum(s[4] for s in states))
        effective_by_view[view] = {
            name
            for name, (*_, unknown, complete) in zip(("one", "two"), states)
            if complete and (view == "legacy" or not unknown)
        }
    for row, state in zip(result.cases, states):
        scored = row["views"]["model_only"]  # type: ignore[index]
        if state[4] and state[3]:
            # An excluded case lists no matched, missed or false positive finding.
            assert set(scored) == {"excluded", "unknown_source"}
        else:
            pass
    [held_out] = [c for c in result.common_sample if c.split == "held_out"]
    common = effective_by_view["legacy"] & effective_by_view["model_only"]
    assert held_out.common_case_count == len(common)
    common_states = [s for name, s in zip(("one", "two"), states) if name in common]
    if common:
        legacy_common = held_out.figures["legacy"]
        assert (
            legacy_common["true_positive_count"],
            legacy_common["false_positive_count"],
            legacy_common["false_negative_count"],
        ) == reference_figures(common_states, "legacy")["counts"]
    else:
        assert held_out.figures["legacy"]["true_positive_count"] is None


# The scoring protocol of a saved run

# Key sets of the baseline.json files of the historical runs: v1 (2026-12-19
# baseline), v1.1 and v1.2 fresh baselines. None records scoring_protocol.
V1_BASELINE_KEYS = (
    "call_cost_cents case_count complete_case_count dataset endpoint_url "
    "max_output_tokens mean_latency_seconds model_name model_settings "
    "policy_versions prompt_versions reasoning_effort total_cost_cents "
    "total_latency_seconds"
).split()
V1_2_BASELINE_KEYS = [
    *V1_BASELINE_KEYS,
    "model_config_sha256",
    "reviewer_commit_sha",
    "run_id",
]


def historical_baseline(keys: list[str]) -> dict[str, object]:
    baseline: dict[str, object] = {key: "x" for key in keys}
    baseline["matching"] = "file and lines"
    return baseline


@pytest.mark.parametrize(
    "keys", [V1_BASELINE_KEYS, V1_2_BASELINE_KEYS], ids=["v1", "v1.1 and v1.2"]
)
def test_a_historical_run_is_scored_with_the_protocol_its_matching_field_names(
    keys: list[str],
) -> None:
    protocol, source = resolve_scoring_protocol(None, historical_baseline(keys))

    assert protocol == LINES_V1
    assert "matching field 'file and lines'" in source


def test_explicit_scoring_records_a_conflict_that_would_block_inference() -> None:
    recorded = {"matching": "file and lines", "scoring_protocol": EVIDENCE_V2}

    protocol, source = resolve_scoring_protocol(LINES_V1, recorded)
    assert protocol == LINES_V1
    assert (
        "overrides" in source and "evidence-v2" in source and "file and lines" in source
    )
    with pytest.raises(ValueError, match="conflicting"):
        resolve_scoring_protocol(None, recorded)
    assert (
        resolve_scoring_protocol(
            None, {"matching": "evidence-v2: file, lines and wording, one to one"}
        )[0]
        == EVIDENCE_V2
    )


@pytest.mark.parametrize(
    "baseline",
    [
        {},
        {"matching": "file, lines and something else"},
        {"scoring_protocol": "lines-v9"},
    ],
    ids=["nothing recorded", "unknown matching", "unknown protocol"],
)
def test_a_run_without_a_readable_protocol_needs_scoring(
    baseline: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="--scoring"):
        resolve_scoring_protocol(None, baseline)


def test_views_without_scoring_follow_the_run_and_never_default_silently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = make_case("s")
    claim = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    run = write_run(tmp_path / "run", [(case, make_report([claim]))])
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8")

    assert (
        main(
            [
                "views",
                "--cases",
                str(cases_file),
                "--run",
                str(run),
                "--output-directory",
                str(tmp_path / "views"),
            ]
        )
        == 0
    )
    written = json.loads((tmp_path / "views" / "views.json").read_text("utf-8"))
    assert written["scoring_protocol"] == LINES_V1
    assert "matching field" in written["scoring_protocol_source"]

    (run / "baseline.json").write_text(json.dumps({"run_id": "r"}), encoding="utf-8")
    capsys.readouterr()
    assert (
        main(
            [
                "views",
                "--cases",
                str(cases_file),
                "--run",
                str(run),
                "--output-directory",
                str(tmp_path / "views2"),
            ]
        )
        == 1
    )
    assert "--scoring" in capsys.readouterr().err


def test_views_accept_a_re_answered_stale_decision_like_rescore(
    tmp_path: Path,
) -> None:
    """views resolves decision files with rescore's rule and records the replacement."""
    case = make_case("s")
    claim = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    run = write_run(tmp_path / "run", [(case, make_report([claim]))])
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8")
    gone = port_label().model_copy(update={"defect_id": "gone"})

    def question(decision: str, who: str) -> dict[str, object]:
        return MatchQuestion(
            sample_id="s",
            head_commit_sha=HEAD,
            finding_id=finding_key(claim),
            rule_id=claim.rule_id,
            file_path=claim.file_path,
            line_start=5,
            line_end=5,
            quote=claim.quote,
            claim=claim.claim,
            ambiguity="several_labels",
            labels=[port_label(), gone],
            decision=decision,
            decided_by=who,
        ).model_dump(mode="json")

    # The old answer names label "gone", which the case no longer has: it is stale.
    (tmp_path / "old.json").write_text(
        json.dumps([question("gone", "maintainer")]), encoding="utf-8"
    )
    (tmp_path / "new.json").write_text(
        json.dumps([question("port", "annotator-a")]), encoding="utf-8"
    )

    def views_with(name: str, *files: str) -> int:
        return main(
            [
                "views",
                "--cases",
                str(cases_file),
                "--run",
                str(run),
                "--scoring",
                "evidence-v2",
                "--output-directory",
                str(tmp_path / name),
                *(
                    part
                    for f in files
                    for part in ("--match-decisions", str(tmp_path / f))
                ),
            ]
        )

    assert views_with("both", "old.json", "new.json") == 0
    result = json.loads((tmp_path / "both/views.json").read_text(encoding="utf-8"))
    [replaced] = result["replaced_decisions"]
    assert (replaced["old_decision"], replaced["new_decision"]) == ("gone", "port")
    assert "replaced by later ones" in (tmp_path / "both/views.md").read_text(
        encoding="utf-8"
    )
    # The new file alone replaces nothing.
    assert views_with("new_only", "new.json") == 0
    new_only = json.loads(
        (tmp_path / "new_only/views.json").read_text(encoding="utf-8")
    )
    assert new_only["replaced_decisions"] == []
    # The stale decision given last cannot replace the valid one, as in rescore.
    assert views_with("reversed", "new.json", "old.json") == 1


@pytest.mark.parametrize(
    ("matching", "protocol", "same_rule"),
    [
        ("file and lines", LINES_V1, False),
        ("file, lines and rule", LINES_V1, True),
        ("evidence-v2: file, lines and wording, one to one", EVIDENCE_V2, False),
    ],
)
def test_historical_protocol_and_rule_gate(tmp_path, matching, protocol, same_rule):
    case = make_case("old")
    run = write_run(
        tmp_path / "run",
        [(case, make_report([model("PERFORMANCE_EVIDENCE", 5, PORT_CLAIM)]))],
    )
    (run / "baseline.json").write_text(
        json.dumps({"matching": matching}), encoding="utf-8"
    )
    result = score_views([case], run, THRESHOLDS)
    assert result.scoring_protocol == protocol
    assert result.require_rule is same_rule
    if protocol == LINES_V1:
        assert counts(figure(result.figures, "legacy", "held_out")) == (
            (0, 1, 1) if same_rule else (1, 0, 0)
        )
    if same_rule:
        with pytest.raises(ValueError, match="cannot disable"):
            score_views([case], run, THRESHOLDS, require_rule=False)
        assert "same rule required" in render_views(result)


@pytest.mark.parametrize(
    "matching", ["typo", 17, ["file and lines"], "file, lines and rule"]
)
def test_protocol_cannot_hide_bad_or_incompatible_matching(tmp_path, matching):
    case = make_case("conflict")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    (run / "baseline.json").write_text(
        json.dumps({"matching": matching, "scoring_protocol": EVIDENCE_V2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--scoring"):
        score_views([case], run, THRESHOLDS)
    result = score_views([case], run, THRESHOLDS, scoring=EVIDENCE_V2)
    assert "overrides" in result.scoring_protocol_source
    assert repr(matching) in render_views(result)
    assert result.require_rule is False


@pytest.mark.parametrize(
    "outcome", ["prefix", "hash_missing", "audit_failed", "rerun_failed", "bad_policy"]
)
def test_missing_audit_proof_blocks_scoring(tmp_path, outcome):
    case = make_case("invalid")
    raw = make_report([]).model_dump(mode="json")
    if outcome == "audit_failed":
        raw["audit_execution"] = "failed"
    run = write_run(tmp_path / "run", [(case, raw)])

    def rerun(report):
        if outcome == "rerun_failed":
            raise RuntimeError("audit crashed")
        return AuditRerun(
            findings=[],
            input_hash_check="differs" if outcome == "prefix" else "matched",
        )

    sources = recover_run_sources(run, ["invalid"], lambda _: rerun)
    if outcome == "hash_missing":
        sources.cases[0].input_hash_check = "not_checked"
    if outcome == "bad_policy":
        sources.cases[0].policy_version = "different"
    if outcome == "rerun_failed":
        assert sources.cases[0].audit_rerun == "failed"
    result = score_views(
        [case],
        run,
        THRESHOLDS,
        source_records=sources,
        audit_labels=sample_audit_labels([case]),
        allow_partial_audit=True,
    )
    expected = "failed" if outcome == "audit_failed" else "unconfirmed"
    assert result.audit_execution == {expected: 1}
    audit = figure(result.figures, "audit_only", "total")
    assert audit.effective_case_count == 0 and audit.effective_coverage.value == 0
    assert counts(audit) == (None, None, None)
    assert audit.audit_detail["missing_label_count"] == 2


@pytest.mark.parametrize("proof", ["absent", "changed", "matched"])
def test_legacy_audit_proof_is_bound_to_the_case_input(tmp_path, proof):
    case = make_case("legacy")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    rows[0].pop("input_sha256")
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    records = verified_sources(run, ["legacy"])
    if proof != "absent":
        records.cases[0].verified_case_input_sha256 = (
            case.input_sha256 if proof == "matched" else "other"
        )
    result = score_views(
        [case],
        run,
        THRESHOLDS,
        source_records=records,
        audit_labels=sample_audit_labels([case]),
    )
    assert figure(result.figures, "legacy", "total").effective_case_count == 0
    audit = figure(result.figures, "audit_only", "total")
    assert audit.effective_case_count == int(proof == "matched")
    assert counts(audit) == ((0, 0, 2) if proof == "matched" else (None, None, None))


@pytest.mark.parametrize("version", ["review-input-v1", "review-input-v2"])
def test_hash_verification_uses_saved_identity_and_pinned_settings(
    tmp_path, monkeypatch, version
):
    case = make_case("portable")
    report = make_report([])
    settings = ModelSettings(
        model_name="demo",
        endpoint_url="offline",
        max_output_tokens=50,
        api_key_environment_variable="UNUSED",
        max_tool_rounds=20,
    )
    changes = ReviewChanges(
        repository_identity=report.repository_identity,
        base_commit_sha=BASE,
        head_commit_sha=HEAD,
        merge_base_commit_sha=BASE,
        reviewed_paths=[GUIDE],
        added_documentation_text="",
        anchor_file_path=GUIDE,
        anchor_quote="",
    )
    request = build_request(case, tmp_path, tmp_path / "unused", settings, None)
    report.review_input_sha256 = review_input_sha256(
        changes,
        request,
        "input",
        report.prompt_version,
        report.policy_version,
        legacy_model_settings=version == "review-input-v1",
    )
    monkeypatch.setattr(
        source_module,
        "collect_changes",
        lambda request: replace(
            changes, repository_identity="another/path\\nother-origin"
        ),
    )
    monkeypatch.setattr(source_module, "render_review_input", lambda *args: "input")
    monkeypatch.setattr(source_module, "audit_changes", lambda *args: [])
    check = source_module.audit_rerun_for_case(
        case, tmp_path, settings, input_hash_version=version
    )
    assert check(report).input_hash_check == "matched"
    other = "review-input-v1" if version == "review-input-v2" else "review-input-v2"
    assert (
        source_module.audit_rerun_for_case(
            case, tmp_path, settings, input_hash_version=other
        )(report).input_hash_check
        == "differs"
    )
    assert (
        check(
            report.model_copy(update={"repository_identity": "unrelated"})
        ).input_hash_check
        == "differs"
    )
    monkeypatch.setattr(source_module, "render_review_input", lambda *args: "edited")
    assert check(report).input_hash_check == "differs"


def test_ambiguous_replay_failure_does_not_prove_audit_was_skipped(tmp_path):
    case = make_case("placeholder")
    report = make_report([], complete=False).model_copy(
        update={"policy_version": "", "review_input_sha256": ""}
    )
    run = write_run(tmp_path / "run", [(case, report)])
    result = score_views(
        [case], run, THRESHOLDS, audit_labels=sample_audit_labels([case])
    )
    assert result.audit_execution == {"unconfirmed": 1}
    assert figure(result.figures, "audit_only", "total").effective_case_count == 0


def test_rescore_requires_explicit_protocol_on_conflict_and_records_it(tmp_path):
    case = make_case("old")
    run = write_run(tmp_path / "run", [(case, make_report([]))])
    (run / "baseline.json").write_text(
        json.dumps(
            {"matching": "file, lines and rule", "scoring_protocol": EVIDENCE_V2}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting"):
        rescore_run([case], run, tmp_path / "bad", THRESHOLDS)
    rescore_run([case], run, tmp_path / "ok", THRESHOLDS, scoring=LINES_V1)
    saved = json.loads((tmp_path / "ok" / "baseline.json").read_text(encoding="utf-8"))
    assert saved["matching"] == "file, lines and rule"
    assert "overrides" in saved["scoring_protocol_source"]
