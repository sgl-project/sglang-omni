# SPDX-License-Identifier: Apache-2.0
"""Finding sources and the evaluation views, on synthetic saved runs only."""

from __future__ import annotations

import hashlib
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    MatchQuestion,
    ReplayDefect,
    finding_key,
)
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase, rescore_run
from scripts.docs_review.sources import (
    AuditRerun,
    SourceRecords,
    recover_by_marker,
    recover_case_sources,
    recover_run_sources,
)
from scripts.docs_review.views import (
    DuplicateGroup,
    ViewFigures,
    load_duplicate_groups,
    render_views,
    score_views,
)
from scripts.review_docs import main

THRESHOLDS = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)
GUIDE = "docs/cookbook/guide.md"
BASE, HEAD = "a" * 40, "b" * 40
PORT_NOTE = "The launch command documents port 8000, but the server listens on 8080."
PORT_CLAIM = "The guide documents port 8000 while the server listens on port 8080."


def finding(
    rule_id: str,
    line: int,
    claim: str,
    relation: str = "undetermined",
    path: str = GUIDE,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=path,
        line_start=line,
        line_end=line,
        quote="quoted text",
        claim=claim,
        evidence_file_path=path,
        evidence_line_start=line,
        evidence_line_end=line,
        evidence_quote="quoted text",
        impact="Readers cannot follow the step.",
        suggested_fix="Fix it.",
        change_relation=relation,  # type: ignore[arg-type]
        certainty="supported",
    )


def audit_pe(line: int = 1) -> Finding:
    return finding(
        "PERFORMANCE_EVIDENCE",
        line,
        "The documentation claims a speedup without comparable evidence.",
        relation="introduced",
    )


def audit_cc() -> Finding:
    return finding(
        "CONTRIBUTOR_CHECKLIST", 1, "Checklist is missing.", relation="introduced"
    )


def model(rule_id: str, line: int, claim: str) -> Finding:
    return finding(rule_id, line, claim)


def port_label(kind: str = "defect") -> ReplayDefect:
    return ReplayDefect(
        defect_id="port",
        rule_id="DOCS_MATCH_CODE",
        file_path=GUIDE,
        line_start=5,
        line_end=5,
        kind=kind,  # type: ignore[arg-type]
        note=PORT_NOTE,
    )


def make_case(
    sample_id: str,
    labels: list[ReplayDefect] | None = None,
    split: str = "held_out",
) -> ReplayCase:
    return ReplayCase(
        sample_id=sample_id,
        pull_request_number=zlib.crc32(sample_id.encode()) % 10_000 + 1,
        base_commit_sha=BASE,
        head_commit_sha=HEAD,
        review_cutoff_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        split=split,  # type: ignore[arg-type]
        labeled_defects=labels if labels is not None else [port_label()],
        ignored_rule_ids=["CONTRIBUTOR_CHECKLIST"],
    )


def make_report(findings: list[Finding], complete: bool = True) -> Report:
    return Report(
        advisory=True,
        execution="complete" if complete else "incomplete",
        outcome=(
            ("findings" if findings else "no_findings") if complete else "incomplete"
        ),
        review_input_sha256="input",
        policy_version="2026-12-14.1",
        prompt_version="prompt",
        repository_identity="repo",
        base_commit_sha=BASE,
        head_commit_sha=HEAD,
        merge_base_commit_sha=BASE,
        reviewed_paths=[GUIDE],
        findings=findings,
        check_results=[],
        author_confirmation="",
        usage_cost_cents=0,
        incomplete_reason="" if complete else "the model failed",
    )


def write_run(
    root: Path,
    reports: list[tuple[ReplayCase, Report | dict[str, object]]],
) -> Path:
    """A saved run as replay writes it; a dict report is written as raw JSON."""
    root.mkdir(parents=True)
    (root / "baseline.json").write_text(
        json.dumps({"matching": "file and lines", "run_id": "synthetic-run"}),
        encoding="utf-8",
    )
    rows = []
    for case, report in reports:
        directory = root / case.sample_id
        directory.mkdir()
        if isinstance(report, Report):
            text = report.model_dump_json(indent=2)
            execution = report.execution
        else:
            text = json.dumps(report, indent=2)
            execution = str(report["execution"])
        (directory / "report.json").write_text(text, encoding="utf-8")
        rows.append(
            {
                "sample_id": case.sample_id,
                "execution": execution,
                "input_sha256": case.input_sha256,
                "latency_seconds": 1.0,
                "request_count": 1,
            }
        )
    (root / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    return root


def figure(result_figures: list[ViewFigures], view: str, split: str) -> ViewFigures:
    return next(f for f in result_figures if f.view == view and f.split == split)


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

    assert (
        figure(result.figures, "model_only", "held_out").unknown_source_finding_count
        == 1
    )
    assert counts(figure(result.figures, "model_only", "held_out")) == (0, 0, 1)
    assert counts(figure(result.figures, "e2e_technical", "held_out")) == (1, 0, 0)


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
    assert counts(figure(views.figures, "e2e_technical", "total")) == (1, 1, 0)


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

    for view in ("model_only", "e2e_technical"):
        f = figure(views.figures, view, "held_out")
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

    assert counts(figure(views.figures, "e2e_technical", "held_out")) == (1, 0, 0)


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
    assert counts(figure(views.figures, "e2e_technical", "held_out")) == (0, 1, 0)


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

    for view in ("legacy", "model_only", "audit_only", "e2e_technical"):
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
