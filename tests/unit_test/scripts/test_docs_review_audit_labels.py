# SPDX-License-Identifier: Apache-2.0
"""Audit labels and rule applicability; synthetic data only."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.docs_review.audit_labels import (
    AuditLabel,
    AuditLabelSet,
    PolicyRule,
    blank_audit_labels,
    load_audit_labels,
    rule_applicability,
    score_audit,
)
from scripts.docs_review.matching import LINES_V1
from scripts.docs_review.replay import ReplayCase
from scripts.docs_review.sources import AuditRerun, recover_run_sources
from scripts.docs_review.views import score_views
from tests.unit_test.scripts.test_docs_review_provenance import PERSON
from tests.unit_test.scripts.test_docs_review_views import (
    HEAD,
    THRESHOLDS,
    audit_cc,
    audit_pe,
    figure,
    make_case,
    make_report,
    model,
    write_run,
)


def label(
    sample_id: str,
    rule_id: str,
    expectation: str,
    status: str = "final",
    head: str = HEAD,
    policy_version: str = "R1",
) -> AuditLabel:
    return AuditLabel(
        sample_id=sample_id,
        head_commit_sha=head,
        rule_id=rule_id,  # type: ignore[arg-type]
        expectation=expectation,  # type: ignore[arg-type]
        policy_version=policy_version,
        status=status,  # type: ignore[arg-type]
        sources=[PERSON] if status == "final" else [],
    )


def label_set(labels: list[AuditLabel], sample: list[str]) -> AuditLabelSet:
    return AuditLabelSet(
        sampling="synthetic: every outcome once",
        sample=[(s, HEAD) for s in sample],
        labels=labels,
    )


CC, PE = "CONTRIBUTOR_CHECKLIST", "PERFORMANCE_EVIDENCE"
# The audit policy make_report's reports ran under; a label must be judged under it.
REPORT_POLICY = "2026-12-14.1"


def test_the_audit_scores_per_case_and_rule_and_leaves_out_rules_that_did_not_apply() -> (
    None
):
    labels = label_set(
        [
            label("right", PE, "should_trigger"),
            label("wrong", PE, "should_not_trigger"),
            label("missed", PE, "should_trigger"),
            label("quiet", PE, "should_not_trigger"),
            label("old", PE, "not_applicable"),
        ],
        ["right", "wrong", "missed", "quiet", "old"],
    )
    fired = {
        ("right", HEAD): {PE},
        ("wrong", HEAD): {PE},
        ("missed", HEAD): set(),
        ("quiet", HEAD): set(),
        ("old", HEAD): {PE},
    }

    score = score_audit(labels, fired, rule_id="PERFORMANCE_EVIDENCE")

    assert (
        score.true_positive_count,
        score.false_positive_count,
        score.false_negative_count,
        score.true_negative_count,
    ) == (1, 1, 1, 1)
    assert score.precision.value == 0.5 and score.recall.value == 0.5
    assert score.not_applicable_count == 1
    assert score.fired_where_not_applicable == ["old PERFORMANCE_EVIDENCE"]
    assert score.complete_coverage


def test_a_label_that_is_not_final_blocks_every_metric_unless_partial_is_asked() -> (
    None
):
    labels = label_set(
        [
            label("a", PE, "should_trigger"),
            label("b", PE, "should_not_trigger", "proposed"),
        ],
        ["a", "b"],
    )
    fired = {("a", HEAD): {PE}, ("b", HEAD): {PE}}

    blocked = score_audit(labels, fired, rule_id="PERFORMANCE_EVIDENCE")
    partial = score_audit(
        labels, fired, rule_id="PERFORMANCE_EVIDENCE", allow_partial=True
    )

    assert blocked.precision.value == "not_computable"
    assert "1 of 2" in blocked.precision.reason
    assert blocked.true_positive_count is None
    assert blocked.missing_labels == [
        "b PERFORMANCE_EVIDENCE: missing (label not final)"
    ]
    assert partial.partial and partial.precision.value == 1.0
    assert (partial.valid_label_count, partial.missing_label_count) == (1, 1)
    assert partial.coverage == 0.5
    assert partial.missing_by_reason == {"label not final": 1}


def test_a_sampled_case_without_a_complete_review_is_missing_not_clean() -> None:
    labels = label_set([label("a", PE, "should_not_trigger")], ["a"])

    score = score_audit(labels, {}, rule_id="PERFORMANCE_EVIDENCE")

    assert score.precision.value == "not_computable"
    assert score.missing_labels == [
        "a PERFORMANCE_EVIDENCE: missing (no complete review in the run)"
    ]


def test_a_final_label_needs_a_person_and_a_label_needs_to_be_sampled(
    tmp_path: Path,
) -> None:
    unsigned = label("a", PE, "should_trigger").model_copy(update={"sources": []})
    path = tmp_path / "labels.json"
    path.write_text(label_set([unsigned], ["a"]).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="without a final source"):
        load_audit_labels(path)

    path.write_text(
        label_set([label("b", PE, "should_trigger")], ["a"]).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in the sample"):
        load_audit_labels(path)


def test_a_blank_label_set_is_pending_for_every_case_and_rule() -> None:
    blank = blank_audit_labels([make_case("a"), make_case("b")], "pilot", "R2")

    assert len(blank.labels) == 4
    assert {l.expectation for l in blank.labels} == {"pending"}
    assert {l.status for l in blank.labels} == {"proposed"}


def test_audit_only_becomes_computable_with_final_labels(tmp_path: Path) -> None:
    fired_case, quiet_case = make_case("fired"), make_case("quiet")
    run = write_run(
        tmp_path / "run",
        [
            (
                fired_case,
                make_report([audit_cc(), audit_pe(), model("OTHER", 9, "x y z w")]),
            ),
            (quiet_case, make_report([])),
        ],
    )
    labels = label_set(
        [
            label("fired", CC, "should_trigger", policy_version=REPORT_POLICY),
            label("fired", PE, "should_not_trigger", policy_version=REPORT_POLICY),
            label("quiet", CC, "should_trigger", policy_version=REPORT_POLICY),
            label("quiet", PE, "not_applicable", policy_version=REPORT_POLICY),
        ],
        ["fired", "quiet"],
    )
    # The quiet case's empty report proves nothing by itself: a re-run of the
    # audit on the same input (hash matched) shows the audit ran and found nothing.
    verified = recover_run_sources(
        run,
        ["fired", "quiet"],
        audit_rerun_for=lambda sample_id: lambda report: AuditRerun(
            findings=[audit_cc(), audit_pe()] if sample_id == "fired" else [],
            input_hash_check="matched",
        ),
    )

    with_labels = figure(
        score_views(
            [fired_case, quiet_case],
            run,
            THRESHOLDS,
            LINES_V1,
            source_records=verified,
            audit_labels=labels,
        ).figures,
        "audit_only",
        "held_out",
    )
    unverified = figure(
        score_views(
            [fired_case, quiet_case], run, THRESHOLDS, LINES_V1, audit_labels=labels
        ).figures,
        "audit_only",
        "held_out",
    )
    without = figure(
        score_views([fired_case, quiet_case], run, THRESHOLDS, LINES_V1).figures,
        "audit_only",
        "held_out",
    )

    # CC fired once rightly and was missed once; PE fired where it should not.
    assert (
        with_labels.true_positive_count,
        with_labels.false_positive_count,
        with_labels.false_negative_count,
    ) == (1, 1, 1)
    assert with_labels.audit_detail is not None
    assert with_labels.audit_detail["not_applicable_count"] == 1
    assert with_labels.audit_detail["execution_states"] == {
        "executed_with_findings": 1,
        "executed_without_findings": 1,
    }
    assert any("sampled as" in w for w in with_labels.warnings)
    assert without.precision.value == "not_computable"
    # Without the re-run the empty report cannot show that the audit ran.
    assert unverified.precision.value == "not_computable"
    assert unverified.audit_detail is not None
    assert unverified.audit_detail["missing_by_reason"] == {
        "audit execution unconfirmed": 2
    }


def git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def commit(repository: Path, name: str, when: datetime) -> str:
    (repository / name).write_text(name, encoding="utf-8")
    git(repository, "add", name)
    stamp = when.isoformat()
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-q", "-m", name],
        check=True,
        env={
            **os.environ,
            "GIT_AUTHOR_DATE": stamp,
            "GIT_COMMITTER_DATE": stamp,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        },
    )
    return git(repository, "rev-parse", "HEAD")


def test_applicability_follows_the_revision_not_the_creation_date(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    git(repository, "init", "-q", "-b", "main")
    t0 = datetime(2026, 11, 20, tzinfo=timezone.utc)
    old_base = commit(repository, "base.md", t0)
    rule_commit = commit(repository, "rule.md", t0 + timedelta(days=5))
    rule = PolicyRule(
        name="R1", commit_sha=rule_commit, introduced_at=t0 + timedelta(days=5)
    )
    git(repository, "checkout", "-q", "-b", "early", old_base)
    early_head = commit(repository, "early.md", t0 + timedelta(days=1))
    git(repository, "checkout", "-q", "-b", "late", rule_commit)
    late_head = commit(repository, "late.md", t0 + timedelta(days=6))

    def case(base: str, head: str, cutoff: datetime) -> ReplayCase:
        return ReplayCase(
            sample_id="c",
            pull_request_number=1,
            base_commit_sha=base,
            head_commit_sha=head,
            review_cutoff_time=cutoff,
        )

    assert (
        rule_applicability(
            case(old_base, early_head, t0 + timedelta(days=2)), rule, repository
        )
        == "does_not_apply"
    )
    # Reviewed after the rule existed, on a revision that predates it.
    assert (
        rule_applicability(
            case(old_base, early_head, t0 + timedelta(days=7)), rule, repository
        )
        == "transitional"
    )
    assert (
        rule_applicability(
            case(rule_commit, late_head, t0 + timedelta(days=7)), rule, repository
        )
        == "applies"
    )


def test_a_sample_that_lists_a_case_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text(
        label_set([label("a", PE, "should_trigger")], ["a", "a"]).model_dump_json(),
        encoding="utf-8",
    )

    # Counted twice, the case would double every count it is in.
    with pytest.raises(ValueError, match="lists a twice"):
        load_audit_labels(path)


def test_audit_labels_saved_with_a_byte_order_mark_are_read(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    # Notepad and Excel on Windows save UTF-8 with a byte order mark.
    path.write_text(
        label_set([label("a", PE, "should_trigger")], ["a"]).model_dump_json(),
        encoding="utf-8-sig",
    )

    assert len(load_audit_labels(path).labels) == 1


def test_a_case_without_a_complete_review_misses_every_rule_and_says_why() -> None:
    labels = label_set(
        [
            label("a", CC, "should_trigger"),
            label("a", PE, "should_not_trigger"),
            label("b", CC, "should_trigger"),
            label("b", PE, "should_trigger", "proposed"),
        ],
        ["a", "b"],
    )

    score = score_audit(labels, {("b", HEAD): {CC, PE}})

    # Both of a's labels are final; what is missing is the review.
    assert score.missing_labels == [
        "a CONTRIBUTOR_CHECKLIST: missing (no complete review in the run)",
        "a PERFORMANCE_EVIDENCE: missing (no complete review in the run)",
        "b PERFORMANCE_EVIDENCE: missing (label not final)",
    ]
    assert score.precision.reason == (
        "1 of 4 sampled case-rule labels are missing (label not final); "
        "2 of 4 sampled case-rule labels are missing (no complete review in the run)"
    )


def two_branch_repository(tmp_path: Path) -> tuple[Path, str, str, str]:
    """main: base then the rule commit; the pull request branches from base."""
    repository = tmp_path / "repo"
    repository.mkdir()
    git(repository, "init", "-q", "-b", "main")
    t0 = datetime(2026, 11, 20, tzinfo=timezone.utc)
    base = commit(repository, "base.md", t0)
    rule_commit = commit(repository, "rule.md", t0 + timedelta(days=5))
    git(repository, "checkout", "-q", "-b", "pr", base)
    head = commit(repository, "pr.md", t0 + timedelta(days=1))
    return repository, base, rule_commit, head


def pull_request_case(base: str, head: str) -> ReplayCase:
    return ReplayCase(
        sample_id="c",
        pull_request_number=1,
        base_commit_sha=base,
        head_commit_sha=head,
        review_cutoff_time=datetime(2026, 11, 22, tzinfo=timezone.utc),
    )


def test_a_rule_commit_git_does_not_have_is_an_error_not_a_no(tmp_path: Path) -> None:
    repository, base, _, head = two_branch_repository(tmp_path)
    missing = PolicyRule(
        name="R1",
        commit_sha="f" * 40,
        introduced_at=datetime(2026, 11, 25, tzinfo=timezone.utc),
    )

    # git exits 128 for a commit it does not have, which is not "not an ancestor".
    with pytest.raises(ValueError, match="fetch the missing commit"):
        rule_applicability(pull_request_case(base, head), missing, repository)


def test_a_time_with_a_zone_is_not_compared_with_one_without(tmp_path: Path) -> None:
    repository, base, rule_commit, head = two_branch_repository(tmp_path)
    naive = PolicyRule(
        name="R1", commit_sha=rule_commit, introduced_at=datetime(2026, 11, 25)
    )

    # Which came first depends on the zone the naive time was meant in: never guessed.
    with pytest.raises(ValueError, match="time zone"):
        rule_applicability(pull_request_case(base, head), naive, repository)
    aware = naive.model_copy(
        update={"introduced_at": datetime(2026, 11, 25, tzinfo=timezone.utc)}
    )
    assert (
        rule_applicability(pull_request_case(base, head), aware, repository)
        == "does_not_apply"
    )


# Provenance
