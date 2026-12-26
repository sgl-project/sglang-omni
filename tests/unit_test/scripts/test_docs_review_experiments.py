# SPDX-License-Identifier: Apache-2.0
"""Ablation manifests and paired comparisons, on synthetic runs only; no model is called."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.docs_review.experiments import (
    UNAVAILABLE,
    AblationComparison,
    ExperimentManifest,
    ReviewerComponents,
    compare_arms,
    compare_manifests,
    components_at,
    labels_sha256,
    manifest_from_run,
    render_comparison,
)
from scripts.docs_review.matching import (
    EVIDENCE_V2,
    LINES_V1,
    ReplacedDecision,
    finding_key,
)
from scripts.docs_review.models import Finding, Report
from scripts.docs_review.replay import ReplayCase, dataset_fingerprint, dataset_version
from scripts.docs_review.sources import SourceRecords, recover_run_sources
from scripts.docs_review.views import DuplicateGroup
from scripts.review_docs import main
from tests.unit_test.scripts.test_docs_review_views import (
    HEAD,
    PORT_CLAIM,
    PORT_NOTE,
    THRESHOLDS,
    audit_pe,
    finding,
    make_case,
    make_report,
    model,
    port_label,
    write_run,
)

DATASET = {"version": "v-test", "cases_sha256": "d" * 64}
# What a manifest made with --repository records: every component read from git.
KNOWN_COMPONENTS = ReviewerComponents(
    skill_sha256="s" * 64,
    memory_sha256="m" * 64,
    agent_sha256="a" * 64,
    tool_names=["grep", "read_file"],
)


def arm_run(
    root: Path,
    cases: list[ReplayCase],
    hits: set[str],
    false_positives: dict[str, int],
    failed: set[str] = frozenset(),  # type: ignore[assignment]
    extra_fields: dict[str, object] | None = None,
) -> Path:
    """A saved run where the cases in hits catch the port label and others add false positives."""
    reports = []
    for case in cases:
        findings = [audit_pe()]
        if case.sample_id in hits:
            findings.append(model("DOCS_MATCH_CODE", 5, PORT_CLAIM))
        else:
            pass
        findings.extend(
            model(
                "OTHER", 40 + n, f"Unrelated wording number {n} about caching layers."
            )
            for n in range(false_positives.get(case.sample_id, 0))
        )
        reports.append(
            (case, make_report(findings, complete=case.sample_id not in failed))
        )
    run = write_run(root, reports)
    rows = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    for row in rows:
        row.update(extra_fields or {})
        row["usage_cost_cents"] = 3
        if row["sample_id"] in failed:
            row["incomplete_reason"] = "the model failed"
        else:
            row["incomplete_reason"] = ""
    (run / "cases.json").write_text(json.dumps(rows), encoding="utf-8")
    (run / "baseline.json").write_text(
        json.dumps(
            {
                "matching": "file and lines",
                "run_id": root.name,
                "call_cost_cents": 1,
                "model_settings": {"model_name": "m", "max_tool_rounds": 20},
                "prompt_versions": ["p"],
                "policy_versions": ["2026-12-14.1"],
            }
        ),
        encoding="utf-8",
    )
    return run


def dataset_of(cases: list[ReplayCase]) -> dict[str, object]:
    """What experiment-manifest records for these cases: their real fingerprint."""
    return {**DATASET, "cases_sha256": dataset_fingerprint(cases)}


def manifest(
    run: Path, cases: list[ReplayCase], arm: str, **update: object
) -> ExperimentManifest:
    built = manifest_from_run(
        run, cases, "exp", arm, EVIDENCE_V2, "model_only", dataset_of(cases)
    )
    return built.model_copy(update=update)


def test_a_change_the_arm_did_not_declare_is_a_confound(tmp_path: Path) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    base = manifest(run, cases, "base", components=KNOWN_COMPONENTS)
    tool = manifest(
        run,
        cases,
        "ci-runs",
        components=KNOWN_COMPONENTS,
        enabled_tools=["grep", "inspect_ci_runs", "read_file"],
        prompt_versions=["p2"],
        declared_changes=["enabled_tools"],
    )

    differences = compare_manifests(base, tool)

    assert {(d.field, d.declared) for d in differences} == {
        ("enabled_tools", True),
        # The tool description changed the prompt too: not single-variable.
        ("prompt_versions", False),
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("labels_sha256", "other"),
        ("scoring_protocol", "lines-v1"),
        ("evaluation_view", "legacy"),
        ("dataset_cases_sha256", "other"),
    ],
)
def test_arms_on_other_labels_protocol_view_or_cases_are_refused(
    tmp_path: Path, field: str, value: str
) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    base = manifest(run, cases, "base")

    with pytest.raises(ValueError, match="not comparable"):
        compare_manifests(base, base.model_copy(update={field: value, "arm": "other"}))


def test_the_comparison_pairs_only_cases_both_arms_completed(tmp_path: Path) -> None:
    cases = [make_case(name) for name in ("a", "b", "c")]
    base_run = arm_run(tmp_path / "base", cases, {"a"}, {"b": 1})
    cand_run = arm_run(tmp_path / "cand", cases, {"a", "b"}, {"b": 0}, failed={"c"})

    comparison = compare_arms(
        cases,
        base_run,
        cand_run,
        manifest(base_run, cases, "base"),
        manifest(cand_run, cases, "cand"),
        "held_out",
        THRESHOLDS,
    )

    assert comparison.unpaired_cases == {"baseline": [], "candidate": ["c"]}
    assert (
        comparison.baseline.paired_case_count
        == comparison.candidate.paired_case_count
        == 2
    )
    assert (
        comparison.baseline.true_positive_count,
        comparison.candidate.true_positive_count,
    ) == (1, 2)
    assert (
        comparison.baseline.false_positive_count,
        comparison.candidate.false_positive_count,
    ) == (1, 0)
    assert comparison.candidate.completion_rate == round(2 / 3, 6)
    assert comparison.candidate.failure_reasons == {"the model failed": 1}
    assert [d.sample_id for d in comparison.case_deltas] == ["b"]
    assert comparison.cases_with_more_caught == 1
    assert comparison.cases_with_fewer_false_positives == 1
    # The audit's findings are out of the model_only view in both arms.
    assert comparison.view == "model_only"


def test_figures_a_run_did_not_record_are_not_estimated(tmp_path: Path) -> None:
    cases = [make_case("a")]
    plain = arm_run(tmp_path / "plain", cases, {"a"}, {})
    recorded = arm_run(
        tmp_path / "recorded",
        cases,
        {"a"},
        {},
        extra_fields={"tool_call_count": 7, "token_count": 1200},
    )

    comparison = compare_arms(
        cases,
        plain,
        recorded,
        manifest(plain, cases, "plain"),
        manifest(recorded, cases, "recorded"),
        "held_out",
        THRESHOLDS,
    )

    assert (comparison.baseline.tool_calls, comparison.baseline.tokens) == (
        "not_recorded",
        "not_recorded",
    )
    assert (comparison.candidate.tool_calls, comparison.candidate.tokens) == (7, 1200)
    assert comparison.baseline.cost_units == 3.0
    assert "not_recorded" in render_comparison(comparison)


def test_memory_built_from_held_out_pull_requests_is_reported(tmp_path: Path) -> None:
    cases = [make_case("a"), make_case("b", split="calibration")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    held_out_number = cases[0].pull_request_number
    dev_number = cases[1].pull_request_number

    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "base"),
        manifest(
            run,
            cases,
            "memory",
            memory_source_pull_requests=[held_out_number, dev_number],
            declared_changes=["memory_source_pull_requests"],
        ),
        "held_out",
        THRESHOLDS,
    )

    assert comparison.leakage == [
        f"arm memory: the memory was built from held-out pull requests [{held_out_number}]"
    ]


def test_tool_evidence_read_after_the_cutoff_is_reported(tmp_path: Path) -> None:
    case = make_case("a")
    run = arm_run(tmp_path / "run", [case], {"a"}, {})
    raw = json.loads((run / "a/report.json").read_text(encoding="utf-8"))
    raw["findings"][1]["evidence_refs"] = [
        {
            "kind": "ci_run",
            "ref": "run 42",
            "captured_at": datetime(2026, 12, 9, tzinfo=timezone.utc).isoformat(),
        }
    ]
    (run / "a/report.json").write_text(json.dumps(raw), encoding="utf-8")

    comparison = compare_arms(
        [case],
        run,
        run,
        manifest(run, [case], "base"),
        manifest(run, [case], "same"),
        "held_out",
        THRESHOLDS,
        allow_unverified_inputs=True,
    )

    assert len(comparison.leakage) == 2
    assert all("after the cutoff" in problem for problem in comparison.leakage)


def git(repository: Path, *arguments: str) -> str:
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    ).stdout.strip()


def test_skill_memory_and_tools_are_hashed_apart(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    directory = repository / "scripts/docs_review"
    directory.mkdir(parents=True)
    git(repository, "init", "-q")
    (directory / "skill.md").write_text("skill", encoding="utf-8")
    (directory / "memory.md").write_text("memory one", encoding="utf-8")
    (directory / "agent.py").write_text(
        'ToolDefinition(name="read_file")\n', encoding="utf-8"
    )
    git(repository, "add", ".")
    git(repository, "commit", "-q", "-m", "one")
    first = git(repository, "rev-parse", "HEAD")
    (directory / "memory.md").write_text("memory two", encoding="utf-8")
    (directory / "agent.py").write_text(
        'ToolDefinition(name="read_file")\nToolDefinition(name="inspect_ci_runs")\n',
        encoding="utf-8",
    )
    git(repository, "commit", "-q", "-am", "two")
    second = git(repository, "rev-parse", "HEAD")

    before, after = components_at(repository, first), components_at(repository, second)

    assert before.skill_sha256 == after.skill_sha256
    assert before.memory_sha256 != after.memory_sha256
    assert (before.tool_names, after.tool_names) == (
        ["read_file"],
        ["inspect_ci_runs", "read_file"],
    )


def test_the_labels_hash_follows_the_labels_not_the_inputs() -> None:
    case = make_case("a")

    assert labels_sha256([case]) == labels_sha256(
        [case.model_copy(update={"title": "t"})]
    )
    assert labels_sha256([case]) != labels_sha256(
        [case.model_copy(update={"labeled_defects": []})]
    )


def test_ablation_refuses_the_audit_only_view(tmp_path: Path) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, {"a"}, {})
    base = manifest(run, cases, "base", evaluation_view="audit_only")
    cand = manifest(run, cases, "cand", evaluation_view="audit_only")

    # The audit is judged by labels of its own rules, which an ablation does not read.
    with pytest.raises(ValueError, match="does not score the audit_only view"):
        compare_arms(cases, run, run, base, cand, "held_out", THRESHOLDS)


def test_ablation_refuses_match_decisions_lines_v1_would_ignore(
    tmp_path: Path,
) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, {"a"}, {})
    base = manifest(run, cases, "base", scoring_protocol="lines-v1")
    cand = manifest(run, cases, "cand", scoring_protocol="lines-v1")

    with pytest.raises(ValueError, match="need the evidence-v2 scoring"):
        compare_arms(
            cases,
            run,
            run,
            base,
            cand,
            "held_out",
            THRESHOLDS,
            decisions={("a", HEAD): {"finding": "port"}},
        )


def test_a_manifest_must_describe_the_cases_and_the_run_it_is_compared_on(
    tmp_path: Path,
) -> None:
    cases = [make_case("a")]
    base_run = arm_run(tmp_path / "base", cases, {"a"}, {})
    cand_run = arm_run(tmp_path / "cand", cases, {"a"}, {})
    other_run = arm_run(tmp_path / "other", cases, set(), {"a": 3})
    base, cand = manifest(base_run, cases, "base"), manifest(cand_run, cases, "cand")

    def compare(
        given: list[ReplayCase],
        candidate_run: Path = cand_run,
        baseline_manifest: ExperimentManifest = base,
        candidate_manifest: ExperimentManifest = cand,
    ) -> None:
        compare_arms(
            given,
            base_run,
            candidate_run,
            baseline_manifest,
            candidate_manifest,
            "held_out",
            THRESHOLDS,
        )

    with pytest.raises(ValueError, match="labels_sha256"):
        compare([make_case("a", labels=[port_label("nit")])])
    moved = {"dataset_cases_sha256": "e" * 64}
    with pytest.raises(ValueError, match="dataset_cases_sha256"):
        compare(
            cases,
            baseline_manifest=base.model_copy(update=moved),
            candidate_manifest=cand.model_copy(update=moved),
        )
    # The candidate manifest describes run cand; run other would have been scored.
    with pytest.raises(ValueError, match="run_id"):
        compare(cases, candidate_run=other_run)
    record = json.loads((cand_run / "baseline.json").read_text(encoding="utf-8"))
    record["dataset"] = {"version": "v-old", "cases_sha256": "f" * 64}
    (cand_run / "baseline.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="rescore it with these cases first"):
        compare(cases)


def test_a_misspelled_manifest_field_is_refused(tmp_path: Path) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    written = json.loads(manifest(run, cases, "base").model_dump_json())
    written["memory_source_pull_request"] = [4884]

    # Dropped silently, the memory's sources would never be checked for leakage.
    with pytest.raises(ValidationError, match="memory_source_pull_request"):
        ExperimentManifest.model_validate(written)
    del written["memory_source_pull_request"]
    assert ExperimentManifest.model_validate(written).arm == "base"


def test_the_ablation_command_reads_manifests_saved_with_a_byte_order_mark(
    tmp_path: Path,
) -> None:
    cases = [make_case("a")]
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in cases]), encoding="utf-8"
    )
    runs = {
        "base": arm_run(tmp_path / "base", cases, {"a"}, {}),
        "cand": arm_run(tmp_path / "cand", cases, {"a"}, {}),
    }
    manifests = {}
    for arm, run in runs.items():
        manifests[arm] = tmp_path / f"{arm}.json"
        # Notepad and Excel on Windows save UTF-8 with a byte order mark.
        manifests[arm].write_text(
            manifest_from_run(
                run,
                cases,
                "exp",
                arm,
                EVIDENCE_V2,
                "model_only",
                dataset_version(cases_file, cases),
            ).model_dump_json(),
            encoding="utf-8-sig",
        )

    assert (
        main(
            [
                "ablation",
                "--cases",
                str(cases_file),
                "--baseline-run",
                str(runs["base"]),
                "--candidate-run",
                str(runs["cand"]),
                "--baseline-manifest",
                str(manifests["base"]),
                "--candidate-manifest",
                str(manifests["cand"]),
                "--output-directory",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )


def test_the_ablation_command_merges_confirmed_duplicates_as_views_does(
    tmp_path: Path,
) -> None:
    """ablation had no way to take confirmed duplicate groups: an arm scored a report 1 TP and 2 FP where views scored it 1 TP and 1 FP."""
    case = make_case("s")
    speedup = [
        model("CLAIMS_HAVE_EVIDENCE", 3, "The 2x speedup has no benchmark."),
        model("OTHER", 3, "The speedup claim is unsupported."),
    ]
    restart = [
        model("OTHER", 9, "Restarting the server is never explained."),
        model("CLAIMS_HAVE_EVIDENCE", 9, "No step says how to restart the server."),
    ]
    hit = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
    runs = {
        "base": write_run(tmp_path / "base", [(case, make_report([*speedup, hit]))]),
        "cand": write_run(tmp_path / "cand", [(case, make_report([hit, *restart]))]),
    }
    # One file for both arms: a group names its findings by content.
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps(
            [
                DuplicateGroup(
                    group_id=name,
                    sample_id="s",
                    head_commit_sha=HEAD,
                    finding_ids=[finding_key(f) for f in members],
                    status="confirmed",
                    decided_by="a person",
                ).model_dump(mode="json")
                for name, members in (("speedup", speedup), ("restart", restart))
            ]
        ),
        encoding="utf-8",
    )
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8")
    expected = {}
    for arm, run in runs.items():
        (tmp_path / f"{arm}.json").write_text(
            manifest_from_run(
                run,
                [case],
                "exp",
                arm,
                LINES_V1,
                "model_only",
                dataset_version(cases_file, [case]),
            ).model_dump_json(),
            encoding="utf-8",
        )
        views = tmp_path / f"views-{arm}"
        assert (
            main(
                [
                    "views",
                    "--cases",
                    str(cases_file),
                    "--run",
                    str(run),
                    "--duplicates",
                    str(groups),
                    "--output-directory",
                    str(views),
                ]
            )
            == 0
        )
        figures = json.loads((views / "views.json").read_text(encoding="utf-8"))
        expected[arm] = next(
            f
            for f in figures["figures"]
            if (f["view"], f["split"]) == ("model_only", "held_out")
        )

    assert (
        main(
            [
                "ablation",
                "--cases",
                str(cases_file),
                "--baseline-run",
                str(runs["base"]),
                "--candidate-run",
                str(runs["cand"]),
                "--baseline-manifest",
                str(tmp_path / "base.json"),
                "--candidate-manifest",
                str(tmp_path / "cand.json"),
                "--duplicates",
                str(groups),
                "--output-directory",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    comparison = json.loads(
        (tmp_path / "out" / "comparison.json").read_text(encoding="utf-8")
    )
    for role, arm in (("baseline", "base"), ("candidate", "cand")):
        scored, view = comparison[role], expected[arm]
        names = ("true_positive_count", "false_positive_count", "false_negative_count")
        assert [scored[n] for n in names] == [view[n] for n in names] == [1, 1, 0]
        assert scored["precision"] == view["precision"]["value"] == 0.5
        assert scored["merged_duplicate_count"] == view["merged_duplicate_count"]
        assert view["merged_duplicate_count"] == 1
    assert comparison["duplicate_groups"] == {
        "confirmed": 2,
        "candidate": 0,
        "rejected": 0,
    }


def test_incomplete_evidence_records_are_listed_apart_from_leakage(
    tmp_path: Path,
) -> None:
    case = make_case("a")
    run = arm_run(tmp_path / "run", [case], {"a"}, {})
    raw = json.loads((run / "a/report.json").read_text(encoding="utf-8"))
    raw["findings"][1]["evidence_refs"] = [
        {"kind": "repository_file", "ref": "docs/x.md"},
        {"kind": "deterministic_audit", "ref": "audit"},
        {"kind": "repository_file", "ref": "docs/y.md", "commit_sha": "c" * 40},
        {"kind": "repository_file", "ref": "docs/z.md", "commit_sha": HEAD[:9]},
    ]
    (run / "a/report.json").write_text(json.dumps(raw), encoding="utf-8")

    comparison = compare_arms(
        [case],
        run,
        run,
        manifest(run, [case], "base"),
        manifest(run, [case], "same"),
        "held_out",
        THRESHOLDS,
        allow_unverified_inputs=True,
    )

    # Only evidence read at another commit is leakage; an abbreviated head is the head.
    assert len(comparison.leakage) == 2
    assert all("docs/y.md is read at ccccccccc" in p for p in comparison.leakage)
    assert sorted(
        {p.split(": ", 2)[2] for p in comparison.evidence_record_problems}
    ) == [
        "deterministic_audit audit names no policy version",
        "repository_file docs/x.md names no commit",
    ]
    assert "## Evidence records too incomplete to check for leakage" in (
        render_comparison(comparison)
    )


def test_a_tool_named_by_a_constant_is_listed(tmp_path: Path) -> None:
    # agent.py names submit_findings through SUBMIT_TOOL_NAME, not a string literal.
    repository = tmp_path / "repo"
    directory = repository / "scripts/docs_review"
    directory.mkdir(parents=True)
    git(repository, "init", "-q")
    (directory / "agent.py").write_text(
        'SUBMIT_TOOL_NAME = "submit_findings"\n'
        'ToolDefinition(name="read_file")\n'
        "ToolDefinition(name=SUBMIT_TOOL_NAME)\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "-q", "-m", "one")

    components = components_at(repository, git(repository, "rev-parse", "HEAD"))

    assert components.tool_names == ["read_file", "submit_findings"]


def test_a_component_git_could_not_read_is_unavailable_never_unchanged(
    tmp_path: Path,
) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    # Made without --repository: no component could be read on either arm.
    unread_base, unread_cand = manifest(run, cases, "base"), manifest(
        run, cases, "cand"
    )
    known_base = manifest(run, cases, "base", components=KNOWN_COMPONENTS)

    both_unread = {
        d.field: (d.baseline, d.candidate, d.declared)
        for d in compare_manifests(unread_base, unread_cand)
    }
    one_unread = {
        d.field: (d.baseline, d.candidate)
        for d in compare_manifests(known_base, unread_cand)
    }

    for name in ("skill_sha256", "memory_sha256", "agent_sha256", "tool_names"):
        assert both_unread[f"components.{name}"] == (UNAVAILABLE, UNAVAILABLE, False)
    assert both_unread["enabled_tools"] == (UNAVAILABLE, UNAVAILABLE, False)
    assert one_unread["components.memory_sha256"] == ("m" * 64, UNAVAILABLE)
    assert one_unread["components.tool_names"] == (["grep", "read_file"], UNAVAILABLE)


def test_memory_leakage_that_was_not_checked_says_so(tmp_path: Path) -> None:
    cases = [make_case("a"), make_case("b", split="calibration")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    dev_number = cases[1].pull_request_number

    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "base"),
        manifest(
            run,
            cases,
            "memory",
            memory_source_pull_requests=[dev_number],
            declared_changes=["memory_source_pull_requests"],
        ),
        "held_out",
        THRESHOLDS,
    )

    assert comparison.leakage == []
    assert comparison.memory_leakage_check == {
        "baseline": "not_checked",
        "candidate": "checked",
    }
    assert any(
        note.startswith("Leakage not checked for arm base") for note in comparison.notes
    )
    assert "Leakage not checked" in comparison.model_dump_json()
    rendered = render_comparison(comparison)
    assert "- base: Leakage not checked" in rendered
    assert "- memory: checked against the memory's source pull requests." in rendered


def test_an_arm_that_ran_with_uncommitted_reviewer_files_is_warned_about(
    tmp_path: Path,
) -> None:
    cases = [make_case("a")]
    base_run = arm_run(tmp_path / "base", cases, set(), {})
    cand_run = arm_run(tmp_path / "cand", cases, set(), {})
    record = json.loads((cand_run / "baseline.json").read_text(encoding="utf-8"))
    record["reviewer_files_dirty"] = True
    record["reviewer_dirty_files"] = ["scripts/docs_review/memory.md"]
    (cand_run / "baseline.json").write_text(json.dumps(record), encoding="utf-8")

    clean, dirty = manifest(base_run, cases, "base"), manifest(cand_run, cases, "cand")
    comparison = compare_arms(
        cases, base_run, cand_run, clean, dirty, "held_out", THRESHOLDS
    )

    assert clean.reviewer_dirty_files is None
    assert dirty.reviewer_dirty_files == ["scripts/docs_review/memory.md"]
    assert any(
        "Arm cand ran with uncommitted changes to reviewer files "
        "(scripts/docs_review/memory.md)" in note
        for note in comparison.notes
    )
    assert "reviewer_dirty_files" in comparison.confounds


def test_a_replaced_stale_decision_is_noted_in_the_comparison(tmp_path: Path) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    replacement = ReplacedDecision(
        sample_id="a",
        head_commit_sha=HEAD,
        finding_id="f1",
        old_decision="gone",
        old_decided_by="annotator-a",
        old_decided_in="old.json",
        new_decision="none",
        new_decided_by="annotator-a",
        new_decided_in="new.json",
        reason="the earlier decision is stale: label gone is not in the case",
    )

    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "base"),
        manifest(run, cases, "cand"),
        "held_out",
        THRESHOLDS,
        replaced_decisions=[replacement],
    )

    assert any(
        note.startswith(
            "1 stale decisions were replaced by later ones: a f1: gone -> none"
        )
        for note in comparison.notes
    )


def test_the_comparison_lists_the_stale_decisions_of_each_arm(tmp_path: Path) -> None:
    """The comparison used to say nothing of a decision on a label the case no longer scores, though it keeps a finding a false positive in that arm."""
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, {"a"}, {"a": 1})
    false_positive = model(
        "OTHER", 40, "Unrelated wording number 0 about caching layers."
    )
    decisions = {("a", HEAD): {finding_key(false_positive): "gone"}}

    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "base"),
        manifest(run, cases, "cand"),
        "held_out",
        THRESHOLDS,
        decisions=decisions,
    )

    entry = {
        "sample_id": "a",
        "head_commit_sha": HEAD,
        "finding_id": finding_key(false_positive),
        "decision": "gone",
        "stale_reason": "label gone is not in the case",
    }
    assert comparison.stale_match_decisions == {
        "baseline": [entry],
        "candidate": [entry],
    }
    assert comparison.baseline.false_positive_count == 1
    note = (
        "1 stale decisions in the candidate arm name a label the case no longer "
        "scores; their findings count as false positives until a person decides them "
        f"again: a {finding_key(false_positive)}: gone (label gone is not in the case)"
    )
    assert note in comparison.notes
    assert note in render_comparison(comparison)


def test_an_ablation_names_apart_a_stale_decision_its_view_does_not_score(
    tmp_path: Path,
) -> None:
    """A model_only comparison said a stale decision on the audit's finding kept that finding a false positive, though model_only leaves the audit's findings out and counts it in no figure."""
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, {"a"}, {})
    decisions = {("a", HEAD): {finding_key(audit_pe()): "gone"}}

    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "base"),
        manifest(run, cases, "cand"),
        "held_out",
        THRESHOLDS,
        decisions=decisions,
    )

    entry = {
        "sample_id": "a",
        "head_commit_sha": HEAD,
        "finding_id": finding_key(audit_pe()),
        "decision": "gone",
        "stale_reason": "label gone is not in the case",
    }
    # Listed as rescore lists it, and noted apart from those that count.
    assert comparison.stale_match_decisions == {
        "baseline": [entry],
        "candidate": [entry],
    }
    assert comparison.baseline.false_positive_count == 0
    note = (
        "1 stale decisions in the candidate arm name a label the case no longer "
        "scores, on findings the model_only view does not score, so they count in "
        "none of its figures; a person decides them again for the views that score "
        f"them: a {finding_key(audit_pe())}: gone (label gone is not in the case)"
    )
    assert note in comparison.notes
    assert not [n for n in comparison.notes if "count as false positives" in n]


def with_audit_finding(run: Path, extra: Finding) -> Path:
    """The run with extra placed right after the audit's leading finding of every report, as the audit would report it."""
    for path in run.glob("*/report.json"):
        report = Report.model_validate_json(path.read_text(encoding="utf-8"))
        findings = [report.findings[0], extra, *report.findings[1:]]
        path.write_text(
            report.model_copy(update={"findings": findings}).model_dump_json(indent=2),
            encoding="utf-8",
        )
    return run


@pytest.mark.parametrize(
    "audit_side",
    [
        "another audit finding on the label",
        "a decision on it",
        "no label for it",
        "a confirmed group of it and a model finding",
    ],
)
def test_the_model_only_ablation_never_depends_on_the_audit(
    tmp_path: Path, audit_side: str
) -> None:
    """With the model's findings held fixed, another audit finding on a label's line, a decision on it and a confirmed group of it with a model finding change no figure and no case delta of a model_only comparison."""
    cases = [make_case(name) for name in ("a", "b", "c")]

    def compared(root: Path, changed: bool) -> AblationComparison:
        base = arm_run(root / "base", cases, {"a"}, {"b": 1})
        cand = arm_run(root / "cand", cases, {"a", "b"}, {})
        on_port = finding("PERFORMANCE_EVIDENCE", 5, PORT_NOTE, relation="introduced")
        decisions = None
        groups = None
        if changed:
            for run in (base, cand):
                with_audit_finding(run, on_port)
            if audit_side == "a decision on it":
                decisions = {
                    (c.sample_id, HEAD): {finding_key(on_port): "port"} for c in cases
                }
            elif audit_side == "no label for it":
                decisions = {
                    (c.sample_id, HEAD): {finding_key(on_port): "none"} for c in cases
                }
            elif audit_side == "a confirmed group of it and a model finding":
                caught = model("DOCS_MATCH_CODE", 5, PORT_CLAIM)
                groups = [
                    DuplicateGroup(
                        group_id=f"g-{c.sample_id}",
                        sample_id=c.sample_id,
                        head_commit_sha=HEAD,
                        finding_ids=[finding_key(on_port), finding_key(caught)],
                        status="confirmed",
                        decided_by="maintainer",
                    )
                    for c in cases
                ]
            else:
                pass
        else:
            pass
        return compare_arms(
            cases,
            base,
            cand,
            manifest(base, cases, "base"),
            manifest(cand, cases, "cand"),
            "held_out",
            THRESHOLDS,
            decisions=decisions,
            duplicate_groups=groups,
        )

    plain = compared(tmp_path / "plain", False)
    changed = compared(tmp_path / "changed", True)

    for role in ("baseline", "candidate"):
        before, after = getattr(plain, role), getattr(changed, role)
        assert after.model_dump(exclude={"arm"}) == before.model_dump(exclude={"arm"})
    assert changed.case_deltas == plain.case_deltas
    assert changed.cases_with_more_caught == plain.cases_with_more_caught == 1


def test_paired_lines_runs_cannot_disagree_about_rule_matching(tmp_path):
    cases = [make_case("rule")]
    left = arm_run(tmp_path / "left", cases, set(), {})
    right = arm_run(tmp_path / "right", cases, set(), {})
    path = right / "baseline.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    baseline["matching"] = "file, lines and rule"
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="same rule"):
        compare_arms(
            cases,
            left,
            right,
            manifest(left, cases, "a", scoring_protocol="lines-v1"),
            manifest(right, cases, "b", scoring_protocol="lines-v1"),
            "held_out",
            THRESHOLDS,
        )


def test_the_protocol_from_the_manifests_is_not_reported_as_given_with_scoring(
    tmp_path,
):
    cases = [make_case("origin")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    comparison = compare_arms(
        cases,
        run,
        run,
        manifest(run, cases, "a"),
        manifest(run, cases, "b"),
        "held_out",
        THRESHOLDS,
    )
    for source in comparison.scoring_sources.values():
        assert source.startswith("recorded in the arm manifests")
        assert "--scoring" not in source


def test_missing_run_ids_cannot_prove_a_manifest_matches(tmp_path):
    cases = [make_case("missing-id")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    path = run / "baseline.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    baseline.pop("run_id")
    path.write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="run_id"):
        compare_arms(
            cases,
            run,
            run,
            manifest(run, cases, "a"),
            manifest(run, cases, "b"),
            "held_out",
            THRESHOLDS,
        )


# Cases the view excludes in one arm or both


def mark_unknown(run: Path, sample_id: str) -> None:
    """Give the last finding of this case's saved report a marker neither part of the reviewer writes."""
    path = run / sample_id / "report.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["findings"][-1]["change_relation"] = "worsened"
    path.write_text(json.dumps(raw), encoding="utf-8")


def test_a_case_excluded_in_the_candidate_only_is_left_out_of_both_arms(
    tmp_path: Path,
) -> None:
    """The candidate's own unattributable case once counted against neither arm's pairing: the candidate would have dropped a case the baseline missed and gained recall from it."""
    cases = [make_case("a"), make_case("b")]
    base_run = arm_run(tmp_path / "base", cases, {"a"}, {})
    cand_run = arm_run(tmp_path / "cand", cases, {"a", "b"}, {})
    mark_unknown(cand_run, "b")

    comparison = compare_arms(
        cases,
        base_run,
        cand_run,
        manifest(base_run, cases, "base"),
        manifest(cand_run, cases, "cand"),
        "held_out",
        THRESHOLDS,
    )

    assert comparison.excluded_cases == {
        "baseline": {},
        "candidate": {"b": "unknown source: 1 findings could not be attributed"},
    }
    assert comparison.unpaired_cases == {"baseline": [], "candidate": ["b"]}
    for arm in (comparison.baseline, comparison.candidate):
        assert arm.paired_case_count == 1
        assert (
            arm.true_positive_count,
            arm.false_positive_count,
            arm.false_negative_count,
        ) == (1, 0, 0)
        assert arm.recall == 1.0
    assert (
        comparison.baseline.excluded_case_count,
        comparison.candidate.excluded_case_count,
    ) == (0, 1)
    assert comparison.candidate.excluded_by_reason == {"unknown source": 1}
    assert comparison.baseline.excluded_by_reason == {}
    # The model review completed: the exclusion is not a failure.
    assert comparison.candidate.completion_rate == 1.0
    assert comparison.candidate.failure_reasons == {}
    assert comparison.case_deltas == []
    assert comparison.cases_with_more_caught == 0
    assert any(
        "candidate arm only, so left out of both arms: b" in note
        for note in comparison.notes
    )
    assert "| excluded_case_count | 0 | 1 |" in render_comparison(comparison)


def test_an_arm_reads_a_finding_source_field_with_or_without_its_source_records(
    tmp_path: Path,
) -> None:
    """Without source records the ablation placed every finding by the marker and ignored the finding's own source field, so a case of the candidate was excluded or scored depending on whether --candidate-sources was given."""
    cases = [make_case("a"), make_case("b")]
    base_run = arm_run(tmp_path / "base", cases, {"a"}, {})
    cand_run = arm_run(tmp_path / "cand", cases, {"a", "b"}, {})
    # The marker cannot place this finding, but the finding names its own source.
    mark_unknown(cand_run, "b")
    path = cand_run / "b" / "report.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["findings"][-1]["finding_source"] = "model_reviewer"
    path.write_text(json.dumps(raw), encoding="utf-8")

    def compare(candidate_sources: SourceRecords | None) -> AblationComparison:
        return compare_arms(
            cases,
            base_run,
            cand_run,
            manifest(base_run, cases, "base"),
            manifest(cand_run, cases, "cand"),
            "held_out",
            THRESHOLDS,
            candidate_sources=candidate_sources,
        )

    without = compare(None)
    recorded = compare(recover_run_sources(cand_run, ["a", "b"]))

    assert without.candidate == recorded.candidate
    assert without.excluded_cases == recorded.excluded_cases
    assert without.excluded_cases == {"baseline": {}, "candidate": {}}
    assert without.candidate.paired_case_count == 2


def test_a_case_excluded_in_both_arms_or_absent_from_both_runs_is_not_paired(
    tmp_path: Path,
) -> None:
    cases = [make_case("a"), make_case("b"), make_case("absent")]
    base_run = arm_run(tmp_path / "base", cases[:2], {"a", "b"}, {})
    cand_run = arm_run(tmp_path / "cand", cases[:2], {"a"}, {"a": 1})
    mark_unknown(base_run, "b")
    mark_unknown(cand_run, "b")

    comparison = compare_arms(
        cases,
        base_run,
        cand_run,
        manifest(base_run, cases, "base"),
        manifest(cand_run, cases, "cand"),
        "held_out",
        THRESHOLDS,
    )

    reason = "unknown source: 1 findings could not be attributed"
    assert comparison.excluded_cases == {
        "baseline": {"b": reason},
        "candidate": {"b": reason},
    }
    assert comparison.unpaired_cases == {
        "baseline": ["b", "absent"],
        "candidate": ["b", "absent"],
    }
    for arm in (comparison.baseline, comparison.candidate):
        assert (arm.case_count, arm.paired_case_count, arm.excluded_case_count) == (
            3,
            1,
            1,
        )
        assert arm.failure_reasons == {"no output": 1}
    assert comparison.candidate.false_positive_count == 1
    assert not any("arm only" in note for note in comparison.notes)


# Per case and arm: whether the review completed, an unknown finding, a hit, a false positive.
ARM_STATES = (
    "hit",
    "miss_with_false_positive",
    "unknown_hit",
    "unknown_miss",
    "failed",
)


def arm_of_states(root: Path, cases: list[ReplayCase], states: list[str]) -> Path:
    run = arm_run(
        root,
        cases,
        {c.sample_id for c, s in zip(cases, states) if s in ("hit", "unknown_hit")},
        {
            c.sample_id: 1
            for c, s in zip(cases, states)
            if s == "miss_with_false_positive"
        },
        failed={c.sample_id for c, s in zip(cases, states) if s == "failed"},
    )
    for case, state in zip(cases, states):
        if state.startswith("unknown"):
            mark_unknown(run, case.sample_id)
        else:
            pass
    return run


def reference_arms(
    pairs: list[tuple[str, str]],
) -> dict[str, dict[str, object]]:
    """Counted from the states alone, without the scoring code: pair only cases valid in both arms."""
    valid = {"hit", "miss_with_false_positive"}
    paired = [i for i, (b, c) in enumerate(pairs) if b in valid and c in valid]
    expected = {}
    for role, position in (("baseline", 0), ("candidate", 1)):
        states = [pair[position] for pair in pairs]
        tp = sum(states[i] == "hit" for i in paired)
        expected[role] = {
            "counts": (
                tp,
                sum(states[i] == "miss_with_false_positive" for i in paired),
                len(paired) - tp,
            ),
            "paired": len(paired),
            "excluded": sorted(
                f"c{i}" for i, s in enumerate(states) if s.startswith("unknown")
            ),
            "unpaired": [f"c{i}" for i, s in enumerate(states) if s not in valid],
            "failed": sum(s == "failed" for s in states),
        }
    return expected


@pytest.mark.parametrize(
    "pairs",
    [
        *([pair] for pair in itertools.product(ARM_STATES, repeat=2)),
        list(itertools.product(ARM_STATES, repeat=2)),
    ],
    ids=[
        *(f"{b}-{c}" for b, c in itertools.product(ARM_STATES, repeat=2)),
        "every pair at once",
    ],
)
def test_each_arm_is_scored_only_on_the_cases_valid_in_both(
    tmp_path: Path, pairs: list[tuple[str, str]]
) -> None:
    """Every per-case combination of the two arms, alone and all together: no arm's figures include a case excluded or failed in either arm."""
    cases = [make_case(f"c{i}") for i in range(len(pairs))]
    base_run = arm_of_states(tmp_path / "base", cases, [b for b, _ in pairs])
    cand_run = arm_of_states(tmp_path / "cand", cases, [c for _, c in pairs])

    comparison = compare_arms(
        cases,
        base_run,
        cand_run,
        manifest(base_run, cases, "base"),
        manifest(cand_run, cases, "cand"),
        "held_out",
        THRESHOLDS,
    )

    expected = reference_arms(pairs)
    for role, arm in (
        ("baseline", comparison.baseline),
        ("candidate", comparison.candidate),
    ):
        assert (
            arm.true_positive_count,
            arm.false_positive_count,
            arm.false_negative_count,
        ) == expected[role]["counts"]
        assert arm.paired_case_count == expected[role]["paired"]
        assert sorted(comparison.excluded_cases[role]) == expected[role]["excluded"]
        assert arm.excluded_case_count == len(expected[role]["excluded"])  # type: ignore[arg-type]
        assert comparison.unpaired_cases[role] == expected[role]["unpaired"]
        assert sum(arm.failure_reasons.values()) == expected[role]["failed"]
