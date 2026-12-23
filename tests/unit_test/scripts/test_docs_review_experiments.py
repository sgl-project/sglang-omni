# SPDX-License-Identifier: Apache-2.0
"""Ablation manifests and paired comparisons, on synthetic runs only; no model is called."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.experiments import (
    ExperimentManifest,
    compare_arms,
    compare_manifests,
    components_at,
    labels_sha256,
    manifest_from_run,
    render_comparison,
)
from scripts.docs_review.matching import EVIDENCE_V2, ReplacedDecision
from scripts.docs_review.replay import ReplayCase, dataset_version
from scripts.review_docs import main
from tests.unit_test.scripts.test_docs_review_views import (
    HEAD,
    PORT_CLAIM,
    THRESHOLDS,
    audit_pe,
    make_case,
    make_report,
    model,
    write_run,
)

DATASET = {"version": "v-test", "cases_sha256": "d" * 64}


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


def manifest(
    run: Path, cases: list[ReplayCase], arm: str, **update: object
) -> ExperimentManifest:
    built = manifest_from_run(
        run, cases, "exp", arm, EVIDENCE_V2, "model_only", DATASET
    )
    return built.model_copy(update=update)


def test_a_change_the_arm_did_not_declare_is_a_confound(tmp_path: Path) -> None:
    cases = [make_case("a")]
    run = arm_run(tmp_path / "run", cases, set(), {})
    base = manifest(run, cases, "base")
    tool = manifest(
        run,
        cases,
        "ci-runs",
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
