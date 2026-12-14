# SPDX-License-Identifier: Apache-2.0
"""Replay labeled historical cases through the documentation reviewer."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.models import BudgetConfig, Finding, ModelSettings
from scripts.docs_review.policy import (
    CONTRIBUTOR_CHECKLIST,
    COOKBOOK_RECIPE,
    DOCS_MATCH_CODE,
    KNOWN_RULE_IDS,
)
from scripts.docs_review.replay import (
    ReplayCase,
    ReplayDefect,
    ReplayMaterial,
    ensure_commits,
    load_cases,
    match_findings,
    run_replay,
)
from scripts.docs_review.transport import ReviewerError

REPO_ROOT = Path(__file__).resolve().parents[3]
CASES_PATH = REPO_ROOT / "scripts/docs_review/replay_cases.json"
GUIDE = "docs/cookbook/guide.md"
GUIDE_TEXT = (
    "# Guide cookbook\n"
    "\n"
    "Install the wheel.\n"
    "\n"
    "```bash\n"
    "sgl-omni serve --config examples/configs/guide.yaml\n"
    "```\n"
    "\n"
    "The server listens on port 8000.\n"
)
CUTOFF = datetime(2026, 11, 22, 15, 20, 39, tzinfo=timezone.utc)


class ScriptedReviewer:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.bundle_texts: list[str] = []

    def review(self, bundle_text: str) -> str:
        self.bundle_texts.append(bundle_text)
        response = self.responses[len(self.bundle_texts) - 1]
        if response == "RAISE":
            raise ReviewerError("model failed")
        else:
            return response


class FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 12, 13, tzinfo=timezone.utc)


def git_command(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)
    else:
        return completed.stdout


def start_repository(root: Path) -> str:
    root.mkdir()
    git_command(root, "init")
    git_command(root, "config", "user.email", "docs-review@example.com")
    git_command(root, "config", "user.name", "Docs Review Test")
    git_command(root, "config", "commit.gpgsign", "false")
    (root / "README.md").write_text("Repository.\n", encoding="utf-8")
    return commit_all(root, "base")


def commit_all(repository: Path, message: str) -> str:
    git_command(repository, "add", ".")
    git_command(repository, "commit", "-m", message)
    return git_command(repository, "rev-parse", "HEAD").strip()


def guide_repository(root: Path) -> tuple[str, str]:
    base = start_repository(root)
    path = root / GUIDE
    path.parent.mkdir(parents=True)
    path.write_text(GUIDE_TEXT, encoding="utf-8")
    head = commit_all(root, "add guide")
    return base, head


def sample_budget() -> BudgetConfig:
    return BudgetConfig(
        max_cost_cents_per_call=10,
        max_cost_cents_per_pull_request=50,
        max_cost_cents_per_day=500,
        call_cost_cents=10,
    )


def make_finding(rule_id: str, line_start: int, line_end: int, quote: str) -> Finding:
    return Finding(
        rule_id=rule_id,
        file_path=GUIDE,
        line_start=line_start,
        line_end=line_end,
        quote=quote,
        claim=f"{rule_id} at {line_start}",
        evidence_file_path=GUIDE,
        evidence_line_start=1,
        evidence_line_end=1,
        evidence_quote="# Guide cookbook",
        impact="Readers cannot follow the step.",
        suggested_fix="Explain where the file comes from.",
        change_relation="introduced",
        certainty="supported",
    )


def findings_json(*findings: Finding) -> str:
    return json.dumps([finding.model_dump() for finding in findings])


def make_case(
    base: str,
    head: str,
    sample_id: str = "guide",
    defects: list[ReplayDefect] | None = None,
    materials: list[ReplayMaterial] | None = None,
) -> ReplayCase:
    if defects is None:
        labeled = [
            ReplayDefect(
                defect_id="wheel-lacks-yaml",
                rule_id=COOKBOOK_RECIPE,
                accepted_rule_ids=[DOCS_MATCH_CODE],
                file_path=GUIDE,
                line_start=3,
                line_end=7,
            )
        ]
    else:
        labeled = defects
    if materials is None:
        visible = [
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nRewrite the guide.\n",
            )
        ]
    else:
        visible = materials
    return ReplayCase(
        sample_id=sample_id,
        pull_request_number=7,
        base_commit_sha=base,
        head_commit_sha=head,
        review_cutoff_time=CUTOFF,
        labeled_defects=labeled,
        materials=visible,
        ignored_rule_ids=[CONTRIBUTOR_CHECKLIST],
    )


def replay(
    tmp_path: Path,
    cases: list[ReplayCase],
    reviewer: ScriptedReviewer,
    model_settings: ModelSettings | None = None,
) -> tuple[Path, object]:
    output = tmp_path / "out"
    run = run_replay(
        cases,
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledger.sqlite",
        output_directory=output,
        thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        model_settings=model_settings,
        budget=sample_budget(),
        reviewer=reviewer,
        clock=FixedClock(),
    )
    return output, run


def test_a_matching_finding_counts_as_the_labeled_defect(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    extra = make_finding(DOCS_MATCH_CODE, 9, 9, "port 8000")
    reviewer = ScriptedReviewer([findings_json(hit, extra)])

    output, run = replay(tmp_path, [make_case(base, head)], reviewer)

    (result,) = run.results
    assert result.matched == ["wheel-lacks-yaml"]
    assert result.missed == []
    assert [finding.line_start for finding in result.extra] == [9]
    assert [finding.rule_id for finding in result.ignored] == [CONTRIBUTOR_CHECKLIST]
    assert run.evaluation.true_positive_count == 1
    assert run.evaluation.false_positive_count == 1
    assert run.evaluation.false_negative_count == 0
    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    assert [defect["defect_id"] for defect in dataset[0]["predicted_defects"]] == [
        "wheel-lacks-yaml",
        "unlabeled-1",
    ]
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "| guide | #7 | complete | wheel-lacks-yaml | - | 1 | 1 | 10 |" in summary
    assert (output / "guide" / "report.md").exists()


def test_the_summary_names_the_model_and_prompt_as_the_baseline(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    reviewer = ScriptedReviewer([findings_json()])
    settings = ModelSettings(
        model_name="reviewer-model",
        endpoint_url="https://models.example/v1/chat/completions",
        max_output_tokens=4096,
        api_key_environment_variable="REVIEWER_API_KEY",
        reasoning_effort="high",
    )

    output, run = replay(tmp_path, [make_case(base, head)], reviewer, settings)

    (result,) = run.results
    baseline = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["model_name"] == "reviewer-model"
    assert baseline["endpoint_url"] == "https://models.example/v1/chat/completions"
    assert baseline["max_output_tokens"] == 4096
    assert baseline["reasoning_effort"] == "high"
    assert baseline["prompt_versions"] == [result.report.prompt_version]
    assert baseline["policy_versions"] == [result.report.policy_version]
    assert "REVIEWER_API_KEY" not in json.dumps(baseline)
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "## Baseline" in summary
    assert (
        "Model `reviewer-model` at `https://models.example/v1/chat/completions`, "
        "4096 output tokens at most, reasoning effort `high`." in summary
    )
    assert f"Prompt: `{result.report.prompt_version}`" in summary


def test_a_finding_outside_the_labeled_lines_or_rule_is_a_false_positive(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    wrong_lines = make_finding(COOKBOOK_RECIPE, 9, 9, "port 8000")
    wrong_rule = make_finding("CLAIMS_HAVE_EVIDENCE", 5, 7, "sgl-omni serve")
    reviewer = ScriptedReviewer([findings_json(wrong_lines, wrong_rule)])

    _, run = replay(tmp_path, [make_case(base, head)], reviewer)

    (result,) = run.results
    assert result.matched == []
    assert result.missed == ["wheel-lacks-yaml"]
    assert len(result.extra) == 2
    assert run.evaluation.false_negative_count == 1
    assert run.evaluation.false_positive_count == 2


def test_the_reviewer_sees_only_materials_before_the_cutoff(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    materials = [
        ReplayMaterial(
            kind="pull_request",
            available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
            body="VISIBLE-DESCRIPTION",
        ),
        ReplayMaterial(
            kind="comment",
            available_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
            body="VISIBLE-COMMENT",
        ),
        ReplayMaterial(
            kind="comment",
            available_at=datetime(2026, 11, 23, tzinfo=timezone.utc),
            body="LATER-REVIEW-ANSWER",
        ),
    ]
    reviewer = ScriptedReviewer(["[]"])

    _, run = replay(tmp_path, [make_case(base, head, materials=materials)], reviewer)

    (bundle_text,) = reviewer.bundle_texts
    assert "VISIBLE-DESCRIPTION" in bundle_text
    assert "VISIBLE-COMMENT" in bundle_text
    assert "LATER-REVIEW-ANSWER" not in bundle_text
    (result,) = run.results
    assert result.missed == ["wheel-lacks-yaml"]


def test_an_incomplete_review_is_reported_but_not_scored(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    clean = make_case(base, head, sample_id="clean", defects=[])
    # A different description gives the second case its own review input hash;
    # otherwise the ledger would serve the first report from cache.
    failed = make_case(
        base,
        head,
        sample_id="failed",
        materials=[
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nRewrite the guide again.\n",
            )
        ],
    )
    reviewer = ScriptedReviewer(["[]", "RAISE"])

    output, run = replay(tmp_path, [clean, failed], reviewer)

    assert [result.complete for result in run.results] == [True, False]
    assert [sample.sample_id for sample in run.samples] == ["clean"]
    assert run.evaluation.sample_count == 1
    assert run.evaluation.false_negative_count == 0
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "1 of 2 replays completed; 1 incomplete" in summary
    assert "Incomplete: model request failed" in summary


def test_missing_revisions_are_fetched_from_the_pull_request_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head)
    fetched: list[tuple[str, int]] = []
    present = {base}

    def fake_fetch(repository: Path, remote: str, pull_request_number: int) -> None:
        fetched.append((remote, pull_request_number))
        present.add(head)

    monkeypatch.setattr("scripts.docs_review.replay.fetch_pull_request", fake_fetch)
    monkeypatch.setattr(
        "scripts.docs_review.replay.commit_is_present",
        lambda repository, commit: commit in present,
    )

    ensure_commits(tmp_path / "repo", case, "upstream")

    assert fetched == [("upstream", 7)]


def test_a_revision_the_fetch_does_not_bring_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    monkeypatch.setattr(
        "scripts.docs_review.replay.fetch_pull_request",
        lambda repository, remote, number: None,
    )
    monkeypatch.setattr(
        "scripts.docs_review.replay.commit_is_present",
        lambda repository, commit: commit == base,
    )

    with pytest.raises(RuntimeError, match="refs/pull/7/head"):
        ensure_commits(tmp_path / "repo", make_case(base, head), "origin")


def test_match_findings_counts_one_defect_once() -> None:
    case = make_case("a" * 40, "b" * 40)
    first = make_finding(COOKBOOK_RECIPE, 3, 3, "Install the wheel.")
    second = make_finding(DOCS_MATCH_CODE, 6, 6, "sgl-omni serve")

    predicted, matched, missed, extra, ignored = match_findings(case, [first, second])

    assert [defect.defect_id for defect in predicted] == ["wheel-lacks-yaml"]
    assert matched == ["wheel-lacks-yaml"]
    assert missed == []
    assert extra == []
    assert ignored == []


def test_cases_reject_duplicate_ids_and_reversed_lines(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="line_end"):
        ReplayDefect(
            defect_id="x",
            rule_id=COOKBOOK_RECIPE,
            file_path=GUIDE,
            line_start=5,
            line_end=3,
        )
    duplicate = ReplayDefect(
        defect_id="x",
        rule_id=COOKBOOK_RECIPE,
        file_path=GUIDE,
        line_start=1,
        line_end=1,
    )
    with pytest.raises(ValueError, match="distinct"):
        make_case("a" * 40, "b" * 40, defects=[duplicate, duplicate])
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [
                make_case("a" * 40, "b" * 40).model_dump(mode="json"),
                make_case("a" * 40, "b" * 40).model_dump(mode="json"),
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sample ids"):
        load_cases(cases_path)


def test_checked_in_cases_are_pinned_and_labeled_consistently() -> None:
    cases = load_cases(CASES_PATH)

    assert [case.sample_id for case in cases] == [
        "fish-s2pro-wheel-config",
        "qwen3-tts-shared-usage-links",
    ]
    for case in cases:
        assert case.source.startswith("https://github.com/sgl-project/sglang-omni/")
        assert case.materials, case.sample_id
        for material in case.materials:
            assert material.available_at <= case.review_cutoff_time, case.sample_id
        for defect in case.labeled_defects:
            assert defect.rule_id in KNOWN_RULE_IDS
            assert set(defect.accepted_rule_ids) <= KNOWN_RULE_IDS
            assert defect.file_path.startswith("docs/")
    defect_case, clean_case = cases
    assert [defect.defect_id for defect in defect_case.labeled_defects] == [
        "wheel-lacks-launch-yaml"
    ]
    assert clean_case.labeled_defects == []


def test_cli_replay_without_a_model_reports_every_case_incomplete(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps([make_case(base, head).model_dump(mode="json")]), encoding="utf-8"
    )
    output = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.review_docs",
            "replay",
            "--repository",
            str(tmp_path / "repo"),
            "--cases",
            str(cases_path),
            "--ledger",
            str(tmp_path / "ledger.sqlite"),
            "--output-directory",
            str(output),
            "--precision-minimum",
            "0.5",
            "--recall-minimum",
            "0.5",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["sample_count"] == 0
    report = json.loads((output / "guide" / "report.json").read_text(encoding="utf-8"))
    assert report["execution"] == "incomplete"
    assert "model is not configured" in report["incomplete_reason"]
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "0 of 1 replays completed" in summary
    assert "No model configured; every replay is incomplete." in summary
