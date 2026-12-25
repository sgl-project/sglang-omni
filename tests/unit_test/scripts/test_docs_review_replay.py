# SPDX-License-Identifier: Apache-2.0
"""Replay labeled historical cases through the documentation reviewer."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pytest

import scripts.docs_review.replay as replay_module
from scripts.docs_review.adjudicate import (
    LabelRow,
    apply_findings,
    apply_labels,
    draft_labels,
    export_findings,
    judge_finding,
    needs_decision,
    read_rows,
    write_rows,
)
from scripts.docs_review.audit import CONTRIBUTOR_CHECKLIST
from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.matching import (
    LINES_V1,
    ReplayDefect,
    ScoringProtocol,
    finding_key,
    match_record,
)
from scripts.docs_review.mine import (
    PullRequestRecord,
    ReviewComment,
    TextHistory,
    clean_case,
    discover_clean_pull_requests,
    discover_pull_requests,
    draft_cases,
    fetch_record,
    merge_cases,
    path_at,
    review_rounds,
    write_cases,
)
from scripts.docs_review.models import BudgetConfig, Finding, ModelSettings
from scripts.docs_review.replay import (
    RULE_IDS,
    ReplayCase,
    ReplayMaterial,
    build_request,
    compare_runs,
    dataset_fingerprint,
    ensure_commits,
    freeze_dataset,
    labels_fingerprint,
    load_cases,
    load_run,
    manifest_path,
    rescore_run,
    run_replay,
)
from scripts.docs_review.transport import (
    ChatMessage,
    ReviewerError,
    ToolChatTurn,
    ToolDefinition,
)
from scripts.review_docs import main

REPO_ROOT = Path(__file__).resolve().parents[3]
CASES_PATH = REPO_ROOT / "scripts/docs_review/replay_cases"
# The case files hold the benchmark's answers and are kept outside the repository.
needs_dataset = pytest.mark.skipif(
    not CASES_PATH.exists(), reason="the benchmark case files are not in this checkout"
)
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


CLAIMS_HAVE_EVIDENCE = "CLAIMS_HAVE_EVIDENCE"
COOKBOOK_RECIPE = "COOKBOOK_RECIPE"
DOCS_MATCH_CODE = "DOCS_MATCH_CODE"


class ScriptedReviewer:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.max_tool_rounds = 1
        self.request_count = 0
        self.review_inputs: list[str] = []

    def review(self, review_input: str) -> str:
        self.request_count += 1
        self.review_inputs.append(review_input)
        response = self.responses[self.request_count - 1]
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
    scoring: ScoringProtocol = LINES_V1,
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
        scoring=scoring,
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
    assert (
        "| guide | #7 | held_out | complete | wheel-lacks-yaml | - | 1 | 0 | 1 | 10 |"
        in summary
    )
    assert (output / "guide" / "report.md").exists()
    cases = json.loads((output / "cases.json").read_text(encoding="utf-8"))
    assert cases[0]["matched"] == ["wheel-lacks-yaml"]
    assert cases[0]["extra_count"] == 1
    assert cases[0]["latency_seconds"] >= 0
    assert cases[0]["request_count"] == 1


def test_figures_are_reported_per_split(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    calibration = make_case(base, head, sample_id="cal").model_copy(
        update={"split": "calibration"}
    )
    held_out = make_case(
        base,
        head,
        sample_id="held",
        materials=[
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nA different description.\n",
            )
        ],
    )
    reviewer = ScriptedReviewer([findings_json(hit), findings_json()])

    output, run = replay(tmp_path, [calibration, held_out], reviewer)

    assert run.evaluations_by_split["calibration"].recall == 1.0
    assert run.evaluations_by_split["held_out"].recall == 0.0
    assert run.evaluation.recall == 0.5
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["total"]["sample_count"] == 2
    assert evaluation["splits"]["held_out"]["false_negative_count"] == 1
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert (
        "| calibration | 1 | 1 | 1.00 (0.21 to 1.00) | 1.00 (0.21 to 1.00) | 0.00 |"
        in summary
    )
    assert (
        "| held_out | 1 | 1 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.79) | 0.00 |"
        in summary
    )


def test_a_finding_on_a_nit_counts_neither_way_and_any_rule_matches() -> None:
    nit = ReplayDefect(
        defect_id="wording",
        rule_id=None,
        file_path=GUIDE,
        line_start=9,
        line_end=9,
        kind="nit",
    )
    any_rule = ReplayDefect(
        defect_id="any-rule", rule_id=None, file_path=GUIDE, line_start=3, line_end=3
    )
    skipped = ReplayDefect(
        defect_id="praise", file_path=GUIDE, line_start=1, line_end=1, kind="skip"
    )
    case = make_case("a" * 40, "b" * 40, defects=[nit, any_rule, skipped])
    on_nit = make_finding(DOCS_MATCH_CODE, 9, 9, "port 8000")
    on_any = make_finding(CLAIMS_HAVE_EVIDENCE, 3, 3, "Install the wheel.")
    on_skip = make_finding(DOCS_MATCH_CODE, 1, 1, "# Guide cookbook")

    match = match_by_lines(case.labeled_defects, [on_nit, on_any, on_skip], [])

    assert match.matched == ["any-rule"]
    assert match.missed == []
    assert [f.line_start for f in match.neutral] == [9]
    assert [f.line_start for f in match.extra] == [1]
    assert case.defects == [any_rule]
    assert any_rule.labeled().rule_id == "ANY"
    assert match.ignored == []


def test_unadjudicated_cases_are_refused_unless_asked_for(tmp_path: Path) -> None:
    pending = ReplayDefect(
        defect_id="c1",
        file_path=GUIDE,
        line_start=3,
        line_end=3,
        kind="unadjudicated",
        note="reviewer: is this right?",
    )
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [make_case("a" * 40, "b" * 40, defects=[pending]).model_dump(mode="json")]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unadjudicated.*guide"):
        load_cases(cases_path)
    assert load_cases(cases_path, allow_unadjudicated=True)[0].unadjudicated == [
        pending
    ]


def test_the_request_carries_what_the_reviewer_version_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    materials = [
        ReplayMaterial(
            kind="pull_request",
            available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
            body="DESCRIPTION",
        ),
        ReplayMaterial(
            kind="comment",
            available_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
            body="EARLIER-COMMENT",
        ),
    ]
    case = make_case("a" * 40, "b" * 40, materials=materials).model_copy(
        update={"title": "Refactor the guide"}
    )

    # The tool-loop reviewer takes a title and one text: the comments fold
    # into the pull request text under their own heading.
    current = build_request(case, tmp_path, tmp_path / "ledger", None, None)

    assert current.pull_request_title == "Refactor the guide"
    assert current.pull_request_text == (
        "DESCRIPTION\n\n## Comments before the review\n\nEARLIER-COMMENT"
    )
    assert current.follow_up_authorized is True

    # The bundle reviewer took the comments and evidence as separate texts.
    @dataclass(kw_only=True)
    class BundleRequest:
        repository: Path
        base_commit_sha: str
        head_commit_sha: str
        pull_request_number: int
        pull_request_text: str
        comment_text: str = ""
        evidence_text: str = ""
        model_settings: object = None
        budget: object = None
        ledger_path: Path
        follow_up_authorized: bool = False
        include_paths: list[str] = field(default_factory=list)

    monkeypatch.setattr("scripts.docs_review.replay.ReviewRequest", BundleRequest)

    bundle = build_request(case, tmp_path, tmp_path / "ledger", None, None)

    assert isinstance(bundle, BundleRequest)
    assert bundle.pull_request_text == "DESCRIPTION"
    assert bundle.comment_text == "EARLIER-COMMENT"
    assert bundle.include_paths == []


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
        max_tool_rounds=20,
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
        "4096 output tokens at most, reasoning effort `high`" in summary
    )
    assert "max_tool_rounds `20`" in summary
    assert "REVIEWER_API_KEY" not in summary
    assert f"Prompt: `{result.report.prompt_version}`" in summary


def test_a_finding_outside_the_labeled_lines_is_a_false_positive(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    wrong_lines = make_finding(COOKBOOK_RECIPE, 9, 9, "port 8000")
    other_rule = make_finding("CLAIMS_HAVE_EVIDENCE", 5, 7, "sgl-omni serve")
    reviewer = ScriptedReviewer([findings_json(wrong_lines, other_rule)])

    output, run = replay(tmp_path, [make_case(base, head)], reviewer)

    # Same lines under another rule still catches the defect; the rule
    # disagreement is reported, not scored as a miss.
    (result,) = run.results
    assert result.matched == ["wheel-lacks-yaml"]
    assert result.rule_agreed == []
    assert len(result.extra) == 1
    assert run.evaluation.false_negative_count == 0
    assert run.evaluation.false_positive_count == 1
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "Matching: file and lines. Rule agreement: 0 of 1 caught" in summary


def test_require_rule_scores_a_finding_under_another_rule_as_a_miss(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    other_rule = make_finding("CLAIMS_HAVE_EVIDENCE", 5, 7, "sgl-omni serve")
    accepted = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    reviewer = ScriptedReviewer([findings_json(other_rule), findings_json(accepted)])
    strict = make_case(base, head, sample_id="strict")
    also = make_case(
        base,
        head,
        sample_id="accepted",
        materials=[
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nAnother description.\n",
            )
        ],
    )

    output = tmp_path / "out"
    run = run_replay(
        [strict, also],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=output,
        thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        model_settings=None,
        budget=sample_budget(),
        reviewer=reviewer,
        clock=FixedClock(),
        require_rule=True,
        scoring=LINES_V1,
    )

    first, second = run.results
    assert first.matched == [] and len(first.extra) == 1
    assert second.matched == ["wheel-lacks-yaml"]
    assert second.rule_agreed == ["wheel-lacks-yaml"]
    baseline = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["matching"] == "file, lines and rule"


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

    (bundle_text,) = reviewer.review_inputs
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

    match = match_by_lines(case.labeled_defects, [first, second], [])

    assert match.matched == ["wheel-lacks-yaml"]
    assert match.missed == []
    assert match.extra == []
    assert match.neutral == []
    assert match.ignored == []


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


@needs_dataset
def test_checked_in_cases_are_pinned_adjudicated_and_split() -> None:
    cases = load_cases(CASES_PATH)

    by_id = {case.sample_id: case for case in cases}
    assert {"fish-s2pro-wheel-config", "qwen3-tts-shared-usage-links"} <= set(by_id)
    assert len(cases) >= 30
    assert {case.split for case in cases} == {"calibration", "held_out"}
    assert sum(1 for case in cases if case.split == "held_out") >= 10
    assert sum(1 for case in cases if case.sample_id.endswith("-clean")) >= 20
    # Pull requests the reviewer was debugged on must not leak into held-out.
    debugged = {4381, 4938, 5081}
    # Every pull request of the 30-PR set run on #5331 is dev, in every
    # revision, so the held-out split never saw an experiment.
    dev30 = {case.pull_request_number for case in cases if "dev30" in case.tags}
    assert len(dev30) == 30
    for case in cases:
        if case.pull_request_number in debugged | dev30:
            assert case.split == "calibration", case.sample_id
        else:
            pass
    assert sum(len(case.defects) for case in cases) >= 20
    for case in cases:
        assert case.source.startswith("https://github.com/sgl-project/sglang-omni/")
        assert case.materials, case.sample_id
        assert case.materials[0].kind == "pull_request", case.sample_id
        assert case.merged_at is None or case.review_cutoff_time <= case.merged_at
        if case.sample_id.endswith("-clean"):
            # Clean means no human review comment; adjudicated reviewer
            # findings (f) and regression probes (p) may still label it.
            assert not any(
                d.defect_id.startswith("c") for d in case.labeled_defects
            ), case.sample_id
            assert case.review_cutoff_time == case.merged_at, case.sample_id
        else:
            pass
        for material in case.materials:
            assert material.available_at <= case.review_cutoff_time, case.sample_id
        for defect in case.labeled_defects:
            assert defect.kind != "unadjudicated", (case.sample_id, defect.defect_id)
            assert defect.rule_id is None or defect.rule_id in RULE_IDS
            assert set(defect.accepted_rule_ids) <= RULE_IDS
            # A skip only records a reviewed false positive, which may sit on any file.
            if defect.kind != "skip":
                assert defect.file_path.endswith(
                    (".md", ".rst", ".mdx")
                ), defect.defect_id
            else:
                pass
            if defect.kind == "defect":
                assert defect.rule_id is not None, (case.sample_id, defect.defect_id)
                assert defect.note, (case.sample_id, defect.defect_id)
            else:
                pass
            # c: review comment, f: adjudicated finding, p: probe,
            # k: control verification, g: ground-truth integrity review.
            assert defect.defect_id[0] in "cfpkg" or defect.defect_id in {
                "wheel-lacks-launch-yaml"
            }, defect.defect_id
            if defect.defect_id[0] in "cfpkg":
                assert defect.source.startswith("https://github.com/"), defect.defect_id
            else:
                pass
    # The seed labels stay; later versions may add reviewed findings next to them.
    seed = by_id["fish-s2pro-wheel-config"].labeled_defects
    assert seed[0].defect_id == "wheel-lacks-launch-yaml"
    assert by_id["qwen3-tts-shared-usage-links"].defects == []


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
    assert evaluation["total"]["sample_count"] == 0
    report = json.loads((output / "guide" / "report.json").read_text(encoding="utf-8"))
    assert report["execution"] == "incomplete"
    assert "model is not configured" in report["incomplete_reason"]
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "0 of 1 replays completed" in summary
    assert "No model configured; every replay is incomplete." in summary


def test_compare_sets_two_runs_side_by_side(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    for name, response in (("first", findings_json(hit)), ("second", findings_json())):
        run_replay(
            [make_case(base, head)],
            repository=tmp_path / "repo",
            ledger_path=tmp_path / f"{name}.sqlite",
            output_directory=tmp_path / name,
            thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
            model_settings=None,
            budget=sample_budget(),
            reviewer=ScriptedReviewer([response]),
            clock=FixedClock(),
            scoring=LINES_V1,
        )

    comparison = compare_runs(
        [load_run(tmp_path / "first"), load_run(tmp_path / "second")]
    )

    assert "2 runs; 1 cases in every run." in comparison
    assert (
        "| first | total | 1 | 1 | 1.00 (0.21 to 1.00) | 1.00 (0.21 to 1.00) | 0.00 | 10 |"
        in comparison
    )
    assert (
        "| second | total | 1 | 1 | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.79) | 0.00 | 10 |"
        in comparison
    )
    assert "| guide | wheel-lacks-yaml | caught | missed |" in comparison


class FakeGitHub:
    """The GitHub answers for one pull request, as gh would return them."""

    def __init__(self, record: dict[str, object]) -> None:
        self.record = record
        self.rest_paths: list[str] = []

    def rest(self, path: str) -> list[dict[str, object]]:
        self.rest_paths.append(path)
        if "/pulls/" in path and path.endswith("/comments?per_page=100"):
            comments = self.record["review_comments"]
        elif "/issues/" in path:
            comments = self.record["issue_comments"]
        else:
            raise AssertionError(path)
        assert isinstance(comments, list)
        return comments

    def graphql(self, query: str, variables: dict[str, object]) -> dict[str, object]:
        if "node(id:" in query:
            histories = self.record.get("comment_histories", {})
            assert isinstance(histories, dict)
            return {"node": histories.get(variables["id"])}
        elif "userContentEdits" in query:
            return {"repository": {"pullRequest": self.record["pull"]}}
        else:
            self.searches = getattr(self, "searches", [])
            self.searches.append(str(variables.get("search")))
            return {"search": self.record["discovery"]}


def review_comment(
    comment_id: int,
    author: str,
    created_at: str,
    commit: str,
    path: str = GUIDE,
    line: int | None = 6,
    start_line: int | None = None,
    body: str = "This flag does not exist.",
    in_reply_to: int | None = None,
    updated_at: str | None = None,
) -> dict[str, object]:
    return {
        "id": comment_id,
        "node_id": f"review-comment-{comment_id}",
        "updated_at": updated_at or created_at,
        "user": {"login": author, "type": "User"},
        "created_at": created_at,
        "original_commit_id": commit,
        "path": path,
        "original_line": line,
        "original_start_line": start_line,
        "body": body,
        "html_url": f"https://github.com/o/r/pull/7#discussion_r{comment_id}",
        "in_reply_to_id": in_reply_to,
    }


def pull_record(head: str, later_head: str) -> dict[str, object]:
    return {
        "pull": {
            "title": "Refactor the guide",
            "body": "## Motivation\n\nFixed everything the review asked for.\n",
            "createdAt": "2026-11-19T04:33:01Z",
            "mergedAt": "2026-11-23T10:00:00Z",
            "baseRefName": "main",
            "author": {"login": "writer"},
            "userContentEdits": {
                "nodes": [
                    {
                        "editedAt": "2026-11-23T09:00:00Z",
                        "diff": "## Motivation\n\nFixed everything the review asked for.\n",
                    },
                    {
                        "editedAt": "2026-11-19T04:33:01Z",
                        "diff": "## Motivation\n\nRewrite the guide.\n",
                    },
                ]
            },
        },
        "review_comments": [
            review_comment(
                11,
                "reviewer",
                "2026-11-22T15:20:39Z",
                head,
                line=6,
                body="This flag does not exist.",
            ),
            review_comment(
                12,
                "reviewer",
                "2026-11-22T15:21:00Z",
                head,
                line=9,
                start_line=8,
                body="Port is wrong.",
            ),
            review_comment(
                13,
                "writer",
                "2026-11-22T16:00:00Z",
                head,
                line=6,
                body="Fixed.",
                in_reply_to=11,
            ),
            review_comment(
                14,
                "github-actions[bot]",
                "2026-11-22T15:00:00Z",
                head,
                line=3,
                body="bot noise",
            ),
            review_comment(
                15,
                "reviewer",
                "2026-11-22T15:22:00Z",
                head,
                path="scripts/x.py",
                body="code comment",
            ),
            review_comment(
                16,
                "reviewer",
                "2026-11-23T08:00:00Z",
                later_head,
                line=3,
                body="Second round.",
            ),
        ],
        "issue_comments": [
            {
                "user": {"login": "maintainer", "type": "User"},
                "created_at": "2026-11-20T00:00:00Z",
                "updated_at": "2026-11-20T00:00:00Z",
                "body": "Please also check the port.",
            },
            {
                "user": {"login": "sglang-bot", "type": "Bot"},
                "created_at": "2026-11-20T00:00:01Z",
                "updated_at": "2026-11-20T00:00:01Z",
                "body": "CI suggestion",
            },
            {
                "user": {"login": "maintainer", "type": "User"},
                "created_at": "2026-11-23T09:30:00Z",
                "updated_at": "2026-11-23T09:30:00Z",
                "body": "LGTM",
            },
        ],
        "discovery": {
            "pageInfo": {"hasNextPage": False, "endCursor": None},
            "nodes": [
                {
                    "number": 7,
                    "author": {"login": "writer"},
                    "reviewThreads": {
                        "nodes": [
                            {
                                "path": GUIDE,
                                "comments": {
                                    "nodes": [{"author": {"login": "reviewer"}}]
                                },
                            }
                        ]
                    },
                },
                {
                    "number": 8,
                    "author": {"login": "writer"},
                    "reviewThreads": {
                        "nodes": [
                            {
                                "path": GUIDE,
                                "comments": {
                                    "nodes": [{"author": {"login": "writer"}}]
                                },
                            }
                        ]
                    },
                },
                {
                    "number": 9,
                    "author": {"login": "writer"},
                    "reviewThreads": {
                        "nodes": [
                            {
                                "path": "scripts/x.py",
                                "comments": {
                                    "nodes": [{"author": {"login": "reviewer"}}]
                                },
                            }
                        ]
                    },
                },
            ],
        },
    }


def test_mining_drafts_one_case_per_reviewed_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base, head = guide_repository(repo)
    (repo / GUIDE).write_text(GUIDE_TEXT + "\nMore.\n", encoding="utf-8")
    later_head = commit_all(repo, "address review")
    git_command(repo, "update-ref", "refs/remotes/origin/main", base)
    github = FakeGitHub(pull_record(head, later_head))

    record = fetch_record(github, "o/r", 7)
    rounds = review_rounds(record)
    cases = draft_cases(
        record,
        repo,
        "origin",
        datetime(2026, 11, 25, tzinfo=timezone.utc),
        [CONTRIBUTOR_CHECKLIST],
        warn=lambda message: None,
    )

    assert [len(r.comments) for r in rounds] == [2, 1]
    first, second = cases
    assert first.sample_id == "pr7-r1"
    assert first.head_commit_sha == head
    assert first.base_commit_sha == base
    assert first.split == "calibration"
    assert first.title == "Refactor the guide"
    assert first.review_cutoff_time == datetime(
        2026, 11, 22, 15, 20, 39, tzinfo=timezone.utc
    )
    assert [d.defect_id for d in first.labeled_defects] == ["c11", "c12"]
    assert first.labeled_defects[1].line_start == 8
    assert first.labeled_defects[1].line_end == 9
    assert all(
        d.kind == "unadjudicated" and d.rule_id is None for d in first.labeled_defects
    )
    assert first.labeled_defects[0].note == "reviewer: This flag does not exist."
    assert first.labeled_defects[0].source.endswith("discussion_r11")
    assert first.source.endswith("discussion_r11")
    assert first.ignored_rule_ids == [CONTRIBUTOR_CHECKLIST]
    assert first.materials[0].kind == "pull_request"
    assert first.materials[0].body == "## Motivation\n\nRewrite the guide.\n"
    assert [m.body for m in first.materials[1:]] == [
        "maintainer commented:\n\nPlease also check the port."
    ]
    assert second.sample_id == "pr7-r2"
    assert second.head_commit_sha == later_head
    assert [d.defect_id for d in second.labeled_defects] == ["c16"]
    earlier = [m.body for m in second.materials if m.kind == "comment"]
    assert any(
        m.startswith("reviewer commented on docs/cookbook/guide.md:6") for m in earlier
    )
    assert all("LGTM" not in m for m in earlier)
    with pytest.raises(ValueError, match="unadjudicated"):
        cases_path = tmp_path / "cases.json"
        cases_path.write_text(
            json.dumps([c.model_dump(mode="json") for c in cases]), encoding="utf-8"
        )
        load_cases(cases_path)


def test_mining_again_keeps_adjudications(tmp_path: Path) -> None:
    draft = make_case(
        "a" * 40,
        "b" * 40,
        sample_id="pr7-r1",
        defects=[
            ReplayDefect(
                defect_id="c11",
                file_path=GUIDE,
                line_start=6,
                line_end=6,
                kind="unadjudicated",
                note="r: flag",
            ),
            ReplayDefect(
                defect_id="c12",
                file_path=GUIDE,
                line_start=8,
                line_end=9,
                kind="unadjudicated",
                note="r: port",
            ),
        ],
    )
    adjudicated = draft.model_copy(
        update={
            "split": "held_out",
            "labeled_defects": [
                ReplayDefect(
                    defect_id="c11",
                    rule_id=DOCS_MATCH_CODE,
                    file_path=GUIDE,
                    line_start=5,
                    line_end=7,
                    kind="defect",
                    note="flag missing",
                ),
            ],
        }
    )
    newer_draft = draft.model_copy(update={"title": "Refreshed title"})

    merged = merge_cases(
        [adjudicated], [newer_draft, make_case("a" * 40, "b" * 40, sample_id="pr9-r1")]
    )

    assert [c.sample_id for c in merged] == ["pr7-r1", "pr9-r1"]
    kept = merged[0]
    assert kept.title == "Refreshed title"
    assert kept.split == "held_out"
    assert [
        (d.defect_id, d.kind, d.rule_id, d.line_start) for d in kept.labeled_defects
    ] == [
        ("c11", "defect", DOCS_MATCH_CODE, 5),
        ("c12", "unadjudicated", None, 8),
    ]


def test_discovery_keeps_pull_requests_reviewed_by_someone_else(tmp_path: Path) -> None:
    github = FakeGitHub(pull_record("a" * 40, "b" * 40))

    since = datetime(2026, 10, 1, tzinfo=timezone.utc)
    assert discover_pull_requests(github, "o/r", since) == [7]
    assert github.searches == ["repo:o/r is:pr is:merged merged:>=2026-10-01"]


def test_a_pull_request_without_review_comments_becomes_a_clean_case(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base, head = guide_repository(repo)
    git_command(repo, "update-ref", "refs/remotes/origin/main", base)
    record = pull_record(head, head)
    record["review_comments"] = []
    github = FakeGitHub(record)
    fetched = fetch_record(github, "o/r", 7)
    # The final head is what refs/pull/7/head would bring; the test repo has
    # no remote, so FETCH_HEAD is set by hand.
    (repo / ".git" / "FETCH_HEAD").write_text(f"{head}\n", encoding="utf-8")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("scripts.docs_review.mine.fetch_ref", lambda *a: True)
        case = clean_case(
            fetched,
            repo,
            "origin",
            datetime(2026, 11, 25, tzinfo=timezone.utc),
            [CONTRIBUTOR_CHECKLIST],
            warn=lambda message: None,
        )

    assert case is not None
    assert case.sample_id == "pr7-clean"
    assert case.head_commit_sha == head
    assert case.base_commit_sha == base
    assert case.labeled_defects == []
    assert case.review_cutoff_time == datetime(2026, 11, 23, 10, 0, tzinfo=timezone.utc)
    assert case.materials[0].body == (
        "## Motivation\n\nFixed everything the review asked for.\n"
    )
    assert [m.body for m in case.materials[1:]] == [
        "maintainer commented:\n\nPlease also check the port.",
        "maintainer commented:\n\nLGTM",
    ]
    assert case.source == "https://github.com/o/r/pull/7"
    reviewed = fetch_record(github, "o/r", 7)
    reviewed.review_comments = fetched.review_comments or [
        ReviewComment(
            comment_id=1,
            author="r",
            created_at=case.review_cutoff_time,
            commit_sha=head,
            path=GUIDE,
            line_start=1,
            line_end=1,
            body=TextHistory(current="x"),
            url="",
        )
    ]
    assert (
        clean_case(
            reviewed,
            repo,
            "origin",
            datetime(2026, 11, 25, tzinfo=timezone.utc),
            [],
            warn=lambda m: None,
        )
        is None
    )


def test_review_rounds_order_by_first_comment() -> None:
    record = PullRequestRecord(
        repo="o/r",
        number=7,
        title=TextHistory(current="t"),
        author="writer",
        created_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
        merged_at=None,
        base_ref="main",
        body=TextHistory(current="current"),
        review_comments=[
            ReviewComment(
                comment_id=2,
                author="r",
                created_at=datetime(2026, 11, 21, tzinfo=timezone.utc),
                commit_sha="b" * 40,
                path=GUIDE,
                line_start=1,
                line_end=1,
                body=TextHistory(current="later"),
                url="",
            ),
            ReviewComment(
                comment_id=1,
                author="r",
                created_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
                commit_sha="a" * 40,
                path=GUIDE,
                line_start=1,
                line_end=1,
                body=TextHistory(current="first"),
                url="",
            ),
        ],
    )

    assert [r.commit_sha[0] for r in review_rounds(record)] == ["a", "b"]


def test_cases_are_written_one_file_per_pull_request_and_loaded_together(
    tmp_path: Path,
) -> None:
    seven = make_case("a" * 40, "b" * 40, sample_id="pr7-r1")
    seven_again = make_case("a" * 40, "c" * 40, sample_id="pr7-r2")
    nine = make_case("a" * 40, "d" * 40, sample_id="pr9-r1").model_copy(
        update={"pull_request_number": 9}
    )
    directory = tmp_path / "cases"

    write_cases(directory, [seven, nine, seven_again])

    assert sorted(p.name for p in directory.glob("*.json")) == ["pr7.json", "pr9.json"]
    loaded = load_cases(directory)
    assert [case.sample_id for case in loaded] == ["pr7-r1", "pr7-r2", "pr9-r1"]
    single = tmp_path / "cases.json"
    write_cases(single, [nine])
    assert [case.sample_id for case in load_cases(single)] == ["pr9-r1"]


def test_a_comment_path_is_resolved_to_its_name_at_the_reviewed_commit(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base, head = guide_repository(repo)
    git_command(repo, "mv", GUIDE, "docs/cookbook/renamed.md")
    final = commit_all(repo, "rename the guide")

    assert path_at(repo, head, final, "docs/cookbook/renamed.md") == GUIDE
    assert path_at(repo, head, final, GUIDE) == GUIDE
    assert path_at(repo, head, None, "docs/cookbook/renamed.md") == (
        "docs/cookbook/renamed.md"
    )


class ScriptedModel:
    """Answers one text per prompt, in order; records what it was asked."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.prompts: list[str] = []

    def send(self, messages, tools, forced_tool_name):  # type: ignore[no-untyped-def]
        self.prompts.append(messages[-1].content)
        answer = self.answers[len(self.prompts) - 1]

        class Turn:
            content = answer

        return Turn()


def test_label_drafts_carry_the_evidence_and_a_proposal(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base, head = guide_repository(repo)
    (repo / GUIDE).write_text(
        GUIDE_TEXT.replace(
            "examples/configs/guide.yaml", "examples/configs/fixed.yaml"
        ),
        encoding="utf-8",
    )
    final = commit_all(repo, "fix the config path")
    pending = ReplayDefect(
        defect_id="c1",
        file_path=GUIDE,
        line_start=5,
        line_end=7,
        kind="unadjudicated",
        note="reviewer: this yaml is not in the wheel",
        source="https://github.com/o/r/pull/7#discussion_r1",
    )
    case = make_case(base, head, defects=[pending])
    model = ScriptedModel(
        [
            '{"kind": "defect", "rule_id": "COOKBOOK_RECIPE", "note": "The wheel lacks guide.yaml."}'
        ]
    )

    rows = draft_labels([case], repo, {7: final}, model)

    (row,) = rows
    assert row.defect_id == "c1"
    assert "6: sgl-omni serve --config examples/configs/guide.yaml" in row.evidence
    assert "+sgl-omni serve --config examples/configs/guide.yaml" in row.evidence
    assert "-sgl-omni serve --config examples/configs/guide.yaml" in row.evidence
    assert "+sgl-omni serve --config examples/configs/fixed.yaml" in row.evidence
    assert row.proposal.kind == "defect"
    assert row.proposal.rule_id == "COOKBOOK_RECIPE"
    assert "Labeling criteria" not in model.prompts[0]
    assert "this yaml is not in the wheel" in model.prompts[0]

    row.decision = "accept"
    applied = apply_labels([case], rows)

    assert applied == 1
    (labeled,) = case.labeled_defects
    assert labeled.kind == "defect"
    assert labeled.rule_id == "COOKBOOK_RECIPE"
    assert labeled.note == "The wheel lacks guide.yaml."
    assert case.unadjudicated == []


def test_a_bad_proposal_falls_back_to_unadjudicated_and_labels_are_checked(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base, head = guide_repository(repo)
    pending = ReplayDefect(
        defect_id="c1", file_path=GUIDE, line_start=5, line_end=7, kind="unadjudicated"
    )
    case = make_case(base, head, defects=[pending])

    rows = draft_labels([case], repo, {}, ScriptedModel(["not json at all"]))
    assert rows[0].proposal.kind == "unadjudicated"
    rows[0].decision = "accept"
    with pytest.raises(ValueError, match="nothing proposed"):
        apply_labels([case], rows)
    rows[0].decision = "defect"
    with pytest.raises(ValueError, match="needs a rule_id"):
        apply_labels([case], rows)
    rows[0].rule_id = "DOCS_MATCH_CODE"
    rows[0].note = "Flag missing."
    assert apply_labels([case], rows) == 1
    assert case.defects[0].rule_id == "DOCS_MATCH_CODE"
    worksheet = tmp_path / "labels.json"
    write_rows(worksheet, rows)
    assert [r.defect_id for r in read_rows(worksheet, LabelRow)] == ["c1"]


def test_unmatched_findings_are_exported_decided_and_added_as_labels(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    port = make_finding(DOCS_MATCH_CODE, 9, 9, "port 8000")
    title = make_finding(CLAIMS_HAVE_EVIDENCE, 1, 1, "# Guide cookbook")
    reviewer = ScriptedReviewer([findings_json(hit, port, title)])
    case = make_case(base, head)
    output, run = replay(tmp_path, [case], reviewer)

    rows = export_findings(output, [case])

    assert [(r.line_start, r.rule_id) for r in rows] == [
        (9, DOCS_MATCH_CODE),
        (1, CLAIMS_HAVE_EVIDENCE),
    ]
    assert rows[0].judge_verdict is None
    rows[0].decision = "defect"
    rows[0].note = "The server listens on 8080, not 8000."
    rows[1].decision = "reject"

    calibration = apply_findings([case], rows, "replay-out/replay.md")

    assert calibration.decided == 2
    assert calibration.judged == 0
    kinds = {
        d.defect_id: (d.kind, d.rule_id, d.line_start) for d in case.labeled_defects
    }
    assert kinds["wheel-lacks-yaml"] == ("defect", COOKBOOK_RECIPE, 3)
    assert kinds[f"f{rows[0].finding_id}"] == ("defect", DOCS_MATCH_CODE, 9)
    assert kinds[f"f{rows[1].finding_id}"] == ("skip", None, 1)
    assert all(
        d.source == "replay-out/replay.md"
        for d in case.labeled_defects
        if d.defect_id.startswith("f")
    )
    # Exporting again finds nothing new: every finding is now covered.
    assert export_findings(output, [case]) == []
    # The next replay counts the confirmed finding as caught and the
    # rejected one as a known false positive, not as a new question.


def test_the_judge_moves_findings_between_caught_held_and_false_positive(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    # The reviewer reports the labeled defect under another rule on other
    # lines, a real problem nobody labeled, and a wrong claim.
    other_lines = make_finding(CLAIMS_HAVE_EVIDENCE, 9, 9, "port 8000")
    real = make_finding(DOCS_MATCH_CODE, 1, 1, "# Guide cookbook")
    wrong = make_finding(COOKBOOK_RECIPE, 9, 9, "port 8000")
    reviewer = ScriptedReviewer([findings_json(other_lines, real, wrong)])
    judge = ScriptedModel(
        [
            '{"verdict": "same_defect", "defect_id": "wheel-lacks-yaml", "reason": "same yaml problem"}',
            '{"verdict": "real_defect", "defect_id": null, "reason": "title names the wrong model"}',
            '{"verdict": "not_a_defect", "defect_id": null, "reason": "the port is right"}',
        ]
    )
    case = make_case(base, head)
    output = tmp_path / "out"

    run = run_replay(
        [case],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledger.sqlite",
        output_directory=output,
        thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        model_settings=None,
        budget=sample_budget(),
        reviewer=reviewer,
        clock=FixedClock(),
        judge=judge,
    )

    (result,) = run.results
    assert result.missed == ["wheel-lacks-yaml"]
    assert run.evaluation.recall == 0.0
    assert run.evaluation.false_positive_count == 3
    assert run.judged_evaluation is not None
    assert run.judged_evaluation.recall == 1.0
    assert run.judged_evaluation.false_positive_count == 1
    assert "Labeled defects:\n- wheel-lacks-yaml" in judge.prompts[0]
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "## Figures with the judge" in summary
    assert "1 findings the judge called real unlabeled defects are held" in summary
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["judged"]["total"]["true_positive_count"] == 1
    cases_json = json.loads((output / "cases.json").read_text(encoding="utf-8"))
    assert len(cases_json[0]["judgements"]) == 3

    rows = export_findings(output, [case], {result.case.sample_id: result.judgements})
    verdicts = {r.rule_id: r.judge_verdict for r in rows}
    assert verdicts == {
        CLAIMS_HAVE_EVIDENCE: "same_defect",
        DOCS_MATCH_CODE: "real_defect",
        COOKBOOK_RECIPE: "not_a_defect",
    }
    for row in rows:
        row.decision = {
            CLAIMS_HAVE_EVIDENCE: "",
            DOCS_MATCH_CODE: "defect",
            COOKBOOK_RECIPE: "defect",
        }[row.rule_id]
    calibration = apply_findings([case], rows, "run")
    assert calibration.decided == 2
    assert calibration.judged == 2
    assert calibration.agreed == 1
    assert [d[2:] for d in calibration.disagreements] == [("not_a_defect", "defect")]


class FailingModel:
    def send(
        self, messages: list[ChatMessage], tools: list[ToolDefinition], forced: None
    ) -> ToolChatTurn:
        raise ReviewerError("model request failed: HTTP 503")


def test_a_judge_that_fails_or_answers_nonsense_leaves_the_finding_unjudged(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head)
    finding = make_finding(DOCS_MATCH_CODE, 9, 9, "port 8000")
    answers = [
        "I could not decide.",
        '{"verdict": "maybe"}',
        '{"verdict": "same_defect", "defect_id": "no-such-defect", "reason": "r"}',
    ]
    judge = ScriptedModel(answers)

    failed = judge_finding(FailingModel(), case, finding)

    assert failed.verdict == "unjudged" and "HTTP 503" in failed.reason
    assert [judge_finding(judge, case, finding).verdict for _ in answers] == [
        "unjudged"
    ] * 3

    output = tmp_path / "out"
    run = run_replay(
        [case],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledger",
        output_directory=output,
        thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        model_settings=None,
        budget=sample_budget(),
        reviewer=ScriptedReviewer([findings_json(finding)]),
        clock=FixedClock(),
        judge=FailingModel(),
        judge_model_name="judge-model",
    )

    assert run.judged_evaluation is not None
    assert run.judged_evaluation.false_positive_count == 1
    summary = (output / "replay.md").read_text(encoding="utf-8")
    assert "Judge model `judge-model`." in summary
    assert "The judge reached a verdict on 0 of 1 unmatched findings." in summary
    assert f"- Unjudged: guide {finding_key(finding)}: judge request failed" in summary
    baseline = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["judge_model_name"] == "judge-model"
    assert baseline["judge_is_reviewer_model"] is False

    (row,) = export_findings(
        output, [case], {case.sample_id: run.results[0].judgements}
    )
    assert row.judge_verdict == "unjudged"
    row.decision = "reject"
    calibration = apply_findings([case], [row], "run")
    assert calibration.decided == 1 and calibration.judged == 0


def test_replay_refuses_the_reviewer_as_its_own_judge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    cases = tmp_path / "cases"
    write_cases(cases, [make_case(base, head)])
    model_file = tmp_path / "model.json"
    model_file.write_text(
        json.dumps(
            {
                "model_name": "reviewer-model",
                "endpoint_url": "https://example.invalid/v1/chat/completions",
                "max_output_tokens": 100,
                "api_key_environment_variable": "DOCS_REVIEW_TEST_KEY_NOT_SET",
            }
        ),
        encoding="utf-8",
    )
    arguments = [
        "replay",
        "--repository",
        str(tmp_path / "repo"),
        "--cases",
        str(cases),
        "--model-file",
        str(model_file),
        "--judge-model-file",
        str(model_file),
        "--ledger",
        str(tmp_path / "ledger"),
        "--output-directory",
        str(tmp_path / "out"),
        "--precision-minimum",
        "0.5",
        "--recall-minimum",
        "0.5",
    ]

    assert main(arguments) == 1
    assert "the judge is the reviewer's own model" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    # Without a budget file no request is made, so the flag can be tested offline.
    assert main([*arguments, "--allow-same-judge-model"]) == 0
    baseline = json.loads((tmp_path / "out/baseline.json").read_text(encoding="utf-8"))
    assert baseline["judge_is_reviewer_model"] is True
    assert "its verdicts are not independent" in " ".join(
        (tmp_path / "out/replay.md").read_text(encoding="utf-8").split()
    )


def test_rescore_does_not_score_a_report_of_other_commits(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    thresholds = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)
    run_replay(
        [make_case(base, head)],
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledger",
        output_directory=tmp_path / "out",
        thresholds=thresholds,
        model_settings=None,
        budget=sample_budget(),
        reviewer=ScriptedReviewer([findings_json()]),
        clock=FixedClock(),
    )

    rescored = rescore_run(
        [make_case(base, "f" * 40)], tmp_path / "out", tmp_path / "rescored", thresholds
    )

    assert rescored.results == []
    coverage = json.loads(
        (tmp_path / "rescored" / "coverage.json").read_text(encoding="utf-8")
    )
    assert coverage["fresh_replay_required"] == {
        "guide": "the report reviewed other commits"
    }


def test_clean_discovery_keeps_documentation_pull_requests_nobody_reviewed() -> None:
    record = pull_record("a" * 40, "b" * 40)
    record["discovery"]["nodes"] = [
        {
            "number": 7,
            "author": {"login": "writer"},
            "files": {"nodes": [{"path": GUIDE}]},
            "reviewThreads": {
                "nodes": [
                    {
                        "path": GUIDE,
                        "comments": {"nodes": [{"author": {"login": "reviewer"}}]},
                    }
                ]
            },
        },
        {
            "number": 8,
            "author": {"login": "writer"},
            "files": {"nodes": [{"path": GUIDE}]},
            "reviewThreads": {
                "nodes": [
                    {
                        "path": GUIDE,
                        "comments": {"nodes": [{"author": {"login": "writer"}}]},
                    }
                ]
            },
        },
        {
            "number": 9,
            "author": {"login": "writer"},
            "files": {"nodes": [{"path": "scripts/x.py"}]},
            "reviewThreads": {"nodes": []},
        },
    ]
    github = FakeGitHub(record)

    since = datetime(2026, 11, 25, tzinfo=timezone.utc)
    assert discover_clean_pull_requests(github, "o/r", since) == [8]


def test_every_round_of_one_pull_request_is_reviewed_in_parallel(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    # Four review rounds of pull request 7. One shared ledger would refuse
    # the third with "pull request round limit reached".
    rounds = [
        make_case(
            base,
            head,
            sample_id=f"pr7-r{index}",
            materials=[
                ReplayMaterial(
                    kind="pull_request",
                    available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                    body=f"## Motivation\n\nRound {index}.\n",
                )
            ],
        )
        for index in range(1, 5)
    ]
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")
    reviewer = ScriptedReviewer([findings_json(hit)] * 4)

    run = run_replay(
        rounds,
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=tmp_path / "out",
        thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
        model_settings=None,
        budget=sample_budget(),
        reviewer=reviewer,
        clock=FixedClock(),
        workers=3,
        scoring=LINES_V1,
    )

    assert [r.case.sample_id for r in run.results] == [c.sample_id for c in rounds]
    assert [r.report.execution for r in run.results] == ["complete"] * 4
    assert run.evaluation.true_positive_count == 4
    assert sorted(p.name for p in (tmp_path / "ledgers").iterdir()) == [
        f"pr7-r{index}.sqlite" for index in range(1, 5)
    ]


def test_a_case_that_cannot_be_collected_is_incomplete_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    good = make_case(base, head, sample_id="good")
    bad = make_case(
        base,
        head,
        sample_id="bad",
        materials=[
            ReplayMaterial(
                kind="pull_request",
                available_at=datetime(2026, 11, 19, tzinfo=timezone.utc),
                body="## Motivation\n\nToo many files.\n",
            )
        ],
    )
    real = replay_module.replay_case

    def flaky(case, *args, **kwargs):  # type: ignore[no-untyped-def]
        if case.sample_id == "bad":
            raise OSError(206, "The filename or extension is too long")
        else:
            return real(case, *args, **kwargs)

    monkeypatch.setattr("scripts.docs_review.replay.replay_case", flaky)
    hit = make_finding(DOCS_MATCH_CODE, 5, 7, "sgl-omni serve")

    output, run = replay(tmp_path, [good, bad], ScriptedReviewer([findings_json(hit)]))

    assert [r.report.execution for r in run.results] == ["complete", "incomplete"]
    assert "too long" in run.results[1].report.incomplete_reason
    assert run.evaluation.sample_count == 1
    assert "1 of 2 replays completed" in (output / "replay.md").read_text(
        encoding="utf-8"
    )


def test_rescore_applies_new_labels_to_a_saved_run_without_the_model(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    port = make_finding(DOCS_MATCH_CODE, 9, 9, "port 8000")
    case = make_case(base, head)
    output, first = replay(tmp_path, [case], ScriptedReviewer([findings_json(port)]))
    assert first.evaluation.false_positive_count == 1
    assert first.evaluation.recall == 0.0
    # A person confirms the finding: it becomes a labeled defect.
    rows = export_findings(output, [case])
    rows[0].decision = "defect"
    apply_findings([case], rows, "replay-out/replay.md")

    rescored = rescore_run(
        [case],
        output,
        tmp_path / "rescored",
        EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
    )

    (result,) = rescored.results
    assert result.matched == [f"f{rows[0].finding_id}"]
    assert rescored.evaluation.false_positive_count == 0
    assert rescored.evaluation.true_positive_count == 1
    assert rescored.evaluation.false_negative_count == 1
    assert result.latency_seconds == round(first.results[0].latency_seconds, 3)
    assert (tmp_path / "rescored" / "replay.md").exists()
    assert (tmp_path / "rescored" / "guide" / "report.json").exists()


def test_a_frozen_dataset_is_recorded_in_every_run_and_edits_show(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    cases_dir = tmp_path / "cases"
    write_cases(cases_dir, [make_case(base, head)])
    manifest = freeze_dataset(
        cases_dir, "v1", datetime(2026, 12, 19, tzinfo=timezone.utc)
    )
    assert manifest["version"] == "v1"
    assert manifest["splits"] == {"calibration": [], "held_out": ["guide"]}
    assert (tmp_path / "cases.manifest.json").exists()

    def run(name: str) -> dict:
        run_replay(
            load_cases(cases_dir),
            repository=tmp_path / "repo",
            ledger_path=tmp_path / f"{name}-ledgers",
            output_directory=tmp_path / name,
            thresholds=EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
            model_settings=None,
            budget=sample_budget(),
            reviewer=ScriptedReviewer([findings_json()]),
            clock=FixedClock(),
            cases_path=cases_dir,
        )
        return json.loads((tmp_path / name / "baseline.json").read_text("utf-8"))

    assert run("frozen")["dataset"]["version"] == "v1"
    edited = load_cases(cases_dir)
    edited[0].labeled_defects[0].line_end = 8
    write_cases(cases_dir, edited)
    assert run("edited")["dataset"]["version"] == "v1+modified"


def test_the_labels_fingerprint_follows_labels_and_not_other_fields() -> None:
    case = make_case("a" * 40, "b" * 40)
    before = labels_fingerprint([case])
    case.title = "another title"
    assert labels_fingerprint([case]) == before
    case.labeled_defects[0].kind = "nit"
    assert labels_fingerprint([case]) != before


@needs_dataset
def test_the_checked_in_dataset_matches_its_frozen_version() -> None:
    manifest_file = manifest_path(CASES_PATH)
    if not manifest_file.exists():
        pytest.skip("the dataset has not been frozen yet")
    else:
        pass
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    cases = load_cases(CASES_PATH)

    # A frozen version is never edited in place; changes go to a new version.
    assert dataset_fingerprint(cases) == manifest["cases_sha256"], manifest["version"]
    # v1 was frozen before the manifest recorded a fingerprint of the labels.
    if manifest["version"] != "v1":
        assert labels_fingerprint(cases) == manifest["labels_sha256"]
    else:
        assert "labels_sha256" not in manifest
    for split, ids in manifest["splits"].items():
        assert sorted(c.sample_id for c in cases if c.split == split) == ids


# --------------------------------------------------- additional anchors (v1.1)

from scripts.docs_review.adjudicate import (  # noqa: E402
    AgreementRow,
    FindingRow,
    judge_agreement,
)
from scripts.docs_review.matching import AnchorRange, match_by_lines  # noqa: E402

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40


def anchored_defect() -> ReplayDefect:
    return ReplayDefect(
        defect_id="c1",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=3,
        line_end=7,
        additional_anchors=[
            AnchorRange(file_path=GUIDE, line_start=20, line_end=21, source="c2")
        ],
    )


def test_a_finding_on_an_additional_anchor_catches_the_defect() -> None:
    case = make_case(BASE_SHA, HEAD_SHA, defects=[anchored_defect()])
    match = match_by_lines(
        case.labeled_defects, [make_finding(DOCS_MATCH_CODE, 20, 20, "x")], []
    )
    assert match.matched == ["c1"] and match.missed == [] and match.extra == []


def test_findings_on_the_primary_and_an_anchor_count_the_defect_once() -> None:
    case = make_case(BASE_SHA, HEAD_SHA, defects=[anchored_defect()])
    match = match_by_lines(
        case.labeled_defects,
        [
            make_finding(DOCS_MATCH_CODE, 4, 4, "a"),
            make_finding(DOCS_MATCH_CODE, 21, 21, "b"),
        ],
        [],
    )
    assert match.matched == ["c1"]
    assert match.extra == [] and match.neutral == []


def test_anchors_do_not_widen_matching_beyond_their_lines() -> None:
    case = make_case(BASE_SHA, HEAD_SHA, defects=[anchored_defect()])
    match = match_by_lines(
        case.labeled_defects,
        [
            make_finding(DOCS_MATCH_CODE, 10, 19, "between"),
            make_finding(DOCS_MATCH_CODE, 22, 30, "after"),
        ],
        [],
    )
    assert match.matched == [] and match.missed == ["c1"] and len(match.extra) == 2


def test_an_anchor_in_another_file_matches_only_that_file() -> None:
    other = "docs/other.md"
    defect = ReplayDefect(
        defect_id="c1",
        rule_id=None,
        file_path=GUIDE,
        line_start=3,
        line_end=7,
        additional_anchors=[AnchorRange(file_path=other, line_start=3, line_end=7)],
    )
    case = make_case(BASE_SHA, HEAD_SHA, defects=[defect])
    finding = make_finding(DOCS_MATCH_CODE, 5, 5, "x").model_copy(
        update={"file_path": other}
    )
    assert match_by_lines(case.labeled_defects, [finding], []).matched == ["c1"]


def test_labels_without_extensions_serialize_as_in_v1() -> None:
    plain = ReplayDefect(defect_id="c1", file_path=GUIDE, line_start=1, line_end=1)
    assert "additional_anchors" not in plain.model_dump(mode="json")
    assert "origin" not in plain.model_dump(mode="json")
    extended = anchored_defect().model_copy(update={"origin": "human_review"})
    dumped = extended.model_dump(mode="json")
    assert (
        dumped["origin"] == "human_review"
        and dumped["additional_anchors"][0]["line_start"] == 20
    )
    assert ReplayDefect.model_validate(dumped) == extended


def test_cases_without_replaced_ids_keep_the_fingerprints_they_had() -> None:
    """Frozen versions have no replaced ids, so their dataset and label fingerprints must not move."""
    anchored = anchored_defect().model_copy(update={"origin": "human_review"})
    nit = ReplayDefect(
        defect_id="c3",
        file_path=GUIDE,
        line_start=9,
        line_end=9,
        kind="nit",
        note="wording",
    )
    plain = make_case(BASE_SHA, HEAD_SHA)
    extended = make_case(BASE_SHA, HEAD_SHA, defects=[anchored, nit])

    # Computed with the code before labels could replace one another.
    assert (dataset_fingerprint([plain]), labels_fingerprint([plain])) == (
        "2f165e34b18fc3a17743d5cd2baf06bc68dbbef5d5f9627d1ea3cda26c50c22e",
        "e80f81d51e015a652dc91b5e4a65126e83927e2fb95ae676df94b2fbc16a4b6c",
    )
    assert (dataset_fingerprint([extended]), labels_fingerprint([extended])) == (
        "881a25c5d46ff7efaabaee55694a34cc97b3c9b88d5f9a009221ab0b65b82fdf",
        "7fa7450f574dbde8d3a4a898b28bdceffb5ef7d8129f725d612324cb0226debe",
    )
    assert all("replaces" not in d.model_dump(mode="json") for d in (anchored, nit))


def test_a_replacing_label_keeps_the_link_and_its_retired_ids_out_of_the_case(
    tmp_path: Path,
) -> None:
    """A label whose meaning changed gets a new id; the case records which ids it retired and refuses to keep them."""
    new = ReplayDefect(
        defect_id="c1-v3",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=3,
        line_end=7,
        note="The recipe installs the wrong wheel.",
        replaces=["c1", "c1-v2"],
    )
    case = make_case(BASE_SHA, HEAD_SHA, defects=[new])
    cases_dir = tmp_path / "cases"
    write_cases(cases_dir, [case])

    [loaded] = load_cases(cases_dir)
    manifest = freeze_dataset(cases_dir, "v-next", datetime(2026, 12, 25))

    assert loaded == case and loaded.labeled_defects[0].replaces == ["c1", "c1-v2"]
    assert manifest["cases_sha256"] == dataset_fingerprint([case])
    # The link is part of the labels, so it shows in both fingerprints.
    unlinked = make_case(
        BASE_SHA, HEAD_SHA, defects=[new.model_copy(update={"replaces": []})]
    )
    assert labels_fingerprint([case]) != labels_fingerprint([unlinked])
    assert dataset_fingerprint([case]) != dataset_fingerprint([unlinked])
    old = new.model_copy(update={"defect_id": "c1", "replaces": []})
    with pytest.raises(ValueError, match="c1 are replaced by another label"):
        make_case(BASE_SHA, HEAD_SHA, defects=[new, old])
    with pytest.raises(ValueError, match="cannot replace itself"):
        ReplayDefect.model_validate(
            {**new.model_dump(mode="json"), "replaces": ["c1-v3"]}
        )


def test_neither_mining_nor_the_findings_worksheet_brings_a_retired_label_back() -> (
    None
):
    """A comment or finding whose label was retired for a new one used to be asked and added again under its old id."""
    finding = make_finding(DOCS_MATCH_CODE, 20, 20, "q")
    retired_comment = ReplayDefect(
        defect_id="c11",
        file_path=GUIDE,
        line_start=6,
        line_end=6,
        kind="unadjudicated",
        note="r: flag",
    )
    replacement = ReplayDefect(
        defect_id="c11-v2",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=6,
        line_end=6,
        note="The flag is renamed in the parser.",
        replaces=["c11", f"f{finding_key(finding)}"],
    )
    draft = make_case(BASE_SHA, HEAD_SHA, sample_id="pr7-r1", defects=[retired_comment])
    adjudicated = draft.model_copy(update={"labeled_defects": [replacement]})
    case = make_case(BASE_SHA, HEAD_SHA, defects=[replacement])
    row = finding_row("guide", "defect", None).model_copy(
        update={"finding_id": finding_key(finding)}
    )

    [merged] = merge_cases([adjudicated], [draft])
    asked = needs_decision(
        case, finding, match_record(finding, "false_positive", "none")
    )
    calibration = apply_findings([case], [row], "s")

    assert [d.defect_id for d in merged.labeled_defects] == ["c11-v2"]
    assert asked is False
    assert [d.defect_id for d in case.labeled_defects] == ["c11-v2"]
    assert calibration.decided == 0


def finding_row(
    sample_id: str, decision: str, duplicate_of: str | None, line: int = 20
) -> FindingRow:
    return FindingRow(
        sample_id=sample_id,
        pull_request_number=7,
        head_commit_sha=HEAD_SHA,
        finding_id="abc123",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=line,
        line_end=line,
        quote="q",
        claim="c",
        evidence_file_path=GUIDE,
        evidence_line_start=1,
        evidence_line_end=1,
        evidence_quote="e",
        impact="i",
        judge_verdict="same_defect",
        decision=decision,
        duplicate_of=duplicate_of,
    )


def test_apply_findings_duplicate_adds_an_anchor_once_and_agrees_with_same_defect() -> (
    None
):
    defect = ReplayDefect(
        defect_id="c1",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=3,
        line_end=7,
    )
    case = make_case(BASE_SHA, HEAD_SHA, defects=[defect])
    calibration = apply_findings(
        [case], [finding_row("guide", "duplicate", "c1")], "source"
    )
    apply_findings([case], [finding_row("guide", "duplicate", "c1")], "source")
    (label,) = case.labeled_defects
    assert [(a.line_start, a.line_end) for a in label.additional_anchors] == [(20, 20)]
    assert label.additional_anchors[0].source == "fabc123"
    assert calibration.agreed == 1 and calibration.judged == 1


def test_apply_findings_refuses_a_duplicate_of_a_label_in_another_revision() -> None:
    first = make_case(
        BASE_SHA,
        HEAD_SHA,
        sample_id="pr7-r1",
        defects=[
            ReplayDefect(
                defect_id="c1", rule_id=None, file_path=GUIDE, line_start=3, line_end=7
            )
        ],
    )
    second = make_case(BASE_SHA, HEAD_SHA, sample_id="pr7-r2", defects=[])
    with pytest.raises(ValueError, match="not a label of pr7-r2"):
        apply_findings(
            [first, second], [finding_row("pr7-r2", "duplicate", "c1")], "source"
        )


def test_apply_findings_refuses_a_duplicate_of_a_nit() -> None:
    nit = ReplayDefect(
        defect_id="c1", file_path=GUIDE, line_start=3, line_end=7, kind="nit"
    )
    case = make_case(BASE_SHA, HEAD_SHA, defects=[nit])
    with pytest.raises(ValueError, match="not a defect"):
        apply_findings([case], [finding_row("guide", "duplicate", "c1")], "source")


def test_apply_labels_duplicate_turns_the_comment_into_an_anchor() -> None:
    kept = ReplayDefect(
        defect_id="c1",
        rule_id=DOCS_MATCH_CODE,
        file_path=GUIDE,
        line_start=3,
        line_end=7,
    )
    repeat = ReplayDefect(
        defect_id="c2",
        file_path=GUIDE,
        line_start=20,
        line_end=21,
        kind="unadjudicated",
        source="url2",
    )
    case = make_case(BASE_SHA, HEAD_SHA, defects=[kept, repeat])
    row = LabelRow(
        sample_id="guide",
        defect_id="c2",
        file_path=GUIDE,
        line_start=20,
        line_end=21,
        comment="same",
        source="url2",
        evidence="",
        decision="duplicate",
        duplicate_of="c1",
    )
    assert apply_labels([case], [row]) == 1
    (label,) = case.labeled_defects
    assert label.defect_id == "c1"
    assert [(a.line_start, a.line_end, a.source) for a in label.additional_anchors] == [
        (20, 21, "url2")
    ]


def test_freeze_records_protocol_versions_and_the_version_it_replaces(
    tmp_path: Path,
) -> None:
    cases_dir = tmp_path / "cases"
    write_cases(cases_dir, [make_case(BASE_SHA, HEAD_SHA)])
    freeze_dataset(cases_dir, "v1", datetime(2026, 12, 19, tzinfo=timezone.utc))
    first = json.loads(manifest_path(cases_dir).read_text(encoding="utf-8"))
    manifest = freeze_dataset(
        cases_dir,
        "v1.1",
        datetime(2026, 12, 20, tzinfo=timezone.utc),
        annotation_protocol="a-1",
        scoring_protocol="s-1",
        previous_revision="abc1234",
    )
    assert (
        manifest["annotation_protocol"] == "a-1"
        and manifest["scoring_protocol"] == "s-1"
    )
    assert manifest["previous"] == {
        "version": "v1",
        "cases_sha256": first["cases_sha256"],
        "frozen_at": first["frozen_at"],
        "git_revision": "abc1234",
    }


def test_rescore_reports_cases_without_output(tmp_path: Path) -> None:
    base, head = guide_repository(tmp_path / "repo")
    case = make_case(base, head)
    output, _ = replay(tmp_path, [case], ScriptedReviewer([findings_json()]))
    extra = make_case(base, head, sample_id="new-case")
    rescore_run(
        [case, extra],
        output,
        tmp_path / "rescored",
        EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5),
    )
    coverage = json.loads(
        (tmp_path / "rescored" / "coverage.json").read_text(encoding="utf-8")
    )
    assert coverage["case_count"] == 2 and coverage["scored_case_count"] == 1
    assert coverage["without_output"] == ["new-case"]


def test_baseline_records_reviewer_commit_model_fingerprint_and_run_id(
    tmp_path: Path,
) -> None:
    base, head = guide_repository(tmp_path / "repo")
    output, _ = replay(
        tmp_path, [make_case(base, head)], ScriptedReviewer([findings_json()])
    )
    baseline = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    assert len(str(baseline["model_config_sha256"])) == 64
    assert str(baseline["run_id"]).endswith(str(baseline["model_config_sha256"])[:8])
    assert "reviewer_commit_sha" in baseline


def test_a_failed_review_records_its_cause_and_attempts() -> None:
    from scripts.docs_review.review import review_findings
    from scripts.docs_review.transport import describe_failure

    class Failing:
        def review(self, review_input: str) -> str:
            raise ReviewerError(
                "model request failed after 3 transport attempts: HTTP 503"
            )

    findings, reason, attempts = review_findings(Failing(), "input", retry_count=1)  # type: ignore[arg-type]
    assert findings == [] and attempts == 2
    assert (
        reason
        == "model request failed after 2 attempt(s): after 3 transport attempts: HTTP 503"
    )
    assert "<url>" in describe_failure(
        OSError("cannot reach https://models.example/v1/chat")
    )
    assert "models.example" not in describe_failure(
        OSError("cannot reach https://models.example/v1/chat")
    )


def test_judge_agreement_keeps_independent_decisions_apart() -> None:
    rows = [
        AgreementRow(
            finding_id="1",
            human_decision="defect",
            judge_verdict="real_defect",
            independent=True,
        ),
        AgreementRow(
            finding_id="2",
            human_decision="nit",
            judge_verdict="not_a_defect",
            independent=True,
        ),
        AgreementRow(
            finding_id="3",
            human_decision="duplicate",
            judge_verdict="real_defect",
            independent=True,
        ),
        AgreementRow(
            finding_id="4",
            human_decision="uncertain",
            judge_verdict="real_defect",
            independent=True,
        ),
        AgreementRow(
            finding_id="5",
            human_decision="reject",
            judge_verdict="real_defect",
            independent=False,
        ),
        AgreementRow(
            finding_id="6",
            human_decision="reject",
            judge_verdict="unjudged",
            judge_reason="judge request failed: HTTP 503",
            independent=True,
        ),
    ]
    result = judge_agreement(rows)
    independent = result["independent_human_judge"]
    assert isinstance(independent, dict)
    assert independent["compared"] == 3 and independent["uncertain_excluded"] == 1
    assert independent["unjudged_excluded"] == 1
    assert independent["unjudged_reasons"] == {"6": "judge request failed: HTTP 503"}
    assert independent["judge_coverage"] == pytest.approx(4 / 5)
    assert independent["agreement"] == pytest.approx(2 / 3)
    assert [d["finding_id"] for d in independent["disagreements"]] == ["3"]
    after = result["after_seeing_drafts"]
    assert (
        isinstance(after, dict) and after["compared"] == 1 and after["agreement"] == 0.0
    )


def test_export_xlsx_writes_every_sheet(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    from scripts.docs_review.export import export_workbook

    cases_dir = tmp_path / "cases"
    write_cases(cases_dir, [make_case(BASE_SHA, HEAD_SHA, defects=[anchored_defect()])])
    freeze_dataset(cases_dir, "v1.1", datetime(2026, 12, 20, tzinfo=timezone.utc))
    excluded = tmp_path / "excluded.json"
    excluded.write_text(
        json.dumps(
            [
                {
                    "sample_id": "x",
                    "pull_request_number": 1,
                    "status": "invalid",
                    "reason": "r",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert export_workbook(cases_dir, tmp_path / "out.xlsx", excluded) == 1
    book = openpyxl.load_workbook(tmp_path / "out.xlsx", read_only=True)
    assert book.sheetnames == [
        "Summary",
        "Cases",
        "Ground Truth",
        "Adjudication History",
        "Excluded",
    ]
    truth = list(book["Ground Truth"].iter_rows(values_only=True))
    assert truth[1][7] == "docs/cookbook/guide.md:20-21"


@needs_dataset
def test_reviewed_commits_do_not_contain_the_benchmark_answers() -> None:
    """The reviewer reads its commit through git; that tree must not hold labels or baselines."""
    leaked = []
    for case in load_cases(CASES_PATH):
        present = subprocess.run(
            ["git", "cat-file", "-e", case.head_commit_sha],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        if present.returncode != 0:
            continue
        listed = subprocess.run(
            [
                "git",
                "ls-tree",
                "-d",
                "--name-only",
                case.head_commit_sha,
                "scripts/docs_review/replay_cases",
                "scripts/docs_review/baselines",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if listed.stdout.strip():
            leaked.append(case.sample_id)
    assert leaked == []
