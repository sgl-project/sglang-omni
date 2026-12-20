# SPDX-License-Identifier: Apache-2.0
"""What a replay may show the reviewer: every text as it stood at the cutoff."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.mine import (
    OMITTED_TEXT_TAG,
    clean_case,
    draft_cases,
    fetch_record,
)
from scripts.docs_review.replay import ReplayCase, run_replay
from tests.unit_test.scripts.test_docs_review_replay import (
    GUIDE,
    GUIDE_TEXT,
    FakeGitHub,
    FixedClock,
    ScriptedReviewer,
    commit_all,
    findings_json,
    git_command,
    guide_repository,
    pull_record,
    review_comment,
    sample_budget,
)

THRESHOLDS = EvaluationThresholds(precision_minimum=0.5, recall_minimum=0.5)
SPLIT_DATE = datetime(2026, 11, 25, tzinfo=timezone.utc)
ANSWER = "ANSWER: the wheel lacks the yaml file"


def edits(*revisions: tuple[str, str | None]) -> dict[str, object]:
    """The GraphQL edit history of a text, given as time and full text, newest first."""
    return {
        "lastEditedAt": revisions[0][0],
        "userContentEdits": {
            "nodes": [{"editedAt": time, "diff": text} for time, text in revisions]
        },
    }


def mined_repository(root: Path) -> tuple[str, str, str]:
    """A repository with a pull request reviewed on two commits."""
    base, head = guide_repository(root)
    (root / GUIDE).write_text(GUIDE_TEXT + "\nMore.\n", encoding="utf-8")
    later_head = commit_all(root, "address review")
    git_command(root, "update-ref", "refs/remotes/origin/main", base)
    return base, head, later_head


def mine(
    root: Path, record: dict[str, object], warnings: list[str] | None = None
) -> list[ReplayCase]:
    return draft_cases(
        fetch_record(FakeGitHub(record), "o/r", 7),
        root,
        "origin",
        SPLIT_DATE,
        [],
        warn=(warnings if warnings is not None else []).append,
    )


def inputs_given_to_the_reviewer(tmp_path: Path, cases: list[ReplayCase]) -> list[str]:
    """Replay the cases and return the exact text each review received."""
    reviewer = ScriptedReviewer([findings_json()] * len(cases))
    run_replay(
        cases,
        repository=tmp_path / "repo",
        ledger_path=tmp_path / "ledgers",
        output_directory=tmp_path / "out",
        thresholds=THRESHOLDS,
        model_settings=None,
        budget=sample_budget(),
        reviewer=reviewer,
        clock=FixedClock(),
    )
    return reviewer.review_inputs


def edited_issue_comment(record: dict[str, object]) -> None:
    """The maintainer's comment of Nov 20, edited on Nov 23, after the first review on Nov 22."""
    comment = record["issue_comments"][0]  # type: ignore[index]
    comment["node_id"] = "issue-comment"
    comment["updated_at"] = "2026-11-23T08:30:00Z"
    comment["body"] = ANSWER


def test_an_issue_comment_is_shown_as_it_stood_at_the_cutoff(tmp_path: Path) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    edited_issue_comment(record)
    record["comment_histories"] = {
        "issue-comment": edits(
            ("2026-11-23T08:30:00Z", ANSWER),
            ("2026-11-21T00:00:00Z", "Please also check the port number."),
            ("2026-11-20T00:00:00Z", "Please also check."),
        )
    }

    first, second = mine(tmp_path / "repo", record)
    shown = inputs_given_to_the_reviewer(tmp_path, [first])

    assert ANSWER not in shown[0]
    assert "Please also check the port number." in shown[0]
    assert first.tags == [] and second.tags == []


@pytest.mark.parametrize(
    "history",
    [
        None,
        edits(("2026-11-23T08:30:00Z", ANSWER)),
        edits(("2026-11-23T08:30:00Z", ANSWER), ("2026-11-20T00:00:00Z", None)),
    ],
    ids=["no history", "only the later edit", "earlier text deleted"],
)
def test_a_comment_that_cannot_be_restored_is_left_out_and_flagged(
    tmp_path: Path, history: dict[str, object] | None
) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    edited_issue_comment(record)
    record["comment_histories"] = {"issue-comment": history}
    warnings: list[str] = []

    first, _ = mine(tmp_path / "repo", record, warnings)
    shown = inputs_given_to_the_reviewer(tmp_path, [first])

    assert ANSWER not in shown[0] and "maintainer commented" not in shown[0]
    assert first.tags == [OMITTED_TEXT_TAG]
    assert any(
        "pr7-r1: left out a comment by maintainer" in warning for warning in warnings
    )


def test_an_earlier_review_comment_is_shown_as_it_stood_at_the_cutoff(
    tmp_path: Path,
) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    record["review_comments"] = [
        review_comment(
            11,
            "reviewer",
            "2026-11-22T15:20:39Z",
            head,
            body=ANSWER,
            updated_at="2026-11-24T00:00:00Z",
        ),
        review_comment(16, "reviewer", "2026-11-23T08:00:00Z", later_head, line=3),
    ]
    record["comment_histories"] = {
        "review-comment-11": edits(
            ("2026-11-24T00:00:00Z", ANSWER),
            ("2026-11-22T15:20:39Z", "Where does this file come from?"),
        )
    }

    _, second = mine(tmp_path / "repo", record)
    shown = inputs_given_to_the_reviewer(tmp_path, [second])

    assert ANSWER not in shown[0]
    assert "Where does this file come from?" in shown[0]


def test_the_title_and_description_are_shown_as_they_stood_at_the_cutoff(
    tmp_path: Path,
) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    pull = record["pull"]
    assert isinstance(pull, dict)
    pull["title"] = ANSWER
    pull["timelineItems"] = {
        "nodes": [
            {
                "createdAt": "2026-11-23T09:00:00Z",
                "previousTitle": "Refactor the guide",
                "currentTitle": ANSWER,
            }
        ]
    }

    first, _ = mine(tmp_path / "repo", record)
    shown = inputs_given_to_the_reviewer(tmp_path, [first])

    assert first.title == "Refactor the guide"
    assert ANSWER not in shown[0] and "Refactor the guide" in shown[0]
    assert "Fixed everything the review asked for." not in shown[0]


def test_a_description_without_its_history_is_left_out(tmp_path: Path) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    pull = record["pull"]
    assert isinstance(pull, dict)
    pull.update(edits(("2026-11-23T09:00:00Z", ANSWER)), body=ANSWER)

    first, _ = mine(tmp_path / "repo", record)
    shown = inputs_given_to_the_reviewer(tmp_path, [first])

    assert ANSWER not in shown[0]
    assert first.tags == [OMITTED_TEXT_TAG]
    assert all(material.kind != "pull_request" for material in first.materials)


def test_a_clean_case_is_cut_off_at_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, head, _ = mined_repository(tmp_path / "repo")
    record = pull_record(head, head)
    record["review_comments"] = []
    edited_issue_comment(record)
    record["issue_comments"][0]["updated_at"] = "2026-11-24T00:00:00Z"  # type: ignore[index]
    record["comment_histories"] = {
        "issue-comment": edits(
            ("2026-11-24T00:00:00Z", ANSWER),
            ("2026-11-20T00:00:00Z", "Check the port."),
        )
    }
    (tmp_path / "repo" / ".git" / "FETCH_HEAD").write_text(
        f"{head}\n", encoding="utf-8"
    )
    monkeypatch.setattr("scripts.docs_review.mine.fetch_ref", lambda *arguments: True)

    case = clean_case(
        fetch_record(FakeGitHub(record), "o/r", 7),
        tmp_path / "repo",
        "origin",
        SPLIT_DATE,
        [],
    )

    assert case is not None
    shown = inputs_given_to_the_reviewer(tmp_path, [case])
    assert ANSWER not in shown[0] and "Check the port." in shown[0]
