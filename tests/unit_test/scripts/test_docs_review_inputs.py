# SPDX-License-Identifier: Apache-2.0
"""What a replay may show the reviewer, and which split a pull request belongs to."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.docs_review.agent import MAX_PULL_REQUEST_TEXT_CHARACTERS
from scripts.docs_review.evaluate import EvaluationThresholds
from scripts.docs_review.mine import (
    OMITTED_TEXT_TAG,
    clean_case,
    draft_cases,
    fetch_record,
    merge_cases,
    write_cases,
)
from scripts.docs_review.replay import (
    ReplayCase,
    build_request,
    freeze_dataset,
    load_cases,
    manifest_path,
    run_replay,
)
from scripts.review_docs import main
from tests.unit_test.scripts.test_docs_review_replay import (
    BASE_SHA,
    GUIDE,
    GUIDE_TEXT,
    HEAD_SHA,
    FakeGitHub,
    FixedClock,
    ScriptedReviewer,
    commit_all,
    findings_json,
    git_command,
    guide_repository,
    make_case,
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
    """Replay the cases and return the prompt of each review.

    The prompt cuts a long text short, while the checks without a model read all of it, so the answer must be absent from the whole request too.
    """
    for case in cases:
        request = build_request(
            case, tmp_path / "repo", tmp_path / "ledger.sqlite", None, None
        )
        assert ANSWER not in request.pull_request_title + request.pull_request_text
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


def test_a_later_edit_beyond_the_length_of_the_prompt_is_kept_out(
    tmp_path: Path,
) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    record = pull_record(head, later_head)
    pull = record["pull"]
    assert isinstance(pull, dict)
    long_description = "Background. " * MAX_PULL_REQUEST_TEXT_CHARACTERS
    pull.update(
        edits(("2026-11-19T04:33:01Z", long_description)), body=long_description
    )
    edited_issue_comment(record)
    record["comment_histories"] = {
        "issue-comment": edits(
            ("2026-11-23T08:30:00Z", ANSWER),
            ("2026-11-20T00:00:00Z", "Please also check the port."),
        )
    }

    first, _ = mine(tmp_path / "repo", record)
    (prompt,) = inputs_given_to_the_reviewer(tmp_path, [first])
    request = build_request(
        first, tmp_path / "repo", tmp_path / "ledger.sqlite", None, None
    )

    # The comment is past the cut, so the prompt alone could not show a leak.
    assert "maintainer commented" not in prompt
    assert "Please also check the port." in request.pull_request_text
    assert ANSWER not in request.pull_request_text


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


def pinned_case(sample_id: str, split: str, tags: list[str]) -> ReplayCase:
    return make_case(BASE_SHA, HEAD_SHA, sample_id=sample_id, defects=[]).model_copy(
        update={"split": split, "tags": tags}
    )


def test_mining_again_keeps_the_split_and_tags_of_a_pull_request(
    tmp_path: Path,
) -> None:
    _, head, later_head = mined_repository(tmp_path / "repo")
    drafts = mine(tmp_path / "repo", pull_record(head, later_head))
    drafts = [draft.model_copy(update={"split": "held_out"}) for draft in drafts]
    pinned = drafts[0].model_copy(
        update={"split": "calibration", "tags": ["dev30", OMITTED_TEXT_TAG]}
    )

    merged = merge_cases([pinned], drafts)

    assert [(case.sample_id, case.split) for case in merged] == [
        ("pr7-r1", "calibration"),
        ("pr7-r2", "calibration"),
    ]
    # The text that was missing has been restored, so only that tag goes.
    assert merged[0].tags == ["dev30"]


def test_a_new_revision_takes_the_split_of_a_differently_named_case() -> None:
    merged = merge_cases(
        [pinned_case("wheel-config", "calibration", ["dev30"])],
        [pinned_case("pr7-r1", "held_out", [])],
    )

    assert {case.split for case in merged} == {"calibration"}


def test_a_pull_request_in_both_splits_is_refused_everywhere(tmp_path: Path) -> None:
    cases = [
        pinned_case("pr7-r1", "calibration", ["dev30"]),
        pinned_case("pr7-r2", "held_out", []),
    ]
    directory = tmp_path / "cases"
    write_cases(directory, cases)
    before = (directory / "pr7.json").read_bytes()

    with pytest.raises(ValueError, match="both splits: #7"):
        load_cases(directory)
    with pytest.raises(ValueError, match="both splits: #7"):
        freeze_dataset(directory, "v1", SPLIT_DATE)
    with pytest.raises(ValueError, match="both splits: #7"):
        merge_cases(cases, [])
    assert not manifest_path(directory).exists()
    assert (directory / "pr7.json").read_bytes() == before

    # The split command is the way out, so it can still read them.
    assert main(["split", "--cases", str(directory), "--calibration", "7"]) == 0
    assert {case.split for case in load_cases(directory)} == {"calibration"}


def test_a_frozen_version_name_is_not_reused_for_other_cases(tmp_path: Path) -> None:
    directory = tmp_path / "cases"
    write_cases(directory, [pinned_case("pr7-r1", "calibration", [])])
    freeze_dataset(directory, "v1", SPLIT_DATE)
    frozen = manifest_path(directory).read_bytes()
    freeze_dataset(directory, "v1", SPLIT_DATE)
    write_cases(directory, [pinned_case("pr7-r1", "held_out", [])])

    with pytest.raises(ValueError, match="already frozen with other cases"):
        freeze_dataset(directory, "v1", SPLIT_DATE)
    assert manifest_path(directory).read_bytes() == frozen
