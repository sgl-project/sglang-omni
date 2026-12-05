# SPDX-License-Identifier: Apache-2.0
"""Per-commit CI approval, slash-command matching, and dual-event workflow checks."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.error
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / ".github/scripts"
SLASH_HANDLER_PATH = REPO_ROOT / "scripts/ci/utils/slash_command_handler.py"
HEAD_SHA = "1" * 40
OTHER_SHA = "2" * 40
EARLY_TIME = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
COMMENT_TIME = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)
FORK_REPO = SimpleNamespace(id=999, full_name="external-user/sglang-omni")
ENTRY_WORKFLOWS = (
    ".github/workflows/omni-ci.yaml",
    ".github/workflows/omni-cpu-ci.yaml",
    ".github/workflows/omni-xpu-ci.yaml",
    ".github/workflows/mac-metal-ci.yaml",
)
REUSABLE_WORKFLOWS = (
    ".github/workflows/test.yaml",
    ".github/workflows/test-asr-ci.yaml",
    ".github/workflows/test-tts-ci.yaml",
    ".github/workflows/test-duplex-ci.yaml",
    ".github/workflows/test-mps-ci.yaml",
    ".github/workflows/test-qwen3-omni-ci.yaml",
)


class FakeGithubException(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


@dataclass
class FakeWorkflowRun:
    id: int
    workflow_id: int = 1
    pull_number: int = 42
    event: str = "pull_request_target"
    conclusion: str = "failure"
    created_at: datetime = EARLY_TIME
    workflow_name: str = "Omni CI"
    path: str = ".github/workflows/omni-ci.yaml@refs/heads/main"
    display_title: str | None = None
    pull_requests: list[SimpleNamespace] = field(default_factory=list)
    skipped_for_approval: bool = True
    status: str = "completed"
    head_branch: str = "shared-branch"
    head_repository: SimpleNamespace = field(default_factory=lambda: FORK_REPO)
    full_reruns: int = 0
    failed_reruns: int = 0

    def __post_init__(self) -> None:
        self.name = f"{self.workflow_name} (PR #{self.pull_number} @ {HEAD_SHA})"
        if self.display_title is None:
            self.display_title = self.name
        else:
            pass
        self.html_url = (
            f"https://github.com/sgl-project/sglang-omni/actions/runs/{self.id}"
        )

    def jobs(self) -> list[SimpleNamespace]:
        if self.skipped_for_approval:
            step = SimpleNamespace(name="Skip unapproved PR", conclusion="failure")
            return [SimpleNamespace(steps=[step])]
        else:
            return []

    def rerun(self) -> bool:
        self.full_reruns += 1
        return True

    def rerun_failed_jobs(self) -> bool:
        self.failed_reruns += 1
        return True


class FakeRepository:
    def __init__(
        self,
        permissions: dict[str, str],
        runs: list[FakeWorkflowRun],
        commit_statuses: dict[str, list[dict[str, object]]] | None = None,
        live_pull_request: SimpleNamespace | None = None,
    ) -> None:
        self.full_name = "sgl-project/sglang-omni"
        self.permissions = permissions
        self.runs = runs
        self.statuses: dict[str, list[dict[str, object]]] = {
            sha: [dict(item) for item in items]
            for sha, items in (commit_statuses or {}).items()
        }
        self.live_pull_request = live_pull_request

    def get_collaborator_permission(self, user_login: str) -> str:
        if user_login not in self.permissions:
            raise FakeGithubException(404)
        else:
            return self.permissions[user_login]

    def get_pull(self, pull_number: int) -> SimpleNamespace:
        source = self.live_pull_request
        if source is None:
            raise AssertionError(
                f"FakeRepository.get_pull({pull_number}) requires live_pull_request"
            )
        else:
            pass
        return SimpleNamespace(
            number=source.number,
            state=source.state,
            head=SimpleNamespace(sha=source.head.sha, ref=source.head.ref),
            labels=[SimpleNamespace(name=name) for name in source.labels],
            get_issue_events=source.get_issue_events,
        )

    def get_workflow_runs(self, head_sha: str) -> list[FakeWorkflowRun]:
        return list(self.runs) if head_sha == HEAD_SHA else []

    def get_commit(self, commit_sha: str) -> SimpleNamespace:
        recorded = self.statuses.setdefault(commit_sha, [])

        def list_statuses() -> list[SimpleNamespace]:
            result: list[SimpleNamespace] = []
            for item in recorded:
                if "creator" in item:
                    raw_creator = item["creator"]
                    creator_login = (
                        raw_creator.get("login")
                        if isinstance(raw_creator, dict)
                        else raw_creator
                    )
                else:
                    creator_login = "github-actions[bot]"
                result.append(
                    SimpleNamespace(
                        context=item.get("context"),
                        state=item.get("state"),
                        creator=(
                            SimpleNamespace(login=creator_login)
                            if isinstance(creator_login, str)
                            else None
                        ),
                    )
                )
            return result

        def create_status(state: str, context: str, description: str) -> None:
            recorded.insert(
                0,
                {"state": state, "context": context, "description": description},
            )

        return SimpleNamespace(
            create_status=create_status,
            get_statuses=list_statuses,
        )


def load_module(module_name: str, file_path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location(module_name, file_path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    return module


def load_workflow(relative_path: str) -> dict[str, object]:
    return yaml.safe_load((REPO_ROOT / relative_path).read_text(encoding="utf-8"))


def parse_key_value_file(path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
    )


def make_status(
    state: str,
    creator: str = "github-actions[bot]",
    context: str = "ci/run-ci-approved",
) -> dict[str, object]:
    return {
        "context": context,
        "state": state,
        "creator": {"login": creator},
    }


def make_label_event(
    event_type: str,
    actor: str,
    label_name: str = "ci-approved",
) -> dict[str, object]:
    return {
        "event": event_type,
        "label": {"name": label_name},
        "actor": {"login": actor},
    }


def write_pull_request_event(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    head_repo: str | None = "sgl-project/sglang-omni",
    pull_number: int = 11,
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_SHA", HEAD_SHA)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "sgl-project/sglang-omni")
    if head_repo is not None:
        event_path = directory / "event.json"
        head = {"sha": HEAD_SHA, "repo": {"full_name": head_repo}}
        payload = {
            "pull_request": {
                "number": pull_number,
                "head": head,
                "base": {"ref": "main"},
                "user": {"login": "maintainer"},
            }
        }
        event_path.write_text(json.dumps(payload), encoding="utf-8")
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    else:
        pass


def make_pull_request(
    pull_number: int = 42,
    force_push_time: datetime | None = None,
    initial_labels: tuple[str, ...] = ("run-unit-test-ci-only",),
    label_events: list[SimpleNamespace] | None = None,
    head_sha: str = HEAD_SHA,
    state: str = "open",
) -> tuple[SimpleNamespace, SimpleNamespace]:
    comments: list[str] = []
    reactions: list[str] = []
    labels: list[str] = list(initial_labels)
    removed_labels: list[str] = []
    added_labels: list[str] = []
    events: list[SimpleNamespace] = list(label_events or [])
    if force_push_time is not None:
        events.append(
            SimpleNamespace(event="head_ref_force_pushed", created_at=force_push_time)
        )
    else:
        pass

    def add_labels(*names: str) -> None:
        for name in names:
            added_labels.append(name)
            if name not in labels:
                labels.append(name)
            else:
                pass

    def remove_label(name: str) -> None:
        removed_labels.append(name)
        if name in labels:
            labels.remove(name)
        else:
            raise FakeGithubException(404)

    pull_request = SimpleNamespace(
        number=pull_number,
        state=state,
        user=SimpleNamespace(login="external-author"),
        head=SimpleNamespace(sha=head_sha, ref="shared-branch", repo=FORK_REPO),
        comments=comments,
        labels=labels,
        added_labels=added_labels,
        removed_labels=removed_labels,
        get_labels=lambda: [SimpleNamespace(name=name) for name in labels],
        add_to_labels=add_labels,
        remove_from_labels=remove_label,
        create_issue_comment=comments.append,
        get_issue_events=lambda: list(events),
    )
    comment = SimpleNamespace(
        created_at=COMMENT_TIME, reactions=reactions, create_reaction=reactions.append
    )
    return pull_request, comment


def assert_verified_checkout(
    steps: list[dict[str, object]],
    step_index: int,
    sentinel: str,
    context: tuple[str, str],
) -> None:
    step_with = steps[step_index].get("with", {})
    assert isinstance(step_with, dict) and sentinel in str(
        step_with.get("ref", "")
    ), context
    assert step_index + 1 < len(steps), context
    verify = steps[step_index + 1]
    assert verify.get("name") == "Verify checked-out commit SHA", context
    assert "rev-parse HEAD" in str(verify.get("run", "")), context


@pytest.fixture
def approval_module() -> ModuleType:
    return load_module("pr_ci_approval", SCRIPTS_DIR / "pr_ci_approval.py")


@pytest.fixture
def gate_module() -> ModuleType:
    return load_module("pr_ci_gate", SCRIPTS_DIR / "pr_ci_gate.py")


@pytest.fixture
def slash_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    load_module("pr_ci_approval", SCRIPTS_DIR / "pr_ci_approval.py")
    load_module("resolve_ci_labels", SCRIPTS_DIR / "resolve_ci_labels.py")
    if "github" not in sys.modules:
        fake_github = ModuleType("github")
        fake_github.Auth = SimpleNamespace(Token=lambda token: token)  # type: ignore[attr-defined]
        fake_github.Github = object  # type: ignore[attr-defined]
        fake_github.GithubException = FakeGithubException  # type: ignore[attr-defined]
        for submodule in ("Repository", "PullRequest", "IssueComment", "WorkflowRun"):
            setattr(fake_github, submodule, SimpleNamespace(**{submodule: object}))
        monkeypatch.setitem(sys.modules, "github", fake_github)
    else:
        pass
    return load_module("slash_command_handler", SLASH_HANDLER_PATH)


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ([make_status("success", "external-user")], False),
        ([make_status("success")], True),
        ([make_status("failure"), make_status("success")], False),
    ],
    ids=["non_bot_rejected", "bot_success", "latest_failure_overrides_older_success"],
)
def test_has_valid_approval_status_uses_latest_bot_status_only(
    approval_module: ModuleType, statuses: list[dict[str, object]], expected: bool
) -> None:
    actual = approval_module.has_valid_approval_status(statuses)

    assert actual is expected


@pytest.mark.parametrize(
    ("raw_mode", "expected_mode"),
    [
        ("pr", "pr"),
        (" PR ", "pr"),
        ("commit", "commit"),
        ("", "commit"),
        (None, "commit"),
        ("dual", "commit"),
        ("per_pr", "commit"),
    ],
    ids=[
        "pr",
        "pr_trimmed",
        "commit",
        "empty_fails_closed",
        "none_fails_closed",
        "unknown_dual_fails_closed",
        "typo_fails_closed",
    ],
)
def test_parse_approval_mode_fails_closed_to_commit(
    approval_module: ModuleType, raw_mode: str | None, expected_mode: str
) -> None:
    actual_mode = approval_module.parse_approval_mode(raw_mode)

    assert actual_mode == expected_mode


@pytest.mark.parametrize(
    ("raw_logins", "statuses", "expected"),
    [
        ("", [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")], False),
        (
            "sec-agent[bot]",
            [make_status("success", "other-user", "sec-bot/ci-agent")],
            False,
        ),
        (
            "Sec-Agent[bot], backup-bot[bot]",
            [
                make_status("failure", "other-user", "sec-bot/ci-agent"),
                make_status("success", "sec-agent[bot]", "sec-bot/ci-agent"),
            ],
            True,
        ),
        (
            "sec-agent[bot]",
            [
                make_status("failure", "sec-agent[bot]", "Sec-Bot/CI-Agent"),
                make_status("success", "sec-agent[bot]", "sec-bot/ci-agent"),
            ],
            False,
        ),
    ],
    ids=[
        "empty_allowlist_rejected",
        "untrusted_creator_rejected",
        "untrusted_failure_ignored_allowlisted_success_passes",
        "mixed_case_allowlisted_failure_overrides_older_success",
    ],
)
def test_has_valid_secbot_status_enforces_allowlist_and_newest_state(
    approval_module: ModuleType,
    raw_logins: str,
    statuses: list[dict[str, object]],
    expected: bool,
) -> None:
    allowed = approval_module.parse_allowed_logins(raw_logins)

    actual = approval_module.has_valid_secbot_status(statuses, allowed)

    assert actual is expected


@pytest.mark.parametrize(
    ("events", "expected_actor"),
    [
        ([], None),
        ([make_label_event("labeled", "maintainer")], "maintainer"),
        (
            [
                make_label_event("labeled", "maintainer"),
                make_label_event("unlabeled", "maintainer"),
            ],
            None,
        ),
        (
            [
                make_label_event("labeled", "maintainer"),
                make_label_event("unlabeled", "maintainer"),
                make_label_event("labeled", "triage-user"),
            ],
            "triage-user",
        ),
    ],
    ids=["absent", "labeled", "removed_last", "relabeled_by_triage"],
)
def test_find_latest_label_actor_tracks_removal_and_relabeling(
    approval_module: ModuleType,
    events: list[dict[str, object]],
    expected_actor: str | None,
) -> None:
    actor = approval_module.find_latest_label_actor(events, "ci-approved")

    assert actor == expected_actor


@pytest.mark.parametrize(
    (
        "mode",
        "secbot_logins",
        "is_open",
        "live_labels",
        "live_head_sha",
        "events",
        "statuses",
        "expected_approved",
    ),
    [
        (
            "pr",
            "",
            True,
            frozenset({"run-minicpm-o-4.5"}),
            HEAD_SHA,
            [],
            [],
            "false",
        ),
        (
            "pr",
            "",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [],
            "true",
        ),
        (
            "pr",
            "",
            False,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [],
            "false",
        ),
        (
            "pr",
            "",
            True,
            frozenset({"ci-approved"}),
            OTHER_SHA,
            [make_label_event("labeled", "maintainer")],
            [],
            "false",
        ),
        (
            "pr",
            "",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "github-actions[bot]")],
            [],
            "true",
        ),
        (
            "pr",
            "",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "triage-user")],
            [],
            "false",
        ),
        (
            "commit",
            "sec-agent[bot]",
            True,
            frozenset({"run-minicpm-o-4.5"}),
            HEAD_SHA,
            [],
            [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            "false",
        ),
        (
            "commit",
            "sec-agent[bot]",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [],
            "false",
        ),
        (
            "commit",
            "sec-agent[bot]",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "triage-user")],
            [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            "false",
        ),
        (
            "commit",
            "sec-agent[bot]",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            "true",
        ),
        (
            "commit",
            "sec-agent[bot]",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [
                make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent"),
                make_status("success", "github-actions[bot]", "ci/run-ci-approved"),
            ],
            "true",
        ),
        (
            "commit",
            "",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            "false",
        ),
        (
            "commit",
            "",
            True,
            frozenset({"ci-approved"}),
            HEAD_SHA,
            [make_label_event("labeled", "maintainer")],
            [make_status("success", "github-actions[bot]", "ci/run-ci-approved")],
            "true",
        ),
    ],
    ids=[
        "pr_run_label_alone_rejected",
        "pr_authorized_label_approved",
        "pr_closed_pr_with_label_rejected",
        "pr_stale_sha_cannot_borrow_newer_label",
        "pr_bot_slash_label_approved",
        "pr_triage_label_rejected",
        "commit_bot_alone_without_human_label_rejected",
        "commit_human_label_without_bot_status_rejected",
        "commit_triage_label_with_bot_status_rejected",
        "commit_human_label_and_bot_status_approved",
        "commit_human_override_beats_bot_failure",
        "commit_empty_bot_allowlist_ignores_bot_status",
        "commit_human_status_approved",
    ],
)
def test_run_check_approval_enforces_pr_and_commit_modes(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    secbot_logins: str,
    is_open: bool,
    live_labels: frozenset[str],
    live_head_sha: str,
    events: list[dict[str, object]],
    statuses: list[dict[str, object]],
    expected_approved: str,
) -> None:
    write_pull_request_event(
        tmp_path, monkeypatch, "pull_request_target", "external-user/sglang-omni"
    )
    monkeypatch.setenv("CI_APPROVAL_MODE", mode)
    monkeypatch.setenv("SECBOT_AGENT_LOGINS", secbot_logins)
    monkeypatch.setenv("SECBOT_WAIT_TIMEOUT_SECONDS", "0")
    permissions = {"maintainer": "write", "triage-user": "triage"}
    monkeypatch.setattr(approval_module, "fetch_permissions_entry", lambda *args: None)
    monkeypatch.setattr(
        approval_module,
        "fetch_collaborator_permission",
        lambda token, repository, username: permissions.get(username),
    )
    monkeypatch.setattr(
        approval_module, "fetch_commit_statuses", lambda *args: statuses
    )
    monkeypatch.setattr(
        approval_module,
        "fetch_pull_request_state",
        lambda *args: approval_module.LivePullRequestState(
            is_open=is_open, labels=live_labels, head_sha=live_head_sha
        ),
    )
    monkeypatch.setattr(approval_module, "fetch_issue_events", lambda *args: events)
    output_path = tmp_path / "github_output"

    exit_code = approval_module.run_check_approval(output_path)

    assert exit_code == 0
    assert parse_key_value_file(output_path) == {
        "approved": expected_approved,
        "head_sha": HEAD_SHA,
        "approval_mode": mode,
    }


@pytest.mark.parametrize(
    (
        "live_labels",
        "secbot_logins",
        "status_sequence",
        "post_poll_state",
        "expected_approved",
        "expected_sleeps",
    ),
    [
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            ],
            (True, frozenset({"ci-approved"}), HEAD_SHA),
            "true",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            ],
            (False, frozenset({"ci-approved"}), HEAD_SHA),
            "false",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            ],
            (True, frozenset(), HEAD_SHA),
            "false",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            ],
            (True, frozenset({"ci-approved"}), OTHER_SHA),
            "false",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent")],
            ],
            (True, frozenset({"ci-approved"}), HEAD_SHA),
            "false",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [
                [make_status("pending", "sec-agent[bot]", "sec-bot/ci-agent")],
                [make_status("success", "github-actions[bot]", "ci/run-ci-approved")],
            ],
            (True, frozenset({"ci-approved"}), HEAD_SHA),
            "true",
            [10.0],
        ),
        (
            frozenset({"ci-approved"}),
            "sec-agent[bot]",
            [[], [], [], []],
            (True, frozenset({"ci-approved"}), HEAD_SHA),
            "false",
            [10.0, 10.0, 5.0],
        ),
        (
            frozenset({"run-unit-test-ci-only"}),
            "sec-agent[bot]",
            [[]],
            (True, frozenset({"run-unit-test-ci-only"}), HEAD_SHA),
            "false",
            [],
        ),
        (
            frozenset({"ci-approved"}),
            "",
            [[]],
            (True, frozenset({"ci-approved"}), HEAD_SHA),
            "false",
            [],
        ),
    ],
    ids=[
        "pending_to_success_approved",
        "pr_closed_during_wait_rejected",
        "label_revoked_during_wait_rejected",
        "head_moved_during_wait_rejected",
        "pending_to_failure_exits_early",
        "human_override_during_wait_approved",
        "timeout_rejected",
        "missing_ci_approved_skips_poll",
        "empty_bot_allowlist_skips_poll",
    ],
)
def test_run_check_approval_polls_secbot_until_resolution_or_timeout(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_labels: frozenset[str],
    secbot_logins: str,
    status_sequence: list[list[dict[str, object]]],
    post_poll_state: tuple[bool, frozenset[str], str],
    expected_approved: str,
    expected_sleeps: list[float],
) -> None:
    write_pull_request_event(
        tmp_path, monkeypatch, "pull_request_target", "external-user/sglang-omni"
    )
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    monkeypatch.setenv("SECBOT_AGENT_LOGINS", secbot_logins)
    monkeypatch.setenv("SECBOT_WAIT_TIMEOUT_SECONDS", "25")
    monkeypatch.setenv("SECBOT_POLL_INTERVAL_SECONDS", "10")
    permissions = {"maintainer": "write"}
    monkeypatch.setattr(approval_module, "fetch_permissions_entry", lambda *args: None)
    monkeypatch.setattr(
        approval_module,
        "fetch_collaborator_permission",
        lambda token, repository, username: permissions.get(username),
    )
    state_calls = [0]

    def fake_pull_request_state(*args: object) -> object:
        call_index = state_calls[0]
        state_calls[0] += 1
        if call_index == 0:
            return approval_module.LivePullRequestState(
                is_open=True, labels=live_labels, head_sha=HEAD_SHA
            )
        else:
            post_open, post_labels, post_sha = post_poll_state
            return approval_module.LivePullRequestState(
                is_open=post_open, labels=post_labels, head_sha=post_sha
            )

    monkeypatch.setattr(
        approval_module, "fetch_pull_request_state", fake_pull_request_state
    )
    monkeypatch.setattr(
        approval_module,
        "fetch_issue_events",
        lambda *args: [make_label_event("labeled", "maintainer")],
    )
    status_index = [0]

    def fake_commit_statuses(*args: object) -> list[dict[str, object]]:
        current = status_index[0]
        status_index[0] += 1
        return status_sequence[min(current, len(status_sequence) - 1)]

    monkeypatch.setattr(approval_module, "fetch_commit_statuses", fake_commit_statuses)

    clock = [0.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(approval_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(approval_module.time, "sleep", fake_sleep)
    output_path = tmp_path / "github_output"

    exit_code = approval_module.run_check_approval(output_path)

    assert exit_code == 0
    assert sleeps == expected_sleeps
    assert parse_key_value_file(output_path) == {
        "approved": expected_approved,
        "head_sha": HEAD_SHA,
        "approval_mode": "commit",
    }


def test_has_authorized_approval_label_paginates_issue_events_across_pages(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    page_one = [make_label_event("labeled", "maintainer")] + [
        {"event": "commented", "actor": {"login": "reviewer"}} for _ in range(99)
    ]
    page_two = [
        make_label_event("unlabeled", "maintainer"),
        make_label_event("labeled", "triage-user"),
    ]

    def fake_github_api_json(
        token: str,
        repository: str,
        path: str,
        query: dict[str, str] | None = None,
    ) -> object:
        if path == "/pulls/42":
            return {
                "state": "open",
                "labels": [{"name": "ci-approved"}],
                "head": {"sha": HEAD_SHA},
            }
        elif path == "/issues/42/events":
            page = (query or {}).get("page")
            return page_one if page == "1" else page_two
        elif path == "/collaborators/triage-user/permission":
            return {"permission": "triage"}
        elif path == "/contents/.github/CI_PERMISSIONS.json":
            assert query is None
            return {
                "encoding": "base64",
                "content": base64.b64encode(b"{}").decode("ascii"),
            }
        else:
            raise AssertionError(f"Unexpected API path {path}")

    monkeypatch.setattr(approval_module, "github_api_json", fake_github_api_json)

    approved = approval_module.has_authorized_approval_label(
        "token", "sgl-project/sglang-omni", 42, HEAD_SHA
    )

    assert approved is False


def test_has_authorized_approval_label_rejects_closed_pull_request(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_github_api_json(
        token: str,
        repository: str,
        path: str,
        query: dict[str, str] | None = None,
    ) -> object:
        if path == "/pulls/42":
            return {
                "state": "closed",
                "labels": [{"name": "ci-approved"}],
                "head": {"sha": HEAD_SHA},
            }
        else:
            raise AssertionError(f"Closed PR must not query {path}")

    monkeypatch.setattr(approval_module, "github_api_json", fake_github_api_json)

    approved = approval_module.has_authorized_approval_label(
        "token", "sgl-project/sglang-omni", 42, HEAD_SHA
    )

    assert approved is False


@pytest.mark.parametrize(
    ("contents_payload", "expected"),
    [
        ({}, False),
        ({"triage-user": {"can_tag_run_ci_label": True}}, True),
        (None, False),
    ],
    ids=[
        "revoked_on_default_branch",
        "granted_on_default_branch",
        "missing_404_fails_closed",
    ],
)
def test_check_login_can_approve_reads_live_default_branch_permissions_file(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contents_payload: dict[str, object] | None,
    expected: bool,
) -> None:
    stale_dir = tmp_path / ".github"
    stale_dir.mkdir(parents=True)
    (stale_dir / "CI_PERMISSIONS.json").write_text(
        json.dumps({"triage-user": {"can_tag_run_ci_label": True}}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    def fake_github_api_json(
        token: str,
        repository: str,
        path: str,
        query: dict[str, str] | None = None,
    ) -> object:
        if path == "/collaborators/triage-user/permission":
            return {"permission": "triage"}
        elif path == "/contents/.github/CI_PERMISSIONS.json":
            assert query is None
            if contents_payload is None:
                raise urllib.error.HTTPError(
                    url=path,
                    code=404,
                    msg="Not Found",
                    hdrs=None,
                    fp=None,
                )
            else:
                encoded = base64.b64encode(
                    json.dumps(contents_payload).encode("utf-8")
                ).decode("ascii")
                return {"encoding": "base64", "content": encoded}
        else:
            raise AssertionError(f"Unexpected API path {path}")

    monkeypatch.setattr(approval_module, "github_api_json", fake_github_api_json)

    assert (
        approval_module.check_login_can_approve(
            "token", "sgl-project/sglang-omni", "triage-user"
        )
        is expected
    )


@pytest.mark.parametrize(
    ("event_name", "head_repo", "statuses", "expected_approved"),
    [
        ("workflow_dispatch", None, [], "true"),
        ("push", None, [], "false"),
        ("pull_request", "sgl-project/sglang-omni", [], "false"),
        ("pull_request_target", "sgl-project/sglang-omni", [], "true"),
        ("pull_request_target", "maintainer/sglang-omni", [], "false"),
        (
            "pull_request_target",
            "maintainer/sglang-omni",
            [make_status("success")],
            "true",
        ),
    ],
    ids=[
        "dispatch",
        "unexpected_push",
        "legacy_pull_request",
        "same_repo",
        "unapproved_fork",
        "approved_fork",
    ],
)
def test_run_check_approval_enforces_event_source_and_bot_status(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    head_repo: str | None,
    statuses: list[dict[str, object]],
    expected_approved: str,
) -> None:
    write_pull_request_event(tmp_path, monkeypatch, event_name, head_repo)
    monkeypatch.delenv("CI_APPROVAL_MODE", raising=False)
    monkeypatch.delenv("SECBOT_AGENT_LOGINS", raising=False)
    monkeypatch.setattr(approval_module, "fetch_permissions_entry", lambda *args: None)
    monkeypatch.setattr(
        approval_module, "fetch_collaborator_permission", lambda *args: "write"
    )
    monkeypatch.setattr(
        approval_module, "fetch_commit_statuses", lambda *args: statuses
    )
    output_path = tmp_path / "github_output"

    exit_code = approval_module.run_check_approval(output_path)

    assert exit_code == 0
    expected_output = {"approved": expected_approved, "head_sha": HEAD_SHA}
    if event_name == "pull_request_target":
        expected_output["approval_mode"] = "commit"
    else:
        pass
    assert parse_key_value_file(output_path) == expected_output


def test_pr_ci_gate_executes_for_pull_request_target(
    gate_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_pull_request_event(
        tmp_path, monkeypatch, "pull_request_target", pull_number=7
    )
    seen_paths: list[str] = []

    def fake_github_json(
        token: str, repository: str, path: str, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        seen_paths.append(path)
        if path == "/pulls/7":
            return {"mergeable": True, "mergeable_state": "clean"}
        else:
            lint_run = {
                "name": "lint",
                "status": "completed",
                "conclusion": "success",
                "started_at": "2026-12-01T10:00:00Z",
            }
            return {"check_runs": [lint_run]}

    monkeypatch.setattr(sys, "argv", ["pr_ci_gate.py"])
    monkeypatch.setattr(gate_module, "_github_json", fake_github_json)

    exit_code = gate_module.main()

    assert exit_code == 0
    assert seen_paths == ["/pulls/7", f"/commits/{HEAD_SHA}/check-runs"]


@pytest.mark.parametrize(
    ("actor", "action", "run_time", "force_push", "sha", "expected"),
    [
        ("maintainer", "edited", EARLY_TIME, None, None, (False, False)),
        ("other-actor", "created", EARLY_TIME, None, None, (False, False)),
        ("maintainer", "created", COMMENT_TIME, None, None, (False, False)),
        ("maintainer", "created", EARLY_TIME, COMMENT_TIME, None, (False, False)),
        ("maintainer", "created", COMMENT_TIME, None, OTHER_SHA[:10], (False, False)),
        ("maintainer", "created", COMMENT_TIME, None, HEAD_SHA[:10], (True, True)),
    ],
    ids=[
        "edited",
        "actor_mismatch",
        "same_sec_run",
        "same_sec_force_push",
        "wrong_sha",
        "good_sha",
    ],
)
def test_approve_pull_request_head_enforces_provenance_timing_and_explicit_sha(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    actor: str,
    action: str,
    run_time: datetime,
    force_push: datetime | None,
    sha: str | None,
    expected: tuple[bool, bool],
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    pull_request, comment = make_pull_request(force_push_time=force_push)
    repository = FakeRepository(
        {"maintainer": "write"}, [FakeWorkflowRun(10, created_at=run_time)]
    )

    result = slash_module.approve_pull_request_head(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login=actor,
        comment_action=action,
        user_permissions=None,
        expected_sha=sha,
    )

    assert result == expected
    assert "ci-approved" not in pull_request.labels
    if expected[0]:
        assert repository.statuses[HEAD_SHA] == [
            {
                "state": "success",
                "context": "ci/run-ci-approved",
                "description": "CI approved by maintainer",
            }
        ]
    else:
        assert repository.statuses == {}


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], (None, False)),
        ([HEAD_SHA[:10]], (HEAD_SHA[:10], False)),
        ([HEAD_SHA[:10], "--force"], (HEAD_SHA[:10], True)),
        (["--force", HEAD_SHA[:10]], (HEAD_SHA[:10], True)),
    ],
    ids=["empty", "sha_only", "sha_then_force", "force_then_sha"],
)
def test_parse_approve_ci_arguments_valid_forms(
    slash_module: ModuleType,
    arguments: list[str],
    expected: tuple[str | None, bool],
) -> None:
    assert slash_module.parse_approve_ci_arguments(arguments) == expected


@pytest.mark.parametrize(
    "arguments",
    [
        ["--force"],
        ["--unknown"],
        [HEAD_SHA[:10], "--force", "--force"],
        [HEAD_SHA[:10], OTHER_SHA[:10]],
    ],
    ids=["force_without_sha", "unknown_flag", "duplicate_force", "multiple_shas"],
)
def test_parse_approve_ci_arguments_rejects_invalid_forms(
    slash_module: ModuleType, arguments: list[str]
) -> None:
    with pytest.raises(ValueError):
        slash_module.parse_approve_ci_arguments(arguments)


@pytest.mark.parametrize(
    (
        "secbot_logins",
        "initial_statuses",
        "expected_sha",
        "force",
        "expected_result",
        "expected_description",
    ),
    [
        (
            "sec-agent[bot]",
            [make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent")],
            None,
            False,
            (False, False),
            None,
        ),
        (
            "sec-agent[bot]",
            [make_status("error", "sec-agent[bot]", "sec-bot/ci-agent")],
            HEAD_SHA[:10],
            False,
            (False, False),
            None,
        ),
        (
            "sec-agent[bot]",
            [make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent")],
            HEAD_SHA[:10],
            True,
            (True, True),
            "CI approved by maintainer (override)",
        ),
        (
            "sec-agent[bot]",
            [
                make_status("success", "github-actions[bot]", "ci/run-ci-approved"),
                make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent"),
            ],
            None,
            False,
            (True, True),
            "CI approved by maintainer",
        ),
        (
            "sec-agent[bot]",
            [make_status("failure", "other-bot[bot]", "sec-bot/ci-agent")],
            None,
            False,
            (True, True),
            "CI approved by maintainer",
        ),
    ],
    ids=[
        "failure_blocks_plain_approve_and_tag_rerun",
        "error_blocks_sha_without_force",
        "explicit_sha_force_overrides_failure",
        "existing_human_override_allows_subsequent_tag_rerun",
        "untrusted_bot_failure_ignored",
    ],
)
def test_approve_pull_request_head_guards_secbot_failures_until_forced(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    secbot_logins: str,
    initial_statuses: list[dict[str, object]],
    expected_sha: str | None,
    force: bool,
    expected_result: tuple[bool, bool],
    expected_description: str | None,
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    monkeypatch.setenv("SECBOT_AGENT_LOGINS", secbot_logins)
    pull_request, comment = make_pull_request(initial_labels=("run-unit-test-ci-only",))
    repository = FakeRepository(
        {"maintainer": "write"},
        [FakeWorkflowRun(10, created_at=EARLY_TIME)],
        commit_statuses={HEAD_SHA: initial_statuses},
    )

    result = slash_module.approve_pull_request_head(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action="created",
        user_permissions=None,
        expected_sha=expected_sha,
        force=force,
    )

    assert result == expected_result
    assert "ci-approved" not in pull_request.labels
    if expected_description is not None:
        assert repository.statuses[HEAD_SHA][0]["description"] == expected_description
    else:
        assert comment.reactions == ["confused"]
        assert "--force" in pull_request.comments[-1]


def test_handle_approve_ci_matches_strict_pr_number_and_prefers_surviving_run(
    slash_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    pull_request, comment = make_pull_request(pull_number=42)
    runs = [
        FakeWorkflowRun(101, workflow_id=1, pull_number=42),
        FakeWorkflowRun(
            199,
            workflow_id=1,
            pull_number=42,
            conclusion="cancelled",
            skipped_for_approval=False,
        ),
        FakeWorkflowRun(102, workflow_id=2, pull_number=99),
        FakeWorkflowRun(
            103,
            workflow_id=3,
            pull_number=99,
            workflow_name="CPU CI",
            path=".github/workflows/omni-cpu-ci.yaml",
            display_title="",
            pull_requests=[SimpleNamespace(number=99)],
        ),
    ]
    repository = FakeRepository({"maintainer": "write"}, runs)

    approved = slash_module.handle_approve_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action="created",
        user_permissions=None,
    )

    assert approved is True
    assert [run.full_reruns for run in runs] == [1, 0, 0, 0]
    assert comment.reactions == ["+1"]


@pytest.mark.parametrize(
    ("full_rerun_workflows", "only_approval_skipped"),
    [
        (None, True),
        (frozenset({"Omni CI"}), False),
    ],
    ids=["approve_ci", "tag_and_rerun_ci"],
)
def test_rerun_matching_workflows_prefers_pull_request_target_over_legacy_pull_request(
    slash_module: ModuleType,
    full_rerun_workflows: frozenset[str] | None,
    only_approval_skipped: bool,
) -> None:
    pull_request, _ = make_pull_request(pull_number=42)
    target_run = FakeWorkflowRun(201, workflow_id=7, event="pull_request_target")
    legacy_run = FakeWorkflowRun(
        202,
        workflow_id=7,
        event="pull_request",
        conclusion="success",
        created_at=COMMENT_TIME,
        skipped_for_approval=False,
    )
    repository = FakeRepository({"maintainer": "write"}, [target_run, legacy_run])

    outcome = slash_module.rerun_matching_workflows(
        repository,
        pull_request,
        full_rerun_workflows=full_rerun_workflows,
        only_approval_skipped=only_approval_skipped,
    )

    assert (
        outcome.rerun_count == 1
    ), "pull_request_target run must be rerun once without also rerunning legacy pull_request"
    assert (target_run.full_reruns, legacy_run.full_reruns) == (1, 0)


@pytest.mark.parametrize(
    (
        "approval_mode",
        "secbot_logins",
        "initial_labels",
        "label_actor",
        "commit_statuses",
        "expected_reruns",
    ),
    [
        ("pr", "", ("run-unit-test-ci-only",), None, [], (1, 0)),
        ("pr", "", ("run-unit-test-ci-only", "ci-approved"), "triage-user", [], (1, 0)),
        ("pr", "", ("run-unit-test-ci-only", "ci-approved"), "maintainer", [], (0, 1)),
        (
            "commit",
            "",
            ("run-unit-test-ci-only", "ci-approved"),
            "maintainer",
            [],
            (1, 0),
        ),
        ("", "", ("run-unit-test-ci-only", "ci-approved"), "maintainer", [], (1, 0)),
        (
            "commit",
            "sec-agent[bot]",
            ("run-unit-test-ci-only", "ci-approved"),
            "maintainer",
            [make_status("failure", "sec-agent[bot]", "sec-bot/ci-agent")],
            (1, 0),
        ),
        (
            "commit",
            "sec-agent[bot]",
            ("run-unit-test-ci-only",),
            None,
            [make_status("success", "github-actions[bot]", "ci/run-ci-approved")],
            (0, 1),
        ),
        (
            "commit",
            "sec-agent[bot]",
            ("run-unit-test-ci-only", "ci-approved"),
            "maintainer",
            [make_status("success", "sec-agent[bot]", "sec-bot/ci-agent")],
            (0, 1),
        ),
        (
            "",
            "",
            ("run-unit-test-ci-only",),
            None,
            [make_status("success", "github-actions[bot]", "ci/run-ci-approved")],
            (0, 1),
        ),
    ],
    ids=[
        "pr_revoked_label_forces_full_rerun",
        "pr_triage_label_forces_full_rerun",
        "pr_authorized_label_uses_rerun_failed_jobs",
        "commit_label_alone_forces_full_rerun",
        "unset_label_alone_fails_closed_to_full_rerun",
        "commit_secbot_failure_forces_full_rerun",
        "commit_human_status_preserves_rerun_failed_jobs",
        "commit_label_and_secbot_success_preserves_rerun_failed_jobs",
        "unset_human_status_preserves_rerun_failed_jobs",
    ],
)
def test_rerun_failed_ci_rechecks_preflight_when_ci_approved_is_revoked(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    approval_mode: str,
    secbot_logins: str,
    initial_labels: tuple[str, ...],
    label_actor: str | None,
    commit_statuses: list[dict[str, object]],
    expected_reruns: tuple[int, int],
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    if approval_mode:
        monkeypatch.setenv("CI_APPROVAL_MODE", approval_mode)
    else:
        monkeypatch.delenv("CI_APPROVAL_MODE", raising=False)
    monkeypatch.setenv("SECBOT_AGENT_LOGINS", secbot_logins)
    label_events = (
        [
            SimpleNamespace(
                event="labeled",
                label=SimpleNamespace(name="ci-approved"),
                actor=SimpleNamespace(login=label_actor),
            )
        ]
        if label_actor is not None
        else []
    )
    pull_request, _ = make_pull_request(
        pull_number=42, initial_labels=initial_labels, label_events=label_events
    )
    failed_run = FakeWorkflowRun(
        301, workflow_id=9, conclusion="failure", skipped_for_approval=False
    )
    repository = FakeRepository(
        {"maintainer": "write", "triage-user": "triage"},
        [failed_run],
        commit_statuses={HEAD_SHA: commit_statuses},
        live_pull_request=pull_request,
    )

    outcome = slash_module.rerun_matching_workflows(repository, pull_request)

    assert outcome.rerun_count == 1
    assert (failed_run.full_reruns, failed_run.failed_reruns) == expected_reruns


def test_rerun_failed_ci_skips_unmanaged_mac_ci_preflight_and_blocks_stale_head_race(
    slash_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    monkeypatch.setenv("SECBOT_AGENT_LOGINS", "")

    mac_run = FakeWorkflowRun(
        302,
        workflow_id=11,
        workflow_name="Mac CI",
        path=".github/workflows/mac-ci.yaml",
        conclusion="failure",
        skipped_for_approval=False,
    )
    mac_pr, _ = make_pull_request(
        pull_number=42, initial_labels=("run-mac-ci",), label_events=[]
    )
    mac_repo = FakeRepository({"maintainer": "write"}, [mac_run])
    mac_outcome = slash_module.rerun_matching_workflows(mac_repo, mac_pr)
    assert mac_outcome.rerun_count == 1
    assert (mac_run.full_reruns, mac_run.failed_reruns) == (0, 1)

    monkeypatch.setenv("CI_APPROVAL_MODE", "pr")
    stale_pr, _ = make_pull_request(
        pull_number=42, initial_labels=("run-unit-test-ci-only",), head_sha=HEAD_SHA
    )
    moved_live_pr, _ = make_pull_request(
        pull_number=42,
        initial_labels=("run-unit-test-ci-only", "ci-approved"),
        label_events=[
            SimpleNamespace(
                event="labeled",
                label=SimpleNamespace(name="ci-approved"),
                actor=SimpleNamespace(login="maintainer"),
            )
        ],
        head_sha=OTHER_SHA,
    )
    stale_run = FakeWorkflowRun(
        303, workflow_id=12, conclusion="failure", skipped_for_approval=False
    )
    race_repo = FakeRepository(
        {"maintainer": "write"}, [stale_run], live_pull_request=moved_live_pr
    )
    race_outcome = slash_module.rerun_matching_workflows(race_repo, stale_pr)
    assert race_outcome.rerun_count == 0
    assert (stale_run.full_reruns, stale_run.failed_reruns) == (0, 0)

    closed_live_pr, _ = make_pull_request(
        pull_number=42,
        initial_labels=("run-unit-test-ci-only", "ci-approved"),
        label_events=[
            SimpleNamespace(
                event="labeled",
                label=SimpleNamespace(name="ci-approved"),
                actor=SimpleNamespace(login="maintainer"),
            )
        ],
        head_sha=HEAD_SHA,
        state="closed",
    )
    closed_run = FakeWorkflowRun(
        304, workflow_id=13, conclusion="failure", skipped_for_approval=False
    )
    closed_repo = FakeRepository(
        {"maintainer": "write"},
        [closed_run],
        commit_statuses={
            HEAD_SHA: [
                make_status("success", "github-actions[bot]", "ci/run-ci-approved")
            ]
        },
        live_pull_request=closed_live_pr,
    )
    assert (
        slash_module.has_authorized_approval_label_on_pr(
            closed_repo, closed_live_pr, HEAD_SHA
        )
        is False
    )
    closed_outcome = slash_module.rerun_matching_workflows(closed_repo, stale_pr)
    assert closed_outcome.rerun_count == 0
    assert (closed_run.full_reruns, closed_run.failed_reruns) == (0, 0)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_cancel_workflow_strictly_matches_pr_number_and_strips_path_ref() -> None:
    workflow = load_workflow(".github/workflows/cancel-pr-workflow-on-merge.yaml")
    steps = {step["name"]: step for step in workflow["jobs"]["cancel"]["steps"]}
    script = steps["Cancel in-flight workflow runs for the PR"]["with"]["script"]
    stale_sha = "a" * 40
    harness = f"""
const cancelledIds = [];
const makeRun = (id, name, path, title, prs=[]) => ({{ id, name, path, display_title: title, event: "pull_request_target", status: "in_progress", head_sha: "{stale_sha}", head_branch: "shared-branch", head_repository: {{ full_name: "fork-user/sglang-omni" }}, pull_requests: prs }});
const allRuns = [
  makeRun(1001, "Omni CI (PR #42 @ {stale_sha})", ".github/workflows/omni-ci.yaml@refs/heads/main", "Omni CI (PR #42 @ {stale_sha})"),
  makeRun(1002, "Omni CI (PR #99 @ {stale_sha})", ".github/workflows/omni-ci.yaml@refs/heads/main", "Omni CI (PR #99 @ {stale_sha})"),
  makeRun(1003, "CPU CI (PR #99 @ {stale_sha})", ".github/workflows/omni-cpu-ci.yaml", "No title", [{{ number: 99 }}]),
];
const context = {{ runId: 9999, repo: {{ owner: "sgl-project", repo: "sglang-omni" }}, payload: {{ action: "unlabeled", label: {{ name: "run-unit-test-ci-only" }}, pull_request: {{ number: 42, merged: false, head: {{ sha: "{"b" * 40}", ref: "shared-branch", repo: {{ full_name: "fork-user/sglang-omni" }} }} }} }} }};
const github = {{ rest: {{ actions: {{ listWorkflowRunsForRepo: "list", cancelWorkflowRun: async ({{ run_id }}) => cancelledIds.push(run_id) }} }}, paginate: async (_endpoint, {{ status }}) => status === "in_progress" ? allRuns : [] }};
process.env.WORKFLOWS_TO_CANCEL = JSON.stringify(["Omni CI", "CPU CI"]);
(async () => {{ {script} }})().then(() => console.log("RESULT:" + JSON.stringify(cancelledIds)));
"""

    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, check=True
    )

    lines = [
        line.removeprefix("RESULT:")
        for line in result.stdout.splitlines()
        if line.startswith("RESULT:")
    ]
    assert json.loads(lines[-1]) == [1001]


def test_mark_omni_env_complete_records_checked_out_head_sha_over_github_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir, scripts_dir, ci_home = (
        tmp_path / "repo",
        tmp_path / "scripts",
        tmp_path / "ci",
    )
    for directory in (repo_dir, scripts_dir, ci_home):
        directory.mkdir()
    (repo_dir / "README.md").write_text("pr head\n", encoding="utf-8")
    init_command = "git init -q && git add README.md && git -c user.email=ci@example.com -c user.name=CI commit -q -m head && git rev-parse HEAD"
    actual_head = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", init_command],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    shutil.copy2(
        SCRIPTS_DIR / "mark_omni_env_complete.sh",
        scripts_dir / "mark_omni_env_complete.sh",
    )
    (scripts_dir / "validate_omni_env_reusable.sh").write_text(
        "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
    )
    (scripts_dir / "omni_ci_deps_hash.sh").write_text(
        "omni_ci_deps_hash() { echo hash; }\n", encoding="utf-8"
    )
    monkeypatch.setenv("OMNI_CI_HOME", str(ci_home))
    monkeypatch.setenv("GITHUB_SHA", OTHER_SHA)

    subprocess.run(
        ["bash", str(scripts_dir / "mark_omni_env_complete.sh"), "omni"],
        cwd=repo_dir,
        check=True,
    )

    marker = parse_key_value_file(ci_home / ".omni-env-complete")
    assert marker["setup_git_sha"] == actual_head and actual_head != OTHER_SHA


def test_self_hosted_and_reusable_workflows_fail_closed_on_missing_approval_or_sha() -> (
    None
):
    for relative_path in ENTRY_WORKFLOWS:
        workflow = load_workflow(relative_path)
        preflight = workflow["jobs"]["preflight"]
        preflight_steps = {step["name"]: step for step in preflight["steps"]}
        assert workflow["permissions"].get("issues") == "read", relative_path
        approval_env = preflight_steps["Check PR CI approval"].get("env", {})
        assert "vars.CI_APPROVAL_MODE" in str(
            approval_env.get("CI_APPROVAL_MODE", "")
        ), relative_path
        assert "|| 'pr'" not in str(
            approval_env.get("CI_APPROVAL_MODE", "")
        ), relative_path
        assert "vars.SECBOT_AGENT_LOGINS" in str(
            approval_env.get("SECBOT_AGENT_LOGINS", "")
        ), relative_path
        skip_env = preflight_steps["Skip unapproved PR"].get("env", {})
        assert "|| 'pr'" not in str(skip_env.get("APPROVAL_MODE", "")), relative_path
        assert "steps.approval.outputs.approval_mode" in str(
            skip_env.get("APPROVAL_MODE", "")
        ), relative_path
        assert "exit 1" in preflight_steps["Skip unapproved PR"]["run"], relative_path
        for name, value in preflight.get("outputs", {}).items():
            assert "sha" not in name or "head_sha || github.sha" not in str(value), (
                relative_path,
                name,
            )
        for job_name, job in workflow["jobs"].items():
            runs_on = job.get("runs-on")
            if (
                isinstance(runs_on, list)
                and "self-hosted" in runs_on
                and job_name != "cleanup"
            ):
                assert "approved == 'true'" in str(job.get("if", "")), (
                    relative_path,
                    job_name,
                )
            else:
                pass
            if str(job.get("uses", "")).startswith("./.github/workflows/test"):
                exact_sha = str(job.get("with", {}).get("exact_sha", ""))
                assert "MISSING_HEAD_SHA_UNDER_PULL_REQUEST_TARGET" in exact_sha, (
                    relative_path,
                    job_name,
                )
            else:
                pass
            job_steps = job.get("steps", [])
            for step_index, step in enumerate(job_steps):
                if str(step.get("uses", "")).startswith(
                    "actions/checkout@"
                ) and "allow-unsafe-pr-checkout" in step.get("with", {}):
                    assert_verified_checkout(
                        job_steps,
                        step_index,
                        "MISSING_HEAD_SHA_UNDER_PULL_REQUEST_TARGET",
                        (relative_path, job_name),
                    )
                else:
                    pass

    for relative_path in REUSABLE_WORKFLOWS:
        workflow = load_workflow(relative_path)
        triggers = workflow.get(True) or workflow.get("on")
        assert (
            triggers["workflow_call"]["inputs"]["exact_sha"]["required"] is True
        ), relative_path
        for job_name, job in workflow["jobs"].items():
            job_steps = job.get("steps", [])
            for step_index, step in enumerate(job_steps):
                if str(step.get("uses", "")).startswith("actions/checkout@"):
                    assert_verified_checkout(
                        job_steps,
                        step_index,
                        "MISSING_EXACT_SHA_UNDER_PULL_REQUEST_TARGET",
                        (relative_path, job_name),
                    )
                else:
                    pass

    cancel = load_workflow(".github/workflows/cancel-pr-workflow-on-merge.yaml")
    assert "ci-approved" in str(cancel["concurrency"]["group"])
    assert "ci-approved" in str(cancel["concurrency"]["cancel-in-progress"])
    cancel_steps = {step["name"]: step for step in cancel["jobs"]["cancel"]["steps"]}
    assert "ci-approved" in str(
        cancel_steps["Find workflows the remaining labels no longer opt into"]["run"]
    )
    checkout = next(
        step
        for step in cancel["jobs"]["cancel"]["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout.get("with", {}).get("persist-credentials") is False
    labeler_text = (
        REPO_ROOT / ".github/workflows/pr-documentation-labeler.yml"
    ).read_text(encoding="utf-8")
    assert "ci-approved" not in labeler_text

    slash_workflow = load_workflow(".github/workflows/slash-command-handler.yml")
    slash_steps = {
        step["name"]: step for step in slash_workflow["jobs"]["slash_command"]["steps"]
    }
    slash_env = slash_steps["Handle Slash Command"].get("env", {})
    assert "vars.CI_APPROVAL_MODE" in str(slash_env.get("CI_APPROVAL_MODE", ""))
    assert "|| 'pr'" not in str(slash_env.get("CI_APPROVAL_MODE", ""))
    assert "vars.SECBOT_AGENT_LOGINS" in str(slash_env.get("SECBOT_AGENT_LOGINS", ""))


def test_migrated_workflows_trigger_on_pull_request_target_and_isolate_hf_token() -> (
    None
):
    for relative_path in ENTRY_WORKFLOWS:
        workflow = load_workflow(relative_path)
        triggers = workflow.get(True) or workflow.get("on")
        assert (
            "pull_request_target" in triggers and "pull_request" not in triggers
        ), relative_path

    omni_workflow = load_workflow(".github/workflows/omni-ci.yaml")
    prefetch = omni_workflow["jobs"]["prefetch-weights"]
    assert "/data/omni-ci" not in str(prefetch["container"]["options"])
    prefetch_checkout = next(
        step
        for step in prefetch["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert (
        prefetch_checkout["uses"]
        == "actions/checkout@11d5960a326750d5838078e36cf38b85af677262"
    )
    assert prefetch_checkout["with"]["ref"] == "${{ github.sha }}"
    for job_name, job in omni_workflow["jobs"].items():
        if job_name != "prefetch-weights":
            assert "secrets" not in job and "HF_TOKEN" not in yaml.safe_dump(
                job
            ), job_name
        else:
            pass
    for relative_path in REUSABLE_WORKFLOWS:
        raw_text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "HF_TOKEN" not in raw_text and "secrets." not in raw_text, relative_path
