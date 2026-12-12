# SPDX-License-Identifier: Apache-2.0
"""Per-PR CI approval, slash-command matching, and dual-event workflow checks."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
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
    ".github/workflows/mac-ci.yaml",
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
        pull_request: SimpleNamespace | None = None,
    ) -> None:
        self.full_name = "sgl-project/sglang-omni"
        self.permissions = permissions
        self.runs = runs
        self.statuses: dict[str, list[dict[str, object]]] = {}
        self.pull_request = pull_request or make_pull_request()[0]
        self.repository_labels = set(self.pull_request.labels)
        self.permission_entries: dict[str, dict[str, bool]] = {}

    def get_workflow_runs(self, head_sha: str) -> list[FakeWorkflowRun]:
        return list(self.runs) if head_sha == HEAD_SHA else []

    def get_label(self, name: str) -> SimpleNamespace:
        if name not in self.repository_labels:
            raise FakeGithubException(404)
        else:
            return SimpleNamespace(name=name)

    def create_label(self, name: str, color: str, description: str) -> SimpleNamespace:
        self.repository_labels.add(name)
        return SimpleNamespace(name=name, color=color, description=description)

    def get_pull(self, number: int) -> SimpleNamespace:
        assert number == self.pull_request.number
        return self.pull_request

    def github_api_json(
        self,
        token: str,
        repository: str,
        path: str,
        query: dict[str, str] | None = None,
    ) -> object:
        if path == f"/pulls/{self.pull_request.number}":
            return {
                "state": self.pull_request.state,
                "head": {"sha": self.pull_request.head.sha},
                "labels": [{"name": label} for label in self.pull_request.labels],
            }
        elif path == f"/issues/{self.pull_request.number}/events":
            assert query is not None
            offset = (int(query["page"]) - 1) * int(query["per_page"])
            return self.pull_request.label_events[
                offset : offset + int(query["per_page"])
            ]
        elif path.startswith("/collaborators/"):
            return {"permission": self.permissions.get(path.split("/")[2], "read")}
        elif path == "/contents/.github/CI_PERMISSIONS.json":
            assert query is None
            return {
                "encoding": "base64",
                "content": base64.b64encode(
                    json.dumps(self.permission_entries).encode()
                ).decode(),
            }
        elif path.startswith("/commits/"):
            return self.statuses.get(path.split("/")[2], [])
        else:
            raise AssertionError(f"Unexpected API path: {path}")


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


def make_label_event(actor: str | None, action: str = "labeled") -> dict[str, object]:
    return {
        "event": action,
        "label": {"name": "ci-approved"},
        "actor": {"login": actor} if actor else None,
    }


def write_pull_request_event(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    head_repo: str | None = "sgl-project/sglang-omni",
    pull_number: int = 42,
    head_sha: str = HEAD_SHA,
) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_SHA", HEAD_SHA)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "sgl-project/sglang-omni")
    if head_repo is not None:
        event_path = directory / "event.json"
        head = {"sha": head_sha, "repo": {"full_name": head_repo}}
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
    initial_labels: tuple[str, ...] = ("run-unit-test-ci-only",),
) -> tuple[SimpleNamespace, SimpleNamespace]:
    comments: list[str] = []
    reactions: list[str] = []
    labels = set(initial_labels)
    label_events: list[dict[str, object]] = []

    def add_to_labels(*names: str) -> None:
        for name in names:
            if name not in labels:
                label_events.append(
                    {
                        "event": "labeled",
                        "label": {"name": name},
                        "actor": {"login": "github-actions[bot]"},
                    }
                )
                labels.add(name)
            else:
                pass

    def remove_from_labels(name: str) -> None:
        labels.remove(name)
        label_events.append(
            {
                "event": "unlabeled",
                "label": {"name": name},
                "actor": {"login": "maintainer"},
            }
        )

    pull_request = SimpleNamespace(
        number=pull_number,
        state="open",
        user=SimpleNamespace(login="external-author"),
        head=SimpleNamespace(sha=HEAD_SHA, ref="shared-branch", repo=FORK_REPO),
        comments=comments,
        labels=labels,
        label_events=label_events,
        get_labels=lambda: [SimpleNamespace(name=name) for name in labels],
        add_to_labels=add_to_labels,
        remove_from_labels=remove_from_labels,
        create_issue_comment=comments.append,
        update=lambda: None,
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
    monkeypatch.setenv("GITHUB_TOKEN", "token")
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
    ("event_name", "head_repo", "approved", "expected_approved"),
    [
        ("workflow_dispatch", None, False, "true"),
        ("push", None, False, "false"),
        ("pull_request", "sgl-project/sglang-omni", False, "false"),
        ("pull_request_target", "sgl-project/sglang-omni", False, "true"),
        ("pull_request_target", "maintainer/sglang-omni", False, "false"),
        ("pull_request_target", "maintainer/sglang-omni", True, "true"),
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
def test_run_check_approval_enforces_event_source_and_pr_approval(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    head_repo: str | None,
    approved: bool,
    expected_approved: str,
) -> None:
    write_pull_request_event(tmp_path, monkeypatch, event_name, head_repo)
    pull_request, _ = make_pull_request()
    if approved:
        pull_request.add_to_labels("ci-approved")
    else:
        pass
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    # note (fengxiaohu): legacy commit approval must not silently authorize future commits.
    repository.statuses[HEAD_SHA] = [
        {
            "context": "ci/run-ci-approved",
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        }
    ]
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)
    output_path = tmp_path / "github_output"

    assert approval_module.run_check_approval(output_path) == 0
    assert parse_key_value_file(output_path) == {
        "approved": expected_approved,
        "head_sha": HEAD_SHA,
    }


@pytest.mark.parametrize(
    ("actor", "permission", "configured", "expected"),
    [
        ("maintainer", "write", False, True),
        ("maintainer", "triage", False, False),
        ("maintainer", "triage", True, True),
        ("untrusted-bot[bot]", "read", False, False),
        (None, "read", False, False),
    ],
    ids=["writer", "triage", "delegated_approver", "untrusted_bot", "missing_actor"],
)
def test_live_label_requires_latest_authorized_actor_across_pages(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    actor: str | None,
    permission: str,
    configured: bool,
    expected: bool,
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("ci-approved",))
    pull_request.label_events = (
        [make_label_event("github-actions[bot]")]
        + [{"event": "commented"}] * 99
        + [make_label_event(actor)]
    )
    repository = FakeRepository({actor or "": permission}, [], pull_request)
    repository.permission_entries = {actor or "": {"can_tag_run_ci_label": configured}}
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    assert (
        approval_module.has_authorized_approval_label(
            "token", repository.full_name, 42, HEAD_SHA
        )
        is expected
    )
    repository.permission_entries.clear()
    if configured:
        assert not approval_module.has_authorized_approval_label(
            "token", repository.full_name, 42, HEAD_SHA
        )
    else:
        pass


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
    ("actor", "action", "permission", "sha", "expected"),
    [
        ("maintainer", "edited", "write", None, False),
        ("other-actor", "created", "write", None, False),
        ("maintainer", "created", "triage", None, False),
        ("maintainer", "created", "write", OTHER_SHA[:10], False),
        ("maintainer", "created", "write", "invalid", False),
        ("maintainer", "created", "write", HEAD_SHA[:10], True),
        ("maintainer", "created", "write", None, True),
    ],
    ids=[
        "edited",
        "actor_mismatch",
        "no_permission",
        "wrong_sha",
        "invalid_sha",
        "good_sha",
        "no_previous_run_needed",
    ],
)
def test_approve_pull_request_ci_checks_provenance_permissions_and_explicit_sha(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    actor: str,
    action: str,
    permission: str,
    sha: str | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    pull_request, comment = make_pull_request()
    repository = FakeRepository({"maintainer": permission}, [], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    result = slash_module.approve_pull_request_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login=actor,
        comment_action=action,
        expected_sha=sha,
    )

    assert result is expected
    assert ("ci-approved" in pull_request.labels) is expected
    assert repository.statuses == {}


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
    repository = FakeRepository({"maintainer": "write"}, runs, pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    approved = slash_module.handle_approve_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action="created",
    )

    assert approved is True
    assert [run.full_reruns for run in runs] == [1, 0, 0, 0]
    assert comment.reactions == ["+1"]


@pytest.mark.parametrize(
    ("workflow_name", "path", "full_rerun_workflows", "only_approval_skipped"),
    [
        ("Omni CI", ".github/workflows/omni-ci.yaml@refs/heads/main", None, True),
        (
            "Omni CI",
            ".github/workflows/omni-ci.yaml@refs/heads/main",
            frozenset({"Omni CI"}),
            False,
        ),
        ("Mac CI", ".github/workflows/mac-ci.yaml@refs/heads/main", None, True),
        (
            "Mac CI",
            ".github/workflows/mac-ci.yaml@refs/heads/main",
            frozenset({"Mac CI"}),
            False,
        ),
    ],
    ids=[
        "omni_approve_ci",
        "omni_tag_and_rerun_ci",
        "mac_approve_ci",
        "mac_tag_and_rerun_ci",
    ],
)
def test_rerun_matching_workflows_prefers_pull_request_target_over_legacy_pull_request(
    slash_module: ModuleType,
    workflow_name: str,
    path: str,
    full_rerun_workflows: frozenset[str] | None,
    only_approval_skipped: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(pull_number=42)
    target_run = FakeWorkflowRun(
        201,
        workflow_id=7,
        workflow_name=workflow_name,
        path=path,
        event="pull_request_target",
    )
    legacy_run = FakeWorkflowRun(
        202,
        workflow_id=7,
        workflow_name=workflow_name,
        path=path,
        event="pull_request",
        conclusion="success",
        created_at=COMMENT_TIME,
        skipped_for_approval=False,
    )
    pull_request.add_to_labels("ci-approved")
    repository = FakeRepository(
        {"maintainer": "write"}, [target_run, legacy_run], pull_request
    )
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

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


@pytest.mark.parametrize("conclusion", ["failure", "skipped"])
@pytest.mark.parametrize("approved", [False, True], ids=["unapproved", "approved"])
@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/voxt-nightly.yaml",
        ".github/workflows/voxt-nightly.yaml@refs/heads/main",
    ],
    ids=["plain_path", "pinned_ref"],
)
def test_legacy_voxt_nightly_pull_request_runs_refuse_reruns(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    conclusion: str,
    approved: bool,
    path: str,
) -> None:
    pull_request, _ = make_pull_request()
    if approved:
        pull_request.add_to_labels("ci-approved")
    else:
        pass
    nightly_run = FakeWorkflowRun(
        20,
        workflow_id=5,
        event="pull_request",
        conclusion=conclusion,
        workflow_name="Voxt Nightly",
        path=path,
        skipped_for_approval=False,
    )
    repository = FakeRepository({}, [nightly_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    outcome = slash_module.rerun_matching_workflows(repository, pull_request)

    assert outcome.rerun_count == 0
    assert (nightly_run.full_reruns, nightly_run.failed_reruns) == (0, 0)
    assert nightly_run.name in outcome.rejected_workflows
    assert any("Voxt Nightly" in reason for reason in outcome.rejection_reasons)


def test_legacy_mac_ci_pull_request_failure_refuses_rerun_failed_ci_with_reason(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, comment = make_pull_request()
    pull_request.add_to_labels("ci-approved")
    mac_run = FakeWorkflowRun(
        30,
        workflow_id=6,
        event="pull_request",
        conclusion="failure",
        workflow_name="Mac CI",
        path=".github/workflows/mac-ci.yaml@refs/heads/main",
        skipped_for_approval=False,
    )
    repository = FakeRepository({"maintainer": "write"}, [mac_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    reran = slash_module.handle_rerun_failed_ci(
        repository,
        pull_request,
        comment,
        {"can_rerun_failed_ci": True},
    )

    assert reran is False
    assert (mac_run.full_reruns, mac_run.failed_reruns) == (0, 0)
    assert comment.reactions == ["confused"]
    assert len(pull_request.comments) == 1
    assert "pull_request_target" in pull_request.comments[0]


def test_legacy_mac_ci_pull_request_success_refuses_tag_and_rerun_ci_with_reason(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, comment = make_pull_request()
    mac_run = FakeWorkflowRun(
        31,
        workflow_id=6,
        event="pull_request",
        conclusion="success",
        workflow_name="Mac CI",
        path=".github/workflows/mac-ci.yaml@refs/heads/main",
        skipped_for_approval=False,
    )
    repository = FakeRepository({"maintainer": "write"}, [mac_run], pull_request)
    repository.get_issue = lambda number: SimpleNamespace(
        get_comment=lambda comment_id: comment
    )
    monkeypatch.setattr(
        slash_module,
        "Github",
        lambda auth: SimpleNamespace(get_repo=lambda name: repository),
    )
    monkeypatch.setattr(
        slash_module,
        "load_permissions",
        lambda username: (
            {"can_tag_run_ci_label": True, "can_rerun_failed_ci": True}
            if username == "maintainer"
            else None
        ),
    )
    monkeypatch.setattr(slash_module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )
    for name, value in {
        "REPO_FULL_NAME": repository.full_name,
        "PR_NUMBER": "42",
        "COMMENT_ID": "1",
        "COMMENT_BODY": "/tag-and-rerun-ci mac",
        "COMMENT_ACTION": "created",
        "USER_LOGIN": "maintainer",
        "ACTOR_LOGIN": "maintainer",
    }.items():
        monkeypatch.setenv(name, value)

    slash_module.main()

    assert "run-mac-ci" in pull_request.labels
    assert "ci-approved" in pull_request.labels
    assert (mac_run.full_reruns, mac_run.failed_reruns) == (0, 0)
    assert comment.reactions == ["confused"]
    assert len(pull_request.comments) == 1
    assert "pull_request_target" in pull_request.comments[0]


@pytest.mark.parametrize("command", ["/approve-ci", "/tag-and-rerun-ci unit-test"])
def test_one_command_approves_future_heads_and_label_removal_revokes_ci(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command: str,
) -> None:
    """Follow-up pushes previously required another maintainer approval per commit."""
    pull_request, comment = make_pull_request()
    repository = FakeRepository(
        {"maintainer": "write"}, [FakeWorkflowRun(10)], pull_request
    )
    repository.get_issue = lambda number: SimpleNamespace(
        get_comment=lambda comment_id: comment
    )
    monkeypatch.setattr(
        slash_module,
        "Github",
        lambda auth: SimpleNamespace(get_repo=lambda name: repository),
    )
    monkeypatch.setattr(
        slash_module,
        "load_permissions",
        lambda username: (
            {"can_tag_run_ci_label": True, "can_rerun_failed_ci": True}
            if username == "maintainer"
            else None
        ),
    )
    monkeypatch.setattr(slash_module.time, "sleep", lambda seconds: None)
    approval = sys.modules["pr_ci_approval"]
    monkeypatch.setattr(approval, "github_api_json", repository.github_api_json)
    for name, value in {
        "REPO_FULL_NAME": repository.full_name,
        "PR_NUMBER": "42",
        "COMMENT_ID": "1",
        "COMMENT_BODY": command,
        "COMMENT_ACTION": "created",
        "USER_LOGIN": "maintainer",
        "ACTOR_LOGIN": "maintainer",
    }.items():
        monkeypatch.setenv(name, value)

    slash_module.main()

    assert "ci-approved" in pull_request.labels
    assert "ci-approved" in repository.repository_labels
    assert repository.runs[0].full_reruns == 1
    assert comment.reactions == ["+1"]
    for commit_sha in (HEAD_SHA, OTHER_SHA):
        pull_request.head.sha = commit_sha
        write_pull_request_event(
            tmp_path,
            monkeypatch,
            "pull_request_target",
            FORK_REPO.full_name,
            head_sha=commit_sha,
        )
        output_path = tmp_path / f"approved-{commit_sha}"
        assert approval.run_check_approval(output_path) == 0
        assert parse_key_value_file(output_path) == {
            "approved": "true",
            "head_sha": commit_sha,
        }
    # note (fengxiaohu): PR approval covers new heads, but must not authorize stale workflow reruns.
    assert not approval.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )
    pull_request.remove_from_labels("ci-approved")
    output_path = tmp_path / "revoked"
    assert approval.run_check_approval(output_path) == 0
    assert parse_key_value_file(output_path)["approved"] == "false"
    pull_request.head.sha = HEAD_SHA
    repository.runs[0].skipped_for_approval = False
    assert (
        slash_module.rerun_matching_workflows(repository, pull_request).rerun_count == 0
    )
    assert repository.runs[0].full_reruns == 1
    assert repository.runs[0].failed_reruns == 0
    repository.runs[0].conclusion = "cancelled"
    slash_module.main()
    assert "ci-approved" in pull_request.labels
    assert repository.runs[0].full_reruns == 2


@pytest.mark.parametrize("trusted", [False, True])
def test_approve_ci_replaces_only_unauthorized_existing_labels(
    slash_module: ModuleType, monkeypatch: pytest.MonkeyPatch, trusted: bool
) -> None:
    pull_request, comment = make_pull_request(initial_labels=("ci-approved",))
    pull_request.label_events.append(
        make_label_event("maintainer" if trusted else "triage-user")
    )
    repository = FakeRepository(
        {"maintainer": "write", "triage-user": "triage"}, [], pull_request
    )
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    assert slash_module.approve_pull_request_ci(
        repository, pull_request, comment, "maintainer", "maintainer", "created"
    )

    assert "ci-approved" in pull_request.labels
    if trusted:
        assert pull_request.label_events == [make_label_event("maintainer")]
    else:
        assert pull_request.label_events[-2:] == [
            make_label_event("maintainer", "unlabeled"),
            make_label_event("github-actions[bot]"),
        ]


@pytest.mark.parametrize(
    ("workflow_name", "path", "approved", "expected"),
    [
        ("Omni CI", ".github/workflows/omni-ci.yaml", True, (1, 0)),
        ("Omni CI", ".github/workflows/omni-ci.yaml", False, (0, 0)),
        ("Mac CI", ".github/workflows/mac-ci.yaml", True, (1, 0)),
        ("Mac CI", ".github/workflows/mac-ci.yaml", False, (0, 0)),
        ("Voxt CI", ".github/workflows/voxtnew-ci.yaml", False, (0, 1)),
    ],
)
def test_failed_job_reruns_recheck_approval_for_managed_workflows(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    workflow_name: str,
    path: str,
    approved: bool,
    expected: tuple[int, int],
) -> None:
    pull_request, _ = make_pull_request()
    if approved:
        pull_request.add_to_labels("ci-approved")
    else:
        pass
    workflow_run = FakeWorkflowRun(
        10, workflow_name=workflow_name, path=path, skipped_for_approval=False
    )
    repository = FakeRepository({}, [workflow_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    slash_module.rerun_matching_workflows(repository, pull_request)

    assert (workflow_run.full_reruns, workflow_run.failed_reruns) == expected


def test_rerun_refuses_a_head_that_moved_after_the_command(
    slash_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    pull_request, _ = make_pull_request()
    live_pull_request, _ = make_pull_request()
    live_pull_request.head.sha = OTHER_SHA
    live_pull_request.add_to_labels("ci-approved")
    workflow_run = FakeWorkflowRun(10)
    repository = FakeRepository({}, [workflow_run], live_pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    assert (
        slash_module.rerun_matching_workflows(repository, pull_request).rerun_count == 0
    )
    assert (workflow_run.full_reruns, workflow_run.failed_reruns) == (0, 0)


@pytest.mark.parametrize("state", ["closed", "missing_events", "removed_during_check"])
def test_live_label_without_current_authorization_fails_closed(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("ci-approved",))
    if state == "closed":
        pull_request.state = "closed"
        pull_request.label_events.append(make_label_event("github-actions[bot]"))
    elif state == "removed_during_check":
        pull_request.label_events.extend(
            [
                make_label_event("github-actions[bot]"),
                make_label_event("maintainer", "unlabeled"),
            ]
        )
    else:
        pass
    repository = FakeRepository({}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    assert not approval_module.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("removed_label", ["run-unit-test-ci-only", "ci-approved"])
def test_cancel_workflow_strictly_matches_pr_number_and_strips_path_ref(
    tmp_path: Path, removed_label: str
) -> None:
    workflow = load_workflow(".github/workflows/cancel-pr-workflow-on-merge.yaml")
    steps = {step["name"]: step for step in workflow["jobs"]["cancel"]["steps"]}
    output_path = tmp_path / "cancel-output"
    (tmp_path / "python").symlink_to(sys.executable)
    subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            steps["Find workflows the remaining labels no longer opt into"]["run"],
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output_path),
            "LABELS_JSON": (
                '["run-unit-test-ci-only"]' if removed_label == "ci-approved" else "[]"
            ),
            "REMOVED_LABEL": removed_label,
        },
        check=True,
        capture_output=True,
        text=True,
    )
    workflows = json.loads(parse_key_value_file(output_path)["workflows"])
    assert {"Omni CI", "CPU CI", "XPU CI", "Mac CI", "Mac Metal CI"}.issubset(workflows)
    assert "ci-approved" in workflow["concurrency"]["group"]
    assert "ci-approved" in workflow["concurrency"]["cancel-in-progress"]
    script = steps["Cancel in-flight workflow runs for the PR"]["with"]["script"]
    stale_sha = "a" * 40
    harness = f"""
const cancelledIds = [];
const makeRun = (id, name, path, title, prs=[]) => ({{ id, name, path, display_title: title, event: "pull_request_target", status: "in_progress", head_sha: "{stale_sha}", head_branch: "shared-branch", head_repository: {{ full_name: "fork-user/sglang-omni" }}, pull_requests: prs }});
const allRuns = [
  makeRun(1001, "Omni CI (PR #42 @ {stale_sha})", ".github/workflows/omni-ci.yaml@refs/heads/main", "Omni CI (PR #42 @ {stale_sha})"),
  makeRun(1004, "CPU CI", ".github/workflows/omni-cpu-ci.yaml", "CPU CI (PR #42 @ {"b" * 40})"),
  makeRun(1005, "XPU CI", ".github/workflows/omni-xpu-ci.yaml", "XPU CI (PR #42 @ {"b" * 40})"),
  makeRun(1006, "Mac Metal CI", ".github/workflows/mac-metal-ci.yaml", "Mac Metal CI (PR #42 @ {"b" * 40})"),
  makeRun(1007, "Mac CI", ".github/workflows/mac-ci.yaml", "Mac CI (PR #42 @ {"b" * 40})"),
  makeRun(1002, "Omni CI (PR #99 @ {stale_sha})", ".github/workflows/omni-ci.yaml@refs/heads/main", "Omni CI (PR #99 @ {stale_sha})"),
  makeRun(1003, "CPU CI (PR #99 @ {stale_sha})", ".github/workflows/omni-cpu-ci.yaml", "No title", [{{ number: 99 }}]),
];
const context = {{ runId: 9999, repo: {{ owner: "sgl-project", repo: "sglang-omni" }}, payload: {{ action: "unlabeled", label: {{ name: "{removed_label}" }}, pull_request: {{ number: 42, merged: false, head: {{ sha: "{"b" * 40}", ref: "shared-branch", repo: {{ full_name: "fork-user/sglang-omni" }} }} }} }} }};
const github = {{ rest: {{ actions: {{ listWorkflowRunsForRepo: "list", cancelWorkflowRun: async ({{ run_id }}) => cancelledIds.push(run_id) }} }}, paginate: async (_endpoint, {{ status }}) => status === "in_progress" ? allRuns : [] }};
process.env.WORKFLOWS_TO_CANCEL = JSON.stringify({json.dumps(workflows)});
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
    assert json.loads(lines[-1]) == [1001, 1004, 1005, 1006, 1007]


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
        assert workflow["permissions"]["issues"] == "read", relative_path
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
    checkout = next(
        step
        for step in cancel["jobs"]["cancel"]["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout.get("with", {}).get("persist-credentials") is False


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


def test_mac_ci_gates_jobs_and_blocks_cache_writes_on_pull_request_target(
    slash_module: ModuleType,
) -> None:
    mac_workflow = load_workflow(".github/workflows/mac-ci.yaml")
    nightly_workflow = load_workflow(".github/workflows/voxt-nightly.yaml")
    cancel_raw = (
        REPO_ROOT / ".github/workflows/cancel-pr-workflow-on-merge.yaml"
    ).read_text(encoding="utf-8")

    mac_permissions = mac_workflow.get("permissions", {})
    caller_permissions = nightly_workflow["jobs"]["mac-tests"].get("permissions", {})
    for permission_name, permission_level in mac_permissions.items():
        assert caller_permissions.get(permission_name) in {
            permission_level,
            "write",
        }, permission_name

    nightly_triggers = nightly_workflow.get(True) or nightly_workflow.get("on")
    assert (
        "pull_request" not in nightly_triggers
        and "pull_request_target" not in nightly_triggers
    ), "voxt-nightly.yaml must not invoke Mac CI under pull request events"

    for job_name in ("native-runtime", "voxtnew-swift"):
        job = mac_workflow["jobs"][job_name]
        assert "approved == 'true'" in str(job.get("if", "")), job_name
        assert job.get("permissions", {}).get("contents") == "read", job_name
        for step in job.get("steps", []):
            uses = str(step.get("uses", ""))
            if uses.startswith("actions/cache@"):
                condition = str(step.get("if", ""))
                assert "pull_request_target" in condition and "!=" in condition, (
                    job_name,
                    step.get("name"),
                )
            elif uses.startswith("actions/setup-go@"):
                cache_expr = str(step.get("with", {}).get("cache", ""))
                assert "pull_request_target" in cache_expr and "!=" in cache_expr, (
                    job_name,
                    uses,
                )
            else:
                pass

    assert (
        slash_module.MANAGED_WORKFLOW_NAMES_BY_PATH.get(".github/workflows/mac-ci.yaml")
        == "Mac CI"
    )
    assert "'.github/workflows/mac-ci.yaml': 'Mac CI'" in cancel_raw
    assert '"Mac CI"' in cancel_raw
    preflight_steps = {
        step["name"]: step for step in mac_workflow["jobs"]["preflight"]["steps"]
    }
    for step_name in (
        "Check PR CI approval",
        "Skip unapproved PR",
        "Check PR lint and mergeability",
    ):
        step_condition = str(preflight_steps[step_name].get("if", ""))
        assert (
            "has_native_runtime_changes == 'true'" in step_condition
            and "has_voxt_helper_changes == 'true'" in step_condition
            and "github.workflow != 'Mac CI'" in step_condition
        ), step_name


def test_check_label_reports_whether_the_live_approval_label_is_authorized(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("ci-approved",))
    pull_request.label_events = [make_label_event("github-actions[bot]")]
    repository = FakeRepository({}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", repository.full_name)

    approved_output = tmp_path / "approved"
    assert approval_module.run_check_label(42, HEAD_SHA, approved_output) == 0
    assert parse_key_value_file(approved_output) == {"approved": "true"}

    pull_request.label_events.append(make_label_event("maintainer", "unlabeled"))
    revoked_output = tmp_path / "revoked"
    assert approval_module.run_check_label(42, HEAD_SHA, revoked_output) == 0
    assert parse_key_value_file(revoked_output) == {"approved": "false"}

    with pytest.raises(RuntimeError):
        approval_module.run_check_label(42, HEAD_SHA[:12], tmp_path / "short")


@pytest.mark.parametrize(
    ("permission", "action", "has_build", "expected", "dispatch_count"),
    [
        ("write", "created", True, True, 1),
        ("read", "created", True, False, 0),
        ("write", "edited", True, False, 0),
        ("write", "created", False, False, 0),
    ],
    ids=["dispatched", "no_permission", "edited_comment", "no_docs_build"],
)
def test_preview_docs_dispatches_only_for_authorized_commands_with_a_docs_build(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    permission: str,
    action: str,
    has_build: bool,
    expected: bool,
    dispatch_count: int,
) -> None:
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    pull_request, comment = make_pull_request()
    repository = FakeRepository({"maintainer": permission}, [], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )
    artifacts = [SimpleNamespace(name="docs-html", expired=False)] if has_build else []
    docs_run = SimpleNamespace(id=7, get_artifacts=lambda: artifacts)
    docs_check_query = {
        "head_sha": HEAD_SHA,
        "event": "pull_request",
        "status": "success",
    }
    dispatches: list[tuple[str, dict[str, str]]] = []

    def create_dispatch(ref: str, inputs: dict[str, str]) -> bool:
        dispatches.append((ref, inputs))
        return True

    workflows = {
        "docs-check.yaml": SimpleNamespace(
            get_runs=lambda **query: [docs_run] if query == docs_check_query else []
        ),
        "docs-preview.yaml": SimpleNamespace(create_dispatch=create_dispatch),
    }
    repository.get_workflow = workflows.__getitem__  # type: ignore[attr-defined]
    repository.default_branch = "main"  # type: ignore[attr-defined]

    result = slash_module.handle_preview_docs(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action=action,
    )

    assert result is expected
    assert len(dispatches) == dispatch_count
    if expected:
        assert dispatches == [("main", {"pr_number": "42"})]
        assert comment.reactions == ["+1"]
        assert pull_request.comments == []
    else:
        assert comment.reactions == ["confused"]
    assert "ci-approved" not in pull_request.labels
