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
from typing import Protocol

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / ".github/scripts"
SLASH_HANDLER_PATH = REPO_ROOT / "scripts/ci/utils/slash_command_handler.py"
HEAD_SHA = "1" * 40
OTHER_SHA = "2" * 40
BASE_SHA = "3" * 40
EARLY_TIME = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
COMMENT_TIME = datetime(2026, 12, 1, 10, 5, tzinfo=timezone.utc)
FORK_REPO = SimpleNamespace(id=999, full_name="external-user/sglang-omni")
ENTRY_WORKFLOWS = (
    ".github/workflows/omni-ci.yaml",
    ".github/workflows/omni-cpu-ci.yaml",
    ".github/workflows/omni-xpu-ci.yaml",
    ".github/workflows/omni-npu-ci.yaml",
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
    blocked_step_name: str = "Skip unapproved PR"
    has_secbot_gate: bool = True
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
        job_list: list[SimpleNamespace] = []
        if self.has_secbot_gate:
            job_list.append(SimpleNamespace(name="secbot-gate / finalize", steps=[]))
        else:
            pass
        if self.skipped_for_approval:
            step = SimpleNamespace(name=self.blocked_step_name, conclusion="failure")
            job_list.append(SimpleNamespace(name="preflight", steps=[step]))
        else:
            pass
        return job_list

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
        self.changed_files: list[dict[str, str]] = []
        self.pull_draft = False
        self.reported_changed_files: int | None = None

    def get_workflow_runs(self, head_sha: str) -> list[FakeWorkflowRun]:
        return list(self.runs) if head_sha == HEAD_SHA else []

    def get_label(self, name: str) -> SimpleNamespace:
        if name not in self.repository_labels:
            raise FakeGithubException(404)
        else:
            return SimpleNamespace(name=name)

    def get_commit(self, sha: str) -> SimpleNamespace:
        statuses = self.statuses.setdefault(sha, [])

        def create_status(
            state: str, context: str, description: str
        ) -> SimpleNamespace:
            entry = {
                "state": state,
                "context": context,
                "description": description,
                "creator": {"login": "github-actions[bot]"},
            }
            statuses.insert(0, entry)
            return SimpleNamespace(**entry)

        return SimpleNamespace(create_status=create_status)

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
                "draft": self.pull_draft,
                "changed_files": (
                    self.reported_changed_files
                    if self.reported_changed_files is not None
                    else len(self.changed_files)
                ),
                "base": {"sha": self.pull_request.base.sha},
                "head": {"sha": self.pull_request.head.sha},
                "labels": [{"name": label} for label in self.pull_request.labels],
            }
        elif path == f"/pulls/{self.pull_request.number}/files":
            assert query is not None
            offset = (int(query["page"]) - 1) * int(query["per_page"])
            return self.changed_files[offset : offset + int(query["per_page"])]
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


class SlashCommandRunner(Protocol):
    def __call__(
        self,
        pull_request: SimpleNamespace,
        comment: SimpleNamespace,
        repository: FakeRepository,
        comment_body: str,
        *,
        comment_action: str = "created",
        actor_login: str = "maintainer",
        user_login: str = "maintainer",
        user_permissions: dict[str, bool | str] | None = None,
    ) -> None: ...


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
        "label": {"name": "approved-to-run-ci"},
        "actor": {"login": actor} if actor else None,
    }


def write_pull_request_event(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    event_name: str,
    head_repo: str | None = "sgl-project/sglang-omni",
    pull_number: int = 42,
    head_sha: str = HEAD_SHA,
    author_login: str = "maintainer",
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
                "base": {"ref": "main", "sha": BASE_SHA},
                "user": {"login": author_login},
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
        base=SimpleNamespace(sha=BASE_SHA, ref="main"),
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
def approval_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    load_module("resolve_ci_labels", SCRIPTS_DIR / "resolve_ci_labels.py")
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


@pytest.fixture
def slash_command_runner(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> SlashCommandRunner:
    def run(
        pull_request: SimpleNamespace,
        comment: SimpleNamespace,
        repository: FakeRepository,
        comment_body: str,
        *,
        comment_action: str = "created",
        actor_login: str = "maintainer",
        user_login: str = "maintainer",
        user_permissions: dict[str, bool | str] | None = None,
    ) -> None:
        comment.id = 9001
        repository.get_issue = lambda number: SimpleNamespace(
            get_comment=lambda comment_id: comment
        )
        monkeypatch.setattr(
            slash_module,
            "Github",
            lambda auth: SimpleNamespace(get_repo=lambda name: repository),
        )
        selected_permissions = (
            user_permissions
            if user_permissions is not None
            else (
                {"can_tag_run_ci_label": True, "can_rerun_failed_ci": True}
                if user_login == "maintainer"
                else None
            )
        )
        monkeypatch.setattr(
            slash_module,
            "load_permissions",
            lambda username: selected_permissions,
        )
        monkeypatch.setattr(slash_module.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(
            sys.modules["pr_ci_approval"],
            "github_api_json",
            repository.github_api_json,
        )
        for name, value in {
            "REPO_FULL_NAME": repository.full_name,
            "PR_NUMBER": str(pull_request.number),
            "COMMENT_ID": "1",
            "COMMENT_BODY": comment_body,
            "COMMENT_ACTION": comment_action,
            "USER_LOGIN": user_login,
            "ACTOR_LOGIN": actor_login,
        }.items():
            monkeypatch.setenv(name, value)
        slash_module.main()

    return run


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
        pull_request.add_to_labels("approved-to-run-ci")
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
    outputs = parse_key_value_file(output_path)
    assert outputs["approved"] == expected_approved
    assert outputs["head_sha"] == HEAD_SHA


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
    pull_request, _ = make_pull_request(initial_labels=("approved-to-run-ci",))
    pull_request.label_events = (
        [make_label_event("github-actions[bot]")]
        + [{"event": "commented"}] * 99
        + [make_label_event(actor)]
    )
    repository = FakeRepository({actor or "": permission}, [], pull_request)
    repository.permission_entries = {actor or "": {"can_approve_ci": configured}}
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


def test_legacy_approval_label_alone_grants_nothing(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "ci-approved")
    )
    pull_request.label_events.append(
        {
            "event": "labeled",
            "label": {"name": "ci-approved"},
            "actor": {"login": "github-actions[bot]"},
        }
    )
    repository = FakeRepository({}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    assert not approval_module.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )
    approved, needs_secbot, reason, _ = approval_module.evaluate_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
    )
    assert approved is False
    assert needs_secbot is False
    assert "lacks authorized approved-to-run-ci" in reason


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
    comment.id = 9001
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
    assert ("approved-to-run-ci" in pull_request.labels) is expected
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
    pull_request.add_to_labels("approved-to-run-ci")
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
        pull_request.add_to_labels("approved-to-run-ci")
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
    comment.id = 9001
    pull_request.add_to_labels("approved-to-run-ci")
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
    comment.id = 9001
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
    assert "approved-to-run-ci" in pull_request.labels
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
    comment.id = 9001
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

    assert "approved-to-run-ci" in pull_request.labels
    assert "approved-to-run-ci" in repository.repository_labels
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
        outputs = parse_key_value_file(output_path)
        assert outputs["approved"] == "true"
        assert outputs["head_sha"] == commit_sha
    # note (fengxiaohu): PR approval covers new heads, but must not authorize stale workflow reruns.
    assert not approval.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )
    pull_request.remove_from_labels("approved-to-run-ci")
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
    assert "approved-to-run-ci" in pull_request.labels
    assert repository.runs[0].full_reruns == 2


def test_tag_and_rerun_lint_reruns_only_omni_gate_without_authorizing(
    slash_command_runner: SlashCommandRunner,
) -> None:
    pull_request, comment = make_pull_request(initial_labels=())
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False, conclusion="failure")
    repository = FakeRepository({}, [omni_run], pull_request)

    slash_command_runner(pull_request, comment, repository, "/tag-and-rerun-ci lint")

    assert "run-lint-only" in pull_request.labels
    assert "approved-to-run-ci" not in pull_request.labels
    assert omni_run.full_reruns == 1
    assert comment.reactions == ["+1"]


def test_tag_and_rerun_lint_keeps_an_existing_authorized_label(
    slash_command_runner: SlashCommandRunner,
) -> None:
    pull_request, comment = make_pull_request(initial_labels=("approved-to-run-ci",))
    pull_request.label_events.append(make_label_event("maintainer"))
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({}, [omni_run], pull_request)

    slash_command_runner(pull_request, comment, repository, "/tag-and-rerun-ci lint")

    assert {"run-lint-only", "approved-to-run-ci"}.issubset(pull_request.labels)
    assert omni_run.full_reruns == 1


def test_tag_and_rerun_lint_does_not_authorize_or_rerun_preexisting_hardware(
    slash_command_runner: SlashCommandRunner,
) -> None:
    pull_request, comment = make_pull_request(initial_labels=("run-tts-ci",))
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({}, [omni_run], pull_request)

    slash_command_runner(pull_request, comment, repository, "/tag-and-rerun-ci lint")

    assert "run-lint-only" in pull_request.labels
    assert "run-tts-ci" in pull_request.labels
    assert "approved-to-run-ci" not in pull_request.labels
    assert omni_run.full_reruns == 0
    assert any("not authorized or rerun" in body for body in pull_request.comments)


def test_tag_and_rerun_mixed_lint_and_hardware_uses_normal_authorization(
    slash_command_runner: SlashCommandRunner,
) -> None:
    pull_request, comment = make_pull_request(initial_labels=())
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({"maintainer": "write"}, [omni_run], pull_request)

    slash_command_runner(
        pull_request, comment, repository, "/tag-and-rerun-ci lint tts"
    )

    assert {"run-lint-only", "run-tts-ci", "approved-to-run-ci"}.issubset(
        pull_request.labels
    )
    assert omni_run.full_reruns == 1
    assert comment.reactions == ["+1"]


@pytest.mark.parametrize(
    ("comment_action", "actor_login"),
    [("edited", "maintainer"), ("created", "outsider")],
    ids=["edited", "spoofed_actor"],
)
def test_tag_and_rerun_lint_requires_new_comment_from_actor(
    slash_command_runner: SlashCommandRunner,
    comment_action: str,
    actor_login: str,
) -> None:
    pull_request, comment = make_pull_request(initial_labels=())
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({}, [omni_run], pull_request)

    slash_command_runner(
        pull_request,
        comment,
        repository,
        "/tag-and-rerun-ci lint",
        comment_action=comment_action,
        actor_login=actor_login,
    )

    assert "run-lint-only" not in pull_request.labels
    assert "approved-to-run-ci" not in pull_request.labels
    assert omni_run.full_reruns == 0
    assert comment.reactions == ["confused"]


def test_lint_only_rerun_flag_does_not_bypass_mixed_hardware_selection(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("run-lint-only", "run-tts-ci"))
    omni_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({"maintainer": "write"}, [omni_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    outcome = slash_module.rerun_matching_workflows(
        repository,
        pull_request,
        full_rerun_workflows=frozenset({"Omni CI"}),
        allow_lint_only_omni_rerun=True,
    )

    assert outcome.rerun_count == 0
    assert omni_run.full_reruns == 0


@pytest.mark.parametrize(
    ("has_secbot_gate", "expected_reruns", "expected_rejections"),
    [(True, 1, 0), (False, 0, 1)],
    ids=["gated", "pre_gate"],
)
def test_lint_only_omni_rerun_still_enforces_commit_pre_gate_check(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    has_secbot_gate: bool,
    expected_reruns: int,
    expected_rejections: int,
) -> None:
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    pull_request, _ = make_pull_request(initial_labels=("run-lint-only",))
    omni_run = FakeWorkflowRun(
        10, skipped_for_approval=True, has_secbot_gate=has_secbot_gate
    )
    repository = FakeRepository({}, [omni_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    outcome = slash_module.rerun_matching_workflows(
        repository,
        pull_request,
        full_rerun_workflows=frozenset({"Omni CI"}),
        allow_lint_only_omni_rerun=True,
    )

    assert outcome.rerun_count == expected_reruns
    assert omni_run.full_reruns == expected_reruns
    assert len(outcome.rejected_workflows) == expected_rejections
    if expected_rejections:
        assert "predates secbot-gate" in outcome.rejection_reasons[0]
    else:
        pass


@pytest.mark.parametrize(
    ("labels", "expected_approved", "expected_needs_secbot"),
    [
        (("run-lint-only", "approved-to-run-ci"), False, False),
        (("run-lint-only",), False, False),
        (("run-lint-only", "run-tts-ci", "approved-to-run-ci"), False, True),
        (("run-unit-test-ci-only", "approved-to-run-ci"), False, True),
    ],
    ids=[
        "lint_only_authorized_label",
        "lint_only_no_label",
        "mixed_lint_hardware",
        "hardware_only",
    ],
)
def test_commit_mode_lint_only_never_authorizes_hardware_or_secbot(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    labels: tuple[str, ...],
    expected_approved: bool,
    expected_needs_secbot: bool,
) -> None:
    pull_request, _ = make_pull_request(initial_labels=labels)
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved, needs_secbot, _, _ = approval_module.evaluate_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
    )

    assert approved is expected_approved
    assert needs_secbot is expected_needs_secbot


@pytest.mark.parametrize("trusted", [False, True])
def test_approve_ci_replaces_only_unauthorized_existing_labels(
    slash_module: ModuleType, monkeypatch: pytest.MonkeyPatch, trusted: bool
) -> None:
    pull_request, comment = make_pull_request(initial_labels=("approved-to-run-ci",))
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

    assert "approved-to-run-ci" in pull_request.labels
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
        ("NPU CI", ".github/workflows/omni-npu-ci.yaml", False, (0, 0)),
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
        pull_request.add_to_labels("approved-to-run-ci")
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
    live_pull_request.add_to_labels("approved-to-run-ci")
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
    pull_request, _ = make_pull_request(initial_labels=("approved-to-run-ci",))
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
@pytest.mark.parametrize(
    "removed_label", ["run-unit-test-ci-only", "approved-to-run-ci"]
)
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
                '["run-unit-test-ci-only"]'
                if removed_label == "approved-to-run-ci"
                else "[]"
            ),
            "REMOVED_LABEL": removed_label,
        },
        check=True,
        capture_output=True,
        text=True,
    )
    workflows = json.loads(parse_key_value_file(output_path)["workflows"])
    assert {"Omni CI", "CPU CI", "XPU CI", "Mac CI", "Mac Metal CI"}.issubset(workflows)
    assert "approved-to-run-ci" in workflow["concurrency"]["group"]
    assert "approved-to-run-ci" in workflow["concurrency"]["cancel-in-progress"]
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
  makeRun(1008, "NPU CI", ".github/workflows/omni-npu-ci.yaml", "NPU CI (PR #42 @ {"b" * 40})"),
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
    assert json.loads(lines[-1]) == [1001, 1004, 1005, 1006, 1007, 1008]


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
        if job_name == "prefetch-weights":
            pass
        elif job_name == "secbot-gate":
            assert job.get("uses") == "./.github/workflows/_secbot-gate.yml"
            assert "HF_TOKEN" not in yaml.safe_dump(job)
        else:
            assert "secrets" not in job and "HF_TOKEN" not in yaml.safe_dump(
                job
            ), job_name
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


@pytest.mark.parametrize(
    ("configured_mode", "expected_mode"),
    [
        (None, "pr"),
        ("", "pr"),
        ("pr", "pr"),
        ("COMMIT", "commit"),
        ("typo", "commit"),
    ],
)
def test_parse_approval_mode_defaults_to_pr_and_fails_closed_on_unknown(
    approval_module: ModuleType,
    configured_mode: str | None,
    expected_mode: str,
) -> None:
    resolved_mode = approval_module.parse_approval_mode(configured_mode)

    assert resolved_mode == expected_mode


@pytest.mark.parametrize(
    ("secbot_state", "with_label", "with_human_override", "expected_approved"),
    [
        ("success", True, False, True),
        ("failure", True, False, False),
        ("error", True, False, False),
        ("failure", True, True, True),
        ("success", False, False, False),
        ("success", False, True, False),
        (None, True, True, True),
        (None, True, False, False),
    ],
)
def test_commit_mode_requires_authorized_label_and_secbot_or_human_override(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    secbot_state: str | None,
    with_label: bool,
    with_human_override: bool,
    expected_approved: bool,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=(
            ("run-unit-test-ci-only", "approved-to-run-ci")
            if with_label
            else ("run-unit-test-ci-only",)
        )
    )
    if with_label:
        pull_request.label_events.append(make_label_event("maintainer"))
    else:
        pass
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    commit_statuses: list[dict[str, object]] = []
    if with_human_override:
        commit_statuses.append(
            {
                "context": approval_module.build_force_override_context(42, BASE_SHA),
                "state": "success",
                "creator": {"login": "github-actions[bot]"},
            }
        )
    else:
        pass
    repository.statuses[HEAD_SHA] = commit_statuses
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved, needs_secbot, reason, effective_base_sha = (
        approval_module.evaluate_mode_approval(
            "token",
            repository.full_name,
            42,
            HEAD_SHA,
            approval_mode="commit",
            base_sha=BASE_SHA,
            secbot_verdict_state=secbot_state,
            audited_base_sha=BASE_SHA if secbot_state == "success" else None,
            audited_head_sha=HEAD_SHA if secbot_state == "success" else None,
        )
    )

    assert approved is expected_approved
    assert needs_secbot is (
        with_label and not with_human_override and secbot_state is None
    )
    assert reason.startswith("mode=commit:")
    assert effective_base_sha == BASE_SHA


def test_force_override_is_isolated_by_pr_number_base_sha_and_rejects_unscoped_context(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    other_base_sha = "d" * 40
    repository.statuses[HEAD_SHA] = [
        {
            "context": "ci/run-ci-approved",
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        },
        {
            "context": approval_module.build_force_override_context(99, BASE_SHA),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        },
        {
            "context": approval_module.build_force_override_context(42, other_base_sha),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        },
    ]
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved_wrong_scope, _ = approval_module.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )

    assert (
        approved_wrong_scope is False
    ), "Expected unscoped, cross-PR, and stale-base overrides not to approve PR #42"

    repository.statuses[HEAD_SHA].append(
        {
            "context": approval_module.build_force_override_context(42, BASE_SHA),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        }
    )
    approved_exact_scope, _ = approval_module.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )

    assert (
        approved_exact_scope is True
    ), "Expected exact 4-tuple override to approve matching (repo, PR, base_sha, head_sha)"


def test_pr_mode_shadow_requests_secbot_without_blocking_approval(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved, needs_secbot, _, effective_base_sha = (
        approval_module.evaluate_mode_approval(
            "token",
            repository.full_name,
            42,
            HEAD_SHA,
            approval_mode="pr",
            base_sha=BASE_SHA,
            shadow_audit=True,
        )
    )

    assert approved is True
    assert needs_secbot is True
    assert effective_base_sha == BASE_SHA


def test_pr_mode_shadow_does_not_request_secbot_for_lint_only(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-lint-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved, needs_secbot, _, _ = approval_module.evaluate_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="pr",
        base_sha=BASE_SHA,
        shadow_audit=True,
    )

    assert approved is True
    assert needs_secbot is False


def test_ordinary_approve_ci_adds_label_only_and_force_posts_four_tuple_override(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    pull_request, comment = make_pull_request()
    comment.id = 9001
    workflow_run = FakeWorkflowRun(10, skipped_for_approval=True)
    repository = FakeRepository({"maintainer": "write"}, [workflow_run], pull_request)
    approval = sys.modules["pr_ci_approval"]
    monkeypatch.setattr(approval, "github_api_json", repository.github_api_json)

    assert (
        slash_module.handle_approve_ci(
            repository=repository,
            pull_request=pull_request,
            comment=comment,
            user_login="maintainer",
            actor_login="maintainer",
            comment_action="created",
        )
        is True
    )
    assert "approved-to-run-ci" in pull_request.labels
    assert workflow_run.full_reruns == 1
    assert repository.statuses == {}

    approved_on_failure, reason = approval.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )
    assert approved_on_failure is False
    assert "--force" in reason

    assert (
        slash_module.approve_pull_request_ci(
            repository=repository,
            pull_request=pull_request,
            comment=comment,
            user_login="maintainer",
            actor_login="maintainer",
            comment_action="created",
            expected_sha=HEAD_SHA[:12],
            force=True,
        )
        is False
    ), "Expected --force to reject short SHA prefixes"
    assert (
        slash_module.approve_pull_request_ci(
            repository=repository,
            pull_request=pull_request,
            comment=comment,
            user_login="maintainer",
            actor_login="maintainer",
            comment_action="created",
            expected_sha=HEAD_SHA,
            force=True,
        )
        is True
    )
    expected_context = approval.build_force_override_context(42, BASE_SHA)
    assert any(
        entry.get("context") == expected_context and entry.get("state") == "success"
        for entry in repository.statuses[HEAD_SHA]
    )
    approved_after_force, _ = approval.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )
    assert approved_after_force is True

    # Re-running the same --force comment after PR base retarget must be refused.
    pull_request.base.sha = "d" * 40
    assert (
        slash_module.approve_pull_request_ci(
            repository=repository,
            pull_request=pull_request,
            comment=comment,
            user_login="maintainer",
            actor_login="maintainer",
            comment_action="created",
            expected_sha=HEAD_SHA,
            force=True,
        )
        is False
    )
    assert not any(
        entry.get("context") == approval.build_force_override_context(42, "d" * 40)
        for entry in repository.statuses[HEAD_SHA]
    )


def test_parse_approve_ci_arguments_validates_force_and_sha_prefix(
    slash_module: ModuleType,
) -> None:
    assert slash_module.parse_approve_ci_arguments([]) == (None, False)
    assert slash_module.parse_approve_ci_arguments(["abc1234"]) == ("abc1234", False)
    assert slash_module.parse_approve_ci_arguments([HEAD_SHA, "--force"]) == (
        HEAD_SHA,
        True,
    )
    with pytest.raises(ValueError, match="full 40-character"):
        slash_module.parse_approve_ci_arguments(["abc1234", "--force"])
    with pytest.raises(ValueError, match="--force requires"):
        slash_module.parse_approve_ci_arguments(["--force"])


def test_commit_mode_rejects_missing_audited_shas_or_missing_live_base(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved_no_audited, _, reason_no_audited, _ = (
        approval_module.evaluate_mode_approval(
            "token",
            repository.full_name,
            42,
            HEAD_SHA,
            approval_mode="commit",
            base_sha=BASE_SHA,
            secbot_verdict_state="success",
        )
    )
    assert approved_no_audited is False
    assert "audited base SHA" in reason_no_audited

    pull_request.base.sha = ""
    repository.statuses[HEAD_SHA] = [
        {
            "context": approval_module.build_force_override_context(42, BASE_SHA),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        }
    ]
    approved_stale_event_base, _, reason_missing_base, _ = (
        approval_module.evaluate_mode_approval(
            "token",
            repository.full_name,
            42,
            HEAD_SHA,
            approval_mode="commit",
            base_sha=BASE_SHA,
            secbot_verdict_state="failure",
        )
    )
    assert approved_stale_event_base is False
    assert "missing valid PR base SHA" in reason_missing_base


def test_entry_workflows_and_slash_handler_wire_synchronous_secbot_gate() -> None:
    expected_forwarded_secrets = {
        "CI_GATE_REPO": "${{ secrets.CI_GATE_REPO }}",
        "CI_GATE_TOKEN": "${{ secrets.CI_GATE_TOKEN }}",
        "CI_GATE_KEY_1": "${{ secrets.CI_GATE_KEY_1 }}",
        "CI_GATE_KEY_2": "${{ secrets.CI_GATE_KEY_2 }}",
    }

    for relative_path in ENTRY_WORKFLOWS:
        workflow = load_workflow(relative_path)
        top_permissions = workflow.get("permissions", {})
        assert "id-token" not in top_permissions, relative_path
        secbot_job = workflow["jobs"]["secbot-gate"]
        assert (
            secbot_job["uses"] == "./.github/workflows/_secbot-gate.yml"
        ), relative_path
        assert (
            secbot_job.get("secrets") == expected_forwarded_secrets
        ), f"Entry workflow {relative_path} must forward only the 4 neutral gate secrets instead of secrets: inherit"
        assert secbot_job.get("permissions") == {
            "contents": "read",
            "issues": "read",
            "pull-requests": "write",
            "statuses": "read",
        }, relative_path
        preflight = workflow["jobs"]["preflight"]
        assert "secbot-gate" in preflight.get("needs", []), relative_path
        assert "needs.secbot-gate.result != 'cancelled'" in str(
            preflight.get("if", "")
        ), relative_path
        preflight_steps = preflight["steps"]
        approval_step = next(
            step
            for step in preflight_steps
            if step.get("name") == "Check PR CI approval"
        )
        env = approval_step.get("env", {})
        assert (
            env.get("CI_APPROVAL_MODE") == "${{ vars.CI_APPROVAL_MODE }}"
        ), relative_path
        assert (
            env.get("SECBOT_VERDICT_STATE")
            == "${{ needs.secbot-gate.outputs.verdict_state }}"
        ), relative_path
        assert (
            env.get("SECBOT_AUDITED_BASE_SHA")
            == "${{ needs.secbot-gate.outputs.base_sha }}"
        ), relative_path
        assert (
            env.get("SECBOT_AUDITED_HEAD_SHA")
            == "${{ needs.secbot-gate.outputs.head_sha }}"
        ), relative_path
        for step in preflight_steps:
            run_script = str(step.get("run", ""))
            assert "${{ steps.pr.outputs.labels }}" not in run_script, (
                relative_path,
                step.get("name"),
            )

    slash_workflow = load_workflow(".github/workflows/slash-command-handler.yml")
    assert slash_workflow["permissions"]["statuses"] == "write"
    assert "id-token" not in slash_workflow["permissions"]
    handler_step = next(
        step
        for step in slash_workflow["jobs"]["slash_command"]["steps"]
        if step.get("name") == "Handle Slash Command"
    )
    handler_env = handler_step.get("env", {})
    assert handler_env.get("CI_APPROVAL_MODE") == "${{ vars.CI_APPROVAL_MODE }}"
    assert "COMMENT_BODY" not in handler_env
    refresh_step = next(
        step
        for step in slash_workflow["jobs"]["slash_command"]["steps"]
        if step.get("name") == "Refresh the stage suggestion comment"
    )
    assert refresh_step.get("if") == "steps.handle.outputs.refresh_suggestion == 'true'"


def test_secbot_gate_reusable_workflow_enforces_split_job_privilege_isolation() -> None:
    relative_path = ".github/workflows/_secbot-gate.yml"
    raw_text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    workflow = load_workflow(relative_path)
    triggers = workflow.get(True) or workflow.get("on")

    assert "workflow_call" in triggers
    declared_secrets = triggers["workflow_call"].get("secrets", {})
    assert set(declared_secrets.keys()) == {
        "CI_GATE_REPO",
        "CI_GATE_TOKEN",
        "CI_GATE_KEY_1",
        "CI_GATE_KEY_2",
    }, "Reusable gate must declare only the 4 neutral gate secrets"
    assert workflow["permissions"] == {}
    assert "HF_TOKEN" not in raw_text
    assert "upload-artifact" not in raw_text and "download-artifact" not in raw_text
    assert "<!-- secbot-gate-hint -->" in raw_text

    precheck_job = workflow["jobs"]["precheck"]
    gate_job = workflow["jobs"]["gate"]
    finalize_job = workflow["jobs"]["finalize"]

    assert precheck_job["permissions"] == {
        "contents": "read",
        "issues": "read",
        "pull-requests": "read",
        "statuses": "read",
    }
    assert "environment" not in precheck_job and "CI_GATE_KEY_" not in yaml.safe_dump(
        precheck_job
    )
    assert gate_job["environment"] == {"name": "ci-gate", "deployment": False}
    assert gate_job["permissions"] == {"contents": "read", "pull-requests": "read"}
    gate_fetch_step = next(
        step
        for step in gate_job["steps"]
        if step.get("name") == "Fetch pinned gate engine"
    )
    assert "uses" not in gate_fetch_step
    assert gate_fetch_step["env"]["CI_GATE_REPO"] == "${{ secrets.CI_GATE_REPO }}"
    checkout_ref_expr = str(gate_fetch_step["env"]["GATE_REF_RESOLVED"])
    assert (
        "'main'" not in checkout_ref_expr and '"main"' not in checkout_ref_expr
    ), "CI_GATE_REF must not default to mutable main branch"
    pinned_default_sha = checkout_ref_expr.split("'", 2)[1]
    assert len(pinned_default_sha) == 40 and all(
        character in "0123456789abcdef" for character in pinned_default_sha
    ), f"CI_GATE_REF default must be a 40-char lowercase commit SHA, got {checkout_ref_expr!r}"
    assert finalize_job["permissions"] == {"pull-requests": "write"}
    assert "concurrency" not in finalize_job
    assert "CI_GATE_KEY_" not in yaml.safe_dump(finalize_job)
    assert "CI_GATE_TOKEN" not in yaml.safe_dump(finalize_job)
    assert ".result" not in yaml.safe_dump(triggers)

    for job_name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            uses = str(step.get("uses", ""))
            if uses:
                pinned_ref = uses.split("@", 1)[1].split()[0]
                assert len(pinned_ref) == 40 and all(
                    character in "0123456789abcdef" for character in pinned_ref
                ), (job_name, uses)
            else:
                pass


def test_rerun_matching_workflows_allows_full_rerun_when_ci_approved_in_commit_mode(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    workflow_run = FakeWorkflowRun(10, skipped_for_approval=False)
    repository = FakeRepository({"maintainer": "write"}, [workflow_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    slash_module.rerun_matching_workflows(repository, pull_request)

    assert (workflow_run.full_reruns, workflow_run.failed_reruns) == (1, 0)


def test_commit_mode_refuses_rerunning_pre_gate_workflow_run(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    pre_gate_run = FakeWorkflowRun(11, skipped_for_approval=True, has_secbot_gate=False)
    repository = FakeRepository({"maintainer": "write"}, [pre_gate_run], pull_request)
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )

    outcome = slash_module.rerun_matching_workflows(
        repository, pull_request, only_approval_skipped=True
    )

    assert outcome.rerun_count == 0, "Pre-gate run must not be rerun in commit mode"
    assert pre_gate_run.full_reruns == 0
    assert any(
        "predates secbot-gate" in reason for reason in outcome.rejection_reasons
    ), outcome.rejection_reasons


def test_commit_mode_binds_force_override_to_live_base_sha(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_base_sha = "e" * 40
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.base.sha = live_base_sha
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    repository.statuses[HEAD_SHA] = [
        {
            "context": approval_module.build_force_override_context(42, BASE_SHA),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        }
    ]
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved_stale, _ = approval_module.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )

    assert (
        approved_stale is False
    ), "Override bound to stale event base SHA must not approve live base SHA"

    repository.statuses[HEAD_SHA].append(
        {
            "context": approval_module.build_force_override_context(42, live_base_sha),
            "state": "success",
            "creator": {"login": "github-actions[bot]"},
        }
    )
    approved_live, _ = approval_module.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="failure",
    )

    assert (
        approved_live is True
    ), "Override bound to live PR base SHA must recover run even when event base moved"


@pytest.mark.parametrize("collaborator_permission", ["triage", "read"])
def test_delegated_test_selection_permission_alone_cannot_approve_ci(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    collaborator_permission: str,
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("approved-to-run-ci",))
    pull_request.label_events.append(make_label_event("selector"))
    repository = FakeRepository({"selector": collaborator_permission}, [], pull_request)
    repository.permission_entries = {
        "selector": {
            "can_tag_run_ci_label": True,
            "can_rerun_failed_ci": True,
        }
    }
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    rejected_without_approve_flag = approval_module.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )

    assert (
        rejected_without_approve_flag is False
    ), "Account delegated only can_tag_run_ci_label must not be allowed to approve CI"

    repository.permission_entries["selector"]["can_approve_ci"] = True
    approved_with_dedicated_flag = approval_module.has_authorized_approval_label(
        "token", repository.full_name, 42, HEAD_SHA
    )

    assert (
        approved_with_dedicated_flag is True
    ), "Account explicitly granted can_approve_ci must be allowed to approve CI"


@pytest.mark.parametrize(
    ("approval_mode", "shadow_flag", "expected_approved"),
    [
        ("commit", "false", "false"),
        ("pr", "true", "true"),
    ],
    ids=["commit_mode", "pr_shadow_mode"],
)
def test_run_check_approval_outputs_live_base_sha_for_secbot_ingest(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approval_mode: str,
    shadow_flag: str,
    expected_approved: str,
) -> None:
    live_base_sha = "f" * 40
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.base.sha = live_base_sha
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    write_pull_request_event(
        tmp_path,
        monkeypatch,
        "pull_request_target",
        head_repo=FORK_REPO.full_name,
        pull_number=42,
        head_sha=HEAD_SHA,
    )
    output_path = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", repository.full_name)
    monkeypatch.setenv("CI_APPROVAL_MODE", approval_mode)
    monkeypatch.setenv("SECBOT_SHADOW", shadow_flag)
    monkeypatch.delenv("SECBOT_VERDICT_STATE", raising=False)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    exit_code = approval_module.run_check_approval(output_path)

    outputs = parse_key_value_file(output_path)
    assert exit_code == 0, "Expected precheck to exit cleanly"
    assert outputs["approved"] == expected_approved
    assert outputs["needs_secbot"] == "true"
    assert (
        outputs["base_sha"] == live_base_sha
    ), "Precheck must output live PR base SHA instead of stale event base SHA"


@pytest.mark.parametrize(
    ("audited_base", "audited_head", "expected_approved"),
    [
        (BASE_SHA, HEAD_SHA, True),
        ("d" * 40, HEAD_SHA, False),
        (BASE_SHA, "e" * 40, False),
        ("", HEAD_SHA, False),
    ],
    ids=["exact_match", "stale_base_sha", "mismatched_head_sha", "missing_base_sha"],
)
def test_commit_mode_binds_success_verdict_to_live_base_and_head_shas(
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    audited_base: str,
    audited_head: str,
    expected_approved: bool,
) -> None:
    pull_request, _ = make_pull_request(
        initial_labels=("run-unit-test-ci-only", "approved-to-run-ci")
    )
    pull_request.label_events.append(make_label_event("maintainer"))
    repository = FakeRepository({"maintainer": "write"}, [], pull_request)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    approved, _ = approval_module.has_mode_approval(
        "token",
        repository.full_name,
        42,
        HEAD_SHA,
        approval_mode="commit",
        base_sha=BASE_SHA,
        secbot_verdict_state="success",
        audited_base_sha=audited_base,
        audited_head_sha=audited_head,
    )

    assert (
        approved is expected_approved
    ), "Commit mode must accept success verdicts only when audited base and head SHAs match live PR state"


def test_unauthorized_approve_ci_unknown_flag_does_not_echo_bot_comment(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pull_request, comment = make_pull_request()
    comment.id = 9001
    repository = FakeRepository({"outsider": "read"}, [], pull_request)
    repository.get_issue = lambda number: SimpleNamespace(
        get_comment=lambda comment_id: comment
    )
    monkeypatch.setattr(
        slash_module,
        "Github",
        lambda auth: SimpleNamespace(get_repo=lambda name: repository),
    )
    monkeypatch.setattr(
        sys.modules["pr_ci_approval"], "github_api_json", repository.github_api_json
    )
    for name, value in {
        "GITHUB_TOKEN": "token",
        "REPO_FULL_NAME": repository.full_name,
        "PR_NUMBER": "42",
        "COMMENT_ID": "1",
        "COMMENT_BODY": "/approve-ci --phish-payload",
        "COMMENT_ACTION": "created",
        "USER_LOGIN": "outsider",
        "ACTOR_LOGIN": "outsider",
    }.items():
        monkeypatch.setenv(name, value)

    slash_module.main()

    assert (
        pull_request.comments == []
    ), "Unauthorized /approve-ci argument errors must not post bot comments"
    assert comment.reactions == ["confused"]


def test_check_label_reports_whether_the_live_approval_label_is_authorized(
    approval_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pull_request, _ = make_pull_request(initial_labels=("approved-to-run-ci",))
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
    assert "approved-to-run-ci" not in pull_request.labels


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".github/workflows/sglive-voxt-auto-merge.yaml", True),
        (".github/actions/omni-setup/action.yaml", True),
        (".github/scripts/pr_ci_approval.py", True),
        (".github/workflow-policy.yaml", True),
        (".github/CI_PERMISSIONS.json", True),
        ("sglang_omni/serve/server.py", False),
        ("Voxt/app/main.go", False),
        ("", False),
    ],
)
def test_is_ci_security_sensitive_path_matches_workflows_actions_scripts_and_policies(
    approval_module: ModuleType,
    path: str,
    expected: bool,
) -> None:
    matched = approval_module.is_ci_security_sensitive_path(path)

    assert matched is expected


@pytest.mark.parametrize(
    (
        "head_repo",
        "author_login",
        "author_permission",
        "labels",
        "changed_files",
        "draft",
        "has_override",
        "expected_needs_secbot",
        "expected_ci_required",
        "expected_ci_passed",
        "expected_hardware_eligible",
        "expected_author_can_write",
    ),
    [
        (
            "sgl-project/sglang-omni",
            "maintainer",
            "write",
            ("run-unit-test-ci-only",),
            [{"filename": ".github/workflows/lint.yaml"}],
            False,
            False,
            "true",
            "true",
            "false",
            "true",
            "true",
        ),
        (
            FORK_REPO.full_name,
            "maintainer",
            "admin",
            ("run-lint-only",),
            [{"filename": ".github/scripts/pr_ci_approval.py"}],
            False,
            False,
            "true",
            "true",
            "false",
            "false",
            "true",
        ),
        (
            FORK_REPO.full_name,
            "outsider",
            "read",
            (),
            [{"filename": ".github/workflows/mac-ci.yaml"}],
            False,
            False,
            "true",
            "true",
            "false",
            "false",
            "false",
        ),
        (
            "sgl-project/sglang-omni",
            "maintainer",
            "write",
            ("run-lint-only",),
            [{"filename": ".github/workflows/lint.yaml"}],
            False,
            True,
            "false",
            "true",
            "true",
            "true",
            "true",
        ),
        (
            "sgl-project/sglang-omni",
            "maintainer",
            "write",
            (),
            [{"filename": ".github/workflows/lint.yaml"}],
            True,
            False,
            "false",
            "false",
            "true",
            "true",
            "true",
        ),
        (
            "sgl-project/sglang-omni",
            "maintainer",
            "write",
            ("run-lint-only",),
            [{"filename": "docs/README.md"}],
            False,
            False,
            "false",
            "false",
            "true",
            "true",
            "true",
        ),
    ],
    ids=[
        "same_repo_maintainer_workflow_pr",
        "writer_fork_lint_only_ci_script_pr",
        "unapproved_external_fork_workflow_pr",
        "maintainer_workflow_pr_with_force_override",
        "draft_workflow_pr_skips_audit",
        "non_ci_pr_unchanged",
    ],
)
def test_run_check_approval_audit_ci_paths_gates_workflow_changes_without_granting_hardware_approval(
    approval_module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_repo: str,
    author_login: str,
    author_permission: str,
    labels: tuple[str, ...],
    changed_files: list[dict[str, str]],
    draft: bool,
    has_override: bool,
    expected_needs_secbot: str,
    expected_ci_required: str,
    expected_ci_passed: str,
    expected_hardware_eligible: str,
    expected_author_can_write: str,
) -> None:
    pull_request, _ = make_pull_request(initial_labels=labels)
    repository = FakeRepository({author_login: author_permission}, [], pull_request)
    repository.changed_files = changed_files
    repository.pull_draft = draft
    if has_override:
        override_context = approval_module.build_force_override_context(42, BASE_SHA)
        repository.statuses[HEAD_SHA] = [
            {
                "state": "success",
                "context": override_context,
                "creator": {"login": "github-actions[bot]"},
            }
        ]
    else:
        pass
    write_pull_request_event(
        tmp_path,
        monkeypatch,
        "pull_request_target",
        head_repo=head_repo,
        author_login=author_login,
        pull_number=42,
        head_sha=HEAD_SHA,
    )
    output_path = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", repository.full_name)
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    monkeypatch.delenv("SECBOT_VERDICT_STATE", raising=False)
    monkeypatch.setattr(approval_module, "github_api_json", repository.github_api_json)

    exit_code = approval_module.run_check_approval(output_path, audit_ci_paths=True)

    outputs = parse_key_value_file(output_path)
    assert exit_code == 0
    assert outputs["needs_secbot"] == expected_needs_secbot
    assert outputs["ci_security_required"] == expected_ci_required
    assert outputs["ci_security_passed"] == expected_ci_passed
    assert outputs["hardware_approved_if_clean"] == expected_hardware_eligible
    assert outputs["author_can_write"] == expected_author_can_write


def test_secbot_gate_finalize_script_scopes_summary_to_writer_authors_and_keeps_hardware_gate() -> (
    None
):
    node_binary = shutil.which("node")
    if node_binary is None:
        pytest.skip("node is required to execute finalize github-script")
    else:
        pass
    workflow = load_workflow(".github/workflows/_secbot-gate.yml")
    finalize_script = workflow["jobs"]["finalize"]["steps"][0]["with"]["script"]
    harness = (
        "const outputs = {};\n"
        "const comments = [];\n"
        "const core = {\n"
        "  setOutput: (k, v) => { outputs[k] = v; },\n"
        "  info: () => {},\n"
        "};\n"
        "const context = { repo: { owner: 'sgl-project', repo: 'sglang-omni' } };\n"
        "const github = {\n"
        "  rest: {\n"
        "    pulls: {\n"
        "      get: async () => ({\n"
        "        data: {\n"
        "          state: 'open',\n"
        "          user: { login: process.env.LIVE_AUTHOR_LOGIN },\n"
        "          base: { sha: process.env.BASE_SHA },\n"
        "          head: { sha: process.env.HEAD_SHA },\n"
        "        },\n"
        "      }),\n"
        "    },\n"
        "    issues: {\n"
        "      listComments: 'listComments',\n"
        "      createComment: async ({ body }) => { comments.push(body); },\n"
        "      updateComment: async ({ body }) => { comments.push(body); },\n"
        "    },\n"
        "  },\n"
        "  paginate: async () => [],\n"
        "};\n"
        "(async () => {\n"
        f"{finalize_script}\n"
        "  process.stdout.write(JSON.stringify({ outputs, comments }));\n"
        "})();\n"
    )

    def run_finalize(extra_environment: dict[str, str]) -> dict[str, object]:
        environment = {
            **os.environ,
            "PRECHECK_RESULT": "success",
            "PRECHECK_APPROVED": "false",
            "NEEDS_SECBOT": "true",
            "AUDIT_CI_PATHS": "true",
            "CI_SECURITY_REQUIRED": "true",
            "PRECHECK_CI_SECURITY_PASSED": "false",
            "APPROVAL_MODE": "commit",
            "PRECHECK_REASON": "workflow/CI security audit required",
            "PR_NUMBER": "6613",
            "BASE_SHA": BASE_SHA,
            "HEAD_SHA": HEAD_SHA,
            "GATE_RESULT": "success",
            "AUDITED_BASE_SHA": BASE_SHA,
            "AUDITED_HEAD_SHA": HEAD_SHA,
            "GATE_MAINTAINER_SUMMARY": ".github/workflows/auto.yaml: Stale approval allows unreviewed push",
            **extra_environment,
        }
        process = subprocess.run(
            [node_binary, "-e", harness],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        return json.loads(process.stdout)

    writer_blocked = run_finalize(
        {
            "PRECHECK_AUTHOR_CAN_WRITE": "true",
            "PRECHECK_AUTHOR_LOGIN": "0xtoward",
            "LIVE_AUTHOR_LOGIN": "0xtoward",
            "HARDWARE_APPROVED_IF_CLEAN": "false",
            "AUDIT_STATE": "failure",
        }
    )
    outsider_blocked = run_finalize(
        {
            "PRECHECK_AUTHOR_CAN_WRITE": "false",
            "PRECHECK_AUTHOR_LOGIN": "external-user",
            "LIVE_AUTHOR_LOGIN": "external-user",
            "HARDWARE_APPROVED_IF_CLEAN": "false",
            "AUDIT_STATE": "failure",
        }
    )
    outsider_clean_unapproved = run_finalize(
        {
            "PRECHECK_AUTHOR_CAN_WRITE": "false",
            "PRECHECK_AUTHOR_LOGIN": "external-user",
            "LIVE_AUTHOR_LOGIN": "external-user",
            "HARDWARE_APPROVED_IF_CLEAN": "false",
            "AUDIT_STATE": "success",
        }
    )
    precheck_failed = run_finalize(
        {
            "PRECHECK_RESULT": "failure",
            "AUDIT_CI_PATHS": "true",
            "CI_SECURITY_REQUIRED": "",
            "NEEDS_SECBOT": "",
            "PRECHECK_CI_SECURITY_PASSED": "",
            "HARDWARE_APPROVED_IF_CLEAN": "",
            "PRECHECK_AUTHOR_CAN_WRITE": "",
            "PRECHECK_AUTHOR_LOGIN": "",
            "LIVE_AUTHOR_LOGIN": "0xtoward",
        }
    )
    pr_shadow_with_override = run_finalize(
        {
            "APPROVAL_MODE": "pr",
            "AUDIT_CI_PATHS": "true",
            "NEEDS_SECBOT": "true",
            "CI_SECURITY_REQUIRED": "true",
            "PRECHECK_CI_SECURITY_PASSED": "true",
            "HARDWARE_APPROVED_IF_CLEAN": "true",
            "PRECHECK_AUTHOR_CAN_WRITE": "false",
            "PRECHECK_AUTHOR_LOGIN": "external-user",
            "LIVE_AUTHOR_LOGIN": "external-user",
            "AUDIT_STATE": "failure",
        }
    )

    assert writer_blocked["outputs"]["ci_security_passed"] == "false"
    assert len(writer_blocked["comments"]) == 1
    assert (
        "Summary: .github/workflows/auto.yaml: Stale approval allows unreviewed push"
        in writer_blocked["comments"][0]
    )
    assert outsider_blocked["outputs"]["ci_security_passed"] == "false"
    assert len(outsider_blocked["comments"]) == 1
    assert "Summary:" not in outsider_blocked["comments"][0]
    assert "Stale approval" not in outsider_blocked["comments"][0]
    assert outsider_clean_unapproved["outputs"]["ci_security_passed"] == "true"
    assert outsider_clean_unapproved["outputs"]["approved"] == "false"
    assert outsider_clean_unapproved["comments"] == []
    assert precheck_failed["outputs"]["ci_security_required"] == "true"
    assert precheck_failed["outputs"]["ci_security_passed"] == "false"
    assert precheck_failed["outputs"]["approved"] == "false"
    assert pr_shadow_with_override["outputs"]["ci_security_passed"] == "true"
    assert pr_shadow_with_override["outputs"]["approved"] == "true"
    assert pr_shadow_with_override["comments"] == []


@pytest.mark.parametrize(
    "relative_path",
    [
        ".github/workflows/omni-ci.yaml",
        ".github/workflows/mac-ci.yaml",
        ".github/workflows/omni-cpu-ci.yaml",
        ".github/workflows/omni-npu-ci.yaml",
        ".github/workflows/omni-xpu-ci.yaml",
        ".github/workflows/mac-metal-ci.yaml",
    ],
)
def test_all_self_hosted_ci_workflows_enable_audit_ci_paths_and_fail_closed(
    relative_path: str,
) -> None:
    workflow = load_workflow(relative_path)
    secbot_job = workflow["jobs"]["secbot-gate"]
    preflight_steps = workflow["jobs"]["preflight"]["steps"]
    enforce_step = next(
        step
        for step in preflight_steps
        if step.get("name") == "Enforce CI security audit for workflow changes"
    )
    condition = str(enforce_step.get("if", ""))

    assert secbot_job.get("with") == {"audit_ci_paths": True}
    assert "needs.secbot-gate.result != 'success'" in condition
    assert "ci_security_required == 'true'" in condition
    assert "ci_security_passed != 'true'" in condition
    assert "exit 1" in str(enforce_step.get("run", ""))


def test_same_repo_maintainer_force_override_creates_status_and_reruns_security_blocked_run(
    slash_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(slash_module, "load_permissions", lambda username: None)
    monkeypatch.setattr(slash_module.github, "GithubException", FakeGithubException)
    monkeypatch.setenv("CI_APPROVAL_MODE", "commit")
    same_repo = SimpleNamespace(full_name="sgl-project/sglang-omni")
    pull_request, comment = make_pull_request()
    pull_request.head.repo = same_repo
    pull_request.user.login = "maintainer"
    comment.id = 9002
    workflow_run = FakeWorkflowRun(
        11,
        skipped_for_approval=True,
        blocked_step_name="Enforce CI security audit for workflow changes",
        head_repository=same_repo,
    )
    repository = FakeRepository({"maintainer": "write"}, [workflow_run], pull_request)
    approval = sys.modules["pr_ci_approval"]
    monkeypatch.setattr(approval, "github_api_json", repository.github_api_json)

    ordinary_result = slash_module.approve_pull_request_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action="created",
        force=False,
    )
    force_result = slash_module.handle_approve_ci(
        repository=repository,
        pull_request=pull_request,
        comment=comment,
        user_login="maintainer",
        actor_login="maintainer",
        comment_action="created",
        expected_sha=HEAD_SHA,
        force=True,
    )

    expected_context = approval.build_force_override_context(42, BASE_SHA)
    assert ordinary_result is True
    assert force_result is True
    assert "approved-to-run-ci" not in pull_request.labels
    assert any(
        entry.get("context") == expected_context and entry.get("state") == "success"
        for entry in repository.statuses[HEAD_SHA]
    )
    assert workflow_run.full_reruns == 1
