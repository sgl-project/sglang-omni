# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SGLive, Voxt, and MLX scoped auto-merge gate."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "sglive_voxt_auto_merge.py"
AUTO_MERGE_WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "sglive-voxt-auto-merge.yaml"
)
REVIEW_RELAY_WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "sglive-voxt-auto-merge-review-relay.yaml"
)
PLAYGROUND_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "playground-test.yaml"
HEAD_SHA = "a" * 40
OLD_SHA = "b" * 40
MAIN_SHA = "c" * 40


def load_auto_merge_module() -> ModuleType:
    module_name = "sglive_voxt_auto_merge_under_test"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


AUTO_MERGE = load_auto_merge_module()
ChangedFile = AUTO_MERGE.ChangedFile
CheckRunSummary = AUTO_MERGE.CheckRunSummary
PullRequestReview = AUTO_MERGE.PullRequestReview
PullRequestSnapshot = AUTO_MERGE.PullRequestSnapshot


class RecordingGitHubClient:
    """In-memory GitHub API fake recording merge calls."""

    def __init__(
        self,
        *,
        pull_request: PullRequestSnapshot,
        changed_files: list[ChangedFile],
        reviews: list[PullRequestReview],
        check_runs: list[CheckRunSummary],
        permissions: dict[str, str],
        open_pulls_by_sha: dict[str, list[int]] | None = None,
        merge_result: tuple[bool, str] = (True, "merged"),
    ) -> None:
        self.pull_request = pull_request
        self.changed_files = changed_files
        self.reviews = reviews
        self.check_runs = check_runs
        self.permissions = {user.lower(): perm for user, perm in permissions.items()}
        self.open_pulls_by_sha = open_pulls_by_sha or {}
        self.merge_result = merge_result
        self.merge_calls: list[tuple[int, str, str]] = []

    def get_pull_request(self, pull_number: int) -> PullRequestSnapshot:
        assert pull_number == self.pull_request.pull_number
        return self.pull_request

    def list_pull_files(self, pull_number: int) -> list[ChangedFile]:
        assert pull_number == self.pull_request.pull_number
        return list(self.changed_files)

    def list_pull_reviews(self, pull_number: int) -> list[PullRequestReview]:
        assert pull_number == self.pull_request.pull_number
        return list(self.reviews)

    def list_check_runs(self, head_sha: str) -> list[CheckRunSummary]:
        assert head_sha == self.pull_request.head_sha
        return list(self.check_runs)

    def get_collaborator_permission(self, username: str) -> str:
        return self.permissions.get(username.lower(), "none")

    def find_open_pulls_by_head_sha(self, head_sha: str, base_branch: str) -> list[int]:
        assert base_branch == "main"
        return list(self.open_pulls_by_sha.get(head_sha, []))

    def squash_merge_pull_request(
        self,
        pull_number: int,
        head_sha: str,
        commit_title: str,
    ) -> tuple[bool, str]:
        self.merge_calls.append((pull_number, head_sha, commit_title))
        return self.merge_result


def make_pull_request(
    *,
    pull_number: int = 101,
    title: str = "[Fix][SGLive] Guard browser click",
    state: str = "open",
    is_draft: bool = False,
    base_ref: str = "main",
    head_sha: str = HEAD_SHA,
    author_login: str = "agent-author",
    labels: frozenset[str] = frozenset(),
    reported_changed_files: int = 1,
    mergeable: bool | None = True,
    mergeable_state: str = "clean",
) -> PullRequestSnapshot:
    return PullRequestSnapshot(
        pull_number=pull_number,
        title=title,
        state=state,
        is_draft=is_draft,
        base_ref=base_ref,
        head_sha=head_sha,
        author_login=author_login,
        labels=labels,
        reported_changed_files=reported_changed_files,
        mergeable=mergeable,
        mergeable_state=mergeable_state,
    )


def make_check(
    name: str,
    *,
    check_run_id: int = 1,
    status: str = "completed",
    conclusion: str | None = "success",
) -> CheckRunSummary:
    return CheckRunSummary(
        check_run_id=check_run_id,
        name=name,
        status=status,
        conclusion=conclusion,
    )


def make_review(
    author_login: str,
    state: str,
    *,
    review_id: int = 1,
    submitted_at: str = "2026-12-28T00:00:00Z",
    commit_id: str = HEAD_SHA,
) -> PullRequestReview:
    return PullRequestReview(
        review_id=review_id,
        author_login=author_login,
        state=state,
        submitted_at=submitted_at,
        commit_id=commit_id,
    )


def load_yaml_mapping(path: Path) -> Mapping[str, object]:
    loaded = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(loaded, Mapping), f"Expected YAML mapping in {path.name}"
    return loaded


@pytest.mark.parametrize(
    "paths",
    [
        ["Voxt/app/main.go"],
        ["examples/sglive/client/index.html"],
        ["examples/sglive/gateway/executor/browser.py"],
        ["examples/sglive/tests/test_client_risk.py"],
        ["sglang_omni_mlx/runtime/asr.py"],
        [
            "Voxt/internal/sglive/risk.go",
            "examples/sglive/client/index.html",
            "examples/sglive/gateway/server.py",
            "docs/cookbook/sglive.md",
        ],
        [
            "docs/get_started/voxt.md",
            "docs/get_started/voxt-tutorials/setup.md",
            "docs/developer_reference/mlx.md",
            "docs/developer_reference/mlx/long_audio.md",
        ],
    ],
)
def test_find_out_of_scope_paths_accepts_sglive_voxt_and_mlx_files(
    paths: list[str],
) -> None:
    files = [ChangedFile(filename=path) for path in paths]

    out_of_scope = AUTO_MERGE.find_out_of_scope_paths(files)

    assert out_of_scope == ()


@pytest.mark.parametrize(
    ("changed_files", "expected_blocked"),
    [
        (
            [ChangedFile(filename="sglang_omni/models/streaming_cascade/pipeline.py")],
            ("sglang_omni/models/streaming_cascade/pipeline.py",),
        ),
        (
            [
                ChangedFile(filename="Voxt/app/main.go"),
                ChangedFile(filename="sglang_omni/serve/server.py"),
            ],
            ("sglang_omni/serve/server.py",),
        ),
        (
            [ChangedFile(filename=".github/workflows/sglive-voxt-auto-merge.yaml")],
            (".github/workflows/sglive-voxt-auto-merge.yaml",),
        ),
        (
            [ChangedFile(filename=".github/CI_PERMISSIONS.json")],
            (".github/CI_PERMISSIONS.json",),
        ),
        (
            [ChangedFile(filename="pyproject.toml")],
            ("pyproject.toml",),
        ),
        (
            [
                ChangedFile(
                    filename="Voxt/moved.py",
                    previous_filename="sglang_omni/models/streaming_cascade/old.py",
                )
            ],
            ("sglang_omni/models/streaming_cascade/old.py",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/release.sh")],
            ("Voxt/scripts/release.sh",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/release-appcast.sh")],
            ("Voxt/scripts/release-appcast.sh",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/build-omni.sh")],
            ("Voxt/scripts/build-omni.sh",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/sglive/check.sh")],
            ("Voxt/scripts/sglive/check.sh",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/mac-update-feed-e2e.sh")],
            ("Voxt/scripts/mac-update-feed-e2e.sh",),
        ),
        (
            [ChangedFile(filename="docs/cookbook/voxtral_tts.md")],
            ("docs/cookbook/voxtral_tts.md",),
        ),
        (
            [ChangedFile(filename="sglang_omni/models/voxtral_tts/model.py")],
            ("sglang_omni/models/voxtral_tts/model.py",),
        ),
        (
            [ChangedFile(filename="docs/_static/js/voxt_anim.js")],
            ("docs/_static/js/voxt_anim.js",),
        ),
        (
            [ChangedFile(filename="Voxt/../sglang_omni/escape.py")],
            ("Voxt/../sglang_omni/escape.py",),
        ),
    ],
)
def test_find_out_of_scope_paths_blocks_core_release_workflow_and_rename_escapes(
    changed_files: list[ChangedFile],
    expected_blocked: tuple[str, ...],
) -> None:
    out_of_scope = AUTO_MERGE.find_out_of_scope_paths(changed_files)

    assert out_of_scope == expected_blocked


def test_evaluate_reviews_pins_approvals_to_head_sha_and_keeps_change_requests_sticky() -> (
    None
):
    permissions = {
        "maintainer-head": "write",
        "maintainer-stale": "maintain",
        "maintainer-blocking": "admin",
        "maintainer-resolved": "write",
        "external-fan": "read",
        "agent-author": "write",
    }
    reviews = [
        make_review(
            "external-fan",
            "APPROVED",
            review_id=1,
            submitted_at="2026-12-28T00:01:00Z",
            commit_id=HEAD_SHA,
        ),
        make_review(
            "agent-author",
            "APPROVED",
            review_id=2,
            submitted_at="2026-12-28T00:02:00Z",
            commit_id=HEAD_SHA,
        ),
        make_review(
            "maintainer-head",
            "APPROVED",
            review_id=3,
            submitted_at="2026-12-28T00:03:00Z",
            commit_id=HEAD_SHA,
        ),
        make_review(
            "maintainer-head",
            "COMMENTED",
            review_id=4,
            submitted_at="2026-12-28T00:04:00Z",
            commit_id=HEAD_SHA,
        ),
        make_review(
            "maintainer-stale",
            "APPROVED",
            review_id=5,
            submitted_at="2026-12-28T00:05:00Z",
            commit_id=OLD_SHA,
        ),
        make_review(
            "maintainer-blocking",
            "CHANGES_REQUESTED",
            review_id=6,
            submitted_at="2026-12-28T00:06:00Z",
            commit_id=OLD_SHA,
        ),
        make_review(
            "maintainer-resolved",
            "CHANGES_REQUESTED",
            review_id=7,
            submitted_at="2026-12-28T00:07:00Z",
            commit_id=OLD_SHA,
        ),
        make_review(
            "maintainer-resolved",
            "APPROVED",
            review_id=8,
            submitted_at="2026-12-28T00:08:00Z",
            commit_id=OLD_SHA,
        ),
    ]

    approvers, requesters, stale_approvers = AUTO_MERGE.evaluate_reviews(
        reviews,
        "agent-author",
        HEAD_SHA,
        lambda username: permissions.get(username.lower(), "none"),
    )

    assert approvers == ("maintainer-head",)
    assert requesters == ("maintainer-blocking",)
    assert stale_approvers == ("maintainer-resolved", "maintainer-stale")


def test_process_pull_request_merges_approved_sglive_client_pr_atomically() -> None:
    pull_request = make_pull_request(
        pull_number=6587,
        title="[Fix][SGLive] Reset client playback clock",
        labels=frozenset({"bug", "run-lint-only"}),
        reported_changed_files=1,
    )
    client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[ChangedFile(filename="examples/sglive/client/index.html")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=[
            make_check("lint", check_run_id=10, conclusion="failure"),
            make_check("lint", check_run_id=20, conclusion="success"),
            make_check("description", check_run_id=21, conclusion="success"),
            make_check("playback-test", check_run_id=22, conclusion="success"),
            make_check("sglive-browser-guards", check_run_id=26, conclusion="success"),
            make_check("sglive-meeting-bar", check_run_id=27),
            make_check("build-docs", check_run_id=23, conclusion="success"),
            make_check("doc-style-test", check_run_id=24, conclusion="success"),
            make_check("omni-ci-gate", check_run_id=25, conclusion="failure"),
        ],
        permissions={"cosekii": "write"},
    )

    decision = AUTO_MERGE.process_pull_request(6587, client)

    assert decision.status == "merged"
    assert client.merge_calls == [
        (6587, HEAD_SHA, "[Fix][SGLive] Reset client playback clock (#6587)")
    ]


def test_process_pull_request_waits_on_stale_approval_and_blocks_sticky_change_request() -> (
    None
):
    stale_pull = make_pull_request(pull_number=6590, head_sha=HEAD_SHA)
    stale_checks = [
        make_check("lint", check_run_id=1),
        make_check("description", check_run_id=2),
        make_check("playback-test", check_run_id=3),
        make_check("build-docs", check_run_id=4),
        make_check("doc-style-test", check_run_id=5),
    ]
    stale_client = RecordingGitHubClient(
        pull_request=stale_pull,
        changed_files=[ChangedFile(filename="docs/cookbook/sglive.md")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=OLD_SHA)],
        check_runs=stale_checks,
        permissions={"cosekii": "write"},
    )
    blocked_client = RecordingGitHubClient(
        pull_request=stale_pull,
        changed_files=[ChangedFile(filename="docs/cookbook/sglive.md")],
        reviews=[
            make_review(
                "jiaxin",
                "CHANGES_REQUESTED",
                review_id=1,
                submitted_at="2026-12-28T00:01:00Z",
                commit_id=OLD_SHA,
            ),
            make_review(
                "cosekii",
                "APPROVED",
                review_id=2,
                submitted_at="2026-12-28T00:02:00Z",
                commit_id=HEAD_SHA,
            ),
        ],
        check_runs=stale_checks,
        permissions={"jiaxin": "write", "cosekii": "write"},
    )

    stale_decision = AUTO_MERGE.process_pull_request(6590, stale_client)
    blocked_decision = AUTO_MERGE.process_pull_request(6590, blocked_client)

    assert stale_decision.status == "waiting"
    assert "older commit" in stale_decision.reason
    assert stale_client.merge_calls == []
    assert blocked_decision.status == "blocked"
    assert "jiaxin" in blocked_decision.reason
    assert blocked_client.merge_calls == []


@pytest.mark.parametrize(
    ("changed_paths", "labels", "existing_checks", "expected_missing"),
    [
        (
            ["Voxt/app/main.go"],
            frozenset({"run-lint-only"}),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("mac-ci-gate", check_run_id=3),
            ],
            (
                "go (rest)",
                "go (0)",
                "go (1)",
                "go (2)",
                "go (3)",
                "Voxt helper tests",
            ),
        ),
        (
            ["sglang_omni_mlx/runtime/asr.py"],
            frozenset({"run-lint-only"}),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("mac-ci-gate", check_run_id=3),
            ],
            ("native runtime (build + protocol)",),
        ),
        (
            ["Voxt/app/main.go", "sglang_omni_mlx/runtime/asr.py"],
            frozenset({"run-mac-ci"}),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("mac-ci-gate", check_run_id=3),
            ],
            (
                "go (rest)",
                "go (0)",
                "go (1)",
                "go (2)",
                "go (3)",
                "Voxt helper tests",
                "native runtime (build + protocol)",
            ),
        ),
    ],
)
def test_process_pull_request_blocks_voxt_and_mlx_code_without_required_mac_and_go_checks(
    changed_paths: list[str],
    labels: frozenset[str],
    existing_checks: list[CheckRunSummary],
    expected_missing: tuple[str, ...],
) -> None:
    pull_request = make_pull_request(
        pull_number=6584,
        labels=labels,
        reported_changed_files=len(changed_paths),
    )
    client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[ChangedFile(filename=path) for path in changed_paths],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=existing_checks,
        permissions={"cosekii": "write"},
    )

    decision = AUTO_MERGE.process_pull_request(6584, client)

    assert decision.status == "waiting"
    assert decision.missing_checks == expected_missing
    assert client.merge_calls == []


def test_process_pull_request_keeps_passed_voxt_shards_after_later_skipped_label_runs_and_ignores_core_ai_failure() -> (
    None
):
    pull_request = make_pull_request(
        pull_number=6588,
        title="[Fix][Voxt] Align audio buffer",
        labels=frozenset({"run-mac-ci", "approved-to-run-ci", "bug"}),
        reported_changed_files=1,
    )
    passed_then_skipped = [
        make_check("lint", check_run_id=1),
        make_check("description", check_run_id=2),
        make_check("mac-ci-gate", check_run_id=3),
        make_check("Voxt helper tests", check_run_id=4),
        make_check("go (rest)", check_run_id=10, conclusion="success"),
        make_check("go (0)", check_run_id=11, conclusion="success"),
        make_check("go (1)", check_run_id=12, conclusion="success"),
        make_check("go (2)", check_run_id=13, conclusion="success"),
        make_check("go (3)", check_run_id=14, conclusion="success"),
        make_check("go (rest)", check_run_id=20, conclusion="skipped"),
        make_check("go (0)", check_run_id=21, conclusion="skipped"),
        make_check("go (1)", check_run_id=22, conclusion="skipped"),
        make_check("go (2)", check_run_id=23, conclusion="skipped"),
        make_check("go (3)", check_run_id=24, conclusion="skipped"),
        make_check("VoxtKit tests with Core AI", check_run_id=25, conclusion="failure"),
    ]
    passing_client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[ChangedFile(filename="Voxt/app/main.go")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=passed_then_skipped,
        permissions={"cosekii": "write"},
    )
    failed_then_skipped_client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[ChangedFile(filename="Voxt/app/main.go")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=[
            *passed_then_skipped[:4],
            make_check("go (rest)", check_run_id=10, conclusion="failure"),
            *passed_then_skipped[5:],
        ],
        permissions={"cosekii": "write"},
    )

    passing_decision = AUTO_MERGE.process_pull_request(6588, passing_client)
    failed_decision = AUTO_MERGE.process_pull_request(6588, failed_then_skipped_client)

    assert passing_decision.status == "merged"
    assert len(passing_client.merge_calls) == 1
    assert failed_decision.status == "blocked"
    assert failed_decision.failed_checks == ("go (rest)=failure",)
    assert failed_then_skipped_client.merge_calls == []


@pytest.mark.parametrize(
    ("changed_paths", "labels", "check_runs", "expected_failed"),
    [
        (
            ["examples/sglive/client/index.html"],
            frozenset(),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2, conclusion="failure"),
                make_check("playback-test", check_run_id=3),
                make_check("sglive-browser-guards", check_run_id=6),
                make_check("sglive-meeting-bar", check_run_id=27),
                make_check("build-docs", check_run_id=4),
                make_check("doc-style-test", check_run_id=5),
            ],
            ("description=failure",),
        ),
        (
            ["examples/sglive/client/index.html"],
            frozenset(),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("playback-test", check_run_id=3),
                make_check("sglive-browser-guards", check_run_id=6),
                make_check("sglive-meeting-bar", check_run_id=27),
                make_check("build-docs", check_run_id=4, conclusion="failure"),
                make_check("doc-style-test", check_run_id=5),
            ],
            ("build-docs=failure",),
        ),
        (
            ["sglang_omni_mlx/README.md"],
            frozenset(),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("mac-ci-gate", check_run_id=3, conclusion="failure"),
            ],
            ("mac-ci-gate=failure",),
        ),
        (
            ["Voxt/README.md"],
            frozenset({"run-mac-ci"}),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("mac-ci-gate", check_run_id=3),
                make_check("go (rest)", check_run_id=4, conclusion="failure"),
                make_check("go (0)", check_run_id=5),
                make_check("go (1)", check_run_id=6),
                make_check("go (2)", check_run_id=7),
                make_check("go (3)", check_run_id=8),
            ],
            ("go (rest)=failure",),
        ),
        (
            ["docs/get_started/voxt.md"],
            frozenset({"run-mac-ci"}),
            [
                make_check("lint", check_run_id=1),
                make_check("description", check_run_id=2),
                make_check("playback-test", check_run_id=3),
                make_check("build-docs", check_run_id=4),
                make_check("doc-style-test", check_run_id=5),
                make_check("go (rest)", check_run_id=6),
                make_check("go (0)", check_run_id=7, conclusion="failure"),
                make_check("go (1)", check_run_id=8),
                make_check("go (2)", check_run_id=9),
                make_check("go (3)", check_run_id=10),
            ],
            ("go (0)=failure",),
        ),
    ],
)
def test_process_pull_request_enforces_description_docs_and_markdown_workflow_gates(
    changed_paths: list[str],
    labels: frozenset[str],
    check_runs: list[CheckRunSummary],
    expected_failed: tuple[str, ...],
) -> None:
    pull_request = make_pull_request(
        pull_number=6602,
        labels=labels,
        reported_changed_files=len(changed_paths),
    )
    client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[ChangedFile(filename=path) for path in changed_paths],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=check_runs,
        permissions={"cosekii": "write"},
    )

    decision = AUTO_MERGE.process_pull_request(6602, client)

    assert decision.status == "blocked"
    assert decision.failed_checks == expected_failed
    assert client.merge_calls == []


@pytest.mark.parametrize(
    ("changed_files", "expected_out_of_scope"),
    [
        (
            [
                ChangedFile(filename="Voxt/app/main.go"),
                ChangedFile(filename="sglang_omni/models/streaming_cascade/session.py"),
            ],
            ("sglang_omni/models/streaming_cascade/session.py",),
        ),
        (
            [ChangedFile(filename="Voxt/scripts/release.sh")],
            ("Voxt/scripts/release.sh",),
        ),
    ],
)
def test_process_pull_request_blocks_out_of_scope_paths_even_when_approved(
    changed_files: list[ChangedFile],
    expected_out_of_scope: tuple[str, ...],
) -> None:
    pull_request = make_pull_request(
        pull_number=7001,
        reported_changed_files=len(changed_files),
    )
    client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=changed_files,
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=[
            make_check("lint", check_run_id=1),
            make_check("description", check_run_id=2),
        ],
        permissions={"cosekii": "admin"},
    )

    decision = AUTO_MERGE.process_pull_request(7001, client)

    assert decision.status == "blocked"
    assert decision.out_of_scope_paths == expected_out_of_scope
    assert client.merge_calls == []


def test_process_pull_request_respects_blocking_labels_and_dry_run() -> None:
    docs_checks = [
        make_check("lint", check_run_id=1),
        make_check("description", check_run_id=2),
        make_check("playback-test", check_run_id=3),
        make_check("build-docs", check_run_id=4),
        make_check("doc-style-test", check_run_id=5),
    ]
    blocked_client = RecordingGitHubClient(
        pull_request=make_pull_request(
            pull_number=7002, labels=frozenset({"Do-Not-Merge"})
        ),
        changed_files=[ChangedFile(filename="docs/cookbook/sglive.md")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=docs_checks,
        permissions={"cosekii": "write"},
    )
    hold_client = RecordingGitHubClient(
        pull_request=make_pull_request(pull_number=7005, labels=frozenset({"hold"})),
        changed_files=[ChangedFile(filename="docs/cookbook/sglive.md")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=docs_checks,
        permissions={"cosekii": "write"},
    )
    dry_run_client = RecordingGitHubClient(
        pull_request=make_pull_request(pull_number=7003, labels=frozenset()),
        changed_files=[ChangedFile(filename="docs/cookbook/sglive.md")],
        reviews=[make_review("cosekii", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=docs_checks,
        permissions={"cosekii": "write"},
    )

    blocked_decision = AUTO_MERGE.process_pull_request(7002, blocked_client)
    hold_decision = AUTO_MERGE.process_pull_request(7005, hold_client)
    dry_run_decision = AUTO_MERGE.process_pull_request(
        7003, dry_run_client, dry_run=True
    )

    assert blocked_decision.status == "blocked"
    assert blocked_client.merge_calls == []
    assert hold_decision.status == "blocked"
    assert hold_client.merge_calls == []
    assert dry_run_decision.status == "dry_run"
    assert dry_run_client.merge_calls == []


def test_resolve_candidate_pull_numbers_matches_run_title_and_fork_head_sha() -> None:
    pull_request = make_pull_request(pull_number=7004)
    client = RecordingGitHubClient(
        pull_request=pull_request,
        changed_files=[],
        reviews=[],
        check_runs=[],
        permissions={},
        open_pulls_by_sha={HEAD_SHA: [7004]},
    )

    mac_ci_match = AUTO_MERGE.resolve_candidate_pull_numbers(
        "workflow_run",
        {
            "workflow_run": {
                "conclusion": "success",
                "head_sha": MAIN_SHA,
                "display_title": f"Mac CI (PR #6584 @ {HEAD_SHA})",
                "pull_requests": [],
            }
        },
        client,
    )
    relay_match = AUTO_MERGE.resolve_candidate_pull_numbers(
        "workflow_run",
        {
            "workflow_run": {
                "conclusion": "success",
                "head_sha": MAIN_SHA,
                "display_title": (
                    f"SGLive & Voxt Auto-Merge Review Relay (PR #6585 @ {HEAD_SHA})"
                ),
                "pull_requests": [],
            }
        },
        client,
    )
    ignored_relay = AUTO_MERGE.resolve_candidate_pull_numbers(
        "workflow_run",
        {
            "workflow_run": {
                "conclusion": "success",
                "head_sha": MAIN_SHA,
                "display_title": "SGLive & Voxt Auto-Merge Review Relay (ignored)",
                "pull_requests": [],
            }
        },
        client,
    )
    fork_sha_match = AUTO_MERGE.resolve_candidate_pull_numbers(
        "workflow_run",
        {
            "workflow_run": {
                "conclusion": "success",
                "head_sha": HEAD_SHA,
                "display_title": "[Fix][Voxt] Align audio buffer",
                "pull_requests": [],
            }
        },
        client,
    )
    failed = AUTO_MERGE.resolve_candidate_pull_numbers(
        "workflow_run",
        {
            "workflow_run": {
                "conclusion": "failure",
                "head_sha": HEAD_SHA,
                "display_title": f"Mac CI (PR #6584 @ {HEAD_SHA})",
                "pull_requests": [],
            }
        },
        client,
    )

    assert mac_ci_match == [6584]
    assert relay_match == [6585]
    assert ignored_relay == []
    assert fork_sha_match == [7004]
    assert failed == []


def test_auto_merge_workflows_enforce_trusted_default_branch_boundary() -> None:
    auto_merge_workflow = load_yaml_mapping(AUTO_MERGE_WORKFLOW_PATH)
    relay_workflow = load_yaml_mapping(REVIEW_RELAY_WORKFLOW_PATH)
    auto_merge_on = auto_merge_workflow["on"]
    assert isinstance(auto_merge_on, Mapping)
    workflow_run_config = auto_merge_on["workflow_run"]
    assert isinstance(workflow_run_config, Mapping)
    auto_merge_jobs = auto_merge_workflow["jobs"]
    assert isinstance(auto_merge_jobs, Mapping)
    auto_merge_job = auto_merge_jobs["auto-merge"]
    assert isinstance(auto_merge_job, Mapping)
    auto_merge_steps = auto_merge_job["steps"]
    assert isinstance(auto_merge_steps, list)
    relay_jobs = relay_workflow["jobs"]
    assert isinstance(relay_jobs, Mapping)
    relay_job = relay_jobs["relay"]
    assert isinstance(relay_job, Mapping)
    relay_steps = relay_job["steps"]
    assert isinstance(relay_steps, list)

    checkout_steps = [
        step
        for step in auto_merge_steps
        if isinstance(step, Mapping)
        and str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    relay_checkout_steps = [
        step
        for step in relay_steps
        if isinstance(step, Mapping)
        and str(step.get("uses", "")).startswith("actions/checkout@")
    ]

    assert set(auto_merge_on) == {"workflow_run", "workflow_dispatch"}
    assert set(workflow_run_config["workflows"]) == {
        "SGLive & Voxt Auto-Merge Review Relay",
        "Lint",
        "PR description",
        "Voxt CI",
        "Mac CI",
        "Playground Test",
        "Docs Check",
    }
    assert len(checkout_steps) == 1
    checkout_with = checkout_steps[0].get("with")
    assert isinstance(checkout_with, Mapping)
    assert checkout_with.get("ref") == "main"
    assert checkout_with.get("persist-credentials") == "false"
    assert relay_workflow.get("permissions") == {}
    assert relay_checkout_steps == []


def test_process_pull_request_requires_sglive_browser_guards_for_gateway_changes() -> (
    None
):
    gateway_files = [
        ChangedFile(filename="examples/sglive/gateway/executor/browser.py"),
        ChangedFile(filename="examples/sglive/tests/test_confirm_guards.py"),
    ]
    reviews = [make_review("JiaxinD", "APPROVED", commit_id=HEAD_SHA)]
    permissions = {"JiaxinD": "write"}
    stale_playback_only_client = RecordingGitHubClient(
        pull_request=make_pull_request(
            pull_number=7005,
            reported_changed_files=len(gateway_files),
        ),
        changed_files=gateway_files,
        reviews=reviews,
        check_runs=[
            make_check("lint", check_run_id=1),
            make_check("description", check_run_id=2),
            make_check("build-docs", check_run_id=3),
            make_check("doc-style-test", check_run_id=4),
            make_check("playback-test", check_run_id=5),
        ],
        permissions=permissions,
    )
    ready_client = RecordingGitHubClient(
        pull_request=make_pull_request(
            pull_number=7005,
            reported_changed_files=len(gateway_files),
        ),
        changed_files=gateway_files,
        reviews=reviews,
        check_runs=[
            make_check("lint", check_run_id=1),
            make_check("description", check_run_id=2),
            make_check("build-docs", check_run_id=3),
            make_check("doc-style-test", check_run_id=4),
            make_check("playback-test", check_run_id=5),
            make_check("sglive-browser-guards", check_run_id=6),
            make_check("sglive-meeting-bar", check_run_id=27),
        ],
        permissions=permissions,
    )

    waiting_decision = AUTO_MERGE.process_pull_request(7005, stale_playback_only_client)
    merged_decision = AUTO_MERGE.process_pull_request(7005, ready_client)

    assert waiting_decision.status == "waiting"
    assert waiting_decision.missing_checks == (
        "sglive-browser-guards",
        "sglive-meeting-bar",
    )
    assert stale_playback_only_client.merge_calls == []
    assert merged_decision.status == "merged"
    assert ready_client.merge_calls == [
        (7005, HEAD_SHA, "[Fix][SGLive] Guard browser click (#7005)")
    ]


@pytest.mark.parametrize(
    ("status", "conclusion", "expected"),
    [("in_progress", None, "waiting"), ("completed", "failure", "blocked")],
)
def test_sglive_meeting_bar_must_pass_before_merge(
    status: str, conclusion: str | None, expected: str
) -> None:
    client = RecordingGitHubClient(
        pull_request=make_pull_request(pull_number=7005, reported_changed_files=1),
        changed_files=[ChangedFile(filename="examples/sglive/gateway/supervised.py")],
        reviews=[make_review("JiaxinD", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=[
            make_check("lint"),
            make_check("description"),
            make_check("build-docs"),
            make_check("doc-style-test"),
            make_check("playback-test"),
            make_check("sglive-browser-guards"),
            make_check("sglive-meeting-bar", status=status, conclusion=conclusion),
        ],
        permissions={"JiaxinD": "write"},
    )

    decision = AUTO_MERGE.process_pull_request(7005, client)

    assert decision.status == expected
    assert decision.missing_checks == ()
    assert client.merge_calls == []


def test_playground_test_workflow_runs_chromium_browser_guards_for_sglive_changes() -> (
    None
):
    workflow = load_yaml_mapping(PLAYGROUND_WORKFLOW_PATH)
    jobs = workflow["jobs"]
    assert isinstance(jobs, Mapping)
    playback_job = jobs["playback-test"]
    browser_guards_job = jobs["sglive-browser-guards"]
    assert isinstance(playback_job, Mapping)
    assert isinstance(browser_guards_job, Mapping)
    playback_steps = playback_job["steps"]
    guard_steps = browser_guards_job["steps"]
    assert isinstance(playback_steps, list)
    assert isinstance(guard_steps, list)
    playback_run_blocks = "\n".join(
        str(step.get("run", "")) for step in playback_steps if isinstance(step, Mapping)
    )
    guard_run_blocks = "\n".join(
        str(step.get("run", "")) for step in guard_steps if isinstance(step, Mapping)
    )

    assert (
        "git diff --quiet HEAD^1 HEAD -- examples/sglive/ .github/workflows/playground-test.yaml"
        in playback_run_blocks
    )
    assert browser_guards_job.get("needs") == ["playback-test"]
    assert (
        browser_guards_job.get("if")
        == "needs.playback-test.outputs.run_browser_guards == 'true'"
    )
    assert "playwright install --with-deps chromium" in guard_run_blocks
    assert "sync_playwright" in guard_run_blocks
    assert "set -o pipefail" in guard_run_blocks
    assert "tests/test_confirm_guards.py" in guard_run_blocks
    assert "tests/test_release_on_stop.py" in guard_run_blocks
    assert "no Chromium for Playwright" in guard_run_blocks
    assert "exit 1" in guard_run_blocks


@pytest.mark.parametrize("sglive_changed", [False, True])
def test_playground_selects_executor_and_voice_tests(
    tmp_path: Path, sglive_changed: bool
) -> None:
    """Check the executor, Sophon and delegate selections in both the smoke and expanded runs."""
    workflow = load_yaml_mapping(PLAYGROUND_WORKFLOW_PATH)
    jobs = workflow["jobs"]
    assert isinstance(jobs, Mapping)
    step = next(
        step
        for step in jobs["playback-test"]["steps"]
        if step.get("working-directory") == "examples/sglive"
    )
    script = step["run"].replace(
        "${{ steps.browser_scope.outputs.run_browser_guards }}",
        str(sglive_changed).lower(),
    )
    (tmp_path / "tests").mkdir()
    for suite in ("check", "lines", "new"):
        (tmp_path / f"tests/test_executor_{suite}.py").touch()
    voice_tests = ("tests/test_sophon.py", "tests/test_front_delegate.py")
    for path in voice_tests:
        (tmp_path / path).touch()

    # Capture the paths after Bash expands the workflow's globs.
    capture = 'pip() { :; }\npython() { printf "%s\\n" "$@"; }\n'
    selected = subprocess.run(
        ["bash", "-ec", capture + script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    executor_tests = [
        path for path in selected if path.startswith("tests/test_executor_")
    ]
    assert executor_tests == (["tests/test_executor_new.py"] if sglive_changed else [])
    for path in voice_tests:
        assert selected.count(path) == (1 if sglive_changed else 0)


def test_process_pull_request_blocks_when_latest_sglive_browser_guards_run_is_skipped() -> (
    None
):
    gateway_files = [
        ChangedFile(filename="examples/sglive/gateway/executor/browser.py"),
    ]
    client = RecordingGitHubClient(
        pull_request=make_pull_request(
            pull_number=7006,
            reported_changed_files=len(gateway_files),
        ),
        changed_files=gateway_files,
        reviews=[make_review("JiaxinD", "APPROVED", commit_id=HEAD_SHA)],
        check_runs=[
            make_check("lint", check_run_id=1),
            make_check("description", check_run_id=2),
            make_check("build-docs", check_run_id=3),
            make_check("doc-style-test", check_run_id=4),
            make_check("playback-test", check_run_id=5),
            make_check("sglive-browser-guards", check_run_id=6, conclusion="success"),
            make_check("sglive-meeting-bar", check_run_id=27),
            make_check("sglive-browser-guards", check_run_id=7, conclusion="skipped"),
        ],
        permissions={"JiaxinD": "write"},
    )

    decision = AUTO_MERGE.process_pull_request(7006, client)

    assert decision.status == "blocked"
    assert decision.failed_checks == ("sglive-browser-guards=skipped",)
    assert client.merge_calls == []
