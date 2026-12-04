# SPDX-License-Identifier: Apache-2.0
"""Invariants that keep the per-commit CI admission gate honest.

The `pull_request_target` migration (#4918-#4921) makes four promises. They are
properties of the whole system rather than of any single file, so they are easy
to break while editing one workflow:

1. Approval is scoped to a commit: a new push starts unapproved, and a status on
   one commit can never unlock another.
2. Any failure while reading approval state blocks CI instead of allowing it.
3. Only one job in the repository may hold `HF_TOKEN`, and that job must never
   check out or execute PR code.
4. Self-hosted and reusable workflows cannot be reached without the gate.

Existing tests in ``test_pr_ci_approval.py`` cover the parser, the slash command
and per-workflow wiring. This module pins the cross-workflow properties above so
a future edit to any one workflow fails here instead of silently reopening the
hole.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = REPO_ROOT / ".github/workflows"
SCRIPTS_DIR = REPO_ROOT / ".github/scripts"
PERMISSIONS_FILE = REPO_ROOT / ".github/CI_PERMISSIONS.json"

APPROVAL_CONTEXT = "ci/run-ci-approved"
APPROVAL_BOT = "github-actions[bot]"
FORK_REPO = "external-user/sglang-omni"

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

SHA_A = "a" * 40
SHA_B = "b" * 40
# A sample head SHA for run-name formatting checks; any 40 lowercase hex works.
SAMPLE_SHA = "0123456789abcdef0123456789abcdef01234567"


def load_approval_module() -> ModuleType:
    specification = importlib.util.spec_from_file_location(
        "pr_ci_approval_invariants", SCRIPTS_DIR / "pr_ci_approval.py"
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules["pr_ci_approval_invariants"] = module
    specification.loader.exec_module(module)
    return module


def load_workflow(relative_path: str) -> dict[str, object]:
    return yaml.safe_load((REPO_ROOT / relative_path).read_text(encoding="utf-8"))


def write_event(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    head_sha: str,
    head_repo: str = FORK_REPO,
    event_name: str = "pull_request_target",
    pull_number: int = 7,
) -> None:
    """Write the minimal pull_request_target payload the approval gate reads."""
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_SHA", head_sha)
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "sgl-project/sglang-omni")
    payload = {
        "pull_request": {
            "number": pull_number,
            "head": {"sha": head_sha, "repo": {"full_name": head_repo}},
            "base": {"ref": "main"},
            "user": {"login": "external-author"},
        }
    }
    event_path = directory / f"event-{head_sha[:8]}.json"
    event_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))


def status(state: str, creator: str = APPROVAL_BOT) -> dict[str, object]:
    return {"context": APPROVAL_CONTEXT, "state": state, "creator": {"login": creator}}


def approved_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    head_sha: str,
    output_name: str,
) -> str:
    """Run the gate for one commit and return its ``approved`` output value."""
    write_event(tmp_path, monkeypatch, head_sha)
    output_path = tmp_path / output_name
    module.run_check_approval(output_path)
    values = dict(
        line.split("=", 1)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    )
    assert values["head_sha"] == head_sha, (output_name, values)
    return values["approved"]


def test_approval_is_scoped_to_a_single_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_approval_module()
    statuses: dict[str, list[dict[str, object]]] = {SHA_A: [], SHA_B: []}
    monkeypatch.setattr(
        module, "fetch_commit_statuses", lambda token, repo, sha: statuses.get(sha, [])
    )
    # A fork author is never an approver, so only the commit status can approve.
    monkeypatch.setattr(module, "fetch_collaborator_permission", lambda *args: None)
    monkeypatch.setattr(module, "load_permissions_entry", lambda *args: None)

    assert approved_for(tmp_path, monkeypatch, module, SHA_A, "out-a1") == "false"

    statuses[SHA_A] = [status("success")]
    assert approved_for(tmp_path, monkeypatch, module, SHA_A, "out-a2") == "true"

    # Pushing a new commit must not inherit the previous approval.
    assert approved_for(tmp_path, monkeypatch, module, SHA_B, "out-b1") == "false"

    # A status that lives on another commit cannot unlock this one.
    assert statuses[SHA_A] and approved_for(
        tmp_path, monkeypatch, module, SHA_B, "out-b2"
    ) == "false"

    # Non-terminal or failed states never approve.
    statuses[SHA_B] = [status("pending")]
    assert approved_for(tmp_path, monkeypatch, module, SHA_B, "out-b3") == "false"
    statuses[SHA_B] = [status("failure")]
    assert approved_for(tmp_path, monkeypatch, module, SHA_B, "out-b4") == "false"


def test_approval_state_lookup_failure_never_approves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_approval_module()
    monkeypatch.setattr(module, "fetch_collaborator_permission", lambda *args: None)
    monkeypatch.setattr(module, "load_permissions_entry", lambda *args: None)

    def explode(*args: object, **kwargs: object) -> list[dict[str, object]]:
        raise RuntimeError("HTTP 500")

    monkeypatch.setattr(module, "fetch_commit_statuses", explode)
    write_event(tmp_path, monkeypatch, SHA_A)
    output_path = tmp_path / "out"

    with pytest.raises(RuntimeError):
        module.run_check_approval(output_path)

    leftover = output_path.read_text(encoding="utf-8") if output_path.exists() else ""
    assert "approved=true" not in leftover


@pytest.mark.parametrize(
    "bad_sha",
    ["abc123", "A" * 40, "a" * 39, "a" * 41, "g" * 40, "", None, 12345],
    ids=["short", "uppercase", "39-chars", "41-chars", "non-hex", "empty", "null", "int"],
)
def test_head_sha_must_be_40_lowercase_hex(bad_sha: object) -> None:
    module = load_approval_module()
    payload = {
        "pull_request": {
            "number": 7,
            "head": {"sha": bad_sha, "repo": {"full_name": FORK_REPO}},
            "user": {"login": "external-author"},
        }
    }

    with pytest.raises(RuntimeError):
        module.extract_pull_request_metadata(payload)


def test_credential_bearing_jobs_never_run_pr_code() -> None:
    credentialed: list[str] = []
    for path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(workflow, dict):
            continue
        for job_name, job in (workflow.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            if "secrets." not in yaml.safe_dump(job):
                continue
            context = f"{path.name}:{job_name}"
            credentialed.append(context)
            container = job.get("container")
            options = (
                str(container.get("options", "")) if isinstance(container, dict) else ""
            )
            assert "/data/omni-ci" not in options, context
            for step in job.get("steps") or []:
                step_with = step.get("with") if isinstance(step, dict) else None
                ref = str(step_with.get("ref", "")) if isinstance(step_with, dict) else ""
                assert "head_sha" not in ref and "exact_sha" not in ref, (context, ref)

    # Guard against a vacuous pass if the secret plumbing is ever refactored away.
    assert credentialed, "no credential-bearing job found"
    # Only the omni-ci prefetch job may hold HF_TOKEN.
    hf_token_users = [entry for entry in credentialed if entry.endswith("prefetch-weights")]
    assert hf_token_users == ["omni-ci.yaml:prefetch-weights"], hf_token_users
    # No downstream test workflow may reach for the token again.
    occurrences = sum(
        (REPO_ROOT / name).read_text(encoding="utf-8").count("secrets.HF_TOKEN")
        for name in ENTRY_WORKFLOWS + REUSABLE_WORKFLOWS
    )
    assert occurrences == 1, occurrences


@pytest.mark.parametrize("relative_path", REUSABLE_WORKFLOWS)
def test_reusable_workflows_cannot_be_triggered_directly(relative_path: str) -> None:
    workflow = load_workflow(relative_path)
    triggers = workflow.get(True) or workflow.get("on")

    # A reusable workflow that also listens to pull_request* would run PR code on
    # self-hosted runners with no preflight and therefore no approval check.
    assert set(triggers) == {"workflow_call"}, (relative_path, sorted(triggers))


def test_self_hosted_container_images_are_digest_pinned() -> None:
    image_pattern = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
    pinned = 0
    for path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(workflow, dict):
            continue
        for job_name, job in (workflow.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            if "self-hosted" not in str(job.get("runs-on", "")):
                continue
            container = job.get("container")
            if not isinstance(container, dict):
                continue
            image = str(container.get("image", ""))
            assert image_pattern.match(image), (path.name, job_name, image)
            pinned += 1

    assert pinned >= 10, pinned


@pytest.mark.parametrize("relative_path", ENTRY_WORKFLOWS)
def test_preflight_runs_approval_before_the_lint_gate(relative_path: str) -> None:
    steps = load_workflow(relative_path)["jobs"]["preflight"]["steps"]
    names = [str(step.get("name")) for step in steps if isinstance(step, dict)]
    for required in (
        "Check PR CI approval",
        "Skip unapproved PR",
        "Check PR lint and mergeability",
    ):
        assert required in names, (relative_path, names)

    # Linting an unapproved PR would run PR-supplied code before the gate.
    assert names.index("Check PR CI approval") < names.index("Skip unapproved PR")
    assert names.index("Skip unapproved PR") < names.index(
        "Check PR lint and mergeability"
    )


def test_run_name_matches_the_cancel_workflow_parser() -> None:
    cancel_text = (WORKFLOWS_DIR / "cancel-pr-workflow-on-merge.yaml").read_text(
        encoding="utf-8"
    )
    # The parser keys on a 40-hex head SHA, not on a display name.
    assert r"(?<headSha>[0-9a-f]{40})" in cancel_text

    managed = dict(
        re.findall(r"'(\.github/workflows/[\w.-]+)': '([^']+)'", cancel_text)
    )
    title_pattern = re.compile(r"\(PR #(?P<pr>\d+) @ (?P<sha>[0-9a-f]{40})\)$")

    for relative_path in ENTRY_WORKFLOWS:
        workflow = load_workflow(relative_path)
        run_name = str(workflow["run-name"])
        assert "(PR #{0} @ {1})" in run_name, relative_path
        # Formatting with head.sha is what lets the cancel job match a commit;
        # github.sha would be the base commit and miss every time.
        assert "github.event.pull_request.head.sha" in run_name, relative_path
        assert "github.event.pull_request.number" in run_name, relative_path
        assert managed[relative_path] == workflow["name"], relative_path

        rendered = f"{workflow['name']} (PR #42 @ {SAMPLE_SHA})"
        match = title_pattern.search(rendered)
        assert match is not None
        assert match.group("sha") == SAMPLE_SHA


def test_ci_permissions_file_is_strict() -> None:
    raw = PERMISSIONS_FILE.read_text(encoding="utf-8")
    key_lists: list[list[str]] = []

    def record(pairs: list[tuple[str, object]]) -> dict[str, object]:
        key_lists.append([key for key, _ in pairs])
        return dict(pairs)

    data = json.loads(raw, object_pairs_hook=record)

    # The outermost object is built last, so its duplicate keys are the last entry.
    top_level_keys = key_lists[-1]
    assert len(top_level_keys) == len(set(top_level_keys)), top_level_keys
    assert data, "CI_PERMISSIONS.json must not be empty"

    allowed_fields = {"can_tag_run_ci_label", "can_rerun_failed_ci", "reason"}
    login_pattern = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
    for login, entry in data.items():
        assert login_pattern.match(login), login
        assert isinstance(entry, dict), login
        assert set(entry) <= allowed_fields, (login, sorted(entry))
        assert isinstance(entry.get("can_tag_run_ci_label"), bool), login
        assert isinstance(entry.get("can_rerun_failed_ci"), bool), login
        assert str(entry.get("reason", "")).strip(), login


def test_approval_context_string_is_shared_by_writer_and_reader() -> None:
    module = load_approval_module()
    handler_text = (REPO_ROOT / "scripts/ci/utils/slash_command_handler.py").read_text(
        encoding="utf-8"
    )

    # Renaming either side silently disables every existing approval, so the
    # writer must import the constant instead of restating the string.
    assert module.APPROVAL_CONTEXT == APPROVAL_CONTEXT
    assert "from pr_ci_approval import" in handler_text
    assert "APPROVAL_CONTEXT," in handler_text
    assert APPROVAL_CONTEXT not in handler_text.split("from pr_ci_approval import")[0]
    assert APPROVAL_BOT in module.APPROVAL_CREATOR
