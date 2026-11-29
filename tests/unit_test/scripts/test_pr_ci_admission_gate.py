# SPDX-License-Identifier: Apache-2.0
"""Tests for the pull_request_target CI admission gate workflow and script."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Callable

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / ".github/scripts/pr_ci_admission_gate.py"
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/pr-ci-admission-gate.yaml"

SPEC = importlib.util.spec_from_file_location("pr_ci_admission_gate", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
# note (0xtoward): Register module before exec_module so annotations and future imports resolve cleanly.
sys.modules[SPEC.name] = GATE
SPEC.loader.exec_module(GATE)

BASE_SHA = "b" * 40
NEW_MAIN_SHA = "e" * 40
HEAD_SHA = "a" * 40
BASE_TREE_SHA = "c" * 40
HEAD_TREE_SHA = "d" * 40
BLOB_SHA = "4" * 40
SHA_REF_PATTERN = re.compile(r"^[^@]+@[0-9a-f]{40}$")
EXPECTED_ACTIONS = {
    "actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd",
    "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065",
    "actions/github-script@ed597411d8f924073f98dfc5c65a23a2325f34cd",
}


def make_pull(
    base_ref: str = "main",
    base_sha: str = BASE_SHA,
    head_sha: str = HEAD_SHA,
    changed_files: int = 1,
) -> dict[str, object]:
    return {
        "base": {"ref": base_ref, "sha": base_sha},
        "head": {"sha": head_sha},
        "changed_files": changed_files,
    }


def make_compare(
    *files: str | tuple[str, ...],
    include_merge_base: bool = True,
) -> dict[str, object]:
    entries = []
    for file_spec in files:
        if isinstance(file_spec, str):
            entries.append({"filename": file_spec, "status": "added", "sha": BLOB_SHA})
        else:
            entry: dict[str, object] = {
                "filename": file_spec[0],
                "status": file_spec[1],
                "sha": BLOB_SHA,
            }
            if len(file_spec) == 3:
                entry["previous_filename"] = file_spec[2]
            else:
                pass
            entries.append(entry)
    payload: dict[str, object] = {"files": entries}
    if include_merge_base:
        payload["merge_base_commit"] = {"commit": {"tree": {"sha": BASE_TREE_SHA}}}
    else:
        pass
    return payload


def make_tree(*entries: str | tuple[str, ...]) -> dict[str, dict[str, object]]:
    nodes = [
        (
            {
                "path": tree_entry,
                "mode": "100644",
                "type": "blob",
                "sha": BLOB_SHA,
            }
            if isinstance(tree_entry, str)
            else {
                "path": tree_entry[0],
                "mode": tree_entry[1],
                "type": tree_entry[2] if len(tree_entry) > 2 else "blob",
                "sha": BLOB_SHA,
            }
        )
        for tree_entry in entries
    ]
    return {f"{HEAD_TREE_SHA}?recursive=1": {"truncated": False, "tree": nodes}}


def make_snapshot_fetcher(
    pull_data: dict[str, object] | list[dict[str, object]],
    compare_data: dict[str, object] | None = None,
    trees: dict[str, dict[str, object]] | None = None,
) -> tuple[Callable[[str], object], list[str]]:
    requested_paths: list[str] = []
    compare_map = compare_data if compare_data is not None else {}
    tree_map = trees if trees is not None else {}
    pull_state_index = 0

    def fetch_json(api_path: str) -> object:
        nonlocal pull_state_index
        requested_paths.append(api_path)
        if api_path.startswith("/pulls/"):
            if isinstance(pull_data, list):
                current = pull_data[min(pull_state_index, len(pull_data) - 1)]
                pull_state_index += 1
                return current
            else:
                return pull_data
        elif api_path.startswith("/compare/"):
            return compare_map
        elif api_path == f"/git/commits/{HEAD_SHA}":
            return {"sha": HEAD_SHA, "tree": {"sha": HEAD_TREE_SHA}}
        elif api_path in (f"/git/commits/{BASE_SHA}", f"/git/commits/{NEW_MAIN_SHA}"):
            return {"sha": BASE_SHA, "tree": {"sha": BASE_TREE_SHA}}
        elif api_path.startswith("/git/trees/"):
            tree_key = api_path.removeprefix("/git/trees/")
            if tree_key in tree_map:
                return tree_map[tree_key]
            else:
                return tree_map[tree_key.split("?", 1)[0]]
        else:
            raise AssertionError(f"Unexpected JSON API request: {api_path}")

    return fetch_json, requested_paths


def run_gate(
    pull_data: dict[str, object] | list[dict[str, object]],
    compare_data: dict[str, object] | None = None,
    trees: dict[str, dict[str, object]] | None = None,
    *,
    base_ref: str = "main",
    same_repository: bool = False,
) -> tuple[str, list[str], list[str]]:
    fetch_json, requested = make_snapshot_fetcher(pull_data, compare_data, trees=trees)
    outcome, categories = GATE.evaluate_pull_request(
        pull_number=11,
        base_ref=base_ref,
        head_sha=HEAD_SHA,
        same_repository=same_repository,
        fetch_json=fetch_json,
    )
    return outcome, categories, requested


def test_workflow_enforces_minimal_permissions_idempotent_notify_and_pinned_actions() -> (
    None
):
    workflow_text = WORKFLOW_PATH.read_text(encoding="utf-8")

    workflow = yaml.safe_load(workflow_text)
    on_block = workflow.get("on", workflow.get(True))
    evaluate_job = workflow["jobs"]["evaluate"]
    notify_job = workflow["jobs"]["notify-maintainers"]
    verdict_job = workflow["jobs"]["admission-gate"]

    assert "pull_request_target" in on_block
    assert workflow.get("permissions") == {}
    assert workflow["concurrency"]["cancel-in-progress"] is True
    assert "head.repo.full_name != github.repository" in evaluate_job["if"]
    assert evaluate_job["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert evaluate_job["outputs"]["outcome"] == "${{ steps.gate.outputs.outcome }}"
    assert notify_job["name"] == "Sync Review Notice"
    assert notify_job["needs"] == ["evaluate"]
    assert notify_job["permissions"] == {"pull-requests": "write"}
    for expression in (
        "result == 'success'",
        "outcome == 'blocked'",
        "outcome == 'passed'",
    ):
        assert expression in notify_job["if"]
    assert verdict_job["name"] == "CI Admission Gate"
    assert verdict_job["needs"] == ["evaluate"]
    assert (
        verdict_job["if"]
        == "(success() || failure()) && needs.evaluate.result != 'skipped'"
    )
    assert verdict_job["permissions"] == {}
    assert len(verdict_job["steps"]) == 1
    assert verdict_job["steps"][0]["env"] == {
        "EVALUATE_RESULT": "${{ needs.evaluate.result }}",
        "GATE_OUTCOME": "${{ needs.evaluate.outputs.outcome }}",
    }

    for step in notify_job["steps"]:
        uses = step.get("uses", "")
        assert not uses.startswith("actions/checkout")
        if uses.startswith("actions/github-script@"):
            assert f"{uses} # v8.0.0" in workflow_text
            assert step.get("env") == {
                "GATE_OUTCOME": "${{ needs.evaluate.outputs.outcome }}"
            }
            script = step["with"]["script"]
            assert "${{" not in script
            for token in (
                "@fengxiaohu @0xtoward",
                "startsWith(marker)",
                "existing.body === blockedBody",
                'outcome === "passed"',
                "existing.body !== passedBody",
                "CI Admission Gate Passed",
            ):
                assert token in script
        else:
            pass

    for step in evaluate_job["steps"]:
        uses = step.get("uses")
        if uses is not None:
            assert SHA_REF_PATTERN.match(uses) and uses in EXPECTED_ACTIONS
            if uses.startswith("actions/checkout@"):
                checkout_with = step.get("with", {})
                assert checkout_with.get("repository") == "${{ github.repository }}"
                assert checkout_with.get("persist-credentials") is False
                assert checkout_with.get("ref") is None
            else:
                pass
        else:
            assert step.get("id") == "gate"
            assert step.get("continue-on-error") is True
            assert step.get("run") == "python3 .github/scripts/pr_ci_admission_gate.py"


@pytest.mark.parametrize(
    ("raw_path", "expected_reason"),
    [
        (".github/workflows/hack.yaml", "outside_allowlist"),
        (".github/scripts/resolve_ci_labels.py", "outside_allowlist"),
        (".github/actions/omni-setup/action.yml", "outside_allowlist"),
        ("scripts/ci/foo.py", "outside_allowlist"),
        ("docker/Dockerfile", "outside_allowlist"),
        ("sglang_omni_router/src/main.rs", "outside_allowlist"),
        ("pyproject.toml", "outside_allowlist"),
        ("install.sh", "outside_allowlist"),
        (".pre-commit-config.yaml", "outside_allowlist"),
        ("../escape.py", "invalid_path"),
        ("/etc/passwd", "invalid_path"),
        ("sglang_omni\\evil.py", "invalid_path"),
        ("sglang_omni/../.github/x.yaml", "invalid_path"),
        ("tests/unit_test/Conftest.py", "protected_path"),
        ("sglang_omni_mlx/native/CMakeLists.txt", "protected_path"),
        ("Voxt/scripts/test-shard.sh", "protected_path"),
        ("Voxt/go.mod", "protected_path"),
        ("Voxt/helper/Package.swift", "protected_path"),
        ("playground/package.json", "protected_path"),
        ("tests/requirements-dev.txt", "protected_path"),
        ("sglang_omni/.github/helper.py", "protected_path"),
        ("docs/.gitattributes", "protected_path"),
        ("docs/serve.sh", "disallowed_extension"),
        ("sglang_omni/foo.pth", "disallowed_extension"),
        ("sglang_omni/libbad.so", "disallowed_extension"),
        ("examples/demo.ipynb", "disallowed_extension"),
        ("benchmarks/run_tool", "disallowed_extension"),
    ],
)
def test_classify_touched_path_blocks_sensitive_and_untrusted_paths(
    raw_path: str, expected_reason: str
) -> None:
    reason = GATE.classify_touched_path(raw_path)

    assert reason == expected_reason


@pytest.mark.parametrize(
    "raw_path",
    [
        "README.md",
        "CONTRIBUTING.md",
        "sglang_omni/models/qwen.py",
        "sglang_omni/models/qwen.pyi",
        "tests/unit_test/test_foo.py",
        "docs/guide.md",
        "Voxt/main.go",
        "sglang_omni_mlx/native/runtime.cc",
        "playground/cascade/frontend/orb/app.test.mjs",
        "Voxt/third_party/mygo-patches/0023-updater-status.patch",
        "Voxt/third_party/mygo/VOXTNEW-VENDORED",
        "Voxt/NOTICE",
        "benchmarks/c3/LICENSE",
        "benchmarks/c3/COPYING",
        "tests/data/sample.golden",
        "docs/page.tmpl",
        "Voxt/shader.hlsl",
    ],
)
def test_classify_touched_path_allows_standard_implementation_paths(
    raw_path: str,
) -> None:
    reason = GATE.classify_touched_path(raw_path)

    assert reason is None


@pytest.mark.parametrize(
    ("association", "is_fork", "full_name", "expected_same_repo"),
    [
        ("COLLABORATOR", False, "sgl-project/sglang-omni", True),
        ("OWNER", True, "owner/sglang-omni", False),
        ("MEMBER", True, "member/sglang-omni", False),
        ("COLLABORATOR", True, "collab/sglang-omni", False),
        ("NONE", True, "anon/sglang-omni", False),
        ("NONE", True, "sgl-project/sglang-omni", False),
    ],
)
def test_is_same_repository_pr_only_exempts_non_fork_base_repo_branches(
    association: str, is_fork: bool, full_name: str, expected_same_repo: bool
) -> None:
    pull_request = {
        "author_association": association,
        "head": {"repo": {"fork": is_fork, "full_name": full_name}},
    }

    same_repository = GATE.is_same_repository_pr(
        pull_request=pull_request, repo="sgl-project/sglang-omni"
    )

    assert same_repository is expected_same_repo
    assert not GATE.is_same_repository_pr(
        pull_request={"author_association": "OWNER", "head": "not-a-dict"},
        repo="sgl-project/sglang-omni",
    )
    assert not GATE.is_same_repository_pr(
        pull_request={"author_association": "OWNER", "head": {"repo": None}},
        repo="sgl-project/sglang-omni",
    )


def test_evaluate_pull_request_exempts_same_repository_without_snapshot_calls() -> None:
    result = run_gate({}, same_repository=True)

    assert result == ("passed", [], [])


def test_evaluate_pull_request_audits_pinned_fork_snapshot_and_passes_clean_pr() -> (
    None
):
    path = "sglang_omni/models/clean.py"

    outcome, categories, requested = run_gate(
        make_pull(), make_compare(path), make_tree(path)
    )

    assert (outcome, categories) == ("passed", [])
    assert f"/compare/{BASE_SHA}...{HEAD_SHA}?per_page=1" in requested


def test_evaluate_pull_request_passes_when_main_advances_mid_run() -> None:
    path = "sglang_omni/models/clean.py"

    outcome, categories, requested = run_gate(
        [make_pull(base_sha=NEW_MAIN_SHA), make_pull(base_sha="9" * 40)],
        make_compare(path),
        make_tree(path),
    )

    assert (outcome, categories) == ("passed", [])
    assert f"/compare/{NEW_MAIN_SHA}...{HEAD_SHA}?per_page=1" in requested


@pytest.mark.parametrize(
    ("filename", "expected_outcome", "expected_categories"),
    [
        ("docs/guide.md", "passed", []),
        (".github/workflows/omni-ci.yaml", "blocked", ["outside_allowlist"]),
    ],
)
def test_evaluate_pull_request_audits_non_default_base_branch_against_live_base(
    filename: str, expected_outcome: str, expected_categories: list[str]
) -> None:
    outcome, categories, requested = run_gate(
        make_pull(base_ref="release/v1"),
        make_compare(filename),
        make_tree(filename),
        base_ref="release/v1",
    )

    assert (outcome, categories) == (expected_outcome, expected_categories)
    assert f"/compare/{BASE_SHA}...{HEAD_SHA}?per_page=1" in requested


def test_evaluate_pull_request_marks_superseded_when_non_default_base_retargeted_to_main() -> (
    None
):
    result = run_gate(make_pull(base_ref="main"), base_ref="ASR_eval")

    assert result == ("superseded", ["base_ref_changed"], ["/pulls/11"])


def test_evaluate_pull_request_allows_large_clean_pr_above_fifty_files() -> None:
    paths = [f"docs/file_{index}.md" for index in range(60)]

    outcome, categories, _ = run_gate(
        make_pull(changed_files=len(paths)), make_compare(*paths), make_tree(*paths)
    )

    assert (outcome, categories) == ("passed", [])


def test_evaluate_pull_request_resolves_truncated_recursive_tree_via_subtrees() -> None:
    directory_tree_sha = "e" * 40
    trees = {
        f"{HEAD_TREE_SHA}?recursive=1": {"truncated": True, "tree": []},
        HEAD_TREE_SHA: {
            "truncated": False,
            "tree": [
                {
                    "path": "docs",
                    "mode": "040000",
                    "type": "tree",
                    "sha": directory_tree_sha,
                }
            ],
        },
        directory_tree_sha: {
            "truncated": False,
            "tree": [
                {
                    "path": "link.md",
                    "mode": "120000",
                    "type": "blob",
                    "sha": BLOB_SHA,
                }
            ],
        },
    }

    outcome, categories, _ = run_gate(make_pull(), make_compare("docs/link.md"), trees)

    assert outcome == "blocked"
    assert "symlink_change" in categories


@pytest.mark.parametrize(
    ("path", "mode", "entry_type", "expected_category"),
    [
        ("docs/secret.md", "120000", "blob", "symlink_change"),
        ("examples/sub.md", "160000", "commit", "submodule_change"),
        ("examples/tool.py", "100755", "blob", "executable_mode_change"),
        ("Voxt/NOTICE", "100755", "blob", "executable_mode_change"),
        ("benchmarks/c3/LICENSE", "120000", "blob", "symlink_change"),
    ],
)
def test_evaluate_pull_request_blocks_malicious_git_tree_modes(
    path: str, mode: str, entry_type: str, expected_category: str
) -> None:
    outcome, categories, _ = run_gate(
        make_pull(), make_compare(path), make_tree((path, mode, entry_type))
    )

    assert outcome == "blocked"
    assert expected_category in categories


@pytest.mark.parametrize(
    ("pull_data", "compare_data", "trees", "expected_outcome", "expected_category"),
    [
        (make_pull(head_sha="f" * 40), {}, {}, "superseded", "head_sha_mismatch"),
        (
            [make_pull(), make_pull(head_sha="f" * 40)],
            make_compare("docs/ok.md"),
            make_tree("docs/ok.md"),
            "superseded",
            "head_sha_mismatch",
        ),
        (
            [make_pull(), make_pull(base_ref="feature-x")],
            make_compare("docs/ok.md"),
            make_tree("docs/ok.md"),
            "superseded",
            "base_ref_changed",
        ),
        (
            make_pull(changed_files=350),
            make_compare(
                *(f"docs/file_{index}.md" for index in range(300)),
                include_merge_base=False,
            ),
            {},
            "blocked",
            "snapshot_mismatch",
        ),
        (
            make_pull(changed_files=2),
            make_compare("sglang_omni/a.py", include_merge_base=False),
            {},
            "blocked",
            "snapshot_mismatch",
        ),
        (
            make_pull(),
            make_compare("examples/sub"),
            {},
            "blocked",
            "disallowed_extension",
        ),
        (
            make_pull(changed_files=2),
            make_compare("docs/Guide.md", "docs/guide.md"),
            {},
            "blocked",
            "case_collision",
        ),
        (
            make_pull(),
            make_compare(("docs/empty.md", "renamed")),
            {},
            "blocked",
            "snapshot_mismatch",
        ),
        (
            make_pull(),
            make_compare(
                ("docs/moved.md", "renamed", ".github/workflows/omni-ci.yaml")
            ),
            {},
            "blocked",
            "outside_allowlist",
        ),
    ],
)
def test_evaluate_pull_request_fails_closed_on_snapshot_and_tree_anomalies(
    pull_data: dict[str, object] | list[dict[str, object]],
    compare_data: dict[str, object],
    trees: dict[str, dict[str, object]],
    expected_outcome: str,
    expected_category: str,
) -> None:
    outcome, categories, _ = run_gate(pull_data, compare_data, trees)

    assert outcome == expected_outcome
    assert expected_category in categories


@pytest.mark.parametrize(
    ("association", "filename", "live_head_sha", "expected_exit", "expected_outcome"),
    [
        ("NONE", ".github/workflows/omni-ci.yaml", HEAD_SHA, 1, "blocked"),
        ("MEMBER", ".github/workflows/omni-ci.yaml", HEAD_SHA, 1, "blocked"),
        ("NONE", "docs/guide.md", "f" * 40, 1, "superseded"),
        ("NONE", "docs/guide.md", HEAD_SHA, 0, "passed"),
    ],
)
def test_main_writes_github_output_and_sanitized_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    association: str,
    filename: str,
    live_head_sha: str,
    expected_exit: int,
    expected_outcome: str,
) -> None:
    event_file = tmp_path / "event.json"
    output_file = tmp_path / "github_output"
    event_file.write_text(
        json.dumps(
            {
                "repository": {"default_branch": "main"},
                "pull_request": {
                    "number": 99,
                    "author_association": association,
                    "user": {"login": "ext"},
                    "base": {"ref": "main", "sha": BASE_SHA},
                    "head": {
                        "sha": HEAD_SHA,
                        "repo": {"fork": True, "full_name": "ext/sglang-omni"},
                    },
                },
                "sender": {"login": "ext"},
            }
        ),
        encoding="utf-8",
    )
    status = "modified" if filename.startswith(".github/") else "added"
    fetch_json, _ = make_snapshot_fetcher(
        make_pull(head_sha=live_head_sha),
        make_compare((filename, status)),
        make_tree(filename),
    )
    for env_name, env_value in {
        "GITHUB_EVENT_NAME": "pull_request_target",
        "GITHUB_TOKEN": "dummy-token",
        "GITHUB_REPOSITORY": "sgl-project/sglang-omni",
        "GITHUB_EVENT_PATH": str(event_file),
        "GITHUB_OUTPUT": str(output_file),
    }.items():
        monkeypatch.setenv(env_name, env_value)
    monkeypatch.setattr(
        GATE, "github_get_json", lambda token, repo, api_path: fetch_json(api_path)
    )

    exit_code = GATE.main()
    captured = capsys.readouterr()

    assert exit_code == expected_exit
    assert f"outcome={expected_outcome}" in output_file.read_text(encoding="utf-8")
    assert "omni-ci.yaml" not in captured.err
    assert "outside_allowlist" not in captured.err
