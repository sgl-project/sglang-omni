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
    *,
    author_association: str = "NONE",
    author_login: str = "ext",
    author_id: int = 1001,
    author_type: str = "User",
) -> dict[str, object]:
    return {
        "base": {"ref": base_ref, "sha": base_sha},
        "head": {"sha": head_sha},
        "changed_files": changed_files,
        "author_association": author_association,
        "user": {"login": author_login, "id": author_id, "type": author_type},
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
    collaborator_permissions: dict[str, dict[str, object] | Exception] | None = None,
) -> tuple[Callable[[str], object], list[str]]:
    requested_paths: list[str] = []
    compare_map = compare_data if compare_data is not None else {}
    tree_map = trees if trees is not None else {}
    permission_map = (
        collaborator_permissions if collaborator_permissions is not None else {}
    )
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
        elif api_path.startswith("/collaborators/") and api_path.endswith(
            "/permission"
        ):
            login = api_path.removeprefix("/collaborators/").removesuffix("/permission")
            if login not in permission_map:
                raise GATE.MetadataFetchError(status_code=404)
            else:
                entry = permission_map[login]
                if isinstance(entry, Exception):
                    raise entry
                else:
                    return entry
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
    collaborator_permissions: dict[str, dict[str, object] | Exception] | None = None,
) -> tuple[str, list[str], list[str], list[str]]:
    fetch_json, requested = make_snapshot_fetcher(
        pull_data,
        compare_data,
        trees=trees,
        collaborator_permissions=collaborator_permissions,
    )
    result = GATE.evaluate_pull_request(
        pull_number=11,
        base_ref=base_ref,
        head_sha=HEAD_SHA,
        same_repository=same_repository,
        fetch_json=fetch_json,
    )
    return (
        result.outcome,
        list(result.categories),
        list(result.flagged_paths),
        requested,
    )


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
    assert evaluate_job["outputs"] == {
        "outcome": "${{ steps.gate.outputs.outcome }}",
        "categories": "${{ steps.gate.outputs.categories }}",
        "paths_json": "${{ steps.gate.outputs.paths_json }}",
        "total_flagged_paths": "${{ steps.gate.outputs.total_flagged_paths }}",
    }
    assert notify_job["name"] == "Sync Review Notice"
    assert notify_job["needs"] == ["evaluate"]
    assert notify_job["permissions"] == {"pull-requests": "write"}
    for expression in (
        "result == 'success'",
        "outcome == 'review_required'",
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
    verdict_run = verdict_job["steps"][0]["run"]
    assert 'GATE_OUTCOME}" = "review_required"' in verdict_run
    assert "::warning::" in verdict_run
    assert verdict_run.count("exit 1") == 2

    for step in notify_job["steps"]:
        uses = step.get("uses", "")
        assert not uses.startswith("actions/checkout")
        if uses.startswith("actions/github-script@"):
            assert f"{uses} # v8.0.0" in workflow_text
            assert step.get("env") == {
                "GATE_OUTCOME": "${{ needs.evaluate.outputs.outcome }}",
                "GATE_CATEGORIES": "${{ needs.evaluate.outputs.categories }}",
                "GATE_PATHS_JSON": "${{ needs.evaluate.outputs.paths_json }}",
                "GATE_TOTAL_FLAGGED_PATHS": "${{ needs.evaluate.outputs.total_flagged_paths }}",
            }
            script = step["with"]["script"]
            assert "${{" not in script
            for token in (
                "@fengxiaohu @0xtoward @stevejake007",
                "GATE_PATHS_JSON",
                "Reasons:",
                "Flagged paths",
                "startsWith(marker)",
                "existing.body === reviewRequiredBody",
                'outcome === "passed"',
                "existing.body !== passedBody",
                "CI Admission Gate Cleared",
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
        ("docs/conf.py", "protected_path"),
        ("docs/deploy.py", "protected_path"),
        ("docs/extensions/helper.py", "protected_path"),
        ("sglang_omni/CMakeLists.txt", "protected_path"),
        ("playground/package.json", "protected_path"),
        ("tests/requirements-dev.txt", "protected_path"),
        ("sglang_omni/.github/helper.py", "protected_path"),
        ("docs/.gitattributes", "protected_path"),
        ("docs/.gitignore", "protected_path"),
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
        ".gitignore",
        "sglang_omni/models/qwen.py",
        "sglang_omni/models/qwen.pyi",
        "tests/unit_test/test_foo.py",
        "docs/guide.md",
        "Voxt/main.go",
        "Voxt/scripts/test-shard.sh",
        "Voxt/go.mod",
        "Voxt/helper/Package.swift",
        "sglang_omni_mlx/native/runtime.cc",
        "sglang_omni_mlx/native/CMakeLists.txt",
        "sglang_omni_mlx/native/ci/provision.py",
        "sglang_omni_mlx/native/ci/golden/qwen3-asr-1.7b-8bit.json",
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

    assert result == ("passed", [], [], [])


@pytest.mark.parametrize(
    ("association", "permission", "user_type", "pull_user_id", "perm_user_id"),
    [
        ("OWNER", "admin", "User", 42, 42),
        ("MEMBER", "write", "User", 43, 43),
        ("COLLABORATOR", "maintain", "User", 44, 44),
    ],
)
def test_evaluate_pull_request_exempts_human_write_collaborator_authors(
    association: str,
    permission: str,
    user_type: str,
    pull_user_id: int,
    perm_user_id: int,
) -> None:
    pull_data = make_pull(
        author_association=association,
        author_login="maint",
        author_id=pull_user_id,
        author_type=user_type,
    )
    permissions = {"maint": {"permission": permission, "user": {"id": perm_user_id}}}

    outcome, categories, flagged_paths, requested = run_gate(
        pull_data,
        collaborator_permissions=permissions,
    )

    assert (outcome, categories, flagged_paths) == ("passed", [], [])
    assert not any(path.startswith("/compare/") for path in requested)


@pytest.mark.parametrize(
    ("association", "permission_entry", "user_type", "pull_user_id"),
    [
        ("COLLABORATOR", {"permission": "read", "user": {"id": 50}}, "User", 50),
        ("MEMBER", {"permission": "write", "user": {"id": 51}}, "Bot", 51),
        ("COLLABORATOR", {"permission": "write", "user": {"id": 999}}, "User", 52),
        ("COLLABORATOR", None, "User", 53),
    ],
)
def test_evaluate_pull_request_does_not_exempt_untrusted_or_read_only_collaborators(
    association: str,
    permission_entry: dict[str, object] | None,
    user_type: str,
    pull_user_id: int,
) -> None:
    pull_data = make_pull(
        author_association=association,
        author_login="candidate",
        author_id=pull_user_id,
        author_type=user_type,
    )
    permissions: dict[str, dict[str, object] | Exception] = {}
    if permission_entry is not None:
        permissions["candidate"] = permission_entry
    else:
        pass
    path = ".github/workflows/omni-ci.yaml"

    outcome, categories, flagged_paths, _ = run_gate(
        pull_data,
        make_compare((path, "modified")),
        make_tree(path),
        collaborator_permissions=permissions,
    )

    assert outcome == "review_required"
    assert categories == ["outside_allowlist"]
    assert flagged_paths == [path]


def test_evaluate_pull_request_fails_closed_when_collaborator_permission_check_errors() -> (
    None
):
    pull_data = make_pull(
        author_association="COLLABORATOR",
        author_login="maint",
        author_id=60,
        author_type="User",
    )
    permissions: dict[str, dict[str, object] | Exception] = {
        "maint": GATE.MetadataFetchError(status_code=500, request_id="req-500")
    }

    with pytest.raises(GATE.MetadataFetchError, match="status=500, request_id=req-500"):
        run_gate(pull_data, collaborator_permissions=permissions)


def test_evaluate_pull_request_never_exempts_superseded_write_collaborator_pr() -> None:
    pull_data = make_pull(
        head_sha="f" * 40,
        author_association="MEMBER",
        author_login="maint",
        author_id=70,
        author_type="User",
    )
    permissions = {"maint": {"permission": "write", "user": {"id": 70}}}

    result = run_gate(pull_data, collaborator_permissions=permissions)

    assert result == ("superseded", ["head_sha_mismatch"], [], ["/pulls/11"])


def test_evaluate_pull_request_audits_pinned_fork_snapshot_and_passes_clean_pr() -> (
    None
):
    path = "sglang_omni/models/clean.py"

    outcome, categories, flagged_paths, requested = run_gate(
        make_pull(), make_compare(path), make_tree(path)
    )

    assert (outcome, categories, flagged_paths) == ("passed", [], [])
    assert f"/compare/{BASE_SHA}...{HEAD_SHA}?per_page=1" in requested


def test_evaluate_pull_request_passes_when_main_advances_mid_run() -> None:
    path = "sglang_omni/models/clean.py"

    outcome, categories, flagged_paths, requested = run_gate(
        [make_pull(base_sha=NEW_MAIN_SHA), make_pull(base_sha="9" * 40)],
        make_compare(path),
        make_tree(path),
    )

    assert (outcome, categories, flagged_paths) == ("passed", [], [])
    assert f"/compare/{NEW_MAIN_SHA}...{HEAD_SHA}?per_page=1" in requested


@pytest.mark.parametrize(
    ("filename", "expected_outcome", "expected_categories", "expected_flagged"),
    [
        ("docs/guide.md", "passed", [], []),
        (
            ".github/workflows/omni-ci.yaml",
            "review_required",
            ["outside_allowlist"],
            [".github/workflows/omni-ci.yaml"],
        ),
    ],
)
def test_evaluate_pull_request_audits_non_default_base_branch_against_live_base(
    filename: str,
    expected_outcome: str,
    expected_categories: list[str],
    expected_flagged: list[str],
) -> None:
    outcome, categories, flagged_paths, requested = run_gate(
        make_pull(base_ref="release/v1"),
        make_compare(filename),
        make_tree(filename),
        base_ref="release/v1",
    )

    assert (outcome, categories, flagged_paths) == (
        expected_outcome,
        expected_categories,
        expected_flagged,
    )
    assert f"/compare/{BASE_SHA}...{HEAD_SHA}?per_page=1" in requested


def test_evaluate_pull_request_marks_superseded_when_non_default_base_retargeted_to_main() -> (
    None
):
    result = run_gate(make_pull(base_ref="main"), base_ref="ASR_eval")

    assert result == ("superseded", ["base_ref_changed"], [], ["/pulls/11"])


def test_evaluate_pull_request_allows_large_clean_pr_above_fifty_files() -> None:
    paths = [f"docs/file_{index}.md" for index in range(60)]

    outcome, categories, flagged_paths, _ = run_gate(
        make_pull(changed_files=len(paths)), make_compare(*paths), make_tree(*paths)
    )

    assert (outcome, categories, flagged_paths) == ("passed", [], [])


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

    outcome, categories, flagged_paths, _ = run_gate(
        make_pull(), make_compare("docs/link.md"), trees
    )

    assert outcome == "review_required"
    assert "symlink_change" in categories
    assert flagged_paths == ["docs/link.md"]


@pytest.mark.parametrize(
    ("path", "mode", "entry_type", "expected_category"),
    [
        ("docs/secret.md", "120000", "blob", "symlink_change"),
        (".gitignore", "120000", "blob", "symlink_change"),
        ("examples/sub.md", "160000", "commit", "submodule_change"),
        ("examples/tool.py", "100755", "blob", "executable_mode_change"),
        ("benchmarks/c3/NOTICE", "100755", "blob", "executable_mode_change"),
        ("benchmarks/c3/LICENSE", "120000", "blob", "symlink_change"),
    ],
)
def test_evaluate_pull_request_blocks_malicious_git_tree_modes(
    path: str, mode: str, entry_type: str, expected_category: str
) -> None:
    outcome, categories, flagged_paths, _ = run_gate(
        make_pull(), make_compare(path), make_tree((path, mode, entry_type))
    )

    assert outcome == "review_required"
    assert expected_category in categories
    assert flagged_paths == [path]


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
            "review_required",
            "snapshot_mismatch",
        ),
        (
            make_pull(changed_files=2),
            make_compare("sglang_omni/a.py", include_merge_base=False),
            {},
            "review_required",
            "snapshot_mismatch",
        ),
        (
            make_pull(),
            make_compare("examples/sub"),
            {},
            "review_required",
            "disallowed_extension",
        ),
        (
            make_pull(changed_files=2),
            make_compare("docs/Guide.md", "docs/guide.md"),
            {},
            "review_required",
            "case_collision",
        ),
        (
            make_pull(),
            make_compare(("docs/empty.md", "renamed")),
            {},
            "review_required",
            "snapshot_mismatch",
        ),
        (
            make_pull(),
            make_compare(
                ("docs/moved.md", "renamed", ".github/workflows/omni-ci.yaml")
            ),
            {},
            "review_required",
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
    outcome, categories, _, _ = run_gate(pull_data, compare_data, trees)

    assert outcome == expected_outcome
    assert expected_category in categories


def test_evaluate_pull_request_skips_git_tree_audit_for_ignored_prefixes() -> None:
    paths = [
        ("Voxt/scripts/build.sh", "modified"),
        ("sglang_omni_mlx/native/ci/provision.py", "added"),
    ]

    outcome, categories, flagged_paths, requested = run_gate(
        make_pull(changed_files=2),
        make_compare(*paths),
        make_tree(("Voxt/scripts/build.sh", "100755", "blob")),
    )

    assert (outcome, categories, flagged_paths) == ("passed", [], [])
    assert not any(path.startswith("/git/trees/") for path in requested)


@pytest.mark.parametrize(
    ("filename", "previous_filename"),
    [
        ("Voxt/moved.txt", ".github/workflows/omni-ci.yaml"),
        (".github/workflows/evil.yaml", "Voxt/a.txt"),
        ("sglang_omni_mlx/moved.txt", ".github/workflows/omni-ci.yaml"),
    ],
)
def test_evaluate_pull_request_audits_renames_crossing_ignored_prefixes(
    filename: str, previous_filename: str
) -> None:
    outcome, categories, flagged_paths, _ = run_gate(
        make_pull(),
        make_compare((filename, "renamed", previous_filename)),
        {},
    )

    assert outcome == "review_required"
    assert "outside_allowlist" in categories
    assert flagged_paths == [".github/workflows/omni-ci.yaml"] or flagged_paths == [
        ".github/workflows/evil.yaml"
    ]


def configure_main_event_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, association: str
) -> Path:
    event_file = tmp_path / "event.json"
    output_file = tmp_path / "github_output"
    event_file.write_text(
        json.dumps(
            {
                "repository": {"default_branch": "main"},
                "pull_request": {
                    "number": 99,
                    "author_association": association,
                    "user": {"login": "ext", "id": 1001, "type": "User"},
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
    for env_name, env_value in {
        "GITHUB_EVENT_NAME": "pull_request_target",
        "GITHUB_TOKEN": "dummy-token",
        "GITHUB_REPOSITORY": "sgl-project/sglang-omni",
        "GITHUB_EVENT_PATH": str(event_file),
        "GITHUB_OUTPUT": str(output_file),
    }.items():
        monkeypatch.setenv(env_name, env_value)
    return output_file


def parse_github_outputs(output_file: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in output_file.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key_name, value = line.split("=", 1)
            parsed[key_name] = value
        else:
            pass
    return parsed


@pytest.mark.parametrize(
    (
        "association",
        "filename",
        "live_head_sha",
        "expected_exit",
        "expected_outcome",
        "expected_categories",
        "expected_paths",
        "expected_stdout_marker",
    ),
    [
        (
            "NONE",
            ".github/workflows/omni-ci.yaml",
            HEAD_SHA,
            0,
            "review_required",
            "outside_allowlist",
            [".github/workflows/omni-ci.yaml"],
            "::warning::",
        ),
        (
            "NONE",
            "docs/conf.py",
            HEAD_SHA,
            0,
            "review_required",
            "protected_path",
            ["docs/conf.py"],
            "::warning::",
        ),
        (
            "NONE",
            "docs/guide.md",
            "f" * 40,
            1,
            "superseded",
            "head_sha_mismatch",
            [],
            "",
        ),
        (
            "NONE",
            "docs/guide.md",
            HEAD_SHA,
            0,
            "passed",
            "",
            [],
            "CI Admission Gate passed.",
        ),
    ],
)
def test_main_writes_github_output_and_logs_sanitized_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    association: str,
    filename: str,
    live_head_sha: str,
    expected_exit: int,
    expected_outcome: str,
    expected_categories: str,
    expected_paths: list[str],
    expected_stdout_marker: str,
) -> None:
    output_file = configure_main_event_env(tmp_path, monkeypatch, association)
    status = "modified" if filename.startswith(".github/") else "added"
    fetch_json, _ = make_snapshot_fetcher(
        make_pull(head_sha=live_head_sha, author_association=association),
        make_compare((filename, status)),
        make_tree(filename),
    )
    monkeypatch.setattr(
        GATE, "github_get_json", lambda token, repo, api_path: fetch_json(api_path)
    )

    exit_code = GATE.main()
    captured = capsys.readouterr()

    outputs = parse_github_outputs(output_file)
    assert exit_code == expected_exit
    assert outputs["outcome"] == expected_outcome
    assert outputs["categories"] == expected_categories
    assert json.loads(outputs["paths_json"]) == expected_paths
    assert outputs["total_flagged_paths"] == str(len(expected_paths))
    if expected_stdout_marker:
        assert expected_stdout_marker in captured.out
    else:
        assert "superseded" in captured.err
    for expected_path in expected_paths:
        assert expected_path in captured.out


def test_main_sanitizes_flagged_paths_and_caps_comment_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_file = configure_main_event_env(tmp_path, monkeypatch, "NONE")
    files = (
        "scripts/`evil\u202epy.sh",
        "../escape.py",
        "scripts/a.sh",
        "scripts/b.sh",
        "scripts/c.sh",
        "scripts/d.sh",
    )
    fetch_json, _ = make_snapshot_fetcher(
        make_pull(changed_files=len(files)),
        make_compare(*files),
        {},
    )
    monkeypatch.setattr(
        GATE, "github_get_json", lambda token, repo, api_path: fetch_json(api_path)
    )

    exit_code = GATE.main()
    captured = capsys.readouterr()

    outputs = parse_github_outputs(output_file)
    comment_paths = json.loads(outputs["paths_json"])
    assert exit_code == 0
    assert outputs["outcome"] == "review_required"
    assert outputs["total_flagged_paths"] == "6"
    assert len(comment_paths) == GATE.MAX_COMMENT_PATHS
    assert "<invalid_path>" in comment_paths
    assert "`" not in outputs["paths_json"] and "`" not in captured.out
    assert "\u202e" not in outputs["paths_json"] and "\u202e" not in captured.out
    assert "scripts/'evil?py.sh" in captured.out


def test_main_fails_closed_when_github_api_raises_metadata_fetch_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_file = configure_main_event_env(tmp_path, monkeypatch, "NONE")

    def raise_metadata_error(token: str, repo: str, api_path: str) -> object:
        raise GATE.MetadataFetchError(status_code=503, request_id="req-503")

    monkeypatch.setattr(GATE, "github_get_json", raise_metadata_error)

    exit_code = GATE.main()
    captured = capsys.readouterr()

    outputs = parse_github_outputs(output_file)
    assert exit_code == 1
    assert outputs["outcome"] == "error"
    assert "::error::" in captured.err
    assert "status=503, request_id=req-503" in captured.err
