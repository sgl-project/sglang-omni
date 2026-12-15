import json
import shutil
import subprocess
from pathlib import Path
from typing import TypedDict

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js is required"
)

WORKFLOW_PATH = (
    Path(__file__).resolve().parents[3]
    / ".github/workflows/pr-documentation-labeler.yml"
)
NODE_RUNNER = r"""
const {readFileSync} = require('node:fs');
const input = JSON.parse(readFileSync(0, 'utf8'));
let added = [];
let removed = [];
const pullRequest = input.pullRequest;
const context = {
  payload: {action: input.action ?? 'opened', pull_request: pullRequest},
  repo: {owner: 'example', repo: 'example'},
};
const pages = input.filePages ?? [input.files ?? []];
async function* fileIterator() {
  for (const data of pages) {
    yield {data};
  }
}
const github = {
  paginate: {iterator: () => fileIterator()},
  rest: {
    pulls: {get: async () => ({data: pullRequest})},
    issues: {
      addLabels: async request => {added = request.labels},
      removeLabel: async request => {removed.push(request.name)},
    },
  },
};
const outputs = {};
const core = {
  setOutput: (name, value) => {outputs[name] = String(value)},
};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
(async () => {
  await new AsyncFunction('github', 'context', 'core', input.script)(
    github,
    context,
    core
  );
  process.stdout.write(JSON.stringify({
    outputs,
    added: added.sort(),
    removed: removed.sort(),
  }));
})().catch(error => {console.error(error); process.exit(1)});
"""


def labeler_script() -> str:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text())
    return workflow["jobs"]["label"]["steps"][0]["with"]["script"]


class LabelerResult(TypedDict):
    added: list[str]
    removed: list[str]
    outputs: dict[str, str]


def run_labeler(
    *,
    title: str,
    branch: str,
    files: list[dict[str, str]],
    changed_file_count: int | None = None,
    existing_labels: list[str] | None = None,
    action: str = "opened",
    association: str | None = "MEMBER",
    draft: bool = False,
) -> LabelerResult:
    pull_request = {
        "number": 42,
        "changed_files": (
            len(files) if changed_file_count is None else changed_file_count
        ),
        "author_association": association,
        "draft": draft,
        "title": title,
        "head": {"ref": branch},
        "labels": [{"name": name} for name in (existing_labels or [])],
    }
    payload = {
        "script": labeler_script(),
        "pullRequest": pull_request,
        "files": files,
        "action": action,
    }
    result = subprocess.run(
        ["node", "-e", NODE_RUNNER],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("title", "branch", "files", "existing_labels", "expected_labels"),
    [
        (
            "[Fix][Ming-ASR] Restore MoE expert probability normalization",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            ["bug"],
        ),
        (
            "Neutral title",
            "codex/fix/timeout",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "[Docs] Add a Voxt Quickstart",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "Neutral",
            "codex/docs/readme",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "docs-only",
            "neutral",
            [{"filename": "docs/foo.md", "status": "modified"}],
            None,
            ["documentation"],
        ),
        (
            "docs plus code",
            "neutral",
            [
                {"filename": "docs/foo.md", "status": "modified"},
                {"filename": "sglang_omni/x.py", "status": "modified"},
            ],
            None,
            [],
        ),
        (
            "Move a code example into the documentation",
            "neutral",
            [
                {
                    "filename": "docs/example.py",
                    "previous_filename": "examples/example.py",
                    "status": "renamed",
                }
            ],
            None,
            [],
        ),
        (
            "docs-only with a CI label",
            "neutral",
            [{"filename": "docs/foo.md", "status": "modified"}],
            ["run-unit-test-ci-only"],
            ["documentation"],
        ),
        (
            "[Feat] [NPU] MiniMax-Music3: NPU support",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            ["enhancement"],
        ),
        (
            "[Refactor] tighten imports",
            "codex/refactor/imports",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            ["refactor"],
        ),
        (
            "[Good first issue] improve messages",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            ["good first issue"],
        ),
        (
            "Good first issue: improve messages",
            "codex/good-first-issue/messages",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "[Help wanted] reproduce a failure",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            ["help wanted"],
        ),
        (
            "Help wanted: reproduce a failure",
            "codex/help-wanted/repro",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "New model directory",
            "neutral",
            [
                {
                    "filename": "sglang_omni/models/labeler_probe/__init__.py",
                    "status": "added",
                }
            ],
            None,
            ["model support"],
        ),
        (
            "Unrelated change",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "$(touch /tmp/labeler-injection)",
            "neutral",
            [{"filename": "sglang_omni/x.py", "status": "modified"}],
            None,
            [],
        ),
        (
            "Already labeled",
            "neutral",
            [{"filename": "docs/foo.md", "status": "modified"}],
            ["documentation"],
            [],
        ),
    ],
)
def test_suggested_labels(
    title: str,
    branch: str,
    files: list[dict[str, str]],
    existing_labels: list[str] | None,
    expected_labels: list[str],
) -> None:
    result = run_labeler(
        title=title,
        branch=branch,
        files=files,
        existing_labels=existing_labels,
    )
    assert result["added"] == sorted(expected_labels)
    assert result["removed"] == []


@pytest.mark.parametrize("association", ["MEMBER", "CONTRIBUTOR"])
def test_code_push_removes_stale_run_lint_only(association: str) -> None:
    result = run_labeler(
        association=association,
        title="docs plus code",
        branch="neutral",
        files=[
            {"filename": "docs/foo.md", "status": "modified"},
            {"filename": "sglang_omni/models/minicpm_o/model.py", "status": "modified"},
        ],
        existing_labels=["documentation", "run-lint-only"],
        action="synchronize",
    )
    assert result["added"] == []
    assert result["removed"] == ["run-lint-only"]


def test_synchronize_does_not_restore_removed_title_label() -> None:
    result = run_labeler(
        title="[Fix] Restore MoE expert probability normalization",
        branch="codex/fix/timeout",
        files=[{"filename": "sglang_omni/x.py", "status": "modified"}],
        action="synchronize",
    )
    assert result["added"] == []
    assert result["removed"] == []


def test_edited_title_still_adds_category_label() -> None:
    result = run_labeler(
        title="[Fix] Restore MoE expert probability normalization",
        branch="neutral",
        files=[{"filename": "sglang_omni/x.py", "status": "modified"}],
        action="edited",
    )
    assert result["added"] == ["bug"]
    assert result["removed"] == []


@pytest.mark.parametrize(
    "association",
    [
        "OWNER",
        "MEMBER",
        "COLLABORATOR",
        "CONTRIBUTOR",
        "FIRST_TIME_CONTRIBUTOR",
        "NONE",
        None,
    ],
)
def test_classification_never_selects_ci_for_any_author(
    association: str | None,
) -> None:
    result = run_labeler(
        title="[Fix][run-mac-ci][run-asr-ci][approved-to-run-ci] Typo",
        branch="feature",
        files=[{"filename": "README.md"}],
        association=association,
    )
    assert result["added"] == ["bug", "documentation"]
    assert result["outputs"]["ci_label_changed"] == "false"


def test_draft_receives_triage_only() -> None:
    result = run_labeler(
        title="[Fix] Typo",
        branch="feature",
        files=[{"filename": "README.md"}],
        draft=True,
    )
    assert result["added"] == ["bug", "documentation"]


@pytest.mark.parametrize(
    ("action", "path", "labels"),
    [
        ("opened", "playground/README.md", ["run-lint-only"]),
        ("edited", "src/code.py", ["documentation", "run-lint-only"]),
        ("synchronize", "sglang_omni_mlx/native/README.md", ["run-lint-only"]),
    ],
)
def test_labeler_preserves_manual_lint_selection(
    action: str, path: str, labels: list[str]
) -> None:
    result = run_labeler(
        title="Update example",
        branch="feature",
        files=[{"filename": path}],
        action=action,
        existing_labels=labels,
    )
    assert result["added"] == []
    assert result["removed"] == []
    assert result["outputs"]["ci_label_changed"] == "false"


@pytest.mark.parametrize(
    ("files", "file_count", "labels"),
    [
        ([{"filename": "docs/example.md"}], 2, []),
        ([{"filename": "src/code.py"}], 2, ["documentation", "run-lint-only"]),
        ([], 0, ["documentation", "run-lint-only"]),
    ],
)
def test_incomplete_or_empty_diff_does_not_change_documentation_or_lint_labels(
    files: list[dict[str, str]], file_count: int, labels: list[str]
) -> None:
    result = run_labeler(
        title="Sync changes",
        branch="feature",
        files=files,
        changed_file_count=file_count,
        action="synchronize",
        existing_labels=labels,
    )
    assert result["added"] == []
    assert result["removed"] == []


def test_rename_from_code_removes_stale_lint_label() -> None:
    result = run_labeler(
        title="Move example",
        branch="feature",
        files=[
            {
                "filename": "docs/example.py",
                "previous_filename": "examples/example.py",
                "status": "renamed",
            }
        ],
        existing_labels=["documentation", "run-lint-only"],
        action="synchronize",
        association="NONE",
    )
    assert result["removed"] == ["run-lint-only"]
    assert result["added"] == []
    assert result["outputs"]["ci_label_changed"] == "true"


def test_ci_label_change_output_tracks_run_lint_only_and_refresh_uses_repo_flag() -> (
    None
):
    docs_result = run_labeler(
        title="[Docs] Update guide",
        branch="feature",
        files=[{"filename": "README.md"}],
    )
    triage_only_result = run_labeler(
        title="[Fix] Code fix",
        branch="feature",
        files=[{"filename": "sglang_omni/x.py"}],
    )
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text())
    refresh_step = workflow["jobs"]["label"]["steps"][1]

    assert docs_result["outputs"]["ci_label_changed"] == "false"
    assert docs_result["outputs"]["pr_number"] == "42"
    assert triage_only_result["outputs"]["ci_label_changed"] == "false"
    assert '--repo "${GITHUB_REPOSITORY}"' in refresh_step["run"]
