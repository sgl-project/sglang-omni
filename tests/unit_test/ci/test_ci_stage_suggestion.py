# SPDX-License-Identifier: Apache-2.0
"""The stage suggestion names CI targets and approval needed to test what a pull request changes."""

import importlib
import json
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import ModuleType

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS = "sglang_omni/models"
MINICPM_PATH = f"{MODELS}/minicpm_o/config.py"
MARKER = "<!-- ci-stage-suggestion -->"
REPOSITORY = "example/example"
FORK_REPOSITORY = "contributor/example"
PULL_REQUEST_NUMBER = 42
HEAD_SHA = "1" * 40
MAINTAINER_LOGIN = "maintainer"
CONTRIBUTOR_LOGIN = "contributor"
TRIAGE_LOGIN = "triage-user"
WHISPER_PATH = f"{MODELS}/whisper_asr/sglang_model.py"
SHARED_CODE_PATH = "sglang_omni/serve/launcher.py"
TEST_ONLY_PATH = "tests/unit_test/ci/test_pr_labeler.py"
INTEL_CPU_TEST_PATH = "tests/unit_test/cpu/test_example.py"
DOCS_ONLY_PATH = "docs/developer_reference/ci_labels.md"
MLX_PATH = "sglang_omni_mlx/native/server.py"
MLX_DOCS_PATH = "sglang_omni_mlx/native/README.md"
VOXT_DOCS_PATH = "Voxt/README.md"
VOXT_UPPERCASE_DOCS_PATH = "Voxt/README.MD"


@pytest.fixture(scope="module")
def resolver() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
        monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts/ci/utils"))

        yield importlib.import_module("resolve_ci_labels")

        sys.modules.pop("resolve_ci_labels")
        sys.modules.pop("pr_ci_approval", None)
        sys.modules.pop("suggest_ci_stages", None)


@pytest.fixture(scope="module")
def approval_module(resolver: ModuleType) -> ModuleType:
    return importlib.import_module("pr_ci_approval")


@pytest.fixture(scope="module")
def suggester(approval_module: ModuleType) -> ModuleType:
    return importlib.import_module("suggest_ci_stages")


class RecordingGithub:
    """Answers pull request reads and records every comment write."""

    def __init__(
        self,
        comments: list[dict[str, str | int]],
        labels: list[str] | None = None,
        changed_paths: list[str] | None = None,
        head_repository_full_name: str | None = FORK_REPOSITORY,
        author_login: str = CONTRIBUTOR_LOGIN,
        state: str = "open",
        draft: bool = False,
        base_ref: str = "main",
        approval_actor: str = "github-actions[bot]",
        collaborator_permissions: dict[str, str] | None = None,
    ) -> None:
        self.comments = comments
        self.labels = labels if labels is not None else []
        paths = changed_paths if changed_paths is not None else [MINICPM_PATH]
        self.changed_files = [[path] for path in paths]
        self.file_count = len(self.changed_files)
        self.head_repository_full_name = head_repository_full_name
        self.author_login = author_login
        self.state = state
        self.draft = draft
        self.base_ref = base_ref
        self.approval_actor = approval_actor
        self.collaborator_permissions = (
            collaborator_permissions
            if collaborator_permissions is not None
            else {MAINTAINER_LOGIN: "write", TRIAGE_LOGIN: "read"}
        )
        self.writes: list[tuple[str, str, str]] = []
        self.reads: list[str] = []

    def pull_request_payload(
        self,
    ) -> dict[
        str,
        str
        | int
        | bool
        | list[dict[str, str]]
        | dict[str, str | dict[str, str] | None],
    ]:
        head_repository_payload = (
            {"full_name": self.head_repository_full_name}
            if self.head_repository_full_name is not None
            else None
        )
        return {
            "state": self.state,
            "changed_files": self.file_count,
            "draft": self.draft,
            "labels": [{"name": label} for label in self.labels],
            "user": {"login": self.author_login},
            "base": {"ref": self.base_ref},
            "head": {"sha": HEAD_SHA, "repo": head_repository_payload},
        }

    def __call__(self, arguments: list[str]) -> str:
        endpoint = next(
            argument for argument in arguments if argument.startswith("repos/")
        )
        if "--method" in arguments:
            self.writes.append(
                (arguments[1], endpoint, arguments[-1].removeprefix("body="))
            )
            return ""
        else:
            self.reads.append(endpoint)
        if endpoint.endswith("/files"):
            return "".join(f"{json.dumps(paths)}\n" for paths in self.changed_files)
        elif endpoint.endswith("/comments"):
            return "".join(f"{json.dumps(comment)}\n" for comment in self.comments)
        else:
            return json.dumps(self.pull_request_payload())

    def approval_api_json(
        self,
        token: str,
        repository: str,
        path: str,
        query: Mapping[str, str] | None = None,
    ) -> (
        dict[
            str,
            str
            | int
            | bool
            | list[dict[str, str]]
            | dict[str, str | dict[str, str] | None],
        ]
        | list[dict[str, str | dict[str, str]]]
    ):
        if path == f"/pulls/{PULL_REQUEST_NUMBER}":
            return self.pull_request_payload()
        elif path == f"/issues/{PULL_REQUEST_NUMBER}/events":
            if "approved-to-run-ci" in self.labels:
                return [
                    {
                        "event": "labeled",
                        "label": {"name": "approved-to-run-ci"},
                        "actor": {"login": self.approval_actor},
                    }
                ]
            else:
                return []
        elif path.startswith("/collaborators/") and path.endswith("/permission"):
            username = path.removeprefix("/collaborators/").removesuffix("/permission")
            permission = self.collaborator_permissions.get(username, "read")
            return {"permission": permission}
        elif path == "/contents/.github/CI_PERMISSIONS.json":
            return {"encoding": "base64", "content": "e30="}
        else:
            raise AssertionError(f"Unexpected approval API path: {path}")


def patch_github(
    monkeypatch: pytest.MonkeyPatch,
    suggester: ModuleType,
    approval_module: ModuleType,
    recording_github: RecordingGithub,
) -> None:
    monkeypatch.setattr(suggester, "call_github", recording_github)
    monkeypatch.setattr(
        approval_module, "github_api_json", recording_github.approval_api_json
    )


def test_stale_duplex_labels_cannot_schedule_gpu_work(resolver: ModuleType) -> None:
    """Existing PRs can retain labels after their stages have been retired."""
    stale = frozenset({"run-native-duplex", "run-turn-based-duplex"})
    assert not resolver.select_workflows(stale)
    with pytest.raises(ValueError, match="No CI label found"):
        resolver.resolve_ci_plan(stale, seed="1")
    plan = resolver.resolve_ci_plan(stale | {"run-cascaded-duplex"}, seed="1")
    assert plan.enabled_stage_names == {"cascaded"}


def test_the_handler_accepts_the_command_and_it_makes_every_stage_test_the_model(
    resolver: ModuleType,
) -> None:
    labels_by_target = resolver.build_labels_by_target()
    model_directories = sorted(
        {
            model_directory
            for preset_directories in resolver.MODEL_DIRECTORIES_BY_PRESET.values()
            for model_directory in preset_directories
        }
        | {
            model_directory
            for stage in resolver.CI_STAGES
            for model_directory in stage.model_directories
        }
    )

    for model_directory in model_directories:
        model_file = REPO_ROOT / MODELS / model_directory / "__init__.py"
        assert model_file.is_file(), model_directory
        changed_paths = [str(model_file.relative_to(REPO_ROOT))]
        suggestions = resolver.suggest_stage_targets(changed_paths, frozenset())
        tagged_labels = resolver.labels_after_tagging(
            frozenset(),
            frozenset(
                label
                for suggestion in suggestions
                for target in suggestion.targets
                for label in labels_by_target[target]
            ),
        )

        resolver.resolve_ci_plan(tagged_labels, seed="1")
        assert suggestions, model_directory
        assert resolver.suggest_stage_targets(changed_paths, tagged_labels) == []


def test_every_preset_a_stage_runs_names_existing_model_directories(
    resolver: ModuleType,
) -> None:
    presets = {
        preset
        for stage in resolver.CI_STAGES
        for preset in (*stage.preset_by_model_label.values(), *stage.random_presets)
    }

    assert presets <= set(resolver.MODEL_DIRECTORIES_BY_PRESET)
    for preset in presets:
        for model_directory in resolver.MODEL_DIRECTORIES_BY_PRESET[preset]:
            assert (REPO_ROOT / MODELS / model_directory).is_dir(), (
                preset,
                model_directory,
            )


def test_a_change_to_ark_asr_gets_the_asr_stage_suggested(
    resolver: ModuleType,
) -> None:
    suggestions = resolver.suggest_stage_targets(
        [f"{MODELS}/arkasr/config.py"], frozenset()
    )

    assert [suggestion.model_directory for suggestion in suggestions] == ["arkasr"]


def test_a_model_label_that_mps_took_still_gets_the_tts_stage_suggested(
    resolver: ModuleType,
) -> None:
    suggestions = resolver.suggest_stage_targets(
        [f"{MODELS}/higgs_tts/config.py"], frozenset({"run-mps-ci"})
    )

    assert [suggestion.targets for suggestion in suggestions] == [("higgs", "tts")]


def test_another_changed_model_of_a_selected_stage_is_listed_once_with_its_target(
    resolver: ModuleType,
) -> None:
    suggestions = resolver.suggest_stage_targets(
        [
            f"{MODELS}/fun_cosyvoice3/config.py",
            f"{MODELS}/moss_tts/audio_tokenizer.py",
            f"{MODELS}/moss_tts_local/config.py",
        ],
        frozenset({"run-fun-cosyvoice3-0.5b-2512"}),
    )

    assert [
        (suggestion.model_directory, suggestion.targets, suggestion.is_in_command)
        for suggestion in suggestions
    ] == [("moss_tts", ("moss",), False)]


def test_shared_code_gets_the_stage_targets_until_a_model_stage_is_selected(
    resolver: ModuleType,
) -> None:
    changed_paths = [SHARED_CODE_PATH]

    assert resolver.suggest_shared_code_targets(
        changed_paths, frozenset({"run-unit-test-ci-only"})
    ) == ["asr", "tts", "omni"]
    assert (
        resolver.suggest_shared_code_targets(changed_paths, frozenset({"run-tts-ci"}))
        == []
    )


def test_the_bot_rewrites_its_own_comment_and_leaves_one_a_person_wrote(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        [
            {"id": 1, "body": f"{MARKER}\npasted by hand", "login": "contributor"},
            {"id": 3, "body": f"{MARKER}\nquoted", "login": "other[bot]"},
            {"id": 2, "body": f"{MARKER}\nstale", "login": "github-actions[bot]"},
        ]
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert [
        (method, endpoint) for method, endpoint, body in recording_github.writes
    ] == [("PATCH", f"repos/{REPOSITORY}/issues/comments/2")]


def test_an_unchanged_suggestion_is_not_written_again(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_run = RecordingGithub([])
    patch_github(monkeypatch, suggester, approval_module, first_run)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)
    written_body = first_run.writes[0][2]
    second_run = RecordingGithub(
        [{"id": 2, "body": written_body, "login": "github-actions[bot]"}]
    )
    patch_github(monkeypatch, suggester, approval_module, second_run)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert "`run-minicpm-o-4.5`" in written_body
    assert "`run-native-duplex`" not in written_body
    assert "/tag-and-rerun-ci" not in written_body
    assert second_run.writes == []


def test_fork_pull_request_with_stage_label_and_no_ci_approved_prompts_for_approve_ci(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "POST"
    assert endpoint == f"repos/{REPOSITORY}/issues/{PULL_REQUEST_NUMBER}/comments"
    assert "/approve-ci" in written_body
    assert "approved-to-run-ci" in written_body
    assert "All set." not in written_body


def test_unauthorized_ci_approved_label_on_fork_prompts_for_authorized_approval(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {"id": 5, "body": f"{MARKER}\nstale", "login": "github-actions[bot]"}
        ],
        labels=["approved-to-run-ci", "run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository_full_name=FORK_REPOSITORY,
        approval_actor=TRIAGE_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "not from an authorized approver" in written_body
    assert "/approve-ci" in written_body
    assert "All set." not in written_body


def test_same_repository_pull_request_by_unprivileged_author_still_prompts_for_approve_ci(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {"id": 6, "body": f"{MARKER}\nstale", "login": "github-actions[bot]"}
        ],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository_full_name=REPOSITORY,
        author_login=TRIAGE_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "/approve-ci" in written_body
    assert "All set." not in written_body


def test_same_repository_pull_request_by_authorized_maintainer_reports_all_set(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {"id": 7, "body": f"{MARKER}\nstale", "login": "github-actions[bot]"}
        ],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "PATCH"
    assert endpoint == f"repos/{REPOSITORY}/issues/comments/7"
    assert "All set." in written_body
    assert "/approve-ci" not in written_body


def test_fork_pull_request_with_authorized_ci_approved_and_stage_label_reports_all_set(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {
                "id": 9,
                "body": f"{MARKER}\nneeds approval",
                "login": "github-actions[bot]",
            }
        ],
        labels=["approved-to-run-ci", "run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository_full_name=FORK_REPOSITORY,
        approval_actor="github-actions[bot]",
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "PATCH"
    assert endpoint == f"repos/{REPOSITORY}/issues/comments/9"
    assert "All set." in written_body
    assert "/approve-ci" not in written_body


@pytest.mark.parametrize(
    ("labels", "changed_paths", "expects_auto_merge_hint"),
    [
        (["run-lint-only"], [DOCS_ONLY_PATH], False),
        (["run-mac-ci"], [VOXT_DOCS_PATH], True),
        (["run-mac-ci"], [MLX_DOCS_PATH], True),
    ],
)
def test_non_approval_gated_labels_do_not_prompt_for_ci_approved(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    labels: list[str],
    changed_paths: list[str],
    expects_auto_merge_hint: bool,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=labels,
        changed_paths=changed_paths,
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    if expects_auto_merge_hint:
        assert len(recording_github.writes) == 1, (labels, changed_paths)
        written_body = recording_github.writes[0][2]
        assert "All set." in written_body
        assert "will auto-merge" in written_body
        assert "/approve-ci" not in written_body
        assert "approved-to-run-ci" not in written_body
    else:
        assert recording_github.writes == [], (labels, changed_paths)


@pytest.mark.parametrize("mac_path", ["Voxt/app/main.go", MLX_PATH])
def test_mac_selection_does_not_cover_omni_unit_tests(
    suggester: ModuleType, mac_path: str
) -> None:
    labels = frozenset({"run-mac-ci"})
    paths = [mac_path, TEST_ONLY_PATH]
    body = suggester.build_comment_body(
        [TEST_ONLY_PATH], labels, PULL_REQUEST_NUMBER, False
    )
    assert body and "run-unit-test-ci-only" in body and "/approve-ci" not in body

    body = suggester.build_comment_body(paths, labels, PULL_REQUEST_NUMBER, False)
    assert body and "run-unit-test-ci-only" in body and "/approve-ci" in body
    body = suggester.build_comment_body(paths, labels, PULL_REQUEST_NUMBER, True)
    assert body and "run-unit-test-ci-only" in body
    assert (
        suggester.build_comment_body(
            paths, labels | {"run-unit-test-ci-only"}, PULL_REQUEST_NUMBER, True
        )
        is None
    )


def test_voxt_go_workflow_needs_mac_label_without_hardware_approval(
    suggester: ModuleType,
) -> None:
    body = suggester.build_comment_body(
        [".github/workflows/voxtnew-ci.yaml"], frozenset(), PULL_REQUEST_NUMBER, False
    )
    assert body and "`run-mac-ci`" in body and "Ubuntu" in body
    assert "run-lint-only" not in body and "approved-to-run-ci" not in body
    assert "/approve-ci" not in body


def test_invalid_fork_approval_is_visible_before_target_selection(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    github = RecordingGithub(
        [],
        labels=["approved-to-run-ci"],
        changed_paths=[WHISPER_PATH],
        approval_actor=TRIAGE_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)
    [(_, _, body)] = github.writes
    assert "not from an authorized approver" in body
    assert "run-whisper-large-v3" in body
    assert "/approve-ci" not in body


@pytest.mark.parametrize(
    ("labels", "changed_paths"),
    [
        (["run-mac-ci"], [MLX_PATH]),
        (["run-mac-ci"], ["Voxt/main.go"]),
        (["run-mac-ci"], [".github/workflows/mac-ci.yaml"]),
    ],
)
def test_fork_pull_request_with_mac_label_on_matching_path_prompts_for_approve_ci(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    labels: list[str],
    changed_paths: list[str],
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=labels,
        changed_paths=changed_paths,
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "/approve-ci" in recording_github.writes[0][2]


def test_approved_pull_request_without_target_label_warns_about_started_jobs(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=[],
        changed_paths=[TEST_ONLY_PATH],
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "`run-unit-test-ci-only`" in written_body
    assert "Adding a target may start CI" in written_body
    assert "run-lint-only" not in written_body
    assert "All set." not in written_body


def test_voxt_docs_only_pull_request_with_ci_approved_does_not_prompt_for_target_label(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["approved-to-run-ci"],
        changed_paths=[VOXT_DOCS_PATH],
        head_repository_full_name=FORK_REPOSITORY,
        approval_actor="github-actions[bot]",
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "All set." in written_body
    assert "will auto-merge" in written_body
    assert "run-mac-ci" not in written_body
    assert "run-lint-only" not in written_body
    assert "/approve-ci" not in written_body


@pytest.mark.parametrize(("state", "draft"), [("closed", False), ("open", True)])
def test_inactive_pull_request_skips_before_reading_files_or_comments(
    state: str,
    draft: bool,
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        state=state,
        draft=draft,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert recording_github.writes == []
    assert recording_github.reads == [f"repos/{REPOSITORY}/pulls/{PULL_REQUEST_NUMBER}"]


def test_deleted_fork_with_combined_lint_and_unit_test_labels_prompts_for_approve_ci(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-lint-only", "run-unit-test-ci-only"],
        changed_paths=[TEST_ONLY_PATH],
        head_repository_full_name=None,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "/approve-ci" in recording_github.writes[0][2]


def test_shared_code_fork_with_unit_test_label_separates_approval_paragraph(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-unit-test-ci-only"],
        changed_paths=[SHARED_CODE_PATH],
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "\n\n**Approval pending.**" in written_body
    assert "for the currently selected CI labels" in written_body


def test_uppercase_voxt_markdown_with_ci_approved_still_prompts_for_mac_target(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["approved-to-run-ci"],
        changed_paths=[VOXT_UPPERCASE_DOCS_PATH],
        head_repository_full_name=FORK_REPOSITORY,
        approval_actor="github-actions[bot]",
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "`run-mac-ci`" in recording_github.writes[0][2]


def test_removing_last_target_label_on_unapproved_fork_does_not_report_all_set(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {
                "id": 12,
                "body": f"{MARKER}\nneeds approval",
                "login": "github-actions[bot]",
            }
        ],
        labels=[],
        changed_paths=[TEST_ONLY_PATH],
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "`run-unit-test-ci-only`" in written_body
    assert "All set." not in written_body


@pytest.mark.parametrize("approval_labels", [[], ["approved-to-run-ci"]])
def test_conflicting_model_labels_on_fork_report_conflict_instead_of_all_set(
    approval_labels: list[str],
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {
                "id": 13,
                "body": f"{MARKER}\nneeds approval",
                "login": "github-actions[bot]",
            }
        ],
        labels=[
            *approval_labels,
            "run-higgs-tts-3-4b",
            "run-moss-tts-local-transformer-v1.5",
        ],
        changed_paths=[TEST_ONLY_PATH],
        head_repository_full_name=FORK_REPOSITORY,
        approval_actor="github-actions[bot]",
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "/approve-ci" not in written_body
    assert "CI labels conflict:" in written_body
    assert "Keep only one tts model label" in written_body
    assert "All set." not in written_body


@pytest.mark.parametrize(
    ("paths", "expected_labels"),
    [
        ([DOCS_ONLY_PATH], {"run-lint-only"}),
        (
            [
                "docs/README.md",
                "scripts/check_doc_style.py",
                "tests/unit_test/scripts/test_check_doc_style.py",
            ],
            {"run-lint-only"},
        ),
        (
            [
                ".github/scripts/docs_diff.py",
                "tests/unit_test/scripts/test_docs_diff.py",
                "tests/unit_test/scripts/test_check_doc_style_navigation.py",
            ],
            {"run-lint-only"},
        ),
        (["scripts/check_doc_style.py", TEST_ONLY_PATH], {"run-unit-test-ci-only"}),
        (["scripts/check_doc_style.py", WHISPER_PATH], {"run-whisper-large-v3"}),
        ([DOCS_ONLY_PATH, MLX_DOCS_PATH], {"run-lint-only"}),
        (["playground/README.md"], {"run-unit-test-ci-only"}),
        (
            ["tests/unit_test/qwen3_asr/test_encoder_cuda_graph.py"],
            {"run-unit-test-ci-only"},
        ),
        (["docs/notes\nsglang_omni/models/qwen3_asr/config.py"], {"run-lint-only"}),
        (["sglang_omni/platforms/cpu.py"], {"run-intel-cpu-ci"}),
        ([INTEL_CPU_TEST_PATH], {"run-intel-cpu-ci"}),
        ([TEST_ONLY_PATH], {"run-unit-test-ci-only"}),
        ([MLX_PATH], {"run-mac-ci"}),
        (["Voxt/main.go"], {"run-mac-ci"}),
        (["Voxt/app/main.go", TEST_ONLY_PATH], {"run-mac-ci", "run-unit-test-ci-only"}),
        (
            [MLX_PATH, TEST_ONLY_PATH],
            {"run-mac-ci", "run-unit-test-ci-only"},
        ),
        ([MLX_PATH, DOCS_ONLY_PATH], {"run-mac-ci"}),
        (["Voxt/main.go", WHISPER_PATH], {"run-mac-ci", "run-whisper-large-v3"}),
        (["tests/unit_test/xpu/test_device.py"], {"run-intel-xpu-ci"}),
        (["tests/unit_test/models/test_ellsa2_xpu.py"], {"run-intel-xpu-ci"}),
        (["tests/unit_test/miburi/test_miburi_gesture_xpu.py"], {"run-intel-xpu-ci"}),
        (
            [WHISPER_PATH, INTEL_CPU_TEST_PATH],
            {"run-whisper-large-v3", "run-intel-cpu-ci"},
        ),
        ([SHARED_CODE_PATH], {"run-asr-ci", "run-tts-ci", "run-omni-ci"}),
        ([f"{MODELS}/nemotron3_5_asr/config.py"], {"run-unit-test-ci-only"}),
        ([DOCS_ONLY_PATH, WHISPER_PATH], {"run-whisper-large-v3"}),
    ],
)
def test_unapproved_fork_gets_only_a_comment_with_manual_label_choices(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    paths: list[str],
    expected_labels: set[str],
) -> None:
    github = RecordingGithub([], changed_paths=paths)
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    [(method, endpoint, body)] = github.writes
    assert (method, endpoint) == (
        "POST",
        f"repos/{REPOSITORY}/issues/{PULL_REQUEST_NUMBER}/comments",
    )
    assert {
        word for word in body.split("`") if word.startswith("run-")
    } == expected_labels
    assert "/tag-" not in body and "/approve-ci" not in body
    assert ("approved-to-run-ci" in body) == ("run-lint-only" not in expected_labels)
    assert ("H100" in body) == bool(expected_labels - {"run-lint-only", "run-mac-ci"})


@pytest.mark.parametrize("platform", ["cpu", "xpu"])
def test_intel_recommendations_cover_dedicated_workflow_paths(
    suggester: ModuleType, platform: str
) -> None:
    workflow_path = f".github/workflows/omni-{platform}-ci.yaml"
    workflow = yaml.safe_load((REPO_ROOT / workflow_path).read_text())
    steps = workflow["jobs"]["check-changes"]["steps"]
    path_filter = next(step for step in steps if step.get("id") == "filter")
    patterns = yaml.safe_load(path_filter["with"]["filters"])[platform]
    dedicated_paths = {
        f"tests/unit_test/{platform}/**",
        f"scripts/{platform}/**",
        f"pyproject_{platform}.toml",
        f"docker/{platform}.Dockerfile",
        workflow_path,
    }
    assert dedicated_paths.issubset(patterns)
    for pattern in dedicated_paths:
        path = pattern.replace("**", "example.py")
        body = suggester.build_comment_body(
            [path], frozenset(), PULL_REQUEST_NUMBER, False
        )
        assert body and f"`run-intel-{platform}-ci`" in body, path


@pytest.mark.parametrize("platform", ["cpu", "xpu"])
def test_intel_approval_prompt_is_independent_of_pr_test(
    suggester: ModuleType,
    resolver: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    monkeypatch.setattr(resolver, "should_run_pr_test", lambda stages: False)
    body = suggester.build_comment_body(
        [f"scripts/{platform}/build.sh"],
        frozenset({f"run-intel-{platform}-ci"}),
        PULL_REQUEST_NUMBER,
        False,
    )
    assert body and "/approve-ci" in body


@pytest.mark.parametrize(
    ("filename", "previous_filename"),
    [(WHISPER_PATH, DOCS_ONLY_PATH), (DOCS_ONLY_PATH, WHISPER_PATH)],
)
def test_rename_counts_as_one_file_and_keeps_model_coverage(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    previous_filename: str,
) -> None:
    github = RecordingGithub([], changed_paths=[filename])
    github.changed_files[0].append(previous_filename)
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    [(_, _, body)] = github.writes
    assert "`run-whisper-large-v3`" in body
    assert "run-lint-only" not in body


def test_empty_diff_only_clears_stale_suggestions(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    github = RecordingGithub([], changed_paths=[])
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)
    assert github.writes == []

    github.comments.append(
        {"id": 1, "body": f"{MARKER}\nstale", "login": "github-actions[bot]"}
    )
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)
    [(method, endpoint, body)] = github.writes
    assert (method, endpoint) == ("PATCH", f"repos/{REPOSITORY}/issues/comments/1")
    assert "All set." in body


def test_incomplete_file_list_cannot_recommend_skipping_hardware(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    github = RecordingGithub([], changed_paths=[DOCS_ONLY_PATH])
    github.file_count = 2
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    [(_, _, body)] = github.writes
    assert "incomplete" in body
    assert "run-lint-only" not in body
    assert "/approve-ci" not in body


def test_changed_asr_models_need_separate_runs_and_a_label_swap(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    github = RecordingGithub(
        [],
        changed_paths=[WHISPER_PATH, f"{MODELS}/qwen3_asr/config.py"],
        labels=["run-qwen3-asr-1.7b"],
    )
    patch_github(monkeypatch, suggester, approval_module, github)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    [(_, _, body)] = github.writes
    assert "Separate run" in body
    assert "Replace `run-qwen3-asr-1.7b` with `run-whisper-large-v3`" in body


def test_docs_change_without_a_preview_adds_the_preview_hint_to_the_notice(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[], changed_paths=[MINICPM_PATH, DOCS_ONLY_PATH]
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    body = recording_github.writes[0][2]
    assert "`run-minicpm-o-4.5`" in body
    assert body.endswith(
        "A maintainer can run `/preview-docs` to deploy the pages with a side-by-side diff of each changed page."
    )


def test_docs_change_with_a_preview_comment_gets_no_preview_hint(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {
                "id": 5,
                "body": "<!-- docs-preview -->\n## Docs preview",
                "login": "github-actions[bot]",
            }
        ],
        changed_paths=[MINICPM_PATH, DOCS_ONLY_PATH],
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "/preview-docs" not in recording_github.writes[0][2]


def test_docs_only_change_does_not_create_a_comment_for_the_preview_hint(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[], labels=["run-lint-only"], changed_paths=[DOCS_ONLY_PATH]
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert recording_github.writes == []


def test_workflow_change_adds_actions_policy_hint_to_the_notice(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        changed_paths=[".github/workflows/lint.yaml"],
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    body = recording_github.writes[0][2]
    assert "repository Actions Policies" in body
    assert "`pull_request_target` workflows execute the default branch copy" in body


@pytest.mark.parametrize(
    ("labels", "changed_paths"),
    [
        (["run-mac-ci"], [".github/workflows/voxtnew-ci.yaml"]),
        (["run-lint-only"], [".github/workflows/lint.yaml"]),
    ],
)
def test_workflow_change_with_non_approval_label_posts_policy_hint_without_ci_approval(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    labels: list[str],
    changed_paths: list[str],
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=labels,
        changed_paths=changed_paths,
        head_repository_full_name=FORK_REPOSITORY,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    assert (
        suggester.build_comment_body(
            changed_paths, frozenset(labels), PULL_REQUEST_NUMBER, False
        )
        is None
    )
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    body = recording_github.writes[0][2]
    assert "All set." in body
    assert "repository Actions Policies" in body
    assert "/approve-ci" not in body
    assert "approved-to-run-ci" not in body


def test_non_workflow_change_gets_no_actions_policy_hint(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        changed_paths=[MINICPM_PATH],
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "repository Actions Policies" not in recording_github.writes[0][2]
    assert "will auto-merge" not in recording_github.writes[0][2]


@pytest.mark.parametrize(
    "changed_paths",
    [
        ["Voxt/app/main.go"],
        ["examples/sglive/client/index.html"],
        ["examples/sglive/gateway/executor/browser.py"],
        ["sglang_omni_mlx/runtime/asr.py"],
        ["Voxt/internal/sglive/risk.go", "examples/sglive/tests/test_client_risk.py"],
    ],
)
def test_sglive_voxt_mlx_change_includes_auto_merge_hint(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    changed_paths: list[str],
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        changed_paths=changed_paths,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    body = recording_github.writes[0][2]
    assert "SGLive / Voxt / MLX" in body
    assert "do-not-merge" in body


@pytest.mark.parametrize(
    ("changed_paths", "labels"),
    [
        (["Voxt/app/main.go", MINICPM_PATH], []),
        (["sglang_omni/models/streaming_cascade/pipeline.py"], []),
        (["Voxt/scripts/release.sh"], []),
        (["Voxt/scripts/build-omni.sh"], []),
        (["Voxt/scripts/sglive/check.sh"], []),
        (["examples/sglive/client/index.html"], ["do-not-merge"]),
        (["examples/sglive/client/index.html"], ["hold"]),
        ([".github/workflows/voxtnew-ci.yaml"], []),
    ],
)
def test_out_of_scope_or_opted_out_change_omits_auto_merge_hint(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    changed_paths: list[str],
    labels: list[str],
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=labels,
        changed_paths=changed_paths,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    assert "will auto-merge" not in recording_github.writes[0][2]


def test_existing_comment_for_sglive_voxt_pr_keeps_auto_merge_hint_when_all_set(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[
            {
                "id": 42,
                "login": approval_module.APPROVAL_CREATOR,
                "body": f"{suggester.COMMENT_HEADER}\n\nold body",
            }
        ],
        labels=["run-mac-ci"],
        changed_paths=["Voxt/app/main.go"],
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, body = recording_github.writes[0]
    assert method == "PATCH"
    assert endpoint.endswith("/comments/42")
    assert "All set." in body
    assert "SGLive / Voxt / MLX" in body
    assert "do-not-merge" in body


@pytest.mark.parametrize(
    ("changed_paths", "labels"),
    [
        (["examples/sglive/gateway/executor/browser.py"], ["run-lint-only"]),
        (["Voxt/app/main.go"], ["run-mac-ci"]),
        (["Voxt/README.md"], []),
    ],
)
def test_already_labeled_sglive_voxt_pr_posts_auto_merge_hint_without_existing_comment(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    changed_paths: list[str],
    labels: list[str],
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=labels,
        changed_paths=changed_paths,
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, body = recording_github.writes[0]
    assert method == "POST"
    assert endpoint.endswith(f"/issues/{PULL_REQUEST_NUMBER}/comments")
    assert "All set." in body
    assert "SGLive / Voxt / MLX" in body
    assert "do-not-merge" in body


def test_already_labeled_opted_out_sglive_pr_stays_silent_without_existing_comment(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-lint-only", "do-not-merge"],
        changed_paths=["examples/sglive/gateway/executor/browser.py"],
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert recording_github.writes == []


def test_non_main_base_branch_sglive_pr_omits_auto_merge_hint_and_stays_silent(
    suggester: ModuleType,
    approval_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-lint-only"],
        changed_paths=["examples/sglive/gateway/executor/browser.py"],
        head_repository_full_name=REPOSITORY,
        author_login=MAINTAINER_LOGIN,
        base_ref="release/v0.5",
    )
    patch_github(monkeypatch, suggester, approval_module, recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert recording_github.writes == []


def test_stage_suggestion_workflow_refreshes_on_base_branch_edit_only() -> None:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "pr-ci-stage-suggestion.yml"
    workflow = yaml.load(
        workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )
    assert isinstance(workflow, Mapping)
    pull_request_target = workflow["on"]["pull_request_target"]
    suggest_job = workflow["jobs"]["suggest"]

    assert "edited" in pull_request_target["types"]
    assert "github.event.changes.base != null" in str(suggest_job.get("if", ""))
