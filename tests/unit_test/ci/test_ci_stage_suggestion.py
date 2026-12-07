# SPDX-License-Identifier: Apache-2.0
"""The stage suggestion names /tag-and-rerun-ci targets that test what a pull request changes."""

import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS = "sglang_omni/models"
MINICPM_PATH = f"{MODELS}/minicpm_o/config.py"
MARKER = "<!-- ci-stage-suggestion -->"
REPOSITORY = "example/example"
FORK_REPOSITORY = "contributor/example"
PULL_REQUEST_NUMBER = 42
WHISPER_PATH = f"{MODELS}/whisper_asr/sglang_model.py"
TEST_ONLY_PATH = "tests/unit_test/cpu/test_example.py"
DOCS_ONLY_PATH = "docs/developer_reference/ci_labels.md"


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
def suggester(resolver: ModuleType) -> ModuleType:
    return importlib.import_module("suggest_ci_stages")


class RecordingGithub:
    """Answers the three pull request reads and records every comment write."""

    def __init__(
        self,
        comments: list[dict[str, str | int]],
        labels: list[str] | None = None,
        changed_paths: list[str] | None = None,
        head_repository: str | None = FORK_REPOSITORY,
    ) -> None:
        self.comments = comments
        self.labels = labels if labels is not None else []
        self.changed_paths = (
            changed_paths if changed_paths is not None else [MINICPM_PATH]
        )
        self.head_repository = head_repository
        self.writes: list[tuple[str, str, str]] = []

    def __call__(self, arguments: list[str]) -> str:
        endpoint = next(
            argument for argument in arguments if argument.startswith("repos/")
        )
        if "--method" in arguments:
            self.writes.append(
                (arguments[1], endpoint, arguments[-1].removeprefix("body="))
            )
            return ""
        elif endpoint.endswith("/files"):
            return "".join(f"{path}\n" for path in self.changed_paths)
        elif endpoint.endswith("/comments"):
            return "".join(f"{json.dumps(comment)}\n" for comment in self.comments)
        else:
            head_repository_payload = (
                {"full_name": self.head_repository}
                if self.head_repository is not None
                else None
            )
            return json.dumps(
                {
                    "draft": False,
                    "labels": [{"name": label} for label in self.labels],
                    "head": {"repo": head_repository_payload},
                }
            )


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
    changed_paths = ["sglang_omni/serve/launcher.py"]

    assert resolver.suggest_shared_code_targets(
        changed_paths, frozenset({"run-unit-test-ci-only"})
    ) == ["asr", "tts", "omni"]
    assert (
        resolver.suggest_shared_code_targets(changed_paths, frozenset({"run-tts-ci"}))
        == []
    )


def test_the_bot_rewrites_its_own_comment_and_leaves_one_a_person_wrote(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        [
            {"id": 1, "body": f"{MARKER}\npasted by hand", "user_type": "User"},
            {"id": 2, "body": f"{MARKER}\nstale", "user_type": "Bot"},
        ]
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert [
        (method, endpoint) for method, endpoint, body in recording_github.writes
    ] == [("PATCH", f"repos/{REPOSITORY}/issues/comments/2")]


def test_an_unchanged_suggestion_is_not_written_again(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_run = RecordingGithub([])
    monkeypatch.setattr(suggester, "call_github", first_run)
    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)
    written_body = first_run.writes[0][2]
    second_run = RecordingGithub([{"id": 2, "body": written_body, "user_type": "Bot"}])
    monkeypatch.setattr(suggester, "call_github", second_run)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert "/tag-and-rerun-ci minicpmo full-duplex" in written_body
    assert second_run.writes == []


def test_fork_pull_request_with_stage_label_and_no_ci_approved_prompts_for_approve_ci(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository=FORK_REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "POST"
    assert endpoint == f"repos/{REPOSITORY}/issues/{PULL_REQUEST_NUMBER}/comments"
    assert "/approve-ci" in written_body
    assert "ci-approved" in written_body
    assert "All set." not in written_body


def test_fork_pull_request_with_run_lint_only_does_not_prompt_for_ci_approved(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["run-lint-only"],
        changed_paths=[DOCS_ONLY_PATH],
        head_repository=FORK_REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert recording_github.writes == []


def test_same_repository_pull_request_with_stage_label_and_no_ci_approved_reports_all_set(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[{"id": 7, "body": f"{MARKER}\nstale", "user_type": "Bot"}],
        labels=["run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository=REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "PATCH"
    assert endpoint == f"repos/{REPOSITORY}/issues/comments/7"
    assert "All set." in written_body
    assert "/approve-ci" not in written_body


def test_fork_pull_request_with_ci_approved_and_stage_label_reports_all_set(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[{"id": 9, "body": f"{MARKER}\nneeds approval", "user_type": "Bot"}],
        labels=["ci-approved", "run-whisper-large-v3"],
        changed_paths=[WHISPER_PATH],
        head_repository=FORK_REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "PATCH"
    assert endpoint == f"repos/{REPOSITORY}/issues/comments/9"
    assert "All set." in written_body
    assert "/approve-ci" not in written_body


def test_pull_request_with_ci_approved_and_no_target_label_prompts_for_target_label(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=["ci-approved"],
        changed_paths=[TEST_ONLY_PATH],
        head_repository=FORK_REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    method, endpoint, written_body = recording_github.writes[0]
    assert method == "POST"
    assert endpoint == f"repos/{REPOSITORY}/issues/{PULL_REQUEST_NUMBER}/comments"
    assert "/tag-and-rerun-ci unit-test" in written_body
    assert "All set." not in written_body


def test_fork_pull_request_with_missing_model_target_notes_that_command_adds_ci_approved(
    suggester: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_github = RecordingGithub(
        comments=[],
        labels=[],
        changed_paths=[WHISPER_PATH],
        head_repository=FORK_REPOSITORY,
    )
    monkeypatch.setattr(suggester, "call_github", recording_github)

    suggester.update_stage_suggestion(REPOSITORY, PULL_REQUEST_NUMBER)

    assert len(recording_github.writes) == 1
    written_body = recording_github.writes[0][2]
    assert "/tag-and-rerun-ci whisper-asr" in written_body
    assert "ci-approved" in written_body
    assert "/approve-ci" in written_body
