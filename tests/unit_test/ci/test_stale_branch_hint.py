# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the CI stale-branch rebase hint script."""

from __future__ import annotations

import importlib.util
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / ".github"
    / "scripts"
    / "check_stale_branch_hint.py"
)


def load_hint_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_stale_branch_hint_mod", SCRIPT_PATH
    )
    assert (
        spec is not None and spec.loader is not None
    ), "could not load hint script spec"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


HINT = load_hint_module()


class FakeApiClient:
    """In-memory GitHub REST client mapping API paths to canned responses."""

    def __init__(self, responses: dict[str, object]) -> None:
        self.responses = responses

    def get_json(self, path: str) -> object:
        value = self.responses[path]
        if isinstance(value, Exception):
            raise value
        else:
            return value

    def get_text(self, path: str) -> str:
        return str(self.responses[path])


def test_extract_failed_test_paths_prefers_explicit_failures_over_fixtures_and_warnings() -> (
    None
):
    warning_lines = [
        f"2026-12-24T08:24:0{i}Z tests/unit_test/warn/test_w{i}.py:10: UserWarning: noisy"
        for i in range(12)
    ]
    sample_log = "\n".join(
        [
            *warning_lines,
            "2026-12-24T08:24:38.52Z tests/conftest.py:42: AssertionError",
            "2026-12-24T08:24:40.50Z \x1b[31mFAILED tests/unit_test/irodori_tts/test_codec.py::test_x\x1b[0m",
            "2026-12-24T08:24:40.51Z ERROR ./tests/unit_test/foo/test_bar.py::test_collect",
            "2026-12-24T08:24:40.52Z sglang_omni/models/irodori_tts/codec.py:99: RuntimeError",
        ]
    )

    paths = HINT.extract_failed_test_paths(sample_log)

    assert paths == [
        "tests/unit_test/irodori_tts/test_codec.py",
        "tests/unit_test/foo/test_bar.py",
    ], "explicit FAILED/ERROR lines must exclude fixtures, warnings, and source frames"


def test_extract_failed_test_paths_supports_verbose_and_xdist_before_summary() -> None:
    sample_log = "\n".join(
        [
            "2026-12-24T08:24:10Z tests/unit_test/foo/test_verbose.py::test_one PASSED [ 25%]",
            "2026-12-24T08:24:11Z tests/unit_test/foo/test_verbose.py::test_two FAILED [ 50%]",
            "2026-12-24T08:24:12Z [gw0] [ 75%] FAILED tests/unit_test/bar/test_xdist.py::TestA::test_case",
            "2026-12-24T08:24:13Z [gw1] ERROR tests/unit_test/baz/test_worker.py::test_setup",
        ]
    )

    paths = HINT.extract_failed_test_paths(sample_log)

    assert paths == [
        "tests/unit_test/foo/test_verbose.py",
        "tests/unit_test/bar/test_xdist.py",
        "tests/unit_test/baz/test_worker.py",
    ], "verbose and xdist failure lines must be parsed without a short test summary"


def test_extract_failed_test_paths_falls_back_to_non_warning_test_traceback() -> None:
    sample_log = "\n".join(
        [
            "2026-12-24T08:24:01Z tests/unit_test/noisy/test_warn.py:12: DeprecationWarning: old",
            "2026-12-24T08:24:02Z tests/conftest.py:42: AssertionError",
            "2026-12-24T08:24:03Z tests/unit_test/real/test_crash.py:88: RuntimeError",
            "2026-12-24T08:24:04Z =============================== warnings summary ===============================",
            "2026-12-24T08:24:05Z tests/unit_test/noisy/test_summary_warn.py:5: something",
        ]
    )

    paths = HINT.extract_failed_test_paths(sample_log)

    assert paths == [
        "tests/unit_test/real/test_crash.py"
    ], "traceback fallback must skip warnings and conftest frames when a test file exists"


def test_extract_failed_test_paths_retains_only_final_retry_attempt() -> None:
    sample_log = "\n".join(
        [
            "2026-12-24T08:21:14Z ##[group]unit-test-cpu-2 attempt 1/3",
            "2026-12-24T08:22:00Z FAILED tests/unit_test/flaky/test_recovered.py::test_once",
            "2026-12-24T08:22:01Z ##[endgroup]",
            "2026-12-24T08:23:05Z ##[group]unit-test-cpu-2 attempt 2/3",
            "2026-12-24T08:23:50Z FAILED tests/unit_test/real/test_persistent.py::test_again",
            "2026-12-24T08:23:51Z ##[endgroup]",
        ]
    )

    paths = HINT.extract_failed_test_paths(sample_log)

    assert paths == [
        "tests/unit_test/real/test_persistent.py"
    ], "earlier recovered retry attempts must not contribute failed test files"


def test_run_from_env_warns_and_writes_summary_when_failed_test_changed_on_base(
    tmp_path: Path,
) -> None:
    repo = "sgl-project/sglang-omni"
    run_id = "51543626194"
    head = "818efbf59d"
    base = "43301ed354"
    test_path = "tests/unit_test/irodori_tts/test_codec.py"
    summary_file = tmp_path / "summary.md"
    client = FakeApiClient(
        {
            f"repos/{repo}/compare/main...{head}": {
                "behind_by": 331,
                "merge_base_commit": {"sha": base},
            },
            f"repos/{repo}/actions/runs/{run_id}/attempts/1/jobs?per_page=100&page=1": {
                "jobs": [
                    {"id": 99, "name": "setup - omni venv", "conclusion": "failure"},
                    {"id": 100, "name": "omni-ci-gate", "conclusion": "failure"},
                    {"id": 101, "name": "unit-test-cpu-2", "conclusion": "failure"},
                    {"id": 102, "name": "unit-test-cpu-3", "conclusion": "success"},
                    {
                        "id": 103,
                        "name": "prefetch - HF weights",
                        "conclusion": "failure",
                    },
                    {
                        "id": 104,
                        "name": "cleanup - reclaim ephemeral run home",
                        "conclusion": "failure",
                    },
                ]
            },
            f"repos/{repo}/actions/jobs/101/logs": (
                f"2026-12-24T08:24:40Z FAILED {test_path}::test_x\n"
            ),
            f"repos/{repo}/commits?sha=main&path=tests%2Funit_test%2Firodori_tts%2Ftest_codec.py&per_page=1": [
                {
                    "sha": "d1a6d36b75",
                    "commit": {"message": "[Test] Fix codec | flaky\n\nbody"},
                }
            ],
            f"repos/{repo}/commits?sha={base}&path=tests%2Funit_test%2Firodori_tts%2Ftest_codec.py&per_page=1": [
                {"sha": "aaaa111111", "commit": {"message": "Add codec test"}}
            ],
        }
    )
    lines: list[str] = []

    code = HINT.run_from_env(
        {
            "GITHUB_REPOSITORY": repo,
            "GITHUB_RUN_ID": run_id,
            "BASE_REF": "main",
            "HEAD_SHA": head,
            "GITHUB_STEP_SUMMARY": str(summary_file),
        },
        client_factory=lambda _token: client,
        stdout_writer=lines.append,
    )

    assert code == 0, "hint script must never fail CI"
    assert len(lines) == 1 and lines[0].startswith(
        f"::warning file={test_path}::"
    ), "expected one file-scoped warning annotation"
    assert (
        "331 commit(s) behind main" in lines[0] and "d1a6d36b" in lines[0]
    ), "warning must report commit lag and latest base commit sha"
    summary = summary_file.read_text(encoding="utf-8")
    assert (
        f"`{test_path}`" in summary
        and "`unit-test-cpu-2`" in summary
        and "\\|" in summary
    ), "summary must list escaped commit message, failed file, and failed job"


@pytest.mark.parametrize(
    ("behind_by", "expected_fragment"),
    [
        (0, "up to date with main"),
        (42, "none of the 1 failed test file(s) changed on main"),
    ],
    ids=["up_to_date_branch", "failed_file_unchanged_on_base"],
)
def test_run_from_env_emits_no_warning_when_failed_test_is_not_stale(
    tmp_path: Path, behind_by: int, expected_fragment: str
) -> None:
    repo = "sgl-project/sglang-omni"
    head = "12345678"
    base = "abcdef12"
    summary_file = tmp_path / "summary.md"
    client = FakeApiClient(
        {
            f"repos/{repo}/compare/main...{head}": {
                "behind_by": behind_by,
                "merge_base_commit": {"sha": base},
            },
            f"repos/{repo}/actions/runs/99/attempts/1/jobs?per_page=100&page=1": {
                "jobs": [
                    {"id": 201, "name": "unit-test-cpu-0", "conclusion": "failure"}
                ]
            },
            f"repos/{repo}/actions/jobs/201/logs": (
                "FAILED tests/unit_test/test_demo.py::test_a\n"
            ),
            f"repos/{repo}/commits?sha=main&path=tests%2Funit_test%2Ftest_demo.py&per_page=1": [
                {"sha": "same1111", "commit": {"message": "Initial"}}
            ],
            f"repos/{repo}/commits?sha={base}&path=tests%2Funit_test%2Ftest_demo.py&per_page=1": [
                {"sha": "same1111", "commit": {"message": "Initial"}}
            ],
        }
    )
    lines: list[str] = []

    code = HINT.run_from_env(
        {
            "GITHUB_REPOSITORY": repo,
            "GITHUB_RUN_ID": "99",
            "BASE_REF": "main",
            "HEAD_SHA": head,
            "GITHUB_STEP_SUMMARY": str(summary_file),
        },
        client_factory=lambda _token: client,
        stdout_writer=lines.append,
    )

    assert (
        code == 0 and expected_fragment in lines[0]
    ), "expected quiet exit when not stale"
    assert not any(
        line.startswith("::warning") for line in lines
    ), "must not warn without stale match"
    assert not summary_file.exists(), "summary must not be written without stale match"


def test_run_from_env_returns_zero_on_api_error() -> None:
    client = FakeApiClient(
        {"repos/a/b/compare/main...1234": urllib.error.URLError("offline")}
    )
    lines: list[str] = []

    code = HINT.run_from_env(
        {"GITHUB_REPOSITORY": "a/b", "GITHUB_RUN_ID": "1", "HEAD_SHA": "1234"},
        client_factory=lambda _token: client,
        stdout_writer=lines.append,
    )

    assert (
        code == 0 and "GitHub API error" in lines[0]
    ), "API error must fail open with neutral log"


def test_redirect_handler_strips_authorization_only_across_hosts() -> None:
    handler = HINT.CrossHostAuthStrippingRedirectHandler()
    url = "https://api.github.com/repos/a/b/actions/jobs/1/logs"
    headers = {"Authorization": "Bearer secret"}

    same_host = handler.redirect_request(
        urllib.request.Request(url, headers=headers),
        None,
        302,
        "Found",
        {},
        "https://api.github.com/other",
    )
    cross_host = handler.redirect_request(
        urllib.request.Request(url, headers=headers),
        None,
        302,
        "Found",
        {},
        "https://pipelinesghubeus1.actions.githubusercontent.com/signed",
    )

    assert (
        same_host is not None
        and same_host.get_header("Authorization") == "Bearer secret"
    ), "same-host redirect must keep Authorization"
    assert (
        cross_host is not None and cross_host.get_header("Authorization") is None
    ), "cross-host redirect must strip Authorization"
