"""sgl-omni imports a subcommand only when it runs, and its help stays the same."""

import json
import subprocess
import sys

import pytest
import typer
from typer.testing import CliRunner

from sglang_omni.cli import SUBCOMMAND_SUMMARIES, app, load_subcommand

# Prints which of these are imported after the CLI ran with the given arguments.
REPORT_IMPORTS = """
import json, sys
from typer.testing import CliRunner
from sglang_omni.cli import app
result = CliRunner().invoke(app, {args!r})
print(json.dumps({{
    "exit_code": result.exit_code,
    "imported": [
        name for name in (
            "sglang_omni.cli.check_gpu", "sglang_omni.cli.config", "sglang_omni.cli.serve",
            "torch", "transformers",
        ) if name in sys.modules
    ],
}}))
"""


def run_python(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )


@pytest.mark.parametrize(
    ("args", "exit_code"), [(["--help"], 0), (["no-such-command"], 2)]
)
def test_the_top_level_imports_no_subcommand(args: list[str], exit_code: int) -> None:
    report = json.loads(run_python(REPORT_IMPORTS.format(args=args)).stdout)
    assert report == {"exit_code": exit_code, "imported": []}


def test_check_gpu_does_not_import_the_serve_path() -> None:
    report = json.loads(
        run_python(REPORT_IMPORTS.format(args=["check-gpu", "--help"])).stdout
    )
    assert report["exit_code"] == 0
    assert "sglang_omni.cli.check_gpu" in report["imported"]
    assert "sglang_omni.cli.serve" not in report["imported"]
    assert "sglang_omni.cli.config" not in report["imported"]


@pytest.mark.parametrize("name", list(SUBCOMMAND_SUMMARIES))
def test_the_listed_summary_is_the_one_the_subcommand_declares(name: str) -> None:
    command = load_subcommand(name)
    assert command.name == name
    assert command.help.strip().splitlines()[0] == SUBCOMMAND_SUMMARIES[name]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["check-gpu", "--help"], "--strict"),
        (["serve", "-h"], "--model-path"),
        (["config", "--help"], "resolve"),
        (["config", "explain", "--help"], "Arguments"),
        (["config", "resolve", "--help"], "--variant"),
    ],
)
def test_a_subcommand_shows_its_own_help(args: list[str], expected: str) -> None:
    result = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}).invoke(
        app, args
    )
    assert result.exit_code == 0, result.output
    assert expected in result.output


def test_the_group_knows_every_subcommand_name() -> None:
    # note (panxyz123): Typer suggests a name for a mistyped subcommand from this mapping.
    assert list(typer.main.get_command(app).commands) == list(SUBCOMMAND_SUMMARIES)
