"""Launch arguments and the YAML file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from gateway import config

ROOT = Path(__file__).parent.parent


def test_argument_wins_over_file(tmp_path: Path) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text("max_steps: 30\nvad_rms: 700\nfront_ws: off\ndump_dir:\n")
    loaded = config.from_command_line(["--config", str(file), "--max-steps", "40"])
    assert (loaded.max_steps, loaded.vad_rms) == (40, 700)
    assert (loaded.front_ws, loaded.dump_dir, loaded.port) == ("", None, 8900)


def test_legacy_variables_warn_once_without_applying_or_showing_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Old launch scripts silently started the gateway with different settings."""
    environment = {
        "DESKTOP": "1",
        "MAX_STEPS": "90",
        "STATUS_BAR": "0",
        "NATIVE_CLIENT_URL": "ws://hunter2",
        "CALLS_PER_STEP": "9",
        "EXECUTOR_THINKING": "1",
    }
    with patch.dict("os.environ", environment, clear=True):
        loaded = config.from_command_line(["--max-steps", "7"])
    assert (loaded.desktop, loaded.max_steps, loaded.status_bar) == (False, 7, True)
    warning = capsys.readouterr().err
    assert len(warning.splitlines()) == 1
    assert "DESKTOP (use --desktop" in warning
    assert "MAX_STEPS (use --max-steps)" in warning
    assert "STATUS_BAR" in warning and "--no-status-bar" in warning
    assert "NATIVE_CLIENT_URL (derived from --host and --port)" in warning
    assert "CALLS_PER_STEP (fixed)" in warning
    assert "EXECUTOR_THINKING (removed)" in warning
    assert "hunter2" not in warning


def test_current_and_unrelated_environment_variables_do_not_warn(
    capsys: pytest.CaptureFixture[str],
) -> None:
    environment = {
        "EXECUTOR_API_KEY": "hunter2",
        "SPECULATE": "1",
        "HOST": "localhost",
        "PORT": "9000",
        "EXECUTOR_NOTES": "1",
    }
    with patch.dict("os.environ", environment, clear=True):
        config.from_command_line([])
    assert capsys.readouterr().err == ""


def test_defaults_leave_the_front_off_and_vision_on_the_executor() -> None:
    loaded = config.from_command_line(["--executor-model", "m"])
    assert loaded.front_ws == ""
    assert loaded.vision_model == "m"
    assert loaded.vision_base_url == loaded.executor_base_url
    assert config.from_command_line(["--vision-model", "v"]).vision_model == "v"


@pytest.mark.parametrize(
    "line",
    [
        "max_step: 3",
        "max_steps: many",
        "- desktop",
        "off: 1",
        "executor_api_key: hunter2",
    ],
)
def test_a_bad_file_stops_the_start_without_showing_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str
) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text(line + "\n")
    with pytest.raises(SystemExit):
        config.from_command_line(["--config", str(file)])
    assert "hunter2" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "shown"),
    [
        (["--max-step", "3"], "--max-step"),
        (["--executor-api-key", "hunter2"], "--executor-api-key"),
        (["--executor-api-key=hunter2"], "--executor-api-key"),
        (["hunter2"], "extra values"),
    ],
)
def test_an_unknown_argument_stops_the_start_without_showing_its_value(
    capsys: pytest.CaptureFixture[str], arguments: list[str], shown: str
) -> None:
    with pytest.raises(SystemExit):
        config.from_command_line(arguments)
    error = capsys.readouterr().err
    assert error.endswith(f"unrecognized arguments: {shown}\n")
    assert "hunter2" not in error


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("0.0.0.0", "ws://127.0.0.1:9000/ws"),
        ("::1", "ws://[::1]:9000/ws"),
    ],
)
def test_native_client_url_follows_the_port(host: str, url: str) -> None:
    loaded = config.from_command_line(["--host", host, "--port", "9000"])
    assert loaded.native_client_url == url


def test_the_entry_point_sets_the_arguments_before_they_are_read() -> None:
    code = (
        "import runpy, sys, uvicorn\n"
        "def run(app, **options):\n"
        "    from gateway import executor\n"
        "    print(app, options['port'], executor.MAX_STEPS)\n"
        "uvicorn.run = run\n"
        "sys.argv = ['gateway', '--port', '9000', '--max-steps', '7']\n"
        "runpy.run_module('gateway', run_name='__main__')\n"
    )
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert shown.stdout.split() == ["gateway.server:app", "9000", "7"], shown.stderr
