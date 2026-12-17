"""Check Omni dependency resolution and unit test environment coverage."""

import importlib.util
import shlex
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github/scripts/omni_missing_dependencies.py"
SPEC = importlib.util.spec_from_file_location("omni_missing_dependencies", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_missing_requirements(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """[project]
dependencies = [
  "packaging>=1",
  "packaging>999",
  "definitely-not-installed",
  "also-not-installed; python_version < '1'",
]

[tool.uv]
override-dependencies = ["protobuf>=6,<7"]
"""
    )

    assert MODULE.missing_requirements(pyproject) == [
        "packaging>999",
        "definitely-not-installed",
    ]

    assert MODULE.override_requirements(pyproject) == ["protobuf>=6,<7"]


@pytest.mark.parametrize(
    "filename",
    ["omni-ci.yaml", "prepare_omni_venv.sh", "validate_omni_env_reusable.sh"],
)
def test_unit_test_environment_covers_model_extras(filename: str) -> None:
    project = MODULE.project_config(REPO_ROOT / "pyproject.toml")["project"]
    kernel_extras = {"firered-tts3", "qwen3-tts-cutedsl"}
    image_extras = {"audar-tts", "fishaudio"}
    expected = set(project["optional-dependencies"]) - kernel_extras

    if filename == "omni-ci.yaml":
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows" / filename).read_text()
        )
        steps = workflow["jobs"]["unit-test-cpu"]["steps"]
        commands = "\n".join(step.get("run", "") for step in steps)
        installed = {
            extra
            for flag, value in pairwise(shlex.split(commands, comments=True))
            if flag == "-e" and value.startswith(".[")
            for extra in value.removeprefix(".[").removesuffix("]").split(",")
        }
    else:
        expected -= image_extras
        arguments = shlex.split((SCRIPT.parent / filename).read_text(), comments=True)
        installed = {name for flag, name in pairwise(arguments) if flag == "--extra"}

    missing = sorted(expected - installed)
    unexpected = sorted(installed - expected)
    assert not missing, f"{filename} missing extras: {missing}"
    assert not unexpected, f"{filename} unexpected extras: {unexpected}"
