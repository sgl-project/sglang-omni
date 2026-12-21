"""Check Omni dependency resolution and unit test environment coverage."""

import importlib.util
import shlex
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github/scripts/omni_missing_dependencies.py"
SPEC = importlib.util.spec_from_file_location("omni_missing_dependencies", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

SHELL_COMMAND_SEPARATORS = frozenset({";", "&&", "||", "|", "&"})


def join_shell_continuations(script_text: str) -> list[str]:
    logical_lines: list[str] = []
    pending = ""
    for raw_line in script_text.splitlines():
        if raw_line.endswith("\\"):
            pending += raw_line[:-1] + " "
        else:
            logical_lines.append(pending + raw_line)
            pending = ""
    if pending:
        logical_lines.append(pending)
    else:
        pass
    return logical_lines


def split_shell_commands(line: str) -> list[list[str]]:
    lexer = shlex.shlex(line, posix=True, punctuation_chars=";|&")
    lexer.whitespace_split = True
    commands: list[list[str]] = []
    current: list[str] = []
    for token in lexer:
        if token in SHELL_COMMAND_SEPARATORS:
            if current:
                commands.append(current)
                current = []
            else:
                pass
        else:
            current.append(token)
    if current:
        commands.append(current)
    else:
        pass
    return commands


def extract_shell_commands(
    script_text: str, markers: tuple[str, ...]
) -> list[list[str]]:
    commands: list[list[str]] = []
    for line in join_shell_continuations(script_text):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        else:
            pass
        if all(marker in stripped for marker in markers):
            commands.extend(split_shell_commands(stripped))
        else:
            pass
    return commands


def parse_pip_install_extras(script_text: str) -> set[str]:
    extras: set[str] = set()
    for command in extract_shell_commands(script_text, ("pip", "install")):
        install_index = -1
        for index in range(len(command) - 1):
            if command[index] == "pip" and command[index + 1] == "install":
                install_index = index + 2
                break
            else:
                pass
        if install_index < 0:
            continue
        else:
            pass
        for token in command[install_index:]:
            if token.startswith(".[") and token.endswith("]"):
                for extra in token.removeprefix(".[").removesuffix("]").split(","):
                    name = extra.strip()
                    if name:
                        extras.add(name)
                    else:
                        pass
            else:
                pass
    return extras


def parse_script_extra_flags(
    script_text: str, *, require_check: bool = False
) -> set[str]:
    extras: set[str] = set()
    for command in extract_shell_commands(
        script_text, ("omni_missing_dependencies.py",)
    ):
        script_index = -1
        for index, token in enumerate(command):
            if token == "omni_missing_dependencies.py" or token.endswith(
                "/omni_missing_dependencies.py"
            ):
                script_index = index
                break
            else:
                pass
        if script_index < 0:
            continue
        else:
            pass
        args = command[script_index + 1 :]
        if any(arg == "--overrides" or arg.startswith("--overrides=") for arg in args):
            continue
        else:
            pass
        if require_check and "--check" not in args:
            continue
        else:
            pass
        index = 0
        while index < len(args):
            token = args[index]
            if token == "--extra" and index + 1 < len(args):
                extras.add(args[index + 1])
                index += 2
            elif token.startswith("--extra="):
                extras.add(token.removeprefix("--extra="))
                index += 1
            else:
                index += 1
    return extras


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


def test_extra_parsers_scope_to_install_and_dependency_commands() -> None:
    workflow_script = (
        """
    # uv pip install -e '.[commented-out]'
    echo '.[not-an-install]' # pip install disabled
    uv pip install --overrides overrides.txt \\
      -e '.[alpha,beta]' ; echo '.[trailing-echo]'
    uv  pip  install '.[gamma]'; pip install '.[delta]'
    """
        + "    uv pip install \\ \n      '.[broken-continuation]'\n"
    )
    shell_script = """
    # python omni_missing_dependencies.py --extra commented-out pyproject.toml
    echo "--extra not-a-dep-check"
    python "${SCRIPT_DIR}/omni_missing_dependencies.py" \\
      --extra alpha --extra=beta pyproject.toml
    python "${SCRIPT_DIR}/omni_missing_dependencies.py" --overrides --extra ignored pyproject.toml
    """
    check_script = """
    python "${SCRIPT_DIR}/omni_missing_dependencies.py" --extra missing-check pyproject.toml
    python "${SCRIPT_DIR}/omni_missing_dependencies.py" --check --extra verified pyproject.toml
    """

    assert parse_pip_install_extras(workflow_script) == {
        "alpha",
        "beta",
        "gamma",
        "delta",
    }
    assert parse_script_extra_flags(shell_script) == {"alpha", "beta"}
    assert parse_script_extra_flags(check_script, require_check=True) == {"verified"}


@pytest.mark.parametrize(
    "filename",
    ["omni-ci.yaml", "prepare_omni_venv.sh", "validate_omni_env_reusable.sh"],
)
def test_unit_test_environment_covers_model_extras(filename: str) -> None:
    project = MODULE.project_config(REPO_ROOT / "pyproject.toml")["project"]
    kernel_extras = {"firered-tts3", "qwen3-tts-cutedsl"}
    image_extras = {"audar-tts", "fishaudio"}
    # note (0xtoward): pyopenjtalk builds from source with CMake and C++, and dubbing tests importorskip it.
    optional_uninstalled_extras = {"index-echo-s2st"}
    expected = (
        set(project["optional-dependencies"])
        - kernel_extras
        - optional_uninstalled_extras
    )

    if filename == "omni-ci.yaml":
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows" / filename).read_text()
        )
        steps = workflow["jobs"]["unit-test-cpu"]["steps"]
        commands = "\n".join(step.get("run", "") for step in steps)
        installed = parse_pip_install_extras(commands)
    else:
        expected -= image_extras
        installed = parse_script_extra_flags(
            (SCRIPT.parent / filename).read_text(),
            require_check=filename == "validate_omni_env_reusable.sh",
        )

    missing = sorted(expected - installed)
    unexpected = sorted(installed - expected)
    assert not missing, f"{filename} missing extras: {missing}"
    assert not unexpected, f"{filename} unexpected extras: {unexpected}"
