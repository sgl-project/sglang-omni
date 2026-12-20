# SPDX-License-Identifier: Apache-2.0
"""Verify diff-scoped strict coding-style enforcement and supplemental AST checks."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_diff_style.py"
STRICT_CONFIG_PATH = REPO_ROOT / ".ruff-diff-strict.toml"

SPEC = importlib.util.spec_from_file_location("check_diff_style", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["check_diff_style"] = MODULE
SPEC.loader.exec_module(MODULE)


def find_ruff_binary() -> str:
    discovered = shutil.which("ruff")
    if discovered is not None:
        return discovered
    else:
        pytest.skip("ruff executable is not installed in PATH")


def make_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".ruff-diff-strict.toml").write_text(
        STRICT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (repo / "sglang_omni" / "models" / "alpha").mkdir(parents=True)
    (repo / "sglang_omni" / "models" / "beta").mkdir(parents=True)
    (repo / "sglang_omni" / "models" / "shared_common").mkdir(parents=True)
    (repo / "sglang_omni" / "cli").mkdir(parents=True)
    (repo / "sglang_omni" / "vendor").mkdir(parents=True)
    (repo / "tests" / "unit_test" / "alpha").mkdir(parents=True)

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    return repo


def commit_all(repo: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_parse_added_lines_extracts_single_multi_and_skips_pure_deletions() -> None:
    diff = """diff --git a/sglang_omni/a.py b/sglang_omni/a.py
--- a/sglang_omni/a.py
+++ b/sglang_omni/a.py
@@ -1,2 +1,3 @@
+line1
+line2
+line3
@@ -10,2 +11,0 @@
@@ -20 +20 @@
+single
diff --git a/sglang_omni/deleted.py b/sglang_omni/deleted.py
--- a/sglang_omni/deleted.py
+++ /dev/null
@@ -1,3 +0,0 @@
"""

    assert MODULE.parse_added_lines(diff) == {
        "sglang_omni/a.py": {1, 2, 3, 20},
    }


def test_ast_rules_catch_all_supplemental_violations_with_no_false_positives() -> None:
    models = frozenset({"alpha", "beta"})
    prod_source = """from sglang_omni.models.beta.stages import BetaStage
from sglang_omni.models.shared_common.utils import ok_helper
from sglang_omni.models.weight_loader import load_weights
from typing import TYPE_CHECKING, Callable, TypeVar

if TYPE_CHECKING:
    from sglang_omni.models.alpha.types import AlphaType
else:
    pass

T = TypeVar("T")

def bad(
    request_id: str,
    mapping: dict,
    callback: Callable[[int], int],
    tensor: object,
) -> list:
    \"\"\"Docstring before del.\"\"\"
    del request_id
    logger.info("Loading %s count=%d", mapping, 1)
    logger.info("Percent 100%% literal", extra={"k": "v"})
    logger.info(f"Good f-string {mapping}")
    used = tensor
    del tensor
    return [used]
"""

    violations = MODULE.check_ast_rules(
        Path("sglang_omni/models/alpha/runner.py"), prod_source, models
    )
    by_code = {(v.code, v.start_line) for v in violations}

    assert ("OMNI002", 1) in by_code
    assert ("OMNI006", 6) in by_code
    assert ("OMNI006", 7) in by_code
    assert ("OMNI003", 11) in by_code
    assert ("OMNI003", 15) in by_code
    assert ("OMNI003", 16) in by_code
    assert ("OMNI003", 18) in by_code
    assert ("OMNI004", 20) in by_code
    assert ("OMNI001", 21) in by_code
    assert not any(
        v.start_line in {2, 3, 22, 23, 25} for v in violations
    ), f"unexpected violations on allowed constructs: {violations}"


def test_ast_rules_respect_explicit_noqa_and_reject_bare_noqa() -> None:
    models = frozenset({"alpha", "beta"})
    source = """def f(x: dict, y: list) -> None:
    logger.info("kept %s", x)  # noqa: OMNI001  # explicit reason
    logger.info("bare %s", y)  # noqa
"""

    violations = MODULE.check_ast_rules(
        Path("sglang_omni/models/alpha/x.py"), source, models
    )
    codes_and_lines = [(v.code, v.start_line) for v in violations]

    assert ("OMNI001", 2) not in codes_and_lines
    assert ("OMNI001", 3) in codes_and_lines


def test_test_imports_test_catches_test_modules_and_allows_suite_packages() -> None:
    source = """import tests.test_model
from tests.test_model import tts_ci_config
from tests.test_model.test_tts_ci import helper
from .test_other import fake_data
from . import test_sibling
from tests.unit_test.fixtures.duplex_fakes import FakePeer
"""

    violations = MODULE.check_ast_rules(
        Path("tests/unit_test/alpha/test_sample.py"), source, frozenset()
    )
    lines = [v.start_line for v in violations]

    assert lines == [3, 4, 5]
    assert all(v.code == "OMNI005" for v in violations)


def test_diff_mode_ignores_untouched_legacy_debt_and_catches_new_violations(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)

    legacy_file = repo / "sglang_omni" / "models" / "alpha" / "legacy.py"
    legacy_file.write_text(
        """from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import os
else:
    pass


def legacy_function(cb: Callable[[int], int]) -> int:
    import math

    logger.info("legacy %s", cb)
    return math.floor(cb(1))
""",
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "base with legacy debt")

    legacy_file.write_text(
        legacy_file.read_text(encoding="utf-8")
        + "\n\ndef clean_addition(value: int) -> int:\n    return value + 1\n",
        encoding="utf-8",
    )
    commit_all(repo, "clean edit on legacy file")
    clean_diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    clean_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        MODULE.parse_added_lines(clean_diff),
    )
    assert (
        clean_violations == []
    ), f"clean addition on legacy file failed: {clean_violations}"

    legacy_file.write_text(
        legacy_file.read_text(encoding="utf-8")
        + """

def bad_addition(unused: int, cb: Callable[[int], int]) -> dict:
    del unused
    import json

    print("debug")
    logger.info("bad %s", json.dumps({}))
    return {"v": cb(1)}
""",
        encoding="utf-8",
    )
    commit_all(repo, "introduce new style violations")
    bad_diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    bad_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        MODULE.parse_added_lines(bad_diff),
    )
    found_codes = {v.code for v in bad_violations}

    assert {"OMNI001", "OMNI003", "OMNI004", "PLC0415", "T201"}.issubset(
        found_codes
    ), bad_violations
    assert all(v.start_line >= 18 for v in bad_violations), bad_violations


def test_diff_mode_allows_print_in_cli_and_vendor_is_excluded(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    base_sha = commit_all(repo, "initial")

    (repo / "sglang_omni" / "cli" / "demo.py").write_text(
        'def run() -> None:\n    print("cli ok")\n',
        encoding="utf-8",
    )
    (repo / "sglang_omni" / "vendor" / "vendored.py").write_text(
        "def run(x: dict) -> None:\n    import os\n    print(os.getcwd())\n",
        encoding="utf-8",
    )
    commit_all(repo, "add cli and vendor files")
    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        MODULE.parse_added_lines(diff),
    )

    assert violations == []


def test_dynamic_base_ratchet_ignores_reformatted_legacy_lines_and_catches_new_debt(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)

    legacy = repo / "sglang_omni" / "models" / "alpha" / "reformat.py"
    legacy.write_text(
        """import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os
else:
    pass

logger = logging.getLogger(__name__)


def existing(name: str) -> None:
    logger.info("legacy %s", name)
""",
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "base")

    legacy.write_text(
        """import logging
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import os
else:
    pass

logger = logging.getLogger(__name__)


def existing(name: Literal["a", "b"]) -> None:
    logger.info(
        "legacy %s",
        name,
    )
""",
        encoding="utf-8",
    )
    commit_all(repo, "reformat legacy lines and add Literal")
    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    reformat_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(c.added_lines) for path, c in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )
    assert (
        reformat_violations == []
    ), f"reformatting legacy lines should not fail: {reformat_violations}"

    legacy.write_text(
        """import logging
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import os
    import sys
else:
    pass

logger = logging.getLogger(__name__)


def existing(name: Literal["a", "b"]) -> None:
    logger.info(
        "legacy %s",
        name,
    )
    logger.warning("brand new %s", name)
""",
        encoding="utf-8",
    )
    commit_all(repo, "add net-new violations")
    diff2 = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes2 = MODULE.parse_diff_changes(diff2)
    net_new = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(c.added_lines) for path, c in changes2.items()},
        base_ref=base_sha,
        changes=changes2,
    )
    assert {(v.code, v.start_line) for v in net_new} == {
        ("OMNI006", 6),
        ("OMNI001", 18),
    }
