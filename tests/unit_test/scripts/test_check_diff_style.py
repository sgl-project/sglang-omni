# SPDX-License-Identifier: Apache-2.0
"""Verify diff-scoped strict coding-style enforcement and supplemental AST checks."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import check_diff_style as MODULE

REPO_ROOT = Path(__file__).resolve().parents[3]
STRICT_CONFIG_PATH = REPO_ROOT / ".ruff-diff-strict.toml"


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
    (repo / "sglang_omni" / "models" / "vad").mkdir(parents=True)
    (repo / "sglang_omni" / "models" / "streaming_cascade").mkdir(parents=True)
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
from sglang_omni.models import beta
from typing import Annotated, TYPE_CHECKING, Callable, TypeVar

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
    tags: Annotated[list[str], Field(default_factory=list)],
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
    assert ("OMNI002", 4) in by_code
    assert ("OMNI006", 7) in by_code
    assert ("OMNI006", 8) in by_code
    assert ("OMNI003", 12) in by_code
    assert ("OMNI003", 16) in by_code
    assert ("OMNI003", 17) in by_code
    assert ("OMNI003", 20) in by_code
    assert ("OMNI004", 22) in by_code
    assert ("OMNI001", 23) in by_code
    assert not any(
        v.start_line in {2, 3, 19, 24, 25, 27} for v in violations
    ), f"unexpected violations on allowed constructs: {violations}"


def test_ast_rules_respect_explicit_noqa_and_reject_bare_noqa() -> None:
    models = frozenset({"alpha", "beta"})
    source = """def f(x: dict, y: list) -> None:
    logger.info("kept %s", x)  # noqa: OMNI001  # explicit reason
    logger.info(
        "multiline %s",
        x,
    )  # noqa: OMNI001
    logger.info("space %s", x)  # noqa: PLC0415 OMNI001
    logger.info("bare %s", y)  # noqa
"""

    violations = MODULE.check_ast_rules(
        Path("sglang_omni/models/alpha/x.py"), source, models
    )
    codes_and_lines = [(v.code, v.start_line) for v in violations]

    assert ("OMNI001", 2) not in codes_and_lines
    assert ("OMNI001", 3) not in codes_and_lines
    assert ("OMNI001", 7) not in codes_and_lines
    assert ("OMNI001", 8) in codes_and_lines


def test_test_imports_test_catches_test_modules_and_allows_suite_packages() -> None:
    source = """import tests.test_model
from tests.test_model import tts_ci_config
from tests.test_model.test_tts_ci import helper
from .test_other import fake_data
from . import test_sibling
from tests.unit_test.fixtures.duplex_fakes import FakePeer
from tests.unit_test.alpha import test_other
from tests.test_model import test_tts_ci
from ..beta import test_beta_case
from tests.unit_test.fun_asr.test_model import helper as fun_asr_helper
from tests.unit_test.fun_asr import test_model
import tests.unit_test.fun_asr.test_model
"""

    violations = MODULE.check_ast_rules(
        Path("tests/unit_test/alpha/test_sample.py"), source, frozenset()
    )
    lines = [v.start_line for v in violations]

    assert lines == [3, 4, 5, 7, 8, 9, 10, 11, 12]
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
    try:
        import sys
    except ImportError:
        pass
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
        ("OMNI006", 7),
        ("OMNI001", 21),
    }


def test_cross_scope_renames_and_special_filenames_are_checked(tmp_path: Path) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    (repo / "sglang_omni" / "runtime").mkdir(parents=True)
    vendor_file = repo / "sglang_omni" / "vendor" / "dirty.py"
    vendor_file.write_text(
        "def run() -> None:\n    import os\n    print(os.getcwd())\n",
        encoding="utf-8",
    )
    cli_file = repo / "sglang_omni" / "cli" / "demo.py"
    cli_file.write_text(
        'def show(latency_ms: int) -> None:\n    print(f"latency {latency_ms}")\n',
        encoding="utf-8",
    )
    same_scope = repo / "sglang_omni" / "models" / "alpha" / "old_name.py"
    same_scope.write_text(
        'def legacy() -> None:\n    print("kept")\n',
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "seed vendor cli and model files")

    vendor_file.rename(repo / "sglang_omni" / "runtime" / "dirty.py")
    cli_moved = repo / "sglang_omni" / "runtime" / "demo.py"
    cli_file.unlink()
    cli_moved.write_text(
        'def show(latency_ms: int) -> None:\n    print(f"latency in ms {latency_ms}")\n',
        encoding="utf-8",
    )
    same_scope.rename(repo / "sglang_omni" / "models" / "alpha" / "new_name.py")
    (repo / "sglang_omni" / "models" / "alpha" / "my test.py").write_text(
        "print(missing_one)\n", encoding="utf-8"
    )
    (repo / "sglang_omni" / "models" / "alpha" / "中文.py").write_text(
        "print(missing_two)\n", encoding="utf-8"
    )
    commit_all(repo, "cross scope renames and special filenames")

    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(c.added_lines) for path, c in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )
    found = {(v.path, v.code) for v in violations}

    assert ("sglang_omni/runtime/dirty.py", "PLC0415") in found
    assert ("sglang_omni/runtime/dirty.py", "T201") in found
    assert ("sglang_omni/runtime/demo.py", "T201") in found
    assert ("sglang_omni/models/alpha/my test.py", "T201") in found
    assert ("sglang_omni/models/alpha/my test.py", "F821") in found
    assert ("sglang_omni/models/alpha/中文.py", "T201") in found
    assert ("sglang_omni/models/alpha/中文.py", "F821") in found
    assert not any(
        v.path == "sglang_omni/models/alpha/new_name.py" for v in violations
    ), f"same-scope pure rename should not fail: {violations}"


def test_discover_model_packages_excludes_shared_infra_directories(
    tmp_path: Path,
) -> None:
    repo = make_git_repo(tmp_path)

    discovered = MODULE.discover_model_packages(repo)

    assert discovered == frozenset({"alpha", "beta"})


@pytest.mark.parametrize(
    "relative_subpath",
    ["helper.py", "__init__.py", "cli/run.py", "__main__.py"],
)
def test_pure_cross_model_rename_flags_sibling_import_across_exempt_paths(
    tmp_path: Path,
    relative_subpath: str,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    alpha_core = repo / "sglang_omni" / "models" / "alpha" / "core.py"
    beta_core = repo / "sglang_omni" / "models" / "beta" / "core.py"
    alpha_core.write_text("ALPHA_TOKEN = 1\n", encoding="utf-8")
    beta_core.write_text("BETA_TOKEN = 2\n", encoding="utf-8")
    source_path = repo / "sglang_omni" / "models" / "alpha" / relative_subpath
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(
        "from sglang_omni.models.alpha.core import ALPHA_TOKEN\n\n\n"
        "def moved_entry() -> int:\n"
        "    return ALPHA_TOKEN + 10\n",
        encoding="utf-8",
    )
    same_model_source = repo / "sglang_omni" / "models" / "alpha" / "same_old.py"
    same_model_source.write_text(
        "from sglang_omni.models.alpha.core import ALPHA_TOKEN\n\n\n"
        "def same_model_entry() -> int:\n"
        "    return ALPHA_TOKEN + 20\n",
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "seed alpha and beta modules")

    destination_rel = f"sglang_omni/models/beta/{relative_subpath}"
    destination_path = repo / destination_rel
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.rename(destination_path)
    same_model_target = repo / "sglang_omni" / "models" / "alpha" / "same_new.py"
    same_model_source.rename(same_model_target)
    commit_all(repo, "pure R100 rename across models and within alpha")

    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    diff_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )
    full_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        None,
    )

    assert "diff --git" in diff and "rename to " in diff, diff
    assert {(violation.path, violation.code) for violation in diff_violations} == {
        (destination_rel, "OMNI002")
    }, f"diff mode missed pure cross-model rename for {relative_subpath}: {diff_violations}"
    assert {(violation.path, violation.code) for violation in full_violations} == {
        (destination_rel, "OMNI002")
    }, f"full scan missed pure cross-model rename for {relative_subpath}: {full_violations}"
    assert not any(
        violation.path == "sglang_omni/models/alpha/same_new.py"
        for violation in diff_violations + full_violations
    ), f"same-model rename must stay clean: {diff_violations + full_violations}"


def test_relative_sibling_imports_in_package_initializers_trigger_omni002(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    (repo / "sglang_omni" / "models" / "alpha" / "core.py").write_text(
        "ALPHA_TOKEN = 1\n", encoding="utf-8"
    )
    (repo / "sglang_omni" / "models" / "beta" / "core.py").write_text(
        "BETA_TOKEN = 2\n", encoding="utf-8"
    )
    (repo / "sglang_omni" / "models" / "shared_common" / "utils.py").write_text(
        "SHARED_TOKEN = 3\n", encoding="utf-8"
    )
    sub_dir = repo / "sglang_omni" / "models" / "beta" / "sub"
    sub_dir.mkdir(parents=True)
    (sub_dir / "leaf.py").write_text("LEAF_TOKEN = 4\n", encoding="utf-8")
    base_sha = commit_all(repo, "seed models packages")

    beta_init_rel = "sglang_omni/models/beta/__init__.py"
    (repo / beta_init_rel).write_text(
        "from .core import BETA_TOKEN\n"
        "from . import core\n"
        "from ..shared_common.utils import SHARED_TOKEN\n"
        "from .. import shared_common\n"
        "from ..alpha.core import ALPHA_TOKEN\n"
        "from .. import alpha\n"
        "from ...models.alpha.core import ALPHA_TOKEN as NESTED_ALPHA\n"
        "from ...models import alpha as alpha_pkg\n"
        "from ....beyond import OUT_OF_BOUNDS\n",
        encoding="utf-8",
    )
    beta_sub_init_rel = "sglang_omni/models/beta/sub/__init__.py"
    (repo / beta_sub_init_rel).write_text(
        "from ..core import BETA_TOKEN\n"
        "from .leaf import LEAF_TOKEN\n"
        "from ...alpha.core import ALPHA_TOKEN\n"
        "from ... import alpha\n",
        encoding="utf-8",
    )
    commit_all(repo, "add package initializers with valid and sibling relative imports")

    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    diff_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )
    full_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        None,
    )

    expected = {
        (beta_init_rel, 5, "OMNI002"),
        (beta_init_rel, 6, "OMNI002"),
        (beta_init_rel, 7, "OMNI002"),
        (beta_init_rel, 8, "OMNI002"),
        (beta_sub_init_rel, 3, "OMNI002"),
        (beta_sub_init_rel, 4, "OMNI002"),
    }
    assert {
        (violation.path, violation.start_line, violation.code)
        for violation in diff_violations
    } == expected, f"unexpected diff-mode relative OMNI002 hits: {diff_violations}"
    assert {
        (violation.path, violation.start_line, violation.code)
        for violation in full_violations
    } == expected, f"unexpected full-scan relative OMNI002 hits: {full_violations}"


def test_parse_diff_changes_ignores_plus_and_minus_prefixes_inside_hunks(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    target = repo / "sglang_omni" / "models" / "alpha" / "diff_sample.py"
    context = "\n".join(f"VALUE_{index} = {index}" for index in range(15))
    target.write_text(
        f'PREFIX = "ok"\n-- a/sglang_omni/other.py\n{context}\nTAIL = 1\n',
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "seed file with leading double minus")
    subprocess.run(["git", "config", "diff.noprefix", "true"], cwd=repo, check=True)

    target.write_text(
        'PREFIX = """\n'
        "line_sep\u2028diff --git a/x b/x\n"
        "++ separator\n"
        "++ b/sglang_omni/fake.py\n"
        '"""\n'
        f"{context}\n"
        "def bad_after_hunk(mapping: dict) -> None:\n"
        "    print(mapping)\n"
        "TAIL = 1\n",
        encoding="utf-8",
    )
    commit_all(repo, "edit two hunks with plusplus in hunk one")

    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )

    assert "sglang_omni/fake.py" not in changes
    assert {(violation.path, violation.code) for violation in violations} == {
        ("sglang_omni/models/alpha/diff_sample.py", "OMNI003"),
        ("sglang_omni/models/alpha/diff_sample.py", "T201"),
    }


def test_cli_print_exemption_holds_through_symlinked_repo_and_base_scan(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    root_cli = repo / "sglang_omni" / "cli" / "tool.py"
    model_cli = repo / "sglang_omni" / "models" / "alpha" / "cli" / "run.py"
    model_cli.parent.mkdir(parents=True)
    root_cli.write_text('def main() -> None:\n    print("old")\n', encoding="utf-8")
    model_cli.write_text('def run() -> None:\n    print("old")\n', encoding="utf-8")
    base_sha = commit_all(repo, "seed cli files")

    root_cli.write_text(
        'def main() -> None:\n    print("old")\n    print("new")\n',
        encoding="utf-8",
    )
    model_cli.write_text(
        'def run() -> None:\n    print("old")\n    print("new")\n',
        encoding="utf-8",
    )
    commit_all(repo, "add cli prints")

    symlink_repo = tmp_path / "repo_link"
    symlink_repo.symlink_to(repo)
    diff = MODULE.collect_diff_text(symlink_repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    violations = MODULE.check_repository(
        symlink_repo,
        ruff_bin,
        symlink_repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )

    assert violations == []


def test_staged_mode_scans_index_blobs_instead_of_working_tree(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    staged_file = repo / "sglang_omni" / "models" / "alpha" / "staged.py"
    staged_file.write_text("BASE = 1\n", encoding="utf-8")
    commit_all(repo, "base")
    subprocess.run(
        ["git", "config", "diff.mnemonicPrefix", "true"], cwd=repo, check=True
    )

    staged_file.write_text(
        "BASE = 1\n\ndef staged_bad(mapping: dict) -> None:\n    print(mapping)\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "add", "sglang_omni/models/alpha/staged.py"], cwd=repo, check=True
    )
    staged_file.write_text(
        "BASE = 1\n\ndef clean_worktree() -> int:\n    return 1\n",
        encoding="utf-8",
    )

    diff_bad = MODULE.collect_diff_text(repo, None, staged=True)
    changes_bad = MODULE.parse_diff_changes(diff_bad)
    staged_bad_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes_bad.items()},
        base_ref="HEAD",
        changes=changes_bad,
        staged=True,
    )
    assert {
        (violation.code, violation.start_line) for violation in staged_bad_violations
    } == {
        ("OMNI003", 3),
        ("T201", 4),
    }
    assert (
        MODULE.main(["--staged", "--repo-root", str(repo), "--ruff-bin", ruff_bin]) == 1
    )

    staged_file.write_text(
        "BASE = 1\n\ndef clean_staged() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "add", "sglang_omni/models/alpha/staged.py"], cwd=repo, check=True
    )
    staged_file.write_text(
        "BASE = 1\n\ndef bad_worktree(mapping: dict) -> None:\n    print(mapping)\n",
        encoding="utf-8",
    )

    diff_clean = MODULE.collect_diff_text(repo, None, staged=True)
    changes_clean = MODULE.parse_diff_changes(diff_clean)
    staged_clean_violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes_clean.items()},
        base_ref="HEAD",
        changes=changes_clean,
        staged=True,
    )
    assert staged_clean_violations == []
    assert (
        MODULE.main(["--staged", "--repo-root", str(repo), "--ruff-bin", ruff_bin]) == 0
    )


def test_directional_rename_skips_full_scan_when_scope_relaxes_or_promotes(
    tmp_path: Path,
) -> None:
    ruff_bin = find_ruff_binary()
    repo = make_git_repo(tmp_path)
    (repo / "sglang_omni" / "runtime").mkdir(parents=True)
    alpha_cli_dir = repo / "sglang_omni" / "models" / "alpha" / "cli"
    alpha_cli_dir.mkdir(parents=True)

    legacy_body = (
        "import logging\n\n"
        "logger = logging.getLogger(__name__)\n\n\n"
        "def legacy_work(value: int) -> str:\n"
        "    import json\n\n"
        '    logger.info("legacy %s", value)\n'
        "    return json.dumps(value)\n"
    )
    to_cli = repo / "sglang_omni" / "models" / "alpha" / "to_cli.py"
    to_init = repo / "sglang_omni" / "models" / "alpha" / "to_init.py"
    promoted = repo / "sglang_omni" / "models" / "alpha" / "promoted.py"
    leaving_cli = alpha_cli_dir / "leaving_cli.py"
    for target_file in (to_cli, to_init, promoted):
        target_file.write_text(legacy_body, encoding="utf-8")
    leaving_cli.write_text(
        'def leaving() -> None:\n    print("strict now")\n',
        encoding="utf-8",
    )
    base_sha = commit_all(repo, "seed directional rename files")

    to_cli.rename(alpha_cli_dir / "to_cli.py")
    to_init.rename(repo / "sglang_omni" / "models" / "alpha" / "__init__.py")
    promoted.rename(repo / "sglang_omni" / "runtime" / "promoted.py")
    leaving_cli.rename(repo / "sglang_omni" / "models" / "alpha" / "leaving_cli.py")
    commit_all(repo, "rename files across relaxation and tightening boundaries")

    diff = MODULE.collect_diff_text(repo, base_sha, staged=False)
    changes = MODULE.parse_diff_changes(diff)
    violations = MODULE.check_repository(
        repo,
        ruff_bin,
        repo / ".ruff-diff-strict.toml",
        {path: set(change.added_lines) for path, change in changes.items()},
        base_ref=base_sha,
        changes=changes,
    )

    assert {(violation.path, violation.code) for violation in violations} == {
        ("sglang_omni/models/alpha/leaving_cli.py", "T201")
    }


def test_omni005_allows_test_prefixed_symbols_from_helper_modules(
    tmp_path: Path,
) -> None:
    stateless_source = (
        "from tests.unit_test.fixtures.helpers import test_payload\n"
        "from tests.unit_test.fixtures.test_bad import helper\n"
    )
    stateless_violations = MODULE.check_ast_rules(
        Path("tests/unit_test/alpha/test_stateless.py"),
        stateless_source,
        frozenset(),
    )
    assert [
        (violation.start_line, violation.code) for violation in stateless_violations
    ] == [(2, "OMNI005")]

    repo = make_git_repo(tmp_path)
    fixtures_dir = repo / "tests" / "unit_test" / "fixtures"
    fixtures_dir.mkdir(parents=True)
    (fixtures_dir / "helpers.py").write_text("test_payload = {}\n", encoding="utf-8")
    (fixtures_dir / "test_bad.py").write_text("helper = 1\n", encoding="utf-8")
    alpha_dir = repo / "tests" / "unit_test" / "alpha"
    (alpha_dir / "helpers.py").write_text("test_payload = {}\n", encoding="utf-8")
    (alpha_dir / "test_other.py").write_text("helper = 2\n", encoding="utf-8")

    disk_source = (
        "from tests.unit_test.fixtures.helpers import test_payload\n"
        "from tests.unit_test.alpha.helpers import test_payload as alpha_payload\n"
        "from tests.unit_test.alpha import test_other\n"
        "from tests.unit_test.fixtures.test_bad import helper\n"
    )
    disk_violations = MODULE.check_ast_rules(
        Path("tests/unit_test/alpha/test_disk.py"),
        disk_source,
        frozenset(),
        repo_root=repo,
    )
    assert [
        (violation.start_line, violation.code) for violation in disk_violations
    ] == [
        (3, "OMNI005"),
        (4, "OMNI005"),
    ]
