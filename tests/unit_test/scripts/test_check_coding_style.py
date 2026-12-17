# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared baseline-tracked AST coding-style runner."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.check_coding_style import (
    REPO_ROOT,
    default_rules,
    is_in_scope,
    main,
    resolve_targets,
    run_checks,
)


def test_scope_accepts_sglang_omni_and_excludes_vendor_and_tests() -> None:
    assert is_in_scope(REPO_ROOT / "sglang_omni" / "pipeline" / "coordinator.py")
    assert not is_in_scope(REPO_ROOT / "sglang_omni" / "vendor" / "foo.py")
    assert not is_in_scope(REPO_ROOT / "tests" / "unit_test" / "test_example.py")
    assert not is_in_scope(REPO_ROOT / "sglang_omni" / "README.md")


def test_resolve_targets_expands_to_full_scan_for_baseline_files(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "sglang_omni"
    vendor_root = source_root / "vendor"
    source_root.mkdir(parents=True)
    vendor_root.mkdir(parents=True)
    module_path = source_root / "sample.py"
    module_path.write_text("value = 1\n", encoding="utf-8")
    (vendor_root / "vendored.py").write_text("value = 2\n", encoding="utf-8")
    baseline_path = tmp_path / "scripts" / "lazy_percent_logging_baseline.json"
    baseline_path.parent.mkdir(parents=True)
    baseline_path.write_text("{}\n", encoding="utf-8")

    targets = resolve_targets(
        [str(baseline_path)],
        root_dir=tmp_path,
        source_root=source_root,
        vendor_root=vendor_root,
    )
    assert targets == [module_path]


def test_baseline_ratchet_enforces_upper_bound_shrink_and_deleted_files(
    tmp_path: Path, capsys
) -> None:
    module_dir = tmp_path / "sglang_omni"
    module_dir.mkdir(parents=True)
    sample = module_dir / "sample.py"
    sample.write_text(
        "import logging\n"
        "from typing import TYPE_CHECKING\n"
        "logger = logging.getLogger(__name__)\n"
        'logger.info("hello %s", 1)\n'
        "if TYPE_CHECKING:\n"
        "    import math\n",
        encoding="utf-8",
    )
    lazy_baseline = tmp_path / "lazy.json"
    type_checking_baseline = tmp_path / "tc.json"
    rules = default_rules(
        lazy_logging_baseline=lazy_baseline,
        type_checking_baseline=type_checking_baseline,
    )

    assert run_checks([sample], rules, update_baseline=True, root_dir=tmp_path) == 0
    assert json.loads(lazy_baseline.read_text(encoding="utf-8")) == {
        "sglang_omni/sample.py": 1
    }
    assert json.loads(type_checking_baseline.read_text(encoding="utf-8")) == {
        "sglang_omni/sample.py": 1
    }
    assert run_checks([sample], rules, root_dir=tmp_path) == 0

    # Adding a second violation fails with actionable output.
    sample.write_text(
        sample.read_text(encoding="utf-8") + 'logger.warning("second %d", 2)\n',
        encoding="utf-8",
    )
    assert run_checks([sample], rules, root_dir=tmp_path) == 1
    captured = capsys.readouterr()
    assert "lazy-percent-logging" in captured.err
    assert "AGENTS.md" in captured.err

    # Removing the legacy violation without shrinking the baseline also fails.
    sample.write_text(
        "import logging\n"
        "from typing import TYPE_CHECKING\n"
        "logger = logging.getLogger(__name__)\n"
        'logger.info(f"hello {1}")\n'
        "if TYPE_CHECKING:\n"
        "    import math\n",
        encoding="utf-8",
    )
    assert run_checks([sample], rules, root_dir=tmp_path) == 1
    captured = capsys.readouterr()
    assert "below baseline 1" in captured.err

    # Lowering the baseline via --update-baseline refuses if another file grows.
    other = module_dir / "other.py"
    other.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\n",
        encoding="utf-8",
    )
    assert (
        run_checks([sample, other], rules, update_baseline=True, root_dir=tmp_path) == 1
    )
    captured = capsys.readouterr()
    assert "Refusing to update baseline" in captured.err
    assert json.loads(lazy_baseline.read_text(encoding="utf-8")) == {
        "sglang_omni/sample.py": 1
    }
    assert json.loads(type_checking_baseline.read_text(encoding="utf-8")) == {
        "sglang_omni/sample.py": 1
    }

    # Once the new violation is removed, --update-baseline tightens cleanly.
    other.write_text("import os\n", encoding="utf-8")
    assert (
        run_checks([sample, other], rules, update_baseline=True, root_dir=tmp_path) == 0
    )
    assert json.loads(lazy_baseline.read_text(encoding="utf-8")) == {}
    assert run_checks([sample, other], rules, root_dir=tmp_path) == 0

    # Deleting a baselined file fails immediately.
    sample.unlink()
    assert run_checks([], rules, root_dir=tmp_path) == 1
    captured = capsys.readouterr()
    assert "file no longer exists on disk" in captured.err


def test_cli_returns_error_for_syntax_error_and_passes_clean_file(
    tmp_path: Path, capsys
) -> None:
    bad_file = tmp_path / "broken.py"
    bad_file.write_text("def broken(:\n", encoding="utf-8")
    rules = default_rules(
        lazy_logging_baseline=tmp_path / "lazy.json",
        type_checking_baseline=tmp_path / "tc.json",
    )
    assert run_checks([bad_file], rules, root_dir=tmp_path) == 2
    assert "failed to parse" in capsys.readouterr().err

    clean_exit = main(
        [
            "--lazy-logging-baseline",
            str(REPO_ROOT / "scripts" / "lazy_percent_logging_baseline.json"),
            "--type-checking-baseline",
            str(REPO_ROOT / "scripts" / "type_checking_baseline.json"),
            str(REPO_ROOT / "sglang_omni" / "__init__.py"),
        ]
    )
    assert clean_exit == 0
