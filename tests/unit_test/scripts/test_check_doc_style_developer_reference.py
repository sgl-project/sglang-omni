# SPDX-License-Identifier: Apache-2.0
"""Exercise Developer Reference H2 section categorization in check_doc_style."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("emoji")

from scripts.check_doc_style import (
    CANONICAL_SECTIONS,
    DOCS_ROOT,
    check_developer_reference,
    check_docs,
)

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_doc_style.py"


def write_document(docs_root: Path, relative_path: str, source: str) -> Path:
    """Write a text document inside an isolated docs tree."""
    path = docs_root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def create_valid_docs_fixture(docs_root: Path) -> None:
    """Create a minimal docs tree with the four canonical Developer Reference sections."""
    section_entries = "\n".join(
        f"   {relative_path}" for relative_path, _ in CANONICAL_SECTIONS
    )
    write_document(
        docs_root,
        "index.rst",
        (
            "Welcome\n"
            "=======\n\n"
            ".. toctree::\n"
            "   :hidden:\n"
            "   :maxdepth: 2\n"
            "   :caption: Developer Reference\n\n"
            f"{section_entries}\n"
        ),
    )
    section_to_page = {
        "developer_reference/sections/architecture_and_runtime.md": (
            "Architecture & Runtime",
            "main.md",
        ),
        "developer_reference/sections/model_and_feature_guides.md": (
            "Model & Feature Guides",
            "full_duplex_guide.md",
        ),
        "developer_reference/sections/benchmarks_and_profiling.md": (
            "Benchmarks & Profiling",
            "profiler.md",
        ),
        "developer_reference/sections/contributing_and_ci.md": (
            "Contributing & CI",
            "contribution_guide.md",
        ),
    }
    for section_path, (title, page_name) in section_to_page.items():
        write_document(
            docs_root,
            f"developer_reference/{page_name}",
            f"# {page_name}\n",
        )
        write_document(
            docs_root,
            section_path,
            (
                f"# {title}\n\n"
                "```{toctree}\n"
                "---\n"
                "maxdepth: 1\n"
                "titlesonly: true\n"
                "---\n\n"
                f"../{page_name}\n"
                "```\n"
            ),
        )


def test_repository_docs_pass_developer_reference_check() -> None:
    assert check_developer_reference(DOCS_ROOT) == []


@pytest.mark.parametrize(
    "new_doc_path, section_toctree_block",
    [
        (
            "developer_reference/new_guide.md",
            "```{toctree}\n---\nmaxdepth: 1\n---\n\n../main.md\n../new_guide.md\n```",
        ),
        (
            "developer_reference/new_guide.md",
            "```{toctree}\n\n../main.md\n../new_guide\n```",
        ),
        (
            "developer_reference/new_guide.md",
            "```{toctree}\n\n../main.md\nNew Guide <../new_guide>\n```",
        ),
        (
            "developer_reference/new_guide.md",
            "```{toctree}\n\n../main.md\n/developer_reference/new_guide.md\n```",
        ),
        (
            "developer_reference/new_guide.rst",
            "```{toctree}\n\n../main.md\n../new_guide\n```",
        ),
        (
            "developer_reference/new_guide.md",
            "~~~{toctree}\n:maxdepth: 1\n\n../main.md\n../new_guide.md\n~~~",
        ),
        (
            "developer_reference/new_guide.md",
            ":::{toctree}\n---\nglob: true\n---\n\n../main.md\n../new_*\n:::",
        ),
        (
            "developer_reference/new_guide.md",
            "```{toctree}\n---\ncaption: Architecture\n---\n  ../main.md\n  ../new_guide.md\n```",
        ),
    ],
)
def test_categorized_articles_across_supported_toctree_forms_pass(
    tmp_path: Path, new_doc_path: str, section_toctree_block: str
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(docs_root, new_doc_path, "# New Guide\n")
    write_document(
        docs_root,
        "developer_reference/sections/architecture_and_runtime.md",
        f"# Architecture & Runtime\n\n{section_toctree_block}\n",
    )

    assert check_developer_reference(docs_root) == []
    assert check_docs(docs_root) == []


def test_transitive_nested_pages_assets_exemptions_and_sidecars_pass(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/mlx/index.md",
        "# MLX Path\n\n```{toctree}\n:hidden:\n\nlong_audio\n```\n",
    )
    write_document(
        docs_root,
        "developer_reference/mlx/long_audio.md",
        "# Long Audio\n",
    )
    write_document(
        docs_root,
        "developer_reference/sections/model_and_feature_guides.md",
        (
            "# Model & Feature Guides\n\n"
            "```{toctree}\n---\nmaxdepth: 2\n---\n\n"
            "../full_duplex_guide.md\n"
            "Native MLX <../mlx/index>\n"
            "```\n"
        ),
    )
    write_document(docs_root, "developer_reference/mlx.md", "# Redirect\n")
    asset_path = docs_root / "developer_reference" / "assets" / "diagram.png"
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    asset_path.write_bytes(b"\x89PNG\r\n")
    sidecar_path = docs_root / "developer_reference" / "._ignored.md"
    sidecar_path.write_bytes(bytes.fromhex("0005160700020000") + b"\x00" * 16)

    assert check_developer_reference(docs_root) == []
    assert check_docs(docs_root) == []


@pytest.mark.parametrize(
    "exempt_entry",
    [
        "../mlx.md",
        "../mlx",
        "/developer_reference/mlx.md",
        "MLX Redirect <../mlx>",
    ],
)
def test_explicit_exempt_doc_reference_is_rejected_and_not_traversed(
    tmp_path: Path, exempt_entry: str
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/mlx.md",
        "# Redirect\n\n```{toctree}\n\nhidden_child.md\n```\n",
    )
    hidden_child = write_document(
        docs_root,
        "developer_reference/hidden_child.md",
        "# Hidden Child\n",
    )
    section_path = write_document(
        docs_root,
        "developer_reference/sections/model_and_feature_guides.md",
        (
            "# Model & Feature Guides\n\n"
            "```{toctree}\n\n"
            "../full_duplex_guide.md\n"
            f"{exempt_entry}\n"
            "```\n"
        ),
    )

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path, violation.line_number, violation.rule)
        for violation in violations
    ] == [
        (section_path.resolve(), 6, "exempt-toctree-target"),
        (hidden_child.resolve(), 1, "uncategorized-developer-reference-doc"),
    ]


def test_glob_toctree_skips_exempt_docs_and_does_not_traverse_them(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/mlx.md",
        "# Redirect\n\n```{toctree}\n\nsub/hidden_child.md\n```\n",
    )
    hidden_child = write_document(
        docs_root,
        "developer_reference/sub/hidden_child.md",
        "# Hidden Child\n",
    )
    write_document(
        docs_root,
        "developer_reference/sections/model_and_feature_guides.md",
        (
            "# Model & Feature Guides\n\n"
            "```{toctree}\n"
            ":glob:\n\n"
            "../full_duplex_*\n"
            "../mlx*\n"
            "```\n"
        ),
    )

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path.relative_to(docs_root).as_posix(), violation.rule)
        for violation in violations
    ] == [
        (
            "developer_reference/sections/model_and_feature_guides.md",
            "broken-toctree-target",
        ),
        (
            hidden_child.resolve().relative_to(docs_root.resolve()).as_posix(),
            "uncategorized-developer-reference-doc",
        ),
    ]


def test_broad_glob_matches_non_exempt_docs_while_skipping_exempt_doc(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/mlx.md",
        "# Redirect\n\n```{toctree}\n\nsub/hidden_child.md\n```\n",
    )
    write_document(
        docs_root,
        "developer_reference/extra_guide.md",
        "# Extra Guide\n",
    )
    hidden_child = write_document(
        docs_root,
        "developer_reference/sub/hidden_child.md",
        "# Hidden Child\n",
    )
    write_document(
        docs_root,
        "developer_reference/sections/model_and_feature_guides.md",
        (
            "# Model & Feature Guides\n\n"
            "```{toctree}\n"
            ":glob:\n\n"
            "../full_duplex_guide.md\n"
            "../[em]*\n"
            "```\n"
        ),
    )

    violations = check_developer_reference(docs_root)

    # extra_guide.md matches ../[em]*, while main.md is already in Architecture & Runtime
    # and mlx.md is skipped because it is exempt (so sub/hidden_child.md is not traversed).
    assert [
        (violation.path.relative_to(docs_root).as_posix(), violation.rule)
        for violation in violations
    ] == [
        (
            hidden_child.resolve().relative_to(docs_root.resolve()).as_posix(),
            "uncategorized-developer-reference-doc",
        ),
        ("developer_reference/main.md", "duplicate-section-assignment"),
    ]


def test_uncategorized_new_articles_fail_across_bypasses(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    orphan_md = write_document(
        docs_root, "developer_reference/new_article.md", "# New Article\n"
    )
    orphan_rst = write_document(
        docs_root, "developer_reference/new_rst_article.rst", "New RST\n=======\n"
    )
    other_caption_doc = write_document(
        docs_root, "developer_reference/wrong_caption.md", "# Wrong Caption\n"
    )
    commented_out_doc = write_document(
        docs_root, "developer_reference/commented_out.md", "# Commented Out\n"
    )
    fenced_example_doc = write_document(
        docs_root, "developer_reference/fenced_example.md", "# Fenced Example\n"
    )
    unclosed_fence_doc = write_document(
        docs_root, "developer_reference/unclosed_fence.md", "# Unclosed Fence\n"
    )
    index_path = docs_root / "index.rst"
    index_path.write_text(
        index_path.read_text(encoding="utf-8")
        + "\n.. toctree::\n   :caption: General Usage\n\n   developer_reference/wrong_caption.md\n",
        encoding="utf-8",
    )
    write_document(
        docs_root,
        "developer_reference/sections/architecture_and_runtime.md",
        (
            "# Architecture & Runtime\n\n"
            "```{toctree}\n\n../main.md\n```\n\n"
            "<!--\n```{toctree}\n\n../commented_out.md\n```\n-->\n\n"
            "````markdown\n```{toctree}\n\n../fenced_example.md\n```\n````\n\n"
            "```{toctree}\n\n../unclosed_fence.md\n"
        ),
    )

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path, violation.line_number, violation.rule)
        for violation in violations
    ] == [
        (commented_out_doc.resolve(), 1, "uncategorized-developer-reference-doc"),
        (fenced_example_doc.resolve(), 1, "uncategorized-developer-reference-doc"),
        (orphan_md.resolve(), 1, "uncategorized-developer-reference-doc"),
        (orphan_rst.resolve(), 1, "uncategorized-developer-reference-doc"),
        (unclosed_fence_doc.resolve(), 1, "uncategorized-developer-reference-doc"),
        (other_caption_doc.resolve(), 1, "uncategorized-developer-reference-doc"),
    ]
    for relative_path, _ in CANONICAL_SECTIONS:
        assert f"docs/{relative_path}" in violations[0].detail


def test_direct_index_entry_under_developer_reference_fails(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    new_doc = write_document(
        docs_root, "developer_reference/direct_article.md", "# Direct Article\n"
    )
    index_path = docs_root / "index.rst"
    index_path.write_text(
        index_path.read_text(encoding="utf-8")
        + "   developer_reference/direct_article.md\n",
        encoding="utf-8",
    )

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path, violation.line_number, violation.rule)
        for violation in violations
    ] == [
        (index_path.resolve(), 13, "unexpected-index-entry"),
        (new_doc.resolve(), 1, "uncategorized-developer-reference-doc"),
    ]


def test_fifth_section_file_and_index_entry_fail(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    extra_section = write_document(
        docs_root,
        "developer_reference/sections/extra_section.md",
        "# Extra Section\n\n```{toctree}\n\n../extra_doc.md\n```\n",
    )
    extra_doc = write_document(
        docs_root, "developer_reference/extra_doc.md", "# Extra Doc\n"
    )
    index_path = docs_root / "index.rst"
    index_path.write_text(
        index_path.read_text(encoding="utf-8")
        + "   developer_reference/sections/extra_section.md\n",
        encoding="utf-8",
    )

    violations = check_developer_reference(docs_root)

    assert [(violation.path, violation.rule) for violation in violations] == [
        (index_path.resolve(), "unexpected-index-entry"),
        (extra_section.resolve(), "unexpected-section-file"),
        (extra_doc.resolve(), "uncategorized-developer-reference-doc"),
    ]


@pytest.mark.parametrize(
    "index_override, expected_rules",
    [
        (
            (
                ".. toctree::\n"
                "   :caption: Developer Reference\n"
                "   :glob:\n\n"
                "   developer_reference/sections/*\n"
            ),
            [
                "forbidden-glob",
                "unexpected-index-entry",
                "missing-section-entry",
                "missing-section-entry",
                "missing-section-entry",
                "missing-section-entry",
            ],
        ),
        (
            (
                ".. toctree::\n"
                "   :caption: Developer Reference\n\n"
                "   developer_reference/sections/architecture_and_runtime.md\n"
                "   developer_reference/sections/model_and_feature_guides.md\n"
                "   developer_reference/sections/benchmarks_and_profiling.md\n"
                "   developer_reference/sections/contributing_and_ci.md\n"
                "   developer_reference/sections/architecture_and_runtime.md\n"
            ),
            ["duplicate-index-entry"],
        ),
        (
            (
                ".. toctree::\n"
                "   :caption: Developer Reference\n\n"
                "   developer_reference/sections/architecture_and_runtime.md\n"
                "   developer_reference/sections/model_and_feature_guides.md\n"
                "   developer_reference/sections/benchmarks_and_profiling.md\n"
                "   developer_reference/sections/contributing_and_ci.md\n\n"
                ".. toctree::\n"
                "   :caption: Developer Reference\n\n"
                "   https://example.test/external\n"
            ),
            ["duplicate-developer-reference-toctree", "unexpected-index-entry"],
        ),
        (
            ".. toctree::\n   :caption: Get Started\n\n   self\n",
            ["missing-developer-reference-toctree"],
        ),
        (
            (
                ".. toctree::\n"
                "   :caption: Developer Reference\n\n"
                "   developer_reference/sections/architecture_and_runtime.md\n"
                "   developer_reference/sections/model_and_feature_guides.md\n"
                "   developer_reference/sections/benchmarks_and_profiling.md\n"
            ),
            ["missing-section-entry"],
        ),
    ],
)
def test_index_rst_structural_violations(
    tmp_path: Path, index_override: str, expected_rules: list[str]
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(docs_root, "index.rst", index_override)

    violations = check_developer_reference(docs_root)

    assert [violation.rule for violation in violations] == expected_rules


@pytest.mark.parametrize(
    "inactive_block",
    [
        "..\n   .. toctree::\n      :caption: Developer Reference\n\n      developer_reference/fake.md\n",
        "Example::\n\n   .. toctree::\n      :caption: Developer Reference\n\n      developer_reference/fake.md\n",
        ".. code-block:: rst\n\n   .. toctree::\n      :caption: Developer Reference\n\n      developer_reference/fake.md\n",
        ".. raw:: html\n\n   <div>\n\n   .. toctree::\n      :caption: Developer Reference\n\n      developer_reference/fake.md\n",
    ],
)
def test_inactive_rst_blocks_are_ignored_and_multiline_caption_works(
    tmp_path: Path, inactive_block: str
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    section_entries = "\n".join(
        f"   {relative_path}" for relative_path, _ in CANONICAL_SECTIONS
    )
    write_document(
        docs_root,
        "index.rst",
        (
            f"{inactive_block}\n"
            ".. toctree::\n"
            "   :caption: Developer\n"
            "      Reference\n\n"
            f"{section_entries}\n"
        ),
    )

    assert check_developer_reference(docs_root) == []


def test_section_toctree_duplicates_broken_targets_and_nested_sections_fail(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/sections/architecture_and_runtime.md",
        (
            "# Architecture & Runtime\n\n"
            "```{toctree}\n\n"
            "../main.md\n"
            "../main.md\n"
            "../profiler.md\n"
            "../missing_doc.md\n"
            "../../../outside.md\n"
            "contributing_and_ci.md\n"
            "```\n"
        ),
    )

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path.relative_to(docs_root).as_posix(), violation.rule)
        for violation in violations
    ] == [
        (
            "developer_reference/sections/architecture_and_runtime.md",
            "duplicate-section-entry",
        ),
        (
            "developer_reference/sections/architecture_and_runtime.md",
            "broken-toctree-target",
        ),
        (
            "developer_reference/sections/architecture_and_runtime.md",
            "broken-toctree-target",
        ),
        (
            "developer_reference/sections/architecture_and_runtime.md",
            "nested-section-entry",
        ),
        ("developer_reference/profiler.md", "duplicate-section-assignment"),
    ]


def test_missing_canonical_section_file_is_reported(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    missing_section = (
        docs_root / "developer_reference" / "sections" / "contributing_and_ci.md"
    )
    missing_section.unlink()

    violations = check_developer_reference(docs_root)

    assert [
        (violation.path.relative_to(docs_root).as_posix(), violation.rule)
        for violation in violations
    ] == [
        (
            "developer_reference/sections/contributing_and_ci.md",
            "missing-section-file",
        ),
        (
            "developer_reference/contribution_guide.md",
            "uncategorized-developer-reference-doc",
        ),
    ]


def test_cyclic_nested_toctrees_terminate_without_duplicate_assignment(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    create_valid_docs_fixture(docs_root)
    write_document(
        docs_root,
        "developer_reference/sub/alpha.md",
        "# Alpha\n\n```{toctree}\n\nbeta.md\n```\n",
    )
    write_document(
        docs_root,
        "developer_reference/sub/beta.md",
        "# Beta\n\n```{toctree}\n\nalpha.md\n```\n",
    )
    write_document(
        docs_root,
        "developer_reference/sections/model_and_feature_guides.md",
        (
            "# Model & Feature Guides\n\n"
            "```{toctree}\n\n"
            "../full_duplex_guide.md\n"
            "../sub/alpha.md\n"
            "```\n"
        ),
    )

    assert check_developer_reference(docs_root) == []
    assert check_docs(docs_root) == []


def test_cli_reports_developer_reference_violations(tmp_path: Path) -> None:
    repository_root = tmp_path / "repo"
    script_path = repository_root / "scripts" / "check_doc_style.py"
    script_path.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT, script_path)
    docs_root = repository_root / "docs"
    create_valid_docs_fixture(docs_root)

    clean_result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=repository_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert clean_result.returncode == 0
    assert clean_result.stderr == ""

    write_document(docs_root, "developer_reference/unlisted.md", "# Unlisted\n")
    failing_result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=repository_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert failing_result.returncode == 1
    assert (
        "docs/developer_reference/unlisted.md:1: uncategorized-developer-reference-doc:"
        in failing_result.stderr
    )
