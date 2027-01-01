# SPDX-License-Identifier: Apache-2.0
"""Contract for the opt-in worksteal module placement plugin."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ("pytester",)

REPO_ROOT = Path(__file__).resolve().parents[3]
PLUGIN_NAME = "scripts.ci.utils.pytest_parallel_order"
MODULE_ENV_NAME = "OMNI_ORDER_MODULE"
QUEUE_ENV_NAME = "OMNI_ORDER_QUEUE"
EXPECT_ENV_NAME = "OMNI_ORDER_EXPECT"
ORDER_CONFTEST = """
import os
import pytest

def pytest_collection_finish(session):
    expected = os.environ.get("OMNI_ORDER_EXPECT")
    if expected is None:
        return
    observed = ",".join(item.nodeid for item in session.items)
    if observed != expected:
        raise pytest.UsageError("collection order " + observed)
"""
Lengths = tuple[tuple[str, int], ...]
FOUR_FILES: Lengths = (
    ("test_a.py", 4),
    ("test_b.py", 4),
    ("test_c.py", 4),
    ("test_m.py", 4),
)


def node_ids(lengths: Lengths) -> str:
    """Join node ids in collection order."""
    return ",".join(
        f"{module_name}::test_{function_index}"
        for module_name, function_count in lengths
        for function_index in range(function_count)
    )


def write_suite(
    pytester: pytest.Pytester,
    lengths: Lengths,
    *,
    skip_index: int | None = None,
    fail_index: int | None = None,
) -> tuple[str, ...]:
    """Write a tiny suite. Skip and fail apply only to test_m.py."""
    pytester.makeconftest(ORDER_CONFTEST)
    for module_name, function_count in lengths:
        lines = ["import pytest", ""]
        for function_index in range(function_count):
            selected = module_name == "test_m.py"
            if selected and function_index == skip_index:
                lines.append("@pytest.mark.skip(reason='synthetic hold')")
            else:
                pass
            body = (
                "raise AssertionError('synthetic boom')"
                if selected and function_index == fail_index
                else "assert True"
            )
            lines.append(f"def test_{function_index}():\n    {body}\n")
        pytester.makepyfile(**{module_name.removesuffix(".py"): "\n".join(lines)})
    return tuple(module_name for module_name, function_count in lengths)


def run_order(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    arguments: tuple[str, ...],
    *,
    module_path: str | None,
    queue_text: str | None,
    expected: str | None = None,
) -> pytest.RunResult:
    """Run an isolated pytest with the order plugin loaded."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT))
    for env_name, env_value in (
        (MODULE_ENV_NAME, module_path),
        (QUEUE_ENV_NAME, queue_text),
        (EXPECT_ENV_NAME, expected),
    ):
        if env_value is None:
            monkeypatch.delenv(env_name, raising=False)
        else:
            monkeypatch.setenv(env_name, env_value)
    if PLUGIN_NAME not in pytester.plugins:
        pytester.plugins.append(PLUGIN_NAME)
    else:
        pass
    return pytester.runpytest_subprocess(
        "--rootdir",
        str(pytester.path),
        "--confcutdir",
        str(pytester.path),
        "-p",
        "no:cacheprovider",
        *arguments,
    )


def output_text(result: pytest.RunResult) -> str:
    """Join both pytest streams."""
    return "\n".join([*result.outlines, *result.errlines])


def test_move_keeps_skip_and_failure(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queue 1 snaps to the next file boundary, then skip and failure still report."""
    lengths: Lengths = (
        ("test_a.py", 5),
        ("test_b.py", 5),
        ("test_c.py", 4),
        ("test_m.py", 2),
    )
    names = write_suite(pytester, lengths, skip_index=0, fail_index=1)
    result = run_order(
        pytester,
        monkeypatch,
        ("-n", "4", "--dist", "worksteal", *names),
        module_path="test_m.py",
        queue_text="1",
        expected=node_ids(
            (("test_a.py", 5), ("test_m.py", 2), ("test_b.py", 5), ("test_c.py", 4))
        ),
    )
    text = output_text(result)
    assert result.ret == 1, text
    assert "synthetic boom" in text
    assert "skipped" in text


def test_keyword_filter_reorders_what_remains(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deselection runs before queue geometry, so the moved file follows the filter."""
    names = write_suite(
        pytester,
        (("test_a.py", 2), ("test_drop.py", 6), ("test_d.py", 6), ("test_m.py", 3)),
    )
    result = run_order(
        pytester,
        monkeypatch,
        ("-n", "4", "--dist", "worksteal", "-k", "not drop", *names),
        module_path="test_m.py",
        queue_text="1",
        expected=node_ids((("test_a.py", 2), ("test_m.py", 3), ("test_d.py", 6))),
    )
    assert result.ret == 0, output_text(result)


def test_resolved_count_uses_spawned_workers(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """maxprocesses caps the count copied from xdist workercount."""
    names = write_suite(pytester, FOUR_FILES)
    result = run_order(
        pytester,
        monkeypatch,
        ("-n", "4", "--maxprocesses", "2", "--dist", "worksteal", *names),
        module_path="test_m.py",
        queue_text="1",
        expected=node_ids(
            (("test_a.py", 4), ("test_b.py", 4), ("test_m.py", 4), ("test_c.py", 4))
        ),
    )
    assert result.ret == 0, output_text(result)


def test_serial_ignores_plan_and_inherited_worker_env(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serial process keeps collection order even if it inherited a worker marker."""
    names = write_suite(pytester, FOUR_FILES)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "4")
    result = run_order(
        pytester,
        monkeypatch,
        names,
        module_path="test_m.py",
        queue_text="1",
        expected=node_ids(FOUR_FILES),
    )
    assert result.ret == 0, output_text(result)
    result.assert_outcomes(passed=16)


@pytest.mark.parametrize(
    ("lengths", "module_path", "queue_text", "extra", "expected_text"),
    [
        (FOUR_FILES, "test_absent.py", "1", ("--dist", "worksteal"), "not collected"),
        (FOUR_FILES, "/tmp/test_m.py", "1", ("--dist", "worksteal"), "not collected"),
        (
            FOUR_FILES,
            None,
            "1",
            ("--dist", "worksteal"),
            "OMNI_ORDER_MODULE is required",
        ),
        (FOUR_FILES, "test_m.py", "4", ("--dist", "worksteal"), "must be in range"),
        (FOUR_FILES, "test_m.py", "-1", ("--dist", "worksteal"), "must be in range"),
        (
            FOUR_FILES,
            "test_m.py",
            "nope",
            ("--dist", "worksteal"),
            "must be an integer",
        ),
        (FOUR_FILES, "test_m.py", "²", ("--dist", "worksteal"), "must be an integer"),
        (FOUR_FILES, "test_m.py", "١", ("--dist", "worksteal"), "must be an integer"),
        (
            FOUR_FILES,
            "test_m.py",
            None,
            ("--dist", "worksteal"),
            "OMNI_ORDER_QUEUE is required",
        ),
        (FOUR_FILES, "test_m.py", "1", (), "worksteal distribution is required"),
        (
            (("test_a.py", 4), ("test_m.py", 4), ("test_b.py", 4), ("test_c.py", 4)),
            "test_m.py",
            "1",
            ("--dist", "worksteal"),
            "is a no-op",
        ),
        (
            (("test_a.py", 4), ("test_b.py", 4), ("test_c.py", 3), ("test_m.py", 5)),
            "test_m.py",
            "1",
            ("--dist", "worksteal"),
            "cannot place",
        ),
    ],
)
def test_invalid_plan_fails(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    lengths: Lengths,
    module_path: str | None,
    queue_text: str | None,
    extra: tuple[str, ...],
    expected_text: str,
) -> None:
    """Missing, bad, no-op, and non-worksteal plans fail instead of running."""
    names = write_suite(pytester, lengths)
    result = run_order(
        pytester,
        monkeypatch,
        ("-n", "4", *extra, *names),
        module_path=module_path,
        queue_text=queue_text,
    )
    text = output_text(result)
    assert result.ret != 0, text
    assert expected_text in text
