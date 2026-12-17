# SPDX-License-Identifier: Apache-2.0
"""Exercise the lazy percent-style logging AST rule."""

from __future__ import annotations

import pytest

from scripts.check_lazy_percent_logging import check_lazy_percent_logging_source


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("hello %s", name)\n',
            [(3, 1, "info")],
        ),
        (
            'from logging import getLogger\nlog = getLogger("x")\nlog.warning("count=%d ratio=%.2f", n, r)\n',
            [(3, 1, "warning")],
        ),
        (
            'import logging\nlogging.error("failed: %r", err)\n',
            [(2, 1, "error")],
        ),
        (
            'import logging\nlogger = logging.getLogger(__name__)\nlogger.log(logging.INFO, "val=%s", v)\n',
            [(3, 1, "log")],
        ),
        (
            'import logging\nlogger = logging.getLogger(__name__)\nlogger.fatal("boom %s", err)\n',
            [(3, 1, "fatal")],
        ),
        (
            'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("%-+8.2f %.f %(key)s", a, b, {"key": 1})\n',
            [(3, 1, "info")],
        ),
        (
            'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("%%%s", value)\n',
            [(3, 1, "info")],
        ),
        (
            'from logging import info\ninfo("direct %s", value)\n',
            [(2, 1, "info")],
        ),
        (
            "import logging\n"
            "class Worker:\n"
            "    logger = logging.getLogger(__name__)\n"
            "    def run(self, value: int) -> None:\n"
            '        self.logger.info("class attr %d", value)\n',
            [(5, 9, "info")],
        ),
        (
            "import logging\n"
            "class Worker:\n"
            "    def __init__(self) -> None:\n"
            "        self.log = logging.getLogger(__name__)\n"
            "    def run(self, value: int) -> None:\n"
            '        self.log.debug("instance attr %d", value)\n',
            [(6, 9, "debug")],
        ),
        (
            "import logging\n"
            'def emit(log: "logging.Logger | None") -> None:\n'
            '    log.info("quoted %s", 1)\n',
            [(3, 5, "info")],
        ),
    ],
)
def test_flags_lazy_percent_style_logger_calls(
    source: str, expected: list[tuple[int, int, str]]
) -> None:
    assert check_lazy_percent_logging_source(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        'import logging\nlogger = logging.getLogger(__name__)\nlogger.info(f"hello {name}")\n',
        'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("done", extra={"k": 1})\n',
        'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("100%%", extra={})\n',
        'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("percent 100%% done", 1)\n',
        'import logging\nlogger = logging.getLogger(__name__)\nlogger.info("varargs %s", *args)\n',
        'logger.info("non-stdlib %s", value)\n',
        # Parameter shadowing outer module logger must not false-positive.
        (
            "import logging\n"
            "logger = logging.getLogger(__name__)\n"
            "def emit(logger):\n"
            '    logger.info("%s", 1)\n'
        ),
        # Local reassignment shadowing outer logger must not false-positive.
        (
            "import logging\n"
            "logger = logging.getLogger(__name__)\n"
            "def emit():\n"
            "    logger = custom_recorder()\n"
            '    logger.info("%s", 1)\n'
        ),
        # Lambda parameter shadowing outer logger must not false-positive.
        (
            "import logging\n"
            "logger = logging.getLogger(__name__)\n"
            'fn = lambda logger: logger.info("%s", 1)\n'
        ),
        # Unrelated type name containing the substring Logger must not match.
        (
            "import logging\n"
            'def emit(recorder: "DataLogger") -> None:\n'
            '    recorder.info("%s", 1)\n'
        ),
        # Shadowed direct import must not false-positive.
        ("from logging import info\n" "def emit(info):\n" '    info("%s", 1)\n'),
    ],
)
def test_ignores_valid_or_shadowed_calls(source: str) -> None:
    assert check_lazy_percent_logging_source(source) == []
