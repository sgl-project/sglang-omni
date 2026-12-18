# SPDX-License-Identifier: Apache-2.0
"""Exercise the if TYPE_CHECKING AST rule."""

from __future__ import annotations

import pytest

from scripts.check_no_type_checking import check_no_type_checking_source


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n",
            [(2, 1, "TYPE_CHECKING")],
        ),
        (
            "import typing\nif typing.TYPE_CHECKING:\n    from foo import Bar\n",
            [(2, 1, "TYPE_CHECKING")],
        ),
        (
            "import typing as t\nif t.TYPE_CHECKING:\n    pass\n",
            [(2, 1, "TYPE_CHECKING")],
        ),
        (
            "from typing_extensions import TYPE_CHECKING as TC\nif TC and enabled:\n    pass\n",
            [(2, 1, "TYPE_CHECKING")],
        ),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING is True:\n    pass\n",
            [(2, 1, "TYPE_CHECKING")],
        ),
    ],
)
def test_flags_positive_type_checking_guards(
    source: str, expected: list[tuple[int, int, str]]
) -> None:
    assert check_no_type_checking_source(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "TYPE_CHECKING = False\nif TYPE_CHECKING:\n    pass\n",
        "from typing import Any\nif True:\n    pass\n",
        # Negative runtime guards do not hide type-only imports.
        "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    run()\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING is False:\n    run()\n",
        # Reassignment shadows the imported symbol.
        "from typing import TYPE_CHECKING as TC\nTC = True\nif TC:\n    run()\n",
        # Function parameter shadows the imported symbol.
        "from typing import TYPE_CHECKING as TC\ndef check(TC: bool) -> None:\n    if TC:\n        run()\n",
        # Lambda expression inside an if condition is not a TYPE_CHECKING guard.
        "from typing import TYPE_CHECKING as TC\nif (lambda TC: TC)(True):\n    run()\n",
    ],
)
def test_ignores_non_guards_and_shadowed_names(source: str) -> None:
    assert check_no_type_checking_source(source) == []
