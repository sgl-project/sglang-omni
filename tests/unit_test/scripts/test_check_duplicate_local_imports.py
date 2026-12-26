# SPDX-License-Identifier: Apache-2.0
"""Exercise the duplicate local import lint checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_duplicate_local_imports import (
    REPO_ROOT,
    check_file,
    check_source,
    format_violation,
    is_in_scope,
    main,
    run_check,
)


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "import torch\n\ndef run() -> None:\n    import torch\n",
            [(4, "import torch", 1)],
        ),
        (
            "import numpy as np\n\ndef run() -> None:\n    import numpy as np\n",
            [(4, "import numpy as np", 1)],
        ),
        (
            "from math import sqrt\n\ndef run() -> float:\n    from math import sqrt\n    return sqrt(4.0)\n",
            [(4, "from math import sqrt", 1)],
        ),
        (
            "from math import sqrt\n\ndef run() -> float:\n    from math import cos, sqrt\n    return cos(sqrt(4.0))\n",
            [(4, "from math import sqrt", 1)],
        ),
        (
            "from math import sqrt as root\n\nclass Helper:\n    def run(self) -> float:\n        from math import sqrt as root\n        return root(4.0)\n",
            [(5, "from math import sqrt as root", 1)],
        ),
        (
            "import torch\n\ndef outer() -> None:\n    def inner() -> None:\n        import torch\n",
            [(5, "import torch", 1)],
        ),
        (
            "import torch\n\nif True:\n    def run() -> None:\n        import torch\n",
            [(5, "import torch", 1)],
        ),
        (
            "import sys\nimport torch\n\nclass Suite:\n    def mutate(self) -> None:\n        sys.modules.pop('torch', None)\n        import torch\n\n    def clean(self) -> None:\n        import torch\n",
            [(10, "import torch", 2)],
        ),
    ],
)
def test_check_source_flags_duplicate_local_imports(
    source: str, expected: list[tuple[int, str, int]]
) -> None:
    violations = check_source(Path("sample.py"), source)

    assert [
        (
            violation.line_number,
            violation.import_statement,
            violation.module_line_number,
        )
        for violation in violations
    ] == expected


@pytest.mark.parametrize(
    "source",
    [
        "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    import torch\n\ndef run() -> None:\n    import torch\n",
        "try:\n    import torch\nexcept ImportError:\n    torch = None\n\ndef run() -> None:\n    import torch\n",
        "import torch\ntorch = None\n\ndef run() -> None:\n    import torch\n",
        "import math\nif True:\n    import cmath as math\n\ndef run() -> None:\n    import math\n",
        "import math\ntry:\n    raise RuntimeError()\nexcept RuntimeError as math:\n    pass\n\ndef run() -> None:\n    import math\n",
        "import math\n\nclass Exports:\n    import math\n",
        "import math\n\ndef resolve() -> int:\n    import math\n    math = math.floor(2.5)\n    return math\n",
        "import math\n\ndef outer() -> None:\n    math = 1\n    def inner() -> None:\n        import math\n",
        "import math\n\ndef fallback() -> None:\n    try:\n        import cmath as math\n    except ImportError:\n        import math\n",
        "import os.path\n\ndef run() -> None:\n    import os.path\n",
        "import torch\n\ndef run(torch: object) -> None:\n    import torch\n",
        "import sys\nimport torch\n\ndef run() -> None:\n    sys.modules.pop('torch', None)\n    import torch\n",
        "import importlib\nimport torch\n\ndef run() -> None:\n    importlib.reload(torch)\n    import torch\n",
        "import math\n\ndef outer() -> object:\n    import math\n    def inner() -> object:\n        nonlocal math\n        return math\n    return inner()\n",
        "import math\n\ndef reset() -> None:\n    global math\n    math = None\n\ndef run() -> object:\n    import math\n    return math\n",
        "def run() -> object:\n    import math\n    return math\n\nimport math\n",
        "import math as __m\n\nclass Helper:\n    def run(self) -> object:\n        import math as __m\n        return __m\n",
        "from math import sqrt\nfrom cmath import *\n\ndef run() -> object:\n    from math import sqrt\n    return sqrt\n",
        "from math import sqrt\n\ndef run() -> float:\n    from math import cos\n    return cos(1.0)\n",
    ],
)
def test_check_source_skips_non_duplicate_and_unsafe_scopes(
    source: str,
) -> None:
    assert check_source(Path("sample.py"), source) == []


@pytest.mark.parametrize(
    "relative_path, expected",
    [
        ("sglang_omni/example.py", True),
        ("sglang_omni/vendor/third_party.py", False),
        ("tests/unit_test/example.py", False),
        ("scripts/check_duplicate_local_imports.py", False),
    ],
)
def test_is_in_scope_limits_to_non_vendor_source(
    relative_path: str, expected: bool
) -> None:
    assert is_in_scope(REPO_ROOT / relative_path) is expected


def test_format_violation_directs_reader_to_agents_md() -> None:
    violations = check_source(
        REPO_ROOT / "sglang_omni" / "sample.py",
        "import torch\n\ndef run() -> None:\n    import torch\n",
    )

    assert len(violations) == 1
    formatted = format_violation(violations[0])
    assert "AGENTS.md" in formatted
    assert "line 1" in formatted
    assert "sglang_omni/sample.py:4:5:" in formatted


def test_check_file_honors_pep263_and_handles_invalid_bytes_and_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    latin1_file = tmp_path / "latin1.py"
    latin1_file.write_bytes(
        b"# -*- coding: latin-1 -*-\n# caf\xe9\nimport torch\n\ndef run() -> None:\n    import torch\n"
    )
    violations = check_file(latin1_file)
    assert len(violations) == 1
    assert violations[0].line_number == 6

    bad_header_file = tmp_path / "bad_header.py"
    bad_header_file.write_bytes(b"\xff\xfeimport torch\n")
    assert run_check([bad_header_file]) == 2
    assert "failed to parse" in capsys.readouterr().err

    bad_body_file = tmp_path / "bad_body.py"
    bad_body_file.write_bytes(b"import torch\n# \xff\n")
    assert run_check([bad_body_file]) == 2
    assert "failed to read" in capsys.readouterr().err

    missing_file = REPO_ROOT / "sglang_omni" / "__nonexistent_invalid__.py"
    assert main([str(missing_file)]) == 2
    assert "failed to read" in capsys.readouterr().err
