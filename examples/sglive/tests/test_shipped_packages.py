"""Voxt ships the gateway with the packages that it imports on that system only."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT.parents[1] / "Voxt/scripts/sglive"
# The package that brings a module of another name.
PACKAGES = {
    "AppKit": "pyobjc-framework-Cocoa",
    "ApplicationServices": "pyobjc-framework-ApplicationServices",
    "CoreMedia": "pyobjc-framework-CoreMedia",
    "libdispatch": "pyobjc-framework-libdispatch",
    "Foundation": "pyobjc-framework-Cocoa",
    "kaldi_native_fbank": "kaldi-native-fbank",
    "PIL": "pillow",
    "Quartz": "pyobjc-framework-Quartz",
    "ScreenCaptureKit": "pyobjc-framework-ScreenCaptureKit",
    "objc": "pyobjc-framework-Cocoa",
    "starlette": "fastapi",
    "yaml": "pyyaml",
}
NOT_ON_A_MAC = {"comtypes", "pynput"}
ONLY_ON_A_MAC = {
    module for module, package in PACKAGES.items() if package.startswith("pyobjc-")
}


def imported_modules(source: str) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(node.module.split(".")[0])
        else:
            pass
    return modules


@pytest.mark.parametrize(
    ("requirements", "not_imported"),
    [
        ("requirements.in", NOT_ON_A_MAC),
        ("requirements-windows.in", ONLY_ON_A_MAC),
    ],
)
def test_voxt_ships_what_the_gateway_imports(
    requirements: str, not_imported: set[str]
) -> None:
    modules = set()
    for path in (ROOT / "gateway").rglob("*.py"):
        modules |= imported_modules(path.read_text("utf-8"))
    modules -= {"gateway", *sys.stdlib_module_names, *not_imported}
    lines = (REQUIREMENTS / requirements).read_text("utf-8").splitlines()
    shipped = {line for line in lines if line and not line.startswith("#")}
    assert {
        PACKAGES.get(module, module) for module in modules
    } == shipped, (
        f"Change {requirements} and write its .txt again, as its first lines say."
    )
