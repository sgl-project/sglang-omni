# SPDX-License-Identifier: Apache-2.0
"""Load the operator-selected Fish companion modules without changing sys.path."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType


def atd_package(directory: str, trust_checkpoint_code: bool) -> str:
    if trust_checkpoint_code is not True:
        raise ValueError(
            "loading Fish ATD requires trust_checkpoint_code for a trusted local directory"
        )
    else:
        pass
    path = Path(directory).resolve(strict=True)
    if (
        not path.is_dir()
        or json.loads((path / "config.json").read_text()).get("model_type")
        != "fish_atd"
    ):
        raise ValueError("expected a local fish_atd checkpoint directory")
    else:
        pass
    package = f"_sglang_fish_atd_{abs(hash(path)):x}"
    if package not in sys.modules:
        namespace = ModuleType(package)
        namespace.__path__ = [str(path)]
        sys.modules[package] = namespace
    else:
        pass
    return package


def atd_module(package: str, name: str) -> ModuleType:
    return importlib.import_module(f"{package}.{name}")
