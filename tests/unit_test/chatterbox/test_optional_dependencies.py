# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import textwrap
from pathlib import Path


def test_chatterbox_is_required_only_for_model_loading() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import builtins

                original_import = builtins.__import__

                def without_chatterbox(name, *args, **kwargs):
                    if name == "chatterbox" or name.startswith("chatterbox."):
                        raise ModuleNotFoundError(name, name=name)
                    return original_import(name, *args, **kwargs)

                builtins.__import__ = without_chatterbox

                from sglang_omni.models.chatterbox import CHATTERBOX_INSTALL_HINT
                from sglang_omni.models.chatterbox import stages

                try:
                    stages.load_chatterbox_frontends(None, device=None, dtype=None)
                except RuntimeError as exc:
                    assert str(exc) == CHATTERBOX_INSTALL_HINT
                else:
                    raise AssertionError("model loading must require chatterbox")

                try:
                    from sglang_omni.models.chatterbox import sglang_model

                    sglang_model.t3_cond_modules()
                except RuntimeError as exc:
                    assert str(exc) == CHATTERBOX_INSTALL_HINT
                else:
                    raise AssertionError("the cond encoder must require chatterbox")
                """
            ),
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
