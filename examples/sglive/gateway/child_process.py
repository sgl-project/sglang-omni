"""How the gateway starts its own programs, the status bar and the microphone."""

from __future__ import annotations

import os
import sys

from gateway import config


def is_credential(variable: str) -> bool:
    return variable.startswith("ANTHROPIC_") or variable.endswith("_API_KEY")


def child_options() -> dict[str, dict[str, str]]:
    """The options for subprocess that keep the key of a supervised gateway out of its children."""
    if config.settings.supervised:
        return {
            "env": {
                name: value
                for name, value in os.environ.items()
                if not is_credential(name)
            }
        }
    else:
        return {}


def interpreter_options() -> list[str]:
    """Inside a signed app the gateway runs with -I -B, and its bar must not write bytecode there either."""
    return ["-I", "-B"] if sys.flags.isolated else []
