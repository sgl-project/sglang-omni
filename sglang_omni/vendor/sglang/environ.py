"""Vendor wrapper for sglang.srt.environ.

Patches applied to EnvField:
  - While a scheduler loop runs, a flag's value is kept from its first read until the flag's own set, override or clear changes it.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager

from sglang.srt.environ import EnvField

FlagValue = (
    bool | int | float | str | tuple[str, ...] | list[object] | dict[str, object] | None
)

KNOWN_FIELD_METHODS = frozenset({"parse", "get", "is_set", "set", "override", "clear"})


class KeptFlagValues:
    """Flag values kept while at least one scheduler loop of the process runs."""

    def __init__(self) -> None:
        self.values: dict[str, FlagValue] = {}
        self.running_loops = 0
        self.writes = 0
        self.lock = threading.Lock()


kept = KeptFlagValues()

field_methods = {
    name
    for name, member in vars(EnvField).items()
    if callable(member) and not name.startswith("_")
}
if field_methods != KNOWN_FIELD_METHODS:
    # note (ratish): a method this module does not know could change a flag without dropping its kept value.
    raise RuntimeError(
        f"EnvField methods changed: {sorted(field_methods ^ KNOWN_FIELD_METHODS)}"
    )
else:
    pass

field_get = EnvField.get
field_set = EnvField.set
field_clear = EnvField.clear
field_override = EnvField.override


def read_kept_value(self: EnvField) -> FlagValue:
    if kept.running_loops == 0:
        return field_get(self)
    else:
        pass
    try:
        return kept.values[self.name]
    except KeyError:
        # note (ratish): a write that lands during the read leaves the value unkept, so the next read sees it.
        writes = kept.writes
        value = field_get(self)
        if writes == kept.writes:
            kept.values[self.name] = value
        else:
            pass
        return value


def drop_kept_value(name: str) -> None:
    kept.values.pop(name, None)
    kept.writes += 1


def set_and_drop(self: EnvField, value: FlagValue) -> None:
    field_set(self, value)
    drop_kept_value(self.name)


def clear_and_drop(self: EnvField) -> None:
    field_clear(self)
    drop_kept_value(self.name)


@contextmanager
def override_and_drop(self: EnvField, value: FlagValue) -> Generator[None, None, None]:
    try:
        with field_override(self, value):
            yield
    finally:
        drop_kept_value(self.name)


@contextmanager
def keep_flag_values() -> Generator[None, None, None]:
    """Keep each flag's value between reads until the last scheduler loop of the process ends."""
    with kept.lock:
        kept.running_loops += 1
    try:
        yield
    finally:
        with kept.lock:
            kept.running_loops -= 1
            if kept.running_loops == 0:
                kept.values.clear()
            else:
                pass


EnvField.get = read_kept_value
EnvField.set = set_and_drop
EnvField.clear = clear_and_drop
EnvField.override = override_and_drop

__all__ = ["keep_flag_values"]
