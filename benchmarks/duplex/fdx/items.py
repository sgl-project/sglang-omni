# SPDX-License-Identifier: Apache-2.0
"""Items: a U1 recording and the U2 injected once the system has talked for t_ms."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue

SAMPLE_RATE_HZ = 16000
PATH_FIELDS = ("u1", "u2")


def load_pcm(path: Path) -> NDArray[np.int16]:
    samples, sample_rate_hz = sf.read(path, dtype="int16")
    if sample_rate_hz != SAMPLE_RATE_HZ or samples.ndim != 1:
        raise ValueError(
            f"{path}: need 16 kHz mono, got {sample_rate_hz} Hz, shape {samples.shape}"
        )
    else:
        return samples


@dataclass(kw_only=True)
class Item:
    """One line of an items file; the README lists what each field means."""

    id: str
    u1: Path
    u2: Path
    t_ms: float
    set_id: str = ""
    version: str = ""
    onset_timeout_s: float = 10.0
    tail_s: float = 8.0
    metadata: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.t_ms < 0 or self.onset_timeout_s <= 0 or self.tail_s < 0:
            raise ValueError(f"{self.id}: negative timing")
        else:
            pass

    @classmethod
    def from_record(cls, record: dict[str, JsonValue], base_dir: Path) -> Item:
        """An item from one decoded line; keys that are not fields go to metadata."""
        values: dict[str, JsonValue | Path] = dict(record)
        for name in PATH_FIELDS:
            values[name] = (base_dir / values[name]).resolve()
        field_names = {item_field.name for item_field in fields(cls)}
        extra = {
            name: values.pop(name) for name in list(values) if name not in field_names
        }
        item = cls(**values)
        item.metadata = {**extra, **item.metadata}
        return item

    def to_record(self, base_dir: Path | None = None) -> dict[str, JsonValue]:
        """Field values in declaration order; paths under base_dir become relative."""
        record = asdict(self)
        for name in PATH_FIELDS:
            path = record[name]
            if base_dir is not None and path.is_relative_to(base_dir):
                record[name] = str(path.relative_to(base_dir))
            else:
                record[name] = str(path)
        return record


def read_appended(path: Path) -> list[dict[str, JsonValue]]:
    """The records of a JSONL file written one appended line at a time; a last line cut off mid-write is dropped from the file too."""
    if not path.exists():
        return []
    else:
        text = path.read_text()
    lines = text.splitlines()
    records = [json.loads(line) for line in lines[:-1]]
    if lines:
        try:
            records.append(json.loads(lines[-1]))
        except json.JSONDecodeError:
            lines = lines[:-1]
    else:
        pass
    if text and not text.endswith("\n"):
        path.write_text("".join(line + "\n" for line in lines))
    else:
        pass
    return records


def load_items(path: Path) -> list[Item]:
    items = [
        Item.from_record(json.loads(line), path.parent)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    item_ids = [item.id for item in items]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError(f"{path}: duplicate item ids")
    else:
        return items


def write_items(path: Path, items: list[Item]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = path.parent.resolve()
    path.write_text(
        "".join(
            json.dumps(item.to_record(base_dir), ensure_ascii=False) + "\n"
            for item in items
        )
    )
