# SPDX-License-Identifier: Apache-2.0
"""Items: a U1 recording and an optional U2 injected after the system starts talking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue

SAMPLE_RATE_HZ = 16000
PATH_FIELDS = ("u1", "u2", "lead_in", "open_loop_audio")
SEED_DIGEST_BYTES = 8


class HistoryTurn(TypedDict):
    role: Literal["user", "assistant"]
    text: str


def load_pcm(path: Path) -> NDArray[np.int16]:
    samples, sample_rate_hz = sf.read(path, dtype="int16")
    if sample_rate_hz != SAMPLE_RATE_HZ or samples.ndim != 1:
        raise ValueError(
            f"{path}: need 16 kHz mono, got {sample_rate_hz} Hz, shape {samples.shape}"
        )
    else:
        return samples


def seeded_hash(text: str) -> int:
    """A 64-bit integer from the SHA-256 of text, stable across runs and hosts."""
    digest = hashlib.sha256(text.encode()).digest()
    return int.from_bytes(digest[:SEED_DIGEST_BYTES], "big")


@dataclass(kw_only=True)
class Item:
    """One line of an items file; the README lists what each field means."""

    id: str
    u1: Path
    u2: Path | None = None
    lead_in: Path | None = None
    lead_gap_ms: float = 0.0
    t_ms: float = 1000.0
    set_id: str = ""
    version: str = ""
    category: str = ""
    history: list[HistoryTurn] = field(default_factory=list)
    open_loop_u2_s: float | None = None
    open_loop_audio: Path | None = None
    onset_timeout_s: float = 10.0
    tail_s: float = 8.0
    metadata: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lead_in is not None and self.u2 is None:
            raise ValueError(f"{self.id}: lead_in needs u2")
        elif (
            self.t_ms < 0
            or self.lead_gap_ms < 0
            or self.onset_timeout_s <= 0
            or self.tail_s < 0
        ):
            raise ValueError(f"{self.id}: negative timing")
        elif not all(
            turn.get("role") in ("user", "assistant")
            and isinstance(turn.get("text"), str)
            for turn in self.history
        ):
            raise ValueError(
                f"{self.id}: history turns need role user|assistant and text"
            )
        else:
            pass

    @classmethod
    def from_record(cls, record: dict[str, JsonValue], base_dir: Path) -> Item:
        """An item from one decoded line; keys that are not fields go to metadata."""
        values: dict[str, JsonValue | Path] = dict(record)
        for name in PATH_FIELDS:
            relative_path = values.get(name)
            if relative_path is not None:
                values[name] = (base_dir / relative_path).resolve()
            else:
                pass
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
            if (
                isinstance(path, Path)
                and base_dir is not None
                and path.is_relative_to(base_dir)
            ):
                record[name] = str(path.relative_to(base_dir))
            elif isinstance(path, Path):
                record[name] = str(path)
            else:
                pass
        return record


def load_items(path: Path) -> list[Item]:
    items = [
        Item.from_record(json.loads(line), path.parent)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    item_ids = [item.id for item in items]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("duplicate item ids")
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
