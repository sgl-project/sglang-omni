# SPDX-License-Identifier: Apache-2.0
"""Files of the small checkpoints the native probe tests write."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TypedDict


class TensorHeader(TypedDict):
    dtype: str
    shape: list[int]
    data_offsets: list[int]


def write_safetensors(
    path: Path, tensors: dict[str, tuple[list[int], list[float]]]
) -> None:
    """Float32 tensors, each given as its shape and flat values."""
    header: dict[str, TensorHeader] = {}
    data = bytearray()
    for name, (shape, values) in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [len(data), len(data) + 4 * len(values)],
        }
        data += struct.pack(f"<{len(values)}f", *values)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(data))


def write_sentencepiece_model(path: Path, pieces: list[str]) -> None:
    """A tokenizer.model whose ids are the places of pieces, each under 126 bytes."""
    model = bytearray()
    for piece in pieces:
        encoded = piece.encode()
        entry = b"\x0a" + bytes([len(encoded)]) + encoded
        model += b"\x0a" + bytes([len(entry)]) + entry
    path.write_bytes(bytes(model))


def byte_level_vocabulary() -> dict[str, int]:
    """Token ids 0 to 255 as the byte-level BPE spells each byte."""
    printable = set(range(ord("!"), ord("~") + 1))
    printable |= set(range(0xA1, 0xAC + 1))
    printable |= set(range(0xAE, 0xFF + 1))
    vocabulary = {}
    next_code_point = 256
    for byte in range(256):
        if byte in printable:
            vocabulary[chr(byte)] = byte
        else:
            vocabulary[chr(next_code_point)] = byte
            next_code_point += 1
    return vocabulary
