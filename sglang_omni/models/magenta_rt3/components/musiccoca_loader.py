# SPDX-License-Identifier: Apache-2.0
"""Reads the float constants of a MusicCoCa .tflite flatbuffer in the order its operators consume them."""

from __future__ import annotations

import struct
from pathlib import Path

import torch

MODEL_SUBGRAPHS_FIELD = 2
MODEL_BUFFERS_FIELD = 4
SUBGRAPH_TENSORS_FIELD = 0
SUBGRAPH_OPERATORS_FIELD = 3
TENSOR_SHAPE_FIELD = 0
TENSOR_TYPE_FIELD = 1
TENSOR_BUFFER_FIELD = 2
BUFFER_DATA_FIELD = 0
BUFFER_OFFSET_FIELD = 1
BUFFER_SIZE_FIELD = 2
OPERATOR_INPUTS_FIELD = 1
FLOAT32_TENSOR_TYPE = 0


class FlatbufferTables:
    """Table, vector and scalar access into one flatbuffer held in memory."""

    def __init__(self, data: bytearray) -> None:
        self.data = data

    def unsigned(self, position: int) -> int:
        return struct.unpack_from("<I", self.data, position)[0]

    def field_position(self, table: int, field: int) -> int | None:
        vtable = table - struct.unpack_from("<i", self.data, table)[0]
        vtable_bytes = struct.unpack_from("<H", self.data, vtable)[0]
        slot = 4 + 2 * field
        if slot >= vtable_bytes:
            return None
        else:
            pass
        offset = struct.unpack_from("<H", self.data, vtable + slot)[0]
        return table + offset if offset else None

    def scalar(self, table: int, field: int, layout: str, default: int) -> int:
        position = self.field_position(table, field)
        if position is None:
            return default
        else:
            pass
        return struct.unpack_from(layout, self.data, position)[0]

    def vector(self, table: int, field: int) -> tuple[int, int]:
        """The first element's position and the element count; (0, 0) when absent."""
        position = self.field_position(table, field)
        if position is None:
            return 0, 0
        else:
            pass
        start = position + self.unsigned(position)
        return start + 4, self.unsigned(start)

    def tables(self, table: int, field: int) -> list[int]:
        start, count = self.vector(table, field)
        elements = [start + 4 * index for index in range(count)]
        return [element + self.unsigned(element) for element in elements]

    def integers(self, table: int, field: int) -> list[int]:
        start, count = self.vector(table, field)
        return list(struct.unpack_from(f"<{count}i", self.data, start))


def read_float_constants(path: Path, subgraph_index: int) -> list[torch.Tensor]:
    """Constant float32 tensors with more than one element, first use first, each once."""
    if not path.exists():
        raise FileNotFoundError(f"MusicCoCa model file not found at {path}")
    else:
        pass
    data = bytearray(path.read_bytes())
    flatbuffer = FlatbufferTables(data)
    model = flatbuffer.unsigned(0)
    buffers = flatbuffer.tables(model, MODEL_BUFFERS_FIELD)
    subgraph = flatbuffer.tables(model, MODEL_SUBGRAPHS_FIELD)[subgraph_index]
    tensors = flatbuffer.tables(subgraph, SUBGRAPH_TENSORS_FIELD)
    seen_tensor_indices: set[int] = set()
    constants: list[torch.Tensor] = []
    for operator in flatbuffer.tables(subgraph, SUBGRAPH_OPERATORS_FIELD):
        for tensor_index in flatbuffer.integers(operator, OPERATOR_INPUTS_FIELD):
            if tensor_index < 0 or tensor_index in seen_tensor_indices:
                continue
            else:
                pass
            seen_tensor_indices.add(tensor_index)
            tensor = tensors[tensor_index]
            if (
                flatbuffer.scalar(tensor, TENSOR_TYPE_FIELD, "<b", 0)
                != FLOAT32_TENSOR_TYPE
            ):
                continue
            else:
                pass
            shape = flatbuffer.integers(tensor, TENSOR_SHAPE_FIELD)
            element_count = 1
            for size in shape:
                element_count *= size
            buffer = buffers[flatbuffer.scalar(tensor, TENSOR_BUFFER_FIELD, "<I", 0)]
            data_start, data_bytes = flatbuffer.vector(buffer, BUFFER_DATA_FIELD)
            if data_bytes == 0:
                # Note (Junnan Li): files past the 2 GB flatbuffer limit keep tensor data after the flatbuffer.
                data_start = flatbuffer.scalar(buffer, BUFFER_OFFSET_FIELD, "<Q", 0)
                data_bytes = flatbuffer.scalar(buffer, BUFFER_SIZE_FIELD, "<Q", 0)
            else:
                pass
            if data_bytes == 0 or element_count <= 1:
                continue
            else:
                pass
            assert data_bytes == 4 * element_count, (path, tensor_index, shape)
            values = torch.frombuffer(
                data, dtype=torch.float32, count=element_count, offset=data_start
            )
            constants.append(values.reshape(shape).clone())
    return constants


class ConstantSequence:
    """Hands out one graph's constants in consumption order, checking each shape."""

    def __init__(self, constants: list[torch.Tensor]) -> None:
        self.constants = constants
        self.next_index = 0

    def take(self, *shape: int) -> torch.Tensor:
        tensor = self.constants[self.next_index]
        assert tuple(tensor.shape) == shape, (self.next_index, tensor.shape, shape)
        self.next_index += 1
        return tensor

    def finish(self) -> None:
        assert self.next_index == len(self.constants), (
            self.next_index,
            len(self.constants),
        )


__all__ = ["ConstantSequence", "read_float_constants"]
