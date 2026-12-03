# SPDX-License-Identifier: Apache-2.0
"""Realization attention workspaces and execution options.

Ported from the Duo release (inclusionAI/Duo).
"""

from dataclasses import dataclass

import torch

from sglang_omni.models.duo.protocol.kv_cache import LayerKV


@dataclass(kw_only=True)
class NativeDCPOptions:
    kv_workspace_capacity_tokens: int = 0


class ChunkedLayerKV(LayerKV):
    """Select immutable chunk intervals without enumerating token indices."""

    def append(self, values: tuple[torch.Tensor, torch.Tensor]) -> "ChunkedLayerKV":
        return ChunkedLayerKV(
            self.chunks + (tuple(tensor.detach() for tensor in values),)
        )

    def select_ranges(
        self, ranges: list[tuple[int, int]] | tuple[tuple[int, int], ...]
    ) -> "ChunkedLayerKV":
        selected = []
        offset = 0
        for chunk in self.chunks:
            length = chunk[0].shape[1]
            spans = [
                (max(start, offset) - offset, min(stop, offset + length) - offset)
                for start, stop in ranges
                if max(start, offset) < min(stop, offset + length)
            ]
            if spans and sum(stop - start for start, stop in spans) == length:
                selected.append(chunk)
            elif spans:
                # Note (Junnan Li): A partial chunk is copied so eviction can release its original storage.
                selected.append(
                    tuple(
                        torch.cat(
                            [tensor[:, start:stop] for start, stop in spans], dim=1
                        )
                        for tensor in chunk
                    )
                )
            else:
                pass
            offset += length
        if not selected and self.chunks:
            selected.append(tuple(tensor[:, :0].clone() for tensor in self.chunks[0]))
        else:
            pass
        return ChunkedLayerKV(tuple(selected))


class AttentionKVWorkspace:
    def __init__(self, capacity_tokens: int = 0) -> None:
        self.capacity_tokens = capacity_tokens
        self.history: LayerKV | None = None
        self.buffers: tuple[torch.Tensor, torch.Tensor] | None = None

    def prepare(self, history: LayerKV, current_tokens: int) -> None:
        prefix_tokens = sum(chunk[0].shape[1] for chunk in history.chunks)
        total_tokens = max(self.capacity_tokens, prefix_tokens + current_tokens)
        template = history.chunks[-1]
        if (
            self.buffers is None
            or self.buffers[0].shape[1] < total_tokens
            or self.buffers[0].shape[2:] != template[0].shape[2:]
            or self.buffers[0].dtype != template[0].dtype
            or self.buffers[0].device != template[0].device
        ):
            self.buffers = tuple(
                tensor.new_empty((tensor.shape[0], total_tokens, *tensor.shape[2:]))
                for tensor in template
            )
            self.history = None
        else:
            pass
        if self.history is not history:
            previous_chunks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if self.history is not None:
                offset = 0
                for chunk in self.history.chunks:
                    previous_chunks[offset] = chunk
                    offset += chunk[0].shape[1]
            else:
                pass
            destinations: list[torch.Tensor] = []
            sources: list[torch.Tensor] = []
            offset = 0
            for chunk in history.chunks:
                stop = offset + chunk[0].shape[1]
                previous = previous_chunks.get(offset)
                if previous is None or not all(
                    old is new for old, new in zip(previous, chunk)
                ):
                    for buffer, tensor in zip(self.buffers, chunk):
                        destinations.append(buffer[:, offset:stop])
                        sources.append(tensor)
                else:
                    pass
                offset = stop
            if destinations:
                torch._foreach_copy_(
                    destinations, sources
                )  # noqa: leading-underscore - PyTorch API
            else:
                pass
            self.history = history
        else:
            pass

    def concatenate(
        self, history: LayerKV, current: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not history.chunks:
            return current
        else:
            pass
        self.prepare(history, current[0].shape[1])
        prefix_tokens = sum(chunk[0].shape[1] for chunk in history.chunks)
        total_tokens = prefix_tokens + current[0].shape[1]
        for buffer, tensor in zip(self.buffers, current):
            buffer[:, prefix_tokens:total_tokens].copy_(tensor)
        return tuple(buffer[:, :total_tokens] for buffer in self.buffers)
