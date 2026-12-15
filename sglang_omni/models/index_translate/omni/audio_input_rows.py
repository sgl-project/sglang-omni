# SPDX-License-Identifier: Apache-2.0
"""Optional source-input row overrides for audio control tokens."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

AUDIO_INPUT_ROWS_FILENAME = "audio-input-rows3.safetensors"
AUDIO_INPUT_ROWS_METADATA_FILENAME = "audio_input_rows.json"
AUDIO_INPUT_ROWS_TENSOR_NAME = "source_audio_input_rows"
AUDIO_INPUT_ROWS_TOKEN_NAMES = ("<|audio_start|>", "<|audio_end|>", "<|audio_pad|>")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioInputRowsSpec:
    """Resolved metadata for one model's optional source-input rows."""

    rows_path: Path
    tensor_name: str
    token_ids: tuple[int, ...]


def read_audio_input_rows_spec(checkpoint_dir: Path) -> AudioInputRowsSpec | None:
    metadata_path = checkpoint_dir / AUDIO_INPUT_ROWS_METADATA_FILENAME
    if not metadata_path.is_file():
        return None
    else:
        pass
    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{metadata_path} must contain a JSON object")
    else:
        pass
    filename = raw.get("file")
    tensor_name = raw.get("tensor")
    raw_token_ids = raw.get("token_ids")
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"{metadata_path} has no source rows filename")
    elif not isinstance(tensor_name, str) or not tensor_name:
        raise ValueError(f"{metadata_path} has no source rows tensor name")
    elif not isinstance(raw_token_ids, list) or not all(
        isinstance(token_id, int) for token_id in raw_token_ids
    ):
        raise ValueError(f"{metadata_path} has no integer token_ids list")
    else:
        pass
    rows_path = checkpoint_dir / filename
    if not rows_path.is_file():
        raise FileNotFoundError(f"audio input rows file is missing: {rows_path}")
    else:
        pass
    return AudioInputRowsSpec(
        rows_path=rows_path,
        tensor_name=tensor_name,
        token_ids=tuple(raw_token_ids),
    )


class AudioInputRows:
    """Replace source embeddings for configured audio control token IDs."""

    def __init__(
        self,
        embedding: nn.Embedding,
        rows: torch.Tensor,
        token_ids: tuple[int, ...],
    ) -> None:
        self.embedding = embedding
        self.rows = rows.to(device=embedding.weight.device)
        self.token_ids = token_ids
        self.active: contextvars.ContextVar[bool] = contextvars.ContextVar(
            "index_translate_audio_source_input_rows",
            default=False,
        )
        self.handle = embedding.register_forward_hook(
            self.replace_audio_rows,
            with_kwargs=True,
        )

    def replace_audio_rows(
        self,
        module: nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: Mapping[str, object],
        output: torch.Tensor,
    ) -> torch.Tensor:
        if not self.active.get():
            return output
        else:
            pass
        input_ids = args[0] if args else kwargs.get("input")
        assert isinstance(input_ids, torch.Tensor)
        assert output.shape[:-1] == input_ids.shape
        replacement: torch.Tensor | None = None
        for row, token_id in zip(self.rows, self.token_ids):
            mask = input_ids == token_id
            if not bool(mask.any().item()):
                continue
            elif replacement is None:
                replacement = output.clone()
            else:
                pass
            replacement[mask] = row.to(device=output.device, dtype=output.dtype)
        if replacement is None:
            return output
        else:
            return replacement

    @contextlib.contextmanager
    def audio_context(self) -> Iterator[None]:
        token = self.active.set(True)
        try:
            yield
        finally:
            self.active.reset(token)


def load_audio_input_rows(
    checkpoint_dir: Path,
    embedding: nn.Embedding,
) -> AudioInputRows | None:
    spec = read_audio_input_rows_spec(checkpoint_dir)
    if spec is None:
        return None
    else:
        pass
    tensors = load_file(str(spec.rows_path), device="cpu")
    if set(tensors) != {spec.tensor_name}:
        raise ValueError(f"{spec.rows_path} must contain only {spec.tensor_name!r}")
    else:
        pass
    rows = tensors[spec.tensor_name]
    if rows.dtype != torch.bfloat16:
        raise ValueError(
            f"{spec.rows_path} source rows must be bfloat16, got {rows.dtype}"
        )
    elif len(spec.token_ids) == 0:
        raise ValueError("audio input rows must map at least one token id")
    elif len(set(spec.token_ids)) != len(spec.token_ids):
        raise ValueError("audio input rows token ids must be unique")
    elif rows.dim() != 2 or rows.shape[0] != len(spec.token_ids):
        raise ValueError(
            f"{spec.rows_path} source rows shape {tuple(rows.shape)} does not "
            f"match token ids {spec.token_ids}"
        )
    elif rows.shape[1] != embedding.embedding_dim:
        raise ValueError(
            f"{spec.rows_path} source rows width {rows.shape[1]} does not match "
            f"embedding width {embedding.embedding_dim}"
        )
    elif any(
        token_id < 0 or token_id >= embedding.num_embeddings
        for token_id in spec.token_ids
    ):
        raise ValueError(
            f"{spec.rows_path} token ids {spec.token_ids} are outside vocabulary "
            f"size {embedding.num_embeddings}"
        )
    else:
        pass
    logger.info(
        f"index_translate: loaded audio input rows from {spec.rows_path} "
        f"for tokens {spec.token_ids}"
    )
    return AudioInputRows(embedding, rows, spec.token_ids)


__all__ = [
    "AUDIO_INPUT_ROWS_FILENAME",
    "AUDIO_INPUT_ROWS_METADATA_FILENAME",
    "AUDIO_INPUT_ROWS_TENSOR_NAME",
    "AUDIO_INPUT_ROWS_TOKEN_NAMES",
    "AudioInputRows",
    "AudioInputRowsSpec",
    "load_audio_input_rows",
    "read_audio_input_rows_spec",
]
