# SPDX-License-Identifier: Apache-2.0
"""DFlash draft that proposes from its own reduced-vocabulary head.

SGLang's draft borrows the target head. A speculators checkpoint trains over a subset of
the target vocabulary instead, so proposals go through its head and its token mapping.
A speculators DFlash2 checkpoint keeps the full vocabulary and borrows the target head,
so it loads as SGLang's own DFlash2 draft and runs under SGLang's worker.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from tempfile import TemporaryDirectory

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import get_exec
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from torch import nn
from transformers import Qwen3Config

from sglang_omni.speculative.draft_checkpoint import (
    resolve_draft_directory,
    write_draft_checkpoint,
)
from sglang_omni.speculative.min_p_dflash import MinPDFlashWorker

DRAFT_ARCHITECTURE = "ReducedVocabularyDFlashDraftModel"
SELECTOR_DRAFT_ARCHITECTURE = "DFlash2DraftModel"


def materialize_draft_checkpoint(
    draft_model_path: str,
    revision: str | None,
    *,
    allow_non_causal: bool = False,
) -> TemporaryDirectory[str]:
    """Write a loadable copy of a speculators-format DFlash or DFlash2 draft.

    The copy has a flat qwen3 config that names the draft class (the reduced-vocabulary
    one, or SGLang's DFlash2 draft with its convolutions and candidate selector) and
    links the original weights. Non-causal windows require the caller's opt-in.
    The caller releases it once the engine has loaded.
    """
    source_dir = resolve_draft_directory(draft_model_path, revision)
    with open(os.path.join(source_dir, "config.json")) as config_file:
        source_config = json.load(config_file)
    model_type = source_config.get("speculators_model_type")
    if model_type not in ("dflash", "dflash2"):
        raise ValueError(
            f"{draft_model_path} is not a speculators DFlash or DFlash2 checkpoint"
        )
    elif source_config.get("sample_from_anchor", False):
        raise ValueError(f"{draft_model_path} samples from the anchor token")
    elif source_config["sliding_window_non_causal"] and not allow_non_causal:
        raise ValueError(f"{draft_model_path} uses non-causal sliding windows")
    else:
        pass
    draft_config = {
        **source_config["transformer_layer_config"],
        "model_type": "qwen3",
        "architectures": [DRAFT_ARCHITECTURE],
        "draft_vocab_size": source_config["draft_vocab_size"],
        "tie_word_embeddings": False,
        "dtype": source_config["dtype"],
        "dflash_config": {
            # note (wilsonzheng0327): speculators aux id i reads the residual stream
            # before decoder layer i, which SGLang captures for target layer id i - 1.
            "target_layer_ids": [
                int(layer_id) - 1
                for layer_id in source_config["aux_hidden_state_layer_ids"]
            ],
            "mask_token_id": source_config["mask_token_id"],
            "block_size": source_config["block_size"],
            "sample_from_anchor": False,
        },
    }
    if source_config["sliding_window_non_causal"]:
        draft_config["is_causal"] = False
    else:
        pass
    if model_type == "dflash2":
        # The selector draft proposes through the target head over the full vocabulary.
        draft_config["architectures"] = [SELECTOR_DRAFT_ARCHITECTURE]
        draft_config.pop("draft_vocab_size")
        for key in (
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            draft_config["dflash_config"][key] = source_config[key]
    else:
        pass
    return write_draft_checkpoint(
        source_dir,
        draft_config,
        [
            file_name
            for file_name in os.listdir(source_dir)
            if ".safetensors" in file_name
        ],
        prefix="dflash-draft-",
    )


def draft_worker_class(draft_checkpoint_dir: str) -> type[DFlashWorkerV2]:
    """SGLang's worker for a selector draft, else the reduced-vocabulary worker."""
    with open(os.path.join(draft_checkpoint_dir, "config.json")) as config_file:
        architectures = json.load(config_file)["architectures"]
    if architectures == [SELECTOR_DRAFT_ARCHITECTURE]:
        return DFlashWorkerV2
    else:
        return ReducedVocabularyDFlashWorker


def prepare_dflash_draft(
    overrides: dict[str, object], *, allow_non_causal: bool = False
) -> tuple[TemporaryDirectory[str], type[DFlashWorkerV2]]:
    """Point the engine at a loadable copy of its DFlash draft, and pick the worker that serves it.

    The caller removes the copy once the engine has loaded.
    """
    draft_model_path = overrides.get("speculative_draft_model_path")
    revision = overrides.get("speculative_draft_model_revision")
    if not isinstance(draft_model_path, str) or not draft_model_path:
        raise ValueError(
            "speculative_algorithm=DFLASH needs speculative_draft_model_path"
        )
    elif revision is not None and not isinstance(revision, str):
        raise ValueError("speculative_draft_model_revision must be a string")
    else:
        pass
    # note (wilsonzheng0327): SGLang reads the draft config while resolving the server args, so the flat copy must exist before that.
    draft_checkpoint = materialize_draft_checkpoint(
        draft_model_path, revision, allow_non_causal=allow_non_causal
    )
    overrides["speculative_draft_model_path"] = draft_checkpoint.name
    overrides["speculative_draft_model_revision"] = None
    return draft_checkpoint, draft_worker_class(draft_checkpoint.name)


def dflash_verify_width(
    overrides: Mapping[str, object], draft_checkpoint_dir: str
) -> int:
    """Tokens SGLang verifies per DFlash step."""
    dflash_block_size = overrides.get("speculative_dflash_block_size")
    num_draft_tokens = overrides.get("speculative_num_draft_tokens")
    # note (wilsonzheng0327): SGLang verifies speculative_dflash_block_size tokens per step, else speculative_num_draft_tokens, else the draft's block size.
    if dflash_block_size is not None:
        return int(dflash_block_size)
    elif num_draft_tokens is not None:
        return int(num_draft_tokens)
    else:
        with open(os.path.join(draft_checkpoint_dir, "config.json")) as config_file:
            return int(json.load(config_file)["dflash_config"]["block_size"])


def dflash_speculative_reserve_tokens(
    overrides: Mapping[str, object], draft_checkpoint_dir: str
) -> int:
    """Token slots SGLang reserves past a draft request's committed tokens: two verify widths."""
    return 2 * dflash_verify_width(overrides, draft_checkpoint_dir)


class ReducedVocabularyDFlashDraftModel(DFlashDraftModel):
    """DFlash backbone with its trained output head and target-token mapping."""

    draft_to_target_token_ids: torch.Tensor

    def __init__(
        self,
        config: Qwen3Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        self.lm_head: nn.Linear = nn.Linear(
            config.hidden_size, config.draft_vocab_size, bias=False
        )
        self.register_buffer(
            "draft_to_target_token_ids",
            torch.empty(config.draft_vocab_size, dtype=torch.long),
            persistent=False,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        checkpoint_weights = dict(weights)
        token_id_offsets = checkpoint_weights.pop("d2t")
        super().load_weights(checkpoint_weights.items())
        self.draft_to_target_token_ids.copy_(
            token_id_offsets
            + torch.arange(token_id_offsets.numel(), device=token_id_offsets.device)
        )

    def propose_token_ids(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states.to(self.lm_head.weight.dtype))
        return self.draft_to_target_token_ids[logits.argmax(dim=-1)]


class DraftBlockSampler:
    """Fold the draft head into the draft CUDA graph, with its proposals in fixed storage."""

    def __init__(
        self,
        draft_model: ReducedVocabularyDFlashDraftModel,
        block_size: int,
        max_batch_size: int,
    ) -> None:
        self.draft_model: ReducedVocabularyDFlashDraftModel = draft_model
        self.block_size: int = block_size
        self.out: torch.Tensor = torch.empty(
            max_batch_size * (block_size - 1),
            dtype=torch.long,
            device=draft_model.lm_head.weight.device,
        )

    def prepare_step(self, *, bs: int, sampling_info: SamplingBatchInfo) -> None:
        """The draft proposes by argmax, so a step has nothing to set."""

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        # The capture hook hands every sampler input_ids; a block's first row is its
        # anchor, already committed, so it has no proposal.
        hidden_size = hidden_states.shape[-1]
        proposal_hidden_states = hidden_states.reshape(
            -1, self.block_size, hidden_size
        )[:, 1:].reshape(-1, hidden_size)
        self.out[: proposal_hidden_states.shape[0]].copy_(
            self.draft_model.propose_token_ids(proposal_hidden_states)
        )


class ReducedVocabularyDFlashWorker(MinPDFlashWorker):
    """Propose from the draft's trained head on both the captured and the eager path."""

    def _maybe_build_draft_sampler(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self,
    ) -> DraftBlockSampler | None:
        if envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get() or self.block_size <= 1:
            return None
        else:
            return DraftBlockSampler(
                self.draft_model,
                self.block_size,
                max(get_exec().graph.cuda_graph_config.decode.bs),
            )

    def _greedy_sample_from_vocab_parallel_head(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head: nn.Module,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        # The worker hands over the target head; this draft trained its own.
        return self.draft_model.propose_token_ids(hidden_states)
