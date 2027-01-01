# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding for Whisper with a separate draft decoder that shares the target's encoder.

A request's encoder slots lead its req_to_token row, so every draft and verify forward here runs through the encoder-aware attention paths instead of SGLang's speculative workers, which address slots by decoder length alone.
"""

from __future__ import annotations

import bisect
import copy
import glob
import json
import logging
import os
from collections.abc import Iterable
from tempfile import TemporaryDirectory
from typing import Protocol

import torch
from safetensors import safe_open
from sglang.srt.configs.model_execution import draft_model_scope, in_draft_model_scope
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind, WindowRead
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_device, get_flags, get_spec
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import draft_pp_context
from sglang.srt.utils import is_flashinfer_available
from torch import nn
from transformers import WhisperConfig

from sglang_omni.models.whisper_asr.draft_cuda_graph import (
    DraftDecodeGraph,
    draft_capture_stream,
)
from sglang_omni.models.whisper_asr.sglang_model import (
    LogitsProcessor,
    WhisperDecoderModel,
    WhisperForConditionalGeneration,
)
from sglang_omni.models.whisper_asr.timestamp_logit_processor import (
    WhisperTimestampParams,
    apply_timestamp_rules_on_device,
    timestamp_state_after,
)
from sglang_omni.speculative.draft_checkpoint import (
    resolve_draft_directory,
    write_draft_checkpoint,
)
from sglang_omni.speculative.target_worker import SpeculativeTargetWorker

if is_flashinfer_available():
    from flashinfer import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )
    from sglang.srt.layers.attention.flashinfer_backend import (
        FlashInferIndicesUpdaterPrefill,
        MultiItemScoringParams,
    )
else:
    pass

logger = logging.getLogger(__name__)

DRAFT_ARCHITECTURE = "WhisperDraftForCausalLM"
# note (Haoling Pu): these graphs take about 1 GB on an H100, and a round of more requests keeps the step loop.
DRAFT_GRAPH_BATCH_SIZES = (1, 2, 4, 8, 16, 32)
SHARED_ENCODER_TENSOR_NAMES = (
    "model.encoder.conv1.weight",
    "model.encoder.layer_norm.weight",
)


def materialize_draft_checkpoint(
    draft_model_path: str, revision: str | None
) -> TemporaryDirectory[str]:
    """Write a loadable copy of a Whisper draft that names the decoder-only draft class.

    WhisperForConditionalGeneration stays as a second architecture, so SGLang still serves the draft as an encoder-decoder model, and the config drops the encoder layers, which the draft does not load. The caller releases the copy once the engine has loaded.
    """
    source_dir = resolve_draft_directory(draft_model_path, revision)
    with open(os.path.join(source_dir, "config.json")) as config_file:
        draft_config = json.load(config_file)
    if draft_config.get("model_type") != "whisper":
        raise ValueError(f"{draft_model_path} is not a Whisper checkpoint")
    else:
        pass
    draft_config["architectures"] = [
        DRAFT_ARCHITECTURE,
        "WhisperForConditionalGeneration",
    ]
    draft_config["encoder_layers"] = 0
    return write_draft_checkpoint(
        source_dir,
        draft_config,
        [
            file_name
            for file_name in os.listdir(source_dir)
            if file_name.endswith(".safetensors") or file_name.startswith("tokenizer")
        ],
        prefix="whisper-draft-",
    )


class AudioEncoder(Protocol):
    def __call__(self, audio_features: torch.Tensor) -> torch.Tensor: ...


class WhisperDraftForCausalLM(WhisperForConditionalGeneration):
    """A Whisper decoder whose encoder states come from the target's encoder."""

    def __init__(
        self,
        config: WhisperConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        del prefix
        nn.Module.__init__(self)
        self.config = config
        self.model = WhisperDecoderModel(config, quant_config=quant_config)
        self.proj_out = self.model.decoder.embed_tokens
        self.lm_head = self.proj_out
        self.logits_processor = LogitsProcessor(config)
        self.start_layer = 0
        self.end_layer = int(config.decoder_layers) * 2
        self.encoder_graph_runner = None
        # note (zhumengzhiren): the shared forward reads this, and only the target scores <|startoftranscript|>.
        self.start_of_transcript = None
        # note (wilsonzheng0327): the worker points this at the target's encoder.
        self.target_encoder: AudioEncoder | None = None

    def run_encoder(self, audio_features: torch.Tensor) -> torch.Tensor:
        if self.target_encoder is None:
            raise RuntimeError("the Whisper draft has no encoder of its own")
        else:
            return self.target_encoder(audio_features)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        super().load_weights(
            (name, weight)
            for name, weight in weights
            if not name.startswith("model.encoder.")
        )


class WhisperVerifyInput(DFlashVerifyInput):
    """A causal chain of tokens per request, after the request's committed decoder tokens.

    Cross-attention reads the encoder slots alone, so its lengths are not widened by the chain.
    """

    kv_start_idx: torch.Tensor | None = None

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        runner_ids: RunnerIds,
        plan: IterationIds,
        kv_indices_buf: torch.Tensor | None = None,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window: WindowRead | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert (
            self.kv_start_idx is not None
        ), "a Whisper verify row starts at a KV column"
        assert window is None
        device = req_pool_indices.device
        batch_size = req_pool_indices.numel()
        query_indptr = torch.arange(
            0,
            (batch_size + 1) * self.draft_token_num,
            step=self.draft_token_num,
            dtype=torch.int32,
            device=device,
        )
        # note (wilsonzheng0327): self-attention rows start past the encoder slots and
        # cross-attention rows at 0, CUDA graph padding rows included.
        kv_lengths = torch.where(
            self.kv_start_idx > 0,
            paged_kernel_lens + self.draft_token_num,
            paged_kernel_lens,
        )
        kv_indptr = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(kv_lengths, dim=0)
        kv_indices = (
            kv_indices_buf
            if kv_indices_buf is not None
            else torch.empty(
                paged_kernel_lens_sum + batch_size * self.draft_token_num,
                dtype=torch.int32,
                device=device,
            )
        )
        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=kv_lengths,
            indptr=kv_indptr,
            out=kv_indices,
            kv_start_idx=self.kv_start_idx,
            kind=kind,
        )
        return kv_indices, kv_indptr, query_indptr, None


def wrap_call_begin_forward(updater: FlashInferIndicesUpdaterPrefill) -> None:
    """Hand each call's KV start index to the Whisper verify input it plans."""
    upstream_call_begin_forward = updater.call_begin_forward

    # note (ratish): called once per attention wrapper with no start index; self-attention
    # reads the row past the encoder slots, cross-attention from column 0.
    def call_begin_forward(
        wrapper_ragged: BatchPrefillWithRaggedKVCacheWrapper,
        wrapper_paged: BatchPrefillWithPagedKVCacheWrapper,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        seq_lens: torch.Tensor,
        prefix_lens: torch.Tensor | None,
        kv_start_idx: torch.Tensor,
        kv_indptr: torch.Tensor,
        qo_indptr: torch.Tensor,
        use_ragged: bool,
        spec_info: SpecInput | None,
        use_sliding_window_kv_pool: bool = False,
        fixed_split_size: int | None = None,
        multi_item_params: MultiItemScoringParams | None = None,
        cross_attention_custom_mask: torch.Tensor | None = None,
        seq_lens_cpu: torch.Tensor | None = None,
        custom_kv_indices: torch.Tensor | None = None,
        window: WindowRead | None = None,
        *,
        plan: IterationIds,
    ) -> None:
        if isinstance(spec_info, WhisperVerifyInput):
            spec_info.kv_start_idx = kv_start_idx
        else:
            pass
        return upstream_call_begin_forward(
            wrapper_ragged,
            wrapper_paged,
            req_pool_indices,
            paged_kernel_lens,
            paged_kernel_lens_sum,
            seq_lens,
            prefix_lens,
            kv_start_idx,
            kv_indptr,
            qo_indptr,
            use_ragged,
            spec_info,
            use_sliding_window_kv_pool,
            fixed_split_size,
            multi_item_params,
            cross_attention_custom_mask,
            seq_lens_cpu,
            custom_kv_indices,
            window,
            plan=plan,
        )

    updater.call_begin_forward = call_begin_forward


def check_shared_encoder(
    target_model: WhisperForConditionalGeneration, draft_checkpoint_dir: str
) -> None:
    """Refuse a draft whose encoder weights differ from the target's, since it reads the target's encoder states."""
    target_parameters = dict(target_model.named_parameters())
    unchecked_names = set(SHARED_ENCODER_TENSOR_NAMES)
    for path in sorted(glob.glob(os.path.join(draft_checkpoint_dir, "*.safetensors"))):
        with safe_open(path, framework="pt") as checkpoint:
            for name in unchecked_names & set(checkpoint.keys()):
                draft_weight = checkpoint.get_tensor(name).float()
                target_weight = target_parameters[name].detach().float().cpu()
                # note (wilsonzheng0327): the two checkpoints may hold the same
                # weights in different half precisions.
                if draft_weight.shape != target_weight.shape or not torch.allclose(
                    draft_weight, target_weight, rtol=1e-2, atol=1e-5
                ):
                    raise ValueError(
                        f"the Whisper draft's {name} differs from the target's; "
                        "the draft must share the target's encoder"
                    )
                else:
                    unchecked_names.discard(name)
    if unchecked_names:
        raise ValueError(
            f"the Whisper draft checkpoint lacks {sorted(unchecked_names)}, "
            "so its encoder cannot be checked against the target's"
        )
    else:
        pass


class WhisperVerifyGraphRunner(DecodeCudaGraphRunner):
    """Capture the target's verify graphs with the verify input its replays carry.

    SGLang captures a STANDALONE target with EAGLE's tree-mask verify input, and this worker verifies an unmasked causal chain.
    """

    def get_spec_info(
        self,
        num_tokens: int,
        ragged_verify_layout: RaggedVerifyLayout | None = None,
    ) -> SpecInput:
        return WhisperVerifyInput(
            draft_token=None,
            positions=None,
            draft_token_num=self.speculative_num_draft_tokens,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )


class WhisperDraftWorker(EagleDraftWorkerBase):
    """Holds the draft model runner for the hooks SGLang calls on a draft worker."""

    def __init__(self, draft_worker: TpModelWorker) -> None:
        super().__init__()
        self.draft_worker = draft_worker
        self.draft_runner = draft_worker.model_runner

    def draft(self) -> None:
        raise NotImplementedError("WhisperSpeculativeWorker drafts in its own step")

    def draft_extend(self) -> None:
        raise NotImplementedError("WhisperSpeculativeWorker drafts in its own step")

    def init_attention_backends(self) -> None:
        self.draft_worker.init_attention_backends()

    def init_cuda_graphs(self) -> None:
        # note (wilsonzheng0327): a compiled draft decode copies the layer's whole K/V
        # buffer on every KV store.
        flags = get_flags().capture
        enable_torch_compile = flags.enable_torch_compile
        flags.enable_torch_compile = False
        self.draft_worker.init_cuda_graphs(capture_decode_cuda_graph=True)
        flags.enable_torch_compile = enable_torch_compile


class ChainSampler:
    """Draw and check one speculative chain per request with that request's own sampling.

    A greedy request (top_k 1) drafts and checks by argmax, as plain greedy decoding does. A sampled request draws each draft from the draft's distribution q and accepts it with probability min(1, p/q) under the target's distribution p. The first rejected position is drawn from max(p - q, 0) renormalized, and a fully accepted chain draws its bonus token from p, so the committed tokens follow the target's distribution (Leviathan et al., 2023). A request with segment timestamps applies Whisper's timestamp rules to every draft and verify row, counting the drafts ahead of the row as emitted.
    """

    def __init__(self, batch: ScheduleBatch) -> None:
        sampling_info = batch.sampling_info
        self.logit_bias = sampling_info.logit_bias
        self.is_all_greedy = sampling_info.facts.all_greedy
        self.greedy_rows = None if self.is_all_greedy else sampling_info.top_ks <= 1
        self.temperatures = sampling_info.temperatures.view(-1, 1)
        timestamp_rows: list[int] = []
        last_tokens: list[int] = []
        penultimate_tokens: list[int] = []
        last_timestamps: list[int] = []
        self.timestamp_params: WhisperTimestampParams | None = None
        for row, req in enumerate(batch.reqs):
            custom_params = req.sampling_params.custom_params
            if custom_params and custom_params.get("segment_timestamps"):
                # note (wilsonzheng0327): output_ids ends with the newest committed token, the chain's first input, so it is never empty here.
                history = req.output_ids
                timestamp_begin = int(custom_params["timestamp_begin_id"])
                timestamp_rows.append(row)
                last_tokens.append(history[-1])
                penultimate_tokens.append(
                    history[-2] if len(history) > 1 else timestamp_begin
                )
                last_timestamps.append(
                    next(
                        (
                            token
                            for token in reversed(history)
                            if token >= timestamp_begin
                        ),
                        -1,
                    )
                )
                self.timestamp_params = custom_params
            else:
                pass
        device = sampling_info.temperatures.device
        self.timestamp_rows = (
            torch.tensor(timestamp_rows, dtype=torch.long, device=device)
            if timestamp_rows
            else None
        )
        # note (wilsonzheng0327): the rules read only the last token, the one before it and the last timestamp, so each draft moves these on the device and no row waits for the host.
        self.timestamp_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
            [
                tuple(
                    torch.tensor(values, dtype=torch.long, device=device)
                    for values in (last_tokens, penultimate_tokens, last_timestamps)
                )
            ]
            if timestamp_rows
            else []
        )
        self.draft_probs: list[torch.Tensor] = []

    def scores(self, logits: torch.Tensor) -> torch.Tensor:
        """Bias the draft or verify logits; logits is [batch, vocab] or [batch, rows, vocab]."""
        if self.logit_bias is not None:
            scores = logits.clone()
            rows_per_request = 1 if logits.dim() == 2 else logits.shape[1]
            self.logit_bias.apply(scores.view(-1, scores.shape[-1]), rows_per_request)
            return scores
        elif self.timestamp_rows is not None:
            return logits.clone()
        else:
            return logits

    def apply_timestamp_rules(
        self,
        scores: torch.Tensor,
        states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Mask the timestamp rows of [batch, positions, vocab] scores, position j with states[j]."""
        positions = len(states)
        rows = scores[self.timestamp_rows].view(-1, scores.shape[-1])
        last_token, penultimate_token, last_timestamp = (
            torch.stack(values, dim=1).view(-1) for values in zip(*states)
        )
        apply_timestamp_rules_on_device(
            rows,
            last_token=last_token,
            penultimate_token=penultimate_token,
            last_timestamp=last_timestamp,
            params=self.timestamp_params,
        )
        scores[self.timestamp_rows] = rows.view(-1, positions, scores.shape[-1])

    def draw(self, logits: torch.Tensor) -> torch.Tensor:
        """The next draft token of every request, from the draft's [batch, vocab] logits."""
        scores = self.scores(logits)
        if self.timestamp_rows is not None:
            self.apply_timestamp_rules(scores[:, None], self.timestamp_states[-1:])
        else:
            pass
        greedy_tokens = scores.argmax(dim=-1)
        if self.is_all_greedy:
            tokens = greedy_tokens
        else:
            probs = torch.softmax(scores.float() / self.temperatures, dim=-1)
            sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            tokens = torch.where(self.greedy_rows, greedy_tokens, sampled_tokens)
            self.draft_probs.append(probs)
        if self.timestamp_rows is not None:
            self.follow_drafts(tokens[:, None])
        else:
            pass
        return tokens

    def follow_drafts(self, draft_token_ids: torch.Tensor) -> None:
        """Move the timestamp rows' rule state past each of their [batch, drafts] drafts, so verify has the state of every row after them."""
        for drafted in draft_token_ids[self.timestamp_rows].long().unbind(dim=1):
            self.timestamp_states.append(
                timestamp_state_after(
                    self.timestamp_states[-1], drafted, self.timestamp_params
                )
            )

    def verify(
        self, logits: torch.Tensor, draft_token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Check the drafts against the target's [batch, rows, vocab] logits.

        Returns each request's number of accepted drafts and its rows' committed tokens: the accepted drafts, then the target's token at the first rejected row, or the bonus after a fully accepted chain.
        """
        batch_size, draft_steps = draft_token_ids.shape
        scores = self.scores(logits)
        if self.timestamp_rows is not None:
            self.apply_timestamp_rules(scores, self.timestamp_states)
        else:
            pass
        target_token_ids = scores.argmax(dim=-1)
        greedy_accepted = target_token_ids[:, :draft_steps] == draft_token_ids
        if self.is_all_greedy:
            num_correct_drafts = greedy_accepted.int().cumprod(dim=1).sum(dim=1)
            return num_correct_drafts, target_token_ids
        else:
            pass
        target_probs = torch.softmax(
            scores.float() / self.temperatures[:, :, None], dim=-1
        )
        draft_probs = torch.stack(self.draft_probs, dim=1)
        drafts = draft_token_ids.long()[:, :, None]
        target_draft_probs = target_probs[:, :draft_steps].gather(2, drafts).squeeze(2)
        draft_draft_probs = draft_probs.gather(2, drafts).squeeze(2)
        sampled_accepted = (
            torch.rand_like(target_draft_probs) * draft_draft_probs < target_draft_probs
        )
        accepted = torch.where(
            self.greedy_rows[:, None], greedy_accepted, sampled_accepted
        )
        num_correct_drafts = accepted.int().cumprod(dim=1).sum(dim=1)
        rows = torch.arange(batch_size, device=logits.device)
        stop_probs = target_probs[rows, num_correct_drafts]
        rejected = (num_correct_drafts < draft_steps)[:, None]
        stop_draft_probs = (
            draft_probs[rows, num_correct_drafts.clamp(max=draft_steps - 1)] * rejected
        )
        residual = (stop_probs - stop_draft_probs).clamp(min=0)
        residual_mass = residual.sum(dim=-1, keepdim=True)
        # note (wilsonzheng0327): the residual is empty only where p equals q, which never rejects; p keeps the draw valid.
        residual = torch.where(
            residual_mass > 0, residual / residual_mass.clamp(min=1e-30), stop_probs
        )
        sampled_stop_tokens = torch.multinomial(residual, num_samples=1).squeeze(1)
        stop_tokens = torch.where(
            self.greedy_rows,
            target_token_ids[rows, num_correct_drafts],
            sampled_stop_tokens,
        )
        committed_token_ids = torch.cat(
            [draft_token_ids, draft_token_ids[:, :1]], dim=1
        ).to(target_token_ids.dtype)
        committed_token_ids[rows, num_correct_drafts] = stop_tokens
        return num_correct_drafts, committed_token_ids


class WhisperSpeculativeWorker(BaseSpecWorker):
    """Chain speculation: the draft proposes speculative_num_steps tokens and the target checks them in one forward.

    The draft's first step reads two tokens, the last committed one and the newest, so a fully accepted chain's last token gets its draft KV before it is attended.
    """

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: SpeculativeTargetWorker,
    ) -> None:
        super().__init__()
        self.device = get_device().device
        self._target_worker = target_worker  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.speculative_num_steps = int(get_spec().speculative_num_steps)
        self.speculative_num_draft_tokens = int(get_spec().speculative_num_draft_tokens)
        if (
            int(get_spec().speculative_eagle_topk or 1) != 1
            or self.speculative_num_draft_tokens != self.speculative_num_steps + 1
        ):
            raise ValueError(
                "Whisper speculative decoding drafts a chain: set "
                "speculative_eagle_topk=1 and speculative_num_draft_tokens="
                "speculative_num_steps + 1"
            )
        else:
            pass
        with draft_pp_context(), draft_model_scope():
            draft_tp_worker = TpModelWorker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                is_draft_worker=True,
                context_length=target_worker.model_runner.model_config.context_len,
            )
        self._draft_worker = WhisperDraftWorker(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            draft_tp_worker
        )
        self.draft_runner: ModelRunner = draft_tp_worker.model_runner
        # note (wilsonzheng0327): the draft decodes plainly, so it captures plain
        # decode graphs rather than EAGLE draft graphs.
        self.draft_runner.spec_algorithm = SpeculativeAlgorithm.NONE
        # note (ratish): set on this target's runner alone, so no other runner of the process captures with it and nothing outlives the runner.
        target_worker.model_runner._decode_cuda_graph_runner_cls = (  # noqa: leading-underscore  # upstream name
            lambda: WhisperVerifyGraphRunner
        )
        target_model = target_worker.model_runner.model
        draft_model = self.draft_runner.model
        if draft_model.config.vocab_size != target_model.config.vocab_size:
            raise ValueError("the Whisper draft's vocabulary differs from the target's")
        else:
            pass
        check_shared_encoder(target_model, get_spec().speculative_draft_model_path)
        draft_model.target_encoder = target_model.run_encoder
        self.previous_token_ids: torch.Tensor | None = None
        self.draft_graphs: list[DraftDecodeGraph] = []
        self.timestamp_draft_graphs: list[DraftDecodeGraph] = []

    def init_attention_backends(self) -> None:
        super().init_attention_backends()
        wrap_call_begin_forward(
            self.target_worker.model_runner.attn_backend.indices_updater_prefill
        )
        wrap_call_begin_forward(self.draft_runner.attn_backend.indices_updater_prefill)

    def alloc_memory_pool(
        self,
        *,
        memory_pool_config: MemoryPoolConfig,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        sampling_params_pool: SamplingParamsPool,
    ) -> None:
        self.draft_worker.draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.previous_token_ids = torch.zeros(
            req_to_token_pool.req_to_token.shape[0],
            dtype=torch.int64,
            device=self.device,
        )

    @in_draft_model_scope
    def init_cuda_graphs(self) -> None:
        self.draft_worker.init_cuda_graphs()
        # note (Haoling Pu): the draft graphs follow the draft's decode graphs, so disable_cuda_graph turns them off too, and their attention reads the KV cache without scales, so it needs the model's dtype there.
        if (
            self.speculative_num_steps > 1
            and self.draft_runner.decode_cuda_graph_runner is not None
            and self.draft_runner.kv_cache_dtype == self.draft_runner.dtype
        ):
            free_bytes_before, _ = torch.cuda.mem_get_info()
            memory_pool = torch.cuda.graph_pool_handle()
            # note (Haoling Pu): a graph keeps the cuBLAS workspace of the stream it was captured on, and the encoder's graphs, which replay on their own thread, took torch.cuda.graph's shared default stream, so these graphs take their own.
            capture_stream = draft_capture_stream()
            # note (Haoling Pu): a round holds at most the request pool's rows, so a graph past the first size that holds them all would never replay.
            graph_batch_sizes = DRAFT_GRAPH_BATCH_SIZES[
                : bisect.bisect_left(
                    DRAFT_GRAPH_BATCH_SIZES, self.req_to_token_pool.size
                )
                + 1
            ]
            # note (Tz22z): the request builder reads the no-timestamps id from the same generation config and starts the timestamps right after it.
            target_runner = self.target_worker.model_runner
            no_timestamps_token_id = int(
                target_runner.model_config.hf_generation_config.no_timestamps_token_id
            )
            timestamp_params = {
                "segment_timestamps": True,
                "timestamp_begin_id": no_timestamps_token_id + 1,
                "no_timestamps_token_id": no_timestamps_token_id,
                # note (Tz22z): the request builder takes eos from the tokenizer, which this worker does not hold. Verify applies the request's own rules, so a different eos here would only cost acceptance.
                "eos_token_id": int(target_runner.model.config.eos_token_id),
                "max_initial_timestamp_index": None,
            }
            # note (Haoling Pu): the largest graph is captured first, so the smaller ones reuse its memory in the shared pool.
            for batch_size in sorted(graph_batch_sizes, reverse=True):
                # note (Tz22z): the timestamp rules add to a graph's memory, so each size captures that graph before the plain one.
                for draft_graphs, graph_timestamp_params in (
                    (self.timestamp_draft_graphs, timestamp_params),
                    (self.draft_graphs, None),
                ):
                    draft_graph = DraftDecodeGraph(
                        self.draft_runner,
                        self.speculative_num_steps - 1,
                        batch_size,
                        timestamp_params=graph_timestamp_params,
                    )
                    draft_graph.capture(memory_pool, capture_stream)
                    draft_graphs.insert(0, draft_graph)
            free_bytes_after, _ = torch.cuda.mem_get_info()
            logger.info(
                f"Captured the Whisper draft decode graphs of {self.speculative_num_steps - 1} steps "
                f"for batch sizes {list(graph_batch_sizes)}, with and without the timestamp rules, "
                f"in {(free_bytes_before - free_bytes_after) / 2**20:.0f} MiB"
            )
        else:
            pass

    def forward_batch_generation(self, batch: ScheduleBatch) -> GenerationBatchResult:
        if batch.forward_mode.is_extend():
            return self.forward_prefill(batch)
        else:
            return self.forward_decode(batch)

    def forward_prefill(self, batch: ScheduleBatch) -> GenerationBatchResult:
        draft_batch = ForwardBatch.init_new(
            batch,
            self.draft_runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.NULL
        )
        self.draft_runner.forward(draft_batch)
        # note (wilsonzheng0327): the sampled token has no KV yet, so the committed
        # length is the prompt's.
        result.new_seq_lens = batch.seq_lens
        last_prompt_rows = torch.cumsum(draft_batch.extend_seq_lens, dim=0) - 1
        self.previous_token_ids[batch.req_pool_indices] = draft_batch.input_ids[
            last_prompt_rows
        ].long()
        result.next_draft_input = self.draft_input(result.next_token_ids)
        return result

    def forward_decode(self, batch: ScheduleBatch) -> GenerationBatchResult:
        batch_size = len(batch.reqs)
        sampler = ChainSampler(batch)
        draft_steps = self.speculative_num_steps
        verify_width = draft_steps + 1
        newest_token_ids = batch.spec_info.bonus_tokens.long()
        previous_token_ids = self.previous_token_ids[batch.req_pool_indices]
        # note (wilsonzheng0327): columns of the previous token, the newest token
        # and the draft_steps drafts.
        newest_columns = (batch.encoder_lens + batch.seq_lens).long()
        column_offsets = torch.arange(-1, verify_width, device=self.device)
        slots = (
            self.req_to_token_pool.req_to_token[batch.req_pool_indices]
            .gather(1, newest_columns[:, None] + column_offsets[None, :])
            .long()
        )

        logits = self.chain_forward(
            batch,
            self.draft_runner,
            token_ids=torch.stack([previous_token_ids, newest_token_ids], dim=1),
            offset=-1,
            slots=slots[:, :2],
        )
        drafts = [sampler.draw(logits.view(batch_size, 2, -1)[:, 1])]
        # note (Tz22z): the timestamp rules add kernels over the whole vocabulary to every step, so a round without timestamps replays the graphs without them.
        draft_graphs = (
            self.draft_graphs
            if sampler.timestamp_rows is None
            else self.timestamp_draft_graphs
        )
        draft_graph = next(
            (graph for graph in draft_graphs if graph.batch_size >= batch_size),
            None,
        )
        # note (Tz22z): both kinds of graph draft by argmax, so a sampled round keeps the step loop.
        if draft_graph is not None and sampler.is_all_greedy:
            draft_graph.load_inputs(batch, drafts[0], sampler.logit_bias)
            if sampler.timestamp_rows is None:
                draft_token_ids = draft_graph.replay()[:batch_size]
            else:
                draft_graph.load_timestamp_state(
                    sampler.timestamp_rows, sampler.timestamp_states[-1]
                )
                draft_token_ids = draft_graph.replay()[:batch_size]
                sampler.follow_drafts(draft_token_ids[:, 1:])
        else:
            for step in range(1, draft_steps):
                logits = self.decode_forward(
                    batch,
                    self.draft_runner,
                    token_ids=drafts[-1],
                    offset=step + 1,
                    slots=slots[:, step + 1],
                )
                drafts.append(sampler.draw(logits))
            draft_token_ids = torch.stack(drafts, dim=1)

        verify_token_ids = torch.cat(
            [newest_token_ids[:, None], draft_token_ids], dim=1
        )
        target_output = self.target_worker.forward_batch_generation(
            None,
            forward_batch=self.chain_batch(
                batch,
                self.target_worker.model_runner,
                token_ids=verify_token_ids,
                offset=0,
                slots=slots[:, 1:],
            ),
            is_verify=True,
        )
        logits_output = target_output.logits_output
        num_correct_drafts, target_token_ids = sampler.verify(
            logits_output.next_token_logits.view(batch_size, verify_width, -1),
            draft_token_ids,
        )
        accept_lens = (num_correct_drafts + 1).to(torch.int32)
        self.previous_token_ids[batch.req_pool_indices] = verify_token_ids.gather(
            1, num_correct_drafts[:, None].long()
        ).squeeze(1)
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=target_token_ids.reshape(-1).to(torch.int32),
            can_run_cuda_graph=target_output.can_run_cuda_graph,
            speculative_num_draft_tokens=verify_width,
            next_draft_input=self.draft_input(
                target_token_ids.gather(1, num_correct_drafts[:, None].long()).squeeze(
                    1
                )
            ),
            accept_lens=accept_lens,
            new_seq_lens=batch.seq_lens + accept_lens,
        )

    def draft_input(self, bonus_token_ids: torch.Tensor) -> EagleDraftInput:
        batch_size = bonus_token_ids.shape[0]
        return EagleDraftInput(
            bonus_tokens=bonus_token_ids.to(torch.int32),
            topk_p=torch.ones((batch_size, 1), dtype=torch.float32, device=self.device),
            topk_index=bonus_token_ids.view(batch_size, 1).long(),
            hidden_states=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )

    def step_batch(
        self,
        batch: ScheduleBatch,
        *,
        forward_mode: ForwardMode,
        token_ids: torch.Tensor,
        offset: int,
        slots: torch.Tensor,
        spec_info: WhisperVerifyInput | None = None,
    ) -> ScheduleBatch:
        """The batch at seq_lens + offset, with its CPU lengths moved on the host."""
        step = copy.copy(batch)
        step.forward_mode = forward_mode
        step.input_ids = token_ids.reshape(-1)
        # note (ratish): one column of the slot table is a strided view, and the KV write reads locations by flat offset.
        step.out_cache_loc = slots.reshape(-1).contiguous()
        step.seq_lens = batch.seq_lens + offset
        step.seq_lens_cpu = batch.seq_lens_cpu + offset
        step.seq_lens_sum = int(step.seq_lens_cpu.sum())
        step.spec_info = spec_info
        step.encoder_cached = [True] * len(batch.reqs)
        step.return_logprob = False
        return step

    def chain_batch(
        self,
        batch: ScheduleBatch,
        runner: ModelRunner,
        *,
        token_ids: torch.Tensor,
        offset: int,
        slots: torch.Tensor,
    ) -> ForwardBatch:
        tokens_per_request = token_ids.shape[1]
        spec_info = WhisperVerifyInput(
            draft_token=token_ids.reshape(-1),
            positions=(
                (batch.seq_lens + offset)[:, None]
                + torch.arange(tokens_per_request, device=self.device)[None, :]
            ).reshape(-1),
            draft_token_num=tokens_per_request,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        step = self.step_batch(
            batch,
            forward_mode=ForwardMode.TARGET_VERIFY,
            token_ids=token_ids,
            offset=offset,
            slots=slots,
            spec_info=spec_info,
        )
        return ForwardBatch.init_new(
            step,
            runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )

    def chain_forward(
        self,
        batch: ScheduleBatch,
        runner: ModelRunner,
        *,
        token_ids: torch.Tensor,
        offset: int,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        forward_batch = self.chain_batch(
            batch, runner, token_ids=token_ids, offset=offset, slots=slots
        )
        return runner.forward(forward_batch).logits_output.next_token_logits

    def decode_forward(
        self,
        batch: ScheduleBatch,
        runner: ModelRunner,
        *,
        token_ids: torch.Tensor,
        offset: int,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        step = self.step_batch(
            batch,
            forward_mode=ForwardMode.DECODE,
            token_ids=token_ids,
            offset=offset,
            slots=slots,
        )
        forward_batch = ForwardBatch.init_new(
            step,
            runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        return runner.forward(forward_batch).logits_output.next_token_logits
