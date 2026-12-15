# SPDX-License-Identifier: Apache-2.0
"""AmphionLive SGLang backbones and phase execution."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_5_text import Qwen3_5ForCausalLM
from sglang.srt.models.registry import ModelRegistry
from transformers import PretrainedConfig, PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.spec import (
    AmphionLiveSpec,
    SessionPromptLayout,
    YieldReadoutMode,
)
from sglang_omni.models.amphionlive.thinker_state import (
    ActiveReplyState,
    AmphionLiveSessionState,
    AmphionLiveUnitRequestData,
    advance_reply_text,
    append_fusion_history,
    checked_tool_call,
    decode_tokens_text,
    extract_unit_request_data,
    materialize_prefill_fusion_batch,
    slice_fusion_suffix,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)

AMPHIONLIVE_QWEN35_ARCH = "AmphionLiveQwen35ForCausalLM"
AMPHIONLIVE_QWEN3_ARCH = "AmphionLiveQwen3ForCausalLM"
DUPLEX_HEAD_WEIGHT_PREFIXES: tuple[str, ...] = (
    "audio_proj.",
    "audio_yield_head.",
    "control_embedding.",
    "control_head.",
    "fusion.",
)
HYBRID_DECODE_GRAPH_BUFFER_SLOTS = 64


def is_duplex_head_weight_name(weight_name: str) -> bool:
    """Return whether a safetensors weight key belongs to duplex_heads.safetensors."""
    return weight_name.startswith(DUPLEX_HEAD_WEIGHT_PREFIXES)


class DecodeEmbeddingBufferMixin:
    """Share the static decode embedding buffer used during CUDA graph capture and replay."""

    hybrid_backbone: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.pending_decode_embeds: torch.Tensor | None = None
        self.decode_embeds_buffer: torch.Tensor | None = None

    def validate_prefill(
        self,
        input_embeds_are_projected: bool | None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None,
    ) -> None:
        if input_embeds_are_projected is False:
            raise ValueError(f"{type(self).__name__} expects projected input_embeds")
        elif omni_prefill_rids is not None and not omni_prefill_rids:
            raise ValueError("omni_prefill_rids cannot be empty when provided")
        else:
            pass

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str] | None:
        def backbone_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if is_duplex_head_weight_name(name):
                    continue
                elif self.hybrid_backbone and name.startswith("model.language_model."):
                    yield name.replace("model.language_model.", "model.", 1), weight
                else:
                    yield name, weight

        loaded_parameter_names = super().load_weights(backbone_weights())
        if self.hybrid_backbone and (
            loaded_parameter_names is None
            or "model.embed_tokens.weight" not in loaded_parameter_names
        ):
            raise RuntimeError(
                f"{type(self).__name__} failed to load model.embed_tokens.weight"
            )
        else:
            self.ensure_decode_embeds_buffer(HYBRID_DECODE_GRAPH_BUFFER_SLOTS)
            return loaded_parameter_names if self.hybrid_backbone else None

    def ensure_decode_embeds_buffer(self, max_batch_size: int) -> torch.Tensor:
        """Allocate or reuse the static GPU decode embedding buffer for CUDA graphs."""
        embedding_weight = self.get_input_embeddings().weight
        target_slots = max(1, int(max_batch_size))
        if (
            self.decode_embeds_buffer is None
            or self.decode_embeds_buffer.shape[0] < target_slots
            or self.decode_embeds_buffer.device != embedding_weight.device
            or self.decode_embeds_buffer.dtype != embedding_weight.dtype
        ):
            self.decode_embeds_buffer = torch.zeros(
                (target_slots, int(embedding_weight.shape[1])),
                dtype=embedding_weight.dtype,
                device=embedding_weight.device,
            )
        else:
            pass
        return self.decode_embeds_buffer

    def set_decode_input_embeds(self, decode_embeds: torch.Tensor | None) -> None:
        if decode_embeds is None:
            self.pending_decode_embeds = None
        elif (
            self.decode_embeds_buffer is not None
            and decode_embeds.shape[0] <= self.decode_embeds_buffer.shape[0]
            and decode_embeds.device == self.decode_embeds_buffer.device
        ):
            self.decode_embeds_buffer[: decode_embeds.shape[0]].copy_(
                decode_embeds.to(dtype=self.decode_embeds_buffer.dtype)
            )
            self.pending_decode_embeds = self.decode_embeds_buffer
        else:
            self.pending_decode_embeds = decode_embeds

    def select_input_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not forward_batch.forward_mode.is_decode():
            return input_embeds
        elif (
            self.decode_embeds_buffer is not None
            and input_ids.shape[0] <= self.decode_embeds_buffer.shape[0]
            and (
                self.pending_decode_embeds is self.decode_embeds_buffer
                or self.pending_decode_embeds is None
            )
        ):
            return self.decode_embeds_buffer[: input_ids.shape[0]]
        elif self.pending_decode_embeds is not None:
            return self.pending_decode_embeds[: input_ids.shape[0]]
        else:
            return input_embeds


class AmphionLiveQwen35ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3_5ForCausalLM):
    """SGLang Qwen3.5 hybrid backbone accepting projected prefill and decode embeddings."""

    hybrid_backbone: bool = True

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor | PPProxyTensors:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner contract."""
        self.validate_prefill(input_embeds_are_projected, omni_prefill_rids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            pp_proxy_tensors=pp_proxy_tensors,
        )


class AmphionLiveQwen3ForCausalLM(DecodeEmbeddingBufferMixin, Qwen3ForCausalLM):
    """SGLang Qwen3 full-attention backbone accepting projected prefill and decode embeddings."""

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput | torch.Tensor:
        """Run one SGLang step; extra prefill keywords satisfy SGLModelRunner's contract."""
        self.validate_prefill(input_embeds_are_projected, omni_prefill_rids)
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=self.select_input_embeddings(
                input_ids, forward_batch, input_embeds
            ),
            get_embedding=get_embedding,
            pp_proxy_tensors=pp_proxy_tensors,
        )


AmphionLiveBackboneModel = AmphionLiveQwen35ForCausalLM | AmphionLiveQwen3ForCausalLM


def register_amphionlive_models() -> None:
    """Register Qwen3.5 and Qwen3 AmphionLive Thinker wrappers in SGLang ModelRegistry."""
    ModelRegistry.models[AMPHIONLIVE_QWEN35_ARCH] = AmphionLiveQwen35ForCausalLM
    ModelRegistry.models[AMPHIONLIVE_QWEN3_ARCH] = AmphionLiveQwen3ForCausalLM


def extract_last_hidden_rows(
    logits_output: LogitsProcessorOutput,
    forward_batch: ForwardBatch,
    row_indices: list[int],
    batch_size: int,
) -> torch.Tensor:
    """Extract final token hidden states for selected requests without per-row host syncs."""
    raw_hidden = logits_output.hidden_states
    if raw_hidden is None:
        raise RuntimeError(
            "AmphionLive Thinker requires CaptureHiddenMode.LAST hidden states"
        )
    else:
        pass
    if int(raw_hidden.shape[0]) == batch_size and row_indices == list(
        range(batch_size)
    ):
        return raw_hidden
    else:
        pass
    index_tensor = torch.tensor(row_indices, dtype=torch.long, device=raw_hidden.device)
    if int(raw_hidden.shape[0]) == batch_size:
        return raw_hidden[index_tensor]
    elif (
        forward_batch.forward_mode.is_extend()
        and forward_batch.extend_seq_lens is not None
    ):
        last_indices = (
            torch.cumsum(
                forward_batch.extend_seq_lens.to(device=raw_hidden.device), dim=0
            )
            - 1
        )
        return raw_hidden[last_indices[index_tensor]]
    else:
        return raw_hidden[index_tensor]


@dataclass(kw_only=True)
class HeaderFusionGraph:
    graph: torch.cuda.CUDAGraph
    history: torch.Tensor
    text_embeds: torch.Tensor
    fused_rows: torch.Tensor
    projected_rows: torch.Tensor


class AmphionLiveThinkerRunner(ModelRunner):
    """SGLang ModelRunner executing fusion, yield readout, and burst state transitions."""

    header_graph: HeaderFusionGraph | None = None

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        spec: AmphionLiveSpec,
        heads: DuplexHeads,
        layout: SessionPromptLayout,
        tokenizer: PreTrainedTokenizerBase,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.spec: AmphionLiveSpec = spec
        self.heads: DuplexHeads = heads
        self.layout: SessionPromptLayout = layout
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.header_tail: list[int] = (
            list(layout.header_ids[1:]) if spec.header_frames in (0, 1) else []
        )
        self.decision_with_word: bool = spec.header_frames == 0
        self.header_last_token_id: int = layout.header_ids[-1]
        self.fusion_history_frames: int = max(0, spec.fusion_window_frames - 1)
        self.forward_start_seconds: float = 0.0
        self.last_prefill_input_embeds: torch.Tensor | None = None
        self.hybrid_single_token_graph_hits: int = 0
        self.hybrid_graph_misses: Counter[str] = Counter()

    def backbone_model(self) -> AmphionLiveBackboneModel:
        model = self.model
        assert isinstance(
            model, (AmphionLiveQwen35ForCausalLM, AmphionLiveQwen3ForCausalLM)
        )
        return model

    def embedding_layer(self) -> torch.nn.Embedding:
        return self.backbone_model().get_input_embeddings()

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> bool:
        return True

    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        return False

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.backbone_model().set_decode_input_embeds(None)
        units = [
            extract_unit_request_data(scheduler_request)
            for scheduler_request in requests
        ]
        prefill_start = time.perf_counter()
        for unit_data in units:
            if (
                unit_data.prefill_plan is not None
                and not unit_data.prefill_plan.is_materialized
            ):
                unit_data.build_to_prefill_ms = (
                    prefill_start - unit_data.unit_start_time
                ) * 1000.0
            else:
                pass
        materialize_prefill_fusion_batch(
            units,
            embed_layer=self.embedding_layer(),
            heads=self.heads,
            pad_token_id=self.spec.pad_token_id,
            fusion_history_frames=self.fusion_history_frames,
        )
        fusion_suffixes: list[torch.Tensor] = []
        for request_index, unit_data in enumerate(units):
            assert unit_data.session_state is not None
            cached_positions = int(forward_batch.extend_prefix_lens_cpu[request_index])
            uncached_positions = int(forward_batch.extend_seq_lens_cpu[request_index])
            fusion_suffixes.extend(
                slice_fusion_suffix(
                    unit_data.session_state, cached_positions, uncached_positions
                )
            )
        prefill_embeddings = (
            fusion_suffixes[0]
            if len(fusion_suffixes) == 1
            else torch.cat(fusion_suffixes, dim=0)
        )
        self.last_prefill_input_embeds = prefill_embeddings
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(
                input_embeds=prefill_embeddings,
                input_embeds_are_projected=True,
            ),
        )
        self.forward_start_seconds = time.perf_counter()

    def cleanup_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.last_prefill_input_embeds = None
        self.backbone_model().set_decode_input_embeds(None)

    def hybrid_graph_miss_reason(
        self,
        forward_batch: ForwardBatch | None,
    ) -> str | None:
        """Identify batches outside the single-token decode graph contract."""
        if forward_batch is None:
            return "missing_batch"
        elif forward_batch.forward_mode != ForwardMode.EXTEND:
            return "forward_mode"
        elif self.last_prefill_input_embeds is None:
            return "missing_embeddings"
        elif (
            forward_batch.extend_seq_lens_cpu is None
            or forward_batch.extend_prefix_lens_cpu is None
            or len(forward_batch.extend_seq_lens_cpu) != forward_batch.batch_size
            or len(forward_batch.extend_prefix_lens_cpu) != forward_batch.batch_size
        ):
            return "extension_metadata"
        elif not all(length == 1 for length in forward_batch.extend_seq_lens_cpu):
            return "multi_token"
        elif not all(prefix > 0 for prefix in forward_batch.extend_prefix_lens_cpu):
            return "uncached_prefix"
        elif self.last_prefill_input_embeds.shape[0] != forward_batch.batch_size:
            return "embedding_batch_size"
        elif (
            forward_batch.mamba_clear_indices is not None
            or forward_batch.mamba_cow_src_indices is not None
            or forward_batch.mamba_cow_dst_indices is not None
            or forward_batch.mamba_track_indices is not None
        ):
            return "mamba_mutations"
        else:
            model = self.backbone_model()
            if not isinstance(model, AmphionLiveQwen35ForCausalLM):
                return "backbone"
            elif (
                model.decode_embeds_buffer is None
                or forward_batch.batch_size > model.decode_embeds_buffer.shape[0]
            ):
                return "embedding_buffer"
            else:
                decode_runner = self.tp_worker.model_runner.decode_cuda_graph_runner
                if decode_runner is None:
                    return "missing_graph"
                elif forward_batch.batch_size > decode_runner.max_bs:
                    return "graph_batch_size"
                else:
                    return None

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        """Route 1-token hybrid EXTEND batches through the full DECODE CUDA graph."""
        if not self.spec.is_hybrid_backbone:
            return None
        elif (reason := self.hybrid_graph_miss_reason(forward_batch)) is not None:
            self.hybrid_graph_misses[reason] += 1
            return None
        else:
            assert forward_batch is not None
            assert self.last_prefill_input_embeds is not None
            decode_batch = replace(
                forward_batch,
                forward_mode=ForwardMode.DECODE,
                input_embeds=None,
                extend_num_tokens=None,
                extend_seq_lens=None,
                extend_prefix_lens=None,
                extend_start_loc=None,
                extend_prefix_lens_cpu=None,
                extend_seq_lens_cpu=None,
                extend_logprob_start_lens_cpu=None,
                mamba_prefill_track_mask_cpu=None,
                mamba_track_seqlens=None,
                mamba_track_seqlens_cpu=None,
            )
            model_runner = self.tp_worker.model_runner
            if not model_runner.decode_cuda_graph_runner.can_run_graph(decode_batch):
                self.hybrid_graph_misses["graph_predicate"] += 1
                return None
            else:
                pass
            self.backbone_model().set_decode_input_embeds(
                self.last_prefill_input_embeds
            )
            batch_result = self.tp_worker.forward_batch_generation(decode_batch)
            if batch_result.can_run_cuda_graph:
                self.hybrid_single_token_graph_hits += 1
            else:
                self.hybrid_graph_misses["runner_fallback"] += 1
            return batch_result

    @torch.inference_mode()
    def capture_header_fusion(self) -> None:
        token_embedding_layer = self.embedding_layer()
        device = token_embedding_layer.weight.device
        if not self.header_tail or not self.decision_with_word or device.type != "cuda":
            return
        else:
            pass
        fusion = self.heads.fusion
        text_embeddings = token_embedding_layer(
            torch.tensor(
                [[self.spec.im_start_token_id, *self.header_tail]], device=device
            )
        )
        history = torch.zeros(
            (1, self.fusion_history_frames, fusion.dim),
            device=device,
            dtype=torch.bfloat16,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            fusion.fuse_open_text(text_embeddings, history)
            with torch.cuda.graph(graph):
                fused_rows, projected_rows = fusion.fuse_open_text(
                    text_embeddings, history
                )
        self.header_graph = HeaderFusionGraph(
            graph=graph,
            history=history,
            text_embeds=text_embeddings,
            fused_rows=fused_rows,
            projected_rows=projected_rows,
        )

    @torch.inference_mode()
    def prepare_decode_rows(
        self, units: list[AmphionLiveUnitRequestData], *, header: bool
    ) -> None:
        token_embedding_layer = self.embedding_layer()
        device = token_embedding_layer.weight.device
        fusion = self.heads.fusion
        start = time.perf_counter()
        histories: list[torch.Tensor] = []
        for unit in units:
            state = unit.session_state
            assert state is not None
            history = state.fusion_history
            missing = self.fusion_history_frames - (
                0 if history is None else history.shape[1]
            )
            if history is None or missing:
                dtype = (
                    torch.bfloat16
                    if device.type == "cuda"
                    else token_embedding_layer.weight.dtype
                )
                padding = fusion.window_pad.to(dtype).expand(1, missing, -1)
                history = (
                    padding if history is None else torch.cat([padding, history], dim=1)
                )
            else:
                pass
            histories.append(history)
        captured = self.header_graph if header and len(units) == 1 else None
        if captured is not None:
            captured.history.copy_(histories[0])
            captured.graph.replay()
            fused_rows, projected_rows = captured.fused_rows, captured.projected_rows
        else:
            token_ids = [[unit.next_decode_input_token_id] for unit in units]
            if header:
                for row in token_ids:
                    row.extend(self.header_tail)
            else:
                pass
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                text_embeddings = token_embedding_layer(
                    torch.tensor(token_ids, device=device)
                )
                fused_rows, projected_rows = fusion.fuse_open_text(
                    text_embeddings, torch.cat(histories)
                )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        for index, unit in enumerate(units):
            state = unit.session_state
            assert state is not None
            append_fusion_history(
                state,
                projected_rows[index : index + 1].clone(),
                self.fusion_history_frames,
            )
            unit.header_embeds = fused_rows[index].to(
                token_embedding_layer.weight.dtype, copy=True
            )
            unit.fusion_window_ms += elapsed_ms

    def before_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        if is_lookahead:
            raise RuntimeError("AmphionLive Thinker does not support lookahead decode")
        else:
            pass
        units = [extract_unit_request_data(request) for request in requests]
        headers: list[AmphionLiveUnitRequestData] = []
        singles: list[AmphionLiveUnitRequestData] = []
        for unit in units:
            if unit.header_embeds is not None:
                continue
            elif (
                unit.phase == "header_burst"
                and unit.header_step_index == 0
                and self.decision_with_word
            ):
                headers.append(unit)
            else:
                singles.append(unit)
        for group, header in ((headers, True), (singles, False)):
            if group:
                self.prepare_decode_rows(group, header=header)
            else:
                pass
        rows: list[torch.Tensor] = []
        for unit in units:
            state = unit.session_state
            assert state is not None and unit.header_embeds is not None
            index = unit.header_step_index if unit.header_embeds.shape[0] > 1 else 0
            row = unit.header_embeds[index : index + 1]
            if index + 1 == unit.header_embeds.shape[0]:
                unit.header_embeds = None
            else:
                pass
            state.fusion_rows.append(row)
            state.position_count += 1
            rows.append(row)
        self.backbone_model().set_decode_input_embeds(
            rows[0] if len(rows) == 1 else torch.cat(rows)
        )
        self.forward_start_seconds = time.perf_counter()

    def finalize_frame_transition(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        final_token_id: int,
    ) -> None:
        """Apply multi-frame header fallback, yield stop, and next-frame token carry."""
        spec = self.spec
        if not self.header_tail:
            if final_token_id == spec.im_start_token_id:
                state.in_header = True
            elif state.in_header and final_token_id == self.header_last_token_id:
                state.in_header = False
                self.open_new_reply(unit_data, state, force_start=unit_data.force_start)
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.pending_barge_frames = state.collect_barge_frames(
                unit_data.frame_index, spec.user_frame_lag, state.active_reply
            )
            if state.active_reply is not None:
                state.yielded_reply_ids.add(state.active_reply.reply_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "yield"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                state.active_reply = None
                state.talker_speaking = False
                state.talker_speaking_reply_id = None
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.prev_token_id = spec.pad_token_id
        else:
            state.prev_token_id = final_token_id
        state.yield_consumed = unit_data.yield_fired
        state.frame_index += 1
        unit_data.final_frame_token_id = final_token_id
        unit_data.is_unit_done = True

    def open_new_reply(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        *,
        force_start: bool,
    ) -> ActiveReplyState:
        """Close any previous open reply and start a new ActiveReplyState."""
        if state.active_reply is not None and not state.active_reply.text_finished:
            unit_data.previous_reply_finished = True
            unit_data.previous_reply_id = state.active_reply.reply_id
            unit_data.previous_reply_done_reason = "next_reply"
            unit_data.previous_reply_text = decode_tokens_text(
                self.tokenizer, state.active_reply.token_ids
            )
        else:
            pass
        state.reply_counter += 1
        state.mark_answered()
        new_reply = ActiveReplyState(
            reply_id=state.reply_counter,
            start_frame=unit_data.frame_index,
        )
        state.active_reply = new_reply
        unit_data.reply_id = new_reply.reply_id
        unit_data.reply_started = True
        unit_data.reply_forced = force_start
        return new_reply

    def step_frame_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        sampled_token_id: int,
        yield_prob: float,
    ) -> int:
        spec = self.spec
        frame_index = unit_data.frame_index
        token_id = sampled_token_id
        force_start = token_id == spec.pad_token_id and state.should_force_reply(
            frame_index, spec.user_frame_lag
        )
        if force_start:
            token_id = spec.im_start_token_id
        else:
            pass
        unit_data.force_start = force_start
        unit_data.yield_prob = yield_prob

        if unit_data.yield_consumed:
            token_id = spec.pad_token_id
        else:
            pass

        if (
            state.active_reply is not None
            and state.active_reply.text_finished
            and not state.talker_speaking
        ):
            state.active_reply = None
        else:
            pass
        speaking = state.is_reply_speaking()
        if state.decode_preset.min_user_speech_frames > 0:
            user_run = state.user_speech_run(
                frame_index,
                spec.user_frame_lag,
                state.decode_preset.min_user_speech_frames,
            )
        else:
            user_run = 0
        yield_fired, yield_score = state.advance_yield_decision(
            yield_prob,
            speaking=speaking,
            consumed=unit_data.yield_consumed,
            user_run=user_run,
        )
        if (
            state.check_talked_over(
                frame_index,
                spec.user_frame_lag,
                speaking=speaking and not unit_data.yield_consumed,
            )
            and not yield_fired
        ):
            yield_fired = True
            yield_score = 1.0
        else:
            pass
        unit_data.yield_fired = yield_fired
        if yield_fired:
            unit_data.yield_prob = yield_score
        else:
            pass

        if (
            state.active_reply is not None
            and not state.active_reply.text_finished
            and token_id not in (spec.pad_token_id, spec.tool_open_token_id)
        ):
            if token_id == spec.im_end_token_id:
                state.active_reply.text_finished = True
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                if not state.talker_speaking:
                    state.active_reply = None
                else:
                    pass
            else:
                state.active_reply.speech_pending = False
                state.active_reply.token_ids.append(token_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_token_id = token_id
                delta, full_text = advance_reply_text(
                    self.tokenizer, state.active_reply
                )
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
        else:
            pass

        if (
            self.header_tail
            and token_id == spec.im_start_token_id
            and not unit_data.yield_consumed
        ):
            unit_data.phase = "header_burst"
            unit_data.header_step_index = 0
            unit_data.next_decode_input_token_id = spec.im_start_token_id
            return token_id
        elif token_id == spec.tool_open_token_id and not unit_data.yield_consumed:
            unit_data.start_tool_burst(spec.tool_open_token_id)
            return token_id
        else:
            self.finalize_frame_transition(unit_data, state, token_id)
            return token_id

    def step_header_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
    ) -> int:
        forced_token_id = self.header_tail[unit_data.header_step_index]
        unit_data.header_step_index += 1
        if unit_data.header_step_index < len(self.header_tail):
            unit_data.next_decode_input_token_id = forced_token_id
            return forced_token_id
        else:
            state.is_open = True
            state.in_header = True
            if self.decision_with_word:
                unit_data.phase = "decision_word"
                unit_data.next_decode_input_token_id = self.header_tail[-1]
                return forced_token_id
            else:
                self.finalize_frame_transition(unit_data, state, self.header_tail[-1])
                return forced_token_id

    def step_decision_word_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        first_token_id: int,
    ) -> int:
        spec = self.spec
        state.in_header = False
        is_tool_only = (
            first_token_id == spec.tool_open_token_id and spec.fused_call_after_reply
        )
        if is_tool_only:
            unit_data.start_tool_burst(first_token_id)
            return first_token_id
        else:
            reply = self.open_new_reply(
                unit_data, state, force_start=unit_data.force_start
            )
            if first_token_id == spec.im_end_token_id:
                reply.text_finished = True
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = ""
                state.active_reply = None
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id
            elif first_token_id == spec.tool_open_token_id:
                unit_data.start_tool_burst(first_token_id)
                return first_token_id
            else:
                reply.speech_pending = False
                reply.token_ids.append(first_token_id)
                unit_data.reply_token_id = first_token_id
                delta, full_text = advance_reply_text(self.tokenizer, reply)
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id

    def step_tool_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        next_token_id: int,
    ) -> int:
        spec = self.spec
        forbidden_ids = {
            spec.pad_token_id,
            spec.im_start_token_id,
            spec.im_end_token_id,
            spec.tool_open_token_id,
        }
        if next_token_id in forbidden_ids:
            unit_data.tool_call_error = (
                "Invalid generated tool call: unexpected control boundary"
            )
            self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
            return next_token_id
        else:
            unit_data.tool_call_tokens.append(next_token_id)
            if next_token_id == spec.tool_close_token_id:
                raw_text = decode_tokens_text(
                    self.tokenizer, unit_data.tool_call_tokens, keep_special=True
                )
                try:
                    parsed_call = checked_tool_call(
                        raw_text, delegate_mode=self.layout.delegate_mode
                    )
                except ValueError as validation_error:
                    unit_data.tool_call_error = str(validation_error)
                    self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                    return next_token_id
                else:
                    if (
                        parsed_call.name == "memory"
                        and self.layout.suppress_memory_calls
                    ):
                        pass
                    else:
                        unit_data.tool_calls.append(parsed_call)
                    should_close_tool_message = spec.fused_call_after_reply and (
                        state.active_reply is None
                        or bool(state.active_reply.token_ids)
                        or state.active_reply.text_finished
                    )
                    if should_close_tool_message:
                        unit_data.phase = "tool_close_tail"
                        unit_data.next_decode_input_token_id = spec.tool_close_token_id
                        return next_token_id
                    else:
                        self.finalize_frame_transition(
                            unit_data, state, spec.tool_close_token_id
                        )
                        return next_token_id
            elif len(unit_data.tool_call_tokens) >= state.max_tool_tokens:
                unit_data.tool_call_error = (
                    "Invalid generated tool call: "
                    f"exceeded {state.max_tool_tokens} tokens without closing"
                )
                self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                return next_token_id
            else:
                unit_data.next_decode_input_token_id = next_token_id
                return next_token_id

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        self.backbone_model().set_decode_input_embeds(None)
        backbone_ms = (time.perf_counter() - self.forward_start_seconds) * 1000.0
        logits_matrix = logits_output.next_token_logits
        batch_size = len(requests)
        units = [
            extract_unit_request_data(scheduler_request)
            for scheduler_request in requests
        ]
        frame_row_indices: list[int] = []
        burst_row_indices: list[int] = []
        for row_index, unit_data in enumerate(units):
            unit_data.sglang_backbone_ms += backbone_ms
            if unit_data.phase == "frame_step":
                frame_row_indices.append(row_index)
            else:
                burst_row_indices.append(row_index)

        sampled_token_ids: list[int] = [0] * batch_size
        if frame_row_indices:
            frame_units = [units[row_index] for row_index in frame_row_indices]
            pad_biases: list[float] = []
            has_pad_bias = False
            for unit_data in frame_units:
                state = unit_data.session_state
                assert state is not None
                bias_open = state.is_bias_open(
                    unit_data.frame_index, self.spec.user_frame_lag
                )
                if (
                    state.decode_preset.start_pad_bias != 0.0
                    and bias_open
                    and not state.is_open
                    and not state.in_header
                ):
                    pad_biases.append(state.decode_preset.start_pad_bias)
                    has_pad_bias = True
                else:
                    pad_biases.append(0.0)
            if len(frame_row_indices) == batch_size:
                frame_logits = logits_matrix
            else:
                frame_logits = logits_matrix[
                    torch.tensor(
                        frame_row_indices,
                        dtype=torch.long,
                        device=logits_matrix.device,
                    )
                ]
            if has_pad_bias:
                frame_logits = frame_logits.clone()
                bias_tensor = torch.tensor(
                    pad_biases, dtype=frame_logits.dtype, device="cpu"
                ).to(device=frame_logits.device, non_blocking=True)
                frame_logits[:, self.spec.pad_token_id] += bias_tensor
            else:
                pass
            frame_argmax_tensor = frame_logits.argmax(dim=-1)

            yield_start = time.perf_counter()
            frame_hiddens = extract_last_hidden_rows(
                logits_output, forward_batch, frame_row_indices, batch_size
            )
            device = frame_hiddens.device
            frame_encoders = torch.stack(
                [
                    unit_data.encoder_frame
                    for unit_data in frame_units
                    if unit_data.encoder_frame is not None
                ],
                dim=0,
            )
            assert int(frame_encoders.shape[0]) == len(frame_units)
            text_frames = [not unit_data.is_closed_slot for unit_data in frame_units]
            audio_histories: list[torch.Tensor | None] = []
            readouts: list[YieldReadoutMode] = []
            null_penalties: list[float] = []
            for unit_data in frame_units:
                state = unit_data.session_state
                assert state is not None
                audio_histories.append(state.yield_audio_history)
                readouts.append(state.decode_preset.yield_readout)
                null_penalties.append(state.yield_null_logit_penalty)
            with (
                torch.inference_mode(),
                torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ),
            ):
                batched_yield = self.heads.readout_yield_logits_batched(
                    frame_hiddens,
                    frame_encoders,
                    audio_histories=audio_histories,
                    text_frames=text_frames,
                    readouts=readouts,
                    null_logit_penalties=null_penalties,
                )
                yield_probability_tensor = batched_yield.selected_logits.sigmoid()
            frame_argmax_ids: list[int] = frame_argmax_tensor.tolist()
            yield_probabilities: list[float] = yield_probability_tensor.tolist()
            batch_yield_ms = (time.perf_counter() - yield_start) * 1000.0
            for frame_position, row_index in enumerate(frame_row_indices):
                unit_data = units[row_index]
                state = unit_data.session_state
                assert state is not None
                unit_data.yield_head_ms += batch_yield_ms
                state.yield_audio_history = batched_yield.audio_histories[
                    frame_position
                ]
                sampled_token_ids[row_index] = self.step_frame_phase(
                    unit_data,
                    state,
                    frame_argmax_ids[frame_position],
                    yield_probabilities[frame_position],
                )
        else:
            pass

        sampled_rows = [
            i
            for i in burst_row_indices
            if units[i].phase in ("decision_word", "tool_burst")
        ]
        if sampled_rows:
            burst_logits = logits_matrix[sampled_rows]
            decision_rows = [
                i
                for i, row in enumerate(sampled_rows)
                if units[row].phase == "decision_word"
            ]
            burst_logits[decision_rows, self.spec.pad_token_id] = float("-inf")
            burst_tokens = dict(
                zip(sampled_rows, burst_logits.argmax(dim=-1).tolist(), strict=True)
            )
        else:
            burst_tokens = {}
        for row_index in burst_row_indices:
            unit_data = units[row_index]
            state = unit_data.session_state
            assert state is not None
            if unit_data.phase == "system_prefix":
                next_token = unit_data.next_decode_input_token_id
            elif unit_data.phase == "header_burst":
                next_token = self.step_header_burst_phase(unit_data, state)
            elif unit_data.phase == "decision_word":
                next_token = self.step_decision_word_phase(
                    unit_data, state, burst_tokens[row_index]
                )
            elif unit_data.phase == "tool_burst":
                next_token = self.step_tool_burst_phase(
                    unit_data, state, burst_tokens[row_index]
                )
            else:
                state.is_open = False
                self.finalize_frame_transition(
                    unit_data, state, self.spec.im_end_token_id
                )
                next_token = self.spec.im_end_token_id
            sampled_token_ids[row_index] = next_token
        sampled_ids = torch.tensor(sampled_token_ids, dtype=torch.long, device="cpu")
        sample_end = time.perf_counter()
        for unit_data in units:
            unit_data.last_sample_time = sample_end
        return sampled_ids

    def post_process_outputs(
        self,
        result: GenerationBatchResult,
        scheduler_output: SchedulerOutput,
        outputs: dict[str, RequestOutput],
    ) -> None:
        for scheduler_request in scheduler_output.requests:
            unit_data = extract_unit_request_data(scheduler_request)
            if unit_data.is_unit_done and unit_data.req is not None:
                unit_data.req.sampling_params.max_new_tokens = (
                    len(unit_data.req.output_ids) + 1
                )
            else:
                pass
