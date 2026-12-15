# SPDX-License-Identifier: Apache-2.0
"""Thinker prefill and decode inputs for eager and graph execution."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.prefill_fusion import (
    AmphionLiveUnitRequestData,
    append_fusion_history,
    extract_unit_request_data,
    materialize_prefill_fusion_batch,
    slice_fusion_suffix,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_backbone import AmphionLiveQwen35ForCausalLM
from sglang_omni.scheduling.types import SchedulerRequest


@dataclass(kw_only=True)
class HeaderFusionGraph:
    graph: torch.cuda.CUDAGraph
    history: torch.Tensor
    text_embeds: torch.Tensor
    fused_rows: torch.Tensor
    projected_rows: torch.Tensor


class ThinkerInputsMixin:
    """Prepare fused inputs and replay captured graphs."""

    decision_with_word: bool
    forward_start_seconds: float
    fusion_history_frames: int
    header_graph: HeaderFusionGraph | None
    header_tail: list[int]
    heads: DuplexHeads
    hybrid_graph_misses: Counter[str]
    hybrid_single_token_graph_hits: int
    last_prefill_input_embeds: torch.Tensor | None
    spec: AmphionLiveSpec
    tp_worker: ModelWorker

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
