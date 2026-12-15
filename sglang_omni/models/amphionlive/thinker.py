# SPDX-License-Identifier: Apache-2.0
"""AmphionLive SGLang backbones and phase execution."""

from __future__ import annotations

import time
from collections import Counter

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.amphionlive.fusion import DuplexHeads
from sglang_omni.models.amphionlive.prefill_fusion import extract_unit_request_data
from sglang_omni.models.amphionlive.prompt_layout import SessionPromptLayout
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec, YieldReadoutMode
from sglang_omni.models.amphionlive.thinker_backbone import (
    AmphionLiveBackboneModel,
    AmphionLiveQwen3ForCausalLM,
    AmphionLiveQwen35ForCausalLM,
)
from sglang_omni.models.amphionlive.thinker_inputs import (
    HeaderFusionGraph,
    ThinkerInputsMixin,
)
from sglang_omni.models.amphionlive.thinker_phases import ThinkerPhasesMixin
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)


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


class AmphionLiveThinkerRunner(ThinkerInputsMixin, ThinkerPhasesMixin, ModelRunner):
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
