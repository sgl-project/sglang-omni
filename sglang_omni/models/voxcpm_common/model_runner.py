# SPDX-License-Identifier: Apache-2.0
"""SGLang-native recurrent runner for VoxCPM continuous acoustic latents."""

from __future__ import annotations

import logging
import os
import secrets
import threading
from dataclasses import dataclass, field
from queue import Queue

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest
from sglang_omni.utils.audio_payload import audio_waveform_payload

logger = logging.getLogger(__name__)

AUDIO_RING_SLOT_COUNT = 4


@dataclass(kw_only=True)
class PendingRequestEmit:
    request_id: str
    request_data: VoxCPMSGLangRequestData
    step_count: int
    is_streaming: bool


@dataclass(kw_only=True)
class PendingAudioBatch:
    ring_slot_index: int
    request_count: int
    vae_done_event: torch.Event
    request_entries: list[PendingRequestEmit]
    sample_rate: int


@dataclass
class RequestRuntime:
    row: int
    pending_vae_latents: list[torch.Tensor] = field(default_factory=list)
    decoder_initialized: bool = False
    launched_steps: int = 0
    request_data: VoxCPMSGLangRequestData | None = None


class VoxCPMModelRunner(ModelRunner):
    """Runs batched CFM samples and configurable incremental VAE decode groups."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.request_states: dict[str, RequestRuntime] = {}
        self.stream_outbox: Queue[OutgoingMessage] | None = None
        self.collect_device_staging: torch.Tensor | None = None
        self.latent_collect_staging: torch.Tensor | None = None
        self.vae_decode_patch_count = max(
            1, int(os.getenv("SGLANG_VOXCPM_VAE_DECODE_EVERY", "1"))
        )
        self.vae = self.model.model.vae
        self.streaming_decoder = self.model.model.vae_streaming_decoder
        if self.vae is None or self.streaming_decoder is None:
            raise RuntimeError("VoxCPM runner requires an attached streaming AudioVAE")
        else:
            pass
        capacity = int(self.model.model.state_pool.capacity)
        device = self.model.model.state_pool.feedback.device
        use_pin_memory = device.type == "cuda"
        self.rows_host = torch.empty(
            capacity, dtype=torch.long, pin_memory=use_pin_memory
        )
        self.rows_device = torch.empty(capacity, dtype=torch.long, device=device)
        audio_sample_count = int(self.model.model.patch_size) * int(
            self.vae.decoder_chunk_size
        )
        self.ring_slot_index = 0
        self.ring_audio_host = [
            torch.empty(
                (capacity, audio_sample_count),
                dtype=torch.int16,
                pin_memory=use_pin_memory,
            )
            for _ in range(AUDIO_RING_SLOT_COUNT)
        ]
        pool = self.model.model.state_pool
        num_rows, patch_size, feat_dim = pool.latents.shape
        self.ring_latents_bct_host = [
            torch.empty(
                (num_rows, feat_dim, patch_size),
                dtype=pool.latents.dtype,
                device="cpu",
                pin_memory=use_pin_memory,
            )
            for _ in range(AUDIO_RING_SLOT_COUNT)
        ]
        self.ring_latents_host = [
            buf.transpose(1, 2) for buf in self.ring_latents_bct_host
        ]
        self.ring_flags_host = [
            torch.empty((capacity, 2), dtype=torch.bool, pin_memory=use_pin_memory)
            for _ in range(AUDIO_RING_SLOT_COUNT)
        ]
        self.ring_stopped_host = [buf[:, 0] for buf in self.ring_flags_host]
        self.ring_reached_limit_host = [buf[:, 1] for buf in self.ring_flags_host]
        # Flat 1D contiguous pinned staging buffers keep HtoD coalesced as
        # pure Pinned->Device DMAs; double-buffering host slots avoids
        # overwriting in-flight async copies on back-to-back prefills.
        self.cfg_capacity = capacity
        self.cfg_slot_index = 0
        self.cfg_float_host = [
            torch.empty(
                2 * capacity, dtype=pool.temperature.dtype, pin_memory=use_pin_memory
            )
            for _ in range(2)
        ]
        self.cfg_float_dev = torch.empty(
            2 * capacity, dtype=pool.temperature.dtype, device=device
        )
        self.cfg_long_host = [
            torch.empty(6 * capacity, dtype=torch.long, pin_memory=use_pin_memory)
            for _ in range(2)
        ]
        self.cfg_long_dev = torch.empty(6 * capacity, dtype=torch.long, device=device)
        self.cfg_h2d_events: list[torch.Event] | None = (
            [torch.get_device_module(device).Event() for _ in range(2)]
            if device.type != "cpu"
            else None
        )
        self.ring_host_free = [threading.Event() for _ in range(AUDIO_RING_SLOT_COUNT)]
        for host_free_event in self.ring_host_free:
            host_free_event.set()
        if device.type != "cpu":
            device_module = torch.get_device_module(device)
            self.ring_vae_done: list[torch.Event] = [
                device_module.Event() for _ in range(AUDIO_RING_SLOT_COUNT)
            ]
            self.diff_done_event: torch.Event | None = device_module.Event()
            self.vae_inputs_copied_event: torch.Event | None = device_module.Event()
        else:
            self.ring_vae_done = []
            self.diff_done_event = None
            self.vae_inputs_copied_event = None
        self.has_pending_vae_step = False
        self.emit_queue: Queue[PendingAudioBatch | threading.Event] = Queue()
        self.emit_thread = threading.Thread(
            target=self.emit_audio_loop, name="voxcpm-audio-emitter", daemon=True
        )
        self.emit_thread.start()

    def set_stream_outbox(
        self,
        outbox: Queue[OutgoingMessage],
        request_admission_lock: threading.RLock,
        aborted_request_ids: set[str],
    ) -> None:
        self.request_admission_lock = request_admission_lock
        self.aborted_request_ids = aborted_request_ids
        self.stream_outbox = outbox

    def reset_request(self, request_id: str) -> None:
        runtime = self.request_states.pop(request_id, None)
        if self.streaming_decoder is not None:
            self.streaming_decoder.release(request_id)
        else:
            pass
        self.model.reset_request(request_id)
        del runtime

    def emit_audio_loop(self) -> None:
        while True:
            queued_item = self.emit_queue.get()
            if isinstance(queued_item, threading.Event):
                queued_item.set()
                continue
            else:
                pass
            try:
                queued_item.vae_done_event.synchronize()
                slot_index = queued_item.ring_slot_index
                count = queued_item.request_count
                audio_matrix = self.ring_audio_host[slot_index][:count].numpy()
                flags_rows = self.ring_flags_host[slot_index][:count].tolist()
                stopped_flags = [row[0] for row in flags_rows]
                limit_flags = [row[1] for row in flags_rows]
                for index, entry in enumerate(queued_item.request_entries):
                    if entry.request_data.audio_error is not None:
                        continue
                    else:
                        pass
                    entry.request_data.generated_latents.append(
                        self.ring_latents_host[slot_index][index].clone()
                    )
                    pcm_bytes = audio_matrix[index].tobytes()
                    entry.request_data.step_count_done = entry.step_count
                    if stopped_flags[index]:
                        entry.request_data.stop_step = entry.step_count - 1
                        entry.request_data.finish_kind = "stop"
                    elif limit_flags[index]:
                        entry.request_data.finish_kind = "length"
                    else:
                        pass
                    entry.request_data.generated_pcm16.append(pcm_bytes)
                    if entry.is_streaming:
                        try:
                            self.emit_pcm16(
                                entry.request_id, pcm_bytes, queued_item.sample_rate
                            )
                        except Exception as error:
                            entry.request_data.audio_error = (
                                f"VoxCPM audio publication failed: {error}"
                            )
                            logger.exception(
                                f"Audio publication failed for {entry.request_id}"
                            )
                    else:
                        pass
            except Exception as error:
                for entry in queued_item.request_entries:
                    entry.request_data.audio_error = (
                        f"VoxCPM audio batch failed: {error}"
                    )
                logger.exception("VoxCPM background audio emitter failed")
            finally:
                self.ring_host_free[queued_item.ring_slot_index].set()

    def flush_audio_queue(self) -> None:
        barrier = threading.Event()
        self.emit_queue.put(barrier)
        barrier.wait()

    def on_request_retracted(self, request_id: str) -> None:
        self.flush_audio_queue()
        runtime = self.request_states.get(request_id)
        if (
            runtime is not None
            and runtime.request_data is not None
            and runtime.request_data.generated_pcm16
        ):
            graphs = self.model.model.audio_vae_graphs
            with graphs.device_module.stream(graphs.stream):
                runtime.request_data.decoder_history = [
                    table[runtime.row].to(device="cpu", copy=True)
                    for table in graphs.arena.layer_tables
                ]
        else:
            pass
        self.reset_request(request_id)

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch, schedule_batch
        rows: list[int] = []
        temperatures: list[float] = []
        cfg_values: list[float] = []
        min_lengths: list[int] = []
        max_new_tokens: list[int] = []
        continue_token_ids: list[int] = []
        stop_token_ids: list[int] = []
        initial_steps: list[int] = []
        for sched_req in requests:
            if sched_req.request_id not in self.request_states:
                row = int(self.model.acquire_row(sched_req.request_id))
                self.request_states[sched_req.request_id] = RequestRuntime(
                    row=row,
                    request_data=sched_req.data,
                    launched_steps=sched_req.data.step_count_done,
                )
                if sched_req.data.decoder_history:
                    graphs = self.model.model.audio_vae_graphs
                    with graphs.device_module.stream(graphs.stream):
                        for table, history in zip(
                            graphs.arena.layer_tables,
                            sched_req.data.decoder_history,
                            strict=True,
                        ):
                            table[row].copy_(history)
                    sched_req.data.decoder_history.clear()
                else:
                    pass
            else:
                pass
            row = self.request_states[sched_req.request_id].row
            sched_req.data.row_id = row
            values = sched_req.data.state.generation_kwargs
            rows.append(row)
            temperatures.append(float(values["temperature"]))
            cfg_values.append(float(values["cfg_value"]))
            min_lengths.append(
                min(int(values["min_len"]), int(values["max_new_tokens"]))
            )
            max_new_tokens.append(int(values["max_new_tokens"]))
            continue_token_ids.append(int(sched_req.data.continue_token_id))
            stop_token_ids.append(int(sched_req.data.stop_token_id))
            initial_steps.append(
                max(
                    int(sched_req.data.generation_steps),
                    int(self.request_states[sched_req.request_id].launched_steps),
                )
            )
        if rows:
            pool = self.model.model.state_pool
            count = len(rows)
            if (
                count <= self.cfg_capacity
                and pool.feedback.device == self.cfg_float_dev.device
                and pool.temperature.dtype == self.cfg_float_dev.dtype
                and pool.cfg_value.dtype == self.cfg_float_dev.dtype
            ):
                cfg_slot = self.cfg_slot_index
                self.cfg_slot_index = cfg_slot ^ 1
                if self.cfg_h2d_events is not None:
                    self.cfg_h2d_events[cfg_slot].synchronize()
                else:
                    pass
                float_host = self.cfg_float_host[cfg_slot]
                long_host = self.cfg_long_host[cfg_slot]
                for i in range(count):
                    float_host[i] = temperatures[i]
                    float_host[count + i] = cfg_values[i]
                    long_host[i] = rows[i]
                    long_host[count + i] = min_lengths[i]
                    long_host[2 * count + i] = max_new_tokens[i]
                    long_host[3 * count + i] = continue_token_ids[i]
                    long_host[4 * count + i] = stop_token_ids[i]
                    long_host[5 * count + i] = initial_steps[i]
                nb = pool.feedback.device.type == "cuda"
                self.cfg_float_dev[: 2 * count].copy_(
                    float_host[: 2 * count], non_blocking=nb
                )
                self.cfg_long_dev[: 6 * count].copy_(
                    long_host[: 6 * count], non_blocking=nb
                )
                if self.cfg_h2d_events is not None:
                    self.cfg_h2d_events[cfg_slot].record()
                else:
                    pass
                pool.configure(
                    self.cfg_long_dev[:count],
                    temperature=self.cfg_float_dev[:count],
                    cfg_value=self.cfg_float_dev[count : 2 * count],
                    min_lengths=self.cfg_long_dev[count : 2 * count],
                    max_new_tokens=self.cfg_long_dev[2 * count : 3 * count],
                    continue_token_ids=self.cfg_long_dev[3 * count : 4 * count],
                    stop_token_ids=self.cfg_long_dev[4 * count : 5 * count],
                    steps=self.cfg_long_dev[5 * count : 6 * count],
                )
            else:
                device = pool.feedback.device
                pool.configure(
                    rows,
                    temperature=torch.tensor(
                        temperatures, device=device, dtype=pool.temperature.dtype
                    ),
                    cfg_value=torch.tensor(
                        cfg_values, device=device, dtype=pool.cfg_value.dtype
                    ),
                    min_lengths=torch.tensor(
                        min_lengths, device=device, dtype=pool.min_lengths.dtype
                    ),
                    max_new_tokens=torch.tensor(
                        max_new_tokens, device=device, dtype=pool.max_new_tokens.dtype
                    ),
                    continue_token_ids=torch.tensor(
                        continue_token_ids,
                        device=device,
                        dtype=pool.continue_token_ids.dtype,
                    ),
                    stop_token_ids=torch.tensor(
                        stop_token_ids, device=device, dtype=pool.stop_token_ids.dtype
                    ),
                    steps=torch.tensor(
                        initial_steps, device=device, dtype=pool.steps.dtype
                    ),
                )
        else:
            pass

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult:
        del schedule_batch
        embeddings: list[torch.Tensor] = []
        features: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        embedding = self.model.get_input_embeddings()
        weight = next(embedding.parameters())

        for sched_req in requests:
            data = sched_req.data
            req = data.req
            prefix = int(req.prefix_len)
            extend = int(req.extend_len)
            stop = prefix + extend

            prompt_length = data.input_ids.shape[0]
            if stop > prompt_length + len(data.generated_latents):
                raise RuntimeError(
                    f"VoxCPM re-prefill range exceeds request history for {sched_req.request_id}"
                )
            else:
                pass
            ids = data.input_ids[prefix:stop]
            audio_features = data.feat[prefix:stop]
            audio_mask = data.feat_mask[prefix:stop]
            if extend > 0 and stop > prompt_length:
                patches = data.generated_latents[
                    max(0, prefix - prompt_length) : stop - prompt_length
                ]
                generated_ids = ids.new_full(
                    (len(patches),), int(data.continue_token_id)
                )
                ids = torch.cat((ids, generated_ids))
                audio_features = torch.cat(
                    (audio_features, torch.stack(patches).to(audio_features))
                )
                audio_mask = torch.cat((audio_mask, audio_mask.new_ones(len(patches))))
            else:
                pass
            embeddings.append(embedding(ids.to(weight.device)).to(dtype=weight.dtype))
            features.append(audio_features.to(weight.device, weight.dtype))
            masks.append(audio_mask.to(weight.device))

        input_embeds = torch.cat(embeddings, 0)
        feat = torch.cat(features, 0)
        feat_mask = torch.cat(masks, 0)
        row_ids = torch.tensor(
            [self.request_states[req.request_id].row for req in requests],
            dtype=torch.long,
            device=forward_batch.input_ids.device,
        )
        return self.forward_generation(
            forward_batch,
            input_embeds=input_embeds,
            feat=feat,
            feat_mask=feat_mask,
            row_ids=row_ids,
        )

    def forward_generation(
        self,
        forward_batch: ForwardBatch,
        *,
        input_embeds: torch.Tensor,
        feat: torch.Tensor,
        feat_mask: torch.Tensor,
        row_ids: torch.Tensor,
    ) -> GenerationBatchResult:
        backend = self.tp_worker.model_runner.attn_backend
        backend.init_forward_metadata(forward_batch)
        positions = (
            forward_batch.mrope_positions
            if forward_batch.mrope_positions is not None
            else forward_batch.positions
        )
        with forward_context(
            ForwardContext(attn_backend=backend), forward_batch=forward_batch
        ):
            output = self.model(
                input_ids=forward_batch.input_ids,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
                feat=feat,
                feat_mask=feat_mask,
                row_ids=row_ids,
            )
        return GenerationBatchResult(logits_output=output, can_run_cuda_graph=False)

    def before_decode(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        del schedule_batch, is_lookahead
        request_count = len(requests)
        for index, req in enumerate(requests):
            self.rows_host[index] = self.request_states[req.request_id].row
        rows = self.rows_device[:request_count]
        rows.copy_(self.rows_host[:request_count], non_blocking=True)
        forward_batch.input_ids[:request_count].copy_(rows)
        forward_batch.input_ids = forward_batch.input_ids[:request_count]
        forward_batch.voxcpm_rows = rows

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if bool(getattr(schedule_batch, "is_prefill_only", False)):
            return
        else:
            pass
        self.collect_step(result, forward_batch, schedule_batch, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_step(result, forward_batch, schedule_batch, requests)

    def finalize_skip_rids(self, scheduler_output: SchedulerOutput) -> set[str]:
        batch = getattr(scheduler_output, "batch_data", None)
        if bool(getattr(batch, "is_prefill_only", False)):
            return {req.request_id for req in scheduler_output.requests}
        else:
            pass
        return set()

    def can_use_async_graphs(self, requests: list[SchedulerRequest]) -> bool:
        core_model = self.model.model
        diff_graphs = core_model.diffusion_step_graphs
        vae_graphs = core_model.audio_vae_graphs
        if (
            not diff_graphs
            or vae_graphs is None
            or self.vae_decode_patch_count > 1
            or len(requests) > max(diff_graphs)
        ):
            return False
        else:
            pass
        return not any(request.data.decode_whole_utterance for request in requests)

    def collect_step_async(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        core_model = self.model.model
        diff_graphs = core_model.diffusion_step_graphs
        vae_graphs = core_model.audio_vae_graphs
        assert (
            vae_graphs is not None
            and self.diff_done_event is not None
            and self.vae_inputs_copied_event is not None
        )
        request_count = len(requests)
        hidden = result.logits_output.hidden_states
        if hidden.ndim == 3:
            hidden = hidden[:, -1]
        else:
            pass
        hidden = hidden[:request_count]
        rows_gpu = getattr(forward_batch, "voxcpm_rows", None)
        if rows_gpu is None or rows_gpu.numel() != request_count:
            for index, sched_req in enumerate(requests):
                self.rows_host[index] = self.request_states[sched_req.request_id].row
            rows_gpu = self.rows_device[:request_count]
            rows_gpu.copy_(self.rows_host[:request_count], non_blocking=True)
        else:
            pass

        bucket = min(size for size in diff_graphs if size >= request_count)
        diff_entry = diff_graphs[bucket]
        vae_entry = vae_graphs.entry_for(request_count)
        padding_row = int(core_model.state_pool.padding_row)
        device = hidden.device
        device_module = torch.get_device_module(device)
        main_stream = device_module.current_stream(device)
        if self.has_pending_vae_step:
            main_stream.wait_event(self.vae_inputs_copied_event)
        else:
            pass

        diff_entry.hidden_states[:request_count].copy_(hidden)
        diff_entry.rows[:request_count].copy_(rows_gpu)
        if request_count < bucket:
            diff_entry.hidden_states[request_count:].zero_()
            diff_entry.rows[request_count:].fill_(padding_row)
        else:
            pass

        default_steps = core_model.feat_decoder.inference_timesteps
        use_diffusion_graph = True
        request_entries: list[PendingRequestEmit] = []
        for sched_req in requests:
            values = sched_req.data.state.generation_kwargs
            runtime = self.request_states[sched_req.request_id]
            step_count = (
                max(int(runtime.launched_steps), int(sched_req.data.generation_steps))
                + 1
            )
            runtime.launched_steps = step_count
            if values["inference_timesteps"] != default_steps:
                use_diffusion_graph = False
            else:
                pass
            request_entries.append(
                PendingRequestEmit(
                    request_id=sched_req.request_id,
                    request_data=sched_req.data,
                    step_count=step_count,
                    is_streaming=bool(sched_req.data.is_streaming),
                )
            )

        self.fill_noise(diff_entry.z_noise, requests)
        if use_diffusion_graph:
            diff_entry.graph.replay()
        else:
            # note (koppx): Mixed solver steps must keep the same VAE history and PCM queue across batches.
            pool = core_model.state_pool
            generated = self.generate_grouped(
                hidden=hidden,
                rows=rows_gpu,
                temperatures=pool.temperature.index_select(0, rows_gpu),
                cfg_values=pool.cfg_value.index_select(0, rows_gpu),
                noise=diff_entry.z_noise[:request_count],
                requests=requests,
            )
            diff_entry.latents_bct[:request_count].copy_(
                generated["latents"].transpose(1, 2)
            )
            next_tokens, stopped, reached_limit = pool.stop_decisions(
                rows_gpu, generated["stop_flag"]
            )
            diff_entry.next_token_ids[:request_count].copy_(next_tokens)
            diff_entry.stopped[:request_count].copy_(stopped)
            diff_entry.reached_limit[:request_count].copy_(reached_limit)
        self.diff_done_event.record(main_stream)
        next_token_ids = diff_entry.next_token_ids[:request_count]
        self.stage_token_ids(result, next_token_ids)

        slot_index = self.ring_slot_index
        self.ring_slot_index = (slot_index + 1) % AUDIO_RING_SLOT_COUNT
        self.ring_host_free[slot_index].wait()
        self.ring_host_free[slot_index].clear()
        vae_done_event = self.ring_vae_done[slot_index]

        with device_module.stream(vae_graphs.stream):
            vae_graphs.stream.wait_event(self.diff_done_event)
            vae_entry.latents_bct.copy_(diff_entry.latents_bct)
            vae_entry.slot_indices.copy_(diff_entry.rows)
            self.ring_latents_bct_host[slot_index][:request_count].copy_(
                diff_entry.latents_bct[:request_count],
                non_blocking=True,
            )
            if diff_entry.flags is not None:
                self.ring_flags_host[slot_index][:request_count].copy_(
                    diff_entry.flags[:request_count], non_blocking=True
                )
            else:
                self.ring_stopped_host[slot_index][:request_count].copy_(
                    diff_entry.stopped[:request_count], non_blocking=True
                )
                self.ring_reached_limit_host[slot_index][:request_count].copy_(
                    diff_entry.reached_limit[:request_count], non_blocking=True
                )
            self.vae_inputs_copied_event.record(vae_graphs.stream)
            vae_entry.graph.replay()
            self.ring_audio_host[slot_index][:request_count].copy_(
                vae_entry.pcm16_samples[:request_count], non_blocking=True
            )
            vae_done_event.record(vae_graphs.stream)
        self.has_pending_vae_step = True

        self.emit_queue.put(
            PendingAudioBatch(
                ring_slot_index=slot_index,
                request_count=request_count,
                vae_done_event=vae_done_event,
                request_entries=request_entries,
                sample_rate=int(self.vae.out_sample_rate),
            )
        )
        result.next_token_ids = next_token_ids
        schedule_batch.output_ids = next_token_ids

    def emit_pcm16(self, request_id: str, pcm_bytes: bytes, sample_rate: int) -> None:
        if self.stream_outbox is None:
            return
        else:
            pass
        message = OutgoingMessage(
            request_id=request_id,
            type="stream",
            target=None,
            data={
                "audio_data": pcm_bytes,
                "sample_rate": sample_rate,
                "modality": "audio",
            },
            metadata={"modality": "audio"},
        )
        with self.request_admission_lock:
            if request_id in self.aborted_request_ids:
                return
            else:
                self.stream_outbox.put_nowait(message)

    def collect_step(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        if not requests:
            return
        else:
            pass
        if self.can_use_async_graphs(requests):
            self.collect_step_async(result, forward_batch, schedule_batch, requests)
            return
        else:
            pass
        generated, step_counts = self.generate_step(
            result,
            requests,
            rows=getattr(forward_batch, "voxcpm_rows", None),
        )
        self.decode_and_collect(
            latents=generated["latents"],
            stop_flags=generated["stop_flag"],
            step_counts=step_counts,
            requests=requests,
        )
        schedule_batch.output_ids = result.next_token_ids

    def fill_noise(self, noise: torch.Tensor, requests: list[SchedulerRequest]) -> None:
        for index, request in enumerate(requests):
            values = request.data.state.generation_kwargs
            if request.data.noise_generator is None:
                if values.get("seed") is None:
                    values["seed"] = secrets.randbits(32)
                else:
                    pass
                request.data.noise_generator = torch.Generator(device=noise.device)
                request.data.noise_generator.manual_seed(int(values["seed"]))
            else:
                pass
            noise[index].normal_(generator=request.data.noise_generator)

    def generate_step(
        self,
        result: GenerationBatchResult,
        requests: list[SchedulerRequest],
        *,
        rows: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        hidden = result.logits_output.hidden_states
        if hidden.ndim == 3:
            hidden = hidden[:, -1]
        else:
            pass
        hidden = hidden[: len(requests)]
        device, dtype = hidden.device, hidden.dtype
        if rows is None:
            rows = torch.tensor(
                [self.request_states[req.request_id].row for req in requests],
                dtype=torch.long,
                device=device,
            )
        else:
            pass
        pool = self.model.model.state_pool
        temperatures = pool.temperature.index_select(0, rows)
        cfg_values = pool.cfg_value.index_select(0, rows)
        noise = torch.empty(
            len(requests),
            int(self.model.model.feat_dim),
            int(self.model.model.patch_size),
            dtype=dtype,
            device=device,
        )
        step_counts = []
        for sched_req in requests:
            runtime = self.request_states[sched_req.request_id]
            step_count = (
                max(int(runtime.launched_steps), int(sched_req.data.generation_steps))
                + 1
            )
            runtime.launched_steps = step_count
            step_counts.append(step_count)
        self.fill_noise(noise, requests)
        generated = self.generate_grouped(
            hidden=hidden,
            rows=rows,
            temperatures=temperatures,
            cfg_values=cfg_values,
            noise=noise,
            requests=requests,
        )
        raw_stop = generated["stop_flag"].bool()
        # Compare in Python because a requested minimum can exceed int64 even after the budget is capped.
        can_stop = torch.tensor(
            [
                step_count - 1 > int(request.data.state.generation_kwargs["min_len"])
                for request, step_count in zip(requests, step_counts)
            ],
            device=device,
            dtype=torch.bool,
        )
        reached_limit = torch.tensor(
            [
                step_count
                >= int(request.data.state.generation_kwargs["max_new_tokens"])
                for request, step_count in zip(requests, step_counts)
            ],
            device=device,
            dtype=torch.bool,
        )
        finished = (raw_stop & can_stop) | reached_limit
        finished |= rows == int(pool.padding_row)
        stop_ids = torch.tensor(
            [int(req.data.stop_token_id) for req in requests],
            device=device,
            dtype=torch.long,
        )
        continue_ids = torch.tensor(
            [int(req.data.continue_token_id) for req in requests],
            device=device,
            dtype=torch.long,
        )
        result.next_token_ids = torch.where(finished, stop_ids, continue_ids)
        return generated, step_counts

    def decode_and_collect(
        self,
        *,
        latents: torch.Tensor,
        stop_flags: torch.Tensor,
        step_counts: list[int],
        requests: list[SchedulerRequest],
    ) -> None:
        if not requests:
            return
        else:
            pass
        if self.vae_decode_patch_count > 1 or any(
            request.data.decode_whole_utterance for request in requests
        ):
            self.decode_and_collect_buffered(
                latents=latents,
                stop_flags=stop_flags,
                step_counts=step_counts,
                requests=requests,
            )
            return
        else:
            pass
        staging, latent_shape, audio_width = self.decode_pack_gpu(
            latents=latents,
            stop_flags=stop_flags,
            requests=requests,
        )
        packed_cpu = staging.to("cpu", copy=True).contiguous()
        self.collect_host(
            packed_cpu=packed_cpu,
            latent_shape=latent_shape,
            audio_width=audio_width,
            step_counts=step_counts,
            requests=requests,
        )

    def decode_and_collect_buffered(
        self,
        *,
        latents: torch.Tensor,
        stop_flags: torch.Tensor,
        step_counts: list[int],
        requests: list[SchedulerRequest],
    ) -> None:
        device = latents.device
        latent_shape = (int(latents.shape[1]), int(latents.shape[2]))
        latent_width = latent_shape[0] * latent_shape[1]
        capacity = int(self.model.model.state_pool.capacity)
        staging = self.latent_collect_staging
        if (
            staging is None
            or staging.device != device
            or staging.shape != (capacity, latent_width + 1)
        ):
            staging = torch.empty(
                capacity,
                latent_width + 1,
                device=device,
                dtype=torch.float32,
            )
            self.latent_collect_staging = staging
        else:
            pass
        active = staging[: len(requests)]
        torch.cat(
            (
                latents.detach().float().reshape(len(requests), latent_width),
                stop_flags.detach().float().reshape(-1, 1),
            ),
            dim=1,
            out=active,
        )
        packed_cpu = active.to("cpu", copy=True).contiguous()

        ready_groups: dict[int, list[tuple[SchedulerRequest, RequestRuntime]]] = {}
        for index, (sched_req, step_count) in enumerate(zip(requests, step_counts)):
            data = sched_req.data
            runtime = self.request_states[sched_req.request_id]
            latent = packed_cpu[index, :latent_width].reshape(latent_shape)
            data.generated_latents.append(latent)
            values = data.state.generation_kwargs
            stopped = bool(packed_cpu[index, -1]) and step_count - 1 > int(
                values["min_len"]
            )
            at_limit = step_count >= int(values["max_new_tokens"])
            if stopped:
                data.stop_step = step_count - 1
                data.finish_kind = "stop"
            elif at_limit:
                data.finish_kind = "length"
            else:
                pass

            if data.decode_whole_utterance:
                continue
            else:
                runtime.pending_vae_latents.append(latents[index].detach().clone())
            pending_count = len(runtime.pending_vae_latents)
            if pending_count >= self.vae_decode_patch_count or stopped or at_limit:
                ready_groups.setdefault(pending_count, []).append((sched_req, runtime))
            else:
                pass

        for group in ready_groups.values():
            vae_input = torch.stack(
                [torch.cat(runtime.pending_vae_latents, dim=0) for _, runtime in group],
                dim=0,
            ).float()
            initial_contexts = []
            for sched_req, runtime in group:
                context = sched_req.data.initial_decode_context
                initial_contexts.append(
                    None
                    if runtime.decoder_initialized or context is None
                    else context.to(device=device, dtype=torch.float32)
                    .transpose(0, 1)
                    .unsqueeze(0)
                )
            audio_device = self.streaming_decoder.decode_chunks(
                vae_input.transpose(1, 2),
                [sched_req.request_id for sched_req, _ in group],
                initial_contexts,
                patch_size=int(self.model.model.patch_size),
                prefix_lengths=[
                    int(sched_req.data.state.generation_kwargs["streaming_prefix_len"])
                    for sched_req, _ in group
                ],
                audio_samples_per_latent=int(self.vae.decoder_chunk_size),
            )
            for _, runtime in group:
                runtime.decoder_initialized = True
            audio_cpu = audio_device.detach().float().to("cpu", copy=True).contiguous()
            for index, (sched_req, runtime) in enumerate(group):
                runtime.pending_vae_latents.clear()
                audio = audio_cpu[index].flatten()
                sched_req.data.generated_audio.append(audio)
                if sched_req.data.is_streaming:
                    self.emit_audio(sched_req.request_id, audio)
                else:
                    pass

    def decode_pack_gpu(
        self,
        *,
        latents: torch.Tensor,
        stop_flags: torch.Tensor,
        requests: list[SchedulerRequest],
    ) -> tuple[torch.Tensor, tuple[int, int], int]:
        if not requests:
            raise ValueError("cannot pack an empty VoxCPM decode batch")
        else:
            pass
        device = latents.device
        initial_contexts = []
        for sched_req in requests:
            runtime = self.request_states[sched_req.request_id]
            context = sched_req.data.initial_decode_context
            initial_contexts.append(
                None
                if runtime.decoder_initialized or context is None
                else context.to(device=device, dtype=torch.float32)
                .transpose(0, 1)
                .unsqueeze(0)
            )
        audio_device = self.streaming_decoder.decode_chunks(
            latents.float().transpose(1, 2),
            [req.request_id for req in requests],
            initial_contexts,
            patch_size=int(self.model.model.patch_size),
            prefix_lengths=[
                int(request.data.state.generation_kwargs["streaming_prefix_len"])
                for request in requests
            ],
            audio_samples_per_latent=int(self.vae.decoder_chunk_size),
        )
        for request in requests:
            self.request_states[request.request_id].decoder_initialized = True
        latent_shape = (int(latents.shape[1]), int(latents.shape[2]))
        latent_width = latent_shape[0] * latent_shape[1]
        audio_width = audio_device[0].numel()
        packed_width = latent_width + audio_width + 1
        capacity = int(self.model.model.state_pool.capacity)
        staging = self.collect_device_staging
        if (
            staging is None
            or staging.device != device
            or staging.shape != (capacity, packed_width)
        ):
            staging = torch.empty(
                capacity,
                packed_width,
                device=device,
                dtype=torch.float32,
            )
            self.collect_device_staging = staging
        else:
            pass
        active = staging[: len(requests)]
        torch.cat(
            (
                latents.detach().float().reshape(len(requests), latent_width),
                audio_device.detach().float().reshape(len(requests), audio_width),
                stop_flags.detach().float().reshape(-1, 1),
            ),
            dim=1,
            out=active,
        )
        return active, latent_shape, int(audio_width)

    def collect_host(
        self,
        *,
        packed_cpu: torch.Tensor,
        latent_shape: tuple[int, int],
        audio_width: int,
        step_counts: list[int],
        requests: list[SchedulerRequest],
    ) -> None:
        latent_width = latent_shape[0] * latent_shape[1]
        for index, sched_req in enumerate(requests):
            data = sched_req.data
            row = packed_cpu[index]
            latent = row[:latent_width].reshape(latent_shape)
            audio = row[latent_width : latent_width + audio_width]
            stop_flag = bool(row[-1])
            data.generated_latents.append(latent)
            data.generated_audio.append(audio)
            step_count = step_counts[index]
            values = data.state.generation_kwargs
            stopped = stop_flag and step_count - 1 > int(values["min_len"])
            at_limit = step_count >= int(values["max_new_tokens"])
            if stopped:
                data.stop_step = step_count - 1
                data.finish_kind = "stop"
            elif at_limit:
                data.finish_kind = "length"
            else:
                pass
            if data.is_streaming:
                self.emit_audio(sched_req.request_id, audio)
            else:
                pass

    def generate_grouped(
        self,
        *,
        hidden: torch.Tensor,
        rows: torch.Tensor,
        temperatures: torch.Tensor,
        cfg_values: torch.Tensor,
        noise: torch.Tensor,
        requests: list[SchedulerRequest],
    ) -> dict[str, torch.Tensor]:
        """Honor mixed per-request CFM step counts without sharing mutable state."""
        step_counts = [
            int(req.data.state.generation_kwargs["inference_timesteps"])
            for req in requests
        ]
        core_model = getattr(self.model, "model", self.model)
        feat_decoder = getattr(core_model, "feat_decoder", None)
        default_steps = (
            None if feat_decoder is None else int(feat_decoder.inference_timesteps)
        )
        graph_max_bs = int(getattr(self.model, "diffusion_graph_max_bs", 0))
        if (
            step_counts
            and default_steps is not None
            and all(steps == default_steps for steps in step_counts)
            and len(requests) <= graph_max_bs
        ):
            return self.model.generate_batch_graphed(
                hidden,
                rows,
                temperature=temperatures,
                cfg_value=cfg_values,
                z_noise=noise,
            )
        else:
            pass
        inference_timesteps = torch.tensor(
            step_counts,
            dtype=torch.long,
            device=hidden.device,
        )
        return self.model.generate_batch(
            hidden,
            rows,
            temperature=temperatures,
            cfg_value=cfg_values,
            z_noise=noise,
            inference_timesteps=inference_timesteps,
        )

    def emit_audio(self, request_id: str, waveform: torch.Tensor) -> None:
        if self.stream_outbox is None:
            return
        else:
            pass
        sample_rate = int(self.vae.out_sample_rate)
        message = OutgoingMessage(
            request_id=request_id,
            type="stream",
            target=None,
            data=audio_waveform_payload(
                waveform,
                sample_rate=sample_rate,
                modality="audio",
                source_hint="VoxCPM streaming",
            ),
            metadata={"modality": "audio"},
        )
        # Serialize publication with abort without holding the lock during audio conversion.
        with self.request_admission_lock:
            if request_id in self.aborted_request_ids:
                return
            else:
                self.stream_outbox.put_nowait(message)


__all__ = ["VoxCPMModelRunner"]
