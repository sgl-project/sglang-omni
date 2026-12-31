# SPDX-License-Identifier: Apache-2.0
"""Run the sentences of a speech request as independent SGLang rows."""

from __future__ import annotations

from itertools import islice

import torch
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_observability
from typing_extensions import Unpack

from sglang_omni.admission import AdminDroppedRequestError
from sglang_omni.models.gpt_sovits.decode_kernels import (
    DECODE_BURST_STEPS,
    write_burst_slots,
)
from sglang_omni.models.gpt_sovits.model_runner import (
    GPTSoVITSModelRunner,
    GPTSoVITSRequestData,
)
from sglang_omni.models.gpt_sovits.payload_types import (
    GPTSoVITSState,
    HandoffEvents,
    SentenceStream,
    VocoderBacklog,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler, OmniSchedulerArguments

# note (XXXXRT666): refilling eight document rows together reduced 177 prefills to 31 at a 32-row limit on H200.
DOCUMENT_REFILL_ROWS = 8
MIN_REFILL_BATCH_SIZE = 32
# note (XXXXRT666): Coalesce queued WAV requests into the six-row prefill graph without holding streaming or sparse traffic.
WAV_REFILL_ROWS = 6
# note (XXXXRT666): Six steps amortize scheduling for a busy decoder, while three keep the short and single-row tails responsive.
LARGE_BURST_MIN_ROWS = 12
SMALL_BATCH_BURST_STEPS = 3
# note (XXXXRT666): without streaming rows the engine rests while this many full vocoder batches wait. A faster decoder otherwise takes GPU time from the vocoder to finish sentences that would only queue.
BACKLOG_BATCHES = 3


def engine_stream_targets(request_id: str, output: StagePayload) -> list[str]:
    assert isinstance(output.data, GPTSoVITSState)
    return ["tts_engine"] if output.data.stream is not None else []


def vocoder_stream_targets(request_id: str, output: StagePayload) -> list[str]:
    assert isinstance(output.data, GPTSoVITSState)
    stream = output.data.stream
    return ["vocoder"] if stream is not None and stream.notified_sentences else []


def is_streaming(row: Req) -> bool:
    # note (XXXXRT666): a lookahead step can still hold rows that the previous step detached.
    if row.omni_data is None:
        return False
    else:
        payload = row.omni_data.stage_payload
        assert payload is not None
        return bool(payload.request.params.get("stream"))


class GPTSoVITSScheduler(OmniScheduler[GPTSoVITSRequestData]):
    """Admit each group of sentences together and publish a single final result."""

    def __init__(
        self, **kwargs: Unpack[OmniSchedulerArguments[GPTSoVITSRequestData]]
    ) -> None:
        super().__init__(**kwargs)
        self.sentence_rows: dict[str, tuple[str, ...]] = {}
        self.prefix_rows = 0
        self.vocoder_backlog: VocoderBacklog | None = None
        self.handoff_events = HandoffEvents()

    def share_process_with_vocoder(self, sentence_batch_size: int) -> None:
        self.prefix_rows = sentence_batch_size
        if sentence_batch_size:
            self.vocoder_backlog = VocoderBacklog(
                BACKLOG_BATCHES * sentence_batch_size, self.inbox
            )
        else:
            pass

    def get_next_batch_to_run(self) -> ScheduleBatch | None:
        if (
            self.vocoder_backlog is not None
            and self.vocoder_backlog.is_full()
            and len(self.running_batch.reqs) + len(self.waiting_queue)
            < self.max_running_requests
            # note (XXXXRT666): the rows of a prefill join the running batch in the next round only.
            and (self.last_batch is None or self.last_batch.forward_mode.is_decode())
            and not any(map(is_streaming, self.running_batch.reqs))
            and not any(map(is_streaming, self.waiting_queue))
        ):
            return None
        else:
            return super().get_next_batch_to_run()

    def on_stream_chunk(self, request_id: str, chunk: StreamItem) -> None:
        assert isinstance(chunk.data, StagePayload)
        self.inbox.put(IncomingMessage(request_id, "new_request", chunk.data))

    def select_decode_path(
        self, request: Req, request_data: GPTSoVITSRequestData
    ) -> str | None:
        # note (XXXXRT666): the scheduler checks KV capacity on the first row only, and a later sentence can be longer.
        for sentence in request_data.other_sentences:
            error = self.request_kv_capacity_error(sentence.req)
            if error is not None:
                return error
            else:
                pass
        return super().select_decode_path(request, request_data)

    def built_request_rows(
        self, request_data: GPTSoVITSRequestData
    ) -> tuple[GPTSoVITSRequestData, ...]:
        payload = request_data.stage_payload
        assert payload is not None and isinstance(payload.data, GPTSoVITSState)
        if payload.data.stream_event is not None:
            payload.data.stream_event.wait()
            payload.data.stream_event = None
        else:
            pass
        if not request_data.other_sentences:
            return (request_data,)
        else:
            if self.prefix_rows and payload.data.stream is None:
                if payload.request.params.get("stream"):
                    payload.data.stream = SentenceStream(emit_chunks=True)
                elif len(request_data.other_sentences) >= self.prefix_rows:
                    # note (XXXXRT666): long non-streaming documents also pipeline full vocoder batches so AR and vocoder overlap on separate CUDA streams.
                    payload.data.stream = SentenceStream(emit_chunks=False)
                else:
                    pass
            else:
                pass
            rows = (request_data, *request_data.other_sentences)
            request_data.other_sentences = ()
            row_ids = tuple(row.req.rid for row in rows)
            self.sentence_rows.update(dict.fromkeys(row_ids, row_ids))
            return rows

    def request_id_for_row(self, row_id: str) -> str:
        return self.sentence_rows.get(row_id, (row_id,))[0]

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        """Group refills for one long document or a backlog of independent WAV requests."""
        waiting = self.waiting_queue
        free_rows = self.max_running_requests - len(running_batch.reqs)
        if (
            self.async_prefill
            and 0 < free_rows < WAV_REFILL_ROWS
            and self.max_running_requests >= MIN_REFILL_BATCH_SIZE
            and len(waiting) >= WAV_REFILL_ROWS
            and not self.sentence_rows
        ):
            for request in islice(waiting, WAV_REFILL_ROWS):
                if is_streaming(request):
                    break
                else:
                    pass
            else:
                return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
        elif (
            0 < free_rows < DOCUMENT_REFILL_ROWS
            and self.max_running_requests >= MIN_REFILL_BATCH_SIZE
            and len(waiting) >= DOCUMENT_REFILL_ROWS
            and current_platform.is_cuda()
        ):
            siblings = self.sentence_rows.get(running_batch.reqs[-1].rid)
            if (
                siblings is not None
                and self.sentence_rows.get(waiting[-1].rid) is siblings
                and all(self.sentence_rows.get(row.rid) is siblings for row in waiting)
            ):
                return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
            else:
                pass
        else:
            pass
        return super().get_new_batch_prefill(running_batch)

    def decode_burst_steps(self, batch: ScheduleBatch) -> int:
        """How many captured decode steps can share one host round without risking KV exhaustion."""
        runner = self.model_runner
        if (
            not isinstance(runner, GPTSoVITSModelRunner)
            or not runner.decode_graphs
            or self.page_size != 1
            or not batch.spec_algorithm.is_none()
            or batch.return_logprob
            or batch.return_hidden_states
            or not current_platform.is_cuda()
        ):
            return 1
        else:
            pass
        if self.async_pending is not None:
            pending = self.async_pending.batch
            if self.async_prefill and pending.forward_mode.is_extend():
                # note (XXXXRT666): The prompt has already sampled one token on the device, before host retirement.
                pending_steps = 1
            elif pending.out_cache_loc is None or pending.out_cache_loc.ndim != 2:
                return 1
            else:
                pending_steps = pending.out_cache_loc.shape[1]
        else:
            pending_steps = 0
        count = len(batch.reqs)
        if not 0 < count <= runner.sampler_graph_batch_sizes[-1]:
            return 1
        else:
            pass
        max_remaining = 0
        for request in batch.reqs:
            request_data = request.omni_data
            if (
                not isinstance(request_data, GPTSoVITSRequestData)
                or request_data.text_to_semantic is None
            ):
                return 1
            else:
                max_remaining = max(
                    max_remaining,
                    request.sampling_params.max_new_tokens - len(request.output_ids),
                )
        max_context = self.req_to_token_pool.req_to_token.shape[1]
        context_room = max_context - max(batch.seq_lens_cpu.tolist())
        max_remaining -= pending_steps
        free_tokens = self.token_to_kv_pool_allocator.available_size()
        kv_room = (free_tokens - count) // count
        steps = (
            DECODE_BURST_STEPS
            if count >= LARGE_BURST_MIN_ROWS
            else SMALL_BATCH_BURST_STEPS
        )
        return max(1, min(steps, context_room, kv_room, max_remaining))

    def update_running_batch(self, batch: ScheduleBatch) -> ScheduleBatch | None:
        initial_bs = batch.batch_size()
        finishing_rows = self._reqs_finishing_inflight(  # noqa: SLF001  # leading-underscore: SGLang scheduler hook
            batch
        )
        batch.filter_batch(reqs_to_exclude=finishing_rows)
        if batch.is_empty():
            batch.batch_is_full = False
            return batch
        else:
            pass
        burst_steps = self.decode_burst_steps(batch)
        if burst_steps >= 2 and batch.check_decode_mem():
            count = len(batch.reqs)
            slots = alloc_token_slots(batch.tree_cache, count * burst_steps)
            if slots is not None:
                self.new_token_ratio_tracker.decay_step()
                if batch.batch_size() < initial_bs:
                    batch.batch_is_full = False
                else:
                    pass
                burst_slots = slots.view(count, burst_steps)
                write_burst_slots(
                    batch.req_to_token_pool.req_to_token,
                    batch.req_pool_indices,
                    batch.seq_lens,
                    burst_slots,
                )
                for request in batch.reqs:
                    request.kv.allocate_decode(burst_steps)
                    request.decode_batch_idx += burst_steps
                batch.forward_mode = ForwardMode.DECODE
                batch.input_embeds = None
                batch.replace_embeds = None
                batch.replace_positions = None
                batch.out_cache_loc = burst_slots
                batch.seq_lens = batch.seq_lens + burst_steps
                batch.seq_lens_cpu = batch.seq_lens_cpu + burst_steps
                batch.orig_seq_lens = batch.orig_seq_lens + burst_steps
                batch.seq_lens_sum = None
                return batch
            else:
                pass
        else:
            pass
        if batch.batch_size() < initial_bs:
            batch.batch_is_full = False
        else:
            pass
        if not batch.check_decode_mem() and finishing_rows:
            return None
        else:
            return super().update_running_batch(batch)

    def process_batch_result(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        if (
            batch.forward_mode.is_decode()
            and isinstance(result.next_token_ids, torch.Tensor)
            and result.next_token_ids.ndim == 2
        ):
            self.process_burst_decode_result(batch, result)
        else:
            super().process_batch_result(batch, result)

    def process_burst_decode_result(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        """Commit every token drawn by a multi-step decode burst, retiring finished rows and freeing unused burst slots."""
        runner = self.model_runner
        assert isinstance(runner, GPTSoVITSModelRunner)
        eos_token_id = runner.eos_token_id
        self.deferred_responses.stream_released()
        burst_rows = result.next_token_ids.tolist()
        active_requests = []
        total_generated = 0
        self.token_to_kv_pool_allocator.free_group_begin()
        for request, raw_tokens in zip(batch.reqs, burst_rows, strict=True):
            if not self.still_in_batch(request):
                continue
            else:
                active_requests.append(request)
            remaining = request.sampling_params.max_new_tokens - len(request.output_ids)
            # note (XXXXRT666): The device writes -1 after EOS or the limit. Only a partial burst needs a slice.
            if -1 in raw_tokens:
                remaining = min(remaining, raw_tokens.index(-1))
            elif eos_token_id in raw_tokens:
                remaining = min(remaining, raw_tokens.index(eos_token_id) + 1)
            else:
                pass
            accepted = (
                raw_tokens
                if remaining >= len(raw_tokens)
                else raw_tokens[: max(0, remaining)]
            )
            request.time_stats.set_last_decode_finish_time()
            if accepted:
                request.output_ids.extend(accepted)
                request.update_finish_state(len(accepted))
            elif request.to_finish is not None:
                request.update_finish_state(0)
            else:
                pass
            if request.finished():
                self.request_retirer.release(request, checkpoint=True)
                request.time_stats.set_completion_time()
            else:
                pass
            total_generated += len(accepted)
        self.output_streamer.stream_output(active_requests, False)
        self.token_to_kv_pool_allocator.free_group_end()

        self.metrics_reporter.num_generated_tokens += total_generated
        if get_observability().enable_metrics:
            self.metrics_collector.increment_decode_cuda_graph_pass(
                value=result.can_run_cuda_graph
            )
        else:
            pass
        self.metrics_reporter.forward_ct_decode = (
            self.metrics_reporter.forward_ct_decode + 1
        ) % (1 << 30)
        self.metrics_reporter.report_decode_stats(
            result.can_run_cuda_graph,
            running_batch=batch,
            num_generated_tokens=total_generated,
        )
        self._on_step_processed(  # noqa: SLF001  # leading-underscore: SGLang scheduler hook
            batch, result
        )
        self.tree_cache.flush_pending_backups()
        self._record_step_counters(  # noqa: SLF001  # leading-underscore: SGLang scheduler hook
            batch, result
        )
        self.metrics_reporter.log_batch_result_stats(batch, result)
        self.maybe_send_health_check_signal()
        self.metrics_reporter.update_device_timer()

    def emit_request_result(self, request_id: str, result: StagePayload) -> None:
        state = result.data
        assert isinstance(state, GPTSoVITSState)
        with self.request_admission_lock:
            if request_id in self.aborted_request_ids:
                return
            else:
                stream = state.stream
            while state.ready_sentences < len(state.sentences):
                if state.sentences[state.ready_sentences].semantic_ids is None:
                    break
                else:
                    state.ready_sentences += 1
            complete = (
                state.ready_sentences == len(state.sentences)
                and state.resume_frontend is None
            )
            should_notify = (
                stream is not None
                and state.ready_sentences > 0
                and (
                    (stream.emit_chunks and not stream.notified_sentences)
                    or (
                        not complete
                        and state.ready_sentences - stream.notified_sentences
                        >= self.prefix_rows
                    )
                )
            )
            if (should_notify or complete) and current_platform.is_cuda():
                if self.prefix_rows:
                    state.stream_event = self.handoff_events.record(
                        torch.cuda.current_stream()
                    )
                else:
                    # note (XXXXRT666): A separate vocoder process cannot wait on the local event. Finish all sentence uploads once at handoff.
                    torch.cuda.current_stream().synchronize()
            else:
                pass
            if should_notify:
                assert stream is not None
                stream.notified_sentences = state.ready_sentences
                self.outbox.put(
                    OutgoingMessage(
                        request_id=result.request_id,
                        type="stream",
                        target="vocoder",
                        data=result,
                    )
                )
            else:
                pass
            if complete:
                if self.vocoder_backlog is not None:
                    state.vocoder_backlog = self.vocoder_backlog
                    self.vocoder_backlog.add(result.request_id)
                else:
                    pass
                for row_id in self.sentence_rows.get(request_id, ()):
                    self.sentence_rows.pop(row_id)
                super().emit_request_result(result.request_id, result)
            else:
                pass

    def emit_request_error(self, request_id: str, error: Exception) -> None:
        with self.request_admission_lock:
            # note (XXXXRT666): a failed batch reports each row in turn. An admin drop reports the parent after aborting it.
            if request_id in self.aborted_request_ids and not isinstance(
                error, AdminDroppedRequestError
            ):
                return
            else:
                super().emit_request_error(self.request_id_for_row(request_id), error)
            # note (XXXXRT666): a terminal adapter error closes just this row, leaving its siblings live.
            if (
                request_id in self.sentence_rows
                and request_id in self.completed_request_ids
            ):
                self.abort(request_id)
            else:
                pass

    def handle_batch_failure(self, batch: ScheduleBatch, error: Exception) -> None:
        # note (XXXXRT666): a lookahead step can still contain rows detached by the previous step, including a finished first sentence.
        live_rows = [row for row in batch.reqs if row.omni_data is not None]
        super().handle_batch_failure(
            ScheduleBatch(reqs=live_rows, batch_is_full=False), error
        )

    def run_abort_callback(self, request_id: str) -> None:
        if request_id in self.aborted_request_ids:
            super().run_abort_callback(request_id)
        else:
            # note (XXXXRT666): a row can finish with FINISH_ABORT without an earlier cancellation or upstream error.
            self.emit_request_error(
                request_id,
                RuntimeError("GPT-SoVITS sentence aborted during generation"),
            )
            self.abort(request_id)

    def abort(
        self,
        request_id: str,
        *,
        defer_running_cleanup: bool = True,
        batch_to_abort: ScheduleBatch | None = None,
    ) -> None:
        # note (XXXXRT666): sibling KV rows may still be retiring on the decode thread.
        if self.handle_abort_before_row_cleanup(request_id):
            return
        elif self.vocoder_backlog is not None:
            self.vocoder_backlog.discard(request_id)
        else:
            pass
        with self.request_admission_lock:
            for row_id in self.sentence_rows.get(request_id, (request_id,)):
                self.sentence_rows.pop(row_id, None)
                super().abort(
                    row_id,
                    defer_running_cleanup=defer_running_cleanup,
                    batch_to_abort=batch_to_abort,
                )
