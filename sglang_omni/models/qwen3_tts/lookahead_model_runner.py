# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS model runner whose sampling state stays on the GPU, so a decode step launches before the host reads the previous one."""

from __future__ import annotations

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.qwen3_tts.frame_state import (
    FrameCounters,
    FrameSamplingValues,
    TalkerFrameState,
)
from sglang_omni.models.qwen3_tts.model_runner import (
    QWEN3_TTS_MIN_NEW_FRAMES,
    Qwen3TTSModelRunner,
)
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSSGLangRequestData,
    is_streaming_codes,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)


class Qwen3TTSLookaheadModelRunner(Qwen3TTSModelRunner):
    """The host appends frames and decides stops one step behind the GPU."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        leading_silence_mask_frames: int,
        silence_codec_ids: torch.Tensor,
        frame_state: TalkerFrameState,
        streams_first_frames_at_launch: bool,
    ) -> None:
        super().__init__(
            tp_worker,
            output_processor,
            leading_silence_mask_frames=leading_silence_mask_frames,
            silence_codec_ids=silence_codec_ids,
        )
        self.frame_state = frame_state
        self.streams_first_frames_at_launch = streams_first_frames_at_launch
        request_pool_rows = tp_worker.model_runner.req_to_token_pool.req_to_token
        assert request_pool_rows.shape[0] <= frame_state.pool_row_count
        # The next forward reads the feedback rows and the host the staged frames, so the device's token rail carries no code.
        self.placeholder_token_ids = torch.zeros(
            frame_state.pool_row_count, dtype=torch.int64, device=frame_state.device
        )

    def lookahead_eligible(self, batch: ScheduleBatch | None) -> bool:
        return True

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        return False

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        return False

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """A mixed batch holds its new requests first, then the running rows, whose next input the previous step wrote."""
        assert forward_batch is not None and schedule_batch is not None
        pool_rows = forward_batch.req_pool_indices[: len(requests)]
        running_count = len(schedule_batch.decoding_reqs or ())
        new_requests = requests[: len(requests) - running_count]
        new_pool_rows = pool_rows[: len(new_requests)]
        running_pool_rows = pool_rows[len(new_requests) :]
        sampling_values = []
        counters = []
        generated_codes: list[torch.Tensor | None] = []
        for scheduler_request in new_requests:
            data: Qwen3TTSSGLangRequestData = scheduler_request.data
            sampling_params = data.req.sampling_params
            if data.output_codes:
                frame_codes = torch.stack(data.output_codes).to(self.frame_state.device)
                self.restore_decode_inputs(data, frame_codes)
                generated_codes.append(frame_codes[:, 0])
            else:
                generated_codes.append(None)
            if data.ref_code is None:
                pass
            else:
                if self.launches_first_frame(data) and data.launched_ref_code is None:
                    data.launched_ref_code = data.ref_code
                else:
                    pass
                # The reference joins the frames on the host; this copy completes before the step's own.
                data.ref_code = data.ref_code.to("cpu", non_blocking=True)
            first_position = len(data.req.origin_input_ids) - 1
            text_rows = data.pending_text_queue.rows
            assert text_rows is None or (
                text_rows.is_contiguous() and text_rows.dtype == torch.bfloat16
            ), "the feedback kernel reads the text rows by address"
            sampling_values.append(
                FrameSamplingValues(
                    semantic_temperature=sampling_params.temperature,
                    semantic_top_p=sampling_params.top_p,
                    repetition_penalty=data.repetition_penalty,
                    subtalker_temperature=max(data.subtalker_temperature, 1e-5),
                    subtalker_top_p=(
                        data.subtalker_top_p if data.subtalker_dosample else 1.0
                    ),
                )
            )
            counters.append(
                FrameCounters(
                    position=first_position + len(data.output_codes),
                    first_position=first_position,
                    minimum_eos_position=first_position + QWEN3_TTS_MIN_NEW_FRAMES,
                    silence_end_position=(
                        first_position + self.leading_silence_mask_frames
                        if data.mask_leading_silence
                        else 0
                    ),
                    semantic_top_k=sampling_params.top_k,
                    semantic_seed=data.semantic_sampling_seed,
                    text_row_count=0 if text_rows is None else text_rows.shape[0],
                    text_row_address=0 if text_rows is None else text_rows.data_ptr(),
                    subtalker_top_k=(
                        data.subtalker_top_k if data.subtalker_dosample else 1
                    ),
                    subtalker_seed=data.subtalker_sampling_seed,
                    subtalker_do_sample=int(data.subtalker_dosample),
                )
            )
        self.frame_state.load_requests(
            new_pool_rows, sampling_values, counters, generated_codes
        )
        input_embeds = self.build_prefill_input_embeds(forward_batch, new_requests)
        if running_count > 0:
            running_embeds = self.frame_state.feedback_embeddings[running_pool_rows]
            input_embeds = torch.cat([input_embeds, running_embeds])
        else:
            pass
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
        )

    def launches_first_frame(self, data: Qwen3TTSSGLangRequestData) -> bool:
        return (
            self.streams_first_frames_at_launch
            and is_streaming_codes(data)
            and not data.stream_ref_sent
            and not data.output_codes
        )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """Give each new stream its first frame on the GPU, so the vocoder queues its decode while this step still runs."""
        super().post_prefill(result, forward_batch, schedule_batch, requests)
        assert schedule_batch is not None
        new_request_count = len(requests) - len(schedule_batch.decoding_reqs or ())
        starting_rows = [
            row_index
            for row_index, scheduler_request in enumerate(requests[:new_request_count])
            if self.launches_first_frame(scheduler_request.data)
            and scheduler_request.data.req is not schedule_batch.chunked_req
        ]
        if starting_rows:
            # The next step reuses the codes' buffer. No request ends within QWEN3_TTS_MIN_NEW_FRAMES, so the host need not read a first frame before it streams.
            frames = self.model.output_codes[:new_request_count].clone()
            frames_ready = torch.get_device_module(frames.device).Event()
            frames_ready.record()
            for row_index in starting_rows:
                data = requests[row_index].data
                data.latest_stream_code_chunk = frames[row_index]
                data.codes_ready_event = frames_ready
                data.is_first_frame_launched = True
        else:
            pass

    def requests_streaming_at_launch(
        self, scheduler_output: SchedulerOutput
    ) -> list[SchedulerRequest]:
        return [
            scheduler_request
            for scheduler_request in scheduler_output.requests
            if scheduler_request.data.is_first_frame_launched
            and not scheduler_request.data.stream_ref_sent
        ]

    def restore_decode_inputs(
        self, data: Qwen3TTSSGLangRequestData, frame_codes: torch.Tensor
    ) -> None:
        """Rebuild the decode inputs a retracted request's re-prefill replays, one row per frame it has."""
        text_rows = self.frame_state.pad_text_row.repeat(frame_codes.shape[0], 1)
        if data.pending_text_queue.rows is None:
            pass
        else:
            spoken_rows = data.pending_text_queue.rows[: frame_codes.shape[0]]
            text_rows[: spoken_rows.shape[0]] = spoken_rows
        decode_inputs = self.model.embed_frames(frame_codes) + text_rows
        data.decode_input_embeds = list(decode_inputs.unbind(0))

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        """The previous step's launch already wrote every pool row's next input."""
        assert forward_batch is not None
        forward_batch.input_ids = forward_batch.req_pool_indices[: len(requests)]

    def next_token_id_host_buf(self, like: torch.Tensor, n: int) -> torch.Tensor:
        """A step stages whole frames, whose first codebook is the token."""
        return self.pinned_pingpong(
            "token_id_host_bufs",
            "token_id_host_slot",
            (self.frame_state.pool_row_count, like.shape[1]),
            like.dtype,
            realloc_on_grow=False,
        )

    def resolve_host_token_ids(self, result: GenerationBatchResult) -> torch.Tensor:
        return super().resolve_host_token_ids(result)[:, 0]

    def collect_codes(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """Launch the frame's sampling and its copy to the host."""
        assert forward_batch is not None
        request_count = len(requests)
        logits_output = result.logits_output
        codes = self.model.run_frame_step(
            logits_output.next_token_logits[:request_count],
            logits_output.hidden_states[:request_count],
            forward_batch.req_pool_indices[:request_count],
            [scheduler_request.data for scheduler_request in requests],
        )
        self.stage_token_ids(result, codes)
        result.next_token_ids = self.placeholder_token_ids[:request_count]

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        """A prefill launched its first frames in post_prefill."""
        if result.next_token_ids is None:
            self.collect_codes(result, forward_batch, None, requests)
        else:
            pass

    def post_decode_resolve(
        self,
        launch_buf: None,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        """The frames were staged on the result."""

    def post_process_outputs(
        self,
        result: GenerationBatchResult | None,
        scheduler_output: SchedulerOutput | None,
        outputs: dict[str, RequestOutput],
    ) -> None:
        assert result is not None and scheduler_output is not None
        # The staging buffer serves another step soon, so requests keep rows of a copy.
        frames = (
            result._host_token_ids.clone()  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        )
        eos_id = self.frame_state.eos_id
        chunked_request = scheduler_output.chunked_request
        for scheduler_request, frame_codes in zip(
            scheduler_output.requests, frames.unbind(0)
        ):
            data = scheduler_request.data
            request = data.req
            token_id = outputs[scheduler_request.request_id].data
            # note (XXXXRT666): a step launched before the host read a stop or a retraction still carries that request, and a middle prefill chunk samples at a prompt row; neither gives a frame.
            if (
                request is chunked_request
                or token_id is None
                or request.finished()
                or self.req_is_retracted(request)
            ):
                pass
            else:
                data.speech_output_tokens += 1
                if token_id == eos_id:
                    pass
                else:
                    data.output_codes.append(frame_codes)
                    if data.is_first_frame_launched and len(data.output_codes) == 1:
                        # The launch streamed it, also when a retraction makes the request sample it again.
                        pass
                    else:
                        data.latest_stream_code_chunk = frame_codes
                        data.codes_ready_event = None
