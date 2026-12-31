# SPDX-License-Identifier: Apache-2.0
"""Model runner of the Sophon-Realtime thinker.

A turn question is answered by the distribution of its first output token, the option letter, so the runner keeps that position's top log-probabilities before sampling. A said text is decoded by allowing only its next token at each position. On a card shared with the talker, a spoken reply's decode steps are spaced so the talker's step runs between them.
"""

from __future__ import annotations

import time

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.sophon_realtime.request_builders import SophonThinkerRequestData
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    SchedulerOutput,
    SchedulerRequest,
)

TURN_TOP_LOGPROBS = 20


class SophonThinkerModelRunner(ModelRunner):
    # The request whose prompt this step prefills only in part; its sampled row is a prompt position.
    chunked_request: Req | None = None

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        spoken_decode_pause_seconds: float,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.spoken_decode_pause_seconds = spoken_decode_pause_seconds
        self.spoken_decode_end_seconds = 0.0

    def execute(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """A spoken reply's decode step starts spoken_decode_pause_seconds after the last one ended, once its token has gone to the talker."""
        schedule_batch = scheduler_output.batch_data
        is_spoken_decode = (
            self.spoken_decode_pause_seconds > 0
            and schedule_batch is not None
            and schedule_batch.forward_mode.is_decode()
            and any(request.data.is_spoken for request in scheduler_output.requests)
        )
        if is_spoken_decode:
            time.sleep(
                max(
                    0.0,
                    self.spoken_decode_end_seconds
                    + self.spoken_decode_pause_seconds
                    - time.perf_counter(),
                )
            )
        else:
            pass
        output = super().execute(scheduler_output)
        if is_spoken_decode:
            self.spoken_decode_end_seconds = time.perf_counter()
        else:
            pass
        return output

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        self.chunked_request = (
            None if schedule_batch is None else schedule_batch.chunked_req
        )
        return super().sample_next_token_ids(
            logits_output, forward_batch, schedule_batch, requests
        )

    def process_sampling_logits(
        self,
        logits_output: LogitsProcessorOutput,
        requests: list[SchedulerRequest],
    ) -> None:
        logits = logits_output.next_token_logits
        turn_rows: list[int] = []
        for row, scheduler_request in enumerate(requests):
            request = scheduler_request.data
            assert isinstance(request, SophonThinkerRequestData)
            if request.forced_token_ids:
                position = min(
                    len(request.req.output_ids), len(request.forced_token_ids) - 1
                )
                logits[row] = float("-inf")
                logits[row, request.forced_token_ids[position]] = 0.0
            elif (
                request.is_turn_question
                and request.turn_top_logprobs is None
                and request.req is not self.chunked_request
            ):
                turn_rows.append(row)
            else:
                pass
        if turn_rows:
            logprobs, token_ids = torch.log_softmax(
                logits[turn_rows].float(), dim=-1
            ).topk(TURN_TOP_LOGPROBS, dim=-1)
            for row, row_token_ids, row_logprobs in zip(
                turn_rows, token_ids.tolist(), logprobs.tolist()
            ):
                requests[row].data.turn_top_logprobs = list(
                    zip(row_token_ids, row_logprobs)
                )
        else:
            pass
