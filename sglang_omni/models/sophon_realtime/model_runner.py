# SPDX-License-Identifier: Apache-2.0
"""Model runner of the Sophon-Realtime thinker.

A turn question is answered by the distribution of its first output token, the option letter, so the runner keeps that position's top log-probabilities before sampling. A said text is decoded by allowing only its next token at each position.
"""

from __future__ import annotations

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.sophon_realtime.request_builders import SophonThinkerRequestData
from sglang_omni.scheduling.types import SchedulerRequest

TURN_TOP_LOGPROBS = 20


class SophonThinkerModelRunner(ModelRunner):
    # The request whose prompt this step prefills only in part; its sampled row is a prompt position.
    chunked_request: Req | None = None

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
