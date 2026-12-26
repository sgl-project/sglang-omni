# SPDX-License-Identifier: Apache-2.0
"""Put visual embeddings into prefills and keep a control step to its control tokens."""

from __future__ import annotations

from bisect import bisect_right
from contextlib import nullcontext
from itertools import groupby

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.llava_onevision2_5.device_turn import DeviceTurn
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
)
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import splice_embedding_spans
from sglang_omni.scheduling.types import (
    ModelRunnerOutput,
    SchedulerOutput,
    SchedulerRequest,
)


class LlavaOnevision25ModelRunner(ModelRunner[LlavaOnevision25RequestData]):
    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        device_turn: DeviceTurn | None = None,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.device_turn = device_turn
        # note (Yanchuan): every control step allows the same tokens, so their ids stay on the device.
        self.columns_by_token_ids: dict[tuple[int, ...], torch.Tensor] = {}

    def execute(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        # note (Yanchuan): on a shared device the vision encoder gets slower with every step that runs beside it, and then all requests wait for their frames. A step reads its tokens back before it returns, so its work on the device has ended by then.
        with nullcontext() if self.device_turn is None else self.device_turn.lock:
            return super().execute(scheduler_output)

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        input_embeds = self.model.get_input_embeddings()(forward_batch.input_ids)
        for request, prefix_length, token_rows in zip(
            requests,
            forward_batch.extend_prefix_lens_cpu,
            input_embeds.split(list(forward_batch.extend_seq_lens_cpu)),
            strict=True,
        ):
            spans = request.data.session_embedding_spans
            # note (Yanchuan): a session step carries the spans of its whole history in prompt order, and most of them end before the tokens it runs.
            first_span = bisect_right(spans, prefix_length, key=lambda span: span.end)
            splice_embedding_spans(token_rows, prefix_length, spans[first_span:])
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
        )

    def process_sampling_logits(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        logits = logits_output.next_token_logits
        row_start = 0
        for allowed_token_ids, neighbours in groupby(
            requests, key=lambda request: request.data.allowed_token_ids
        ):
            row_end = row_start + sum(1 for _ in neighbours)
            if allowed_token_ids:
                if allowed_token_ids not in self.columns_by_token_ids:
                    self.columns_by_token_ids[allowed_token_ids] = torch.tensor(
                        allowed_token_ids, device=logits.device
                    )
                else:
                    pass
                columns = self.columns_by_token_ids[allowed_token_ids]
                control_logits = logits[row_start:row_end]
                allowed_logits = control_logits.index_select(1, columns)
                control_logits.fill_(-torch.inf)
                control_logits.index_copy_(1, columns, allowed_logits)
            else:
                pass
            row_start = row_end
