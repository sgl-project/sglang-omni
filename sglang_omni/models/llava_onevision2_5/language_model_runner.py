# SPDX-License-Identifier: Apache-2.0
"""Put visual embeddings into the prefills of the LLaVA-OneVision-2.5 language model."""

from __future__ import annotations

from bisect import bisect_right

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
)
from sglang_omni.scheduling.sglang_backend.request_data import splice_embedding_spans
from sglang_omni.scheduling.types import SchedulerRequest


class LlavaOnevision25ModelRunner(ModelRunner[LlavaOnevision25RequestData]):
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
            # note (Yanchuan): the spans are in prompt order, and those that end before the tokens of this prefill have nothing to put into it.
            first_span = bisect_right(spans, prefix_length, key=lambda span: span.end)
            splice_embedding_spans(token_rows, prefix_length, spans[first_span:])
        attach_omni_prefill_inputs(
            forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
        )
