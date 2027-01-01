# SPDX-License-Identifier: Apache-2.0
"""Whisper ASR model runner."""

from __future__ import annotations

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.whisper_asr.request_builders import WhisperASRRequestData
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


class WhisperModelRunner(ModelRunner[WhisperASRRequestData]):
    """Masks the checkpoint's suppressed tokens before every sampling step."""

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        suppress_index: torch.Tensor,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.suppress_index = suppress_index

    def process_sampling_logits(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        """Every request suppresses the same tokens, so one fill covers the batch."""
        logits_output.next_token_logits.index_fill_(
            1, self.suppress_index, float("-inf")
        )
