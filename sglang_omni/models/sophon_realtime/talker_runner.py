# SPDX-License-Identifier: Apache-2.0
"""Model runner of the Sophon-Realtime Flash talker: Qwen3-TTS that waits for text while the thinker writes."""

from __future__ import annotations

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch

from sglang_omni.models.qwen3_omni.talker_model_runner import QwenTalkerModelRunner
from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner
from sglang_omni.models.sophon_realtime.talker import (
    FRAMES_PER_TEXT_TOKEN,
    RUNAWAY_SLACK_FRAMES,
    SophonFlashTalkerRequestData,
)
from sglang_omni.scheduling.types import SchedulerRequest


class SophonFlashTalkerModelRunner(Qwen3TTSModelRunner):
    def ready_decode_rows(self, schedule_batch: ScheduleBatch) -> list[int]:
        """Rows whose next input, the last frame's feedback and the next text row, is there."""
        return [
            row_index
            for row_index, request in enumerate(schedule_batch.reqs)
            if QwenTalkerModelRunner.data_has_next_decode_input(request.omni_data)
        ]

    def apply_codec_suppress_tokens(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        super().apply_codec_suppress_tokens(logits_output, requests)
        logits = logits_output.next_token_logits
        if logits is None or logits.ndim != 2:
            return
        else:
            pass
        codec_eos = int(self.model.config.codec_eos_token_id)
        for row_index, scheduler_request in enumerate(requests):
            data = scheduler_request.data
            assert isinstance(data, SophonFlashTalkerRequestData)
            max_frames = (
                FRAMES_PER_TEXT_TOKEN * max(1, data.spoken_tokens_queued)
                + RUNAWAY_SLACK_FRAMES
            )
            if not data.thinker_chunks_done:
                # Running out of text is not the end of the reply while the thinker writes.
                logits[row_index, codec_eos : codec_eos + 1] = float("-inf")
            elif data.force_eos or len(data.output_codes) > max_frames:
                data.force_eos = True
                logits[row_index] = float("-inf")
                logits[row_index, codec_eos : codec_eos + 1] = 0.0
            else:
                pass
