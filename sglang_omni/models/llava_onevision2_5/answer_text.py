# SPDX-License-Identifier: Apache-2.0
"""The text of LLaVA-OneVision-2.5 chat answers: decoded token by token, and cut where a stop string ended the answer."""

from __future__ import annotations

import msgspec
from transformers import PreTrainedTokenizerBase

from sglang_omni.client.client import StreamedStopTrimmer, stop_string_start
from sglang_omni.models.llava_onevision2_5.payloads import GeneratedAnswer
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.streaming_detokenizer import StreamingDetokenizeScheduler

ChatResult = dict[str, str | dict[str, int] | None]


class AnswerTextScheduler(StreamingDetokenizeScheduler):
    """Closes every request with its usage and finish reason. A stop string is cut off here, because the client knows only those of the request itself and not those it sets for the thinker."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        super().__init__(
            tokenizer, tokenizer.eos_token_id, build_result=self.finish_answer
        )
        self.stop_trimmers: dict[str, StreamedStopTrimmer] = {}

    def on_stream_chunk(self, request_id: str, chunk: StreamItem) -> None:
        with self.state_lock:
            if (
                chunk.metadata is None
                or request_id in self.stop_trimmers
                or self.is_aborted_locked(request_id)
            ):
                pass
            else:
                self.stop_trimmers[request_id] = StreamedStopTrimmer(
                    stop=chunk.metadata["stop"]
                )
        super().on_stream_chunk(request_id, chunk)

    def emit_text_delta(self, request_id: str, text: str) -> None:
        stop_trimmer = self.stop_trimmers.get(request_id)
        if stop_trimmer is None:
            released_text = text
        else:
            released_text = stop_trimmer.push(text)
        if released_text:
            super().emit_text_delta(request_id, released_text)
        else:
            pass

    def finish_text(self, request_id: str, pending_text: str) -> str:
        """Lets go of what was held back as the possible start of a stop string."""
        with self.state_lock:
            stop_trimmer = self.stop_trimmers.pop(request_id, None)
        if stop_trimmer is None:
            return pending_text
        else:
            return stop_trimmer.push(pending_text) + stop_trimmer.finish()

    def record_abort_locked(self, request_id: str) -> None:
        self.stop_trimmers.pop(request_id, None)
        super().record_abort_locked(request_id)

    def finish_answer(self, payload: StagePayload, is_streaming: bool) -> ChatResult:
        answer = msgspec.convert(payload.data, type=GeneratedAnswer)
        prompt_token_count = answer["prompt_token_count"]
        completion_token_count = len(answer["output_ids"])
        result: ChatResult = {
            "modality": "text",
            "finish_reason": answer["finish_reason"],
            "usage": {
                "prompt_tokens": prompt_token_count,
                "completion_tokens": completion_token_count,
                "total_tokens": prompt_token_count + completion_token_count,
            },
        }
        if not is_streaming:
            text = self.tokenizer.decode(answer["output_ids"], skip_special_tokens=True)
            result["text"] = text[: stop_string_start(text, answer["stop"])]
        else:
            pass
        return result
