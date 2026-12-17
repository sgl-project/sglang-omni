# SPDX-License-Identifier: Apache-2.0
"""Admit speech prefill after the last conditioning block arrives."""

from __future__ import annotations

import torch

from sglang_omni.models.minicpm_o.routing import CODE2WAV_STAGE, uses_streaming_speech
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import RequestOutput


class MiniCPMOSpeechTalkerScheduler(OmniScheduler[SGLangARRequestData]):
    def is_request_build_ready(
        self, payload: StagePayload, *, pending_stream_done: bool
    ) -> bool:
        return pending_stream_done or not uses_streaming_speech(payload)


def codec_stream_output(
    request_id: str, request: SGLangARRequestData, output: RequestOutput
) -> list[OutgoingMessage]:
    if output.data is None or not uses_streaming_speech(request.stage_payload):
        return []
    elif request.talker_model_inputs["empty_span"] or request.talker_model_inputs.get(
        "codec_ended"
    ):
        return []
    else:
        pass
    codec_token_id = int(output.data)
    if codec_token_id in request.req.eos_token_ids:
        request.talker_model_inputs["codec_ended"] = True
        return []
    else:
        return [
            OutgoingMessage(
                request_id=request_id,
                type="stream",
                target=CODE2WAV_STAGE,
                data=torch.tensor([codec_token_id]),
                metadata={"modality": "audio_codes", "stream": True},
            )
        ]
