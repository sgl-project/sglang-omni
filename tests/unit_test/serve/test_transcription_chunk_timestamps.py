# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sglang_omni.serve.transcription_adapters.cohere_asr_v2 import (
    CohereAsrV2TranscriptionAdapter,
)
from sglang_omni.serve.transcription_chunking import ChunkPlan, ChunkSpan
from sglang_omni.serve.transcriptions import (
    assemble_chunked_response,
    transcribe_audio_chunks,
)


class ChunkClient:
    def __init__(self):
        self.requests = []

    async def completion(self, gen_req, *, request_id):
        self.requests.append(gen_req)
        chunk_index = int(request_id.rsplit("-chunk-", 1)[1].split("-")[0])
        return SimpleNamespace(
            text=f"chunk-{chunk_index}",
            finish_reason="stop",
            spec_tokens_details=None,
            no_speech_prob=None,
            language_probability=None,
            words=[{"word": f"word-{chunk_index}", "start": 0.25, "end": 0.5}],
        )


@pytest.mark.asyncio
async def test_chunk_word_timestamps_are_forwarded_offset_and_returned():
    client = ChunkClient()
    plan = ChunkPlan(
        sample_rate=16000,
        duration_s=4.0,
        spans=[
            ChunkSpan(0, 0, 32000, 0.0, 2.0),
            ChunkSpan(1, 32000, 64000, 2.0, 4.0),
        ],
        waveform=np.zeros(64000, dtype=np.float32),
    )
    result = await transcribe_audio_chunks(
        client,
        plan,
        request_id="request",
        model="cohere",
        filename=None,
        language="en",
        prompt=None,
        temperature=0.0,
        repetition_penalty=None,
        max_new_tokens=32,
        max_concurrent=2,
        condition_on_previous_text=False,
        adapter=CohereAsrV2TranscriptionAdapter(),
        transcript_mode="clean",
        return_word_timestamps=True,
    )

    assert [request.extra_params["transcript_mode"] for request in client.requests] == [
        "clean",
        "clean",
    ]
    assert all(
        request.extra_params["return_word_timestamps"] for request in client.requests
    )
    assert result.words == [
        {"word": "word-0", "start": 0.25, "end": 0.5},
        {"word": "word-1", "start": 2.25, "end": 2.5},
    ]

    response = assemble_chunked_response(
        text="chunk-0 chunk-1",
        response_format="verbose_json",
        language="en",
        plan=plan,
        chunk_texts=result.texts,
        architectures=["CohereAsrV2"],
        finish_reason=None,
        words=result.words,
    )
    assert json.loads(response.body)["words"] == result.words
