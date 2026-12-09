# SPDX-License-Identifier: Apache-2.0
"""Alignment timing transport and heard-prefix behavior without model weights."""

import asyncio
import json

import httpx
import numpy as np
import pytest

from sglang_omni.models.streaming_cascade.alignment import (
    Alignment,
    AlignmentConfig,
    HeardAudio,
    request_alignment,
)
from sglang_omni.models.streaming_cascade.base import (
    audio_chunk,
    control_chunk,
    text_chunk,
)
from sglang_omni.proto.streams import (
    REPLY_PROGRESS,
    REPLY_SENTENCE,
    REPLY_WORD_TIMING,
    TRUNCATE,
)


@pytest.mark.asyncio
async def test_alignment_client_keeps_legacy_ends_and_drops_invalid_starts():
    def align(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/align"
        assert json.loads(request.content)["text"] == "甲、乙 丙"
        return httpx.Response(
            200,
            json={
                "boundaries": [
                    {"text_end_chars": 1, "audio_end_samples": 10},
                    {
                        "text_start_chars": 2,
                        "text_end_chars": 3,
                        "audio_start_samples": 15,
                        "audio_end_samples": 20,
                    },
                    {
                        "text_start_chars": 4,
                        "text_end_chars": 5,
                        "audio_start_samples": 19,
                        "audio_end_samples": 30,
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(align)) as client:
        boundaries = await request_alignment(
            client,
            "http://aligner/",
            "甲、乙 丙",
            np.zeros(30, dtype=np.float32),
            "Chinese",
        )
    assert [boundary.text_end_chars for boundary in boundaries] == [1, 3, 5]
    assert [boundary.text_start_chars for boundary in boundaries] == [None, 2, None]
    assert [boundary.audio_start_samples for boundary in boundaries] == [None, 15, None]


@pytest.mark.asyncio
async def test_aligned_progress_before_audio_preserves_the_current_sentence():
    alignment = Alignment(
        AlignmentConfig(
            method="asr", heard_asr_url="http://asr", heard_asr_model="test"
        )
    )
    events = []
    jobs = asyncio.Queue()
    timing = control_chunk(
        REPLY_WORD_TIMING,
        turn=1,
        aligned=True,
        text_start=0,
        text_end=3,
        audio_start_ms=50,
        audio_ms=150,
    )
    try:
        for chunk in (
            text_chunk("One two.", 1, "English"),
            control_chunk(REPLY_SENTENCE, turn=1, language="English"),
            timing,
            audio_chunk(np.ones(4800, dtype=np.float32), 24000, 1),
            control_chunk(TRUNCATE, turn=1, t_ms=100),
        ):
            alignment.handle(chunk, events.append, jobs)
        assert len(events) == 1
        assert events[0].payload == {
            "type": REPLY_PROGRESS,
            "text_end": 3,
            "audio_ms": 150.0,
            "aligned": True,
        }
        assert alignment.reply is not None
        assert alignment.reply.start == 0
        assert alignment.reply.word_ends == [(3, 150)]
        job = jobs.get_nowait()
        assert isinstance(job, HeardAudio)
        assert len(job.samples) == 2400
        # The known word end covers this cut, so the ASR service is unnecessary.
        assert await alignment.hear(job) == 0
    finally:
        await alignment.close()
