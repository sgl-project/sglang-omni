# SPDX-License-Identifier: Apache-2.0
"""The generation scheduler runs a split text as chunks and returns them together."""

from __future__ import annotations

import torch

from sglang_omni.models.irodori_tts.generator import GeneratedSpeech
from sglang_omni.models.irodori_tts.request import IrodoriUtterance
from sglang_omni.models.irodori_tts.sampler import FlowBatcher
from sglang_omni.models.irodori_tts.scheduler import IrodoriGenerationScheduler
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from tests.unit_test.irodori_tts.test_sampler import CPU, generator_for, request
from tests.unit_test.irodori_tts.tiny import tiny_model


def test_chunks_without_reference_audio_take_the_first_chunks_voice() -> None:
    model = tiny_model()
    scheduler = IrodoriGenerationScheduler(
        generator_for(model),
        FlowBatcher(model=model, max_requests=4, device=CPU, graph_max_row_frames=0),
        CPU,
        max_admit_requests=4,
    )
    chunks = [
        request([1, 20 + index, 21, 22], seconds=0.6, seed=index, voice_ids=[1, 40, 41])
        for index in range(3)
    ]
    payload = StagePayload(
        request_id="r",
        request=OmniRequest(inputs="", params={}),
        data=IrodoriUtterance(chunks=chunks),
    )
    scheduler.accept(IncomingMessage(request_id="r", type="new_request", data=payload))
    scheduler.admit()
    assert [job.index for job in scheduler.running.values()] == [0]
    while not scheduler.waiting:
        scheduler.step()
    waiting = list(scheduler.waiting)
    assert [job.index for job in waiting] == [1, 2]
    for job in waiting:
        assert job.request.voice_ids is None
        assert job.request.reference_latents is not None
        assert job.request.reference_latents.shape[1] == model.config.latent_dim
    while scheduler.utterances:
        scheduler.admit()
        scheduler.step()
    message = scheduler.outbox.get_nowait()
    assert message.type == "result"
    speech = message.data.data
    assert isinstance(speech, GeneratedSpeech) and len(speech.clips) == 3
    assert all(clip.latents.shape[0] == 15 for clip in speech.clips)
    assert not torch.equal(speech.clips[1].latents, speech.clips[2].latents)
