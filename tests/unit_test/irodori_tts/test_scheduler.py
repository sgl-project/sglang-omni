# SPDX-License-Identifier: Apache-2.0
"""The generation scheduler runs a split text whole when it fits one pass, else as chunks returned together."""

from __future__ import annotations

import dataclasses
import weakref

import pytest
import torch

from sglang_omni.models.irodori_tts.generator import EncodedBatch, GeneratedSpeech
from sglang_omni.models.irodori_tts.model import Conditions
from sglang_omni.models.irodori_tts.request import (
    GenerationParameters,
    IrodoriRequest,
    IrodoriUtterance,
)
from sglang_omni.models.irodori_tts.sampler import FlowBatcher, FlowRequest
from sglang_omni.models.irodori_tts.scheduler import (
    IrodoriGenerationScheduler,
    UtteranceState,
)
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


@pytest.mark.parametrize(
    ("one_pass_max_frames", "clip_frames"), [(30, [20]), (10, [15, 15])]
)
def test_a_whole_text_runs_in_one_pass_only_when_its_estimate_fits(
    monkeypatch: pytest.MonkeyPatch, one_pass_max_frames: int, clip_frames: list[int]
) -> None:
    model = tiny_model()
    generator = generator_for(model)

    def predict_frames(
        conditions: Conditions, host_ids: torch.Tensor, host_mask: torch.Tensor
    ) -> torch.Tensor:
        return conditions.text.new_full((host_ids.shape[0],), 20.0)

    monkeypatch.setattr(model, "predict_frames", predict_frames)
    scheduler = IrodoriGenerationScheduler(
        generator,
        FlowBatcher(model=model, max_requests=4, device=CPU, graph_max_row_frames=0),
        CPU,
        max_admit_requests=4,
    )
    chunks = [
        request([1, 20 + index, 21], seconds=0.6, seed=index) for index in range(2)
    ]
    whole = dataclasses.replace(
        request([1, 20, 21, 21, 21], seconds=0.6, seed=0),
        parameters=GenerationParameters(),
        one_pass_max_frames=one_pass_max_frames,
    )
    payload = StagePayload(
        request_id="r",
        request=OmniRequest(inputs="", params={}),
        data=IrodoriUtterance(chunks=chunks, whole=whole),
    )
    scheduler.accept(IncomingMessage(request_id="r", type="new_request", data=payload))
    while scheduler.utterances:
        scheduler.admit()
        if scheduler.running:
            scheduler.step()
        else:
            pass
    speech = scheduler.outbox.get_nowait().data.data
    assert isinstance(speech, GeneratedSpeech)
    assert [clip.latents.shape[0] for clip in speech.clips] == clip_frames


def test_failed_first_chunk_reports_the_error_and_releases_the_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed voice handoff used to leave the remaining chunks waiting indefinitely."""
    model = tiny_model("meanflow")
    scheduler = IrodoriGenerationScheduler(
        generator_for(model),
        FlowBatcher(model=model, max_requests=2, device=CPU, graph_max_row_frames=0),
        CPU,
        max_admit_requests=2,
    )
    chunk = request([1, 20, 21], seconds=0.6, seed=5, num_steps=1)

    def fail_handoff(
        request_id: str, state: UtteranceState, latents: torch.Tensor
    ) -> None:
        raise RuntimeError("failed to read speech length")

    monkeypatch.setattr(scheduler, "release_anchored_chunks", fail_handoff)
    admit_chunks(scheduler, "story", [chunk, dataclasses.replace(chunk, seed=6)])
    scheduler.advance_running()
    failure = scheduler.outbox.get_nowait()
    assert failure.request_id == "story" and failure.type == "error"
    assert str(failure.data) == "failed to read speech length"
    assert scheduler.outbox.empty()
    assert not scheduler.running and not scheduler.waiting and not scheduler.utterances


def cuda_scheduler(flow_parameterization: str) -> IrodoriGenerationScheduler:
    device = torch.device("cuda")
    model = tiny_model(flow_parameterization).to(device)
    model.fuse()
    generator = generator_for(model)
    generator.device = device
    batcher = FlowBatcher(
        model=model, max_requests=3, device=device, graph_max_row_frames=4096
    )
    return IrodoriGenerationScheduler(generator, batcher, device, max_admit_requests=1)


def admit_chunks(
    scheduler: IrodoriGenerationScheduler, name: str, chunks: list[IrodoriRequest]
) -> None:
    payload = StagePayload(
        request_id=name,
        request=OmniRequest(inputs="", params={}),
        data=IrodoriUtterance(chunks=chunks),
    )
    scheduler.accept(IncomingMessage(request_id=name, type="new_request", data=payload))
    scheduler.admit()


def test_abort_during_preparation_skips_cancelled_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An abort during preparation used to send cancelled chunks to the sampler."""
    model = tiny_model()
    generator = generator_for(model)
    batcher = FlowBatcher(
        model=model, max_requests=2, device=CPU, graph_max_row_frames=0
    )
    scheduler = IrodoriGenerationScheduler(
        generator, batcher, CPU, max_admit_requests=2
    )
    conditions = generator.conditions

    def cancel_during_encoding(requests: list[IrodoriRequest]) -> EncodedBatch:
        scheduler.abort("cancelled")
        return conditions(requests)

    monkeypatch.setattr(generator, "conditions", cancel_during_encoding)
    chunk = request([1, 20, 21], seconds=0.6, seed=5, num_steps=1)
    for name, chunks in [("peer", [chunk]), ("cancelled", [chunk, chunk])]:
        payload = StagePayload(
            request_id=name,
            request=OmniRequest(inputs="", params={}),
            data=IrodoriUtterance(chunks=chunks),
        )
        scheduler.accept(
            IncomingMessage(request_id=name, type="new_request", data=payload)
        )
    scheduler.admit()
    assert len(batcher.active) == 1
    scheduler.step()
    message = scheduler.outbox.get_nowait()
    assert message.type == "result" and message.request_id == "peer"
    assert scheduler.outbox.empty()
    assert not scheduler.utterances and not scheduler.waiting


def test_scheduler_releases_condition_storage_after_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each active chunk kept its original keys and values alive throughout sampling after the pool copied them."""
    model = tiny_model()
    batcher = FlowBatcher(
        model=model, max_requests=2, device=CPU, graph_max_row_frames=0
    )
    scheduler = IrodoriGenerationScheduler(
        generator_for(model), batcher, CPU, max_admit_requests=2
    )
    original_storage: list[weakref.ReferenceType[torch.UntypedStorage]] = []
    admit = batcher.admit

    def track_conditions(requests: list[FlowRequest]) -> None:
        for flow in requests:
            for tensor in (flow.keys, flow.values):
                original_storage.append(weakref.ref(tensor.untyped_storage()))
        admit(requests)

    monkeypatch.setattr(batcher, "admit", track_conditions)
    chunk = request([1, 20, 21], seconds=0.6, seed=5, num_steps=2)
    admit_chunks(scheduler, "first", [chunk])
    scheduler.step()
    admit_chunks(scheduler, "second", [dataclasses.replace(chunk, seed=6)])
    assert len(original_storage) == 4
    assert all(storage() is None for storage in original_storage)
    while batcher.active:
        scheduler.step()
    assert [scheduler.outbox.get_nowait().request_id for _ in range(2)] == [
        "first",
        "second",
    ]


@pytest.mark.accelerator
@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="needs NVIDIA CUDA",
)
@pytest.mark.parametrize("flow_parameterization", ["meanflow", "rf_velocity"])
def test_only_meanflow_advances_during_an_incoming_duration_copy(
    monkeypatch: pytest.MonkeyPatch, flow_parameterization: str
) -> None:
    scheduler = cuda_scheduler(flow_parameterization)
    batcher = scheduler.batcher
    fixed = request([1, 20, 21, 22], seconds=0.6, seed=7, num_steps=4)
    automatic = dataclasses.replace(fixed, parameters=GenerationParameters())
    # note (XXXXRT666): force the pending-copy branch without relying on GPU timing. The copy and final wait are real.
    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    assert scheduler.stream is not None
    scheduler.stream.wait_stream(torch.cuda.current_stream(scheduler.device))
    with torch.cuda.stream(scheduler.stream):
        admit_chunks(scheduler, "first", [fixed])
        scheduler.step()
        admit_chunks(scheduler, "cancelled", [fixed])
        scheduler.abort("cancelled")
        scheduler.drop_aborted()
        assert len(batcher.active) == 1 and batcher.active[0].step == 1
        admit_chunks(scheduler, "second", [automatic])
        assert batcher.active[0].step == (
            2 if flow_parameterization == "meanflow" else 1
        )
        assert batcher.active[1].step == 0
        while scheduler.running:
            scheduler.step()
        first = scheduler.outbox.get_nowait()
        second = scheduler.outbox.get_nowait()
        assert (first.request_id, second.request_id) == ("first", "second")
        assert scheduler.outbox.empty()
        admit_chunks(scheduler, "alone", [automatic])
        while scheduler.running:
            scheduler.step()
        alone = scheduler.outbox.get_nowait()
        torch.testing.assert_close(
            second.data.data.clips[0].latents,
            alone.data.data.clips[0].latents,
            atol=1e-4,
            rtol=1e-4,
        )


@pytest.mark.accelerator
@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="needs NVIDIA CUDA",
)
def test_failed_update_does_not_readmit_a_sibling_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error on the running chunk retires its sibling even when the sibling is being prepared."""
    scheduler = cuda_scheduler("meanflow")
    batcher = scheduler.batcher
    scheduler.generator.reference_cache["voice"] = torch.randn(
        8, batcher.model.config.latent_dim, device=scheduler.device
    )
    chunk = dataclasses.replace(
        request([1, 20, 21], seconds=0.6, seed=5, num_steps=4),
        parameters=GenerationParameters(),
        reference_waveforms=[torch.zeros(16000)],
        reference_fingerprints=["voice"],
    )

    def fail_step() -> None:
        raise RuntimeError("failed MF update")

    monkeypatch.setattr(torch.cuda.Event, "query", lambda self: False)
    monkeypatch.setattr(batcher, "step", fail_step)
    assert scheduler.stream is not None
    scheduler.stream.wait_stream(torch.cuda.current_stream(scheduler.device))
    with torch.cuda.stream(scheduler.stream):
        admit_chunks(scheduler, "split", [chunk, dataclasses.replace(chunk, seed=6)])
        assert len(scheduler.running) == len(scheduler.waiting) == 1
        scheduler.admit()
    failure = scheduler.outbox.get_nowait()
    assert failure.type == "error" and str(failure.data) == "failed MF update"
    assert scheduler.outbox.empty()
    assert not scheduler.running and not scheduler.utterances and not batcher.active
