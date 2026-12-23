# SPDX-License-Identifier: Apache-2.0
"""Talker decode lookahead: a launch queues feedback, its resolve sends the codec
rows, and a request that finished on the step before sends no row past EOS."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.qwen3_omni.components.code2wav_scheduler import (
    Code2WavScheduler,
)
from sglang_omni.models.qwen3_omni.components.talker import (
    Qwen3OmniTalker,
    decoded_token_count,
)
from sglang_omni.models.qwen3_omni.talker_model_runner import (
    QwenTalkerModelRunner,
    TalkerLaunchBuffer,
)
from tests.unit_test.fixtures.qwen_fakes import FakeCode2WavModel, RecordingOutbox
from tests.unit_test.qwen3_omni.test_talker import talker_prep_req, talker_seed_self


def make_code2wav() -> Code2WavScheduler:
    return Code2WavScheduler(
        FakeCode2WavModel(total_upsample=2),
        device="cpu",
        stream_chunk_size=2,
        left_context_size=1,
        sample_rate=24000,
        enable_output_overlap=True,
    )


def make_runner(coalesce: int, *, early_frames: int = 0) -> QwenTalkerModelRunner:
    runner = object.__new__(QwenTalkerModelRunner)
    runner.async_enabled = True
    runner.feedback_enabled = True
    runner.code2wav_target = "code2wav"
    runner.code2wav_in_process = False
    runner.codec_coalesce_frames = coalesce
    runner.codec_coalesce_early_frames = early_frames
    runner.codec_coalesce_first_frames = 0
    runner.unresolved_decode_rows = None
    runner.outbox = RecordingOutbox()
    runner.stage_token_ids = lambda result, ids: None
    runner.model = SimpleNamespace(
        output_codes=torch.zeros(1, 2, dtype=torch.long),
        output_embeds=torch.zeros(1, 4),
        sampled_token_ids=torch.zeros(1, dtype=torch.long),
    )
    return runner


def make_request(rid: str = "r0") -> SimpleNamespace:
    req = SimpleNamespace(rid=rid, finished_flag=False, is_retracted=False)
    req.finished = lambda: req.finished_flag
    data = SimpleNamespace(
        pending_feedback_queue=deque(),
        pending_codec_rows=[],
        codec_first_flush_done=False,
        codec_frames_seen=0,
        stage_payload=None,
        finish_reason=None,
        req=req,
    )
    return SimpleNamespace(data=data)


def batch_of(*requests) -> SimpleNamespace:
    return SimpleNamespace(reqs=[request.data.req for request in requests])


def decode_step(runner, step: int, *, first_code: int | None = None) -> list[int]:
    """Write the codec row and feedback row a decode step leaves on the device."""
    row = [step if first_code is None else first_code, 10 * step]
    runner.model.output_codes[0] = torch.tensor(row)
    runner.model.output_embeds[0] = float(step)
    return row


def launch(runner, request) -> TalkerLaunchBuffer:
    return runner.post_decode_launch(SimpleNamespace(), None, [request])


def resolve(runner, launch_buf, request) -> None:
    runner.post_decode_resolve(launch_buf, None, None, batch_of(request), [request])


def sent_rows(runner) -> list[list[int]]:
    rows = []
    for message in runner.outbox.sent:
        data = message.data
        rows += [data.tolist()] if data.ndim == 1 else data.tolist()
    return rows


@pytest.mark.parametrize("coalesce, early_frames", [(1, 0), (3, 0), (3, 2)])
def test_launch_then_resolve_sends_what_post_decode_sends(coalesce, early_frames):
    sync_runner = make_runner(coalesce, early_frames=early_frames)
    sync_request = make_request()
    for step in range(1, 8):
        decode_step(sync_runner, step)
        sync_runner.emit_code_chunks_and_feedback(
            schedule_batch=batch_of(sync_request), requests=[sync_request]
        )

    runner = make_runner(coalesce, early_frames=early_frames)
    request = make_request()
    in_flight = None
    for step in range(1, 8):
        decode_step(runner, step)
        launched = launch(runner, request)
        if in_flight is not None:
            resolve(runner, in_flight, request)
        else:
            pass
        in_flight = launched
    resolve(runner, in_flight, request)

    assert [m.data.tolist() for m in runner.outbox.sent] == [
        m.data.tolist() for m in sync_runner.outbox.sent
    ]
    assert [r.tolist() for r in request.data.pending_codec_rows] == [
        r.tolist() for r in sync_request.data.pending_codec_rows
    ]
    assert [r.tolist() for r in request.data.pending_feedback_queue] == [
        r.tolist() for r in sync_request.data.pending_feedback_queue
    ]


def test_launch_queues_feedback_and_sends_no_codes() -> None:
    runner = make_runner(coalesce=1)
    request = make_request()
    decode_step(runner, 1)
    launched = launch(runner, request)

    assert runner.outbox.sent == []
    assert [r.tolist() for r in request.data.pending_feedback_queue] == [[1.0] * 4]
    assert runner.unresolved_decode_rows == {"r0": 0}
    assert launched.unresolved_rows is runner.unresolved_decode_rows


@pytest.mark.parametrize("ended", ["finished", "retracted"])
def test_resolve_skips_a_request_that_ended_on_the_step_before(ended) -> None:
    runner = make_runner(coalesce=1)
    request = make_request()
    decode_step(runner, 1)
    launched = launch(runner, request)
    if ended == "finished":
        request.data.req.finished_flag = True
    else:
        request.data.req.is_retracted = True
    resolve(runner, launched, request)

    assert runner.outbox.sent == []
    assert request.data.pending_codec_rows == []


@pytest.mark.parametrize("coalesce", [1, 4])
def test_finish_with_a_step_in_flight_decodes_up_to_eos(coalesce) -> None:
    """Step 6 samples EOS; step 7 launched before step 6 resolved."""
    code2wav = make_code2wav()
    runner = make_runner(coalesce)
    request = make_request()
    rows, in_flight = [], None
    for step in range(1, 8):
        eos = code2wav.codec_eos_token_id if step == 6 else None
        rows.append(decode_step(runner, step, first_code=eos))
        launched = launch(runner, request)
        if in_flight is not None:
            resolve(runner, in_flight, request)
        else:
            pass
        in_flight = launched
    # Resolving step 6 finishes the request, before step 7 resolves.
    request.data.req.finished_flag = True
    runner.on_request_finished("r0", request.data)
    resolve(runner, in_flight, request)

    state = code2wav.create_stream_state("r0")
    for message in runner.outbox.sent:
        code2wav.ingest("r0", state, message.data)
    code2wav.decode_delta("r0", state, is_final=True)

    assert rows[6] not in sent_rows(runner)
    assert [chunk.tolist() for chunk in state.chunks] == rows[:5]


def eligibility_batch(output_lens: list[int], max_new_tokens: int | None):
    reqs = [
        SimpleNamespace(
            output_ids=[0] * n,
            sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        )
        for n in output_lens
    ]
    return SimpleNamespace(reqs=reqs)


@pytest.mark.parametrize(
    "async_enabled, feedback_enabled, lens, limit, eligible",
    [
        (True, True, [3, 10], 100, True),
        (True, True, [3, 10], None, True),
        (True, True, [3, 98], 100, False),
        (False, True, [3, 10], 100, False),
        (True, False, [3, 10], 100, False),
    ],
)
def test_lookahead_eligible(async_enabled, feedback_enabled, lens, limit, eligible):
    runner = make_runner(coalesce=1)
    runner.async_enabled = async_enabled
    runner.feedback_enabled = feedback_enabled
    assert runner.lookahead_eligible(eligibility_batch(lens, limit)) is eligible


def test_resolve_clears_only_its_own_rows() -> None:
    runner = make_runner(coalesce=1)
    request = make_request()
    decode_step(runner, 1)
    older = launch(runner, request)
    newer = launch(runner, request)
    resolve(runner, older, request)
    assert runner.unresolved_decode_rows is newer.unresolved_rows
    resolve(runner, newer, request)
    assert runner.unresolved_decode_rows is None


def test_decoded_token_count_includes_the_unresolved_token() -> None:
    req = SimpleNamespace(rid="a", output_ids=[1, 2])
    assert decoded_token_count(req, None) == 2
    assert decoded_token_count(req, {"b": 0}) == 2
    assert decoded_token_count(req, {"a": 0}) == 3


def test_reuse_counts_the_in_flight_token_once() -> None:
    fake = talker_seed_self()
    requests = [
        talker_prep_req("a", penalty=1.5, output_ids=[2]),
        talker_prep_req("b", penalty=1.5, output_ids=[4]),
    ]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests)
    fake.sampling_temperatures[0, 0] = 123.0

    # The next launch runs before the step above resolves: the same
    # output_ids and one token in flight per row, so the buffers are reused.
    unresolved = {"a": 0, "b": 1}
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == 123.0

    # One step later the older in-flight token has resolved: reused again.
    for request in requests:
        request.data.req.output_ids.append(5)
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == 123.0

    # A row whose history grew by more than one token rebuilds the buffers.
    requests[0].data.req.output_ids += [6, 7]
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, unresolved)
    assert float(fake.sampling_temperatures[0, 0]) == pytest.approx(0.8)


def test_rebuild_masks_the_in_flight_token() -> None:
    fake = talker_seed_self(vocab=8)
    requests = [talker_prep_req("a", penalty=1.5, output_ids=[2])]
    fake.sampled_token_ids[0] = 6
    Qwen3OmniTalker.prepare_decode_buffers(fake, requests, {"a": 0})

    assert fake.repetition_mask[0].nonzero().flatten().tolist() == [2, 6]
