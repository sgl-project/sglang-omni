# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time
import weakref
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.zonos3.components.codec import (
    EXTERNAL_SAMPLES_PER_FRAME,
    Zonos3CodecDecoder,
)
from sglang_omni.models.zonos3.components.codec_stream import Zonos3DecoderStream
from sglang_omni.models.zonos3.request_builders import Zonos3GenerationResult
from sglang_omni.models.zonos3.stream_steps import (
    DecodeUrgency,
    Zonos3StreamState,
    step_urgency,
)
from sglang_omni.models.zonos3.streaming_vocoder import Zonos3StreamingVocoderScheduler
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.audio_vocoder import CodecSlotSchedule


def build_scheduler(
    live_count: int, final_frames: int
) -> Zonos3StreamingVocoderScheduler:
    decoder = Mock(spec=Zonos3CodecDecoder)
    decoder.to_external_kernel = torch.empty(0)
    scheduler = Zonos3StreamingVocoderScheduler(
        decoder,
        slots=None,
        headroom_gain=1.0,
        initial_chunk_frames=12,
        steady_chunk_frames=16,
        max_step_streams=4,
        max_full_decode_batch=8,
    )
    slots = Mock()
    slots.schedule = CodecSlotSchedule(
        stream_slots=8,
        row_buckets=(1, 2, 4),
        pass_frame_buckets=(16, 32, 48, 64),
    )
    slots.acquire.side_effect = lambda: Zonos3DecoderStream(
        slot=slots.schedule.acquire()
    )
    slots.release.side_effect = lambda stream: slots.schedule.release(stream.slot)
    scheduler.batched_decode.slots = slots
    for i in range(live_count):
        scheduler.stream_states[str(i)] = Zonos3StreamState(
            initial_chunk_frames=12, frame_count=13, code_chunks=[torch.zeros(10, 13)]
        )
    scheduler.stream_states["tail"] = Zonos3StreamState(
        initial_chunk_frames=12,
        frame_count=61,
        emitted_sample_count=60 * EXTERNAL_SAMPLES_PER_FRAME,
        decoder_stream=Zonos3DecoderStream(
            slot=slots.schedule.acquire(), pushed_frame_count=61
        ),
        playback_deadline_seconds=time.monotonic() + 5,
        is_finished=True,
    )
    scheduler.stream_payloads["tail"] = StagePayload(
        request_id="tail",
        request=OmniRequest(inputs="test", params={"stream": True}),
        data=Zonos3GenerationResult(
            codes=torch.zeros(10, final_frames),
            prompt_row_count=12,
            finish_reason="stop",
        ),
    )
    return scheduler


def test_short_final_shares_a_padded_step_without_delaying_live_streams() -> None:
    scheduler = build_scheduler(3, 68)
    decode = Mock(
        side_effect=lambda prefixes, ranges, **kwargs: [
            torch.ones(stop - start) for start, stop in ranges
        ]
    )
    scheduler.batched_decode.decode_waveforms = decode
    scheduler.run_ready_step()
    assert (
        decode.call_args.args[1]
        == [(60 * EXTERNAL_SAMPLES_PER_FRAME, 68 * EXTERNAL_SAMPLES_PER_FRAME)]
        + [(0, 12 * EXTERNAL_SAMPLES_PER_FRAME)] * 3
    )
    assert "tail" not in scheduler.stream_states
    assert len(scheduler.batched_decode.slots.schedule.free_slots) == 5
    assert all(
        state.emitted_sample_count == 12 * EXTERNAL_SAMPLES_PER_FRAME
        for state in scheduler.stream_states.values()
    )
    messages = [scheduler.outbox.get_nowait() for _ in range(5)]
    assert scheduler.outbox.empty()
    assert sorted(m.request_id for m in messages if m.type == "stream") == [
        "0",
        "1",
        "2",
        "tail",
    ]
    assert [(m.request_id, m.type) for m in messages if m.request_id == "tail"] == [
        ("tail", "stream"),
        ("tail", "result"),
    ]


@pytest.mark.parametrize(("live_count", "final_frames"), [(2, 68), (4, 68), (3, 77)])
def test_buffered_final_cannot_grow_a_live_step(
    live_count: int, final_frames: int
) -> None:
    scheduler = build_scheduler(live_count, final_frames)
    assert [key for key, _ in scheduler.select_step_participants()] == [
        str(i) for i in range(live_count)
    ]


def test_no_padding_when_live_rows_need_the_prefix_decoder() -> None:
    scheduler = build_scheduler(3, 68)
    for _ in range(5):
        scheduler.batched_decode.slots.schedule.acquire()
    assert [key for key, _ in scheduler.select_step_participants()] == ["0", "1", "2"]


def test_final_cannot_displace_a_due_stream_in_another_length_group() -> None:
    scheduler = build_scheduler(3, 76)
    live = scheduler.stream_states["0"]
    live.frame_count = 141
    live.decoder_stream = Zonos3DecoderStream(slot=3, pushed_frame_count=125)
    live.emitted_sample_count = 124 * EXTERNAL_SAMPLES_PER_FRAME
    live.playback_deadline_seconds = time.monotonic()
    tail = scheduler.stream_states["tail"]
    tail.frame_count = 76
    assert [key for key, _ in scheduler.select_step_participants()] == ["0", "1", "2"]


def test_session_final_keeps_its_own_flush() -> None:
    scheduler = build_scheduler(3, 68)
    scheduler.session_appends["tail"] = Mock()
    assert [key for key, _ in scheduler.select_step_participants()] == ["0", "1", "2"]


def test_due_final_still_leads_even_when_the_live_step_is_full() -> None:
    scheduler = build_scheduler(4, 128)
    scheduler.stream_states["tail"].playback_deadline_seconds = time.monotonic()
    assert [key for key, _ in scheduler.select_step_participants()] == ["tail"]


def test_failed_final_leaves_live_streams_ready_for_retry() -> None:
    scheduler = build_scheduler(3, 68)
    scheduler.batched_decode.decode_waveforms = Mock(side_effect=RuntimeError("failed"))
    scheduler.run_ready_step()
    error = scheduler.outbox.get_nowait()
    assert (error.request_id, error.type) == ("tail", "error")
    assert scheduler.outbox.empty()
    assert [key for key, _ in scheduler.select_step_participants()] == ["0", "1", "2"]
    assert all(
        state.emitted_sample_count == 0 for state in scheduler.stream_states.values()
    )
    scheduler.batched_decode.decode_waveforms = Mock(
        return_value=[torch.ones(12 * EXTERNAL_SAMPLES_PER_FRAME)] * 3
    )
    scheduler.run_ready_step()
    assert [scheduler.outbox.get_nowait().request_id for _ in range(3)] == [
        "0",
        "1",
        "2",
    ]
    assert scheduler.outbox.empty()


def test_slotted_stream_releases_codes_and_retries_only_unpushed_frames() -> None:
    """A live stream kept every input frame after its decoder slot consumed it."""
    scheduler = build_scheduler(1, 68)
    state = scheduler.stream_states["0"]
    participants = [("0", state)]
    pushed = []
    storage = []

    def advance(streams: list[Zonos3DecoderStream], codes: list[torch.Tensor]) -> None:
        [stream] = streams
        [frames] = codes
        storage.append(weakref.ref(frames.untyped_storage()))
        if stream.pushed_frame_count == 13:
            pushed.append(frames[:, :5].clone())
            stream.pushed_frame_count += 5
            raise RuntimeError("interrupted slot pass")
        else:
            pushed.append(frames.clone())
            stream.pushed_frame_count += frames.shape[1]

    scheduler.batched_decode.slots.advance = advance
    scheduler.batched_decode.synthesize_streams = Mock(
        side_effect=lambda streams, ranges: [
            torch.ones(stop - start) for start, stop in ranges
        ]
    )
    scheduler.run_step(participants, scheduler.build_step_plan(participants))
    assert storage[0]() is None

    following = torch.arange(160, dtype=torch.float32).reshape(10, 16)
    scheduler.ingest("0", state, following.clone())
    plan = scheduler.build_step_plan(participants)
    with pytest.raises(RuntimeError, match="interrupted slot pass"):
        scheduler.run_step(participants, plan)
    scheduler.run_step(participants, plan)
    torch.testing.assert_close(torch.cat(pushed[1:], dim=1), following)
    assert all(reference() is None for reference in storage)


def test_retry_with_saved_spectra_does_not_have_a_spare_trunk_row() -> None:
    scheduler = build_scheduler(3, 68)
    scheduler.stream_states["0"].decoder_stream = Zonos3DecoderStream(
        slot=scheduler.batched_decode.slots.schedule.acquire(), pushed_frame_count=13
    )
    assert [key for key, _ in scheduler.select_step_participants()] == ["0", "1", "2"]


def test_full_batch_preserves_text_and_zero_frame_rows_in_order() -> None:
    scheduler = build_scheduler(0, 1)
    payloads = [
        StagePayload(
            request_id=str(row),
            request=OmniRequest(inputs="test"),
            data=Zonos3GenerationResult(
                codes=torch.zeros(10, frames, dtype=torch.long),
                text=text,
                prompt_row_count=12,
                finish_reason="stop",
            ),
        )
        for row, (frames, text) in enumerate(
            [(2, None), (0, "hello"), (0, None), (1, None)]
        )
    ]
    decode = Mock(
        return_value=[
            torch.ones(2 * EXTERNAL_SAMPLES_PER_FRAME),
            torch.ones(EXTERNAL_SAMPLES_PER_FRAME),
        ]
    )
    scheduler.batched_decode.decode_waveforms = decode
    results = scheduler.decode_full_batch(payloads)
    assert [output.request_id for output in results] == ["0", "1", "2", "3"]
    assert decode.call_args.args[1] == [
        (0, 2 * EXTERNAL_SAMPLES_PER_FRAME),
        (0, EXTERNAL_SAMPLES_PER_FRAME),
    ]
    assert results[0].data["audio_waveform_shape"] == [2 * EXTERNAL_SAMPLES_PER_FRAME]
    assert results[1].data["text"] == "hello"
    assert "audio_waveform" not in results[1].data
    assert results[2].data["audio_waveform"] == bytes(4 * EXTERNAL_SAMPLES_PER_FRAME)
    assert results[3].data["audio_waveform_shape"] == [EXTERNAL_SAMPLES_PER_FRAME]


def test_aged_final_precedes_new_audio_but_never_a_stream_running_dry() -> None:
    scheduler = build_scheduler(4, 128)
    tail = scheduler.stream_states["tail"]
    tail.emitted_sample_count = 90 * EXTERNAL_SAMPLES_PER_FRAME
    tail.frame_count = 93
    tail.decoder_stream.pushed_frame_count = 93
    tail.playback_deadline_seconds = time.monotonic() + 3
    assert [key for key, _ in scheduler.select_step_participants()] == ["tail"]

    live = scheduler.stream_states["0"]
    live.emitted_sample_count = 12 * EXTERNAL_SAMPLES_PER_FRAME
    live.frame_count = 29
    live.playback_deadline_seconds = time.monotonic() + 0.1
    assert scheduler.select_step_participants()[0][0] == "0"


def test_aging_only_promotes_a_finished_stream_after_playback() -> None:
    state = Zonos3StreamState(
        is_finished=True,
        emitted_sample_count=90 * EXTERNAL_SAMPLES_PER_FRAME,
        playback_deadline_seconds=16.0,
    )
    assert step_urgency(state, 12.3) == (DecodeUrgency.BUFFERED, 16.0)
    assert step_urgency(state, 12.5) == (DecodeUrgency.AGED_FINAL, 10.0)
    assert step_urgency(state, 15.8) == (DecodeUrgency.DUE, 16.0)
    assert state.playback_deadline_seconds == 16.0
    state.is_finished = False
    assert step_urgency(state, 12.5) == (DecodeUrgency.BUFFERED, 16.0)
