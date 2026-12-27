# SPDX-License-Identifier: Apache-2.0
"""ZONOS2 streaming-vocoder correctness tests (CPU-only, DAC mocked).

Regression coverage for the streaming emit-coalescing / tail-truncation class of
bug (PR #779): the streamed audio must reach the SAME aligned length as the
one-shot decode (after EOS trimming), at every emit chunk size, AND even when a
tail batch was never streamed -- on_stream_done must top the OLA decoder up
from the full code sequence (audio_codes) before the flush.

The DAC is mocked with a deterministic decode: each aligned frame becomes its
codebook-0 value repeated DAC_HOP_LENGTH times. So the streamed waveform is a
direct fingerprint of which frames were decoded -- a missing, duplicated, or
reordered tail is detectable by length and (with overlap=0) by content.
"""

from __future__ import annotations

import queue
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.zonos2 import callbacks
from sglang_omni.models.zonos2.components import streaming_vocoder
from sglang_omni.models.zonos2.components.streaming_vocoder import (
    _STREAM_INITIAL_CHUNK_FRAMES,
    DAC_HOP_LENGTH,
    Zonos2StreamingVocoderScheduler,
)
from sglang_omni.models.zonos2.payload_types import (
    N_CODEBOOKS,
    ZONOS2_SAMPLE_RATE,
    Zonos2State,
)
from sglang_omni.models.zonos2.request_builders import build_zonos2_stream_metadata
from sglang_omni.models.zonos2.streaming_contract import (
    DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.streaming_vocoder import INITIAL_CODEC_CHUNK_FRAMES_PARAM

HOP = DAC_HOP_LENGTH
WITHHOLD = N_CODEBOOKS - 1  # trailing delay/flush rows trimmed before decode


def fake_decode(codes, eos_frame=None):
    """Deterministic stand-in for the DAC: codebook-0 of each aligned frame,
    repeated HOP times. Mirrors the real decode's length contract (drop the
    trailing WITHHOLD rows, cap at eos_frame). Column 0 is delay-0 so it is
    unchanged by shear_up -- a faithful fingerprint of the kept frames."""
    c = codes if codes.ndim == 2 else codes[0]
    valid = c.shape[0] - WITHHOLD
    if eos_frame is not None:
        valid = min(valid, max(0, int(eos_frame)))
    if valid <= 0:
        return torch.zeros(0, dtype=torch.float32)
    return c[:valid, 0].to(torch.float32).repeat_interleave(HOP)


class FakeDAC:
    def decode(self, codes, eos_frame=None):
        return fake_decode(codes, eos_frame)


@pytest.fixture(autouse=True)
def mock_dac(monkeypatch):
    fake = FakeDAC()
    monkeypatch.setattr(streaming_vocoder, "get_vocoder", lambda device: fake)
    monkeypatch.setattr(
        streaming_vocoder,
        "decode_to_pcm",
        lambda codes, eos_frame=None, device="cpu": fake_decode(
            torch.as_tensor(codes), eos_frame
        ),
    )


def make_scheduler(steady=32, initial=5, overlap=2):
    return Zonos2StreamingVocoderScheduler(
        device="cpu",
        compute_fn=None,
        batch_compute_fn=None,
        steady_chunk_frames=steady,
        initial_chunk_frames=initial,
        overlap_frames=overlap,
    )


def test_model_default_initial_chunk_is_continuity_safe():
    sch = Zonos2StreamingVocoderScheduler(device="cpu")
    assert sch.default_initial_chunk_frames == _STREAM_INITIAL_CHUNK_FRAMES == 40


def test_request_initial_chunk_zero_overrides_model_default():
    sch = Zonos2StreamingVocoderScheduler(device="cpu")
    state = sch.create_stream_state("req")
    sch.latch_stream_contract(
        "req",
        state,
        {INITIAL_CODEC_CHUNK_FRAMES_PARAM: 0},
        origin="metadata",
    )
    assert state.initial_chunk_frames == 0


def test_default_producer_flush_immediately_unlocks_first_vocoder_chunk():
    payload = StagePayload(
        request_id="req",
        request=OmniRequest(inputs="", params={"stream": True}),
        data={},
    )
    metadata = build_zonos2_stream_metadata(payload, n_codebooks=N_CODEBOOKS)
    data = SimpleNamespace(
        req=SimpleNamespace(finished=lambda: False, is_retracted=False),
        output_codes=list(make_codes(DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS - 1)),
        stream_metadata=metadata,
        _stream_emit_idx=0,
    )
    runner = SimpleNamespace(
        outbox=queue.Queue(),
        stream_emit_chunk_frames=32,
        stream_emit_first_chunk_frames=DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS,
    )
    scheduler_output = SimpleNamespace(
        requests=[SimpleNamespace(request_id="req", data=data)]
    )

    callbacks.extract_zonos2_output(runner, None, scheduler_output, None)
    with pytest.raises(queue.Empty):
        runner.outbox.get_nowait()

    data.output_codes.append(make_codes(1)[0])
    callbacks.extract_zonos2_output(runner, None, scheduler_output, None)
    producer_message = runner.outbox.get_nowait()
    assert producer_message.data.shape == (
        DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS,
        N_CODEBOOKS,
    )

    scheduler = Zonos2StreamingVocoderScheduler(device="cpu")
    scheduler.stream_payloads["req"] = make_payload(
        producer_message.data,
        eos_frame=DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS - WITHHOLD,
    )
    audio_messages = scheduler.on_stream_chunk(
        "req",
        StreamItem(
            chunk_id=0,
            data=producer_message.data,
            from_stage="tts_engine",
            metadata=producer_message.metadata,
        ),
    )

    assert len(audio_messages) == 1
    assert audio_messages[0].type == "stream"
    assert (
        np.frombuffer(audio_messages[0].data["audio_waveform"], dtype=np.float32).size
        > 0
    )


def run_producer_callback(
    *,
    request_params: dict,
    configured_first_rows: int,
    generated_rows: int,
) -> queue.Queue:
    payload = StagePayload(
        request_id="req",
        request=OmniRequest(inputs="", params=request_params),
        data={},
    )
    data = SimpleNamespace(
        req=SimpleNamespace(finished=lambda: False, is_retracted=False),
        output_codes=list(make_codes(generated_rows)),
        stream_metadata=build_zonos2_stream_metadata(payload, n_codebooks=N_CODEBOOKS),
        _stream_emit_idx=0,
    )
    outbox = queue.Queue()
    runner = SimpleNamespace(
        outbox=outbox,
        stream_emit_chunk_frames=32,
        stream_emit_first_chunk_frames=configured_first_rows,
    )
    callbacks.extract_zonos2_output(
        runner,
        None,
        SimpleNamespace(
            requests=[SimpleNamespace(request_id=payload.request_id, data=data)]
        ),
        None,
    )
    return outbox


@pytest.mark.parametrize(
    ("configured_first_rows", "expected_flush_rows"),
    [(0, 32), (100, 100)],
)
def test_missing_request_override_honors_configured_producer_boundary(
    configured_first_rows: int,
    expected_flush_rows: int,
) -> None:
    before = run_producer_callback(
        request_params={"stream": True},
        configured_first_rows=configured_first_rows,
        generated_rows=expected_flush_rows - 1,
    )
    assert before.empty()

    at_boundary = run_producer_callback(
        request_params={"stream": True},
        configured_first_rows=configured_first_rows,
        generated_rows=expected_flush_rows,
    )
    assert at_boundary.get_nowait().data.shape == (
        expected_flush_rows,
        N_CODEBOOKS,
    )


@pytest.mark.parametrize(
    ("request_override", "expected_flush_rows"),
    [(0, DEFAULT_ZONOS2_PRODUCER_FIRST_FLUSH_ROWS), (5, 23)],
)
def test_request_override_wins_over_configured_producer_boundary(
    request_override: int,
    expected_flush_rows: int,
) -> None:
    request_params = {
        "stream": True,
        INITIAL_CODEC_CHUNK_FRAMES_PARAM: request_override,
    }
    before = run_producer_callback(
        request_params=request_params,
        configured_first_rows=100,
        generated_rows=expected_flush_rows - 1,
    )
    assert before.empty()

    at_boundary = run_producer_callback(
        request_params=request_params,
        configured_first_rows=100,
        generated_rows=expected_flush_rows,
    )
    assert at_boundary.get_nowait().data.shape == (
        expected_flush_rows,
        N_CODEBOOKS,
    )


def make_codes(n_frames: int) -> torch.Tensor:
    """Delayed [T, 9] rows; codebook-0 = frame index so the decoded waveform
    fingerprints which frames survived."""
    c = torch.zeros((n_frames, N_CODEBOOKS), dtype=torch.long)
    c[:, 0] = torch.arange(n_frames)
    return c


def make_payload(codes: torch.Tensor, eos_frame: int, rid="req") -> StagePayload:
    state = Zonos2State(
        audio_codes=codes.clone(),
        eos_frame=eos_frame,
        sample_rate=ZONOS2_SAMPLE_RATE,
        prompt_tokens=1,
        completion_tokens=int(codes.shape[0]),
    )
    return StagePayload(
        request_id=rid,
        request=OmniRequest(inputs="", params={"stream": True}),
        data=state.to_dict(),
    )


def make_meta() -> dict[str, object]:
    return {"stream": True, "modality": "audio_codes", "n_codebooks": N_CODEBOOKS}


def pcm_from_messages(messages, rid) -> np.ndarray:
    chunks = []
    for m in messages:
        if getattr(m, "type", None) == "stream" and m.request_id == rid:
            d = m.data
            chunks.append(np.frombuffer(d["audio_waveform"], dtype=np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def drive(sch, codes, eos_frame, *, emit, rid="req", stream_first_n=None):
    """Feed codes to the vocoder in coalesced batches of emit rows, then
    finish. stream_first_n streams only the first N rows (simulating a dropped
    tail) while the terminal payload still carries the full audio_codes."""
    sch.stream_payloads[rid] = make_payload(codes, eos_frame, rid)
    meta = make_meta()
    fed = codes if stream_first_n is None else codes[:stream_first_n]
    msgs = []
    cid = 0
    i = 0
    while i < fed.shape[0]:
        batch = fed[i : i + emit]
        msgs += sch.on_stream_chunk(
            rid,
            StreamItem(
                chunk_id=cid, data=batch.clone(), from_stage="tts_engine", metadata=meta
            ),
        )
        i += emit
        cid += 1
    msgs += sch.on_stream_done(rid)
    return pcm_from_messages(msgs, rid)


def aligned_len(codes, eos_frame):
    valid = min(codes.shape[0] - WITHHOLD, eos_frame)
    return max(0, valid) * HOP


# --- length alignment: streamed == one-shot aligned length, every emit size ---


@pytest.mark.parametrize("emit", [1, 8, 16, 32, 48])
def test_length_alignment_across_emit_sizes(emit):
    codes = make_codes(220)
    eos = 200  # < 220 - WITHHOLD, so reference = 200 frames
    sch = make_scheduler(steady=32, initial=5, overlap=2)
    pcm = drive(sch, codes, eos, emit=emit)
    assert len(pcm) == aligned_len(codes, eos)


# --- the bug regression: on_stream_done tops up a dropped/held tail ---


@pytest.mark.parametrize("emit", [16, 32])
def test_on_stream_done_tops_up_dropped_tail(emit):
    """If a tail batch was never streamed (held/dropped under coalescing or
    retraction), on_stream_done must recover it from audio_codes so the output
    is NOT truncated. Without the top-up this returns ~half length."""
    codes = make_codes(260)
    eos = 240
    sch = make_scheduler(steady=32, initial=5, overlap=2)
    pcm = drive(sch, codes, eos, emit=emit, stream_first_n=120)  # drop ~half the tail
    assert len(pcm) == aligned_len(codes, eos)


def test_stream_releases_consumed_codes_before_recovering_a_missing_tail() -> None:
    """A live stream retained every input batch even after its last overlap was emitted."""
    scheduler = make_scheduler(steady=32, initial=32, overlap=2)
    codes = make_codes(260)
    eos_frame = 240
    scheduler.stream_payloads["req"] = make_payload(codes, eos_frame)
    first_batch = codes[:64].clone()
    first_storage = weakref.ref(first_batch.untyped_storage())
    messages = scheduler.on_stream_chunk(
        "req",
        StreamItem(
            chunk_id=0, data=first_batch, from_stage="tts_engine", metadata=make_meta()
        ),
    )
    del first_batch
    messages.extend(
        scheduler.on_stream_chunk(
            "req",
            StreamItem(
                chunk_id=1,
                data=codes[64:160].clone(),
                from_stage="tts_engine",
                metadata=make_meta(),
            ),
        )
    )
    assert first_storage() is None
    messages.extend(scheduler.on_stream_done("req"))
    np.testing.assert_allclose(
        pcm_from_messages(messages, "req"),
        fake_decode(codes, eos_frame).numpy(),
        rtol=np.finfo(np.float32).eps,
    )


def test_nothing_streamed_falls_back_to_full_decode():
    """No chunks streamed at all (slot-starved) -> on_stream_done still emits the
    full aligned audio."""
    codes = make_codes(120)
    eos = 100
    sch = make_scheduler(steady=32, initial=5, overlap=2)
    pcm = drive(sch, codes, eos, emit=32, stream_first_n=0)
    assert len(pcm) == aligned_len(codes, eos)


# --- content integrity (overlap=0 => exact concatenation, no cross-fade) ---


@pytest.mark.parametrize("emit", [1, 16, 32])
def test_content_no_missing_or_reordered_frames(emit):
    codes = make_codes(160)
    eos = 140
    sch = make_scheduler(steady=32, initial=5, overlap=0)
    pcm = drive(sch, codes, eos, emit=emit)
    expected = np.repeat(np.arange(eos, dtype=np.float32), HOP)
    np.testing.assert_array_equal(pcm, expected)


# --- edge cases ---


def test_short_utterance_below_emit_size():
    """Utterance shorter than the emit chunk: nothing hits a steady emit, the
    whole thing rides the finish flush + top-up."""
    codes = make_codes(20)  # < emit=32
    eos = 12
    sch = make_scheduler(steady=32, initial=5, overlap=2)
    pcm = drive(sch, codes, eos, emit=32)
    assert len(pcm) == aligned_len(codes, eos)


@pytest.mark.parametrize("eos", [31, 32, 33, 64, 65])
def test_eos_near_chunk_boundary(eos):
    # eos_frame sits ~10 frames before the end (the real post-EOS countdown), so
    # it falls inside the steady decoder's held-back tail and the flush emits
    # exactly up to eos -- regardless of where eos lands vs the 32-frame boundary.
    codes = make_codes(eos + 10)
    sch = make_scheduler(steady=32, initial=5, overlap=2)
    pcm = drive(sch, codes, eos, emit=32)
    assert len(pcm) == aligned_len(codes, eos)


@pytest.mark.parametrize("payload_first", [False, True])
def test_final_payload_recovers_tail_after_early_eos(payload_first):
    codes = make_codes(32)
    eos = 24
    scheduler = make_scheduler(steady=32, initial=5, overlap=0)
    payload = make_payload(codes, eos)
    if payload_first:
        scheduler.handle_streaming_new_request("req", payload)
    scheduler.handle_stream_chunk(
        "req",
        StreamItem(
            chunk_id=0, data=codes[:16], from_stage="tts_engine", metadata=make_meta()
        ),
    )
    scheduler.handle_stream_done("req")
    if not payload_first:
        # Note (wenyao): EOS cannot recover missing code rows without the payload.
        scheduler.handle_stream_done("req")
        scheduler.handle_streaming_new_request("req", payload)
    messages = []
    while not scheduler.outbox.empty():
        messages.append(scheduler.outbox.get_nowait())
    np.testing.assert_array_equal(
        pcm_from_messages(messages, "req"), fake_decode(codes, eos).numpy()
    )
    assert sum(message.type == "result" for message in messages) == 1
    assert scheduler.stream_states == {}
