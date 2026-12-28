# SPDX-License-Identifier: Apache-2.0
"""Incremental code2wav decoding must reproduce whole-utterance decoding."""

import threading

import numpy as np
import pytest
import torch
from torch import nn

from sglang_omni.models.nemotron_voicechat.code2wav_stream import (
    DECODE_WINDOW_FRAMES,
    TAIL_HOLDBACK_SAMPLES,
    NemotronCode2WavScheduler,
    StreamingCodec,
    decode_window_frames,
)
from sglang_omni.models.nemotron_voicechat.codec import RVQVAEDecoder
from sglang_omni.models.nemotron_voicechat.codec_cuda_graph import (
    CodecDecodeGraphRunner,
)
from sglang_omni.models.nemotron_voicechat.duplex_hooks import CodecHooks
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import CudaDeviceGraphBackend
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage

NUM_QUANTIZERS = 4
SAMPLES_PER_FRAME = 512
CODEBOOK_SIZE = 32
# note (Xinhao Tan): the checkpoint codec's rates, kernel and STFT sizes with
# narrow channels, so every window shape is captured at a fraction of the cost.
SMALL_CODEC_CONFIG = {
    "num_quantizers": NUM_QUANTIZERS,
    "codebook_size": CODEBOOK_SIZE,
    "latent_size": 8,
    "n_fft": 16,
    "hop_length": 4,
    "base_hidden_size": 8,
    "channel_mult": [1, 2, 4],
    "rates": [7, 7, 9],
    "num_blocks": 3,
    "kernel_size": 7,
    "groups": 1,
    "wav_to_token_ratio": 1764,
}
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.accelerator,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
        ],
    ),
]


class FrameLocalDecoder:
    """Decoder without cross-frame context: sample = frame id + intra-frame ramp.

    Frame-causal on the left, no lookahead, so the streaming path must match
    the whole-utterance render exactly once the holdback is accounted for.
    """

    samples_per_frame = SAMPLES_PER_FRAME
    num_quantizers = NUM_QUANTIZERS

    def __init__(self):
        self.calls: list[int] = []
        self.batch_shapes: list[tuple[int, int]] = []

    def required_context_frames(self, holdback_samples: int) -> int:
        return (holdback_samples + self.samples_per_frame - 1) // self.samples_per_frame

    def __call__(self, codes_TQ: torch.Tensor) -> torch.Tensor:
        self.calls.append(int(codes_TQ.shape[0]))
        frame_id = codes_TQ[:, 0].to(torch.float32)  # quantizer 0 carries the id
        ramp = torch.arange(SAMPLES_PER_FRAME, dtype=torch.float32) / SAMPLES_PER_FRAME
        return (frame_id[:, None] * 1000.0 + ramp[None, :]).reshape(-1)

    def decode_batch(self, codes_BTQ: torch.Tensor) -> torch.Tensor:
        self.batch_shapes.append((int(codes_BTQ.shape[0]), int(codes_BTQ.shape[1])))
        return torch.stack([self(codes_TQ) for codes_TQ in codes_BTQ])


def make_codes(num_frames: int) -> torch.Tensor:
    codes = torch.zeros(num_frames, NUM_QUANTIZERS, dtype=torch.long)
    codes[:, 0] = torch.arange(num_frames)
    return codes


def test_streaming_matches_whole_utterance_decode():
    num_frames = DECODE_WINDOW_FRAMES * 2 + 5
    codes = make_codes(num_frames)
    full = FrameLocalDecoder()(codes)

    decoder = FrameLocalDecoder()
    codec = StreamingCodec(decoder, "cpu", chunk_frames=(1,))
    parts = [codec.push(row[None, :]) for row in codes]
    parts.append(codec.flush())
    streamed = torch.cat(parts)

    torch.testing.assert_close(streamed, full, rtol=0, atol=0)
    assert streamed.numel() == num_frames * SAMPLES_PER_FRAME
    assert max(decoder.calls) <= DECODE_WINDOW_FRAMES


def test_each_push_holds_back_the_tail_until_the_next_frame():
    codec = StreamingCodec(FrameLocalDecoder(), "cpu", chunk_frames=(1,))
    first = codec.push(make_codes(1))
    assert first.numel() == SAMPLES_PER_FRAME - TAIL_HOLDBACK_SAMPLES
    second = codec.push(make_codes(2)[1:])
    # The second push releases the first frame's holdback plus its own share.
    assert second.numel() == SAMPLES_PER_FRAME
    assert codec.flush().numel() == TAIL_HOLDBACK_SAMPLES


def test_multi_row_push_and_empty_flush():
    codec = StreamingCodec(FrameLocalDecoder(), "cpu", chunk_frames=(1,))
    assert codec.flush().numel() == 0
    out = codec.push(make_codes(3))
    assert out.numel() == 3 * SAMPLES_PER_FRAME - TAIL_HOLDBACK_SAMPLES
    assert codec.emitted_samples == out.numel()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_ramp_through_graph_runner_matches_eager_streaming():
    decoder, runner = make_graph_runner()
    chunk_frames = (1, 1, 1, 1, 2, 2, 4)
    NemotronCode2WavScheduler(
        runner, "cuda", chunk_frames=chunk_frames, compute_fn=None, max_batch_size=1
    )
    codes_TQ = make_random_codes(37)
    eager = StreamingCodec(decoder, "cuda", chunk_frames=chunk_frames)
    graphed = StreamingCodec(runner, "cuda", chunk_frames=chunk_frames)
    expected = torch.cat([eager.push(codes_TQ), eager.flush()])
    actual = torch.cat([graphed.push(codes_TQ), graphed.flush()])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows_per_push", [1, DECODE_WINDOW_FRAMES + 1])
def test_retained_codes_stay_within_the_decode_window(rows_per_push):
    codec = StreamingCodec(FrameLocalDecoder(), "cpu", chunk_frames=(1,))
    codes = make_codes(DECODE_WINDOW_FRAMES * 3)
    for start in range(0, codes.shape[0], rows_per_push):
        codec.push(codes[start : start + rows_per_push])
    assert codec.window_codes_TQ.shape[0] == codec.window_frames


def make_small_decoder(device: str, n_fft: int = 16) -> RVQVAEDecoder:
    torch.manual_seed(0)
    decoder = RVQVAEDecoder({**SMALL_CODEC_CONFIG, "n_fft": n_fft})
    for parameter in decoder.parameters():
        nn.init.normal_(parameter, std=0.3)
    decoder.control_codes.copy_(torch.arange(CODEBOOK_SIZE, CODEBOOK_SIZE + 3))
    decoder.silence_codes.zero_()
    return decoder.to(device).eval()


@torch.inference_mode()
def test_cpu_window_reproduces_the_newest_frame_of_a_full_decode() -> None:
    decoder = make_small_decoder("cpu").double()
    codes_TQ = torch.randint(
        0,
        CODEBOOK_SIZE,
        (40, NUM_QUANTIZERS),
        generator=torch.Generator().manual_seed(0),
    )
    window_frames = decode_window_frames(decoder, "cpu", 1)
    held_back = slice(
        -decoder.samples_per_frame - TAIL_HOLDBACK_SAMPLES, -TAIL_HOLDBACK_SAMPLES
    )

    assert window_frames < DECODE_WINDOW_FRAMES
    torch.testing.assert_close(
        decoder(codes_TQ[-window_frames:])[held_back],
        decoder(codes_TQ)[held_back],
        rtol=0,
        atol=0,
    )
    assert decode_window_frames(decoder, "cuda", 1) == DECODE_WINDOW_FRAMES
    assert decode_window_frames(decoder, "xpu", 1) == DECODE_WINDOW_FRAMES


def make_graph_runner() -> tuple[RVQVAEDecoder, CodecDecodeGraphRunner]:
    device = torch.device("cuda")
    decoder = make_small_decoder("cuda")
    runner = CodecDecodeGraphRunner(
        decoder, CudaDeviceGraphBackend(), device, DECODE_WINDOW_FRAMES
    )
    return decoder, runner


def make_random_codes(window_frames: int) -> torch.Tensor:
    return torch.randint(
        0, CODEBOOK_SIZE + 3, (window_frames, NUM_QUANTIZERS), device="cuda"
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_graph_replay_matches_eager_decode_for_every_window_size():
    decoder, runner = make_graph_runner()
    with torch.inference_mode():
        for window_frames in range(1, DECODE_WINDOW_FRAMES + 1):
            codes_TQ = make_random_codes(window_frames)
            torch.testing.assert_close(
                runner(codes_TQ), decoder(codes_TQ), rtol=0, atol=0
            )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_graph_replay_result_survives_later_replays():
    _, runner = make_graph_runner()
    with torch.inference_mode():
        held = runner(make_random_codes(DECODE_WINDOW_FRAMES))
        expected = held.clone()
        runner(make_random_codes(3))
        runner(make_random_codes(DECODE_WINDOW_FRAMES))
    torch.testing.assert_close(held, expected, rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_graph_runner_decodes_a_window_without_a_graph_eagerly():
    decoder, runner = make_graph_runner()
    with torch.inference_mode():
        codes_TQ = make_random_codes(DECODE_WINDOW_FRAMES + 1)
        torch.testing.assert_close(runner(codes_TQ), decoder(codes_TQ), rtol=0, atol=0)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.xpu.is_available(), reason="XPU graph requires an Intel GPU"
)
@torch.inference_mode()
def test_session_codec_graph_holds_the_checkpoint_stft_on_xpu() -> None:
    decoder = make_small_decoder("xpu")
    hooks = CodecHooks(
        decoder,
        "xpu",
        capture_graph=current_platform.supports_graph_captured_fft(
            decoder.decoder.n_fft
        ),
    )
    for window_frames in [*range(1, DECODE_WINDOW_FRAMES + 1), DECODE_WINDOW_FRAMES]:
        codes_TQ = torch.randint(
            0, CODEBOOK_SIZE + 3, (window_frames, NUM_QUANTIZERS), device="xpu"
        )
        torch.testing.assert_close(
            hooks.decode(codes_TQ), decoder(codes_TQ), rtol=0, atol=0
        )
    assert hooks.decode_graph is not None


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.xpu.is_available(), reason="XPU graph requires an Intel GPU"
)
@torch.inference_mode()
def test_session_codec_decodes_eagerly_when_xpu_refuses_its_stft_capture() -> None:
    decoder = make_small_decoder("xpu", n_fft=512)
    hooks = CodecHooks(decoder, "xpu")
    codes_TQ = torch.randint(
        0, CODEBOOK_SIZE + 3, (DECODE_WINDOW_FRAMES, NUM_QUANTIZERS), device="xpu"
    )

    assert current_platform.supports_graph_captured_fft(decoder.decoder.n_fft) is False
    torch.testing.assert_close(
        hooks.decode(codes_TQ), decoder(codes_TQ), rtol=0, atol=0
    )
    assert hooks.decode_graph is None


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_batched_decode_matches_each_window_decoded_alone(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # note (Xinhao Tan): the batch size picks the convolution algorithm. In float32
    # that moves only the last bits, under TF32 about 1e-3, so TF32 stays off.
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    decoder = make_small_decoder(device)
    for window_frames in range(1, DECODE_WINDOW_FRAMES + 1):
        codes_BTQ = torch.randint(
            0, CODEBOOK_SIZE + 3, (8, window_frames, NUM_QUANTIZERS), device=device
        )
        audio_BS = decoder.decode_batch(codes_BTQ)
        for codes_TQ, audio_S in zip(codes_BTQ, audio_BS, strict=True):
            alone_S = decoder(codes_TQ)
            torch.testing.assert_close(
                audio_S, alone_S, rtol=0, atol=1e-5 * alone_S.abs().max().item()
            )


def stream_chunk(
    request_id: str, chunk_id: int, codes_TQ: torch.Tensor
) -> IncomingMessage:
    return IncomingMessage(
        request_id, "stream_chunk", StreamItem(chunk_id, codes_TQ, "talker")
    )


def deliver(
    scheduler: NemotronCode2WavScheduler, messages: list[IncomingMessage]
) -> list[OutgoingMessage]:
    for message in messages:
        scheduler.inbox.put(message)
    while not scheduler.inbox.empty() or scheduler.pending_messages:
        scheduler.handle_message(scheduler.next_message(), None)
    outputs: list[OutgoingMessage] = []
    while not scheduler.outbox.empty():
        outputs.append(scheduler.outbox.get_nowait())
    return outputs


def waveform(payload: dict[str, bytes | list[int] | str | int]) -> torch.Tensor:
    return torch.from_numpy(
        np.frombuffer(payload["audio_waveform"], dtype=np.float32).copy()
    )


def stream_interleaved(
    scheduler: NemotronCode2WavScheduler,
    codes_by_request: dict[str, torch.Tensor],
    start_steps: dict[str, int],
) -> list[OutgoingMessage]:
    outputs: list[OutgoingMessage] = []
    total_steps = max(
        start_steps[request_id] + codes.shape[0]
        for request_id, codes in codes_by_request.items()
    )
    for step in range(total_steps):
        outputs += deliver(
            scheduler,
            [
                stream_chunk(
                    request_id,
                    step - start_step,
                    codes_by_request[request_id][step - start_step][None],
                )
                for request_id, start_step in start_steps.items()
                if 0 <= step - start_step < codes_by_request[request_id].shape[0]
            ],
        )
    return outputs


def streamed_audio(outputs: list[OutgoingMessage], request_id: str) -> torch.Tensor:
    return torch.cat(
        [
            waveform(output.data)
            for output in outputs
            if output.request_id == request_id and output.type == "stream"
        ]
    )


def test_one_talker_step_decodes_equal_windows_together_and_exactly() -> None:
    decoder = FrameLocalDecoder()
    scheduler = NemotronCode2WavScheduler(
        decoder, "cpu", chunk_frames=(1,), compute_fn=None, max_batch_size=8
    )
    start_steps = {"early": 0, "late_a": 3, "late_b": 3}
    total_steps = DECODE_WINDOW_FRAMES + 6
    codes_by_request: dict[str, torch.Tensor] = {}
    for offset, (request_id, start_step) in enumerate(start_steps.items()):
        codes = make_codes(total_steps - start_step)
        codes[:, 0] += 100 * offset
        codes_by_request[request_id] = codes
    outputs = stream_interleaved(scheduler, codes_by_request, start_steps)
    for request_id in start_steps:
        outputs += deliver(
            scheduler,
            [
                IncomingMessage(request_id, "stream_done"),
                IncomingMessage(
                    request_id,
                    "new_request",
                    StagePayload(request_id, OmniRequest(None), {}),
                ),
            ],
        )

    for request_id, codes in codes_by_request.items():
        expected = FrameLocalDecoder()(codes)
        (result,) = [
            output
            for output in outputs
            if output.request_id == request_id and output.type == "result"
        ]
        torch.testing.assert_close(
            streamed_audio(outputs, request_id), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(waveform(result.data.data), expected, rtol=0, atol=0)
    assert (2, 1) in decoder.batch_shapes
    # note (Xinhao Tan): a batch of 3 windows is padded to a power of two.
    assert (4, decode_window_frames(decoder, "cpu", 1)) in decoder.batch_shapes


BAD_FRAME_ID = 999


class FailingFrameDecoder(FrameLocalDecoder):
    def decode_batch(self, codes_BTQ: torch.Tensor) -> torch.Tensor:
        if (codes_BTQ[:, :, 0] == BAD_FRAME_ID).any():
            raise RuntimeError("codec failed")
        else:
            pass
        return super().decode_batch(codes_BTQ)


@pytest.mark.parametrize("failing_phase", ["plan", "decode"])
def test_a_failure_errors_only_its_own_request(failing_phase: str) -> None:
    scheduler = NemotronCode2WavScheduler(
        FailingFrameDecoder(),
        "cpu",
        chunk_frames=(1,),
        compute_fn=None,
        max_batch_size=8,
    )
    if failing_phase == "plan":
        bad_codes = torch.zeros(1, NUM_QUANTIZERS + 1, dtype=torch.long)
    else:
        bad_codes = make_codes(1) + BAD_FRAME_ID
    outputs = deliver(
        scheduler,
        [
            stream_chunk("a", 0, make_codes(1)),
            stream_chunk("b", 0, bad_codes),
            stream_chunk("c", 0, make_codes(1)),
        ],
    )
    assert sorted((output.request_id, output.type) for output in outputs) == [
        ("a", "stream"),
        ("b", "error"),
        ("c", "stream"),
    ]
    assert scheduler.is_aborted("b")
    assert not scheduler.is_aborted("a") and not scheduler.is_aborted("c")


def test_decode_runs_without_the_state_lock() -> None:
    lock_free_during_decode: list[bool] = []

    def try_lock_from_another_thread() -> None:
        acquired = scheduler.state_lock.acquire(blocking=False)
        lock_free_during_decode.append(acquired)
        if acquired:
            scheduler.state_lock.release()
        else:
            pass

    class LockProbeDecoder(FrameLocalDecoder):
        def decode_batch(self, codes_BTQ: torch.Tensor) -> torch.Tensor:
            probe = threading.Thread(target=try_lock_from_another_thread)
            probe.start()
            probe.join()
            return super().decode_batch(codes_BTQ)

    scheduler = NemotronCode2WavScheduler(
        LockProbeDecoder(), "cpu", chunk_frames=(1,), compute_fn=None, max_batch_size=8
    )
    deliver(
        scheduler,
        [stream_chunk("a", 0, make_codes(1)), stream_chunk("b", 0, make_codes(1))],
    )
    assert lock_free_during_decode == [True]


def test_abort_after_batch_filtering_does_not_recreate_stream_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued chunk restarted a cancelled stream after its state had been cleared."""
    decoder = FrameLocalDecoder()
    scheduler = NemotronCode2WavScheduler(
        decoder, "cpu", chunk_frames=(1,), compute_fn=None, max_batch_size=8
    )
    deliver(scheduler, [stream_chunk("b", 0, make_codes(1))])
    process_batch = scheduler.on_stream_chunk_batch

    def abort_before_planning(items: list[tuple[str, StreamItem]]) -> None:
        scheduler.abort("b")
        process_batch(items)

    monkeypatch.setattr(scheduler, "on_stream_chunk_batch", abort_before_planning)
    outputs = deliver(
        scheduler,
        [stream_chunk("a", 0, make_codes(1)), stream_chunk("b", 1, make_codes(2)[1:])],
    )

    assert "b" not in scheduler.states
    assert [(output.request_id, output.type) for output in outputs] == [("a", "stream")]
    assert decoder.calls == [1, 1]


def test_a_request_aborted_during_decode_gets_no_audio() -> None:
    class AbortingDecoder(FrameLocalDecoder):
        def decode_batch(self, codes_BTQ: torch.Tensor) -> torch.Tensor:
            scheduler.abort_state("b")
            return super().decode_batch(codes_BTQ)

    scheduler = NemotronCode2WavScheduler(
        AbortingDecoder(), "cpu", chunk_frames=(1,), compute_fn=None, max_batch_size=8
    )
    outputs = deliver(
        scheduler,
        [stream_chunk("a", 0, make_codes(1)), stream_chunk("b", 0, make_codes(1))],
    )
    assert [(output.request_id, output.type) for output in outputs] == [("a", "stream")]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph requires a GPU")
def test_graph_runner_batches_match_each_request_decoded_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # note (Xinhao Tan): steps mix one-window batches (graph replay) and padded
    # batches of several windows (eager).
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    decoder, runner = make_graph_runner()
    scheduler = NemotronCode2WavScheduler(
        runner, "cuda", chunk_frames=(1,), compute_fn=None, max_batch_size=8
    )
    start_steps = {"early": 0, "late_a": 3, "late_b": 3}
    codes_by_request = {
        request_id: make_random_codes(DECODE_WINDOW_FRAMES + 6 - start_step)
        for request_id, start_step in start_steps.items()
    }
    outputs = stream_interleaved(scheduler, codes_by_request, start_steps)
    for request_id, codes in codes_by_request.items():
        alone = StreamingCodec(decoder, "cuda", chunk_frames=(1,))
        expected = torch.cat([alone.push(row[None]) for row in codes])
        torch.testing.assert_close(
            streamed_audio(outputs, request_id),
            expected,
            rtol=0,
            atol=1e-5 * expected.abs().max().item(),
        )


@pytest.mark.parametrize("chunk_frames", [(1,), (1, 2, 4), (1, 1, 1, 1, 2, 2, 4)])
@pytest.mark.parametrize("frame_count", [0, 1, 15, 16, 17, 37])
@pytest.mark.parametrize("input_frames", [1, 3, 20])
def test_ramp_preserves_all_samples(
    chunk_frames: tuple[int, ...], frame_count: int, input_frames: int
) -> None:
    decoder = FrameLocalDecoder()
    codec = StreamingCodec(decoder, "cpu", chunk_frames=chunk_frames)
    codes = make_codes(frame_count)
    audio_parts = [
        codec.push(codes[start : start + input_frames])
        for start in range(0, frame_count, input_frames)
    ]
    audio_parts.append(codec.flush())
    torch.testing.assert_close(
        torch.cat(audio_parts), FrameLocalDecoder()(codes), rtol=0, atol=0
    )
    assert all(frames <= DECODE_WINDOW_FRAMES for frames in decoder.calls)


def test_two_frame_push_crosses_chunk_boundary() -> None:
    """A push crossing the target must emit a chunk before the final flush."""
    codec = StreamingCodec(FrameLocalDecoder(), "cpu", chunk_frames=(4,))
    codes = make_codes(5)
    assert codec.push(codes[:3]).numel() == 0
    audio = codec.push(codes[3:])
    assert audio.numel() == 4 * SAMPLES_PER_FRAME - TAIL_HOLDBACK_SAMPLES
    tail = codec.flush()
    assert tail.numel() == SAMPLES_PER_FRAME + TAIL_HOLDBACK_SAMPLES
    torch.testing.assert_close(
        torch.cat((audio, tail)), FrameLocalDecoder()(codes), rtol=0, atol=0
    )


def test_ramp_chunk_boundaries_and_partial_flush() -> None:
    codec = StreamingCodec(
        FrameLocalDecoder(), "cpu", chunk_frames=(1, 1, 1, 1, 2, 2, 4)
    )
    windows = codec.plan(make_codes(14))
    assert [codec.decode([window]).numel() for window in windows] == [
        SAMPLES_PER_FRAME - TAIL_HOLDBACK_SAMPLES,
        SAMPLES_PER_FRAME,
        SAMPLES_PER_FRAME,
        SAMPLES_PER_FRAME,
        2 * SAMPLES_PER_FRAME,
        2 * SAMPLES_PER_FRAME,
        4 * SAMPLES_PER_FRAME,
    ]
    assert codec.flush().numel() == 2 * SAMPLES_PER_FRAME + TAIL_HOLDBACK_SAMPLES


@pytest.mark.parametrize("chunk_frames", [(16, 1), (1, 16)])
def test_reject_unsafe_chunks(chunk_frames: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="context"):
        NemotronCode2WavScheduler(
            FrameLocalDecoder(),
            "cpu",
            chunk_frames=chunk_frames,
            compute_fn=None,
            max_batch_size=1,
        )


def test_invalid_codec_ratio_reports_config_values() -> None:
    """A checkpoint with inconsistent frame sizes must report its config values."""
    decoder = RVQVAEDecoder({**SMALL_CODEC_CONFIG, "wav_to_token_ratio": 1765})
    with pytest.raises(ValueError) as error:
        decoder.required_context_frames(TAIL_HOLDBACK_SAMPLES)
    for field in ("wav_to_token_ratio=1765", "rates product=441", "hop_length=4"):
        assert field in str(error.value)


@pytest.mark.parametrize("chunk_frames", [(1, 2, 4), (1, 1, 1, 1, 2, 2, 4), (1, 13)])
@torch.inference_mode()
def test_ramp_preserves_causal_decoder_waveform(chunk_frames: tuple[int, ...]) -> None:
    torch.manual_seed(2459)
    decoder = RVQVAEDecoder(SMALL_CODEC_CONFIG).eval()
    for codebook in decoder.prvq.mus_list:
        codebook.normal_(std=0.1)
    decoder.control_codes.fill_(1000)
    decoder.silence_codes.zero_()
    codes = torch.randint(CODEBOOK_SIZE, (37, NUM_QUANTIZERS))
    baseline = StreamingCodec(decoder, "cpu", chunk_frames=(1,))
    candidate = StreamingCodec(decoder, "cpu", chunk_frames=chunk_frames)
    expected = torch.cat(
        [baseline.push(row[None]) for row in codes] + [baseline.flush()]
    )
    actual = torch.cat([candidate.push(codes), candidate.flush()])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    NemotronCode2WavScheduler(
        decoder, "cpu", chunk_frames=chunk_frames, compute_fn=None, max_batch_size=1
    )
    with pytest.raises(ValueError, match="context"):
        NemotronCode2WavScheduler(
            decoder, "cpu", chunk_frames=(1, 14), compute_fn=None, max_batch_size=1
        )


def test_scheduler_preserves_chunks_and_request_isolation() -> None:
    scheduler = NemotronCode2WavScheduler(
        FrameLocalDecoder(),
        "cpu",
        chunk_frames=(1, 2, 4),
        compute_fn=None,
        max_batch_size=8,
    )
    first = deliver(scheduler, [stream_chunk("first", 0, make_codes(1))])
    assert [output.type for output in first] == ["stream"]
    assert deliver(scheduler, [stream_chunk("first", 1, make_codes(2)[1:])]) == []
    second = deliver(scheduler, [stream_chunk("second", 0, make_codes(3))])
    assert [output.type for output in second] == ["stream", "stream"]
    scheduler.abort("first")
    assert "first" not in scheduler.states
    assert "second" in scheduler.states
    third = deliver(scheduler, [stream_chunk("third", 0, make_codes(2))])
    assert [output.type for output in third] == ["stream"]
    tail, result = deliver(
        scheduler,
        [
            IncomingMessage("third", "stream_done"),
            IncomingMessage(
                "third", "new_request", StagePayload("third", OmniRequest(None), {})
            ),
        ],
    )
    assert tail.type == "stream"
    assert tail.data["audio_waveform_shape"] == [
        SAMPLES_PER_FRAME + TAIL_HOLDBACK_SAMPLES
    ]
    assert result.type == "result"
    assert result.data.data["audio_waveform_shape"] == [2 * SAMPLES_PER_FRAME]
    assert "third" not in scheduler.states
    assert "second" in scheduler.states


@pytest.mark.parametrize(
    ("frame_count", "cancel_after_eos"), [(0, False), (2, False), (5, False), (2, True)]
)
def test_end_of_stream_before_payload(frame_count: int, cancel_after_eos: bool) -> None:
    """EOS must deliver the complete waveform before a delayed terminal payload."""
    decoder = FrameLocalDecoder()
    scheduler = NemotronCode2WavScheduler(
        decoder, "cpu", chunk_frames=(1, 2, 4), compute_fn=None, max_batch_size=8
    )
    codes = make_codes(frame_count)
    outputs = deliver(
        scheduler,
        [
            stream_chunk("request", 0, codes),
            IncomingMessage("request", "stream_done"),
        ],
    )
    assert all(output.type == "stream" for output in outputs)
    audio = torch.cat([waveform(output.data) for output in outputs] + [torch.zeros(0)])
    torch.testing.assert_close(audio, FrameLocalDecoder()(codes), rtol=0, atol=0)
    decode_calls = len(decoder.calls)
    if cancel_after_eos:
        scheduler.abort("request")
        assert "request" not in scheduler.pending_done
        assert scheduler.outbox.empty()
    else:
        (result,) = deliver(
            scheduler,
            [
                IncomingMessage(
                    "request",
                    "new_request",
                    StagePayload("request", OmniRequest(None), {}),
                )
            ],
        )
        assert result.type == "result"
        torch.testing.assert_close(waveform(result.data.data), audio, rtol=0, atol=0)
        assert result.data.data["audio_waveform_shape"] == [
            frame_count * SAMPLES_PER_FRAME
        ]
        assert len(decoder.calls) == decode_calls
        assert "request" not in scheduler.stream_payloads
        assert "request" not in scheduler.pending_done
    assert "request" not in scheduler.states
