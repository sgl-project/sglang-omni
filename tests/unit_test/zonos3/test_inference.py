# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.zonos3 import prompt
from sglang_omni.models.zonos3.backbone_kernels import store_and_mix_values
from sglang_omni.models.zonos3.components import codec_layers
from sglang_omni.models.zonos3.components.codec import (
    CODEBOOK_COUNT,
    EXTERNAL_SAMPLES_PER_FRAME,
    HEAD_FRAMES_PER_CODE_FRAME,
    Zonos3CodecDecoder,
)
from sglang_omni.models.zonos3.components.codec_decoder_kernels import (
    convnext_stack,
    convnext_stack_with_history,
)
from sglang_omni.models.zonos3.components.istft_head import (
    ISTFT_FFT_SIZES,
    ISTFT_HOP_SAMPLES,
    IstftHead,
)
from sglang_omni.models.zonos3.model_runner import Zonos3ModelRunner
from sglang_omni.models.zonos3.prompt import ReferenceAudio, external_waveform
from sglang_omni.models.zonos3.request_builders import (
    CONTINUE_TOKEN_ID,
    STOP_TOKEN_ID,
    Zonos3RequestData,
    Zonos3ResultAdapter,
    Zonos3StreamOutputBuilder,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import RequestOutput, SchedulerRequest
from sglang_omni.utils.audio import resample_kernel
from tests.unit_test.fixtures.accelerator import require_cuda

KEPT_SAMPLES = 4 * EXTERNAL_SAMPLES_PER_FRAME


def test_streamed_frames_release_delayed_batches() -> None:
    """A long stream kept other requests' delayed rows after sending complete frames."""
    runner = object.__new__(Zonos3ModelRunner)
    runner.codebook_count = 3
    runner.end_of_audio_id = 64
    stream = Zonos3StreamOutputBuilder(
        codebook_count=3,
        codebook_size=64,
        vocoder_initial_chunk_frames=2,
        vocoder_steady_chunk_frames=4,
    )
    adapter = Zonos3ResultAdapter(codebook_count=3, codebook_size=64)
    data = Zonos3RequestData(
        req=SimpleNamespace(finished=lambda: False, is_retracted=False),
        generation_input=SimpleNamespace(prompt_rows=torch.zeros(1, 4)),
        stage_payload=StagePayload(
            request_id="live",
            request=OmniRequest(inputs="test", params={"stream": True}),
            data={},
        ),
    )
    neighbor = Zonos3RequestData(req=SimpleNamespace(finished=lambda: True))
    requests = [
        SchedulerRequest(request_id="live", data=data),
        SchedulerRequest(request_id="done", data=neighbor),
    ]
    result = SimpleNamespace()
    messages = []
    batches = []
    for step in range(8):
        rows = torch.arange(6).reshape(2, 3) + 3 * step
        if step == 6:
            rows[0, 1] = runner.end_of_audio_id
        else:
            pass
        batches.append(weakref.ref(rows.untyped_storage()))
        runner.record_frames(rows, result, requests)
        token = result.next_token_ids[0].item()
        assert token == (STOP_TOKEN_ID if step == 7 else CONTINUE_TOKEN_ID)
        messages.extend(stream("live", data, RequestOutput("live", token)))

    expected = torch.tensor([[0, 3, 6, 9, 12], [4, 7, 10, 13, 16], [8, 11, 14, 17, 20]])
    [first] = messages
    assert torch.equal(first.data, expected[:, :3])
    assert all(batch() is None for batch in batches[:3])
    assert torch.equal(adapter(data).data.codes, expected)
    [tail] = stream.flush("live", data)
    assert torch.equal(tail.data, expected[:, 3:])
    assert torch.equal(adapter(data).data.codes, expected)


@pytest.mark.accelerator
def test_residual_mix_reads_only_the_written_prefix() -> None:
    require_cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    rows = torch.randn(3, 2, 1024, device="cuda", generator=generator).bfloat16()
    values = torch.full_like(rows.transpose(0, 1).contiguous(), torch.nan)
    logits = torch.full((2, 3, 3), torch.nan, device="cuda")
    queries = torch.randn(3, 1024, device="cuda", generator=generator) / 32
    norm_weight = torch.ones(1024, device="cuda")
    for index, row in enumerate(rows):
        actual = store_and_mix_values(
            row,
            values,
            queries,
            logits,
            norm_weight,
            value_index=index,
            store_epsilon=1e-6,
            mix_epsilon=1e-6,
            output_dtype=rows.dtype,
        )
        prefix = rows[: index + 1].float()
        scores = F.rms_norm(prefix, (1024,), eps=1e-6) @ queries[index]
        mixed = (scores.softmax(0).unsqueeze(-1) * prefix).sum(0)
        expected = F.rms_norm(mixed, (1024,), eps=1e-6)
        torch.testing.assert_close(actual, expected.bfloat16())


@torch.inference_mode()
def test_padded_spectra_preserve_the_end_of_each_clip() -> None:
    torch.manual_seed(42)
    head = IstftHead(convnext_hidden_channels=4)
    frame_counts = [12, 32, 20]
    spectra = [
        torch.randn(4, fft_size // 2 + 1, max(frame_counts), dtype=torch.complex64)
        for fft_size in ISTFT_FFT_SIZES
    ]
    for spectrum in spectra:
        for row, length in enumerate([*frame_counts, 0]):
            spectrum[row, :, length:] = torch.nan
    waveforms = head.synthesize_padded(spectra, torch.tensor([*frame_counts, 0]))
    assert not waveforms[-1].count_nonzero()
    for row, frame_count in enumerate(frame_counts):
        sample_count = frame_count * ISTFT_HOP_SAMPLES
        expected = head.synthesize(
            [spectrum[row : row + 1, :, :frame_count] for spectrum in spectra],
            sample_count,
        )
        torch.testing.assert_close(waveforms[row, :sample_count], expected[0])
        assert not waveforms[row, sample_count:].count_nonzero()


@pytest.mark.parametrize("sample_rate", [16000, 22050, 44100, 47952, 48000])
def test_a_long_clip_reads_only_the_samples_it_keeps(sample_rate: int) -> None:
    torch.manual_seed(42)
    samples = torch.randn(sample_rate) / 8
    whole = external_waveform(
        ReferenceAudio(samples, sample_rate, 44100), torch.device("cpu")
    )
    # 0.3 s covers the kept 0.27 s and the resampler's lookahead.
    samples[int(0.3 * sample_rate) :] = torch.nan
    kept = external_waveform(
        ReferenceAudio(samples, sample_rate, KEPT_SAMPLES), torch.device("cpu")
    )
    assert kept.shape == (1, KEPT_SAMPLES)
    torch.testing.assert_close(kept, whole[:, :KEPT_SAMPLES])


@pytest.mark.parametrize(
    ("sample_rate", "device_resamples"), [(64000, ["meta"]), (47952, [])]
)
def test_a_large_resample_kernel_stays_off_the_device_and_out_of_the_cache(
    monkeypatch: pytest.MonkeyPatch, sample_rate: int, device_resamples: list[str]
) -> None:
    resample_kernel.cache_clear()
    resample = Mock(return_value=torch.zeros(1, KEPT_SAMPLES))
    monkeypatch.setattr(prompt, "sinc_resample", resample)
    waveform = external_waveform(
        ReferenceAudio(torch.zeros(sample_rate), sample_rate, KEPT_SAMPLES),
        torch.device("meta"),
    )
    assert [
        call.args[0].device.type for call in resample.call_args_list
    ] == device_resamples
    assert resample_kernel.cache_info().currsize == len(device_resamples)
    assert waveform.device.type == "meta"


@pytest.mark.accelerator
def test_block_resampling_on_cuda_matches_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_cuda()
    monkeypatch.setattr(codec_layers, "RESAMPLE_BLOCK_VALUES", 4096)
    torch.manual_seed(42)
    reference = ReferenceAudio(torch.randn(22050) / 8, 22050, 44100)
    expected = external_waveform(reference, torch.device("cpu"))
    actual = external_waveform(reference, torch.device("cuda"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-6)


@pytest.mark.accelerator
@torch.inference_mode()
def test_convnext_history_continues_each_stream_of_a_padded_batch() -> None:
    require_cuda()
    torch.manual_seed(42)
    channel_count = 32
    pad_slot = 3
    blocks = torch.nn.Sequential(
        *[codec_layers.ConvNeXtBlock(channel_count, 64) for _ in range(2)]
    )
    states = torch.randn(2, channel_count, 13)
    # The portable path of the whole clips, every operation in float32.
    expected = convnext_stack(blocks, states)
    blocks.cuda()
    histories = torch.zeros(
        2, 4, codec_layers.CONVNEXT_KERNEL_SIZE - 1, channel_count, device="cuda"
    )
    slots = [2, 0]
    starts = [0, 0]
    # Each stream's real frames in three passes of eight-frame rows; the third row is padding.
    for valid_counts in [(8, 5), (3, 8), (2, 0)]:
        batch = torch.full((3, channel_count, 8), 7.0)
        for row, valid_count in enumerate(valid_counts):
            batch[row, :, :valid_count] = states[
                row, :, starts[row] : starts[row] + valid_count
            ]
        actual = convnext_stack_with_history(
            list(blocks),
            batch.cuda(),
            histories,
            torch.tensor([*slots, pad_slot], device="cuda"),
            torch.tensor([*valid_counts, 0], device="cuda"),
            pad_slot=pad_slot,
        ).cpu()
        for row, valid_count in enumerate(valid_counts):
            stop = starts[row] + valid_count
            torch.testing.assert_close(
                actual[row, :valid_count],
                expected[row, starts[row] : stop],
                rtol=0,
                atol=5e-3,
            )
            starts[row] = stop
    assert starts == [13, 13]
    assert not histories[:, [1, pad_slot]].count_nonzero()


@pytest.mark.parametrize(
    ("is_cuda", "max_row_count", "max_captured_batch_frames", "longest_frames"),
    [
        (True, 5, 2048, {1: 256, 2: 256, 3: 256, 4: 256, 6: 256}),
        (True, 4, 512, {1: 256, 2: 256, 3: 168, 4: 128}),
        (False, 8, 2048, {1: 256}),
    ],
)
def test_startup_captures_every_size_a_batch_pads_to(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    max_row_count: int,
    max_captured_batch_frames: int,
    longest_frames: dict[int, int],
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.zonos3.components.codec.current_platform",
        Mock(is_cuda=lambda: is_cuda),
    )
    monkeypatch.setattr(torch, "get_device_module", Mock())
    decoder = Mock(spec=Zonos3CodecDecoder, to_external_kernel=torch.empty(0))
    Zonos3CodecDecoder.capture_decode_graphs(
        decoder, max_row_count, max_captured_batch_frames
    )
    captured = [
        call.args[0].shape for call in decoder.capture_decode_graph.call_args_list
    ]
    for row_count, frame_count in longest_frames.items():
        lengths = [length for rows, _, length in captured if rows == row_count]
        assert lengths == list(range(frame_count, 0, -8))
    assert {rows for rows, _, _ in captured} == set(longest_frames)


@pytest.mark.parametrize(
    ("is_cuda", "captures_synthesis"), [(True, True), (False, True), (False, False)]
)
def test_repeated_shapes_are_captured_while_serving_only_off_cuda(
    monkeypatch: pytest.MonkeyPatch, is_cuda: bool, captures_synthesis: bool
) -> None:
    is_recording = False
    recorded_synthesis: list[bool] = []

    @contextlib.contextmanager
    def capture(**_options: object) -> Iterator[Mock]:
        nonlocal is_recording
        is_recording = True
        yield Mock()
        is_recording = False

    def synthesize(
        hidden_states: torch.Tensor, frame_counts: torch.Tensor
    ) -> torch.Tensor:
        recorded_synthesis.append(is_recording)
        frame_count = hidden_states.shape[-1] // HEAD_FRAMES_PER_CODE_FRAME
        return torch.ones(len(frame_counts), frame_count * EXTERNAL_SAMPLES_PER_FRAME)

    device_module = Mock()
    device_module.stream.return_value = contextlib.nullcontext()
    monkeypatch.setattr(torch, "get_device_module", lambda _device: device_module)
    monkeypatch.setattr(
        "sglang_omni.models.zonos3.components.codec.current_platform",
        Mock(is_cuda=lambda: is_cuda),
    )
    with torch.device("meta"):
        decoder = Zonos3CodecDecoder()
    decoder.to_external_kernel = torch.empty(0)
    decoder.graph_backend = Mock(capture=capture)
    decoder.captures_synthesis = captures_synthesis
    decoder.decode_trunk = lambda codes: torch.zeros(
        codes.shape[0], 1, codes.shape[-1] * HEAD_FRAMES_PER_CODE_FRAME
    )
    decoder.masked_waveforms = synthesize
    codes = torch.zeros(1, CODEBOOK_COUNT, 11, dtype=torch.long)
    # Off CUDA the second decode of a shape captures it.
    for _ in range(2):
        waveforms = decoder.decode_waveforms(codes, [11])
        assert waveforms.shape == (1, 11 * EXTERNAL_SAMPLES_PER_FRAME)
    assert list(decoder.decode_graphs) == ([] if is_cuda else [(1, 16)])
    assert any(recorded_synthesis) is (captures_synthesis and not is_cuda)
    assert recorded_synthesis[-1] is (captures_synthesis and not is_cuda)


@pytest.mark.parametrize(
    ("top_k", "use_graph"),
    [(1, True), (80, True), (128, True), (129, False), (4096, False)],
)
def test_decode_uses_only_the_prepared_candidate_count(
    monkeypatch: pytest.MonkeyPatch, top_k: int, use_graph: bool
) -> None:
    monkeypatch.setattr(
        "sglang_omni.model_runner.base.current_platform.get_device",
        lambda _device_id: torch.device("cpu"),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            codebook_count=CODEBOOK_COUNT,
            audio_pad_id=0,
            codebook_size=8,
            end_of_audio_id=1,
            text_pad_id=2,
        ),
        decode_input_embedding=torch.nn.Embedding(3, 4, dtype=torch.bfloat16),
        embedders=torch.nn.ModuleList(
            torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
            for _ in range(CODEBOOK_COUNT + 1)
        ),
    )
    worker = Mock(spec=ModelWorker)
    worker.gpu_id = 0
    worker.model_runner = SimpleNamespace(
        model=model,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(3, 1)),
    )
    runner = Zonos3ModelRunner(worker, Mock(spec=SGLangOutputProcessor), model=model)
    runner.step_graphs[1] = Mock()
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    ordinary = Mock(return_value=None)
    monkeypatch.setattr(
        "sglang_omni.model_runner.base.ModelRunner.build_forward_batch", ordinary
    )
    request = SimpleNamespace(
        data=SimpleNamespace(generation_input=SimpleNamespace(top_k=top_k))
    )
    batch = SimpleNamespace(forward_mode=Mock())
    batch.forward_mode.is_decode.return_value = True
    output = SimpleNamespace(batch_data=batch, requests=[request])
    result = runner.build_forward_batch(output)
    if use_graph:
        assert result == (None, batch, False)
        ordinary.assert_not_called()
    else:
        ordinary.assert_called_once_with(output)
    assert list(runner.step_graphs) == [1]
