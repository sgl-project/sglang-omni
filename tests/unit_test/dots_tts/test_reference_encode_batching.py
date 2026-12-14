# SPDX-License-Identifier: Apache-2.0
"""Tests exact-length batching parity for dots.tts reference encoding.

Padding perturbs both speaker embeddings and AudioVAE latents, so batching must
group only identical lengths. These stubs are intentionally padding-sensitive so
any regression to padded batching fails loudly.
"""

from __future__ import annotations

import math
import random
import threading
from unittest.mock import patch

import pytest
import torch

from sglang_omni.models.dots_tts import stages
from sglang_omni.models.dots_tts.codec import DotsAudioCodec, fold_weight_norm
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.torch_backend_flags import (  # noqa: F401  # fixture
    CublasFlagSetter,
    cublas_flags,
)

HOP_SIZE = 8
PATCH_SIZE = 4
LATENT_DIM = 3
SAMPLES_PER_PATCH = HOP_SIZE * PATCH_SIZE


class PaddingSensitiveSpeaker:
    """Padding-sensitive speaker stub; accepts but ignores ``audio_lengths``."""

    max_audio_seconds = 0.0
    sample_rate = 48000

    def __call__(
        self, audio: torch.Tensor, audio_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch = audio[:, 0]
        return torch.stack(
            [batch.mean(-1), batch.std(-1), batch.abs().max(-1).values], dim=-1
        )


class RandomCroppingSpeaker(PaddingSensitiveSpeaker):
    """Mirrors upstream random crop beyond the duration cap."""

    def __init__(self, max_audio_seconds: float = 1.0, sample_rate: int = 48000):
        self.max_audio_seconds = max_audio_seconds
        self.sample_rate = sample_rate

    def __call__(
        self, audio: torch.Tensor, audio_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        limit = round(self.sample_rate * self.max_audio_seconds)
        total = audio.shape[-1]
        if total > limit:
            start = random.randint(0, total - limit)
            audio = audio[..., start : start + limit]
        return super().__call__(audio, audio_lengths)


class PaddingSensitiveLatents:
    """Padding-sensitive latent stub that perturbs all frames."""

    def extract_latents(self, audio: torch.Tensor) -> torch.Tensor:
        batch_size, _, samples = audio.shape
        frames = audio.reshape(batch_size, samples // HOP_SIZE, HOP_SIZE).mean(-1)
        causal = torch.cumsum(frames, dim=1)
        causal = causal + frames.mean(dim=1, keepdim=True)
        scales = torch.arange(
            1, 2 * LATENT_DIM + 1, dtype=torch.float32, device=audio.device
        )
        return causal.unsqueeze(1) * scales.reshape(1, -1, 1)


def make_codec() -> DotsAudioCodec:
    codec = object.__new__(DotsAudioCodec)
    codec.speaker = PaddingSensitiveSpeaker()
    codec.inference = PaddingSensitiveLatents()
    codec.vocoder = None
    codec.patch_size = PATCH_SIZE
    codec.latent_dim = LATENT_DIM
    codec.sample_rate = 48000
    codec.hop_size = HOP_SIZE
    codec.device = torch.device("cpu")
    codec.lock = threading.RLock()
    codec.encode_lock = threading.Lock()
    codec.encode_stream = None
    return codec


def make_waveform(patches: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, patches * SAMPLES_PER_PATCH, generator=generator)


def install_waveforms(
    monkeypatch: pytest.MonkeyPatch, waveforms: dict[str, torch.Tensor]
) -> None:
    def fake_load_audio(path: str, **_: object):
        return waveforms[path].reshape(-1).numpy()

    monkeypatch.setattr("sglang_omni.models.dots_tts.codec.load_audio", fake_load_audio)


def set_tf32(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter, *, enabled: bool
) -> None:
    cublas_flags("allow_tf32", enabled)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", enabled)


def test_equal_length_batch_is_bit_identical_to_encoding_each_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole point: same length in a batch changes nothing at all."""
    codec = make_codec()
    waveforms = {
        "a.wav": make_waveform(5, seed=2),
        "b.wav": make_waveform(5, seed=3),
        "c.wav": make_waveform(5, seed=4),
    }
    install_waveforms(monkeypatch, waveforms)

    singles = [codec.encode_reference(name) for name in waveforms]
    batched = codec.encode_reference_batch(list(waveforms))

    assert len(batched) == len(singles)
    for single, batch_item in zip(singles, batched):
        assert torch.equal(single["speaker_embedding"], batch_item["speaker_embedding"])
        assert torch.equal(
            single["latent_distribution"], batch_item["latent_distribution"]
        )


def test_mixed_lengths_still_match_the_unbatched_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parity check: mixed-length batches must never mix lengths in a group."""
    codec = make_codec()
    waveforms = {
        "a.wav": make_waveform(3, seed=5),
        "b.wav": make_waveform(11, seed=6),
        "c.wav": make_waveform(3, seed=7),
        "d.wav": make_waveform(7, seed=8),
        "e.wav": make_waveform(11, seed=9),
    }
    install_waveforms(monkeypatch, waveforms)

    singles = [codec.encode_reference(name) for name in waveforms]
    batched = codec.encode_reference_batch(list(waveforms))

    for (name, _), single, batch_item in zip(waveforms.items(), singles, batched):
        assert torch.equal(
            single["speaker_embedding"], batch_item["speaker_embedding"]
        ), name
        assert torch.equal(
            single["latent_distribution"], batch_item["latent_distribution"]
        ), name


def test_unequal_lengths_are_rejected_by_the_batched_forward() -> None:
    codec = make_codec()
    with pytest.raises(ValueError, match="equal-length"):
        codec.encode_waveforms([make_waveform(3, seed=11), make_waveform(4, seed=12)])


def test_consumed_prompt_latents_are_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = make_codec()
    waveforms = {
        "a.wav": make_waveform(6, seed=16),
        "b.wav": make_waveform(6, seed=17),
    }
    install_waveforms(monkeypatch, waveforms)

    singles = [codec.encode_reference(name) for name in waveforms]
    batched = codec.encode_reference_batch(list(waveforms))

    for single, batch_item in zip(singles, batched):
        expected = codec.sample_prompt_latents(single["latent_distribution"], seed=42)
        actual = codec.sample_prompt_latents(batch_item["latent_distribution"], seed=42)
        assert torch.equal(expected, actual)


def test_length_groups_are_exact_not_bucketed() -> None:
    waveforms = [
        torch.zeros(1, 100),
        torch.zeros(1, 110),
        torch.zeros(1, 100),
        torch.zeros(1, 120),
    ]
    groups = DotsAudioCodec.length_groups(waveforms)

    assert groups == {100: [0, 2], 110: [1], 120: [3]}
    for length, indices in groups.items():
        assert all(int(waveforms[i].shape[-1]) == length for i in indices)


def test_empty_batch_returns_empty() -> None:
    codec = make_codec()
    assert codec.encode_reference_batch([]) == []
    assert codec.encode_waveforms([]) == []


def test_hop_misaligned_latents_are_rejected() -> None:
    codec = make_codec()

    class WrongRate:
        def extract_latents(self, audio: torch.Tensor) -> torch.Tensor:
            frames = audio.shape[-1] // HOP_SIZE
            return torch.zeros(audio.shape[0], 2 * LATENT_DIM, frames + 1)

    codec.inference = WrongRate()
    with pytest.raises(RuntimeError, match="hop-aligned"):
        codec.encode_waveforms([make_waveform(3, seed=21)])


def test_encoder_coalesces_equal_length_references_into_one_forward(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    import concurrent.futures

    from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder

    set_tf32(monkeypatch, cublas_flags, enabled=False)
    codec = make_codec()
    # Same duration, different content: the case batching can actually help.
    waveforms = {
        f"ref-{index}.wav": make_waveform(4, seed=30 + index) for index in range(4)
    }
    install_waveforms(monkeypatch, waveforms)

    calls: list[int] = []
    original = codec.encode_waveforms

    def counting(batch):
        calls.append(len(batch))
        return original(batch)

    codec.encode_waveforms = counting  # type: ignore[method-assign]

    encoder = DotsReferenceEncoder(
        codec,
        model_id="stub",
        max_batch_size=8,
        max_batch_wait_ms=50.0,
    )
    try:
        assert encoder.service.batching_enabled is True
        names = list(waveforms)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
            futures = [pool.submit(encoder.service.get_or_encode, n) for n in names]
            artifacts = [f.result(timeout=10) for f in futures]

        assert len(artifacts) == len(names)
        assert max(calls) > 1, "equal-length references should share a forward"
        stats = encoder.service.stats()
        assert stats["misses"] == len(names)
        assert stats["batched_items"] == len(names)
    finally:
        encoder.close()


def test_encoder_handles_all_distinct_lengths_without_padding(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    """Worst case for grouping: every group is size one, results still correct."""
    import concurrent.futures

    from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder

    set_tf32(monkeypatch, cublas_flags, enabled=False)
    codec = make_codec()
    waveforms = {
        f"ref-{index}.wav": make_waveform(4 + index, seed=40 + index)
        for index in range(4)
    }
    install_waveforms(monkeypatch, waveforms)

    expected = {name: codec.encode_reference(name) for name in waveforms}

    encoder = DotsReferenceEncoder(
        codec, model_id="stub", max_batch_size=8, max_batch_wait_ms=50.0
    )
    try:
        names = list(waveforms)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
            futures = {
                name: pool.submit(encoder.service.get_or_encode, name) for name in names
            }
            for name, future in futures.items():
                artifact = future.result(timeout=10)
                assert torch.equal(
                    expected[name]["speaker_embedding"], artifact["speaker_embedding"]
                ), name
                assert torch.equal(
                    expected[name]["latent_distribution"],
                    artifact["latent_distribution"],
                ), name
    finally:
        encoder.close()


def test_cuda_reference_batching_is_disabled_with_default_cudnn_tf32(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder

    set_tf32(monkeypatch, cublas_flags, enabled=False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    codec = make_codec()
    codec.device = torch.device("cuda")
    encoder = DotsReferenceEncoder(codec, model_id="stub", max_batch_size=8)
    try:
        assert encoder.service.batching_enabled is False
    finally:
        encoder.close()


def test_reference_executor_defaults_to_per_request(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    from sglang_omni.models.dots_tts import stages

    set_tf32(monkeypatch, cublas_flags, enabled=False)
    codec = make_codec()
    monkeypatch.setattr(stages, "load_dots_audio_codec", lambda *args, **_kwargs: codec)

    scheduler = stages.create_reference_encode_executor("stub", device="cpu")
    try:
        encoder = scheduler.fn.__self__
        assert encoder.service.batching_enabled is False
    finally:
        scheduler.stop()


def test_reference_executor_stop_closes_batch_worker(
    monkeypatch: pytest.MonkeyPatch, cublas_flags: CublasFlagSetter
) -> None:
    from sglang_omni.models.dots_tts import stages

    set_tf32(monkeypatch, cublas_flags, enabled=False)
    codec = make_codec()
    monkeypatch.setattr(stages, "load_dots_audio_codec", lambda *args, **_kwargs: codec)
    scheduler = stages.create_reference_encode_executor(
        "stub", device="cpu", max_batch_size=2
    )
    encoder = scheduler.fn.__self__
    assert encoder.service.batch_thread is not None
    assert encoder.service.batch_thread.is_alive()

    scheduler.stop()

    assert not encoder.service.batch_thread.is_alive()


@pytest.mark.parametrize("allow_reduced_precision", [False, True])
def test_reference_precision_option_rejects_cpu(
    allow_reduced_precision: bool,
) -> None:
    with pytest.raises(ValueError, match="requires an NPU reference worker"):
        stages.create_reference_encode_executor(
            "stub",
            device="cpu",
            npu_conv_allow_hf32=allow_reduced_precision,
        )


def test_reference_hf32_option_rejects_non_boolean() -> None:
    with pytest.raises(ValueError, match="must be a boolean or None"):
        stages.create_reference_encode_executor(
            "stub", device="cpu", npu_conv_allow_hf32="false"
        )


@pytest.mark.accelerator
@pytest.mark.skipif(current_platform.device_type != "npu", reason="requires NPU")
@pytest.mark.parametrize(
    "allow_reduced_precision,initial_precision",
    [(None, True), (None, False), (False, True), (True, False)],
)
def test_reference_precision_is_configured_before_codec_loading(
    monkeypatch: pytest.MonkeyPatch,
    allow_reduced_precision: bool | None,
    initial_precision: bool,
) -> None:
    device_module = torch.get_device_module("npu")
    if not device_module.is_available():
        pytest.skip("NPU is unavailable")
    else:
        pass
    codec = make_codec()
    codec.device = torch.device("npu", device_module.current_device())
    monkeypatch.setattr(device_module.conv, "allow_hf32", initial_precision)
    expected_precision = (
        initial_precision
        if allow_reduced_precision is None
        else allow_reduced_precision
    )

    def load_codec(
        model_path: str, *, device: str, decoder_dtype: torch.dtype
    ) -> DotsAudioCodec:
        assert model_path == "stub"
        assert device == str(codec.device)
        assert decoder_dtype == torch.float32
        assert device_module.conv.allow_hf32 == expected_precision
        return codec

    monkeypatch.setattr(stages, "load_dots_audio_codec", load_codec)
    scheduler = stages.create_reference_encode_executor(
        "stub",
        device="npu",
        gpu_id=codec.device.index,
        npu_conv_allow_hf32=allow_reduced_precision,
    )
    try:
        assert scheduler.fn.__self__.codec is codec
    finally:
        scheduler.stop()


# --------------------------------------------------------------------------
# Deterministic speaker cropping (upstream _crop_audio non-determinism)
# --------------------------------------------------------------------------
def cropping_codec(max_audio_seconds: float = 1.0) -> DotsAudioCodec:
    codec = make_codec()
    codec.speaker = RandomCroppingSpeaker(
        max_audio_seconds=max_audio_seconds, sample_rate=codec.sample_rate
    )
    return codec


def seconds_to_patches(codec: DotsAudioCodec, seconds: float) -> int:
    samples = int(seconds * codec.sample_rate)
    return max(1, math.ceil(samples / SAMPLES_PER_PATCH))


def test_long_references_encode_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix: repeated encodes of a >max_audio_seconds reference must match."""
    codec = cropping_codec()
    long_ref = make_waveform(seconds_to_patches(codec, 3.0), seed=51)
    install_waveforms(monkeypatch, {"long.wav": long_ref})

    baseline = codec.encode_reference("long.wav")
    for _ in range(20):
        repeat = codec.encode_reference("long.wav")
        assert torch.equal(
            baseline["speaker_embedding"], repeat["speaker_embedding"]
        ), "speaker embedding varies across encodes of the same reference"


def test_speaker_sees_the_leading_window_only() -> None:
    """Pre-crop must be the leading window, matching upstream's start=0 draw."""
    codec = cropping_codec()
    limit = codec.speaker_sample_limit()
    assert limit == codec.sample_rate

    long_ref = make_waveform(seconds_to_patches(codec, 3.0), seed=53)
    batch = long_ref.reshape(1, 1, -1)
    lengths = torch.tensor([batch.shape[-1]])
    cropped, cropped_lengths = codec.speaker_input(batch, lengths)

    assert cropped.shape[-1] == limit
    assert torch.equal(cropped[0, 0], batch[0, 0, :limit])
    assert int(cropped_lengths[0]) == limit


def test_short_references_are_passed_through_untouched() -> None:
    """Below the cap there is nothing to crop, so the tensor must be identical."""
    codec = cropping_codec()
    short = make_waveform(seconds_to_patches(codec, 0.5), seed=54)
    batch = short.reshape(1, 1, -1)
    lengths = torch.tensor([batch.shape[-1]])

    cropped, cropped_lengths = codec.speaker_input(batch, lengths)
    assert cropped is batch
    assert cropped_lengths is lengths


def test_audiovae_still_receives_the_full_length_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the speaker view is truncated; latents must cover the whole file."""
    codec = cropping_codec()
    patches = seconds_to_patches(codec, 3.0)
    long_ref = make_waveform(patches, seed=55)
    install_waveforms(monkeypatch, {"long.wav": long_ref})

    artifact = codec.encode_reference("long.wav")
    expected_frames = long_ref.shape[-1] // HOP_SIZE
    assert artifact["latent_distribution"].shape[-1] == expected_frames


def test_no_cropping_when_encoder_has_no_duration_cap() -> None:
    codec = make_codec()  # max_audio_seconds = 0.0
    assert codec.speaker_sample_limit() is None

    audio = make_waveform(8, seed=56).reshape(1, 1, -1)
    lengths = torch.tensor([audio.shape[-1]])
    cropped, cropped_lengths = codec.speaker_input(audio, lengths)
    assert cropped is audio
    assert cropped_lengths is lengths


def test_cropping_limit_uses_the_encoders_own_sample_rate() -> None:
    """`_crop_audio` measures against the encoder's rate, not the codec's."""
    codec = cropping_codec()
    codec.speaker.sample_rate = 16000
    codec.speaker.max_audio_seconds = 10.0
    assert codec.speaker_sample_limit() == 160000
    assert codec.sample_rate == 48000


def test_fold_weight_norm_preserves_conv_outputs() -> None:
    torch.manual_seed(0)
    module = torch.nn.Sequential(
        torch.nn.utils.weight_norm(torch.nn.Conv1d(1, 4, kernel_size=3, padding=1)),
        torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 2, kernel_size=3, padding=1)),
    ).eval()
    audio = torch.randn(1, 1, 32)
    with torch.no_grad():
        expected = module(audio)

    fold_weight_norm(module)
    with torch.no_grad():
        actual = module(audio)

    assert not any(hasattr(sub, "weight_g") for sub in module.modules())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_reference_encode_does_not_wait_for_the_vocoder_lock() -> None:
    codec = make_codec()
    finished = threading.Event()
    errors: list[BaseException] = []

    def run_encode() -> None:
        try:
            codec.encode_waveforms([make_waveform(3, seed=31)])
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    with codec.lock:
        worker = threading.Thread(target=run_encode)
        worker.start()
        completed = finished.wait(timeout=10.0)
    worker.join(timeout=10.0)

    assert completed, "reference encode stalled on vocoder codec.lock"
    assert not errors


@pytest.mark.accelerator
def test_reference_encode_waits_for_cuda_inputs_and_records_local_storage() -> None:
    require_cuda()
    codec = make_codec()
    codec.device = torch.device("cuda")
    stream = torch.cuda.Stream(device=codec.device)
    codec.encode_stream = stream
    producer = torch.cuda.Stream(device=codec.device)
    second_device = (stream.device.index + 1) % torch.cuda.device_count()
    with torch.cuda.stream(producer):
        first = make_waveform(3, seed=41).to(stream.device)
        second = make_waveform(3, seed=42).cuda(second_device)
        sources = {producer, torch.cuda.current_stream(second.device)}

        with (
            patch.object(stream, "wait_stream", wraps=stream.wait_stream) as wait,
            patch.object(
                first, "record_stream", wraps=first.record_stream
            ) as record_first,
            patch.object(
                second, "record_stream", wraps=second.record_stream
            ) as record_second,
        ):
            codec.encode_waveforms([first, second])

    assert wait.call_count == len(sources)
    assert {call.args[0] for call in wait.call_args_list} == sources
    record_first.assert_called_once_with(stream)
    if second.device == stream.device:
        record_second.assert_called_once_with(stream)
    else:
        record_second.assert_not_called()


@pytest.mark.accelerator
def test_reference_encode_runs_on_its_dedicated_cuda_stream() -> None:
    require_cuda()
    codec = make_codec()
    codec.device = torch.device("cuda")
    codec.encode_stream = torch.cuda.Stream(device=codec.device)
    observed_streams: list[int] = []

    class RecordingSpeaker(PaddingSensitiveSpeaker):
        def __call__(
            self, audio: torch.Tensor, audio_lengths: torch.Tensor | None = None
        ) -> torch.Tensor:
            observed_streams.append(torch.cuda.current_stream(codec.device).cuda_stream)
            return super().__call__(audio, audio_lengths)

    class RecordingLatents(PaddingSensitiveLatents):
        def extract_latents(self, audio: torch.Tensor) -> torch.Tensor:
            observed_streams.append(torch.cuda.current_stream(codec.device).cuda_stream)
            batch_size, _, samples = audio.shape
            frames = audio.reshape(batch_size, samples // HOP_SIZE, HOP_SIZE).mean(-1)
            scales = torch.arange(
                1, 2 * LATENT_DIM + 1, dtype=torch.float32, device=audio.device
            )
            return frames.unsqueeze(1) * scales.reshape(1, -1, 1)

    codec.speaker = RecordingSpeaker()
    codec.inference = RecordingLatents()
    expected_stream = codec.encode_stream.cuda_stream
    default_stream = torch.cuda.current_stream(codec.device).cuda_stream

    results = codec.encode_waveforms(
        [make_waveform(3, seed=41), make_waveform(3, seed=42)]
    )

    assert expected_stream != default_stream
    assert observed_streams == [expected_stream, expected_stream]
    assert torch.cuda.current_stream(codec.device).cuda_stream == default_stream
    assert len(results) == 2
    for item in results:
        assert item["speaker_embedding"].device.type == "cpu"
        assert item["latent_distribution"].device.type == "cpu"
        assert item["speaker_embedding"].untyped_storage().nbytes() == (
            item["speaker_embedding"].numel() * item["speaker_embedding"].element_size()
        )
    conv = (
        torch.nn.utils.weight_norm(torch.nn.Conv1d(1, 4, kernel_size=3, padding=1))
        .to(codec.device)
        .eval()
    )
    sample = torch.randn(1, 1, 32, device=codec.device)
    with torch.no_grad():
        before = conv(sample)
        fold_weight_norm(conv)
        after = conv(sample)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
