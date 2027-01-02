# SPDX-License-Identifier: Apache-2.0
"""VoxCPM2 reference encoding stage and its handoff to the engine."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import soundfile
import torch
from torch import nn

from sglang_omni.models.voxcpm2.config import VoxCPM2PipelineConfig
from sglang_omni.models.voxcpm_common import (
    audio_vae_arena,
    engine_builder,
    engine_io,
    reference_encode,
)
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAEV2
from sglang_omni.models.voxcpm_common.payload_types import VoxCPMState
from sglang_omni.models.voxcpm_common.stages import (
    create_voxcpm2_reference_encode_executor,
    create_voxcpm_preprocessing_executor,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.streaming_vocoder import vocoder_decode_stream_priority
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils.audio import AudioDecodeError
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.accelerator import require_cuda

EncodeStage = SimpleScheduler[StagePayload, StagePayload]
AUDIO_VAE_CONFIG = {
    "encoder_dim": 32,
    "encoder_rates": [2],
    "latent_dim": 4,
    "decoder_dim": 32,
    "decoder_rates": [2, 2],
}


@pytest.fixture
def small_vae() -> AudioVAEV2:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return AudioVAEV2(config=AUDIO_VAE_CONFIG).eval()


@pytest.fixture
def voice_path(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / "voice.wav"
    samples = np.linspace(-0.4, 0.4, getattr(request, "param", 19), dtype=np.float32)
    soundfile.write(path, samples, 16000, subtype="FLOAT")
    return path


def voice_request(
    source: str | bytes | None,
    mode: str = "isolated",
    request_id: str = "voice",
    stream: bool = False,
) -> StagePayload:
    """Return the payload as the preprocessing stage hands it on."""
    params = {"ref_audio": source}
    if mode in ("continuation", "ref_continuation"):
        params.update(ref_text="prompt ", reference_mode=mode)
    else:
        pass
    payload = StagePayload(
        request_id=request_id,
        request=OmniRequest(
            inputs={"text": "hello"},
            params={"stream": stream},
            metadata={"tts_params": params},
        ),
        data={},
    )
    return create_voxcpm_preprocessing_executor("unused", variant="voxcpm2").fn(payload)


@pytest.fixture
def encoder(
    request: pytest.FixtureRequest, small_vae: AudioVAEV2
) -> reference_encode.VoxCPMReferenceEncoder:
    device = torch.device(getattr(request, "param", "cpu"))
    if device.type == "cuda":
        require_cuda()
    else:
        pass
    return reference_encode.VoxCPMReferenceEncoder(
        reference_encode.VoxCPMReferenceEncodeHook(
            vae=small_vae.to(device),
            device=device,
            patch_size=4,
            feat_dim=4,
            model_revision="checkpoint",
        )
    )


@pytest.fixture
def stage(encoder: reference_encode.VoxCPMReferenceEncoder) -> Iterator[EncodeStage]:
    max_concurrency = (
        VoxCPM2PipelineConfig(model_path="checkpoint")
        .stage_named("reference_encode")
        .factory.max_concurrency
    )
    scheduler = SimpleScheduler(encoder.encode_payload, max_concurrency=max_concurrency)
    thread = threading.Thread(target=scheduler.start, daemon=True)
    thread.start()
    try:
        yield scheduler
    finally:
        scheduler.stop()
        thread.join(timeout=5)
        assert not thread.is_alive()


def run_stage(stage: EncodeStage, *requests: StagePayload) -> list[StagePayload]:
    for payload in requests:
        stage.enqueue(
            IncomingMessage(
                request_id=payload.request_id, type="new_request", data=payload
            )
        )
    results = []
    for _ in requests:
        message = stage.outbox.get(timeout=10)
        if message.type == "error":
            raise message.data
        else:
            pass
        assert message.type == "result"
        results.append(message.data)
    assert sorted(payload.request_id for payload in results) == sorted(
        payload.request_id for payload in requests
    )
    return results


def assert_no_latents(payload: StagePayload) -> None:
    assert not any(
        key.startswith(("isolated_latents", "reference_latents"))
        for key in payload.data
    )


@pytest.mark.parametrize(
    ("mode", "encoder", "voice_path"),
    [
        ("isolated", "cpu", 19),
        ("continuation", "cpu", 19),
        ("ref_continuation", "cpu", 19),
        pytest.param("ref_continuation", "cuda", 19, marks=pytest.mark.accelerator),
        pytest.param("ref_continuation", "cuda", 24, marks=pytest.mark.accelerator),
    ],
    indirect=["encoder", "voice_path"],
)
def test_prompt_and_terminal_payload(
    mode: str,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each mode prompts the engine with the latents of its own padding, and none stay in the finished request."""
    device = next(small_vae.parameters()).device
    model = nn.Linear(4, 4).to(device)
    model.model = SimpleNamespace(patch_size=4, feat_dim=4)
    tokenizer = MagicMock(eos_token_id=2)
    tokenizer.encode.side_effect = lambda text: list(text.encode())
    tokenizer.__len__.return_value = 256
    build, finish = engine_io.make_voxcpm_scheduler_adapters(
        model=model,
        tokenizer=tokenizer,
        vae=small_vae,
        variant="voxcpm2",
        reset_request=Mock(),
    )
    audio = voice_path.read_bytes()
    sources = {
        "isolated": str(voice_path),
        "continuation": audio,
        "ref_continuation": "data:audio/wav;base64,"
        + base64.b64encode(audio).decode("ascii"),
    }
    source = sources[mode]
    padding_modes = {
        "isolated": {"reference_latents": "right"},
        "continuation": {"reference_latents": "left"},
        "ref_continuation": {"reference_latents": "left", "isolated_latents": "right"},
    }
    expected_latents = {
        name: engine_io.encode_reference(
            audio,
            vae=small_vae,
            device=device,
            patch_size=4,
            feat_dim=4,
            padding_mode=padding_mode,
        )[0].cpu()
        for name, padding_mode in padding_modes[mode].items()
    }
    input_ids, feat, feat_mask, decode_context = engine_io.build_prompt_tensors(
        variant="voxcpm2",
        tokenizer=tokenizer,
        target_text="hello",
        reference_text=None if mode == "isolated" else "prompt ",
        reference_mode=mode,
        patch_size=4,
        feat_dim=4,
        **expected_latents,
    )
    calls = Mock(wraps=small_vae.encode)
    monkeypatch.setattr(small_vae, "encode", calls)
    for stream in (True, False):
        payload = run_stage(stage, voice_request(source, mode, str(stream), stream))[0]
        assert "reference_audio" not in payload.data
        latents = {name: payload.data[name] for name in expected_latents}
        for name, expected in expected_latents.items():
            torch.testing.assert_close(latents[name], expected, rtol=0, atol=0)
        prepared = build(payload)
        assert prepared.is_streaming == stream
        assert torch.equal(prepared.input_ids, input_ids)
        assert torch.equal(prepared.feat_mask, feat_mask)
        torch.testing.assert_close(prepared.feat, feat, rtol=0, atol=0)
        torch.testing.assert_close(
            prepared.initial_decode_context, decode_context, rtol=0, atol=0
        )
        if stream:
            prepared.generated_pcm16 = [b"\x00\x00"]
        else:
            prepared.generated_audio = [torch.zeros(4)]
        assert_no_latents(finish(prepared))
        for tensor in latents.values():
            tensor.fill_(float("nan"))
    assert calls.call_count == (2 if mode == "ref_continuation" else 1)


def test_changing_reference(
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request keeps the clip it read, and caches only that clip, while its file changes and changes back."""
    original = voice_path.read_bytes()
    soundfile.write(
        voice_path,
        np.linspace(0.4, -0.4, 19, dtype=np.float32),
        16000,
        subtype="FLOAT",
    )
    other = voice_path.read_bytes()
    voice_path.write_bytes(original)

    def decode_while_file_changes(
        source: str | bytes,
        *,
        target_sample_rate: int,
        variant: Literal["voxcpm", "voxcpm2"],
    ) -> np.ndarray:
        voice_path.write_bytes(other)
        samples = engine_io.decode_reference_samples(
            source, target_sample_rate=target_sample_rate, variant=variant
        )
        voice_path.write_bytes(original)
        return samples

    def assert_latents(request_id: str, audio: bytes) -> None:
        payload = voice_request(str(voice_path), "ref_continuation", request_id)
        state = VoxCPMState.from_dict(run_stage(stage, payload)[0].data)
        for padding_mode, latents in (
            ("right", state.isolated_latents),
            ("left", state.reference_latents),
        ):
            expected, _ = engine_io.encode_reference(
                audio,
                vae=small_vae,
                device=torch.device("cpu"),
                patch_size=4,
                feat_dim=4,
                padding_mode=padding_mode,
            )
            assert torch.equal(latents, expected)

    with monkeypatch.context() as patch:
        patch.setattr(
            reference_encode, "decode_reference_samples", decode_while_file_changes
        )
        assert_latents("changing", original)
    assert_latents("cached", original)
    voice_path.write_bytes(other)
    assert_latents("replaced", other)


@pytest.mark.parametrize(
    ("mode", "encodes"), [("continuation", 1), ("ref_continuation", 2)]
)
def test_concurrent_requests(
    mode: str,
    encodes: int,
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent requests for the same reference share one encode per padding mode."""
    barrier = threading.Barrier(stage.max_concurrency, timeout=5)
    original_resolve = reference_encode.resolve_reference_source

    def resolve_together(source: engine_io.ReferenceAudioInput) -> str | bytes:
        barrier.wait()
        return original_resolve(source)

    calls = Mock(wraps=small_vae.encode)
    monkeypatch.setattr(reference_encode, "resolve_reference_source", resolve_together)
    monkeypatch.setattr(small_vae, "encode", calls)
    results = run_stage(
        stage,
        *(
            voice_request(str(voice_path), mode, str(index))
            for index in range(stage.max_concurrency)
        ),
    )
    assert calls.call_count == encodes
    states = [VoxCPMState.from_dict(payload.data) for payload in results]
    assert states[0].reference_latents is not None
    assert (states[0].isolated_latents is not None) == (mode == "ref_continuation")
    for state in states[1:]:
        assert torch.equal(state.reference_latents, states[0].reference_latents)
        torch.testing.assert_close(
            state.isolated_latents, states[0].isolated_latents, rtol=0, atol=0
        )


def test_different_clips_encode_on_one_thread(
    tmp_path: Path,
    small_vae: AudioVAEV2,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encoding from eight threads or on the default stream slowed the engine; one pinned thread and stream encodes all clips."""
    expected = {}
    for index in range(stage.max_concurrency):
        path = tmp_path / f"voice-{index}.wav"
        samples = np.linspace(-0.4, 0.1 * index, 19, dtype=np.float32)
        soundfile.write(path, samples, 16000, subtype="FLOAT")
        expected[str(path)], _ = engine_io.encode_reference(
            str(path),
            vae=small_vae,
            device=torch.device("cpu"),
            patch_size=4,
            feat_dim=4,
            padding_mode="right",
        )
    original = small_vae.encode
    encode_threads: set[int] = set()
    pinned = threading.local()

    @contextmanager
    def pin_thread(device: torch.device) -> Iterator[None]:
        pinned.device = device
        yield
        pinned.device = None

    def encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert pinned.device == waveform.device
        assert torch.cpu.current_stream() is encoder.service.hook.encode_stream
        encode_threads.add(threading.get_ident())
        return original(waveform, sample_rate)

    monkeypatch.setattr(reference_encode, "device_guard", pin_thread)
    monkeypatch.setattr(small_vae, "encode", encode)
    results = run_stage(
        stage, *(voice_request(source, request_id=source) for source in expected)
    )
    assert len(encode_threads) == 1
    for payload in results:
        latents = VoxCPMState.from_dict(payload.data).reference_latents
        assert torch.equal(latents, expected[payload.request_id])


def test_cached_clip_passes_a_new_clip(
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request with a cached clip finishes while a new clip is still encoding."""
    cached = voice_path.read_bytes()
    run_stage(stage, voice_request(cached))
    soundfile.write(voice_path, np.zeros(19, dtype=np.float32), 16000, subtype="FLOAT")
    original = small_vae.encode
    started, release = threading.Event(), threading.Event()

    def blocked_encode(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        started.set()
        assert release.wait(timeout=10)
        return original(waveform, sample_rate)

    monkeypatch.setattr(small_vae, "encode", blocked_encode)
    new_clip = voice_request(str(voice_path), request_id="new")
    stage.enqueue(IncomingMessage(request_id="new", type="new_request", data=new_clip))
    try:
        assert started.wait(timeout=5)
        run_stage(stage, voice_request(cached, request_id="cached"))
    finally:
        release.set()
    assert stage.outbox.get(timeout=5).request_id == "new"


def test_recovers_after_failure(
    voice_path: Path,
    small_vae: AudioVAEV2,
    encoder: reference_encode.VoxCPMReferenceEncoder,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed encodes and missing files do not poison the cache, and corrupt bytes still map to HTTP 400."""
    with monkeypatch.context() as patch:
        fail = Mock(side_effect=RuntimeError("encode failed"))
        patch.setattr(small_vae, "encode", fail)
        for index in range(stage.max_concurrency):
            with pytest.raises(RuntimeError, match="encode failed"):
                run_stage(
                    stage,
                    voice_request(str(voice_path), request_id=f"fail-{index}"),
                )
        assert fail.call_count == stage.max_concurrency
        assert len(encoder.service.cache) == 0
    recovered = run_stage(stage, voice_request(str(voice_path), request_id="retry"))[0]
    assert VoxCPMState.from_dict(recovered.data).reference_latents is not None
    assert len(encoder.service.cache) == 1
    with pytest.raises(RuntimeError):
        run_stage(stage, voice_request(f"{voice_path}.missing", request_id="missing"))
    assert len(encoder.service.cache) == 1
    with pytest.raises(AudioDecodeError) as error:
        run_stage(stage, voice_request(b"not a wav", request_id="corrupt"))
    assert generation_error_status_code(error.value) == 400


def test_resolve_reference_source_handles_http_urls(
    voice_path: Path,
    small_vae: AudioVAEV2,
    stage: EncodeStage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stage and the engine must agree on HTTP URL inputs."""
    audio_bytes = voice_path.read_bytes()
    response = SimpleNamespace(content=audio_bytes, raise_for_status=Mock())
    monkeypatch.setattr(engine_io.httpx, "get", Mock(return_value=response))
    source = "http://example.invalid/voice.wav"
    inline_latents, _ = engine_io.encode_reference(
        source,
        vae=small_vae,
        device=torch.device("cpu"),
        patch_size=4,
        feat_dim=4,
        padding_mode="right",
        variant="voxcpm2",
    )
    payload = run_stage(stage, voice_request(source))[0]
    state = VoxCPMState.from_dict(payload.data)
    assert state.reference_latents is not None
    torch.testing.assert_close(state.reference_latents, inline_latents, rtol=0, atol=0)


def test_text_only_requests_skip_reference_encoding(voice_path: Path) -> None:
    """Text-only requests must not wait behind reference clips."""
    preprocessing = VoxCPM2PipelineConfig(model_path="checkpoint").stage_named(
        "preprocessing"
    )
    route = import_string(preprocessing.route_fn)
    for source, next_stage in (
        (None, "tts_engine"),
        (str(voice_path), "reference_encode"),
        (voice_path.read_bytes(), "reference_encode"),
    ):
        payload = voice_request(source)
        assert route("voice", payload) == next_stage


def test_stage_encodes_with_the_checkpoint_encoder(
    tmp_path: Path, voice_path: Path, small_vae: AudioVAEV2
) -> None:
    """The stage loads the encoder of the checkpoint without its decoder, and stopping it ends the encode thread."""
    configuration = {
        "patch_size": 4,
        "feat_dim": 4,
        "audio_vae_config": AUDIO_VAE_CONFIG,
    }
    (tmp_path / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
    torch.save(small_vae.state_dict(), tmp_path / "audiovae.pth")
    samples = np.linspace(-0.4, 0.4, 1219, dtype=np.float32)
    soundfile.write(voice_path, samples, 24000, subtype="FLOAT")
    scheduler = create_voxcpm2_reference_encode_executor(
        str(tmp_path), max_concurrency=1, device="cpu"
    )
    encode_hook = scheduler.fn.__self__.service.hook
    vae = encode_hook.vae
    assert not hasattr(vae, "decoder")
    assert not any(hasattr(module, "weight_g") for module in vae.modules())
    small_vae.optimize_for_inference()
    expected, _ = engine_io.encode_reference(
        str(voice_path),
        vae=small_vae,
        device=torch.device("cpu"),
        patch_size=4,
        feat_dim=4,
        padding_mode="right",
    )
    payload = scheduler.fn(voice_request(str(voice_path)))
    state = VoxCPMState.from_dict(payload.data)
    assert torch.equal(state.reference_latents, expected)
    scheduler.stop()
    with pytest.raises(RuntimeError, match="after shutdown"):
        encode_hook.encode_executor.submit(torch.empty, 0)


@pytest.mark.parametrize(
    ("variant", "device", "expected"),
    [
        ("voxcpm2", torch.device("cuda:0"), True),
        ("voxcpm2", torch.device("cpu"), False),
        ("voxcpm", torch.device("cuda:0"), False),
    ],
)
def test_engine_builder_top_priority_stream_follows_resolved_device(
    variant: str,
    device: torch.device,
    expected: bool,
) -> None:
    """Top-priority stream hint uses the resolved device so CPU on a CUDA host stays off."""
    builder = engine_builder.VoxCPMEngineBuilder(variant=variant)
    builder.device = device
    assert (
        builder.extra_scheduler_kwargs()["should_run_top_priority_stream"] is expected
    )


def test_audio_vae_graph_runner_sets_stream_priority_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AudioVAE graph runner requests elevated stream priority on CUDA only."""
    streams = MagicMock()
    monkeypatch.setattr(torch, "get_device_module", lambda device: streams)
    streams.Stream.priority_range.return_value = (0, -5)
    expected_priority = vocoder_decode_stream_priority(streams)
    for device_type in ("cuda", "cpu"):
        streams.Stream.reset_mock()
        arena = SimpleNamespace(
            storage=SimpleNamespace(
                device=torch.device(device_type), dtype=torch.float32
            )
        )
        backend = SimpleNamespace(graph_pool_handle=Mock())
        audio_vae_arena.AudioVAEGraphRunner(
            arena,
            batch_sizes=[],
            latent_dim=4,
            patch_size=4,
            audio_sample_count=16,
            backend=backend,
        )
        if device_type == "cuda":
            streams.Stream.assert_called_once_with(
                device=torch.device("cuda"), priority=expected_priority
            )
        else:
            streams.Stream.assert_called_once_with(device=torch.device("cpu"))
