# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

from collections.abc import Iterator
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.haru import runner as haru_runner
from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.model_config import CodecConfig
from sglang_omni.models.haru.runner import HaruModelRunner, HaruSessionAdapter
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk

MAX_SESSIONS = 2


class FakeBuildRunner(ModelRunner):
    def build_forward_batch(self, scheduler_output):
        batch = scheduler_output.batch_data
        forward_batch = Mock(forward_mode=batch.forward_mode)
        return forward_batch, batch, batch.forward_mode.is_extend()


class FrameRunner(HaruModelRunner, FakeBuildRunner):
    pass


def frame_batch(**overrides) -> Mock:
    fields = {
        "forward_mode": ForwardMode.EXTEND,
        "extend_lens": [1, 1],
        "prefix_lens": [225, 40],
    }
    return Mock(**(fields | overrides))


def test_live_frames_build_a_decode_forward_and_retire_as_a_prefill() -> None:
    runner = object.__new__(FrameRunner)
    batch = frame_batch()

    forward_batch, schedule_batch, is_prefill = runner.build_forward_batch(
        Mock(batch_data=batch)
    )

    assert forward_batch.forward_mode == ForwardMode.DECODE
    assert schedule_batch is batch
    assert batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"extend_lens": [225], "prefix_lens": [0]}, id="prompt"),
        pytest.param(
            {"extend_lens": [1, 225], "prefix_lens": [40, 0]}, id="frame-beside-prompt"
        ),
        pytest.param({"prefix_lens": [40, 0]}, id="one-position-prompt"),
    ],
)
def test_a_step_with_a_prompt_is_built_as_an_extend(overrides: dict) -> None:
    runner = object.__new__(FrameRunner)

    forward_batch, _, is_prefill = runner.build_forward_batch(
        Mock(batch_data=frame_batch(**overrides))
    )

    assert forward_batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill


class FakeCodecStream:
    def __init__(self) -> None:
        self.frames = 0

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        self.frames += 1
        return waveform

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents

    def reset(self) -> None:
        self.frames = 0


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[HaruSessionAdapter]:
    monkeypatch.setattr(haru_runner, "build_prompt", Mock())
    monkeypatch.setattr(haru_runner, "Tokenizer", Mock())
    monkeypatch.setattr(
        haru_runner, "open_stream", lambda codec, backend: FakeCodecStream()
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8,
            pad_token_id=100,
            eop_token_id=101,
            lm=SimpleNamespace(eos_token_id=None),
        ),
        codec=Mock(),
        device=torch.device("cpu"),
    )
    session_adapter = HaruSessionAdapter(
        Mock(model=model),
        model_path="Haru-4B",
        context_length=64,
        codec_backend="torch",
        max_sessions=MAX_SESSIONS,
        reference_cache_bytes=0,
    )
    yield session_adapter
    session_adapter.prompt_builder.shutdown()


def test_every_conversation_opens_on_a_reset_codec_stream(
    adapter: HaruSessionAdapter,
) -> None:
    for open_index in range(1, 2 * MAX_SESSIONS):
        sessions = [
            SessionIdentity(f"session-{slot}", open_index)
            for slot in range(MAX_SESSIONS)
        ]
        for session in sessions:
            adapter.open(session, OmniRequest(inputs=None, params={}))
        codecs = [adapter.states[session].codec for session in sessions]
        assert len({id(codec) for codec in codecs}) == MAX_SESSIONS
        assert not adapter.codec_streams
        for session, codec in zip(sessions, codecs, strict=True):
            assert codec.frames == 0
            codec.encode(torch.zeros(1, 8))
            adapter.close(session)
        assert len(adapter.codec_streams) == MAX_SESSIONS


def test_a_codec_stream_returns_once_however_its_conversation_ends(
    adapter: HaruSessionAdapter,
) -> None:
    refused = SessionIdentity("refused")
    with pytest.raises(ValueError, match="instructions"):
        adapter.open(refused, OmniRequest(inputs=None, params={"instructions": 7}))
    adapter.close(refused)
    assert len(adapter.codec_streams) == MAX_SESSIONS

    closed_twice = SessionIdentity("closed-twice")
    adapter.open(closed_twice, OmniRequest(inputs=None, params={}))
    adapter.close(closed_twice)
    adapter.close(closed_twice)
    assert len(adapter.codec_streams) == MAX_SESSIONS


def test_closing_a_session_skips_its_queued_prompt(adapter: HaruSessionAdapter) -> None:
    """A closed conversation still built its prompt ahead of the next caller."""
    release_worker = Event()
    adapter.prompt_builder.submit(release_worker.wait)
    try:
        session = SessionIdentity("closed")
        adapter.open(session, OmniRequest(inputs=None, params={}))
        queued_prompt = adapter.states[session].prompt
        adapter.close(session)
        assert queued_prompt.cancelled()
    finally:
        release_worker.set()


def test_a_prompt_that_fails_to_build_fails_the_first_step_of_its_conversation(
    adapter: HaruSessionAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        haru_runner, "build_prompt", Mock(side_effect=RuntimeError("no voice"))
    )
    session = SessionIdentity("session")
    request = OmniRequest(inputs=None, params={})
    adapter.open(session, request)

    with pytest.raises(RuntimeError, match="no voice"):
        adapter.build(
            session,
            TimedChunk("audio", 0, 0, 0, b"", format="pcm16"),
            StagePayload(request_id="frame-0", request=request, data=None),
        )
    adapter.close(session)
    assert len(adapter.codec_streams) == MAX_SESSIONS


def test_a_torch_codec_stream_resets_outside_inference_mode_after_stepping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(haru_runner, "Tokenizer", Mock())
    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=2,
            encoder_depths=[1, 1, 1, 1, 1, 1, 1],
            decoder_depths=[1, 1, 1, 1, 1, 1, 1],
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=codec.config.frame_samples,
            pad_token_id=100,
            eop_token_id=101,
            latent_dim=64,
            lm=SimpleNamespace(vocab_size=128, eos_token_id=None),
        ),
        codec=codec,
        device=torch.device("cpu"),
        user_audio_proj=lambda latents: latents,
    )
    session_adapter = HaruSessionAdapter(
        Mock(model=model),
        model_path="Haru-4B",
        context_length=64,
        codec_backend="torch",
        max_sessions=1,
        reference_cache_bytes=0,
    )
    try:
        session = SessionIdentity("torch-codec-session")
        request = OmniRequest(inputs=None, params={})
        session_adapter.open(session, request)
        state = session_adapter.states[session]
        state.positions = 1
        state.previous_token = 100
        state.previous_latent = torch.zeros((1, 1, 64))
        frame = bytes(2 * codec.config.frame_samples)
        with torch.no_grad():
            session_adapter.build(
                session,
                TimedChunk("audio", 1, 0, 0, frame, format="pcm16"),
                StagePayload(request_id="frame-1", request=request, data=None),
            )
            session_adapter.close(session)
        assert len(session_adapter.codec_streams) == 1
    finally:
        session_adapter.prompt_builder.shutdown()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graph replay")
def test_audio_head_replay_preserves_each_conversations_feedback() -> None:
    from sglang_omni.models.haru.meanflow_head import MeanFlowHead
    from sglang_omni.models.haru.model_config import HeadConfig

    device = torch.device("cuda", torch.cuda.current_device())
    config = HeadConfig(hidden_size=64, num_layers=1)
    runner = object.__new__(HaruModelRunner)
    runner.model = SimpleNamespace(
        config=SimpleNamespace(
            lm=SimpleNamespace(hidden_size=config.hidden_size),
            latent_dim=config.latent_dim,
        ),
        device=device,
        dtype=torch.bfloat16,
        head=MeanFlowHead(config).to(device, torch.bfloat16).eval(),
        unscale_latents=lambda x: x.float() * 2 - 1,
    )
    runner.capture_audio_head(MAX_SESSIONS)
    assert runner.audio_head_graphs
    saved = []
    for batch in (2, 1, 2, 3):
        hidden = torch.randn(batch, config.hidden_size, device=device)
        noise = torch.randn(
            batch, config.latent_dim, device=device, dtype=torch.bfloat16
        )
        guidance = torch.linspace(1.0, 2.0, batch, device=device)
        expected = runner.model.unscale_latents(
            runner.model.head.sample(hidden, noise, guidance)
        )
        actual = runner.sample_audio(hidden, noise, guidance)
        saved.append((actual, expected))
    for actual, expected in saved:
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)],
)
@pytest.mark.parametrize("mode", ["greedy", "top_k", "mixed"])
def test_text_draws_preserve_each_conversations_generator(
    device: str, mode: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    else:
        pass
    from sglang_omni.models.haru.config import HaruSampling
    from sglang_omni.models.haru.sampling import sample_token

    samplings = [
        HaruSampling(temperature=0.0 if mode == "greedy" else 0.7) for _ in range(4)
    ]
    if mode == "mixed":
        samplings[0] = HaruSampling(temperature=0)
        samplings[1] = HaruSampling(top_p=0.65)
        samplings[2] = HaruSampling(top_k=53)
    else:
        pass
    states = [
        SimpleNamespace(
            sampling=sampling, generator=torch.Generator(device=device).manual_seed(i)
        )
        for i, sampling in enumerate(samplings)
    ]
    reference = [
        torch.Generator(device=device).manual_seed(i) for i in range(len(states))
    ]
    for _ in range(4):
        logits = torch.randn(4, 128, device=device)
        expected = torch.cat(
            [
                sample_token(
                    row[None],
                    sampling.temperature,
                    sampling.top_k,
                    sampling.top_p,
                    generator,
                )
                for row, sampling, generator in zip(
                    logits, samplings, reference, strict=True
                )
            ]
        )
        assert torch.equal(haru_runner.sample_text(logits, states), expected)
        for state, generator in zip(states, reference, strict=True):
            assert torch.equal(state.generator.get_state(), generator.get_state())
