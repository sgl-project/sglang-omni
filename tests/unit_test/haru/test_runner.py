# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from haru.config import CodecConfig
from haru.models.vibevoice_codec import VibeVoiceCodec
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.haru import runner as haru_runner
from sglang_omni.models.haru.config import HaruSampling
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
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
    monkeypatch.setattr(
        haru_runner, "open_stream", lambda codec, backend: FakeCodecStream()
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8, pad_token_id=100, eop_token_id=101, eos_token_id=None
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
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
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
            eos_token_id=None,
            latent_dim=64,
            lm={"vocab_size": 128},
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


VOCAB_SIZE = 128
HIDDEN_SIZE = 8
LATENT_DIM = 4
GREEDY = HaruSampling(temperature=0)
DEFAULT = HaruSampling()
WIDE = HaruSampling(top_k=1000)
NARROW = HaruSampling(temperature=1.0, top_k=3)
NUCLEUS = HaruSampling(top_p=0.8)
MIXED = [GREEDY, DEFAULT, WIDE, GREEDY, NARROW, NUCLEUS, DEFAULT, WIDE]


def sampling_step(
    samplings: list[HaruSampling], logits: torch.Tensor, seeds: list[int]
) -> tuple[list[int], torch.Tensor, list[torch.Generator]]:
    drawn_noise = []

    def sample_latents(hidden_rows, noise, guidance_scales):
        drawn_noise.append(noise)
        return noise

    runner = object.__new__(HaruModelRunner)
    runner.model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8,
            sample_rate=24_000,
            pad_token_id=0,
            eop_token_id=1,
            eos_token_id=None,
            latent_dim=LATENT_DIM,
        ),
        stream_logits=lambda hidden_rows: hidden_rows[:, :2].float(),
        dtype=torch.float32,
        head=SimpleNamespace(sample=sample_latents),
        unscale_latents=lambda latents: latents,
    )
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                state=SimpleNamespace(
                    sampling=sampling,
                    generator=generator,
                    dry_state=None,
                    previous_token=None,
                    codec=None,
                    detokenizer=Mock(push=Mock(return_value="")),
                    frame_index=0,
                ),
                stage_payload=SimpleNamespace(data=None),
            )
        )
        for sampling, generator in zip(samplings, generators, strict=True)
    ]
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=logits.clone(),
            hidden_states=torch.zeros(len(samplings), HIDDEN_SIZE),
        )
    )
    runner.post_prefill(result, None, Mock(), requests)
    return result.next_token_ids.tolist(), drawn_noise[0], generators


def random_logits(rows: int) -> torch.Tensor:
    return torch.randn(rows, VOCAB_SIZE, generator=torch.Generator().manual_seed(7))


def tied_logits(rows: int) -> torch.Tensor:
    return torch.randint(
        0, 3, (rows, VOCAB_SIZE), generator=torch.Generator().manual_seed(7)
    ).float()


@pytest.mark.parametrize("logits", [random_logits, tied_logits])
def test_a_mixed_step_samples_each_conversation_as_it_would_alone(logits) -> None:
    batch_logits = logits(len(MIXED))
    seeds = list(range(len(MIXED)))

    tokens, noise, generators = sampling_step(MIXED, batch_logits, seeds)

    for row, sampling in enumerate(MIXED):
        alone_tokens, alone_noise, (alone_generator,) = sampling_step(
            [sampling], batch_logits[row : row + 1], [seeds[row]]
        )
        assert tokens[row] == alone_tokens[0]
        assert torch.equal(noise[row], alone_noise[0])
        assert torch.equal(generators[row].get_state(), alone_generator.get_state())


def test_each_generator_draws_the_token_then_the_noise() -> None:
    _, noise, _ = sampling_step(MIXED, random_logits(len(MIXED)), [3] * len(MIXED))

    for row, sampling in enumerate(MIXED):
        generator = torch.Generator().manual_seed(3)
        if sampling.temperature > 0:
            torch.rand((1, 1), generator=generator)
        else:
            pass
        assert torch.equal(noise[row], torch.randn(LATENT_DIM, generator=generator))


def test_greedy_conversations_take_the_argmax() -> None:
    logits = random_logits(3)

    tokens, _, _ = sampling_step([GREEDY] * 3, logits, [0, 1, 2])

    logits[:, :2] = 0
    assert tokens == logits.argmax(dim=-1).tolist()


@pytest.mark.parametrize(
    "samplings, top_ks",
    [
        pytest.param([DEFAULT] * 4, [25], id="one-top-k"),
        pytest.param(MIXED, [25, VOCAB_SIZE, 3], id="mixed"),
        pytest.param([GREEDY] * 4, [], id="greedy"),
    ],
)
def test_conversations_that_share_a_top_k_share_one_topk(
    samplings: list[HaruSampling],
    top_ks: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topk = torch.topk
    calls = []

    def counted_topk(values, k, *args, **kwargs):
        calls.append(k)
        return topk(values, k, *args, **kwargs)

    monkeypatch.setattr(torch, "topk", counted_topk)

    sampling_step(samplings, random_logits(len(samplings)), [0] * len(samplings))

    assert calls == top_ks
