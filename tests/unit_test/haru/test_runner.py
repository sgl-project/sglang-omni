# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

import struct
from collections.abc import Iterator
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.haru import runner as haru_runner
from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.config import HaruSampling
from sglang_omni.models.haru.dynamic_codec import DynamicCodec, DynamicCodecDirection
from sglang_omni.models.haru.model_config import BackboneConfig, CodecConfig, HaruConfig
from sglang_omni.models.haru.runner import (
    HaruModelRunner,
    HaruRequestData,
    HaruSessionAdapter,
    HaruSessionState,
)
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
        assert not adapter.codec_slots
        for session, codec in zip(sessions, codecs, strict=True):
            assert codec.frames == 0
            codec.encode(torch.zeros(1, 8))
            adapter.close(session)
        assert len(adapter.codec_slots) == MAX_SESSIONS


def test_a_codec_stream_returns_once_however_its_conversation_ends(
    adapter: HaruSessionAdapter,
) -> None:
    refused = SessionIdentity("refused")
    with pytest.raises(ValueError, match="instructions"):
        adapter.open(refused, OmniRequest(inputs=None, params={"instructions": 7}))
    adapter.close(refused)
    assert len(adapter.codec_slots) == MAX_SESSIONS

    closed_twice = SessionIdentity("closed-twice")
    adapter.open(closed_twice, OmniRequest(inputs=None, params={}))
    adapter.close(closed_twice)
    adapter.close(closed_twice)
    assert len(adapter.codec_slots) == MAX_SESSIONS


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
    assert len(adapter.codec_slots) == MAX_SESSIONS


def conversation(slot: int, positions: int) -> HaruSessionState:
    detokenizer = Mock()
    detokenizer.push.side_effect = lambda token: f"token-{token}"
    return HaruSessionState(
        sampling=HaruSampling(seed=100 + slot),
        prompt=Future(),
        codec=None,
        codec_slot=slot,
        generator=torch.Generator().manual_seed(100 + slot),
        detokenizer=detokenizer,
        dry_state=None,
        positions=positions,
        previous_token=torch.tensor([slot]),
        previous_latent=torch.tensor([[float(slot), float(slot + 1)]]),
    )


def test_dynamic_close_resets_both_directions_and_returns_the_slot_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CodecGraph:
        def __init__(self) -> None:
            self.input = torch.zeros(1, 4)
            self.states = [[torch.zeros(1, 2)] for _ in range(2)]
            self.live_state_index = 0

        def step(self, frames: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            source = self.states[self.live_state_index][0]
            target = self.states[1 - self.live_state_index][0]
            target.copy_(source + frames.reshape(1, -1)[:, :2])
            self.live_state_index = 1 - self.live_state_index
            return target[:, None].to(dtype, copy=True)

    dynamic = object.__new__(DynamicCodec)
    dynamic.encoder = DynamicCodecDirection(
        {1: CodecGraph()}, MAX_SESSIONS, torch.float32
    )
    dynamic.decoder = DynamicCodecDirection(
        {1: CodecGraph()}, MAX_SESSIONS, torch.float32
    )
    monkeypatch.setattr(
        haru_runner, "resolve_codec_backend", lambda codec, backend: "triton"
    )
    monkeypatch.setattr(haru_runner, "DynamicCodec", lambda codec, capacity: dynamic)

    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=1,
            latent_dim=2,
            ratios=(2, 2),
            encoder_depths=(0, 0, 0),
            decoder_depths=(0, 0, 0),
        )
    )
    codec.silence_latent = torch.zeros(2)
    config = HaruConfig(
        frame_samples=4,
        latent_dim=2,
        pad_token_id=3,
        eop_token_id=4,
        lm=BackboneConfig(hidden_size=2, vocab_size=8),
        codec=codec.config,
    )
    Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(
        str(tmp_path / "tokenizer.json")
    )
    model = SimpleNamespace(
        config=config,
        codec=codec,
        device=torch.device("cpu"),
        embed=lambda tokens, model_latents, user_latents, *masks: model_latents
        + user_latents,
        frame_embeddings=torch.zeros(MAX_SESSIONS, 2),
    )
    worker = SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=model))
    runner = HaruModelRunner(worker, None)
    adapter = HaruSessionAdapter(
        runner,
        model_path=str(tmp_path),
        context_length=64,
        codec_backend="triton",
        max_sessions=MAX_SESSIONS,
        reference_cache_bytes=0,
    )
    request = OmniRequest(inputs=None, params={"seed": 42})

    def build(session: SessionIdentity, pcm: bytes) -> HaruRequestData:
        return adapter.build(
            session,
            TimedChunk("audio", 0, 0, 0, pcm, format="pcm16"),
            StagePayload(request_id="frame", request=request, data=None),
        )

    def advance(session: SessionIdentity, pcm: bytes) -> None:
        state = adapter.states[session]
        state.previous_token = torch.tensor([1])
        state.previous_latent = torch.zeros(1, 2)
        frame = build(session, pcm)
        assert frame.input_waveform is not None and frame.user_latent is None
        retained = state.positions
        runner.before_prefill(
            SimpleNamespace(forward_mode=ForwardMode.DECODE),
            SimpleNamespace(prefix_lens=[retained], extend_lens=[1]),
            [SimpleNamespace(data=frame)],
        )
        assert frame.input_waveform is None and state.positions == retained + 1
        dynamic.decoder.step([state.codec_slot], torch.ones(1, 1, 2))

    try:
        sessions = [SessionIdentity("first"), SessionIdentity("other")]
        for session in sessions:
            adapter.open(session, request)
            assert adapter.states[session].codec is None
            build(session, b"")
            advance(session, struct.pack("<4h", 8192, 16384, 0, 0))
        assert not adapter.codec_streams
        assert runner.dynamic_codec is dynamic
        slot = adapter.states[sessions[0]].codec_slot
        other_slot = adapter.states[sessions[1]].codec_slot
        directions = (dynamic.encoder, dynamic.decoder)
        other_states = [
            direction.state[0][other_slot].clone() for direction in directions
        ]
        for direction in directions:
            assert torch.count_nonzero(direction.state[0][slot]) > 0

        adapter.close(sessions[0])
        adapter.close(sessions[0])
        assert adapter.codec_slots.count(slot) == 1
        for direction, other_state in zip(directions, other_states, strict=True):
            assert torch.count_nonzero(direction.state[0][slot]) == 0
            assert torch.equal(direction.state[0][other_slot], other_state)

        replacement = SessionIdentity("replacement")
        adapter.open(replacement, request)
        state = adapter.states[replacement]
        assert state.codec_slot == slot and state.codec is None
        assert state.positions == 0 and state.previous_latent is None
        build(replacement, b"")
        advance(replacement, bytes(8))
        assert torch.count_nonzero(dynamic.encoder.state[0][slot]) == 0
        adapter.close(replacement)
        adapter.close(sessions[1])
    finally:
        adapter.prompt_builder.shutdown()


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.DECODE])
def test_before_prefill_materializes_only_selected_frames_once(
    mode: ForwardMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=1,
            latent_dim=2,
            encoder_depths=(0,) * 6,
            decoder_depths=(0,) * 6,
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(frame_samples=4, lm=SimpleNamespace(vocab_size=128)),
        codec=codec,
        embed=lambda tokens, previous, user: previous + user,
        frame_embeddings=torch.zeros(8, 2),
    )
    states = [
        conversation(slot, positions) for slot, positions in enumerate((2, 3, 5, 6, 8))
    ]
    adapter = object.__new__(HaruSessionAdapter)
    adapter.model, adapter.context_length = model, 64
    sessions = [SessionIdentity(f"session-{slot}") for slot in range(len(states))]
    adapter.states = dict(zip(sessions, states, strict=True))
    monkeypatch.setattr(haru_runner, "Req", Mock())
    monkeypatch.setattr(haru_runner, "SamplingParams", Mock())

    def build(slot: int) -> HaruRequestData:
        pcm = struct.pack("<4h", 1000 * slot, -1000 * slot, 0, 32767)
        payload = StagePayload(
            request_id=f"frame-{slot}",
            request=OmniRequest(inputs=None, params={}),
            data=None,
        )
        return adapter.build(
            sessions[slot],
            TimedChunk("audio", 0, 0, slot, pcm, format="pcm16"),
            payload,
        )

    prompt = HaruRequestData(
        state=states[0],
        input_embeddings=torch.zeros(2, 2),
        user_latent=None,
        retained_positions=0,
    )
    materialized = HaruRequestData(
        state=states[2],
        input_embeddings=None,
        user_latent=torch.tensor([[[0.25, 0.5]]]),
        retained_positions=4,
    )
    pending = {slot: build(slot) for slot in (1, 3, 4)}
    assert all(request.input_waveform is not None for request in pending.values())
    assert [state.positions for state in states] == [2, 3, 5, 6, 8]
    adapter.context_length = 9
    with pytest.raises(haru_runner.ContextExhaustedError):
        build(4)
    adapter.context_length = 64

    encoder = Mock()
    encoder.step.side_effect = lambda slots, frames: frames[:, None, :2]
    runner = object.__new__(HaruModelRunner)
    runner.model = model
    runner.dynamic_codec = SimpleNamespace(encoder=encoder)
    selected = [pending[3], materialized, pending[1]]
    if mode == ForwardMode.EXTEND:
        selected.insert(0, prompt)
    else:
        pass
    requests = [SimpleNamespace(data=request) for request in selected]
    prefixes = [request.retained_positions for request in selected]
    lengths = [2 if request is prompt else 1 for request in selected]
    forward = SimpleNamespace(
        forward_mode=mode,
        replace_embeds=None,
        input_ids=torch.zeros(sum(lengths), dtype=torch.long),
    )
    initial_rng = [state.generator.get_state() for state in states]
    for invalid_prefixes, invalid_lengths in (
        ([*prefixes[:-1], prefixes[-1] + 1], lengths),
        (prefixes, [*lengths[:-1], lengths[-1] + 1]),
    ):
        with pytest.raises(RuntimeError, match="out of sync"):
            runner.before_prefill(
                forward,
                SimpleNamespace(
                    prefix_lens=invalid_prefixes, extend_lens=invalid_lengths
                ),
                requests,
            )
    encoder.step.assert_not_called()
    for state, rng in zip(states, initial_rng, strict=True):
        assert torch.equal(state.generator.get_state(), rng)

    references = [
        torch.Generator().manual_seed(100 + slot) for slot in range(len(states))
    ]
    expected = {
        slot: codec.sample(
            pending[slot].input_waveform[:, None, :2], references[slot]
        ).float()
        for slot in (3, 1)
    }
    schedule = SimpleNamespace(prefix_lens=prefixes, extend_lens=lengths)
    for _ in range(2):
        runner.before_prefill(forward, schedule, requests)
        encoder.step.assert_called_once()
        assert encoder.step.call_args.args[0] == [3, 1]
        for slot in (3, 1):
            assert pending[slot].input_waveform is None
            assert torch.equal(pending[slot].user_latent, expected[slot])
        assert [state.positions for state in states] == [2, 4, 5, 7, 8]
        assert pending[4].input_waveform is not None
        for state, reference in zip(states, references, strict=True):
            assert torch.equal(state.generator.get_state(), reference.get_state())
        embeddings = torch.cat([request.input_embeddings for request in selected])
        if mode == ForwardMode.DECODE:
            assert torch.equal(model.frame_embeddings[: len(selected)], embeddings)
        else:
            assert torch.equal(
                get_omni_prefill_inputs(forward).input_embeds, embeddings
            )


def test_post_prefill_decodes_in_scheduler_order_and_keeps_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = [conversation(slot, 1) for slot in (3, 1, 2)]
    requests = [
        SimpleNamespace(
            data=HaruRequestData(
                state=state,
                input_embeddings=None,
                user_latent=None,
                retained_positions=1,
            )
        )
        for state in states
    ]
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=4,
            sample_rate=24000,
            latent_dim=2,
            pad_token_id=3,
            eop_token_id=4,
            lm=SimpleNamespace(eos_token_id=None),
        ),
        dtype=torch.float32,
        stream_weight=torch.zeros(2, 2),
    )
    latents = torch.tensor([[0.1, 0.2], [-0.3, 0.4], [0.5, -0.6]])
    audio = torch.tensor([[-2.0, -0.5, 0.5, 2.0], [0, 0.25, -0.25, 1], [1, 0, 0, -1]])
    decoder = Mock()
    decoder.step.return_value = audio
    runner = object.__new__(HaruModelRunner)
    runner.model = model
    runner.dynamic_codec = SimpleNamespace(decoder=decoder)
    runner.sample_audio = Mock(return_value=latents)
    tokens = torch.tensor([0, 1, 2])
    monkeypatch.setattr(haru_runner, "sample_text", Mock(return_value=tokens))
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=torch.zeros(3, 5), hidden_states=torch.zeros(3, 2)
        ),
        next_token_ids=None,
    )
    runner.post_prefill(result, None, SimpleNamespace(), requests)

    assert decoder.step.call_args.args[0] == [3, 1, 2]
    assert torch.equal(decoder.step.call_args.args[1], latents[:, None])
    assert torch.equal(result.next_token_ids, tokens)
    expected_pcm = [
        (-32767, -16384, 16384, 32767),
        (0, 8192, -8192, 32767),
        (32767, 0, 0, -32767),
    ]
    for row, (state, request) in enumerate(zip(states, requests, strict=True)):
        assert torch.equal(state.previous_token, tokens[row : row + 1])
        assert torch.equal(state.previous_latent, latents[row : row + 1])
        assert request.data.frame.payload == {
            "text": f"token-{row}",
            "pcm": struct.pack("<4h", *expected_pcm[row]),
        }
        assert request.data.frame.seq == 0
        assert state.frame_index == 1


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
        assert len(session_adapter.codec_slots) == 1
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
