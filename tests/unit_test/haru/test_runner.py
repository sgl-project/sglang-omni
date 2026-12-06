# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

import sys
from collections.abc import Iterator
from concurrent.futures import Future
from struct import pack
from types import ModuleType, SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from haru.config import CodecConfig
from haru.models.vibevoice_codec import VibeVoiceCodec
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.haru import runner as haru_runner
from sglang_omni.models.haru.runner import (
    HaruModelRunner,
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


class FakeCodecStreamBehavior:
    def __init__(self, audio_value: float = 0.0) -> None:
        self.frames = 0
        self.encode_calls = 0
        self.decode_calls = 0
        self.audio_value = audio_value
        self.decoded_latents: list[torch.Tensor] = []

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        self.frames += 1
        self.encode_calls += 1
        return waveform

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        self.decoded_latents.append(latents.clone())
        return torch.full((latents.shape[0], 1), self.audio_value)

    def reset(self) -> None:
        self.frames = 0


class FakeCodecStream(FakeCodecStreamBehavior, haru_runner.TorchCodecStream):
    pass


class FakeTritonCodecStream(FakeCodecStreamBehavior):
    pass


class FakeDynamicDecoder:
    def __init__(
        self,
        slot_capacity: int,
        *,
        audio_values: list[float] | None = None,
    ) -> None:
        self.state = torch.zeros(slot_capacity)
        self.audio_values = audio_values
        self.calls: list[tuple[list[int], torch.Tensor]] = []
        self.reset_slots: list[int] = []

    def decode(self, decoder_slots: list[int], latents: torch.Tensor) -> torch.Tensor:
        self.calls.append((decoder_slots.copy(), latents.clone()))
        if self.audio_values is None:
            return latents[:, 0, :1]
        else:
            return torch.tensor(self.audio_values, device=latents.device).view(-1, 1)

    def reset(self, decoder_slot: int) -> None:
        self.reset_slots.append(decoder_slot)
        self.state[decoder_slot].zero_()


def make_session_adapter(
    monkeypatch: pytest.MonkeyPatch,
    codec_backend: Literal["torch", "triton", "auto"],
    stream_class: type[FakeCodecStreamBehavior] = FakeCodecStream,
) -> HaruSessionAdapter:
    monkeypatch.setattr(haru_runner, "build_prompt", Mock())
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
    monkeypatch.setattr(
        haru_runner, "open_stream", lambda codec, backend: stream_class()
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8, pad_token_id=100, eop_token_id=101, eos_token_id=None
        ),
        codec=Mock(),
        device=torch.device("cpu"),
    )
    runner = SimpleNamespace(model=model, dynamic_decoder=None)
    return HaruSessionAdapter(
        runner,
        model_path="Haru-4B",
        context_length=64,
        codec_backend=codec_backend,
        max_sessions=MAX_SESSIONS,
    )


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[HaruSessionAdapter]:
    session_adapter = make_session_adapter(monkeypatch, "torch")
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
        decoder_slots = [adapter.states[session].decoder_slot for session in sessions]
        assert len({id(codec) for codec in codecs}) == MAX_SESSIONS
        assert len(set(decoder_slots)) == MAX_SESSIONS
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


def test_close_resets_the_decoder_slot_before_reuse(
    adapter: HaruSessionAdapter,
) -> None:
    decoder = FakeDynamicDecoder(MAX_SESSIONS)
    adapter.runner.dynamic_decoder = decoder
    first_session = SessionIdentity("first-session")
    other_session = SessionIdentity("other-session")
    adapter.open(first_session, OmniRequest(inputs=None, params={}))
    adapter.open(other_session, OmniRequest(inputs=None, params={}))
    decoder_slot = adapter.states[first_session].decoder_slot
    other_slot = adapter.states[other_session].decoder_slot
    assert decoder_slot != other_slot
    decoder.state[decoder_slot] = 17
    decoder.state[other_slot] = 23

    adapter.close(first_session)

    assert decoder.reset_slots == [decoder_slot]
    assert decoder.state[decoder_slot] == 0
    assert decoder.state[other_slot] == 23
    assert adapter.codec_slots[-1][1] == decoder_slot

    next_session = SessionIdentity("next-session")
    adapter.open(next_session, OmniRequest(inputs=None, params={}))
    assert adapter.states[next_session].decoder_slot == decoder_slot
    assert decoder.state[decoder_slot] == 0
    adapter.close(next_session)
    assert decoder.state[other_slot] == 23
    adapter.close(other_session)


@pytest.mark.parametrize(
    ("requested_backend", "stream_class", "uses_dynamic_decoder"),
    [
        ("torch", FakeCodecStream, False),
        ("triton", FakeTritonCodecStream, True),
        ("auto", FakeCodecStream, False),
        ("auto", FakeTritonCodecStream, True),
    ],
    ids=("explicit-torch", "explicit-triton", "auto-torch", "auto-triton"),
)
def test_adapter_uses_the_factory_selected_backend(
    monkeypatch: pytest.MonkeyPatch,
    requested_backend: Literal["torch", "triton", "auto"],
    stream_class: type[FakeCodecStreamBehavior],
    uses_dynamic_decoder: bool,
) -> None:
    if uses_dynamic_decoder:
        dynamic_module = ModuleType("sglang_omni.models.haru.dynamic_decoder")
        dynamic_module.DynamicDecoder = lambda codec, slot_capacity: FakeDynamicDecoder(
            slot_capacity
        )
        monkeypatch.setitem(
            sys.modules, "sglang_omni.models.haru.dynamic_decoder", dynamic_module
        )
    else:
        monkeypatch.delitem(
            sys.modules,
            "sglang_omni.models.haru.dynamic_decoder",
            raising=False,
        )
    session_adapter = make_session_adapter(monkeypatch, requested_backend, stream_class)
    try:
        if uses_dynamic_decoder:
            assert isinstance(
                session_adapter.runner.dynamic_decoder, FakeDynamicDecoder
            )
            assert all(
                stream.encode_calls == 1 and stream.decode_calls == 0
                for stream, _ in session_adapter.codec_slots
            )
        else:
            assert session_adapter.runner.dynamic_decoder is None
            assert all(
                stream.encode_calls == 1 and stream.decode_calls == 1
                for stream, _ in session_adapter.codec_slots
            )
            assert "sglang_omni.models.haru.dynamic_decoder" not in sys.modules
    finally:
        session_adapter.prompt_builder.shutdown()


def run_post_prefill(
    codec_streams: list[FakeCodecStreamBehavior],
    decoder_slots: list[int],
    dynamic_decoder: FakeDynamicDecoder | None,
) -> tuple[SimpleNamespace, list[SimpleNamespace]]:
    batch_size = len(codec_streams)
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=1,
            sample_rate=24_000,
            pad_token_id=0,
            eop_token_id=1,
            eos_token_id=None,
            latent_dim=1,
        ),
        dtype=torch.float32,
        stream_logits=lambda hidden_rows: torch.zeros(
            (len(hidden_rows), 2), device=hidden_rows.device
        ),
        head=SimpleNamespace(
            sample=lambda hidden_rows, noise, guidance_scale: torch.arange(
                batch_size, device=hidden_rows.device, dtype=torch.float32
            ).view(-1, 1)
        ),
        unscale_latents=lambda latents: latents,
    )
    runner = object.__new__(HaruModelRunner)
    runner.model = model
    runner.dynamic_decoder = dynamic_decoder
    states = [
        HaruSessionState(
            sampling=SimpleNamespace(
                temperature=0.0,
                top_k=1,
                top_p=1.0,
                eop_bias=0.0,
                speak_first=False,
                guidance_scale=1.0,
            ),
            prompt=Future(),
            codec=codec_stream,
            decoder_slot=decoder_slot,
            generator=torch.Generator(),
            detokenizer=Mock(push=Mock(return_value="")),
            dry_state=None,
        )
        for codec_stream, decoder_slot in zip(codec_streams, decoder_slots, strict=True)
    ]
    requests = [
        SimpleNamespace(data=SimpleNamespace(state=state, frame=None))
        for state in states
    ]
    logits = torch.zeros((batch_size, 4))
    logits[:, 2] = 1
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=logits, hidden_states=torch.zeros((batch_size, 1))
        ),
        next_token_ids=None,
    )
    runner.post_prefill(result, None, None, requests)
    return result, requests


@pytest.mark.parametrize("use_dynamic_decoder", [False, True], ids=("torch", "triton"))
def test_post_prefill_routes_audio_in_scheduler_order(
    use_dynamic_decoder: bool,
) -> None:
    codec_streams = [FakeCodecStream(0.25), FakeCodecStream(0.5)]
    dynamic_decoder = (
        FakeDynamicDecoder(0, audio_values=[0.25, 0.5]) if use_dynamic_decoder else None
    )

    result, requests = run_post_prefill(codec_streams, [3, 1], dynamic_decoder)

    if use_dynamic_decoder:
        assert dynamic_decoder is not None
        assert len(dynamic_decoder.calls) == 1
        assert dynamic_decoder.calls[0][0] == [3, 1]
        assert dynamic_decoder.calls[0][1].flatten().tolist() == [0.0, 1.0]
        assert all(not stream.decoded_latents for stream in codec_streams)
    else:
        assert [
            stream.decoded_latents[0].flatten().tolist() for stream in codec_streams
        ] == [[0.0], [1.0]]
    assert [request.data.frame.payload["pcm"] for request in requests] == [
        pack("<h", 8192),
        pack("<h", 16384),
    ]
    assert result.next_token_ids.tolist() == [2, 2]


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
        assert len(session_adapter.codec_slots) == 1
    finally:
        session_adapter.prompt_builder.shutdown()
