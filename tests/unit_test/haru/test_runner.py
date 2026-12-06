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
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import OmniPrefillInputs
from sglang_omni.models.haru import runner as haru_runner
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


class FakeDynamicCodecDirection:
    def __init__(
        self,
        direction: Literal["encode", "decode"],
        audio_values: list[float] | None = None,
    ) -> None:
        self.direction = direction
        self.audio_values = audio_values
        self.calls: list[tuple[list[int], torch.Tensor]] = []
        self.reset_slots: list[int] = []

    def step(self, slots: list[int], frames: torch.Tensor) -> torch.Tensor:
        self.calls.append((slots.copy(), frames.clone()))
        if self.direction == "encode":
            return frames.mean(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, 1, 2)
        elif self.audio_values is None:
            return frames[:, 0, :1]
        else:
            return torch.tensor(self.audio_values, device=frames.device).view(-1, 1)

    def reset(self, codec_slot: int) -> None:
        self.reset_slots.append(codec_slot)


class FakeCodecModel:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(frame_samples=8, latent_dim=2)
        self.sample_shapes: list[tuple[int, ...]] = []

    def sample(self, mean: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        self.sample_shapes.append(tuple(mean.shape))
        return mean + torch.randn(mean.shape, generator=generator)


def make_fake_dynamic_codec_direction(
    codec: FakeCodecModel,
    slot_capacity: int,
    direction: Literal["encode", "decode"],
) -> FakeDynamicCodecDirection:
    return FakeDynamicCodecDirection(direction)


def install_fake_dynamic_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    dynamic_module = ModuleType("sglang_omni.models.haru.dynamic_codec")
    dynamic_module.DynamicCodecDirection = make_fake_dynamic_codec_direction
    monkeypatch.setitem(
        sys.modules, "sglang_omni.models.haru.dynamic_codec", dynamic_module
    )


def remove_dynamic_codec_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(
        sys.modules, "sglang_omni.models.haru.dynamic_codec", raising=False
    )


def make_session_adapter(
    monkeypatch: pytest.MonkeyPatch,
    codec_backend: Literal["torch", "triton", "auto"],
    stream_class: type[FakeCodecStreamBehavior] = FakeCodecStream,
) -> HaruSessionAdapter:
    monkeypatch.setattr(haru_runner, "build_prompt", Mock())
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
    opened_streams: list[FakeCodecStreamBehavior] = []

    def open_fake_stream(
        codec: FakeCodecModel,
        backend: Literal["torch", "triton", "auto"],
    ) -> FakeCodecStreamBehavior:
        stream = stream_class()
        opened_streams.append(stream)
        return stream

    monkeypatch.setattr(haru_runner, "open_stream", open_fake_stream)
    if stream_class is FakeTritonCodecStream:
        install_fake_dynamic_codec(monkeypatch)
    else:
        remove_dynamic_codec_module(monkeypatch)
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8,
            pad_token_id=100,
            eop_token_id=101,
            eos_token_id=None,
            sample_rate=24_000,
            lm={"vocab_size": 128},
        ),
        codec=FakeCodecModel(),
        device=torch.device("cpu"),
    )
    runner = SimpleNamespace(
        model=model,
        dynamic_encoder=None,
        dynamic_decoder=None,
        opened_streams=opened_streams,
    )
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
        codec_slots = [adapter.states[session].codec_slot for session in sessions]
        assert len({id(codec) for codec in codecs}) == MAX_SESSIONS
        assert len(set(codec_slots)) == MAX_SESSIONS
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


def test_close_resets_the_codec_slot_before_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_session_adapter(monkeypatch, "triton", FakeTritonCodecStream)
    encoder = adapter.runner.dynamic_encoder
    decoder = adapter.runner.dynamic_decoder
    assert isinstance(encoder, FakeDynamicCodecDirection)
    assert isinstance(decoder, FakeDynamicCodecDirection)
    first_session = SessionIdentity("first-session")
    adapter.open(first_session, OmniRequest(inputs=None, params={}))
    codec_slot = adapter.states[first_session].codec_slot
    adapter.close(first_session)

    assert encoder.reset_slots == [codec_slot]
    assert decoder.reset_slots == [codec_slot]
    assert adapter.codec_slots[-1] == (None, codec_slot)

    next_session = SessionIdentity("next-session")
    adapter.open(next_session, OmniRequest(inputs=None, params={}))
    assert adapter.states[next_session].codec_slot == codec_slot
    adapter.close(next_session)
    assert encoder.reset_slots == [codec_slot, codec_slot]
    assert decoder.reset_slots == [codec_slot, codec_slot]
    adapter.close(next_session)
    assert len(adapter.codec_slots) == MAX_SESSIONS
    assert encoder.reset_slots == [codec_slot, codec_slot]
    assert decoder.reset_slots == [codec_slot, codec_slot]
    adapter.prompt_builder.shutdown()


def test_a_pending_frame_cannot_reach_a_reused_codec_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_session_adapter(monkeypatch, "triton", FakeTritonCodecStream)
    encoder = adapter.runner.dynamic_encoder
    assert isinstance(encoder, FakeDynamicCodecDirection)

    def fake_embed(
        tokens: torch.Tensor,
        previous_latents: torch.Tensor,
        user_latents: torch.Tensor,
    ) -> torch.Tensor:
        return user_latents.reshape(user_latents.shape[0], -1)[:, :1].unsqueeze(1)

    adapter.model.embed = fake_embed
    attached_embeddings: list[torch.Tensor] = []

    def capture_prefill(
        forward_batch: ForwardBatch, prefill: OmniPrefillInputs
    ) -> None:
        attached_embeddings.append(prefill.input_embeds.clone())

    monkeypatch.setattr(
        haru_runner,
        "attach_omni_prefill_inputs",
        capture_prefill,
    )

    first_session = SessionIdentity("pending-session")
    first_payload = OmniRequest(inputs=None, params={})
    adapter.open(first_session, first_payload)
    first_state = adapter.states[first_session]
    first_state.positions = 1
    first_state.previous_token = torch.tensor([1])
    first_state.previous_latent = torch.zeros((1, 2))
    first_waveform = torch.full((8,), 1000, dtype=torch.int16).numpy().tobytes()
    stale_request = adapter.build(
        first_session,
        TimedChunk("audio", 1, 0, 0, first_waveform, format="pcm16"),
        StagePayload(request_id="stale-frame", request=first_payload, data=None),
    )
    assert stale_request.input_waveform is not None
    assert first_state.positions == 1
    assert not encoder.calls
    codec_slot = first_state.codec_slot
    adapter.close(first_session)

    second_session = SessionIdentity("reused-session")
    second_payload = OmniRequest(inputs=None, params={})
    adapter.open(second_session, second_payload)
    second_state = adapter.states[second_session]
    assert second_state.codec_slot == codec_slot
    second_state.positions = 1
    second_state.previous_token = torch.tensor([2])
    second_state.previous_latent = torch.zeros((1, 2))
    second_waveform = torch.full((8,), 3000, dtype=torch.int16).numpy().tobytes()
    current_request = adapter.build(
        second_session,
        TimedChunk("audio", 1, 0, 0, second_waveform, format="pcm16"),
        StagePayload(request_id="current-frame", request=second_payload, data=None),
    )
    runner = object.__new__(HaruModelRunner)
    runner.model = adapter.model
    runner.dynamic_encoder = encoder
    runner.dynamic_decoder = adapter.runner.dynamic_decoder
    runner.before_prefill(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND),
        SimpleNamespace(prefix_lens=[1], extend_lens=[1]),
        [SimpleNamespace(data=current_request)],
    )

    assert encoder.calls[0][0] == [codec_slot]
    assert torch.equal(
        encoder.calls[0][1], torch.full((1, 8), 3000 / 32768, dtype=torch.float32)
    )
    assert stale_request.input_waveform is not None
    assert first_state.positions == 1
    assert second_state.positions == 2
    assert len(attached_embeddings) == 1
    adapter.close(second_session)
    assert len(adapter.codec_slots) == MAX_SESSIONS
    adapter.prompt_builder.shutdown()


@pytest.mark.parametrize(
    ("requested_backend", "stream_class", "uses_dynamic_codec"),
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
    uses_dynamic_codec: bool,
) -> None:
    session_adapter = make_session_adapter(monkeypatch, requested_backend, stream_class)
    try:
        if uses_dynamic_codec:
            assert isinstance(
                session_adapter.runner.dynamic_encoder, FakeDynamicCodecDirection
            )
            assert isinstance(
                session_adapter.runner.dynamic_decoder, FakeDynamicCodecDirection
            )
            assert (
                session_adapter.runner.dynamic_encoder
                is not session_adapter.runner.dynamic_decoder
            )
            assert len(session_adapter.runner.opened_streams) == 1
            assert session_adapter.runner.opened_streams[0].encode_calls == 0
            assert session_adapter.runner.opened_streams[0].decode_calls == 0
            assert all(stream is None for stream, _ in session_adapter.codec_slots)
            assert session_adapter.runner.dynamic_encoder.direction == "encode"
            assert session_adapter.runner.dynamic_decoder.direction == "decode"
        else:
            assert session_adapter.runner.dynamic_encoder is None
            assert session_adapter.runner.dynamic_decoder is None
            assert len(session_adapter.runner.opened_streams) == MAX_SESSIONS
            assert any(
                stream is session_adapter.runner.opened_streams[0] and slot == 0
                for stream, slot in session_adapter.codec_slots
            )
            assert all(
                stream.encode_calls == 1 and stream.decode_calls == 1
                for stream, _ in session_adapter.codec_slots
            )
            assert "sglang_omni.models.haru.dynamic_codec" not in sys.modules
    finally:
        session_adapter.prompt_builder.shutdown()


def test_before_prefill_batches_pending_frames_in_scheduler_order_and_samples_per_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codec = FakeCodecModel()
    model = SimpleNamespace(codec=codec)

    def fake_embed(
        tokens: torch.Tensor,
        previous_latents: torch.Tensor,
        user_latents: torch.Tensor,
    ) -> torch.Tensor:
        return user_latents.reshape(user_latents.shape[0], -1)[:, :1].unsqueeze(1)

    model.embed = fake_embed
    encoder = FakeDynamicCodecDirection("encode")
    runner = object.__new__(HaruModelRunner)
    runner.model = model
    runner.dynamic_encoder = encoder
    runner.dynamic_decoder = None
    attached_embeddings: list[torch.Tensor] = []

    def capture_prefill(
        forward_batch: ForwardBatch, prefill: OmniPrefillInputs
    ) -> None:
        attached_embeddings.append(prefill.input_embeds.clone())

    monkeypatch.setattr(
        haru_runner,
        "attach_omni_prefill_inputs",
        capture_prefill,
    )

    def make_state(codec_slot: int, positions: int, seed: int) -> HaruSessionState:
        return HaruSessionState(
            sampling=SimpleNamespace(),
            prompt=Future(),
            codec=None,
            codec_slot=codec_slot,
            generator=torch.Generator().manual_seed(seed),
            detokenizer=Mock(),
            dry_state=None,
            positions=positions,
            previous_token=torch.tensor([codec_slot]),
            previous_latent=torch.zeros((1, 2)),
        )

    def make_request(
        state: HaruSessionState,
        retained_positions: int,
        *,
        input_embeddings: torch.Tensor | None = None,
        user_latent: torch.Tensor | None = None,
        input_waveform: torch.Tensor | None = None,
    ) -> HaruRequestData:
        return HaruRequestData(
            state=state,
            input_embeddings=input_embeddings,
            user_latent=user_latent,
            retained_positions=retained_positions,
            input_waveform=input_waveform,
        )

    pending_first_state = make_state(1, 5, 101)
    prompt_state = make_state(3, 2, 303)
    prepared_state = make_state(2, 8, 404)
    pending_second_state = make_state(0, 3, 202)
    unselected_state = make_state(4, 9, 505)
    prompt_embeddings = torch.tensor([[20.0], [21.0]])
    prompt_snapshot = prompt_embeddings.clone()
    prepared_generator_state = prepared_state.generator.get_state().clone()
    unselected_generator_state = unselected_state.generator.get_state().clone()
    pending_first_waveform = torch.full((1, 8), 0.2)
    pending_second_waveform = torch.full((1, 8), 0.7)
    unselected_waveform = torch.full((1, 8), 0.9)
    prepared_latent = torch.full((1, 1, 2), 4.0)

    pending_first = make_request(
        pending_first_state, 5, input_waveform=pending_first_waveform.clone()
    )
    prompt = make_request(prompt_state, 0, input_embeddings=prompt_embeddings)
    prepared = make_request(prepared_state, 7, user_latent=prepared_latent.clone())
    pending_second = make_request(
        pending_second_state, 3, input_waveform=pending_second_waveform.clone()
    )
    unselected = make_request(
        unselected_state, 9, input_waveform=unselected_waveform.clone()
    )
    requests = [pending_first, prompt, prepared, pending_second]
    scheduled = [SimpleNamespace(data=request) for request in requests]
    schedule_batch = SimpleNamespace(prefix_lens=[5, 0, 7, 3], extend_lens=[1, 2, 1, 1])

    expected_first_generator = torch.Generator().manual_seed(101)
    expected_first = torch.full((1, 1, 2), 0.2) + torch.randn(
        (1, 1, 2), generator=expected_first_generator
    )
    expected_second_generator = torch.Generator().manual_seed(202)
    expected_second = torch.full((1, 1, 2), 0.7) + torch.randn(
        (1, 1, 2), generator=expected_second_generator
    )

    runner.before_prefill(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND), schedule_batch, scheduled
    )

    assert len(encoder.calls) == 1
    assert encoder.calls[0][0] == [1, 0]
    assert torch.equal(
        encoder.calls[0][1],
        torch.cat((pending_first_waveform, pending_second_waveform)),
    )
    assert torch.equal(pending_first.user_latent, expected_first)
    assert torch.equal(pending_second.user_latent, expected_second)
    assert pending_first.input_waveform is None
    assert pending_second.input_waveform is None
    assert torch.equal(prepared.user_latent, prepared_latent)
    assert unselected.input_waveform is not None
    assert torch.equal(unselected.input_waveform, unselected_waveform)
    assert pending_first_state.positions == 6
    assert pending_second_state.positions == 4
    assert prepared_state.positions == 8
    assert unselected_state.positions == 9
    assert torch.equal(
        pending_first_state.generator.get_state(), expected_first_generator.get_state()
    )
    assert torch.equal(
        pending_second_state.generator.get_state(),
        expected_second_generator.get_state(),
    )
    assert torch.equal(prepared_state.generator.get_state(), prepared_generator_state)
    assert torch.equal(
        unselected_state.generator.get_state(), unselected_generator_state
    )
    assert codec.sample_shapes == [(1, 1, 2), (1, 1, 2)]
    assert torch.equal(prompt.input_embeddings, prompt_snapshot)
    assert torch.equal(
        attached_embeddings[0],
        torch.cat(
            (
                expected_first[0, 0, 0].reshape(1, 1),
                prompt_snapshot,
                prepared_latent[0, 0, 0].reshape(1, 1),
                expected_second[0, 0, 0].reshape(1, 1),
            )
        ),
    )

    runner.before_prefill(
        SimpleNamespace(forward_mode=ForwardMode.EXTEND), schedule_batch, scheduled
    )

    assert len(encoder.calls) == 1
    assert codec.sample_shapes == [(1, 1, 2), (1, 1, 2)]
    assert pending_first_state.positions == 6
    assert pending_second_state.positions == 4
    assert torch.equal(
        pending_first_state.generator.get_state(), expected_first_generator.get_state()
    )
    assert torch.equal(
        pending_second_state.generator.get_state(),
        expected_second_generator.get_state(),
    )
    assert torch.equal(prompt.input_embeddings, prompt_snapshot)
    assert torch.equal(attached_embeddings[1], attached_embeddings[0])


def run_post_prefill(
    codec_streams: list[FakeCodecStreamBehavior],
    codec_slots: list[int],
    dynamic_decoder: FakeDynamicCodecDirection | None,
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
        stream_weight=torch.zeros((2, 1)),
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
            codec_slot=codec_slot,
            generator=torch.Generator(),
            detokenizer=Mock(push=Mock(return_value="")),
            dry_state=None,
        )
        for codec_stream, codec_slot in zip(codec_streams, codec_slots, strict=True)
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
        FakeDynamicCodecDirection("decode", audio_values=[0.25, 0.5])
        if use_dynamic_decoder
        else None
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
