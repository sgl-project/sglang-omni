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
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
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


def make_state(**overrides) -> HaruSessionState:
    defaults = dict(
        sampling=Mock(),
        prompt=Mock(),
        codec=Mock(),
        generator=Mock(),
        detokenizer=Mock(),
        dry_state=None,
        previous_token=torch.tensor([3]),
        previous_latent=torch.zeros((1, 1, 2)),
    )
    return HaruSessionState(**(defaults | overrides))


def make_runner(page_size: int = 16) -> HaruModelRunner:
    runner = object.__new__(HaruModelRunner)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(page_size=page_size)
    )
    runner.model = SimpleNamespace(
        embed=Mock(return_value=torch.tensor([[[5.0, 6.0]]])),
        frame_embeddings=torch.zeros((2, 2)),
    )
    return runner


def make_adapter(state: HaruSessionState, *, page_size: int = 16, model=None):
    adapter = object.__new__(HaruSessionAdapter)
    adapter.runner = SimpleNamespace(page_size=page_size)
    adapter.model = model
    adapter.context_length = 64
    session = SessionIdentity("session")
    adapter.states = {session: state}
    return adapter, session


def test_prepare_unit_resets_only_on_page_alignment_gaps():
    state = make_state(positions=51, snapshot_position=48)
    adapter, session = make_adapter(state)
    assert not adapter.prepare_unit(session, Mock(), Mock()).reset_history
    state.snapshot_position = -1
    assert adapter.prepare_unit(session, Mock(), Mock()).reset_history


@pytest.mark.parametrize("page_size", [1, 16])
def test_before_prefill_embeddings(page_size: int):
    runner = make_runner(page_size)
    state = make_state(
        embeddings=None if page_size == 1 else torch.arange(8.0).reshape(4, 2)
    )
    request = HaruRequestData(
        state=state,
        user_latent=torch.zeros((1, 1, 2)),
        retained_positions=3,
        new_positions=1,
    )
    runner.before_prefill(
        SimpleNamespace(forward_mode=ForwardMode.DECODE),
        SimpleNamespace(prefix_lens=[3], extend_lens=[1]),
        [SimpleNamespace(data=request)],
    )
    assert torch.equal(runner.model.frame_embeddings[0], torch.tensor([5.0, 6.0]))
    if page_size == 1:
        assert torch.equal(request.input_embeddings, torch.tensor([[5.0, 6.0]]))
    else:
        assert torch.equal(state.embeddings[3], torch.tensor([5.0, 6.0]))
        state.mamba_snapshot = (["conv"], torch.zeros((1, 2)))
        state.snapshot_position = 2
        request.req = SimpleNamespace(
            kv=SimpleNamespace(mamba_pool_idx=torch.tensor(2))
        )
        pool = Mock()
        runner.tp_worker.model_runner.req_to_token_pool = SimpleNamespace(
            mamba_pool=pool
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            replace_embeds=None,
            input_ids=torch.zeros(2, dtype=torch.long),
        )
        runner.before_prefill(
            batch,
            SimpleNamespace(prefix_lens=[2], extend_lens=[2]),
            [SimpleNamespace(data=request)],
        )
        assert torch.equal(pool.load_cpu_copy.call_args.args[1], torch.tensor([2]))
        expected = torch.tensor([[4.0, 5.0], [5.0, 6.0]])
        assert torch.equal(get_omni_prefill_inputs(batch).input_embeds, expected)


def test_open_build_splits_and_continues_paged_prompt(monkeypatch):
    embeddings = torch.arange(102, dtype=torch.float32).reshape(1, 51, 2)
    model = SimpleNamespace(
        config=SimpleNamespace(frame_samples=4, lm={"vocab_size": 128}),
        codec=Mock(),
        device=torch.device("cpu"),
        embed=Mock(return_value=embeddings),
    )
    prompt = SimpleNamespace(
        tokens=torch.arange(51),
        model_latents=torch.zeros((1, 1)),
        user_latents=torch.zeros((1, 1)),
        model_mask=torch.ones((1, 1)),
        user_mask=torch.ones((1, 1)),
    )
    state = make_state(
        prompt=SimpleNamespace(result=lambda: (prompt, Mock())),
        previous_token=None,
        previous_latent=None,
    )
    adapter, session = make_adapter(state, model=model)
    monkeypatch.setattr(
        haru_runner.torch,
        "get_device_module",
        lambda _: SimpleNamespace(
            current_stream=lambda _: SimpleNamespace(wait_event=lambda _: None)
        ),
    )

    def build(index: int) -> HaruRequestData:
        return adapter.build(
            session,
            TimedChunk("audio", index, 0, 0, b"", format="pcm16"),
            SimpleNamespace(
                request_id=f"open-{index}",
                request=OmniRequest(inputs=None, params={}),
                data=None,
            ),
        )

    request = build(0)
    assert request.prefill_only is True
    assert request.req.origin_input_ids == list(range(48))
    assert request.retained_positions == 0
    assert request.new_positions == 48
    assert state.positions == 48
    assert state.prompt_pending is True
    assert torch.equal(state.embeddings[:51], embeddings[0])
    continuation = build(1)
    assert continuation.prefill_only is False
    assert continuation.req.origin_input_ids == [49, 50]
    assert continuation.retained_positions == 48
    assert continuation.new_positions == 3
    assert state.positions == 51
    assert state.prompt_pending is False


def test_prefill_only_step_advances_cache_without_sampling_or_emitting() -> None:
    runner = make_runner()
    runner.model.config = SimpleNamespace(
        frame_samples=4,
        sample_rate=16000,
        pad_token_id=0,
        eop_token_id=1,
        eos_token_id=None,
    )
    runner.model.stream_weight = torch.zeros((4, 2))
    runner.snapshot_mamba_state = Mock()
    state = make_state(
        positions=48,
        tokens=list(range(51)),
        embeddings=torch.zeros((65, 2)),
        previous_token=None,
        previous_latent=None,
        codec=Mock(),
        detokenizer=Mock(),
    )
    request = HaruRequestData(
        req=SimpleNamespace(kv=SimpleNamespace(mamba_pool_idx=torch.tensor(2))),
        state=state,
        user_latent=None,
        retained_positions=0,
        new_positions=48,
        prefill_only=True,
    )
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=torch.zeros((1, 4)),
            hidden_states=torch.zeros((1, 2)),
        ),
        next_token_ids=None,
    )
    runner.post_prefill(
        result, None, SimpleNamespace(), [SimpleNamespace(data=request)]
    )
    assert result.next_token_ids.tolist() == [48]
    assert state.positions == 48
    assert state.tokens == list(range(51))
    assert state.previous_token is None
    assert state.previous_latent is None
    assert request.frame is None
    state.codec.decode.assert_not_called()
    state.detokenizer.push.assert_not_called()
    runner.snapshot_mamba_state.assert_called_once_with(request)
