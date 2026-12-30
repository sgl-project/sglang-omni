# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o mid-session text injection tests."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
)
from sglang_omni.models.minicpm_o.routing import THINKER_STAGE
from sglang_omni.models.minicpm_o.session_adapters import (
    MAX_CALL_OUTPUT_CHARS,
    RealtimeAdapter,
    ThinkerAdapter,
    build_realtime_deployment,
    sanitize_protocol_text,
)
from sglang_omni.models.minicpm_o.special_tokens import (
    DelegateTokenIds,
    MiniCPMOSpecialTokenIds,
)
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INJECT_TEXT, INTERRUPT, SESSION_CONTROL
from sglang_omni.proto.tools import ToolResponse, tool_response_chunk
from sglang_omni.serve.realtime.types import ProtocolError

IDENTITY = SessionIdentity("session", 0)


class FakeTokenizer:
    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        split_special_tokens: bool = True,
    ) -> list[int]:
        assert not add_special_tokens
        assert split_special_tokens
        return [ord(ch) for ch in text]


def make_special(with_delegate: bool) -> MiniCPMOSpecialTokenIds:
    delegate = DelegateTokenIds(1001, 1002, 1003, 1004) if with_delegate else None
    return MiniCPMOSpecialTokenIds(
        unit=1,
        unit_end=2,
        image_start=3,
        image_end=4,
        slice_start=5,
        slice_end=6,
        listen=7,
        speak=8,
        tts_bos=9,
        tts_eos=10,
        chunk_eos=11,
        chunk_tts_eos=12,
        turn_eos=13,
        tts_pad=14,
        audio_start=15,
        audio_end=16,
        chunk_terminators=frozenset({11}),
        turn_terminators=frozenset({13}),
        forbidden=frozenset(),
        delegate_tokens=delegate,
    )


def make_thinker_adapter(
    with_delegate: bool,
) -> tuple[ThinkerAdapter, MiniCPMOThinkerSessionState]:
    adapter = object.__new__(ThinkerAdapter)
    adapter.tokenizer = FakeTokenizer()
    adapter.special = make_special(with_delegate)
    state = MagicMock(spec=MiniCPMOThinkerSessionState)
    state.sampling = MiniCPMODuplexSampling()
    state.backend_token_ids = []
    state.injected_token_ids = []
    state.speech_detector = MagicMock()
    adapter.states = {IDENTITY: state}
    return adapter, state


def test_build_realtime_deployment_advertises_text_injection_and_instruction_updates() -> (
    None
):
    config = MiniCPMODuplexPipelineConfig(model_path="openbmb/MiniCPM-o-4_5")
    deployment = build_realtime_deployment(MagicMock(), config)
    assert deployment.capabilities.supports_instruction_updates is True
    assert deployment.capabilities.supports_text_injection is True


def test_sanitize_protocol_text_strips_nested_protocol_tokens() -> None:
    nested = "Hello <un<unit>it> <|<|speak|>listen|> <back<backend>end> world"
    cleaned = sanitize_protocol_text(nested)
    assert "<unit>" not in cleaned
    assert "<|speak|>" not in cleaned
    assert "<|listen|>" not in cleaned
    assert "<backend>" not in cleaned
    assert "Hello" in cleaned and "world" in cleaned


def test_thinker_control_uses_bracketed_span_even_with_delegate_tokens() -> None:
    adapter_with, state_with = make_thinker_adapter(with_delegate=True)
    event = TimedChunk(
        CONTROL,
        0,
        0,
        0,
        {"type": INJECT_TEXT, "role": "system", "text": "Task done <|speak|>"},
        format=SESSION_CONTROL,
    )
    adapter_with.control(IDENTITY, event)
    assert state_with.backend_token_ids == []
    assert 1003 not in state_with.injected_token_ids
    assert 1004 not in state_with.injected_token_ids
    decoded = "".join(chr(t) for t in state_with.injected_token_ids)
    assert decoded == "[system] Task done\n"
    state_with.speech_detector.reset.assert_called_once()

    adapter_without, state_without = make_thinker_adapter(with_delegate=False)
    adapter_without.control(IDENTITY, event)
    assert state_without.backend_token_ids == []
    decoded_plain = "".join(chr(t) for t in state_without.injected_token_ids)
    assert decoded_plain == "[system] Task done\n"
    state_without.speech_detector.reset.assert_called_once()


def test_thinker_interrupt_clears_queued_injections_but_preserves_delegate_results() -> (
    None
):
    adapter, state = make_thinker_adapter(with_delegate=True)
    state.reply_units = []
    adapter.control(
        IDENTITY,
        tool_response_chunk(
            [ToolResponse(id="call-1", name="delegate", response="Delegate done")],
            None,
        ),
    )
    adapter.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INJECT_TEXT, "role": "system", "text": "Confirm submit?"},
            format=SESSION_CONTROL,
        ),
    )
    saved_backend = list(state.backend_token_ids)
    assert saved_backend
    assert state.injected_token_ids

    adapter.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INTERRUPT, "keep_through_unit": None},
            format=SESSION_CONTROL,
        ),
    )
    assert state.injected_token_ids == []
    assert state.backend_token_ids == saved_backend


@pytest.mark.asyncio
async def test_realtime_adapter_cancel_clears_injections_when_no_reply_open() -> None:
    client = MagicMock()
    client.control_session = AsyncMock()
    adapter = object.__new__(RealtimeAdapter)
    adapter.client = client
    adapter.session_identity = IDENTITY
    adapter.output_converter = MagicMock()
    adapter.output_converter.cancel.return_value = None

    await adapter.create_item("system", "Confirm Submit?")
    await adapter.cancel()
    assert client.control_session.await_count == 2
    _, chunk = client.control_session.call_args.args
    assert client.control_session.call_args.kwargs == {"stages": [THINKER_STAGE]}
    assert chunk.payload == {"type": INJECT_TEXT, "clear": True}

    # A repeated cancel with no queued injection sends nothing more.
    await adapter.cancel()
    assert client.control_session.await_count == 2

    thinker, state = make_thinker_adapter(with_delegate=True)
    state.is_listen_held = False
    thinker.control(
        IDENTITY,
        tool_response_chunk(
            [ToolResponse(id="call-1", name="delegate", response="Delegate done")],
            None,
        ),
    )
    thinker.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INJECT_TEXT, "role": "system", "text": "Confirm Submit?"},
            format=SESSION_CONTROL,
        ),
    )
    saved_backend = list(state.backend_token_ids)
    thinker.control(IDENTITY, chunk)
    assert state.injected_token_ids == []
    assert state.backend_token_ids == saved_backend
    assert state.is_listen_held is False


@pytest.mark.asyncio
async def test_realtime_adapter_cancel_during_inflight_create_item_still_sends_clear() -> (
    None
):
    inject_entered = asyncio.Event()
    release_inject = asyncio.Event()
    payloads: list[dict] = []

    async def fake_control_session(
        identity: SessionIdentity, chunk: TimedChunk, **kwargs: object
    ) -> None:
        payloads.append(dict(chunk.payload))
        if chunk.payload.get("type") == INJECT_TEXT and not chunk.payload.get("clear"):
            inject_entered.set()
            await release_inject.wait()
        else:
            pass

    client = MagicMock()
    client.control_session = AsyncMock(side_effect=fake_control_session)
    adapter = object.__new__(RealtimeAdapter)
    adapter.client = client
    adapter.session_identity = IDENTITY
    adapter.output_converter = MagicMock()
    adapter.output_converter.cancel.return_value = None

    inject_task = asyncio.create_task(adapter.create_item("system", "Confirm Submit?"))
    await asyncio.wait_for(inject_entered.wait(), timeout=2)

    # Cancel arrives while create_item is still suspended in control_session().
    await adapter.cancel()
    release_inject.set()
    await inject_task

    assert payloads == [
        {"type": INJECT_TEXT, "role": "system", "text": "Confirm Submit?"},
        {"type": INJECT_TEXT, "clear": True},
    ]


def test_injected_text_after_interrupt_releases_listen_hold_on_next_idle_unit() -> None:
    adapter, _ = make_thinker_adapter(with_delegate=False)
    state = MagicMock()
    state.backend_token_ids = []
    state.injected_token_ids = []
    state.reply_units = []
    state.speech_detector = MagicMock()
    state.sampling = MiniCPMODuplexSampling(force_listen_count=0)
    state.is_interrupt_pending = False
    state.is_listen_held = False
    state.drain_units_left = 0
    state.is_prefix_pending = True
    state.refill_token_ids = []
    state.refill_embedding_spans = []
    state.force_listen_counter = 0
    state.built_unit_count = 0
    state.draft_token_ids = []
    state.generated_history = []
    state.is_turn_ended = True
    adapter.states = {IDENTITY: state}
    adapter.unit_request = lambda req_id, token_ids, sampling: MagicMock()

    # Interrupt sets listen hold, then a new task/result injection arrives.
    adapter.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INTERRUPT, "keep_through_unit": None},
            format=SESSION_CONTROL,
        ),
    )
    assert state.is_listen_held is True
    adapter.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INJECT_TEXT, "role": "system", "text": "Current task: open docs"},
            format=SESSION_CONTROL,
        ),
    )
    assert state.is_listen_held is False

    def run_silent_unit(seq: int) -> list[int]:
        state.speech_detector.score.return_value = [0.0]
        state.speech_detector.step.return_value = None
        payload = StagePayload(
            request_id=f"req-{seq}",
            request=OmniRequest(inputs=None),
            data={"token_ids": [adapter.special.unit], "embedding_spans": []},
        )
        chunk = TimedChunk(
            "audio", seq, seq * 1000, (seq + 1) * 1000, b"\x00\x00" * 16000
        )
        return adapter.build(IDENTITY, chunk, payload).input_ids.tolist()

    # Unit 0 processes the interrupt as forced listen; unit 1 drains the injected text on silence.
    ids0 = run_silent_unit(0)
    assert state.injected_token_ids
    assert ids0 == [adapter.special.unit]
    ids1 = run_silent_unit(1)
    assert state.injected_token_ids == []
    expected = [ord(ch) for ch in "[system] Current task: open docs\n"]
    assert ids1 == [adapter.special.unit, *expected]


@pytest.mark.asyncio
async def test_realtime_adapter_create_item_sends_control_chunk() -> None:
    client = MagicMock()
    client.control_session = AsyncMock()
    adapter = object.__new__(RealtimeAdapter)
    adapter.client = client
    adapter.session_identity = IDENTITY

    with pytest.raises(ProtocolError) as blank_exc:
        await adapter.create_item("system", "   ")
    assert blank_exc.value.code == "invalid_request"

    with pytest.raises(ProtocolError) as long_exc:
        await adapter.create_item("system", "x" * (MAX_CALL_OUTPUT_CHARS + 1))
    assert long_exc.value.code == "invalid_request"

    await adapter.create_item("system", "Executor finished.")
    assert client.control_session.await_count == 1
    _, chunk = client.control_session.call_args.args
    assert client.control_session.call_args.kwargs == {"stages": [THINKER_STAGE]}
    assert chunk.payload == {
        "type": INJECT_TEXT,
        "role": "system",
        "text": "Executor finished.",
    }


def test_thinker_build_holds_injected_tokens_until_idle_and_skips_stale_draft() -> None:
    adapter, _ = make_thinker_adapter(with_delegate=True)
    state = MagicMock()
    state.backend_token_ids = []
    state.injected_token_ids = []
    state.speech_detector = MagicMock()
    adapter.states = {IDENTITY: state}
    adapter.unit_request = lambda req_id, token_ids, sampling: MagicMock()
    state.sampling = MiniCPMODuplexSampling(force_listen_count=0)
    state.is_interrupt_pending = False
    state.is_listen_held = False
    state.drain_units_left = 0
    state.is_prefix_pending = True
    state.refill_token_ids = []
    state.refill_embedding_spans = []
    state.force_listen_counter = 0
    state.built_unit_count = 0
    state.draft_token_ids = [999, 998]
    state.generated_history = []
    state.session_noise_seed = 0

    adapter.control(
        IDENTITY,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": INJECT_TEXT, "role": "system", "text": "OK"},
            format=SESSION_CONTROL,
        ),
    )
    expected_injected = [ord(ch) for ch in "[system] OK\n"]
    assert state.injected_token_ids == expected_injected
    assert state.backend_token_ids == []

    def run_build() -> list[int]:
        payload = StagePayload(
            request_id="req",
            request=OmniRequest(inputs=None),
            data={"token_ids": [adapter.special.unit], "embedding_spans": []},
        )
        chunk = TimedChunk("audio", 0, 0, 1000, b"\x00\x00" * 16000)
        built = adapter.build(IDENTITY, chunk, payload)
        return built.input_ids.tolist()

    # 1. While the model is still speaking, injected tokens stay queued.
    state.is_turn_ended = False
    state.speech_detector.score.return_value = []
    ids_speaking = run_build()
    assert state.injected_token_ids == expected_injected
    assert ord("O") not in ids_speaking

    # 2. While the user is speaking, injected tokens still stay queued.
    state.is_turn_ended = True
    state.speech_detector.score.return_value = [0.9]
    state.speech_detector.step.return_value = "speech"
    ids_user_speaking = run_build()
    assert state.injected_token_ids == expected_injected
    assert ord("O") not in ids_user_speaking

    # 3. On the next idle unit, injected tokens drain and stale draft tokens are skipped.
    state.draft_token_ids = [999, 998]
    state.speech_detector.score.return_value = [0.0]
    state.speech_detector.step.return_value = None
    ids_idle = run_build()
    assert state.injected_token_ids == []
    assert ids_idle == [adapter.special.unit, *expected_injected]
    assert 999 not in ids_idle and 998 not in ids_idle
