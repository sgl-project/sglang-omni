# SPDX-License-Identifier: Apache-2.0
"""AmphionLive speech session capacity and reply lifetime."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import sglang_omni.models.dots_tts.engine_builder as engine_builder
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES
from sglang_omni.models.amphionlive.talker_engine import SpeechEngineBuilder
from sglang_omni.models.amphionlive.talker_runner import SpeechReply
from sglang_omni.models.amphionlive.talker_session import SpeechAdapter
from sglang_omni.models.amphionlive.talker_utils import (
    AUDIO_GEN_START_TOKEN,
    TEXT_COND_END_TOKEN,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import INTERRUPT, SESSION_CONTROL


@pytest.mark.parametrize(
    ("max_open_sessions", "request_override", "prepare_before_pool"),
    [(1, None, True), (2, 8, True), (3, None, False)],
)
def test_speech_tail_reserves_one_slot_per_session(
    monkeypatch: pytest.MonkeyPatch,
    max_open_sessions: int,
    request_override: int | None,
    prepare_before_pool: bool,
) -> None:
    """Reserving extra request slots for retained KV used to allocate unused speech caches."""
    builder = SpeechEngineBuilder(
        max_open_sessions=max_open_sessions,
        ode_steps=10,
        dit_patch_capacity=192,
        enable_cuda_graph=True,
        session_adapter_factory=Mock(),
    )
    defaults = builder.generation_defaults(dtype="bfloat16")
    assert defaults["max_running_requests"] == max_open_sessions + 1
    request_limit = request_override or defaults["max_running_requests"]
    builder.adjust_overrides({"max_running_requests": request_limit})
    model = Mock()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    monkeypatch.setattr(
        engine_builder,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=request_limit),
    )
    monkeypatch.setattr(
        engine_builder,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(disable_cuda_graph=True)),
    )
    if prepare_before_pool:
        builder.before_memory_pool(
            model_worker=worker,
            checkpoint_dir="",
            device="cpu",
            gpu_id=0,
            server_args=None,
        )
        assert builder.acoustic_tail is model.flow.batched_tail
    else:
        pass
    builder.setup_model(
        model_worker=worker, checkpoint_dir="", device="cpu", gpu_id=0, server_args=None
    )
    assert builder.max_running_requests == request_limit
    assert not model.flow.optimize
    model.flow.init_batched_tail.assert_called_once_with(
        num_slots=max_open_sessions,
        nfe=10,
        max_audio_patches=DEFAULT_MAX_PATCHES,
        optimize=True,
        dit_patch_capacity=192,
    )


def test_interrupted_reply_releases_its_slot_only_once() -> None:
    runner = Mock()
    tokenizer = Mock()
    tokenizer.get_vocab.return_value = {
        TEXT_COND_END_TOKEN: 1,
        AUDIO_GEN_START_TOKEN: 2,
    }
    adapter = SpeechAdapter(
        runner,
        tokenizer,
        Mock(),
        (),
        should_spell_numbers=False,
        default_voice="serena",
        eos_threshold=0.5,
        ode_steps=10,
    )
    identity = SessionIdentity("speech")
    adapter.open(identity, OmniRequest(inputs=None))
    reply = SpeechReply(reply_id=2, next_patch_frame=0, flow=Mock())
    adapter.sessions[identity].reply = reply
    interrupt = TimedChunk(
        modality="control",
        t_start_ms=0,
        duration_ms=0,
        seq=1,
        format=SESSION_CONTROL,
        payload={"type": INTERRUPT},
        turn=2,
    )
    adapter.control(identity, interrupt)
    assert adapter.sessions[identity].reply is None
    adapter.close(identity)
    runner.model.flow.release_request.assert_called_once_with(reply.flow)
