# SPDX-License-Identifier: Apache-2.0
"""Mid-session system instruction updates for MiniCPM-o native duplex sessions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    OpenSessionReqInput,
)
from sglang.srt.session.session_controller import SessionController

from sglang_omni.models.minicpm_o.components.streaming_perception import (
    SAMPLE_RATE,
    UNIT_MS,
    UNIT_SAMPLES,
    PerceptionStepPlan,
    encode_system_prompt,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.routing import THINKER_STAGE
from sglang_omni.models.minicpm_o.session_adapters import (
    APPLY_FROM_MS,
    DEFAULT_INSTRUCTIONS,
    ThinkerAdapter,
    build_realtime_deployment,
)
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONFIGURE,
    CONTROL,
    INTERRUPT,
    PCM16,
    PCM16_BYTES_PER_SAMPLE,
    SESSION_CONTROL,
    TRUNCATE,
)
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionBridge,
    BridgeSession,
    PrefixReplacement,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.serve.realtime.control import Updated
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.session_client import FakeSessionClient

SESSION = SessionIdentity("instr-session")
HEAD_DIM = 64
ROPE_THETA = 1_000_000.0
SPECIAL_MAP = dict(
    zip(REQUIRED_SPECIAL_TOKENS, range(10, 10 + len(REQUIRED_SPECIAL_TOKENS)))
)
AUDIO_START_ID = 50
AUDIO_END_ID = 51
IM_END_ID = 52
UNIT_ID = SPECIAL_MAP["<unit>"]
LISTEN_ID = SPECIAL_MAP["<|listen|>"]
TTS_BOS_ID = SPECIAL_MAP["<|tts_bos|>"]
TURN_EOS_ID = SPECIAL_MAP["<|turn_eos|>"]
CHUNK_EOS_ID = SPECIAL_MAP["<|chunk_eos|>"]
VOCAB_SIZE = 500
SESSION_CONFIG: SessionConfiguration = {
    "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}}
}


class DeterministicTokenizer:
    """Small deterministic tokenizer mapping characters to stable token ids above special ids."""

    unk_token_id = 0
    bad_token_ids: list[int] = []
    eos_token_id = 1
    bos_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int | None:
        extras = {
            "<|audio_start|>": AUDIO_START_ID,
            "<|audio_end|>": AUDIO_END_ID,
            "<|im_end|>": IM_END_ID,
        }
        if token in SPECIAL_MAP:
            return SPECIAL_MAP[token]
        else:
            return extras.get(token)

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        split_special_tokens: bool = False,
    ) -> list[int]:
        del add_special_tokens, split_special_tokens
        if text == "<|im_end|>":
            return [IM_END_ID]
        else:
            # Map each byte to a distinct token id in [100, 355].
            return [100 + byte for byte in text.encode("utf-8")]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return bytes(
            token_id - 100 for token_id in token_ids if 100 <= token_id < 356
        ).decode("utf-8", errors="ignore")


def make_thinker_adapter(
    window: MiniCPMODuplexWindow | None = None,
    *,
    is_draft_enabled: bool = True,
) -> ThinkerAdapter:
    tokenizer = DeterministicTokenizer()
    angles = torch.outer(
        torch.arange(2048, dtype=torch.float32),
        1.0
        / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM),
    )
    return ThinkerAdapter(
        tokenizer,
        VOCAB_SIZE,
        window=window or MiniCPMODuplexWindow(sliding_window_mode="off"),
        rotary_embedding=SimpleNamespace(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=True,
            cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        ),
        random_seed=0,
        is_draft_enabled=is_draft_enabled,
    )


def open_request(instructions: str = "Speak English.") -> OmniRequest:
    return OmniRequest(
        None,
        params={
            "instructions": instructions,
            **MiniCPMODuplexSampling(force_listen_count=0).model_dump(),
        },
    )


def unit0_plan(
    tokenizer: DeterministicTokenizer,
    instructions: str,
    *,
    ref_len: int = 3,
    audio_len: int = 4,
) -> PerceptionStepPlan:
    prompt_ids = encode_system_prompt(tokenizer, instructions)
    ref_embeds = torch.full((ref_len, 4), 2.0)
    audio_embeds = torch.full((audio_len, 4), 5.0)
    token_ids = [
        *prompt_ids,
        AUDIO_START_ID,
        *([tokenizer.unk_token_id] * ref_len),
        AUDIO_END_ID,
        IM_END_ID,
        UNIT_ID,
        *([tokenizer.unk_token_id] * audio_len),
    ]
    ref_start = len(prompt_ids) + 1
    audio_start = len(prompt_ids) + 1 + ref_len + 2 + 1
    return PerceptionStepPlan(
        token_ids=token_ids,
        input_embeds=torch.cat((ref_embeds, audio_embeds), dim=0),
        embedding_spans=[
            dict(
                modality="audio",
                token_start=ref_start,
                token_end=ref_start + ref_len,
                embedding_start=0,
                embedding_end=ref_len,
            ),
            dict(
                modality="audio",
                token_start=audio_start,
                token_end=audio_start + audio_len,
                embedding_start=ref_len,
                embedding_end=ref_len + audio_len,
            ),
        ],
        silence_unit_plan=None,
    )


def later_unit_plan(
    tokenizer: DeterministicTokenizer, *, audio_len: int = 4, fill: float = 7.0
) -> PerceptionStepPlan:
    audio_embeds = torch.full((audio_len, 4), fill)
    token_ids = [UNIT_ID, *([tokenizer.unk_token_id] * audio_len)]
    return PerceptionStepPlan(
        token_ids=token_ids,
        input_embeds=audio_embeds,
        embedding_spans=[
            dict(
                modality="audio",
                token_start=1,
                token_end=1 + audio_len,
                embedding_start=0,
                embedding_end=audio_len,
            )
        ],
        silence_unit_plan=None,
    )


def audio_chunk(seq: int) -> TimedChunk:
    return TimedChunk(
        AUDIO,
        seq * UNIT_MS,
        UNIT_MS,
        seq,
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        format=PCM16,
    )


def configure_chunk(
    instructions: str, apply_from_ms: float | None = None
) -> TimedChunk:
    payload: dict[str, object] = {"type": CONFIGURE, "instructions": instructions}
    if apply_from_ms is not None:
        payload[APPLY_FROM_MS] = apply_from_ms
    else:
        pass
    return TimedChunk(CONTROL, 0, 0, 0, payload, format=SESSION_CONTROL)


class FakeTreeCache:
    def __init__(self) -> None:
        self.records: dict[str, object] = {}

    def session_records(self) -> dict[str, object]:
        return self.records

    def evictable_size(self) -> int:
        return 0

    def release_radix_session(self, session_id: str) -> None:
        self.records.pop(session_id, None)

    def release_session(self, session_id: str) -> None:
        self.records.pop(session_id, None)


class FakeBridgeScheduler:
    """Minimal BridgeScheduler backed by a real SGLang SessionController."""

    def __init__(self, *, max_req_len: int = 4096) -> None:
        self.tree_cache = FakeTreeCache()
        self.session_controller = SessionController(self.tree_cache)
        self.req_to_token_pool = SimpleNamespace(free_slots=[0, 1, 2, 3])
        self.token_to_kv_pool_allocator = SimpleNamespace(
            size=4096,
            page_size=1,
            available_size=lambda: 4096,
            get_kvcache=lambda: None,
        )
        self.model_config = SimpleNamespace(vocab_size=VOCAB_SIZE)
        self.max_req_len = max_req_len
        self.dirty_deferred_request_ids: set[str] = set()
        self.closed_sessions: list[str] = []
        self.opened_sessions: list[str] = []
        original_open = self.session_controller.open
        original_close = self.session_controller.close

        def tracked_open(req: OpenSessionReqInput):
            self.opened_sessions.append(req.session_id)
            return original_open(req)

        def tracked_close(req: CloseSessionReqInput):
            self.closed_sessions.append(req.session_id)
            self.tree_cache.records.pop(req.session_id, None)
            return original_close(req)

        self.session_controller.open = tracked_open
        self.session_controller.close = tracked_close

    def synchronize_launched_decode(self) -> None:
        return None

    def resolve_pending_async(self) -> None:
        return None

    def abort(self, request_id: str) -> None:
        del request_id
        return None


def run_bridge_unit(
    bridge: ARSessionBridge,
    adapter: ThinkerAdapter,
    seq: int,
    plan: PerceptionStepPlan,
    output_ids: list[int],
    request: OmniRequest,
) -> tuple[SessionUnit, SGLangARRequestData]:
    chunk = audio_chunk(seq)
    payload = StagePayload(f"req-{seq}", request, plan)
    operation = SessionOperation(
        operation="append",
        session_identity=SESSION,
        chunk=chunk,
        stages=(THINKER_STAGE,),
    )
    unit = bridge.accept(payload, operation)
    assert bridge.prepare_unit(unit, payload) is False
    request_data = adapter.build(SESSION, chunk, payload)
    bridge.create_session_request(payload, request_data)
    assert unit.session_request is not None
    session_req = unit.session_request
    session_req.output_ids = list(output_ids)
    request_data.output_ids = list(output_ids)
    if output_ids and output_ids[0] == TTS_BOS_ID:
        request_data.generated_unit_ids = [
            token_id
            for token_id in output_ids[1:]
            if token_id not in (CHUNK_EOS_ID, TURN_EOS_ID)
        ]
    else:
        request_data.generated_unit_ids = []
    native_session = bridge.bridge_scheduler.session_controller.get(SESSION.id)
    native_session.finish_req(session_req)
    adapter.result(SESSION, request_data)
    bridge.complete(payload.request_id, request_data)
    return unit, request_data


def test_minicpm_capabilities_advertise_instruction_updates_and_negotiate_hot_patch() -> (
    None
):
    deployment = build_realtime_deployment(
        FakeSessionClient(), MiniCPMODuplexPipelineConfig(model_path="test")
    )
    assert deployment.capabilities.supports_instruction_updates is True
    negotiation = SessionNegotiation(
        model="minicpm-o",
        capabilities=deployment.capabilities,
        limits=deployment.limits,
    )
    opened, granted = negotiation.negotiate(
        {}, "CREATED", {**SESSION_CONFIG, "instructions": "Speak English."}
    )
    assert granted["supports_instruction_updates"] is True

    updated, _ = negotiation.negotiate(
        opened, "OPEN", {"instructions": "Speak Chinese."}
    )
    assert updated["instructions"] == "Speak Chinese."

    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate(
            updated,
            "OPEN",
            {"instructions": "x" * (deployment.limits.max_history_chars + 1)},
        )
    assert exc_info.value.code == "invalid_request"


@pytest.mark.asyncio
async def test_realtime_adapter_update_at_input_sends_configure_only_when_instructions_change() -> (
    None
):
    client = FakeSessionClient()
    deployment = build_realtime_deployment(
        client, MiniCPMODuplexPipelineConfig(model_path="test")
    )
    adapter = deployment.adapter_factory()
    await adapter.open(
        "sess-1", {**SESSION_CONFIG, "instructions": "Speak English."}, AsyncMock()
    )

    # Unchanged instructions send no control.
    await adapter.update_at_input(
        {**SESSION_CONFIG, "instructions": "Speak English."}, accepted_samples=0
    )
    assert client.controlled == []

    # Changed instructions targeting unit 1 (1000 ms).
    await adapter.update_at_input(
        {**SESSION_CONFIG, "instructions": "Be brief."},
        accepted_samples=UNIT_SAMPLES,
    )
    assert len(client.controlled) == 1
    chunk, stages, _ = client.controlled[0]
    assert stages == [THINKER_STAGE]
    assert chunk.payload == {
        "type": CONFIGURE,
        "instructions": "Be brief.",
        APPLY_FROM_MS: float(UNIT_MS),
    }

    # Cleared-buffer boundary at 500 ms is preserved verbatim without rounding up to 1000 ms.
    await adapter.update_at_input(
        {**SESSION_CONFIG, "instructions": "Be concise."},
        accepted_samples=UNIT_SAMPLES // 2,
    )
    assert len(client.controlled) == 2
    assert client.controlled[1][0].payload == {
        "type": CONFIGURE,
        "instructions": "Be concise.",
        APPLY_FROM_MS: UNIT_MS / 2,
    }

    # Empty instructions reset back to DEFAULT_INSTRUCTIONS.
    await adapter.update_at_input(
        {**SESSION_CONFIG, "instructions": ""},
        accepted_samples=2 * UNIT_SAMPLES,
    )
    assert len(client.controlled) == 3
    assert client.controlled[2][0].payload == {
        "type": CONFIGURE,
        "instructions": DEFAULT_INSTRUCTIONS,
        APPLY_FROM_MS: float(2 * UNIT_MS),
    }

    await adapter.close()


def test_instruction_update_before_first_unit_rewrites_unit0_prefix_and_spans() -> None:
    adapter = make_thinker_adapter()
    tokenizer = adapter.tokenizer
    req = open_request("Short.")
    adapter.open(SESSION, req)

    adapter.control(SESSION, configure_chunk("A much longer system instruction."))
    plan = unit0_plan(tokenizer, "Short.", ref_len=3, audio_len=4)
    payload = StagePayload("req-0", req, plan)
    chunk = audio_chunk(0)

    prep = adapter.prepare_unit(SESSION, chunk, payload)
    assert prep.prefix_replacement is None
    assert prep.kept_token_count is None

    request_data = adapter.build(SESSION, chunk, payload)
    new_prompt_ids = encode_system_prompt(
        tokenizer, "A much longer system instruction."
    )
    assert list(request_data.req.origin_input_ids[: len(new_prompt_ids)]) == (
        new_prompt_ids
    )
    assert request_data.req.origin_input_ids[len(new_prompt_ids)] == AUDIO_START_ID
    expected_ref_start = len(new_prompt_ids) + 1
    expected_audio_start = expected_ref_start + 3 + 2 + 1
    assert [(span.start, span.end) for span in request_data.unit_embedding_spans] == [
        (expected_ref_start, expected_ref_start + 3),
        (expected_audio_start, expected_audio_start + 4),
    ]
    assert request_data.unit_token_index == expected_audio_start - 1
    assert request_data.req.origin_input_ids[request_data.unit_token_index] == UNIT_ID


def test_mid_session_instruction_update_respects_audio_boundary_and_rebuilds_kv() -> (
    None
):
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Speak English.")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    # Queue an update starting at unit 1 (1000 ms) BEFORE unit 0 runs.
    adapter.control(
        SESSION, configure_chunk("Answer in French only.", apply_from_ms=1000)
    )
    # Speculative drafts pause while an update is pending.
    adapter.silence_unit_plan = later_unit_plan(tokenizer)
    assert (
        adapter.build_draft(SESSION, StagePayload("draft", req, {}), audio_chunk(0))
        is None
    )

    # Unit 0 (t_start_ms=0 < 1000) still uses the original English prompt.
    unit0, data0 = run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    assert list(unit0.session_request.origin_input_ids[: len(old_prompt_ids)]) == (
        old_prompt_ids
    )
    assert len(scheduler.closed_sessions) == 0

    # Unit 1 (t_start_ms=1000 >= 1000) replaces the leading prompt and rebuilds KV cleanly.
    unit1, data1 = run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, audio_len=4, fill=8.0),
        [TTS_BOS_ID, 200, TURN_EOS_ID, CHUNK_EOS_ID],
        req,
    )
    new_prompt_ids = encode_system_prompt(tokenizer, "Answer in French only.")
    delta = len(new_prompt_ids) - len(old_prompt_ids)
    assert len(scheduler.closed_sessions) == 1
    assert len(scheduler.opened_sessions) == 2

    full_ids_1 = list(unit1.session_request.origin_input_ids)
    # Old prompt is completely gone; new prompt precedes reference audio and unit 0 history.
    assert full_ids_1[: len(new_prompt_ids)] == new_prompt_ids
    assert full_ids_1[len(new_prompt_ids)] == AUDIO_START_ID
    assert full_ids_1[unit1.native_offset] == adapter.special.unit_end
    assert data1.session_history_length == unit1.native_offset
    assert unit1.prompt_length == len(data1.input_ids)

    # All three embedding spans (ref audio, unit 0 audio, unit 1 audio) land on unk placeholders.
    spans_after_unit1 = bridge.sessions[SESSION.id].embedding_spans
    assert len(spans_after_unit1) == 3
    for span in spans_after_unit1:
        assert all(
            full_ids_1[pos] == tokenizer.unk_token_id
            for pos in range(span.start, span.end)
        )
    assert spans_after_unit1[0].start == len(new_prompt_ids) + 1
    assert torch.all(spans_after_unit1[0].input_embeds == 2.0)
    assert torch.all(spans_after_unit1[1].input_embeds == 5.0)
    assert torch.all(spans_after_unit1[2].input_embeds == 8.0)

    # unit_starts shifted accurately and recorded unit 1's <unit> position.
    state = adapter.states[SESSION]
    assert state.unit_starts[0] == data0.unit_token_index + delta
    assert full_ids_1[state.unit_starts[0]] == UNIT_ID
    assert full_ids_1[state.unit_starts[1]] == UNIT_ID

    # Unit 2 appends normally onto the rebuilt session without another KV reset.
    unit2, _ = run_bridge_unit(
        bridge,
        adapter,
        2,
        later_unit_plan(tokenizer, audio_len=4, fill=9.0),
        [LISTEN_ID],
        req,
    )
    assert len(scheduler.closed_sessions) == 1
    assert list(unit2.session_request.origin_input_ids[: len(new_prompt_ids)]) == (
        new_prompt_ids
    )
    assert len(bridge.sessions[SESSION.id].embedding_spans) == 4


def test_shorter_instruction_and_revert_to_committed_is_noop() -> None:
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Very long initial instruction prompt here.")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(tokenizer, "Very long initial instruction prompt here."),
        [LISTEN_ID],
        req,
    )

    # Toggle A -> B -> A at the same boundary before unit 1: must NOT reset KV.
    adapter.control(SESSION, configure_chunk("Short.", apply_from_ms=1000))
    adapter.control(
        SESSION,
        configure_chunk(
            "Very long initial instruction prompt here.", apply_from_ms=1000
        ),
    )
    run_bridge_unit(bridge, adapter, 1, later_unit_plan(tokenizer), [LISTEN_ID], req)
    assert len(scheduler.closed_sessions) == 0

    # Now shrink to a shorter prompt (negative delta) at unit 2.
    adapter.control(SESSION, configure_chunk("Hi.", apply_from_ms=2000))
    unit2, _ = run_bridge_unit(
        bridge, adapter, 2, later_unit_plan(tokenizer), [LISTEN_ID], req
    )
    short_ids = encode_system_prompt(tokenizer, "Hi.")
    assert len(scheduler.closed_sessions) == 1
    full_ids = list(unit2.session_request.origin_input_ids)
    assert full_ids[: len(short_ids)] == short_ids
    assert full_ids[len(short_ids)] == AUDIO_START_ID
    for start in adapter.states[SESSION].unit_starts:
        assert full_ids[start] == UNIT_ID


def test_two_updates_at_distinct_boundaries_apply_in_order() -> None:
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Prompt A")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    adapter.control(SESSION, configure_chunk("Prompt B", apply_from_ms=1000))
    adapter.control(SESSION, configure_chunk("Prompt C", apply_from_ms=2000))

    u0, _ = run_bridge_unit(
        bridge, adapter, 0, unit0_plan(tokenizer, "Prompt A"), [LISTEN_ID], req
    )
    u1, _ = run_bridge_unit(
        bridge, adapter, 1, later_unit_plan(tokenizer), [LISTEN_ID], req
    )
    u2, _ = run_bridge_unit(
        bridge, adapter, 2, later_unit_plan(tokenizer), [LISTEN_ID], req
    )

    ids_a = encode_system_prompt(tokenizer, "Prompt A")
    ids_b = encode_system_prompt(tokenizer, "Prompt B")
    ids_c = encode_system_prompt(tokenizer, "Prompt C")
    assert list(u0.session_request.origin_input_ids[: len(ids_a)]) == ids_a
    assert list(u1.session_request.origin_input_ids[: len(ids_b)]) == ids_b
    assert list(u2.session_request.origin_input_ids[: len(ids_c)]) == ids_c


@pytest.mark.parametrize("configure_first", [False, True])
def test_instruction_update_combined_with_interrupt_rewind_works_in_both_orders(
    configure_first: bool,
) -> None:
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Old prompt")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    # Unit 0 listens; unit 1 speaks; unit 2 also speaks (unheard by client).
    run_bridge_unit(
        bridge, adapter, 0, unit0_plan(tokenizer, "Old prompt"), [LISTEN_ID], req
    )
    run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, fill=6.0),
        [TTS_BOS_ID, 201, CHUNK_EOS_ID],
        req,
    )
    run_bridge_unit(
        bridge,
        adapter,
        2,
        later_unit_plan(tokenizer, fill=7.0),
        [TTS_BOS_ID, 202, CHUNK_EOS_ID],
        req,
    )

    interrupt = TimedChunk(
        CONTROL,
        0,
        0,
        0,
        {"type": INTERRUPT, "keep_through_unit": 1},
        format=SESSION_CONTROL,
        turn=1,
    )
    update = configure_chunk("New longer prompt!", apply_from_ms=3000)
    if configure_first:
        adapter.control(SESSION, update)
        adapter.control(SESSION, interrupt)
    else:
        adapter.control(SESSION, interrupt)
        adapter.control(SESSION, update)

    unit3, _ = run_bridge_unit(
        bridge, adapter, 3, later_unit_plan(tokenizer, fill=8.0), [LISTEN_ID], req
    )
    new_ids = encode_system_prompt(tokenizer, "New longer prompt!")
    full_ids = list(unit3.session_request.origin_input_ids)
    assert full_ids[: len(new_ids)] == new_ids
    # Unit 2's unheard spoken token 202 was rewound away, while unit 1's spoken token 201 stayed.
    assert 201 in full_ids
    assert 202 not in full_ids
    for start in adapter.states[SESSION].unit_starts:
        assert full_ids[start] == UNIT_ID


def test_longer_instruction_triggers_sliding_window_history_cut_on_rebuilt_history() -> (
    None
):
    window = MiniCPMODuplexWindow(
        sliding_window_mode="basic",
        basic_window_high_tokens=80,
        basic_window_low_tokens=60,
    )
    scheduler = FakeBridgeScheduler(max_req_len=512)
    adapter = make_thinker_adapter(window=window)
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Init")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(tokenizer, "Init", ref_len=2, audio_len=4),
        [LISTEN_ID],
        req,
    )
    run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, audio_len=4, fill=6.0),
        [LISTEN_ID],
        req,
    )
    run_bridge_unit(
        bridge,
        adapter,
        2,
        later_unit_plan(tokenizer, audio_len=4, fill=7.0),
        [LISTEN_ID],
        req,
    )

    # A much longer replacement prompt pushes rebuilt history above basic_window_high_tokens=80.
    long_prompt = "Updated instruction with extra guidance for sliding window."
    adapter.control(SESSION, configure_chunk(long_prompt, apply_from_ms=3000))
    unit3, _ = run_bridge_unit(
        bridge,
        adapter,
        3,
        later_unit_plan(tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        req,
    )
    long_ids = encode_system_prompt(tokenizer, long_prompt)
    full_ids = list(unit3.session_request.origin_input_ids)
    # New prompt and reference audio survive intact; at least one old unit was dropped.
    assert full_ids[: len(long_ids)] == long_ids
    assert full_ids[len(long_ids)] == AUDIO_START_ID
    assert len(adapter.states[SESSION].unit_starts) < 4
    for start in adapter.states[SESSION].unit_starts:
        assert full_ids[start] == UNIT_ID
    for span in bridge.sessions[SESSION.id].embedding_spans:
        assert all(
            full_ids[pos] == tokenizer.unk_token_id
            for pos in range(span.start, span.end)
        )


@pytest.mark.parametrize(
    "bad_old_length",
    [100, 15],
    ids=["exceeds_committed", "crosses_embedding_span"],
)
def test_replace_streaming_session_prefix_rejects_invalid_boundaries(
    bad_old_length: int,
) -> None:
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Short")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(tokenizer, "Short", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    prompt_len = len(encode_system_prompt(tokenizer, "Short"))
    # Ref audio span starts at prompt_len + 1; 15 < prompt_len? Adjust dynamically for span crossing.
    old_length = prompt_len + 2 if bad_old_length == 15 else bad_old_length
    with pytest.raises(ValueError):
        bridge.stage_prefix_replacement(
            SESSION.id,
            PrefixReplacement(old_length=old_length, new_token_ids=(101, 102)),
        )


@pytest.mark.asyncio
async def test_session_runtime_accepts_hot_instruction_update_for_minicpm() -> None:
    class RuntimeFakeClient(FakeSessionClient):
        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            del ready_timestamp_ns, ready_run_id
            return await super().append_session(session_identity, chunk)

    client = RuntimeFakeClient()
    deployment = build_realtime_deployment(
        client, MiniCPMODuplexPipelineConfig(model_path="test")
    )
    runtime = SessionRuntime(
        model="minicpm-o",
        capabilities=deployment.capabilities,
        adapter_factory=deployment.adapter_factory,
        limits=deployment.limits,
    )
    updated_events: list[Updated] = []

    async def collect() -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Updated):
                updated_events.append(envelope.event)

    collector = asyncio.create_task(collect())
    runtime.start()
    await runtime.update(
        {**SESSION_CONFIG, "instructions": "Speak English."}, "ev-open"
    )
    await runtime.append(
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        sequence=0,
        t_start_ms=0.0,
        event_id="ev-audio-0",
    )
    await runtime.update({"instructions": "Speak Japanese."}, "ev-update")
    await runtime.close("client_close")
    await collector

    assert len(updated_events) == 2
    assert updated_events[0].granted["supports_instruction_updates"] is True
    assert updated_events[1].config is not None
    assert updated_events[1].config["instructions"] == "Speak Japanese."
    assert len(client.controlled) == 1
    assert client.controlled[0][0].payload == {
        "type": CONFIGURE,
        "instructions": "Speak Japanese.",
        APPLY_FROM_MS: UNIT_MS,
    }


def test_truncate_after_instruction_update_rewinds_to_shifted_position() -> None:
    scheduler = FakeBridgeScheduler()
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Old.")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    run_bridge_unit(bridge, adapter, 0, unit0_plan(tokenizer, "Old."), [LISTEN_ID], req)
    run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, fill=6.0),
        [TTS_BOS_ID, 411, TURN_EOS_ID, CHUNK_EOS_ID],
        req,
    )

    # Replace prefix on unit 2 (reply ended at unit 1, still inside truncate window).
    adapter.control(
        SESSION, configure_chunk("Much longer updated prompt.", apply_from_ms=2000)
    )
    run_bridge_unit(
        bridge, adapter, 2, later_unit_plan(tokenizer, fill=7.0), [LISTEN_ID], req
    )
    assert len(scheduler.closed_sessions) == 1

    # Client truncates unit 1's spoken reply after the prefix replacement.
    adapter.control(
        SESSION,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": TRUNCATE, "t_ms": 0.0, "keep_through_unit": 0},
            format=SESSION_CONTROL,
            turn=1,
        ),
    )
    unit3, _ = run_bridge_unit(
        bridge, adapter, 3, later_unit_plan(tokenizer, fill=8.0), [LISTEN_ID], req
    )
    full_ids = list(unit3.session_request.origin_input_ids)
    new_ids = encode_system_prompt(tokenizer, "Much longer updated prompt.")
    assert full_ids[: len(new_ids)] == new_ids
    assert 411 not in full_ids
    for start in adapter.states[SESSION].unit_starts:
        assert full_ids[start] == UNIT_ID


def test_empty_eos_chunk_does_not_trigger_prefix_replacement() -> None:
    adapter = make_thinker_adapter()
    req = open_request("Old.")
    adapter.open(SESSION, req)
    adapter.states[SESSION].is_prefix_pending = False
    adapter.control(SESSION, configure_chunk("New.", apply_from_ms=0.0))

    eos_chunk = TimedChunk(AUDIO, 1000, 0, 1, b"", format=PCM16, eos=True)
    prep = adapter.prepare_unit(SESSION, eos_chunk, StagePayload("eos", req, None))
    assert prep.prefix_replacement is None
    assert prep.kept_token_count is None
    assert len(adapter.states[SESSION].pending_prompt_updates) == 1


@pytest.mark.asyncio
async def test_session_runtime_instruction_update_after_clear_targets_buffered_unit_start() -> (
    None
):
    class RuntimeFakeClient(FakeSessionClient):
        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            del ready_timestamp_ns, ready_run_id
            return await super().append_session(session_identity, chunk)

    client = RuntimeFakeClient()
    deployment = build_realtime_deployment(
        client, MiniCPMODuplexPipelineConfig(model_path="test")
    )
    runtime = SessionRuntime(
        model="minicpm-o",
        capabilities=deployment.capabilities,
        adapter_factory=deployment.adapter_factory,
        limits=deployment.limits,
    )
    runtime.start()
    await runtime.update(
        {**SESSION_CONFIG, "instructions": "Speak English."}, "ev-open"
    )

    half_unit_pcm = b"\0" * ((UNIT_SAMPLES // 2) * PCM16_BYTES_PER_SAMPLE)
    # Append 500 ms, clear it, append 500 ms, then update instructions before completing the unit.
    await runtime.append(half_unit_pcm, sequence=0, t_start_ms=0.0, event_id="ev-a0")
    await runtime.clear("ev-clear")
    await runtime.append(half_unit_pcm, sequence=1, t_start_ms=500.0, event_id="ev-a1")
    await runtime.update({"instructions": "Speak Chinese."}, "ev-update")
    await runtime.append(half_unit_pcm, sequence=2, t_start_ms=1000.0, event_id="ev-a2")
    # Wait briefly for the pump to dispatch the completed 500..1500 ms unit.
    for _ in range(50):
        if client.appended:
            break
        await asyncio.sleep(0.01)
    await runtime.close("client_close")

    assert len(client.controlled) == 1
    assert client.controlled[0][0].payload == {
        "type": CONFIGURE,
        "instructions": "Speak Chinese.",
        APPLY_FROM_MS: 500.0,
    }
    assert len(client.appended) == 1
    assert client.appended[0].t_start_ms == 500.0

    # Verify ThinkerAdapter applies the update to that exact 500 ms unit, not one unit later.
    adapter = make_thinker_adapter()
    req = open_request("Speak English.")
    adapter.open(SESSION, req)
    adapter.control(SESSION, client.controlled[0][0])
    plan = unit0_plan(adapter.tokenizer, "Speak English.", ref_len=3, audio_len=4)
    unit_chunk = client.appended[0]
    data = adapter.build(SESSION, unit_chunk, StagePayload("req-0", req, plan))
    expected_ids = encode_system_prompt(adapter.tokenizer, "Speak Chinese.")
    assert list(data.req.origin_input_ids[: len(expected_ids)]) == expected_ids


@pytest.mark.parametrize("sliding_window_mode", ["off", "basic"])
def test_oversized_instruction_update_is_rejected_without_releasing_kv(
    sliding_window_mode: str,
) -> None:
    window = MiniCPMODuplexWindow(
        sliding_window_mode=sliding_window_mode,
        basic_window_high_tokens=8000,
        basic_window_low_tokens=6000,
    )
    scheduler = FakeBridgeScheduler(max_req_len=8191)
    adapter = make_thinker_adapter(window=window)
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Speak English.")
    adapter.open(SESSION, req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = adapter.tokenizer

    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, audio_len=4, fill=6.0),
        [TTS_BOS_ID, 415, TURN_EOS_ID, CHUNK_EOS_ID],
        req,
    )
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    starts_before = list(adapter.states[SESSION].unit_starts)
    spans_before = len(bridge.sessions[SESSION.id].embedding_spans)

    # 8,500-char instruction exceeds the 8,192-token thinker context under DeterministicTokenizer.
    oversized_instructions = "x" * 8500
    adapter.control(
        SESSION, configure_chunk(oversized_instructions, apply_from_ms=2000)
    )
    unit2, _ = run_bridge_unit(
        bridge,
        adapter,
        2,
        later_unit_plan(tokenizer, audio_len=4, fill=7.0),
        [LISTEN_ID],
        req,
    )

    # Existing KV was never released; session stayed alive with the old instructions and history intact.
    assert len(scheduler.closed_sessions) == 0
    full_ids_2 = list(unit2.session_request.origin_input_ids)
    assert full_ids_2[: len(old_prompt_ids)] == old_prompt_ids
    assert 415 in full_ids_2
    assert adapter.states[SESSION].committed_prompt_ids == old_prompt_ids
    assert adapter.states[SESSION].unit_starts[:2] == starts_before
    assert len(bridge.sessions[SESSION.id].embedding_spans) == spans_before + 1

    # A subsequent valid instruction update still succeeds cleanly on the same session.
    adapter.control(SESSION, configure_chunk("Speak French.", apply_from_ms=3000))
    unit3, _ = run_bridge_unit(
        bridge,
        adapter,
        3,
        later_unit_plan(tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        req,
    )
    french_ids = encode_system_prompt(tokenizer, "Speak French.")
    assert len(scheduler.closed_sessions) == 1
    assert list(unit3.session_request.origin_input_ids[: len(french_ids)]) == french_ids
    assert 415 in list(unit3.session_request.origin_input_ids)


def test_oversized_pre_unit0_instruction_update_is_rejected_cleanly() -> None:
    adapter = make_thinker_adapter()
    req = open_request("Speak English.")
    adapter.open(SESSION, req)
    old_prompt_ids = encode_system_prompt(adapter.tokenizer, "Speak English.")

    adapter.control(SESSION, configure_chunk("x" * 8500, apply_from_ms=0.0))
    plan = unit0_plan(adapter.tokenizer, "Speak English.", ref_len=3, audio_len=4)
    data = adapter.build(SESSION, audio_chunk(0), StagePayload("req-0", req, plan))

    assert list(data.req.origin_input_ids[: len(old_prompt_ids)]) == old_prompt_ids
    assert adapter.states[SESSION].committed_prompt_ids == old_prompt_ids
