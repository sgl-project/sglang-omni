# SPDX-License-Identifier: Apache-2.0
"""Mid-session system instruction updates for MiniCPM-o native duplex sessions."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from sglang.srt.managers.io_struct import CloseSessionReqInput, OpenSessionReqInput
from sglang.srt.managers.utils import validate_input_length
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
    UPDATE_ID,
    ThinkerAdapter,
    build_realtime_deployment,
)
from sglang_omni.models.minicpm_o.special_tokens import REQUIRED_SPECIAL_TOKENS
from sglang_omni.pipeline.sessions import CoordinatorSessions, Session
from sglang_omni.pipeline.types import SessionControlRejectedError
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    CONFIGURE,
    CONTROL,
    INJECT_TEXT,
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
from sglang_omni.serve.realtime.control import Failure, Updated
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import InstructionUpdateRejected
from sglang_omni.serve.realtime.projection import project_control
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


def open_request(
    instructions: str = "Speak English.",
    *,
    max_new_tokens_per_unit: int | None = None,
) -> OmniRequest:
    sampling_kwargs: dict[str, object] = {"force_listen_count": 0}
    if max_new_tokens_per_unit is not None:
        sampling_kwargs["max_new_tokens_per_unit"] = max_new_tokens_per_unit
    else:
        pass
    return OmniRequest(
        None,
        params={
            "instructions": instructions,
            **MiniCPMODuplexSampling(**sampling_kwargs).model_dump(),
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
    tokenizer: DeterministicTokenizer,
    *,
    audio_len: int = 4,
    image_tokens: int = 0,
    fill: float = 7.0,
) -> PerceptionStepPlan:
    token_ids = [UNIT_ID]
    embedding_blocks: list[torch.Tensor] = []
    spans: list[dict[str, object]] = []
    if image_tokens > 0:
        # Match streaming_perception: <image>, image_tokens unk placeholders, </image>.
        token_ids.append(60)
        image_start = len(token_ids)
        token_ids.extend([tokenizer.unk_token_id] * image_tokens)
        token_ids.append(61)
        image_embeds = torch.full((image_tokens, 4), 3.0)
        embedding_blocks.append(image_embeds)
        spans.append(
            dict(
                modality="image",
                token_start=image_start,
                token_end=image_start + image_tokens,
                embedding_start=0,
                embedding_end=image_tokens,
            )
        )
    else:
        pass
    audio_start = len(token_ids)
    token_ids.extend([tokenizer.unk_token_id] * audio_len)
    audio_embeds = torch.full((audio_len, 4), fill)
    audio_embed_start = sum(int(block.shape[0]) for block in embedding_blocks)
    embedding_blocks.append(audio_embeds)
    spans.append(
        dict(
            modality="audio",
            token_start=audio_start,
            token_end=audio_start + audio_len,
            embedding_start=audio_embed_start,
            embedding_end=audio_embed_start + audio_len,
        )
    )
    return PerceptionStepPlan(
        token_ids=token_ids,
        input_embeds=torch.cat(embedding_blocks, dim=0),
        embedding_spans=spans,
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

    def __init__(
        self,
        *,
        max_req_len: int = 4096,
        max_req_input_len: int | None = None,
        available_kv_slots: int | None = None,
        free_request_slots: list[int] | None = None,
    ) -> None:
        self.tree_cache = FakeTreeCache()
        self.session_controller = SessionController(self.tree_cache)
        self.req_to_token_pool = SimpleNamespace(
            free_slots=(
                list(free_request_slots)
                if free_request_slots is not None
                else [0, 1, 2, 3]
            )
        )
        kv_size = (
            max(4096, max_req_len + 1024)
            if available_kv_slots is None
            else available_kv_slots
        )
        self.available_kv_slots = kv_size
        self.token_to_kv_pool_allocator = SimpleNamespace(
            size=kv_size,
            page_size=1,
            available_size=lambda: self.available_kv_slots,
            get_kvcache=lambda: None,
        )
        self.model_config = SimpleNamespace(vocab_size=VOCAB_SIZE)
        self.max_running_requests = 4
        self.max_req_len = max_req_len
        self.max_req_input_len = (
            max_req_len - 1 if max_req_input_len is None else max_req_input_len
        )
        self.waiting_queue: list[object] = []
        self.deferred_request_payloads: dict[str, StagePayload] = {}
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

    def release_request_kv_cache(self, req: object) -> None:
        return None

    def run_abort_callback(self, request_id: str) -> None:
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
        UPDATE_ID: 1,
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
        UPDATE_ID: 2,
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
        UPDATE_ID: 3,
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
        UPDATE_ID: 1,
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
        UPDATE_ID: 1,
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


def test_mid_session_feasibility_matches_scheduler_max_req_input_len_boundary() -> None:
    scheduler = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Speak English.", max_new_tokens_per_unit=1)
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
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    native_session = scheduler.session_controller.get(SESSION.id)
    [last_req] = native_session.turns.values()
    non_prompt_history_len = (
        native_session.committed_origin_len
        + len(last_req.output_ids)
        - len(old_prompt_ids)
    )
    # Next unit carries unit_end (1) + unit marker (1) + 4 audio tokens = 6 tokens.
    next_unit_len = 1 + len(later_unit_plan(tokenizer, audio_len=4)["token_ids"])
    wrapper_len = len(encode_system_prompt(tokenizer, ""))
    # Construct prompts whose total rebuilt input lengths hit 8190 (rejected) and 8189 (accepted).
    chars_for_8190 = 8190 - non_prompt_history_len - next_unit_len - wrapper_len
    chars_for_8189 = chars_for_8190 - 1
    instr_8190 = "a" * chars_for_8190
    instr_8189 = "b" * chars_for_8189

    # 1) Control validation rejects 8190 synchronously without queuing or releasing KV.
    control_payload = StagePayload("ctrl-8190", req, None)
    control_op = SessionOperation(
        operation="control",
        session_identity=SESSION,
        stages=(THINKER_STAGE,),
        chunk=configure_chunk(instr_8190, apply_from_ms=1000),
    )
    [reply_8190] = bridge.apply_operation(control_payload, control_op)
    assert reply_8190.data["controlled"] is False
    assert "8189" in reply_8190.data["error"]
    assert adapter.states[SESSION].pending_prompt_updates == []
    assert len(scheduler.closed_sessions) == 0

    # 2) Even if staged directly, create_session_request also rejects 8190 without releasing KV.
    adapter.control(SESSION, configure_chunk(instr_8190, apply_from_ms=1000))
    unit1_rejected, _ = run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(tokenizer, audio_len=4, fill=6.0),
        [LISTEN_ID],
        req,
    )
    assert len(scheduler.closed_sessions) == 0
    assert (
        list(unit1_rejected.session_request.origin_input_ids[: len(old_prompt_ids)])
        == old_prompt_ids
    )
    assert adapter.states[SESSION].committed_prompt_ids == old_prompt_ids

    # 3) On a fresh session, 8189 is accepted by both control validation and SGLang validate_input_length.
    scheduler_ok = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    adapter_ok = make_thinker_adapter()
    bridge_ok = ARSessionBridge(scheduler_ok, adapter_ok)
    adapter_ok.open(SESSION, req)
    bridge_ok.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge_ok.open_streaming_session(SESSION.id)
    run_bridge_unit(
        bridge_ok,
        adapter_ok,
        0,
        unit0_plan(adapter_ok.tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    control_ok_payload = StagePayload("ctrl-8189", req, None)
    control_ok_op = SessionOperation(
        operation="control",
        session_identity=SESSION,
        stages=(THINKER_STAGE,),
        chunk=configure_chunk(instr_8189, apply_from_ms=1000),
    )
    [reply_8189] = bridge_ok.apply_operation(control_ok_payload, control_ok_op)
    assert reply_8189.data == {"controlled": True}
    unit1_ok, _ = run_bridge_unit(
        bridge_ok,
        adapter_ok,
        1,
        later_unit_plan(adapter_ok.tokenizer, audio_len=4, fill=7.0),
        [LISTEN_ID],
        req,
    )
    assert len(scheduler_ok.closed_sessions) == 1
    assert len(unit1_ok.session_request.origin_input_ids) == 8189
    assert (
        validate_input_length(
            unit1_ok.session_request,
            scheduler_ok.max_req_input_len,
            allow_auto_truncate=False,
        )
        is None
    )


def test_pre_unit0_feasibility_matches_scheduler_max_req_input_len_boundary() -> None:
    req = open_request("Speak English.", max_new_tokens_per_unit=1)
    adapter_reject = make_thinker_adapter()
    adapter_reject.open(SESSION, req)
    tokenizer = adapter_reject.tokenizer
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    plan = unit0_plan(tokenizer, "Speak English.", ref_len=3, audio_len=4)
    tail_len = len(plan["token_ids"]) - len(old_prompt_ids)
    wrapper_len = len(encode_system_prompt(tokenizer, ""))
    chars_for_8190 = 8190 - tail_len - wrapper_len
    chars_for_8189 = chars_for_8190 - 1

    # 8190 tokens must be rejected on the pre-unit-0 path.
    adapter_reject.control(
        SESSION, configure_chunk("a" * chars_for_8190, apply_from_ms=0.0)
    )
    data_reject = adapter_reject.build(
        SESSION, audio_chunk(0), StagePayload("req-0", req, plan)
    )
    assert (
        list(data_reject.req.origin_input_ids[: len(old_prompt_ids)]) == old_prompt_ids
    )
    assert adapter_reject.states[SESSION].committed_prompt_ids == old_prompt_ids

    # 8189 tokens must be accepted and pass SGLang validate_input_length(max_req_input_len=8190).
    adapter_ok = make_thinker_adapter()
    adapter_ok.open(SESSION, req)
    instr_8189 = "b" * chars_for_8189
    adapter_ok.control(SESSION, configure_chunk(instr_8189, apply_from_ms=0.0))
    data_ok = adapter_ok.build(
        SESSION, audio_chunk(0), StagePayload("req-0", req, plan)
    )
    expected_ids = encode_system_prompt(adapter_ok.tokenizer, instr_8189)
    assert len(data_ok.req.origin_input_ids) == 8189
    assert list(data_ok.req.origin_input_ids[: len(expected_ids)]) == expected_ids
    assert validate_input_length(data_ok.req, 8190, allow_auto_truncate=False) is None


@pytest.mark.asyncio
async def test_rejected_instruction_update_propagates_to_client_and_keeps_config_synced() -> (
    None
):
    scheduler = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    thinker = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, thinker)
    bridge_req = open_request("Speak English.", max_new_tokens_per_unit=1)
    thinker.open(SESSION, bridge_req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    run_bridge_unit(
        bridge,
        thinker,
        0,
        unit0_plan(thinker.tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        bridge_req,
    )
    old_prompt_ids = encode_system_prompt(thinker.tokenizer, "Speak English.")

    class BridgeControlClient(FakeSessionClient):
        def __init__(self) -> None:
            super().__init__()
            self.identity = SESSION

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

        async def control_session(
            self,
            session_identity: SessionIdentity,
            event: TimedChunk,
            *,
            stages: list[str] | None = None,
            should_preempt: bool = False,
            is_ordered: bool = True,
        ) -> None:
            del is_ordered
            await super().control_session(
                session_identity, event, stages=stages, should_preempt=should_preempt
            )
            payload = StagePayload(f"ctrl-{len(self.controlled)}", bridge_req, None)
            op = SessionOperation(
                operation="control",
                session_identity=session_identity,
                stages=(THINKER_STAGE,),
                chunk=event,
                should_preempt=should_preempt,
            )
            [reply] = bridge.apply_operation(payload, op)
            if isinstance(reply.data, dict) and reply.data.get("controlled") is False:
                raise SessionControlRejectedError(
                    str(reply.data.get("error") or "session control rejected")
                )
            else:
                pass

    client = BridgeControlClient()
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
    await asyncio.sleep(0)
    assert len(updated_events) == 1

    # Oversized update must raise ProtocolError, emit no session.updated, and leave config/adapter untouched.
    oversized = "x" * 8500
    with pytest.raises(ProtocolError) as first_exc:
        await runtime.update({"instructions": oversized}, "ev-reject-1")
    await asyncio.sleep(0)
    assert first_exc.value.code == "invalid_request"
    assert first_exc.value.param == "session.instructions"
    assert runtime.state == "OPEN"
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter is not None
    assert runtime.adapter.current_instructions == "Speak English."
    assert len(client.controlled) == 1
    assert len(updated_events) == 1

    # Retrying identical oversized instructions must send CONFIGURE again and fail again.
    with pytest.raises(ProtocolError) as retry_exc:
        await runtime.update({"instructions": oversized}, "ev-reject-2")
    await asyncio.sleep(0)
    assert retry_exc.value.code == "invalid_request"
    assert len(client.controlled) == 2
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter.current_instructions == "Speak English."
    assert len(updated_events) == 1
    assert len(scheduler.closed_sessions) == 0

    # A valid follow-up update on the same live session succeeds and applies on the next unit.
    await runtime.update({"instructions": "Speak French."}, "ev-valid")
    await asyncio.sleep(0)
    assert runtime.config["instructions"] == "Speak French."
    assert runtime.adapter.current_instructions == "Speak French."
    assert len(client.controlled) == 3

    unit1, _ = run_bridge_unit(
        bridge,
        thinker,
        1,
        later_unit_plan(thinker.tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        bridge_req,
    )
    french_ids = encode_system_prompt(thinker.tokenizer, "Speak French.")
    assert list(unit1.session_request.origin_input_ids[: len(french_ids)]) == french_ids
    assert thinker.states[SESSION].committed_prompt_ids == french_ids
    assert thinker.states[SESSION].committed_prompt_ids != old_prompt_ids

    await runtime.close("client_close")
    await collector
    assert len(updated_events) == 2
    assert updated_events[1].config is not None
    assert updated_events[1].config["instructions"] == "Speak French."


@pytest.mark.asyncio
async def test_coordinator_sessions_control_session_raises_rejection_without_failing_session() -> (
    None
):
    class StubRunner(CoordinatorSessions):
        def __init__(self) -> None:
            self.graphs = {}
            self.sessions = {}
            self.completion_futures = {}
            self.session_stream_handlers = {}
            self.replica_topology = SimpleNamespace(logical_name=lambda name: name)
            self.results = [
                {"controlled": False, "error": "instructions exceed context"},
                {"controlled": True},
            ]
            self.failed = False
            self.released: list[str] = []
            self.serial = 0

        def fail_session(self, session: Session, error: Exception) -> None:
            self.failed = True

        async def submit_session_operation(
            self,
            session: Session,
            operation: str,
            *,
            owner: str | None = None,
            chunk: TimedChunk | None = None,
            request_id: str | None = None,
            is_returned_turn_end: bool = False,
            should_preempt: bool = False,
            preempted_request_ids: tuple[str, ...] = (),
        ) -> str:
            resolved_id = request_id or f"ctrl-{self.serial}"
            self.serial += 1
            future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
            future.set_result(self.results.pop(0))
            self.completion_futures[resolved_id] = future
            return resolved_id

        async def release_submission(
            self,
            request_id: str,
            future: asyncio.Future[object],
            *,
            clean_session_close: bool = False,
        ) -> None:
            self.completion_futures.pop(request_id, None)
            self.released.append(request_id)

    runner = StubRunner()
    session = Session(
        session_identity=SESSION,
        request=OmniRequest(None),
        stages=(THINKER_STAGE,),
        bindings={},
        limits=SessionLimits(),
    )
    runner.sessions[SESSION.id] = session

    with pytest.raises(
        SessionControlRejectedError, match="instructions exceed context"
    ):
        await runner.control_session(
            SESSION, configure_chunk("x" * 8500), stages=[THINKER_STAGE]
        )
    assert runner.failed is False
    assert session.is_closing is False
    assert session.is_closed is False
    assert session.error is None
    assert runner.released == ["ctrl-0"]

    # Subsequent accepted control on the same session succeeds cleanly through real session_operation/finish_session_operation.
    await runner.control_session(
        SESSION, configure_chunk("Speak French."), stages=[THINKER_STAGE]
    )
    assert runner.failed is False
    assert runner.released == ["ctrl-0", "ctrl-1"]


def emit_thinker_result_as_voice(
    client: FakeSessionClient,
    session_identity: SessionIdentity,
    seq: int,
    thinker_result: dict[str, object],
) -> None:
    voice_payload: dict[str, object] = dict(
        text=thinker_result["text"],
        pcm=b"",
        end_of_turn=thinker_result["end_of_turn"],
        is_listen=thinker_result["is_listen"],
        model_end_of_turn=thinker_result["end_of_turn"],
        is_speech_cut=False,
        is_partial_unit=False,
        delegates=thinker_result["delegates"],
    )
    if "instruction_update_rejection" in thinker_result:
        voice_payload["instruction_update_rejection"] = thinker_result[
            "instruction_update_rejection"
        ]
    else:
        pass
    client.outputs.put_nowait(
        OutputChunk(
            session_identity=session_identity,
            input_seq=seq,
            modality="voice",
            t_start_ms=0.0,
            duration_ms=0.0,
            seq=seq,
            payload=voice_payload,
            turn=0,
        )
    )
    client.done(seq)


@pytest.mark.asyncio
async def test_late_rejection_on_unit0_with_reference_audio_propagates_and_restores_config() -> (
    None
):
    scheduler = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    thinker = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, thinker)
    bridge_req = open_request("Speak English.", max_new_tokens_per_unit=1)
    thinker.open(SESSION, bridge_req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = thinker.tokenizer
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    ref_len = 20
    audio_len = 4
    plan0 = unit0_plan(
        tokenizer, "Speak English.", ref_len=ref_len, audio_len=audio_len
    )
    tail_len = len(plan0["token_ids"]) - len(old_prompt_ids)
    wrapper_len = len(encode_system_prompt(tokenizer, ""))
    # Passes pre-unit-0 control check (ref_len unknown), but hits 8190 > 8189 when unit 0 runs.
    instr_8190 = "r" * (8190 - tail_len - wrapper_len)
    plans_by_seq: dict[int, PerceptionStepPlan] = {
        0: plan0,
        1: later_unit_plan(tokenizer, audio_len=audio_len, fill=8.0),
    }
    units_run: list[SessionUnit] = []

    class FullLoopClient(FakeSessionClient):
        def __init__(self) -> None:
            super().__init__(auto_done=False)
            self.identity = SESSION

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            del ready_timestamp_ns, ready_run_id
            seq = await super().append_session(session_identity, chunk)
            unit, request_data = run_bridge_unit(
                bridge,
                thinker,
                seq,
                plans_by_seq[seq],
                [LISTEN_ID],
                bridge_req,
            )
            units_run.append(unit)
            emit_thinker_result_as_voice(
                self, session_identity, seq, request_data.stage_payload.data
            )
            return seq

        async def control_session(
            self,
            session_identity: SessionIdentity,
            event: TimedChunk,
            *,
            stages: list[str] | None = None,
            should_preempt: bool = False,
            is_ordered: bool = True,
        ) -> None:
            del is_ordered
            await super().control_session(
                session_identity, event, stages=stages, should_preempt=should_preempt
            )
            payload = StagePayload(f"ctrl-{len(self.controlled)}", bridge_req, None)
            op = SessionOperation(
                operation="control",
                session_identity=session_identity,
                stages=(THINKER_STAGE,),
                chunk=event,
                should_preempt=should_preempt,
            )
            [reply] = bridge.apply_operation(payload, op)
            if isinstance(reply.data, dict) and reply.data.get("controlled") is False:
                raise SessionControlRejectedError(
                    str(reply.data.get("error") or "session control rejected")
                )
            else:
                pass

    client = FullLoopClient()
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
    failure_events: list[Failure] = []

    async def collect() -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Updated):
                updated_events.append(envelope.event)
            elif isinstance(envelope.event, Failure):
                failure_events.append(envelope.event)
            else:
                pass

    collector = asyncio.create_task(collect())
    runtime.start()
    await runtime.update(
        {**SESSION_CONFIG, "instructions": "Speak English."}, "ev-open"
    )
    await runtime.update({"instructions": instr_8190}, "ev-update-0")
    await asyncio.sleep(0)
    assert len(client.controlled) == 1
    assert len(updated_events) == 2

    # Unit 0 with reference audio late-rejects the update at 8190 > 8189.
    await runtime.append(
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        sequence=0,
        t_start_ms=0.0,
        event_id="ev-audio-0",
    )
    for _ in range(50):
        if len(failure_events) >= 1 and len(updated_events) >= 3:
            break
        await asyncio.sleep(0.01)

    assert runtime.state == "OPEN"
    assert len(units_run) == 1
    assert (
        list(units_run[0].session_request.origin_input_ids[: len(old_prompt_ids)])
        == old_prompt_ids
    )
    assert thinker.states[SESSION].committed_prompt_ids == old_prompt_ids
    assert thinker.states[SESSION].committed_instructions == "Speak English."
    assert len(failure_events) == 1
    assert failure_events[0].is_fatal is False
    assert failure_events[0].code == "invalid_request"
    assert failure_events[0].param == "session.instructions"
    assert "8189" in failure_events[0].message
    projected_failure = project_control(failure_events[0])
    assert projected_failure["type"] == "error"
    assert projected_failure["sglang"]["fatal"] is False
    assert len(updated_events) == 3
    assert updated_events[2].config is not None
    assert updated_events[2].config["instructions"] == "Speak English."
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter is not None
    assert runtime.adapter.current_instructions == "Speak English."

    # Retrying identical instructions must send CONFIGURE again (now rejected synchronously).
    with pytest.raises(ProtocolError) as retry_exc:
        await runtime.update({"instructions": instr_8190}, "ev-retry")
    assert retry_exc.value.code == "invalid_request"
    assert retry_exc.value.param == "session.instructions"
    assert len(client.controlled) == 2
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter.current_instructions == "Speak English."

    # A valid follow-up instruction update still succeeds cleanly on unit 1.
    await runtime.update({"instructions": "Speak French."}, "ev-french")
    await runtime.append(
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        sequence=1,
        t_start_ms=1000.0,
        event_id="ev-audio-1",
    )
    for _ in range(50):
        if len(units_run) >= 2:
            break
        await asyncio.sleep(0.01)
    french_ids = encode_system_prompt(tokenizer, "Speak French.")
    assert (
        list(units_run[1].session_request.origin_input_ids[: len(french_ids)])
        == french_ids
    )
    assert thinker.states[SESSION].committed_instructions == "Speak French."

    await runtime.close("client_close")
    await collector


@pytest.mark.asyncio
async def test_late_rejection_on_subsequent_image_unit_propagates_and_restores_config() -> (
    None
):
    scheduler = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    thinker = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, thinker)
    bridge_req = open_request("Speak English.", max_new_tokens_per_unit=1)
    thinker.open(SESSION, bridge_req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = thinker.tokenizer
    old_prompt_ids = encode_system_prompt(tokenizer, "Speak English.")
    audio_len = 4
    image_tokens = 64
    plan0 = unit0_plan(tokenizer, "Speak English.", ref_len=3, audio_len=audio_len)
    plan1_with_image = later_unit_plan(
        tokenizer, audio_len=audio_len, image_tokens=image_tokens, fill=7.0
    )
    plan2_audio_only = later_unit_plan(tokenizer, audio_len=audio_len, fill=8.0)
    plans_by_seq: dict[int, PerceptionStepPlan] = {
        0: plan0,
        1: plan1_with_image,
        2: plan2_audio_only,
    }
    units_run: list[SessionUnit] = []

    class FullLoopClient(FakeSessionClient):
        def __init__(self) -> None:
            super().__init__(auto_done=False)
            self.identity = SESSION

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            del ready_timestamp_ns, ready_run_id
            seq = await super().append_session(session_identity, chunk)
            unit, request_data = run_bridge_unit(
                bridge,
                thinker,
                seq,
                plans_by_seq[seq],
                [LISTEN_ID],
                bridge_req,
            )
            units_run.append(unit)
            emit_thinker_result_as_voice(
                self, session_identity, seq, request_data.stage_payload.data
            )
            return seq

        async def control_session(
            self,
            session_identity: SessionIdentity,
            event: TimedChunk,
            *,
            stages: list[str] | None = None,
            should_preempt: bool = False,
            is_ordered: bool = True,
        ) -> None:
            del is_ordered
            await super().control_session(
                session_identity, event, stages=stages, should_preempt=should_preempt
            )
            payload = StagePayload(f"ctrl-{len(self.controlled)}", bridge_req, None)
            op = SessionOperation(
                operation="control",
                session_identity=session_identity,
                stages=(THINKER_STAGE,),
                chunk=event,
                should_preempt=should_preempt,
            )
            [reply] = bridge.apply_operation(payload, op)
            if isinstance(reply.data, dict) and reply.data.get("controlled") is False:
                raise SessionControlRejectedError(
                    str(reply.data.get("error") or "session control rejected")
                )
            else:
                pass

    client = FullLoopClient()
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
    failure_events: list[Failure] = []

    async def collect() -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Updated):
                updated_events.append(envelope.event)
            elif isinstance(envelope.event, Failure):
                failure_events.append(envelope.event)
            else:
                pass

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
    for _ in range(50):
        if len(units_run) >= 1:
            break
        await asyncio.sleep(0.01)

    native_session = scheduler.session_controller.get(SESSION.id)
    [last_req] = native_session.turns.values()
    non_prompt_history_len = (
        native_session.committed_origin_len
        + len(last_req.output_ids)
        - len(old_prompt_ids)
    )
    # Unit 1 carries unit_end (1) + plan1_with_image (1 + 66 image + 4 audio = 71) = 72 tokens.
    unit1_with_image_len = 1 + len(plan1_with_image["token_ids"])
    wrapper_len = len(encode_system_prompt(tokenizer, ""))
    # Fits an audio-only unit (8124 <= 8189), but hits 8190 > 8189 on the image-bearing unit 1.
    instr_fits_audio = "m" * (
        8190 - non_prompt_history_len - unit1_with_image_len - wrapper_len
    )

    await runtime.update({"instructions": instr_fits_audio}, "ev-update-1")
    await asyncio.sleep(0)
    assert len(client.controlled) == 1
    assert len(updated_events) == 2

    # Unit 1 with image late-rejects without releasing KV and restores advertised instructions.
    await runtime.append(
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        sequence=1,
        t_start_ms=1000.0,
        event_id="ev-audio-1",
    )
    for _ in range(50):
        if len(failure_events) >= 1 and len(updated_events) >= 3:
            break
        await asyncio.sleep(0.01)

    assert runtime.state == "OPEN"
    assert len(scheduler.closed_sessions) == 0
    assert (
        list(units_run[1].session_request.origin_input_ids[: len(old_prompt_ids)])
        == old_prompt_ids
    )
    assert thinker.states[SESSION].committed_prompt_ids == old_prompt_ids
    assert thinker.states[SESSION].committed_instructions == "Speak English."
    assert len(failure_events) == 1
    assert failure_events[0].is_fatal is False
    assert failure_events[0].code == "invalid_request"
    assert failure_events[0].param == "session.instructions"
    assert len(updated_events) == 3
    assert updated_events[2].config is not None
    assert updated_events[2].config["instructions"] == "Speak English."
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter is not None
    assert runtime.adapter.current_instructions == "Speak English."

    # Retrying identical instructions must send CONFIGURE again (now rejected synchronously since unit 1 grew history).
    with pytest.raises(ProtocolError) as retry_exc:
        await runtime.update({"instructions": instr_fits_audio}, "ev-retry-audio")
    assert retry_exc.value.code == "invalid_request"
    assert retry_exc.value.param == "session.instructions"
    assert len(client.controlled) == 2
    assert runtime.config["instructions"] == "Speak English."
    assert runtime.adapter.current_instructions == "Speak English."

    # A valid follow-up update on the same live session succeeds and rebuilds KV cleanly on unit 2.
    await runtime.update({"instructions": "Speak French."}, "ev-valid-audio")
    assert len(client.controlled) == 3
    await runtime.append(
        b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
        sequence=2,
        t_start_ms=2000.0,
        event_id="ev-audio-2",
    )
    for _ in range(50):
        if len(units_run) >= 3:
            break
        await asyncio.sleep(0.01)

    expected_ids = encode_system_prompt(tokenizer, "Speak French.")
    assert len(scheduler.closed_sessions) == 1
    assert (
        list(units_run[2].session_request.origin_input_ids[: len(expected_ids)])
        == expected_ids
    )
    assert (
        validate_input_length(
            units_run[2].session_request,
            scheduler.max_req_input_len,
            allow_auto_truncate=False,
        )
        is None
    )
    assert thinker.states[SESSION].committed_instructions == "Speak French."
    assert runtime.config["instructions"] == "Speak French."
    assert runtime.adapter.current_instructions == "Speak French."

    await runtime.close("client_close")
    await collector


@pytest.mark.asyncio
async def test_older_late_rejection_does_not_roll_back_newer_identical_instruction_update() -> (
    None
):
    window = MiniCPMODuplexWindow(
        sliding_window_mode="basic",
        basic_window_high_tokens=8150,
        basic_window_low_tokens=8100,
    )
    scheduler = FakeBridgeScheduler(max_req_len=8191, max_req_input_len=8190)
    thinker = make_thinker_adapter(window=window)
    bridge = ARSessionBridge(scheduler, thinker)
    bridge_req = open_request("Prompt A", max_new_tokens_per_unit=1)
    thinker.open(SESSION, bridge_req)
    bridge.sessions[SESSION.id] = BridgeSession(session_identity=SESSION)
    assert bridge.open_streaming_session(SESSION.id)
    tokenizer = thinker.tokenizer
    old_prompt_ids = encode_system_prompt(tokenizer, "Prompt A")
    audio_len = 4
    image_tokens = 64
    plan0 = unit0_plan(tokenizer, "Prompt A", ref_len=3, audio_len=audio_len)
    plan1_with_image = later_unit_plan(
        tokenizer, audio_len=audio_len, image_tokens=image_tokens, fill=6.0
    )
    plan2_audio = later_unit_plan(tokenizer, audio_len=audio_len, fill=7.0)
    plan3_audio = later_unit_plan(tokenizer, audio_len=audio_len, fill=8.0)
    plans_by_seq: dict[int, PerceptionStepPlan] = {
        0: plan0,
        1: plan1_with_image,
        2: plan2_audio,
        3: plan3_audio,
    }
    units_run: list[SessionUnit] = []
    unit1_started = asyncio.Event()
    release_unit1 = asyncio.Event()

    class GatedLoopClient(FakeSessionClient):
        def __init__(self) -> None:
            super().__init__(auto_done=False)
            self.identity = SESSION

        async def append_session(
            self,
            session_identity: SessionIdentity,
            chunk: TimedChunk,
            *,
            ready_timestamp_ns: int | None = None,
            ready_run_id: str | None = None,
        ) -> int:
            del ready_timestamp_ns, ready_run_id
            seq = await super().append_session(session_identity, chunk)
            if seq == 1:
                unit1_started.set()
                await release_unit1.wait()
            else:
                pass
            unit, request_data = run_bridge_unit(
                bridge,
                thinker,
                seq,
                plans_by_seq[seq],
                [LISTEN_ID],
                bridge_req,
            )
            units_run.append(unit)
            emit_thinker_result_as_voice(
                self, session_identity, seq, request_data.stage_payload.data
            )
            return seq

        async def control_session(
            self,
            session_identity: SessionIdentity,
            event: TimedChunk,
            *,
            stages: list[str] | None = None,
            should_preempt: bool = False,
            is_ordered: bool = True,
        ) -> None:
            del is_ordered
            await super().control_session(
                session_identity, event, stages=stages, should_preempt=should_preempt
            )
            payload = StagePayload(f"ctrl-{len(self.controlled)}", bridge_req, None)
            op = SessionOperation(
                operation="control",
                session_identity=session_identity,
                stages=(THINKER_STAGE,),
                chunk=event,
                should_preempt=should_preempt,
            )
            [reply] = bridge.apply_operation(payload, op)
            if isinstance(reply.data, dict) and reply.data.get("controlled") is False:
                raise SessionControlRejectedError(
                    str(reply.data.get("error") or "session control rejected")
                )
            else:
                pass

    client = GatedLoopClient()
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
    failure_events: list[Failure] = []

    async def collect() -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Updated):
                updated_events.append(envelope.event)
            elif isinstance(envelope.event, Failure):
                failure_events.append(envelope.event)
            else:
                pass

    collector = asyncio.create_task(collect())
    runtime.start()
    await runtime.update({**SESSION_CONFIG, "instructions": "Prompt A"}, "ev-open")
    one_unit_pcm = b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    await runtime.append(one_unit_pcm, sequence=0, t_start_ms=0.0, event_id="ev-a0")
    for _ in range(50):
        if len(units_run) >= 1:
            break
        await asyncio.sleep(0.01)

    native_session = scheduler.session_controller.get(SESSION.id)
    [last_req] = native_session.turns.values()
    non_prompt_history_len = (
        native_session.committed_origin_len
        + len(last_req.output_ids)
        - len(old_prompt_ids)
    )
    unit1_with_image_len = 1 + len(plan1_with_image["token_ids"])
    wrapper_len = len(encode_system_prompt(tokenizer, ""))
    # B hits 8190 > 8189 on image-bearing unit 1, but fits audio-only unit 3 after sliding-window trimming.
    prompt_b = "b" * (
        8190 - non_prompt_history_len - unit1_with_image_len - wrapper_len
    )
    prompt_c = "Prompt C"

    # Queue B at 1s (update_id=1), start unit 1 and hold it before emitting its rejection.
    await runtime.update({"instructions": prompt_b}, "ev-b-1")
    await runtime.append(one_unit_pcm, sequence=1, t_start_ms=1000.0, event_id="ev-a1")
    await asyncio.wait_for(unit1_started.wait(), timeout=2.0)

    # While unit 1 is still in flight, queue C at 2s (update_id=2) and B again at 3s (update_id=3).
    await runtime.update({"instructions": prompt_c}, "ev-c-2")
    await runtime.append(one_unit_pcm, sequence=2, t_start_ms=2000.0, event_id="ev-a2")
    await runtime.update({"instructions": prompt_b}, "ev-b-3")
    await runtime.append(one_unit_pcm, sequence=3, t_start_ms=3000.0, event_id="ev-a3")
    assert [c[0].payload[UPDATE_ID] for c in client.controlled] == [1, 2, 3]

    # Release unit 1: update_id=1 late-rejects, unit 2 applies C, unit 3 applies B (update_id=3).
    release_unit1.set()
    for _ in range(100):
        if len(units_run) >= 4 and len(failure_events) >= 1:
            break
        await asyncio.sleep(0.01)

    assert len(units_run) == 4
    assert len(failure_events) == 1
    assert failure_events[0].is_fatal is False
    # Older rejection (update_id=1) must NOT roll back the newer B (update_id=3).
    assert thinker.states[SESSION].committed_instructions == prompt_b
    assert runtime.config["instructions"] == prompt_b
    assert runtime.adapter is not None
    assert runtime.adapter.current_instructions == prompt_b
    assert runtime.adapter.latest_instruction_update_id == 3

    # Sending Prompt A now must emit a new CONFIGURE control (update_id=4).
    await runtime.update({"instructions": "Prompt A"}, "ev-a-4")
    assert len(client.controlled) == 4
    assert client.controlled[3][0].payload[UPDATE_ID] == 4
    assert client.controlled[3][0].payload["instructions"] == "Prompt A"

    await runtime.close("client_close")
    await collector


@pytest.mark.asyncio
async def test_rejection_during_concurrent_non_instruction_update_does_not_resurrect_rejected_prompt() -> (
    None
):
    client = FakeSessionClient()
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
    failure_events: list[Failure] = []

    async def collect() -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Updated):
                updated_events.append(envelope.event)
            elif isinstance(envelope.event, Failure):
                failure_events.append(envelope.event)
            else:
                pass

    collector = asyncio.create_task(collect())
    runtime.start()
    await runtime.update({**SESSION_CONFIG, "instructions": "Prompt A"}, "ev-open")
    await runtime.update({"instructions": "Prompt B"}, "ev-b")
    assert len(client.controlled) == 1
    assert client.controlled[0][0].payload[UPDATE_ID] == 1

    negotiate_entered = threading.Event()
    release_negotiate = threading.Event()
    original_negotiate = runtime.negotiation.negotiate

    def gated_negotiate(current, state, patch):
        result = original_negotiate(current, state, patch)
        negotiate_entered.set()
        assert release_negotiate.wait(timeout=5.0)
        return result

    runtime.negotiation.negotiate = gated_negotiate  # type: ignore[method-assign]

    # Start an output_modalities-only update that snapshots config with instructions="Prompt B".
    modality_task = asyncio.create_task(
        runtime.update({"output_modalities": ["text"]}, "ev-modalities")
    )
    for _ in range(50):
        if negotiate_entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert negotiate_entered.is_set()

    # While negotiate() is suspended in the worker thread, the late rejection for update_id=1 arrives.
    await runtime.emit(
        InstructionUpdateRejected(
            message="instructions require 8190 input tokens, exceeding maximum allowed input length (8189 tokens)",
            instructions="Prompt A",
            rejected_update_id=1,
        )
    )
    release_negotiate.set()
    await modality_task
    await asyncio.sleep(0)

    # The concurrent update must NOT re-submit rejected Prompt B and must preserve restored Prompt A.
    assert len(client.controlled) == 1
    assert len(failure_events) == 1
    assert runtime.config["instructions"] == "Prompt A"
    assert runtime.config["output_modalities"] == ["text"]
    assert runtime.adapter is not None
    assert runtime.adapter.current_instructions == "Prompt A"
    assert updated_events[-1].client_event_id == "ev-modalities"
    assert updated_events[-1].config is not None
    assert updated_events[-1].config["instructions"] == "Prompt A"
    assert updated_events[-1].config["output_modalities"] == ["text"]

    await runtime.close("client_close")
    await collector


def test_thinker_open_preserves_empty_initial_instructions_verbatim() -> None:
    adapter = make_thinker_adapter()
    adapter.open(SESSION, open_request(""))
    state = adapter.states[SESSION]
    assert state.committed_instructions == ""
    assert state.committed_prompt_ids == encode_system_prompt(adapter.tokenizer, "")


def test_validate_control_does_not_falsely_reject_when_queued_tokens_wait_for_idle_unit() -> (
    None
):
    scheduler = FakeBridgeScheduler(max_req_len=8192, max_req_input_len=8191)
    adapter = make_thinker_adapter(
        window=MiniCPMODuplexWindow(sliding_window_mode="off")
    )
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("A", max_new_tokens_per_unit=1)
    bridge.apply_operation(
        StagePayload("open", req, None),
        SessionOperation("open", SESSION, (THINKER_STAGE,)),
    )

    # Complete unit 0 so retained history is populated and the model is in an open turn (is_turn_ended=False).
    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(adapter.tokenizer, "A", ref_len=3, audio_len=4),
        [TTS_BOS_ID, 200, CHUNK_EOS_ID],
        req,
    )
    state = adapter.states[SESSION]
    state.is_turn_ended = False

    # Queue a large mid-session text injection that will NOT be drained while the turn stays open.
    inject_payload = StagePayload("inject", req, None)
    bridge.apply_operation(
        inject_payload,
        SessionOperation(
            "control",
            SESSION,
            (THINKER_STAGE,),
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {"type": INJECT_TEXT, "role": "system", "text": "Z" * 1000},
                format=SESSION_CONTROL,
            ),
        ),
    )
    assert len(state.injected_token_ids) > 1000

    # Size a new instruction that leaves room for the next audio unit (without the queued injection)
    # right up to the 8189-token scheduler limit, which would exceed 8189 if queued injection tokens were charged.
    retained = bridge.retained_history_tokens(SESSION.id)
    old_prompt_len = len(state.committed_prompt_ids or [])
    next_unit_len = 1 + 1 + 4  # unit_end + <unit> + 4 audio tokens
    target_new_prompt_len = 8189 - (retained - old_prompt_len) - next_unit_len
    base_len = len(encode_system_prompt(adapter.tokenizer, ""))
    fitting_instructions = "Q" * (target_new_prompt_len - base_len)

    ctrl_payload = StagePayload("ctrl-fit", req, None)
    bridge.apply_operation(
        ctrl_payload,
        SessionOperation(
            "control", SESSION, (THINKER_STAGE,), configure_chunk(fitting_instructions)
        ),
    )
    assert ctrl_payload.data == {"controlled": True}

    # Unit 1 runs while is_turn_ended is False, so injected_token_ids stay queued and the replacement fits!
    unit1, req_data1 = run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(adapter.tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        req,
    )
    assert unit1.session_request is not None
    assert len(unit1.session_request.origin_input_ids) == 8189
    assert req_data1.instruction_update_rejection is None
    assert state.committed_instructions == fitting_instructions
    assert len(state.injected_token_ids) > 1000


def test_prefix_replacement_rejected_before_kv_release_when_kv_or_slots_exhausted() -> (
    None
):
    # Case 1: KV pool has enough room for the next unit without rebuild, but not for a longer rebuilt prefix.
    scheduler = FakeBridgeScheduler(max_req_len=4096, available_kv_slots=30)
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Speak English.", max_new_tokens_per_unit=1)
    bridge.apply_operation(
        StagePayload("open", req, None),
        SessionOperation("open", SESSION, (THINKER_STAGE,)),
    )
    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(adapter.tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    initial_prompt_ids = list(adapter.states[SESSION].committed_prompt_ids or [])
    initial_spans = list(bridge.sessions[SESSION.id].embedding_spans)
    scheduler.tree_cache.records[SESSION.id] = SimpleNamespace(
        kv_allocated_len=40, holds_kv=True
    )

    longer_instructions = "Speak English with a much longer system prompt." + "!" * 80
    ctrl_payload = StagePayload("ctrl-kv", req, None)
    bridge.apply_operation(
        ctrl_payload,
        SessionOperation(
            "control", SESSION, (THINKER_STAGE,), configure_chunk(longer_instructions)
        ),
    )
    assert ctrl_payload.data == {"controlled": True}

    _, req_data1 = run_bridge_unit(
        bridge,
        adapter,
        1,
        later_unit_plan(adapter.tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        req,
    )
    assert scheduler.closed_sessions == []
    assert adapter.states[SESSION].committed_prompt_ids == initial_prompt_ids
    assert adapter.states[SESSION].committed_instructions == "Speak English."
    assert len(bridge.sessions[SESSION.id].embedding_spans) == len(initial_spans) + 1
    assert req_data1.instruction_update_rejection is not None
    assert "KV capacity" in str(req_data1.instruction_update_rejection["reason"])

    # Case 2: Request-to-token slots exhausted (0 free slots while this session holds KV).
    scheduler2 = FakeBridgeScheduler(
        max_req_len=4096, available_kv_slots=4096, free_request_slots=[]
    )
    adapter2 = make_thinker_adapter()
    bridge2 = ARSessionBridge(scheduler2, adapter2)
    bridge2.apply_operation(
        StagePayload("open", req, None),
        SessionOperation("open", SESSION, (THINKER_STAGE,)),
    )
    run_bridge_unit(
        bridge2,
        adapter2,
        0,
        unit0_plan(adapter2.tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    scheduler2.tree_cache.records[SESSION.id] = SimpleNamespace(
        kv_allocated_len=40, holds_kv=True
    )
    bridge2.apply_operation(
        StagePayload("ctrl-slots", req, None),
        SessionOperation(
            "control", SESSION, (THINKER_STAGE,), configure_chunk("Speak French.")
        ),
    )
    _, req_data2 = run_bridge_unit(
        bridge2,
        adapter2,
        1,
        later_unit_plan(adapter2.tokenizer, audio_len=4, fill=8.0),
        [LISTEN_ID],
        req,
    )
    assert scheduler2.closed_sessions == []
    assert adapter2.states[SESSION].committed_instructions == "Speak English."
    assert req_data2.instruction_update_rejection is not None
    assert "request-to-token slots" in str(
        req_data2.instruction_update_rejection["reason"]
    )


def test_aborted_prefix_replacement_preserves_rebuilt_history_and_spans_for_next_unit() -> (
    None
):
    scheduler = FakeBridgeScheduler(max_req_len=4096)
    adapter = make_thinker_adapter()
    bridge = ARSessionBridge(scheduler, adapter)
    req = open_request("Speak English.")
    bridge.apply_operation(
        StagePayload("open", req, None),
        SessionOperation("open", SESSION, (THINKER_STAGE,)),
    )

    # Complete unit 0 (2 spans: reference audio + unit 0 audio).
    run_bridge_unit(
        bridge,
        adapter,
        0,
        unit0_plan(adapter.tokenizer, "Speak English.", ref_len=3, audio_len=4),
        [LISTEN_ID],
        req,
    )
    assert len(bridge.sessions[SESSION.id].embedding_spans) == 2

    # Queue an instruction update to French, then start unit 1 and cancel it BEFORE completion.
    bridge.apply_operation(
        StagePayload("ctrl-fr", req, None),
        SessionOperation(
            "control", SESSION, (THINKER_STAGE,), configure_chunk("Speak French.")
        ),
    )
    chunk1 = audio_chunk(1)
    payload1 = StagePayload(
        "req-1", req, later_unit_plan(adapter.tokenizer, audio_len=4, fill=8.0)
    )
    unit1 = bridge.accept(
        payload1, SessionOperation("append", SESSION, (THINKER_STAGE,), chunk1)
    )
    assert bridge.prepare_unit(unit1, payload1) is False
    req_data1 = adapter.build(SESSION, chunk1, payload1)
    bridge.create_session_request(payload1, req_data1)
    assert len(scheduler.closed_sessions) == 1

    # Simulate cancellation / capacity rejection after native session reset.
    bridge.cancel(payload1.request_id)

    # Deferred rebuilt history and both prior embedding spans must still be preserved on the session.
    session = bridge.sessions[SESSION.id]
    assert session.deferred_history_ids is not None
    assert len(session.embedding_spans) == 2
    french_ids = encode_system_prompt(adapter.tokenizer, "Speak French.")
    assert session.deferred_history_ids[: len(french_ids)] == french_ids
    native_session = scheduler.session_controller.get(SESSION.id)
    assert native_session is not None
    assert not native_session.turns

    # Even a second instruction update while deferred history is pending must apply cleanly!
    bridge.apply_operation(
        StagePayload("ctrl-es", req, None),
        SessionOperation(
            "control", SESSION, (THINKER_STAGE,), configure_chunk("Speak Spanish.")
        ),
    )
    unit2, req_data2 = run_bridge_unit(
        bridge,
        adapter,
        2,
        later_unit_plan(adapter.tokenizer, audio_len=4, fill=9.0),
        [LISTEN_ID],
        req,
    )
    spanish_ids = encode_system_prompt(adapter.tokenizer, "Speak Spanish.")
    assert unit2.session_request is not None
    assert (
        list(unit2.session_request.origin_input_ids[: len(spanish_ids)]) == spanish_ids
    )
    # Prior 2 spans (ref + unit 0) plus unit 2's own span = 3 committed spans; deferred_history_ids cleared on complete().
    assert session.deferred_history_ids is None
    assert len(session.embedding_spans) == 3
    assert len(req_data2.session_embedding_spans) == 3
    for span in session.embedding_spans:
        assert list(unit2.session_request.origin_input_ids[span.start : span.end]) == [
            adapter.tokenizer.unk_token_id
        ] * (span.end - span.start)
    assert adapter.states[SESSION].committed_instructions == "Speak Spanish."
