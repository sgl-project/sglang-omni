# SPDX-License-Identifier: Apache-2.0
"""FC duplex sampler and adapter edge-case tests."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.models.minicpm_o.duplex_sampler import (
    build_fc_forbidden_token_index,
    duplex_sample_batch,
    fc_sample_step,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import (
    FC_SPECIAL_TOKENS,
    REQUIRED_SPECIAL_TOKENS,
    SLOT_SPECIAL_TOKENS,
    MiniCPMOSpecialTokenIds,
    resolve_special_token_ids,
)
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL

BAD_TOKEN_IDS = (7, 8)
PLAIN_TOKEN_ID = 42
OTHER_TOKEN_ID = 55
VOCAB_SIZE = 256
TOKEN_ID_START = 60
SESSION = SessionIdentity("fc")


def fc_tokenizer() -> Mock:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=list(BAD_TOKEN_IDS))
    tokens = (
        *REQUIRED_SPECIAL_TOKENS,
        *SLOT_SPECIAL_TOKENS,
        *FC_SPECIAL_TOKENS,
    )
    ids = dict(
        zip(tokens, range(TOKEN_ID_START, TOKEN_ID_START + len(tokens)), strict=True)
    )
    tokenizer.convert_tokens_to_ids.side_effect = lambda token: ids.get(
        token, tokenizer.unk_token_id
    )
    tokenizer.decode.return_value = ""
    return tokenizer


SPECIAL_TOKENS: MiniCPMOSpecialTokenIds = resolve_special_token_ids(
    fc_tokenizer(), bad_token_ids=BAD_TOKEN_IDS
)


def fc_state(**sampling_overrides: object) -> MiniCPMOThinkerSessionState:
    sampling = {
        "duplex_protocol": "fc",
        "greedy": True,
        "repetition_penalty": 1.0,
        **sampling_overrides,
    }
    return MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(**sampling),
        speech_detector=Mock(spec=StatelessVAD),
    )


def logits_for(**values: float) -> torch.Tensor:
    logits = torch.full((VOCAB_SIZE,), -torch.inf)
    for token_id, value in values.items():
        logits[int(token_id)] = value
    return logits


def test_fc_forbidden_mask_blocks_bad_and_slot_tokens_but_keeps_tts_pad_and_chunk_eos() -> (
    None
):
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    ).tolist()

    assert BAD_TOKEN_IDS[0] in forbidden
    assert SPECIAL_TOKENS.ai_spoken_slot_end in forbidden
    assert SPECIAL_TOKENS.ai_spoken_slot_start in forbidden
    assert SPECIAL_TOKENS.tts_pad not in forbidden
    assert SPECIAL_TOKENS.chunk_eos not in forbidden


def test_fc_sample_step_never_draws_a_forbidden_token() -> None:
    state = fc_state()
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    )
    logits = logits_for(
        **{
            str(BAD_TOKEN_IDS[0]): 100.0,
            str(SPECIAL_TOKENS.ai_spoken_slot_end): 90.0,
            str(PLAIN_TOKEN_ID): 0.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS, forbidden_index=forbidden)

    assert token_id == PLAIN_TOKEN_ID
    assert state.fc_step_kind == "fc_spoken_content"


def test_fc_sample_step_applies_turn_eos_length_penalty() -> None:
    state = fc_state(length_penalty=3.0)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.turn_eos): 2.0,
            str(PLAIN_TOKEN_ID): 1.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == PLAIN_TOKEN_ID


def test_fc_sample_step_applies_top_k_and_top_p_on_sampling() -> None:
    state = fc_state(greedy=False, temperature=1.0, top_k=1, top_p=0.1)
    logits = logits_for(
        **{
            str(PLAIN_TOKEN_ID): 5.0,
            str(OTHER_TOKEN_ID): 4.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == PLAIN_TOKEN_ID


def test_fc_sample_step_applies_repetition_penalty_on_sampling() -> None:
    state = fc_state(
        greedy=False,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        repetition_penalty=100.0,
    )
    state.generated_history = [PLAIN_TOKEN_ID]
    logits = logits_for(
        **{
            str(PLAIN_TOKEN_ID): 5.0,
            str(OTHER_TOKEN_ID): 4.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    # The repeated token's logit (5.0 / 100) falls below the other token's 4.0.
    assert token_id == OTHER_TOKEN_ID


def test_fc_non_spoken_budget_zero_closes_without_sampling_content() -> None:
    state = fc_state(non_spoken_budget_while_listening=0)
    state.fc_phase = "non_spoken"
    logits = logits_for(**{str(PLAIN_TOKEN_ID): 100.0})

    first = fc_sample_step(logits, state, SPECIAL_TOKENS)
    second = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert first == SPECIAL_TOKENS.fc.non_spoken_budget_reached
    assert second == SPECIAL_TOKENS.fc.ai_non_spoken_slot_end
    assert state.fc_non_spoken_ids == [
        SPECIAL_TOKENS.fc.non_spoken_budget_reached,
        SPECIAL_TOKENS.fc.ai_non_spoken_slot_end,
    ]
    assert state.fc_non_spoken_count == 0
    assert state.fc_phase == "done"


def adapter_and_request(
    **sampling_overrides: object,
) -> tuple[ThinkerAdapter, OmniRequest, Mock]:
    tokenizer = fc_tokenizer()
    adapter = ThinkerAdapter(
        tokenizer,
        VOCAB_SIZE,
        window=MiniCPMODuplexWindow(sliding_window_mode="off"),
        rotary_embedding=None,
        random_seed=0,
        is_draft_enabled=False,
    )
    request = OmniRequest(
        None,
        params=MiniCPMODuplexSampling(
            **{"duplex_protocol": "fc", "force_listen_count": 0, **sampling_overrides}
        ).model_dump(),
    )
    adapter.open(SESSION, request)
    return adapter, request, tokenizer


def plan_payload(request: OmniRequest) -> StagePayload:
    return StagePayload(
        "unit",
        request,
        {
            "token_ids": [SPECIAL_TOKENS.unit, PLAIN_TOKEN_ID],
            "input_embeds": torch.zeros(0, 4),
            "embedding_spans": [],
            "silence_unit_plan": None,
        },
    )


def test_build_fc_increments_the_seeded_noise_unit_index() -> None:
    adapter, request, _ = adapter_and_request()
    payload = plan_payload(request)

    first = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    second = adapter.build(SESSION, TimedChunk("audio", 1000, 1000, 1, b""), payload)

    assert first.noise_unit_index == 0
    assert second.noise_unit_index == 1
    assert adapter.states[SESSION].built_unit_count == 2


def test_fc_result_only_changes_is_turn_ended_when_the_unit_says_so() -> None:
    adapter, request, _ = adapter_and_request()
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    data = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    data.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    data.output_ids = [SPECIAL_TOKENS.listen]
    data.generated_unit_ids = []

    state.is_turn_ended = True
    state.fc_spoken_ids = [SPECIAL_TOKENS.listen]
    state.fc_turn_eos = False
    adapter.result(SESSION, data)
    assert state.is_turn_ended is True

    state.fc_spoken_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    state.fc_is_speaking = True
    data.generated_unit_ids = [PLAIN_TOKEN_ID]
    data.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    adapter.result(SESSION, data)
    assert state.is_turn_ended is False

    state.fc_spoken_ids = [
        SPECIAL_TOKENS.speak,
        PLAIN_TOKEN_ID,
        SPECIAL_TOKENS.turn_eos,
    ]
    state.fc_turn_eos = True
    data.generated_unit_ids = [PLAIN_TOKEN_ID]
    data.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID, SPECIAL_TOKENS.turn_eos]
    adapter.result(SESSION, data)
    assert state.is_turn_ended is True


@pytest.mark.parametrize(
    ("spoken_ids", "fc_turn_eos", "expected_is_listen"),
    [
        ([SPECIAL_TOKENS.listen], False, True),
        ([SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID], False, False),
        ([SPECIAL_TOKENS.tts_pad], False, False),
        ([SPECIAL_TOKENS.turn_eos], True, None),
        ([SPECIAL_TOKENS.speak, SPECIAL_TOKENS.turn_eos], True, None),
        ([SPECIAL_TOKENS.chunk_eos], False, None),
    ],
    ids=[
        "listen",
        "speak",
        "tts-pad-content",
        "empty-turn-end",
        "speak-then-empty-turn-end",
        "empty-chunk-end",
    ],
)
def test_fc_result_reports_listen_only_for_a_listen_or_speak_decision(
    spoken_ids: list[int], fc_turn_eos: bool, expected_is_listen: bool | None
) -> None:
    """An FC unit that ends the turn or chunk without spoken content chose neither, so its decision event has no is_listen."""
    adapter, request, _ = adapter_and_request()
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    data = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    data.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    state.fc_spoken_ids = spoken_ids
    state.fc_turn_eos = fc_turn_eos
    data.output_ids = spoken_ids
    data.generated_unit_ids = [PLAIN_TOKEN_ID] if PLAIN_TOKEN_ID in spoken_ids else []

    adapter.result(SESSION, data)

    assert payload.data["is_listen"] is expected_is_listen
    assert payload.data["end_of_turn"] is fc_turn_eos


def test_fc_result_reports_an_interrupted_unit_as_the_turn_end() -> None:
    adapter, request, _ = adapter_and_request()
    payload = plan_payload(request)
    adapter.control(
        SESSION,
        TimedChunk(CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL),
    )
    data = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    state = adapter.states[SESSION]
    state.fc_spoken_ids = [SPECIAL_TOKENS.listen]
    state.fc_turn_eos = False
    data.output_ids = [SPECIAL_TOKENS.listen]

    adapter.result(SESSION, data)

    assert data.is_interrupted is True
    assert payload.data["is_interrupted"] is True
    assert payload.data["end_of_turn"] is True
    assert state.is_turn_ended is True


def binary_fc_state(**sampling_overrides: object) -> MiniCPMOThinkerSessionState:
    return fc_state(
        **{
            "listen_speak_decision_mode": "binary",
            "speak_threshold": 0.3,
            **sampling_overrides,
        }
    )


def test_fc_binary_decision_compares_the_pair_probability_with_the_threshold() -> None:
    """Equal logits are p_speak == 0.5 and the comparison is strict, as in the reference."""
    above = binary_fc_state(speak_threshold=0.49)
    below = binary_fc_state(speak_threshold=0.5)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 0.0,
        }
    )

    speak = fc_sample_step(logits, above, SPECIAL_TOKENS)
    listen = fc_sample_step(logits, below, SPECIAL_TOKENS)

    assert speak == SPECIAL_TOKENS.speak
    assert above.fc_is_speaking is True
    assert above.fc_step_kind == "fc_spoken_speak"
    assert listen == SPECIAL_TOKENS.listen
    assert below.fc_is_speaking is False
    assert below.fc_step_kind == "fc_spoken_listen"
    assert above.speak_probability == pytest.approx(0.5)
    assert below.speak_probability == pytest.approx(0.5)


def test_fc_binary_decision_renormalises_over_the_pair_only() -> None:
    state = binary_fc_state(speak_threshold=0.3)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 1.0,
            str(PLAIN_TOKEN_ID): 1000.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == SPECIAL_TOKENS.speak
    assert state.speak_probability == pytest.approx(
        math.exp(1.0) / (1.0 + math.exp(1.0))
    )


def test_fc_binary_decision_locks_speak_mid_turn() -> None:
    """A turn already open cannot listen, whatever the pair probability says."""
    state = binary_fc_state(speak_threshold=0.99)
    state.is_turn_ended = False
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 10.0,
            str(SPECIAL_TOKENS.speak): -10.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == SPECIAL_TOKENS.speak
    assert state.fc_step_kind == "fc_spoken_speak"
    assert state.speak_probability == pytest.approx(1.0 / (math.exp(20.0) + 1.0))


def test_fc_binary_forced_listen_wins_over_a_high_speak_probability() -> None:
    state = binary_fc_state(speak_threshold=0.3)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS, listen_forced=True)

    assert token_id == SPECIAL_TOKENS.listen
    assert state.fc_step_kind == "fc_spoken_listen"
    assert state.speak_probability == pytest.approx(
        math.exp(10.0) / (1.0 + math.exp(10.0))
    )


def test_fc_binary_forced_listen_keeps_locked_speak_when_turn_is_open() -> None:
    state = binary_fc_state(speak_threshold=0.99)
    state.is_turn_ended = False
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 10.0,
            str(SPECIAL_TOKENS.speak): -10.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS, listen_forced=True)

    assert token_id == SPECIAL_TOKENS.speak
    assert state.fc_step_kind == "fc_spoken_speak"


def test_fc_legacy_mode_draws_the_spoken_token_directly() -> None:
    """Without binary mode the spoken slot keeps the direct vocabulary draw."""
    state = fc_state(speak_threshold=0.3)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert state.sampling.listen_speak_decision_mode == "legacy"
    assert token_id == SPECIAL_TOKENS.speak
    assert state.fc_step_kind == "fc_spoken_speak"
    assert state.speak_probability == pytest.approx(
        math.exp(10.0) / (1.0 + math.exp(10.0))
    )


def test_fc_legacy_mode_keeps_a_third_token_reachable() -> None:
    state = fc_state(speak_threshold=0.99)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 1.0,
            str(PLAIN_TOKEN_ID): 5.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == PLAIN_TOKEN_ID
    assert state.fc_step_kind == "fc_spoken_content"


def test_fc_binary_decision_reports_speak_with_is_listen_false_in_unit_decision() -> (
    None
):
    adapter, request, _ = adapter_and_request(
        listen_speak_decision_mode="binary", speak_threshold=0.3
    )
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    data = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    data.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    speak_logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): math.log(
                0.3486451506614685 / 0.6513548493385315
            ),
        }
    )
    content_logits = logits_for(**{str(PLAIN_TOKEN_ID): 10.0})

    assert fc_sample_step(speak_logits, state, SPECIAL_TOKENS) == SPECIAL_TOKENS.speak
    assert fc_sample_step(content_logits, state, SPECIAL_TOKENS) == PLAIN_TOKEN_ID
    data.generated_unit_ids = [PLAIN_TOKEN_ID]
    data.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]

    adapter.result(SESSION, data)

    assert payload.data["is_listen"] is False
    assert payload.data["speak_probability"] == pytest.approx(0.3486451506614685)
    assert payload.data["end_of_turn"] is False
    assert state.is_turn_ended is False


def test_fc_binary_next_unit_locks_speak_after_a_speaking_unit() -> None:
    adapter, request, _ = adapter_and_request(
        listen_speak_decision_mode="binary", speak_threshold=0.3
    )
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    first = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    first.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    speak_logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    )
    content_logits = logits_for(**{str(PLAIN_TOKEN_ID): 10.0})
    assert fc_sample_step(speak_logits, state, SPECIAL_TOKENS) == SPECIAL_TOKENS.speak
    assert fc_sample_step(content_logits, state, SPECIAL_TOKENS) == PLAIN_TOKEN_ID
    first.generated_unit_ids = [PLAIN_TOKEN_ID]
    first.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    adapter.result(SESSION, first)
    assert state.is_turn_ended is False

    second = adapter.build(
        SESSION, TimedChunk("audio", 1000, 1000, 1, b""), plan_payload(request)
    )
    listen_logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 10.0,
            str(SPECIAL_TOKENS.speak): -10.0,
        }
    )

    assert fc_sample_step(listen_logits, state, SPECIAL_TOKENS) == SPECIAL_TOKENS.speak
    assert second.unit_index == 1


def test_fc_binary_decision_returns_to_the_threshold_after_turn_end() -> None:
    adapter, request, _ = adapter_and_request(
        listen_speak_decision_mode="binary", speak_threshold=0.3
    )
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    first = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    first.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    speak_logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    )
    assert fc_sample_step(speak_logits, state, SPECIAL_TOKENS) == SPECIAL_TOKENS.speak
    turn_eos_logits = logits_for(**{str(SPECIAL_TOKENS.turn_eos): 10.0})
    assert (
        fc_sample_step(turn_eos_logits, state, SPECIAL_TOKENS)
        == SPECIAL_TOKENS.turn_eos
    )
    assert state.fc_turn_eos is True
    first.generated_unit_ids = []
    first.output_ids = [SPECIAL_TOKENS.speak, SPECIAL_TOKENS.turn_eos]
    adapter.result(SESSION, first)
    assert state.is_turn_ended is True
    assert payload.data["end_of_turn"] is True

    adapter.build(
        SESSION, TimedChunk("audio", 1000, 1000, 1, b""), plan_payload(request)
    )
    listen_logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 10.0,
            str(SPECIAL_TOKENS.speak): -10.0,
        }
    )

    assert fc_sample_step(listen_logits, state, SPECIAL_TOKENS) == SPECIAL_TOKENS.listen


def test_fc_force_listen_count_marks_the_first_unit_and_sampler_forces_listen() -> None:
    adapter, request, _ = adapter_and_request(
        listen_speak_decision_mode="binary",
        speak_threshold=0.3,
        force_listen_count=1,
    )
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    first = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    )

    assert first.is_listen_forced is True
    assert (
        fc_sample_step(
            logits, state, SPECIAL_TOKENS, listen_forced=first.is_listen_forced
        )
        == SPECIAL_TOKENS.listen
    )
    state.force_listen_counter += 1
    second = adapter.build(
        SESSION, TimedChunk("audio", 1000, 1000, 1, b""), plan_payload(request)
    )
    assert second.is_listen_forced is False


def test_fc_batch_passes_the_forced_listen_flag_to_the_fc_sampler() -> None:
    state = binary_fc_state(speak_threshold=0.3)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.listen): 0.0,
            str(SPECIAL_TOKENS.speak): 10.0,
        }
    ).unsqueeze(0)
    fc_forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    )

    token_ids = duplex_sample_batch(
        logits,
        [state],
        special_tokens=SPECIAL_TOKENS,
        forbidden_token_index=fc_forbidden,
        generation_steps=[0],
        listen_forced_flags=[True],
        unit_indices=[0],
        fc_forbidden_index=fc_forbidden,
    )

    assert token_ids == [SPECIAL_TOKENS.listen]


FC_TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
                "options": {"type": "object"},
            },
        },
    },
    {"type": "function", "name": "freeform", "parameters": {"type": "object"}},
]

TEXT_TOKEN_IDS = (200, 201, 202, 203, 204)


def parse_fc_tokens(
    adapter: ThinkerAdapter,
    tokenizer: Mock,
    tokens: list[int],
    texts: dict[int, str],
) -> list[dict]:
    tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=False: "".join(
        texts.get(token_id, "") for token_id in token_ids
    )
    state = adapter.states[SESSION]
    state.fc_non_spoken_ids = tokens
    return adapter.parse_fc_tool_calls(SESSION, state)


def test_fc_parse_minicpm4_xml_coerces_params_with_the_tool_schema() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        '<function name="get_weather">'
        '<param name="city">Paris</param>'
        '<param name="days">3</param>'
        '<param name="metric">true</param>'
        '<param name="options">{"units": "celsius"}</param>'
        "</function>"
    )
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert calls == [
        {
            "call_id": "fc-fc-call-0",
            "name": "get_weather",
            "arguments": {
                "city": "Paris",
                "days": 3,
                "metric": True,
                "options": {"units": "celsius"},
            },
        }
    ]


def test_fc_parse_minicpm4_xml_handles_cdata_entities_and_newlines() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        '<function name="get_weather">'
        '<param name="city"><![CDATA[San <Francisco>]]></param>'
        '<param name="options">line1 &amp; line2&#10;line3</param>'
        "</function>"
    )
    block_id = TEXT_TOKEN_IDS[0]
    multiline = '<function name="get_weather"><param name="city">\nline1\nline2\n</param></function>'
    multiline_id = TEXT_TOKEN_IDS[1]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [
            SPECIAL_TOKENS.fc.tool_call_start,
            block_id,
            SPECIAL_TOKENS.fc.tool_call_end,
            SPECIAL_TOKENS.fc.tool_call_start,
            multiline_id,
            SPECIAL_TOKENS.fc.tool_call_end,
        ],
        {block_id: block, multiline_id: multiline},
    )

    assert [call["arguments"]["city"] for call in calls] == [
        "San <Francisco>",
        "line1\nline2",
    ]
    # The schema-less field keeps escaped text as a string; the object field falls back to the raw string when it is not JSON.
    assert calls[0]["arguments"]["options"] == "line1 & line2\nline3"
    assert [call["call_id"] for call in calls] == [
        "fc-fc-call-0",
        "fc-fc-call-1",
    ]


def test_fc_parse_minicpm4_xml_coerces_json_values_without_a_schema() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        '<function name="freeform">'
        '<param name="object">{"a": [1, 2]}</param>'
        '<param name="array">[1, 2]</param>'
        '<param name="flag">true</param>'
        '<param name="text">hello</param>'
        "</function>"
    )
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert calls[0]["arguments"] == {
        "object": {"a": [1, 2]},
        "array": [1, 2],
        "flag": True,
        "text": "hello",
    }


def test_fc_parse_handles_textual_tool_call_wrapper_and_multiple_functions() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        "<tool_call>"
        '<function name="get_weather"><param name="city">Paris</param></function>'
        '<function name="freeform"><param name="text">hi</param></function>'
        "</tool_call>"
    )
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert [call["name"] for call in calls] == ["get_weather", "freeform"]
    assert [call["arguments"] for call in calls] == [
        {"city": "Paris"},
        {"text": "hi"},
    ]
    assert [call["call_id"] for call in calls] == [
        "fc-fc-call-0",
        "fc-fc-call-1",
    ]


def test_fc_parse_keeps_a_tool_call_across_units() -> None:
    adapter, _, tokenizer = adapter_and_request()
    state = adapter.states[SESSION]
    state.fc_tools = FC_TOOLS
    first_id, second_id = TEXT_TOKEN_IDS[:2]
    state.fc_non_spoken_ids = [SPECIAL_TOKENS.fc.tool_call_start, first_id]
    tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=False: "".join(
        {
            first_id: '<function name="get_weather"><param name="city">',
            second_id: "Paris</param></function>",
        }.get(token_id, "")
        for token_id in token_ids
    )

    assert adapter.parse_fc_tool_calls(SESSION, state) == []
    assert state.fc_in_tool_call is True

    state.fc_non_spoken_ids = [second_id, SPECIAL_TOKENS.fc.tool_call_end]
    calls = adapter.parse_fc_tool_calls(SESSION, state)

    assert state.fc_in_tool_call is False
    assert calls == [
        {
            "call_id": "fc-fc-call-0",
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        }
    ]


def test_fc_parse_emits_adjacent_tool_calls_with_distinct_ids() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    first_id, second_id = TEXT_TOKEN_IDS[:2]
    blocks = {
        first_id: '<function name="get_weather"><param name="city">Paris</param></function>',
        second_id: '<function name="freeform"><param name="text">hi</param></function>',
    }

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [
            SPECIAL_TOKENS.fc.tool_call_start,
            first_id,
            SPECIAL_TOKENS.fc.tool_call_end,
            SPECIAL_TOKENS.fc.tool_call_start,
            second_id,
            SPECIAL_TOKENS.fc.tool_call_end,
        ],
        blocks,
    )

    assert calls == [
        {
            "call_id": "fc-fc-call-0",
            "name": "get_weather",
            "arguments": {"city": "Paris"},
        },
        {
            "call_id": "fc-fc-call-1",
            "name": "freeform",
            "arguments": {"text": "hi"},
        },
    ]


@pytest.mark.parametrize(
    "block",
    [
        '<function name="get_weather"><param name="city">Paris</function>',
        '<function name="get_weather"><param name="city">Paris',
        '<function name="get_weather"><param name="city">a & b</param></function>',
        '<function><param name="city">Paris</param></function>',
        "",
    ],
    ids=[
        "missing-param-close",
        "missing-function-close",
        "bare-ampersand",
        "missing-name-attribute",
        "empty",
    ],
)
def test_fc_parse_skips_malformed_minicpm4_xml(block: str) -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert calls == []


def test_fc_parse_keeps_legacy_qwen_tool_call_format() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        "<function=get_weather>"
        "<parameter=city>\nParis\n</parameter>"
        "<parameter=days>\n3\n</parameter>"
        "<parameter=metric>\ntrue\n</parameter>"
        "</function>"
    )
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert calls == [
        {
            "call_id": "fc-fc-call-0",
            "name": "get_weather",
            "arguments": {"city": "Paris", "days": 3, "metric": True},
        }
    ]


def test_fc_parse_legacy_multiple_functions_get_their_own_parameters() -> None:
    adapter, _, tokenizer = adapter_and_request()
    adapter.states[SESSION].fc_tools = FC_TOOLS
    block = (
        "<function=get_weather><parameter=city>Paris</parameter></function>"
        "<function=freeform><parameter=text>hi</parameter></function>"
    )
    body_id = TEXT_TOKEN_IDS[0]

    calls = parse_fc_tokens(
        adapter,
        tokenizer,
        [SPECIAL_TOKENS.fc.tool_call_start, body_id, SPECIAL_TOKENS.fc.tool_call_end],
        {body_id: block},
    )

    assert [(call["name"], call["arguments"]) for call in calls] == [
        ("get_weather", {"city": "Paris"}),
        ("freeform", {"text": "hi"}),
    ]
