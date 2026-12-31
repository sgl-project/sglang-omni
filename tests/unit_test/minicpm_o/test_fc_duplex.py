# SPDX-License-Identifier: Apache-2.0
"""FC duplex sampler and adapter edge-case tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    UNIT_SAMPLES,
    MiniCPMOPerceptionState,
)
from sglang_omni.models.minicpm_o.duplex_sampler import (
    build_fc_forbidden_token_index,
    fc_sample_step,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import (
    BargeInDetector,
    ThinkerAdapter,
)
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
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SESSION_CONTROL, TRUNCATE

BAD_TOKEN_IDS = (7, 8)
PLAIN_TOKEN_ID = 42
OTHER_TOKEN_ID = 55
VOCAB_SIZE = 256
TOKEN_ID_START = 60
SESSION = SessionIdentity("fc")
SILENT_UNIT_PCM = bytes(UNIT_SAMPLES * 2)
VOICE_UNIT_PCM = b"\x00\x40" * UNIT_SAMPLES


class VoiceFrameModel:
    """Deterministic speech model for the VAD: non-silent PCM counts as speech."""

    def predict(self, frame: np.ndarray, sample_rate: int) -> float:
        return 0.9 if float(np.abs(frame).max()) > 0.01 else 0.0

    def reset(self) -> None:
        pass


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


def test_fc_spoken_forbidden_mask_blocks_fc_protocol_marks_and_keeps_control_tokens() -> (
    None
):
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu"), spoken_content=True
    ).tolist()

    assert BAD_TOKEN_IDS[0] in forbidden
    assert SPECIAL_TOKENS.ai_spoken_slot_start in forbidden
    assert SPECIAL_TOKENS.fc is not None
    assert SPECIAL_TOKENS.fc.input_event_slot_start in forbidden
    assert SPECIAL_TOKENS.fc.input_event_slot_end in forbidden
    assert SPECIAL_TOKENS.fc.no_action in forbidden
    assert SPECIAL_TOKENS.fc.tool_call_start in forbidden
    assert SPECIAL_TOKENS.fc.ai_non_spoken_slot_start in forbidden
    assert SPECIAL_TOKENS.fc.ai_non_spoken_slot_end in forbidden
    assert SPECIAL_TOKENS.tts_pad not in forbidden
    assert SPECIAL_TOKENS.chunk_eos not in forbidden
    assert SPECIAL_TOKENS.listen not in forbidden
    assert SPECIAL_TOKENS.speak not in forbidden
    assert SPECIAL_TOKENS.turn_eos not in forbidden
    assert PLAIN_TOKEN_ID not in forbidden


def test_fc_non_spoken_forbidden_mask_keeps_fc_protocol_marks_reachable() -> None:
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    ).tolist()

    assert SPECIAL_TOKENS.fc is not None
    assert SPECIAL_TOKENS.fc.no_action not in forbidden
    assert SPECIAL_TOKENS.fc.non_spoken_eos not in forbidden
    assert SPECIAL_TOKENS.fc.ai_non_spoken_slot_end not in forbidden
    assert SPECIAL_TOKENS.fc.tool_call_start not in forbidden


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


def test_fc_sample_step_spoken_content_never_draws_fc_protocol_marks() -> None:
    state = fc_state()
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    )
    spoken_forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu"), spoken_content=True
    )
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.fc.input_event_slot_start): 100.0,
            str(SPECIAL_TOKENS.fc.no_action): 90.0,
            str(SPECIAL_TOKENS.fc.tool_call_start): 80.0,
            str(PLAIN_TOKEN_ID): 0.0,
        }
    )

    token_id = fc_sample_step(
        logits,
        state,
        SPECIAL_TOKENS,
        forbidden_index=forbidden,
        spoken_forbidden_index=spoken_forbidden,
    )

    assert token_id == PLAIN_TOKEN_ID
    assert state.fc_step_kind == "fc_spoken_content"


def test_fc_sample_step_non_spoken_still_draws_fc_protocol_marks() -> None:
    state = fc_state()
    state.fc_phase = "non_spoken"
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    )
    logits = logits_for(**{str(SPECIAL_TOKENS.fc.no_action): 10.0})

    token_id = fc_sample_step(
        logits,
        state,
        SPECIAL_TOKENS,
        forbidden_index=forbidden,
        spoken_forbidden_index=build_fc_forbidden_token_index(
            SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu"), spoken_content=True
        ),
    )

    assert token_id == SPECIAL_TOKENS.fc.no_action
    assert state.fc_step_kind == "fc_non_spoken_term"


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


def test_fc_revised_tts_pad_closes_the_spoken_slot_at_the_budget() -> None:
    state = fc_state(
        max_new_tokens_per_unit=3,
        tts_pad_protocol="revised",
        force_listen_count=0,
    )
    logits = logits_for(**{str(SPECIAL_TOKENS.tts_pad): 10.0})
    emitted: list[int] = []
    for _ in range(8):
        emitted.append(fc_sample_step(logits, state, SPECIAL_TOKENS))
        if SPECIAL_TOKENS.chunk_eos in emitted:
            break
    assert state.fc_spoken_count == 3
    assert SPECIAL_TOKENS.chunk_eos in emitted
    assert SPECIAL_TOKENS.ai_spoken_slot_end in state.fc_close_queue or (
        state.fc_phase == "non_spoken"
    )


def test_fc_interrupt_holds_listen_through_silence_until_the_user_speaks() -> None:
    """After a client interrupt, silent units keep listening until the user's voice arrives; the model cannot reopen speech on its own."""
    adapter, request, _ = adapter_and_request(
        listen_speak_decision_mode="binary",
        speak_threshold=0.3,
    )
    state = adapter.states[SESSION]
    state.speech_detector = StatelessVAD(model=VoiceFrameModel())
    state.is_turn_ended = False
    state.fc_in_tool_call = True
    state.fc_tool_call_buf = [PLAIN_TOKEN_ID]
    state.fc_non_spoken_closer = SPECIAL_TOKENS.fc.tool_call_end
    state.fc_non_spoken_has_payload = True
    adapter.control(
        SESSION,
        TimedChunk(CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL),
    )
    assert state.is_turn_ended is True
    assert state.is_listen_held is True
    assert state.fc_in_tool_call is False
    assert state.fc_tool_call_buf == []
    assert state.fc_non_spoken_closer is None
    assert not state.fc_non_spoken_has_payload

    speak_logits = logits_for(
        **{str(SPECIAL_TOKENS.speak): 1.0, str(SPECIAL_TOKENS.listen): 0.0}
    )
    units = []
    holds = []
    for input_seq, pcm in enumerate(
        [SILENT_UNIT_PCM, SILENT_UNIT_PCM, VOICE_UNIT_PCM, SILENT_UNIT_PCM]
    ):
        unit = adapter.build(
            SESSION,
            TimedChunk("audio", input_seq * 1000, 1000, input_seq, pcm),
            plan_payload(request),
        )
        token = fc_sample_step(
            speak_logits,
            state,
            SPECIAL_TOKENS,
            listen_forced=unit.is_listen_forced,
        )
        unit.output_ids = [token]
        unit.generated_unit_ids = []
        result = adapter.result(SESSION, unit)
        units.append((unit, token, result))
        holds.append(state.is_listen_held)

    assert [unit.is_listen_forced for unit, _, _ in units] == [
        True,
        True,
        False,
        False,
    ]
    assert holds == [True, True, False, False]
    assert [token for _, token, _ in units] == [
        SPECIAL_TOKENS.listen,
        SPECIAL_TOKENS.listen,
        SPECIAL_TOKENS.speak,
        SPECIAL_TOKENS.speak,
    ]
    assert [result.data["hears_user"] for _, _, result in units] == [
        False,
        False,
        True,
        False,
    ]
    assert [result.data["end_of_turn"] for _, _, result in units] == [
        True,
        False,
        False,
        False,
    ]
    assert state.is_turn_ended is False


def test_fc_truncate_cuts_the_reply_and_refills_the_next_unit() -> None:
    adapter, request, _ = adapter_and_request()
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    unit0 = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    unit0.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit] * 10)
    unit0.unit_index = 0
    unit0.generated_unit_ids = [PLAIN_TOKEN_ID]
    unit0.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    state.fc_spoken_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    adapter.result(SESSION, unit0)

    unit1 = adapter.build(
        SESSION, TimedChunk("audio", 1000, 1000, 1, b""), plan_payload(request)
    )
    unit1.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit] * 20)
    unit1.unit_index = 1
    unit1.generated_unit_ids = [OTHER_TOKEN_ID]
    unit1.output_ids = [SPECIAL_TOKENS.speak, OTHER_TOKEN_ID]
    state.fc_spoken_ids = [SPECIAL_TOKENS.speak, OTHER_TOKEN_ID]
    state.fc_turn_eos = True
    adapter.result(SESSION, unit1)
    assert state.is_latest_reply_ended is True
    assert [unit.is_spoken for unit in state.reply_units] == [True, True]

    adapter.control(
        SESSION,
        TimedChunk(
            CONTROL,
            0,
            0,
            0,
            {"type": TRUNCATE, "keep_through_unit": 0},
            format=SESSION_CONTROL,
        ),
    )

    assert state.kept_token_count == 20
    assert state.reply_units[1].is_spoken is False
    assert state.refill_token_ids
    assert SPECIAL_TOKENS.listen in state.refill_token_ids
    next_unit = adapter.build(
        SESSION, TimedChunk("audio", 2000, 1000, 2, b""), plan_payload(request)
    )
    assert state.refill_token_ids == []
    assert any(
        int(token_id) == SPECIAL_TOKENS.listen for token_id in next_unit.input_ids
    )


def test_fc_aborted_tool_call_does_not_leak_into_the_next_unit() -> None:
    adapter, _, tokenizer = adapter_and_request()
    state = adapter.states[SESSION]
    state.fc_tools = FC_TOOLS
    aborted_id, real_id = TEXT_TOKEN_IDS[:2]
    tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=False: "".join(
        {
            aborted_id: '<function name="get_weather"><param name="city">Rome</param></function>',
            real_id: '<function name="get_weather"><param name="city">Paris</param></function>',
        }.get(token_id, "")
        for token_id in token_ids
    )
    state.fc_non_spoken_ids = [
        SPECIAL_TOKENS.fc.tool_call_start,
        aborted_id,
        SPECIAL_TOKENS.fc.non_spoken_abort,
    ]
    assert adapter.parse_fc_tool_calls(SESSION, state) == []
    assert state.fc_in_tool_call is False

    state.fc_non_spoken_ids = [
        SPECIAL_TOKENS.fc.tool_call_start,
        real_id,
        SPECIAL_TOKENS.fc.tool_call_end,
    ]
    calls = adapter.parse_fc_tool_calls(SESSION, state)
    assert [call["arguments"] for call in calls] == [{"city": "Paris"}]


def test_fc_tool_call_survives_non_spoken_budget_reached_across_units() -> None:
    adapter, _, tokenizer = adapter_and_request()
    state = adapter.states[SESSION]
    state.fc_tools = FC_TOOLS
    first_id, second_id = TEXT_TOKEN_IDS[:2]
    tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=False: "".join(
        {
            first_id: '<function name="get_weather"><param name="city">',
            second_id: "Paris</param></function>",
        }.get(token_id, "")
        for token_id in token_ids
    )
    state.fc_non_spoken_ids = [
        SPECIAL_TOKENS.fc.tool_call_start,
        first_id,
        SPECIAL_TOKENS.fc.non_spoken_budget_reached,
    ]
    assert adapter.parse_fc_tool_calls(SESSION, state) == []
    assert state.fc_in_tool_call is True
    assert state.fc_tool_call_buf == [first_id]

    state.fc_non_spoken_ids = [
        second_id,
        SPECIAL_TOKENS.fc.tool_call_end,
    ]
    calls = adapter.parse_fc_tool_calls(SESSION, state)
    assert [call["arguments"] for call in calls] == [{"city": "Paris"}]
    assert state.fc_in_tool_call is False


def test_barge_in_detector_requires_sustained_speech_and_resets_on_silence() -> None:
    frame = b"\x00\x40" * 512
    detector = BargeInDetector(model=VoiceFrameModel(), min_frames=4)
    assert detector.hears_user(frame * 3, 0) is False
    assert detector.speech_frames == 3
    assert detector.hears_user(bytes(512 * 2), 512 * 3) is False
    assert detector.speech_frames == 0
    assert detector.hears_user(frame * 4, 0) is True
    detector.reset()
    assert detector.speech_frames == 0


def test_fc_non_spoken_constrains_wrappers_before_sampling() -> None:
    state = fc_state(non_spoken_budget_while_listening=16)
    state.fc_phase = "non_spoken"
    fc = SPECIAL_TOKENS.fc
    for illegal, expected in (
        (PLAIN_TOKEN_ID, fc.think_start),
        (fc.tool_call_start, PLAIN_TOKEN_ID),
        (fc.tool_call_end, fc.think_end),
        (fc.no_action, fc.tool_call_start),
        (fc.tool_call_end, PLAIN_TOKEN_ID),
        (fc.no_action, fc.tool_call_end),
        (PLAIN_TOKEN_ID, fc.non_spoken_eos),
    ):
        logits = logits_for(**{str(illegal): 10.0, str(expected): 9.0})
        assert fc_sample_step(logits, state, SPECIAL_TOKENS) == expected
    assert fc_sample_step(logits, state, SPECIAL_TOKENS) == fc.ai_non_spoken_slot_end
    assert state.generated_history == state.fc_non_spoken_ids[:-1]


def test_fc_non_spoken_budget_preserves_payload_and_owed_delimiter() -> None:
    state = fc_state(non_spoken_budget_while_listening=1)
    fc = SPECIAL_TOKENS.fc
    for illegal, expected in (
        (PLAIN_TOKEN_ID, fc.tool_call_start),
        (fc.tool_call_end, PLAIN_TOKEN_ID),
        (fc.no_action, fc.tool_call_end),
        (fc.no_action, fc.non_spoken_eos),
    ):
        state.fc_phase = "non_spoken"
        state.fc_non_spoken_count = 0
        logits = logits_for(**{str(illegal): 10.0, str(expected): 9.0})
        assert fc_sample_step(logits, state, SPECIAL_TOKENS) == expected
        if expected != fc.non_spoken_eos:
            assert (
                fc_sample_step(logits, state, SPECIAL_TOKENS)
                == fc.non_spoken_budget_reached
            )
        assert (
            fc_sample_step(logits, state, SPECIAL_TOKENS) == fc.ai_non_spoken_slot_end
        )


def test_fc_text_only_system_prompt_preserves_tool_block_boundary() -> None:
    tokenizer = fc_tokenizer()
    tokenizer.encode.side_effect = lambda text, **kwargs: [len(text)]
    block = "<tools>\n[]\n</tools>\n"
    state = MiniCPMOPerceptionState.open(
        tokenizer=tokenizer,
        processor=Mock(),
        audio_encoder=Mock(),
        image_encoder=Mock(),
        prompt="agent",
        max_slice_nums=1,
        stack_frames=1,
        mel_filter_bank=Mock(),
        reference_embeds=None,
        post_audio_prompt="tools:\n" + block + "\nnotes",
        fc_mode=True,
    )
    assert state.prefix_schema == [("token", 6)]
    assert state.prefix_token_ids == [
        len("<|im_start|>system\n"),
        len("agent"),
        len("tools:\n"),
        len(block),
        len("\nnotes"),
        len("<|im_end|>"),
    ]


def test_fc_sampled_tool_requires_payload_before_its_closer() -> None:
    state = fc_state(greedy=False, temperature=1.0, top_k=1)
    state.fc_phase = "non_spoken"
    fc = SPECIAL_TOKENS.fc
    logits = logits_for(**{str(PLAIN_TOKEN_ID): 5.0, str(fc.tool_call_start): 1.0})
    assert fc_sample_step(logits, state, SPECIAL_TOKENS) == fc.tool_call_start
    logits = logits_for(**{str(fc.tool_call_end): 5.0, str(PLAIN_TOKEN_ID): 1.0})
    assert fc_sample_step(logits, state, SPECIAL_TOKENS) == PLAIN_TOKEN_ID
    assert fc_sample_step(logits, state, SPECIAL_TOKENS) == fc.tool_call_end


def test_fc_strict_spoken_decision_and_text_have_distinct_choices() -> None:
    state = fc_state(strict_unit=True)
    t = SPECIAL_TOKENS
    logits = logits_for(**{str(PLAIN_TOKEN_ID): 9, str(t.speak): 5, str(t.listen): 1})
    assert fc_sample_step(logits, state, t) == t.speak
    logits = logits_for(
        **{
            str(t.listen): 10,
            str(t.speak): 9,
            str(t.tts_pad): 8,
            str(t.chunk_eos): 7,
            str(PLAIN_TOKEN_ID): 5,
            str(t.turn_eos): 1,
        }
    )
    assert fc_sample_step(logits, state, t) == PLAIN_TOKEN_ID
    assert fc_sample_step(logits, state, t) == t.chunk_eos
    assert fc_sample_step(logits, state, t) == t.ai_spoken_slot_end
    assert fc_sample_step(logits, state, t) == t.fc.ai_non_spoken_slot_start


def test_fc_revised_pad_ends_continuing_speech_before_tool_call() -> None:
    state = fc_state(strict_unit=True, listen_speak_decision_mode="binary")
    state.is_turn_ended = False
    t = SPECIAL_TOKENS
    logits = logits_for(
        **{
            str(t.listen): 10,
            str(t.speak): 1,
            str(t.tts_pad): 11,
            str(PLAIN_TOKEN_ID): 8,
            str(t.fc.tool_call_start): 4,
        }
    )
    for token in (
        t.speak,
        t.tts_pad,
        t.chunk_eos,
        t.ai_spoken_slot_end,
        t.fc.ai_non_spoken_slot_start,
        t.fc.tool_call_start,
    ):
        assert fc_sample_step(logits, state, t) == token
    assert state.fc_spoken_count == 2
    assert state.fc_non_spoken_count == 1


def test_fc_legacy_binary_continuation_can_choose_pad() -> None:
    state = fc_state(
        strict_unit=True, listen_speak_decision_mode="binary", tts_pad_protocol="legacy"
    )
    state.is_turn_ended = False
    t = SPECIAL_TOKENS
    logits = logits_for(**{str(t.speak): 1, str(t.listen): 9, str(t.tts_pad): 2})
    assert fc_sample_step(logits, state, t) == t.tts_pad
    assert fc_sample_step(logits, state, t) == t.ai_spoken_slot_end
    assert fc_sample_step(logits, state, t) == t.fc.ai_non_spoken_slot_start


def test_fc_turn_end_uses_its_own_hidden_row_without_becoming_text() -> None:
    from sglang_omni.models.minicpm_o.native_thinker_model_runner import (
        MiniCPMOThinkerModelRunner,
    )

    runner = Mock()
    runner.resolve_special_tokens.return_value = SPECIAL_TOKENS
    state = fc_state(strict_unit=True, listen_speak_decision_mode="binary")
    data = SimpleNamespace(
        thinker_state=state,
        is_draft=False,
        draft_token_ids=[],
        accepted_draft_count=0,
        pending_unit_token=None,
        talker_conditions=[],
        generated_unit_ids=[],
    )
    batch = SimpleNamespace(requests=[SimpleNamespace(request_id="fc", data=data)])
    t = SPECIAL_TOKENS
    for row, token in enumerate(
        (t.speak, PLAIN_TOKEN_ID, t.turn_eos, t.chunk_eos, t.ai_spoken_slot_end)
    ):
        logits = logits_for(**{str(token): 10})
        assert fc_sample_step(logits, state, t) == token
        output = SimpleNamespace(
            data=token, extra={"hidden_states": torch.tensor([[row]])}
        )
        MiniCPMOThinkerModelRunner.post_process_outputs(
            runner, None, batch, {"fc": output}
        )
    assert data.generated_unit_ids == [PLAIN_TOKEN_ID]
    assert [
        (token, hidden.item(), ended) for token, hidden, ended in data.talker_conditions
    ] == [(PLAIN_TOKEN_ID, 2, False), (t.turn_eos, 3, True)]
