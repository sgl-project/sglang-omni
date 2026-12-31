# SPDX-License-Identifier: Apache-2.0
"""A call stepped unit by unit through the LM session adapter is the offline request."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.personaplex.architecture import (
    AGENT_STREAM_OFFSET,
    AUDIO_INITIAL_ID,
    NUM_STREAMS,
    TEXT_INITIAL_ID,
    TEXT_MARKER_IDS,
    USER_STREAM_OFFSET,
)
from sglang_omni.models.personaplex.lm_session import PersonaPlexSessionAdapter
from sglang_omni.models.personaplex.payload_types import UNIT_FORMAT, PersonaPlexState
from sglang_omni.models.personaplex.request_builders import (
    apply_lm_result,
    build_lm_request,
)
from sglang_omni.models.personaplex.session_hooks import CALLER_FRAMES
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SAY, SESSION_CONTROL
from tests.unit_test.fixtures.personaplex_fakes import FakeModel, make_runner

CALL = SessionIdentity("call")
PROMPT_IDS = [11, 12, 13]
CONTEXT_LENGTH = 4096


def caller_codes(num_frames: int) -> torch.Tensor:
    return torch.arange(num_frames * 8).view(num_frames, 8) + 500


def scheduled_req(origin: list[int], output: list[int], prefix_len: int):
    return SimpleNamespace(
        origin_input_ids=list(origin),
        output_ids=list(output),
        prefix_len=prefix_len,
    )


def step(runner, model, request, origin, tokens, prefix_len) -> list[torch.Tensor]:
    """Play one request: prefill from prefix_len, then decode, sampling tokens."""
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        replace_embeds=None,
        input_ids=torch.zeros(len(origin) - prefix_len),
    )
    runner.before_prefill(
        forward_batch,
        SimpleNamespace(reqs=[scheduled_req(origin, [], prefix_len)]),
        [request],
    )
    inputs = [get_omni_prefill_inputs(forward_batch).input_embeds.long()]
    runner.post_prefill(
        SimpleNamespace(next_token_ids=torch.tensor(tokens[:1])), None, None, [request]
    )
    for index in range(1, len(tokens)):
        runner.before_decode(
            None,
            SimpleNamespace(reqs=[scheduled_req(origin, tokens[:index], prefix_len)]),
            [request],
        )
        inputs.append(model.fusion_buffer[:1].long().clone())
        runner.post_decode(
            SimpleNamespace(next_token_ids=torch.tensor(tokens[index : index + 1])),
            None,
            None,
            [request],
        )
    return inputs


def run_offline(num_frames: int, tokens: list[int], *, moshi: bool = False):
    model = FakeModel()
    runner = make_runner(model)
    payload = StagePayload(
        "offline",
        request=OmniRequest(inputs={}),
        data=PersonaPlexState(
            text_prompt_ids=[] if moshi else PROMPT_IDS,
            user_codes=caller_codes(num_frames),
            moshi=moshi,
        ).to_dict(),
    )
    request = SimpleNamespace(data=build_lm_request(payload, vocab_size=32000))
    origin = list(request.data.req.origin_input_ids)
    inputs = step(runner, model, request, origin, tokens, 0)
    frames = torch.stack(request.data.talker_model_inputs["frames"])
    request.data.output_ids = list(tokens)
    text_ids = PersonaPlexState.from_dict(apply_lm_result(request.data).data).text_ids
    return inputs, frames, text_ids, model.depformer.calls


class PieceTokenizer:
    """Spells token n as the word tn, and a token from 5000 on as the end of a word."""

    def id_to_piece(self, token: int) -> str:
        return f"▁t{token}" if token < 5000 else f"-{token}"

    def encode(self, text: str) -> list[int]:
        return [int(token) for token in text.split(" ")]


def open_adapter(context_length: int = CONTEXT_LENGTH) -> PersonaPlexSessionAdapter:
    adapter = PersonaPlexSessionAdapter(
        vocab_size=32000, context_length=context_length, tokenizer=PieceTokenizer()
    )
    adapter.open(CALL, OmniRequest(inputs=None))
    return adapter


def unit_payload(index: int, codes: torch.Tensor, *, moshi: bool) -> StagePayload:
    state = PersonaPlexState(user_codes=codes)
    if index == 0 and moshi:
        state.moshi = True
    elif index == 0:
        state.text_prompt_ids = PROMPT_IDS
    else:
        pass
    return StagePayload(
        f"unit-{index}", request=OmniRequest(inputs=None), data=state.to_dict()
    )


def unit_chunk(index: int) -> TimedChunk:
    return TimedChunk("audio", 80.0 * index, 80.0, index, b"", "pcm16")


class CallDriver:
    """Plays SGLang's streaming session: the history is kept between units."""

    def __init__(
        self,
        adapter: PersonaPlexSessionAdapter,
        session_identity: SessionIdentity = CALL,
        *,
        moshi: bool = False,
    ) -> None:
        self.adapter = adapter
        self.session_identity = session_identity
        self.moshi = moshi
        self.runner = make_runner(FakeModel())
        self.history: list[int] = []
        self.units = 0

    def build(self, codes: torch.Tensor) -> SimpleNamespace:
        data = self.adapter.build(
            self.session_identity,
            unit_chunk(self.units),
            unit_payload(self.units, codes, moshi=self.moshi),
        )
        return SimpleNamespace(data=data)

    def unit(self, codes: torch.Tensor, tokens: list[int]):
        request = self.build(codes)
        req = request.data.req
        assert req.sampling_params.max_new_tokens == len(tokens)
        origin = self.history + list(req.origin_input_ids)
        # Note (wilsonzheng0327): The retained KV holds all but the last token.
        prefix_len = max(len(self.history) - 1, 0)
        inputs = step(
            self.runner, self.runner.model, request, origin, tokens, prefix_len
        )
        request.data.output_ids = list(tokens)
        self.history = origin + list(tokens)
        self.units += 1
        result = self.adapter.result(self.session_identity, request.data)
        return inputs, PersonaPlexState.from_dict(result.data)


@pytest.mark.parametrize(
    "moshi,frames_per_unit",
    [
        (False, [1, 1, 1, 1]),
        (False, [2, 1, 1]),
        (False, [1, 3]),
        (False, [4]),
        (True, [0, 1, 1, 1]),
        (True, [0, 3]),
        (True, [2, 1]),
    ],
    ids=str,
)
def test_a_call_steps_exactly_as_the_offline_request(
    moshi: bool, frames_per_unit: list[int]
):
    num_caller_frames = sum(frames_per_unit)
    # Note (wilsonzheng0327): Forward j reads caller frame j - 1, so an offline
    # request of F + 1 frames runs the forwards a call runs on F frames.
    tokens = [77 + index for index in range(num_caller_frames + 1)]
    offline_inputs, offline_frames, offline_text, offline_calls = run_offline(
        num_caller_frames + 1, tokens, moshi=moshi
    )

    driver = CallDriver(open_adapter(), moshi=moshi)
    codes = caller_codes(num_caller_frames + 1)
    inputs, frames, text = [], [], ""
    frame, token = 0, 0
    for index, count in enumerate(frames_per_unit):
        num_tokens = count + 1 if index == 0 else count
        unit_inputs, state = driver.unit(
            codes[frame : frame + count], tokens[token : token + num_tokens]
        )
        # note (Chen Cheng): A Moshi call's first forward completes no frame.
        silent = int(moshi and index == 0)
        assert state.codes.shape[0] == num_tokens - silent
        inputs.extend(unit_inputs)
        frames.append(state.codes)
        text += state.text
        frame += count
        token += num_tokens

    assert len(inputs) == len(offline_inputs)
    for rows, offline_rows in zip(inputs, offline_inputs, strict=True):
        assert torch.equal(rows, offline_rows)
    assert torch.equal(torch.cat(frames), offline_frames)
    pieces = [
        PieceTokenizer().id_to_piece(token).replace("▁", " ")
        for token in offline_text
        if token not in TEXT_MARKER_IDS
    ]
    assert text == "".join(pieces).lstrip(" ")
    for call, offline_call in zip(
        driver.runner.model.depformer.calls, offline_calls, strict=True
    ):
        assert torch.equal(call.text, offline_call.text)
        assert torch.equal(call.forced, offline_call.forced)


def test_a_moshi_call_reads_the_caller_frame_it_receives() -> None:
    """Moshi starts from one initial-token position, emits no audio on unit 0,
    and reads each caller frame on the unit that delivers it."""
    driver = CallDriver(open_adapter(), moshi=True)
    caller = caller_codes(1)
    initial_row = torch.full((1, NUM_STREAMS), AUDIO_INITIAL_ID)
    initial_row[0, 0] = TEXT_INITIAL_ID

    first_inputs, first = driver.unit(caller_codes(0), [77])
    second_inputs, second = driver.unit(caller, [78])

    assert torch.equal(first_inputs[0], initial_row)
    assert first.codes.shape == (0, 8) and first.text == ""
    row = second_inputs[0][0]
    assert row[0] == 77
    assert (
        row[AGENT_STREAM_OFFSET + 1 : USER_STREAM_OFFSET].tolist()
        == [AUDIO_INITIAL_ID] * 7
    )
    assert row[USER_STREAM_OFFSET] == caller[0, 0]
    assert row[USER_STREAM_OFFSET + 1 :].tolist() == [AUDIO_INITIAL_ID] * 7
    assert second.codes.shape == (1, 8) and second.text == "t77"


def test_an_overlapped_unit_leaves_as_a_chunk_and_its_result_is_empty() -> None:
    linear = CallDriver(open_adapter())
    overlapped = CallDriver(open_adapter())
    adapter = overlapped.adapter
    for index, tokens in enumerate([[77, 78], [79]]):
        codes = caller_codes(1)
        _, expected = linear.unit(codes, tokens)

        state = unit_payload(index, codes, moshi=False).data
        chunk = replace(unit_chunk(index), payload=state, format=UNIT_FORMAT)
        payload = StagePayload("unit", request=OmniRequest(inputs=None), data={})
        adapter.prepare_unit(CALL, chunk, payload)
        data = adapter.build(CALL, chunk, payload)
        origin = overlapped.history + list(data.req.origin_input_ids)
        step(
            overlapped.runner,
            overlapped.runner.model,
            SimpleNamespace(data=data),
            origin,
            tokens,
            max(len(overlapped.history) - 1, 0),
        )
        data.output_ids = list(tokens)
        overlapped.history = origin + tokens
        (emitted,) = adapter.flush(CALL, data)

        assert adapter.result(CALL, data).data == {}
        assert (emitted.seq, emitted.format) == (index, UNIT_FORMAT)
        sent = PersonaPlexState.from_dict(emitted.payload)
        assert torch.equal(sent.codes, expected.codes)
        assert (sent.text_ids, sent.text) == (expected.text_ids, expected.text)


def test_only_the_first_unit_sends_ids():
    first = CallDriver(open_adapter()).build(caller_codes(2)).data
    timeline = first.talker_model_inputs["timeline"]
    assert len(first.req.origin_input_ids) == timeline.num_prompt_positions
    assert first.req.sampling_params.max_new_tokens == 3

    driver = CallDriver(open_adapter())
    driver.unit(caller_codes(1), [77, 78])
    later = driver.build(caller_codes(2)).data
    assert list(later.req.origin_input_ids) == []
    assert later.req.sampling_params.max_new_tokens == 2


def test_frames_from_another_session_node_build_the_same_unit() -> None:
    unit = unit_payload(0, caller_codes(2), moshi=False)
    direct = open_adapter().build(CALL, unit_chunk(0), unit)
    caller_frames = replace(unit_chunk(0), payload=unit.data, format=CALLER_FRAMES)
    unit.data = {}
    received = open_adapter().build(CALL, caller_frames, unit)

    assert list(received.req.origin_input_ids) == list(direct.req.origin_input_ids)
    assert torch.equal(
        received.talker_model_inputs["timeline"].user_frames,
        direct.talker_model_inputs["timeline"].user_frames,
    )


def test_a_silencing_flag_holds_for_its_unit_only() -> None:
    adapter = open_adapter()
    flags = []
    for index, is_silenced in enumerate((False, True, False)):
        unit = unit_payload(index, caller_codes(1), moshi=False)
        unit.data = {**unit.data, "silences_agent": is_silenced}
        data = adapter.build(CALL, unit_chunk(index), unit)
        flags.append(data.talker_model_inputs["silences_agent"])

    assert flags == [False, True, False]


def test_a_unit_past_the_context_fails_as_context_exhausted():
    with pytest.raises(ContextExhaustedError) as error:
        CallDriver(open_adapter(context_length=0)).build(caller_codes(1))
    # Note (wilsonzheng0327): Stage IPC carries only the message to the client.
    assert ContextExhaustedError.matches(RuntimeError(str(error.value)))


def test_an_empty_end_of_input_is_relayed_without_a_step():
    payload = StagePayload("end", request=OmniRequest(inputs=None), data={})
    relayed = open_adapter().finish_input(CALL, payload)
    state = PersonaPlexState.from_dict(relayed.data)
    assert state.codes.shape == (0, 8) and state.text == ""


def test_an_empty_end_from_another_session_node_is_relayed_without_a_step() -> None:
    adapter = open_adapter()
    unit = unit_payload(1, caller_codes(0), moshi=False)
    audio = replace(unit_chunk(1), payload=unit.data, format=CALLER_FRAMES, eos=True)
    end = replace(audio, duration_ms=0.0)

    assert not adapter.prepare_unit(CALL, audio, unit).bypass_generation
    assert adapter.prepare_unit(CALL, end, unit).bypass_generation
    relayed = adapter.complete_without_generation(CALL, end, unit)
    state = PersonaPlexState.from_dict(relayed.data)
    assert state.codes.shape == (0, 8) and state.text == ""


def test_a_session_with_invalid_sampling_fails_its_open():
    adapter = PersonaPlexSessionAdapter(
        vocab_size=32000, context_length=CONTEXT_LENGTH, tokenizer=PieceTokenizer()
    )
    with pytest.raises(ValueError, match="sampling parameters"):
        adapter.open(CALL, OmniRequest(inputs=None, params={"top_p": 0.0}))


def test_close_after_a_failed_open_is_a_no_op():
    adapter = PersonaPlexSessionAdapter(
        vocab_size=32000, context_length=4096, tokenizer=PieceTokenizer()
    )
    adapter.close(CALL)
    assert adapter.states == {}


def test_interleaved_histories_and_reopened_call_own_their_storage():
    adapter = open_adapter()
    other_call = SessionIdentity("other-call")
    adapter.open(other_call, OmniRequest(inputs=None))
    first = CallDriver(adapter)
    second = CallDriver(adapter, other_call)
    second.runner = first.runner
    first.unit(caller_codes(1), [77, 78])
    first_history = adapter.states[CALL].history
    previous_rows = first_history.model_inputs["decode_feedback"].user_rows
    previous_copy = previous_rows.clone()
    second.unit(caller_codes(2) + 1000, [80, 81, 82])
    first.unit(caller_codes(64), list(range(100, 164)))
    second_history = adapter.states[other_call].history
    assert torch.equal(previous_rows, previous_copy)
    assert first_history.timeline.num_frames == 65
    assert second_history.timeline.num_frames == 2
    assert torch.equal(second_history.timeline.user_frames[-2:], caller_codes(2) + 1000)
    assert (
        first_history.timeline.user_rows_storage
        is not second_history.timeline.user_rows_storage
    )
    adapter.close(CALL)
    adapter.open(CALL, OmniRequest(inputs=None))
    reopened = CallDriver(adapter)
    reopened.runner = first.runner
    reopened.unit(caller_codes(1) + 2000, [90, 91])
    new_history = adapter.states[CALL].history
    assert new_history is not first_history
    assert new_history.timeline.num_frames == 1
    assert (
        new_history.timeline.user_rows_storage
        is not first_history.timeline.user_rows_storage
    )
    assert new_history.model_inputs["decode_feedback"].launched_frames == 2
    assert adapter.states[other_call].history is second_history


def control(kind: str, **fields: str) -> TimedChunk:
    return TimedChunk(
        CONTROL, 0, 0, 0, {"type": kind, **fields}, format=SESSION_CONTROL
    )


def test_given_text_is_queued_word_by_word_and_a_cancel_empties_the_queue() -> None:
    adapter = open_adapter()
    adapter.control(CALL, control(SAY, text=" 4001\n 5001  4002 "))
    driver = CallDriver(adapter)
    driver.unit(caller_codes(1), [77, 78])
    given_speech = adapter.states[CALL].history.model_inputs["given_speech"]
    adapter.control(CALL, control(SAY, text="4003"))
    assert [(piece.token, piece.starts_word) for piece in given_speech.pieces] == [
        (4001, True),
        (5001, False),
        (4002, True),
        (4003, True),
    ]

    adapter.control(CALL, control(INTERRUPT))
    adapter.control(CALL, control(SAY, text="4004"))
    assert [piece.token for piece in given_speech.pieces] == [4004]


def test_an_offline_request_has_no_given_speech() -> None:
    payload = StagePayload(
        "offline",
        request=OmniRequest(inputs={}),
        data=PersonaPlexState(
            text_prompt_ids=PROMPT_IDS, user_codes=caller_codes(1)
        ).to_dict(),
    )
    data = build_lm_request(payload, vocab_size=32000)
    assert "given_speech" not in data.talker_model_inputs
