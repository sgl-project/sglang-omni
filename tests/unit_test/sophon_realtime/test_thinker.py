# SPDX-License-Identifier: Apache-2.0
"""Thinker requests of Sophon-Realtime: prompts, audio placement, routing, forced and turn-question decoding."""

import base64
import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from transformers import WhisperFeatureExtractor

from sglang_omni.models.sophon_realtime.model_runner import (
    TURN_TOP_LOGPROBS,
    SophonThinkerModelRunner,
)
from sglang_omni.models.sophon_realtime.processing import (
    CHUNK_MEL_FRAMES,
    INPUT_SAMPLE_RATE_HZ,
    DuplexJevAudioProcessor,
)
from sglang_omni.models.sophon_realtime.request_builders import (
    SophonThinkerRequestBuilder,
    SophonThinkerRequestData,
    SophonThinkerResultAdapter,
    build_decode_result,
)
from sglang_omni.models.sophon_realtime.routing import (
    DECODE,
    TALKER,
    VOCODER,
    stream_targets,
    terminal_stages,
)
from sglang_omni.proto.request import OmniRequest, StagePayload

IM_END = 151645
AUDIO_TOKEN_ID = 151669
VOCABULARY_SIZE = 152000


class CharacterTokenizer:
    """A chat template that shows roles, and one token per character."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        rendered = "".join(f"[{m['role']}]{m['content']}" for m in messages)
        return rendered + "[assistant]"

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [ord(character) for character in text]

    def __len__(self) -> int:
        return VOCABULARY_SIZE


def wav_part(seconds: float) -> dict[str, object]:
    samples = 0.1 * np.sin(np.arange(int(seconds * INPUT_SAMPLE_RATE_HZ)) / 7.0)
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, INPUT_SAMPLE_RATE_HZ, format="WAV")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


def audio_processor() -> DuplexJevAudioProcessor:
    return DuplexJevAudioProcessor(
        WhisperFeatureExtractor(feature_size=128), stack_factor=2, full_length=True
    )


def builder() -> SophonThinkerRequestBuilder:
    return SophonThinkerRequestBuilder(
        tokenizer=CharacterTokenizer(),
        audio_processor=audio_processor(),
        audio_token_id=AUDIO_TOKEN_ID,
        max_new_tokens=240,
        context_length=16384,
        stop_token_ids=[IM_END],
    )


def chat_payload(
    messages: list[dict[str, object]],
    thinker: dict[str, object] | None = None,
    output_modalities: list[str] | None = None,
    stream: bool = False,
    audios: list[str] | None = None,
) -> StagePayload:
    params: dict[str, object] = {"stream": stream}
    if thinker is not None:
        params["stage_params"] = {"thinker": thinker}
    else:
        pass
    metadata = {"output_modalities": output_modalities or ["text"]}
    inputs: dict[str, object] = {"messages": messages}
    if audios is not None:
        inputs["audios"] = audios
    request = OmniRequest(inputs=inputs, params=params, metadata=metadata)
    return StagePayload(request_id="request-0", request=request, data={})


def text_between_clips(request: SophonThinkerRequestData) -> list[str]:
    """The prompt text around the audio tokens, one piece more than clips."""
    input_ids = request.input_ids.tolist()
    pieces: list[str] = []
    start = 0
    for item in request.req.multimodal_inputs.mm_items:
        first, last = item.offsets[0]
        pieces.append("".join(chr(token_id) for token_id in input_ids[start:first]))
        start = last + 1
    pieces.append("".join(chr(token_id) for token_id in input_ids[start:]))
    return pieces


def test_conversation_hears_each_clip_where_it_was_said() -> None:
    """Earlier user speech and spoken replies are audio in place, and a cut reply continues from assistant_prefix."""
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [wav_part(1.2)]},
        {"role": "assistant", "content": [wav_part(0.7)]},
        {"role": "assistant", "content": "cut……"},
        {"role": "user", "content": [{"type": "text", "text": "and "}, wav_part(2.5)]},
    ]
    request = builder()(chat_payload(messages, thinker={"assistant_prefix": "So"}))

    assert text_between_clips(request) == [
        "[system]be brief[user]",
        "[assistant]",
        "[assistant]cut……[user]and ",
        "[assistant]So",
    ]
    clip_tokens = [
        last - first + 1
        for item in request.req.multimodal_inputs.mm_items
        for first, last in item.offsets
    ]
    assert clip_tokens == [
        audio_processor()(np.zeros(int(seconds * INPUT_SAMPLE_RATE_HZ))).num_tokens
        for seconds in (1.2, 0.7, 2.5)
    ]
    assert request.req.extra_key is None
    assert not request.is_turn_question


def test_top_level_audios_are_heard_in_a_conversation() -> None:
    """A top-level audios entry is appended to the last user turn of a conversation."""
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "What did I say?"},
    ]
    audio = "data:audio/wav;base64," + wav_part(0.8)["input_audio"]["data"]
    request = builder()(chat_payload(messages, audios=[audio]))

    assert request.req.multimodal_inputs is not None
    assert text_between_clips(request) == [
        "[system]be brief[user]first question[assistant]first answer[user]What did I say?",
        "[assistant]",
    ]
    clip_tokens = [
        last - first + 1
        for item in request.req.multimodal_inputs.mm_items
        for first, last in item.offsets
    ]
    assert clip_tokens == [
        audio_processor()(np.zeros(int(0.8 * INPUT_SAMPLE_RATE_HZ))).num_tokens
    ]


def test_said_text_is_forced_token_by_token() -> None:
    """say makes the reply exactly the text and then the end of turn, in the session's voice."""
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(1.0)]}], {"say": "好的"}
    )
    request = builder()(payload)
    assert request.forced_token_ids == [ord("好"), ord("的"), IM_END]
    assert request.max_new_tokens == len(request.forced_token_ids) + 1

    runner = SophonThinkerModelRunner.__new__(SophonThinkerModelRunner)
    logits = torch.zeros(1, VOCABULARY_SIZE)
    request.req.output_ids = [ord("好")]
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=logits),
        [SimpleNamespace(data=request)],
    )
    assert torch.argmax(logits[0]).item() == ord("的")
    assert torch.isinf(logits[0]).sum().item() == VOCABULARY_SIZE - 1


def test_turn_question_is_one_greedy_token_with_its_top_logprobs() -> None:
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(0.8)]}],
        {"turn_question": True, "language": "en", "temperature": 0.7},
        output_modalities=["text", "audio"],
    )
    request = builder()(payload)
    assert request.is_turn_question
    assert request.max_new_tokens == 1
    assert request.temperature == 0.0
    assert request.option_order is not None
    assert stream_targets(payload) == []
    assert terminal_stages(payload.request) == [DECODE]

    runner = SophonThinkerModelRunner.__new__(SophonThinkerModelRunner)
    logits = torch.full((1, VOCABULARY_SIZE), -30.0)
    logits[0, ord("B")] = 5.0
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=logits),
        [SimpleNamespace(data=request)],
    )
    top_logprobs = dict(request.turn_top_logprobs)
    assert len(top_logprobs) == TURN_TOP_LOGPROBS
    assert math.exp(top_logprobs[ord("B")]) > 0.99


@pytest.mark.parametrize(
    ("output_modalities", "stream", "targets", "terminals"),
    [
        (["text"], False, [], [DECODE]),
        (["text"], True, [DECODE], [DECODE]),
        (["text", "audio"], False, [TALKER], [DECODE, VOCODER]),
        (["audio"], True, [TALKER, DECODE], [DECODE, VOCODER]),
    ],
)
def test_reply_tokens_reach_the_talker_only_when_speech_is_asked_for(
    output_modalities: list[str],
    stream: bool,
    targets: list[str],
    terminals: list[str],
) -> None:
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(1.0)]}],
        output_modalities=output_modalities,
        stream=stream,
    )
    assert stream_targets(payload) == targets
    assert terminal_stages(payload.request) == terminals


@pytest.mark.parametrize(
    ("thinker", "output_modalities", "is_spoken"),
    [
        (None, ["text", "audio"], True),
        (None, ["text"], False),
        ({"turn_question": True}, ["text", "audio"], False),
    ],
)
def test_a_request_is_spoken_only_when_the_talker_speaks_its_reply(
    thinker: dict[str, object] | None,
    output_modalities: list[str],
    is_spoken: bool,
) -> None:
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(1.0)]}],
        thinker=thinker,
        output_modalities=output_modalities,
    )

    request = builder()(payload)

    assert request.is_spoken == is_spoken


def test_padding_a_clip_to_whole_tokens_changes_nothing() -> None:
    """A clip yields the same audio tokens alone or padded, so batching cannot change what the thinker hears."""
    processor = audio_processor()
    clip = np.random.default_rng(0).standard_normal(37_000).astype(np.float32) * 0.1
    chunks = processor(clip)
    padded = processor(processor.pad_to_whole_tokens(clip))
    assert chunks.token_lengths == padded.token_lengths
    assert torch.equal(chunks.features, padded.features)


def test_a_long_clip_is_cut_into_thirty_second_chunks() -> None:
    chunks = audio_processor()(np.zeros(45 * INPUT_SAMPLE_RATE_HZ, dtype=np.float32))
    assert chunks.features.shape == (2, 128, CHUNK_MEL_FRAMES)
    assert chunks.mel_lengths[0] == CHUNK_MEL_FRAMES
    assert 0 < chunks.mel_lengths[1] < CHUNK_MEL_FRAMES


def test_a_turn_question_cut_by_chunked_prefill_reads_its_last_chunk() -> None:
    """A middle prefill chunk samples at a prompt position, so its logprobs are not the answer."""
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(0.8)]}], {"turn_question": True}
    )
    request = builder()(payload)
    runner = SophonThinkerModelRunner.__new__(SophonThinkerModelRunner)
    logits = torch.full((1, VOCABULARY_SIZE), -30.0)
    logits[0, ord("B")] = 5.0
    runner.chunked_request = request.req
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=logits),
        [SimpleNamespace(data=request)],
    )
    assert request.turn_top_logprobs is None
    runner.chunked_request = None
    runner.process_sampling_logits(
        LogitsProcessorOutput(next_token_logits=logits),
        [SimpleNamespace(data=request)],
    )
    assert request.turn_top_logprobs is not None


def test_a_free_reply_takes_the_request_sampling_and_a_turn_question_does_not() -> None:
    options = {
        "temperature": 0.7,
        "top_k": 20,
        "seed": 11,
        "stop": ["。"],
        "stop_token_ids": [5],
    }
    messages = [{"role": "user", "content": [wav_part(0.8)]}]
    sampling = builder()(chat_payload(messages, options)).req.sampling_params
    assert sampling.temperature == 0.7
    assert sampling.top_k == 20
    assert sampling.sampling_seed == 11
    assert sampling.stop_strs == ["。"]
    assert set(sampling.stop_token_ids) == {IM_END, 5}

    turn = builder()(chat_payload(messages, {**options, "turn_question": True}))
    sampling = turn.req.sampling_params
    # Greedy: SGLang normalizes temperature 0 to top_k 1.
    assert turn.temperature == 0.0
    assert sampling.top_k == 1
    assert sampling.sampling_seed is None
    assert not sampling.stop_strs
    assert set(sampling.stop_token_ids) == {IM_END}


def test_a_streamed_turn_question_answers_with_its_json() -> None:
    """The letter alone is not the answer: the result keeps its text, the probabilities, when the client streams."""
    payload = chat_payload(
        [{"role": "user", "content": [wav_part(0.8)]}],
        {"turn_question": True},
        stream=True,
    )
    request = builder()(payload)
    stream = SophonThinkerResultAdapter(
        tokenizer=CharacterTokenizer(), speech_pipeline=True
    ).stream_builder()
    assert stream("request-0", request, SimpleNamespace(data=ord("B"))) == []

    result = {"text": '{"answer": "B", "probs": null}', "option_order": [0, 1, 2, 3]}
    decoded = build_decode_result(
        StagePayload(request_id="request-0", request=payload.request, data=result),
        is_streaming=True,
    )
    assert decoded["text"] == result["text"]
    reply = build_decode_result(
        StagePayload(
            request_id="request-0", request=payload.request, data={"text": "hi"}
        ),
        is_streaming=True,
    )
    assert "text" not in reply
