# SPDX-License-Identifier: Apache-2.0
"""The Flash talker side of Sophon-Realtime: what is queued as the reply streams, when a reply may end, and a reply with nothing to say."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput

from sglang_omni.models.qwen3_omni.payload_types import NO_SPEECH
from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner
from sglang_omni.models.qwen3_tts.streaming_vocoder import (
    Qwen3TTSStreamingVocoderScheduler,
)
from sglang_omni.models.sophon_realtime.config import SophonRealtimeSpeechPipelineConfig
from sglang_omni.models.sophon_realtime.routing import TALKER
from sglang_omni.models.sophon_realtime.talker import (
    FRAMES_PER_TEXT_TOKEN,
    IM_END,
    RUNAWAY_SLACK_FRAMES,
    SophonFlashTalkerBuilder,
    SophonFlashTalkerRequestData,
    SpokenTokens,
)
from sglang_omni.models.sophon_realtime.talker_runner import (
    SophonFlashTalkerModelRunner,
)
from sglang_omni.models.sophon_realtime.talker_stages import (
    SophonFlashTalkerEngineBuilder,
    SophonTalkerScheduler,
    create_sophon_flash_talker_executor,
)
from sglang_omni.pipeline.stage.stream_queue import StreamItem
from sglang_omni.proto.request import OmniRequest, StagePayload

CODEC_EOS = 7
CODEC_VOCABULARY = 16


def test_flash_talker_receives_the_vocoder_placement(tmp_path: Path) -> None:
    config = SophonRealtimeSpeechPipelineConfig(model_path=str(tmp_path))
    with patch.object(SophonFlashTalkerEngineBuilder, "build", autospec=True) as build:
        create_sophon_flash_talker_executor(**config.stage_factory_kwargs(TALKER))
    builder = build.call_args.args[0]
    assert builder.shares_vocoder_process


class MergingTokenizer:
    """Byte-pair merges by rank over the whole text, so a later character can change tokens before the last one, as a real BPE does."""

    def __init__(self, merges: list[tuple[str, str]]) -> None:
        self.ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.vocabulary: list[str] = []

    def token_id(self, piece: str) -> int:
        if piece not in self.vocabulary:
            self.vocabulary.append(piece)
        else:
            pass
        return self.vocabulary.index(piece)

    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str:
        return "".join(self.vocabulary[token_id] for token_id in token_ids)

    def __call__(
        self, text: str, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> SimpleNamespace:
        pieces = list(text)
        while True:
            ranked = [
                (self.ranks[pair], index)
                for index, pair in enumerate(zip(pieces, pieces[1:]))
                if pair in self.ranks
            ]
            if not ranked:
                break
            else:
                _, index = min(ranked)
                pieces[index : index + 2] = [pieces[index] + pieces[index + 1]]
        offsets = []
        start = 0
        for piece in pieces:
            offsets.append((start, start + len(piece)))
            start += len(piece)
        return SimpleNamespace(
            input_ids=[self.token_id(piece) for piece in pieces],
            offset_mapping=offsets,
        )


def stream_item(token_id: int) -> StreamItem:
    return StreamItem(
        chunk_id=0, data=None, from_stage="thinker", metadata={"token_id": token_id}
    )


def talker_data() -> SophonFlashTalkerRequestData:
    data = SophonFlashTalkerRequestData.__new__(SophonFlashTalkerRequestData)
    data.reply_token_ids = []
    data.spoken_tokens_queued = 0
    data.spoken_text_queued = ""
    data.thinker_chunks_done = False
    data.force_eos = False
    data.output_codes = []
    data.pending_text_queue = []
    data.tts_eos_embed = torch.full((4,), -1.0)
    data.req = SimpleNamespace(rid="request-0")
    return data


def queued_text(tokenizer: MergingTokenizer, data: SophonFlashTalkerRequestData) -> str:
    """The queued rows read back as text; the builder's rows here are the token ids themselves."""
    token_ids = [
        int(token_id)
        for rows in data.pending_text_queue
        for token_id in rows.reshape(-1).tolist()
        if token_id >= 0
    ]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def talker_builder(tokenizer: MergingTokenizer) -> SophonFlashTalkerBuilder:
    builder = SophonFlashTalkerBuilder(
        voices=None,
        spoken=SpokenTokens(tokenizer=tokenizer),
        default_language="en",
        generation_defaults={},
    )
    builder.text_rows = lambda token_ids: torch.tensor(token_ids, dtype=torch.float)
    return builder


def test_every_character_is_queued_once_when_a_merge_reaches_back_past_the_last_token() -> (
    None
):
    """With merges (c,d) < (b,cd) < (a,b), "abc" is [ab, c] and "abcd" is [a, bcd]: slicing the re-tokenized reply by count would say "b" twice."""
    tokenizer = MergingTokenizer([("c", "d"), ("b", "cd"), ("a", "b")])
    builder = talker_builder(tokenizer)
    data = talker_data()
    reply = "abcde"
    for character in reply:
        builder.append_text_chunk(data, stream_item(tokenizer.token_id(character)))
    assert queued_text(tokenizer, data) == "abcd"
    builder.mark_thinker_done(data)
    assert queued_text(tokenizer, data) == reply
    assert data.spoken_text_queued == reply
    assert torch.equal(data.pending_text_queue[-1], torch.full((1, 4), -1.0))


def test_the_held_back_token_is_queued_once_the_next_one_arrives() -> None:
    tokenizer = MergingTokenizer([])
    builder = talker_builder(tokenizer)
    data = talker_data()
    builder.append_text_chunk(data, stream_item(tokenizer.token_id("h")))
    assert data.pending_text_queue == []
    builder.append_text_chunk(data, stream_item(tokenizer.token_id("i")))
    assert queued_text(tokenizer, data) == "h"
    builder.append_text_chunk(data, stream_item(IM_END))
    assert queued_text(tokenizer, data) == "h"
    builder.mark_thinker_done(data)
    assert queued_text(tokenizer, data) == "hi"
    assert data.spoken_tokens_queued == 2
    assert data.thinker_chunks_done


def talker_runner() -> SophonFlashTalkerModelRunner:
    runner = SophonFlashTalkerModelRunner.__new__(SophonFlashTalkerModelRunner)
    runner.model = SimpleNamespace(config=SimpleNamespace(codec_eos_token_id=CODEC_EOS))
    return runner


def suppressed_logits(
    monkeypatch: pytest.MonkeyPatch, data: SophonFlashTalkerRequestData
) -> torch.Tensor:
    monkeypatch.setattr(
        Qwen3TTSModelRunner, "apply_codec_suppress_tokens", lambda *args: None
    )
    logits = torch.zeros(1, CODEC_VOCABULARY)
    talker_runner().apply_codec_suppress_tokens(
        LogitsProcessorOutput(next_token_logits=logits),
        [SimpleNamespace(data=data)],
    )
    return logits[0]


def test_the_reply_cannot_end_while_the_thinker_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = talker_data()
    data.output_codes = [None] * 1000
    logits = suppressed_logits(monkeypatch, data)
    assert logits[CODEC_EOS] == float("-inf")
    assert torch.isinf(logits).sum().item() == 1


def test_a_reply_running_past_its_text_is_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = talker_data()
    data.thinker_chunks_done = True
    data.spoken_tokens_queued = 3
    data.output_codes = [None] * (FRAMES_PER_TEXT_TOKEN * 3 + RUNAWAY_SLACK_FRAMES)
    assert torch.isinf(suppressed_logits(monkeypatch, data)).sum().item() == 0
    data.output_codes.append(None)
    logits = suppressed_logits(monkeypatch, data)
    assert data.force_eos
    assert logits[CODEC_EOS] == 0.0
    assert torch.isinf(logits).sum().item() == CODEC_VOCABULARY - 1


def payload_with_reply(tokenizer: MergingTokenizer, reply: str) -> StagePayload:
    payload = StagePayload(
        request_id="request-0",
        request=OmniRequest(inputs={}, params={}),
        data={"text": reply},
    )
    payload.prefetched_chunks = [
        stream_item(tokenizer.token_id(character)) for character in reply
    ]
    payload.prefetched_stream_done = True
    return payload


@pytest.mark.parametrize(
    ("reply", "silent"),
    [
        ('<tool_call>{"name": "get_weather"}</tool_call>', True),
        ("（这个先不说）", True),
        ("好", False),
    ],
)
def test_a_reply_with_nothing_to_speak_completes_without_generation(
    reply: str, silent: bool
) -> None:
    tokenizer = MergingTokenizer([])
    scheduler = SophonTalkerScheduler.__new__(SophonTalkerScheduler)
    scheduler.spoken = SpokenTokens(tokenizer=tokenizer)
    payload = payload_with_reply(tokenizer, reply)
    completed = scheduler.complete_without_generation(payload)
    if silent:
        assert completed is not None and completed.data[NO_SPEECH] is True
    else:
        assert completed is None
    payload.prefetched_stream_done = False
    assert scheduler.complete_without_generation(payload) is None


def test_the_vocoder_returns_empty_audio_for_no_speech_and_vocodes_the_rest() -> None:
    """A silent reply sharing a buffered batch with a spoken one must not fail the batch."""
    vocoder = Qwen3TTSStreamingVocoderScheduler.__new__(
        Qwen3TTSStreamingVocoderScheduler
    )
    vocoder.sample_rate = 24000
    spoken_batches: list[list[str]] = []

    async def vocode_spoken(payloads: list[StagePayload]) -> list[StagePayload]:
        spoken_batches.append([payload.request_id for payload in payloads])
        for payload in payloads:
            payload.data = {"audio_waveform": b"spoken"}
        return payloads

    vocoder.vocode_payloads = vocode_spoken
    request = OmniRequest(inputs={}, params={})
    payloads = [
        StagePayload(request_id="silent", request=request, data={NO_SPEECH: True}),
        StagePayload(request_id="spoken", request=request, data={}),
    ]
    results = asyncio.run(
        Qwen3TTSStreamingVocoderScheduler.vocode_payloads(vocoder, payloads)
    )
    assert spoken_batches == [["spoken"]]
    assert [result.request_id for result in results] == ["silent", "spoken"]
    assert results[0].data["audio_waveform"] == np.zeros(0, np.float32).tobytes()
    assert results[0].data["modality"] == "audio"
    assert results[1].data == {"audio_waveform": b"spoken"}
