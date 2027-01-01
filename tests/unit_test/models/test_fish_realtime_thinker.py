# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Fish Realtime Thinker audio cache and token streaming."""

import asyncio
import base64
import queue
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.audio.wav import pcm16_wav
from sglang_omni.models.fish_realtime.engine import (
    FishThinkerScheduler,
    IncrementalSpeechStream,
)
from sglang_omni.models.fish_realtime.frontend import (
    AUDIO_PAD,
    MAX_UTTERANCE_SAMPLES,
    SAMPLE_RATE_HZ,
    CachedAudioEmbeddings,
    Completion,
    FishFrontend,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.message import OutgoingMessage

AUDIO_PAD_TOKEN_ID = 99
EOS_TOKEN_ID = 999


def wav_base64_for_samples(sample_count: int, value: int) -> str:
    pcm = torch.full((sample_count,), value, dtype=torch.int16).numpy().tobytes()
    return base64.b64encode(pcm16_wav(pcm, SAMPLE_RATE_HZ)).decode("ascii")


def audio_message(wav_base64: str) -> dict[str, object]:
    return {
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {"format": "wav", "data": wav_base64},
            }
        ],
    }


class FakeLogMel:
    def __call__(self, pcm: torch.Tensor) -> torch.Tensor:
        frame_count = max(1, pcm.numel() // 160)
        mean_value = float(pcm.mean().item())
        return torch.full((128, frame_count), mean_value, dtype=torch.float32)


class FakeAudioEncoder:
    def __init__(self, hidden_size: int = 4) -> None:
        self.hidden_size = hidden_size
        self.call_count = 0

    def __call__(
        self, mel: torch.Tensor, frame_lengths: torch.Tensor
    ) -> SimpleNamespace:
        self.call_count += 1
        token_count = max(1, int(frame_lengths[0].item()) // 8)
        fill_value = float(mel[0, 0].item())
        hidden_states = torch.full(
            (token_count, self.hidden_size), fill_value, dtype=torch.float32
        )
        return SimpleNamespace(hidden_states=hidden_states)


class FakeTokenizer:
    def __init__(
        self,
        id_to_piece: dict[int, str] | None = None,
        id_to_bytes: dict[int, bytes] | None = None,
    ) -> None:
        self.id_to_piece = id_to_piece or {}
        self.id_to_bytes = id_to_bytes or {}
        self.decode_call_lengths: list[int] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        assert not tokenize and add_generation_prompt
        parts = [f"{message['role']}:{message['content']}" for message in messages]
        suffix = "" if enable_thinking else "</think>"
        return "|".join(parts) + suffix

    def __call__(self, prompt: str, *, add_special_tokens: bool) -> SimpleNamespace:
        assert not add_special_tokens
        token_ids: list[int] = []
        cursor = 0
        while cursor < len(prompt):
            if prompt.startswith(AUDIO_PAD, cursor):
                token_ids.append(AUDIO_PAD_TOKEN_ID)
                cursor += len(AUDIO_PAD)
            else:
                token_ids.append(1)
                cursor += 1
        return SimpleNamespace(input_ids=token_ids)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        assert not skip_special_tokens
        self.decode_call_lengths.append(len(token_ids))
        if self.id_to_bytes:
            return b"".join(
                self.id_to_bytes[token_id] for token_id in token_ids
            ).decode("utf-8", errors="replace")
        else:
            return "".join(self.id_to_piece[token_id] for token_id in token_ids)


def build_fake_frontend(
    *,
    max_audio_cache_bytes: int = 1024 * 1024,
    enable_thinking: bool = False,
    id_to_piece: dict[int, str] | None = None,
    id_to_bytes: dict[int, bytes] | None = None,
) -> tuple[FishFrontend, FakeAudioEncoder]:
    frontend = object.__new__(FishFrontend)
    encoder = FakeAudioEncoder()
    frontend.enable_thinking = enable_thinking
    frontend.log_mel = FakeLogMel()
    frontend.audio_encoder = encoder
    frontend.context_limit = 16384
    frontend.eos_token_id = EOS_TOKEN_ID
    frontend.audio_pad_id = AUDIO_PAD_TOKEN_ID
    frontend.tokenizer = FakeTokenizer(id_to_piece, id_to_bytes)
    frontend.max_audio_cache_bytes = max_audio_cache_bytes
    frontend.audio_cache = OrderedDict[bytes, CachedAudioEmbeddings]()
    frontend.audio_cache_bytes = 0
    frontend.audio_cache_lock = threading.Lock()
    return frontend, encoder


@dataclass(kw_only=True)
class FakeStreamingTokenizerManager:
    chunks: list[dict[str, object]]
    incremental_streaming_output: bool
    fail_after_chunk: int | None = None

    def __post_init__(self) -> None:
        self.model_config = SimpleNamespace(context_len=16384)
        self.received_inputs: list[object] = []
        self.aborted_request_ids: list[str] = []

    async def generate_request(self, generate_input: object, raw_request: object):
        assert raw_request is None
        self.received_inputs.append(generate_input)
        for index, chunk in enumerate(self.chunks):
            yield chunk
            if self.fail_after_chunk is not None and index == self.fail_after_chunk:
                raise RuntimeError("simulated mid-stream failure")
            else:
                pass

    def abort_request(self, request_id: str = "", *, abort_all: bool = False) -> None:
        assert not abort_all
        self.aborted_request_ids.append(request_id)


def build_fake_scheduler(
    frontend: FishFrontend, tokenizer_manager: FakeStreamingTokenizerManager
) -> tuple[FishThinkerScheduler, queue.Queue[OutgoingMessage]]:
    scheduler = object.__new__(FishThinkerScheduler)
    scheduler.engine = SimpleNamespace(tokenizer_manager=tokenizer_manager)
    scheduler.frontend = frontend
    scheduler.encoder_pool = ThreadPoolExecutor(max_workers=1)
    outbox: queue.Queue[OutgoingMessage] = queue.Queue()
    scheduler.outbox = outbox
    return scheduler, outbox


def drain_outbox(outbox: queue.Queue[OutgoingMessage]) -> list[OutgoingMessage]:
    messages: list[OutgoingMessage] = []
    while not outbox.empty():
        messages.append(outbox.get_nowait())
    return messages


def test_audio_cache_reuses_embeddings_across_turns_with_exact_parity() -> None:
    cached_frontend, cached_encoder = build_fake_frontend()
    uncached_frontend, uncached_encoder = build_fake_frontend(max_audio_cache_bytes=0)
    audio_turn_one = wav_base64_for_samples(1280, 1000)
    audio_turn_two = wav_base64_for_samples(1280, 2000)
    cancel = threading.Event()

    turn_one_request = Completion.model_validate(
        {"messages": [audio_message(audio_turn_one)]}
    )
    turn_two_request = Completion.model_validate(
        {
            "messages": [
                audio_message(audio_turn_one),
                {"role": "assistant", "content": "Hello"},
                audio_message(audio_turn_two),
            ]
        }
    )

    cached_frontend.prepare(turn_one_request, cancel)
    assert cached_encoder.call_count == 1

    cached_tokens, cached_embeddings = cached_frontend.prepare(turn_two_request, cancel)
    uncached_tokens, uncached_embeddings = uncached_frontend.prepare(
        turn_two_request, cancel
    )

    assert cached_encoder.call_count == 2
    assert uncached_encoder.call_count == 2
    assert cached_tokens == uncached_tokens
    assert cached_embeddings is not None and uncached_embeddings is not None
    assert cached_embeddings.device.type == "cpu"
    assert torch.equal(cached_embeddings, uncached_embeddings)


def test_audio_cache_evicts_least_recently_used_and_skips_oversized_clip() -> None:
    # One 1280-sample clip produces 1 token x 4 float32 values = 16 bytes.
    clip_bytes = 16
    frontend, encoder = build_fake_frontend(max_audio_cache_bytes=clip_bytes * 2)
    audio_first = wav_base64_for_samples(1280, 100)
    audio_second = wav_base64_for_samples(1280, 200)
    audio_third = wav_base64_for_samples(1280, 300)
    audio_oversized = wav_base64_for_samples(1280 * 4, 400)
    cancel = threading.Event()

    for clip in (audio_first, audio_second):
        frontend.prepare(
            Completion.model_validate({"messages": [audio_message(clip)]}), cancel
        )
    assert encoder.call_count == 2
    assert frontend.audio_cache_bytes == clip_bytes * 2

    # Touch audio_first so audio_second becomes least recently used.
    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_first)]}), cancel
    )
    assert encoder.call_count == 2

    # Insert audio_third: evicts audio_second while retaining audio_first.
    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_third)]}), cancel
    )
    assert encoder.call_count == 3
    assert frontend.audio_cache_bytes == clip_bytes * 2

    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_first)]}), cancel
    )
    assert encoder.call_count == 3

    # Oversized clip (64 bytes > 32 bytes cap) must succeed without evicting warm entries.
    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_oversized)]}),
        cancel,
    )
    assert encoder.call_count == 4
    assert frontend.audio_cache_bytes == clip_bytes * 2

    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_first)]}), cancel
    )
    assert encoder.call_count == 4

    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(audio_second)]}), cancel
    )
    assert encoder.call_count == 5


def test_audio_cache_hit_still_enforces_history_sample_limit() -> None:
    frontend, encoder = build_fake_frontend()
    max_utterance_clip = wav_base64_for_samples(MAX_UTTERANCE_SAMPLES, 50)
    cancel = threading.Event()

    frontend.prepare(
        Completion.model_validate({"messages": [audio_message(max_utterance_clip)]}),
        cancel,
    )
    assert encoder.call_count == 1

    over_ten_minutes = Completion.model_validate(
        {"messages": [audio_message(max_utterance_clip) for _ in range(6)]}
    )
    with pytest.raises(ValueError, match="audio history exceeds 10 minutes"):
        frontend.prepare(over_ten_minutes, cancel)
    assert encoder.call_count == 1


@pytest.mark.parametrize(
    ("speech", "expected_prefix", "expected_blocked"),
    [
        ("Hello world", "Hello world", False),
        ("Hello   ", "Hello", False),
        ("Sure <", "Sure", False),
        ("Sure <to", "Sure", False),
        ("Sure < 5", "Sure < 5", False),
        ("Sure <tool", "", True),
        ("Sure <|im_end|>", "", True),
    ],
)
def test_incremental_speech_stream_holds_partial_tags_and_blocks_unspeakable_markers(
    speech: str, expected_prefix: str, expected_blocked: bool
) -> None:
    stream = IncrementalSpeechStream(FakeTokenizer(), enable_thinking=False)
    delta = stream.push_text(speech)
    assert (delta, stream.blocked) == (expected_prefix, expected_blocked)


def test_incremental_speech_stream_handles_split_think_tag_and_split_utf8() -> None:
    utf8_bytes = "你好".encode("utf-8")
    id_to_bytes = {
        1: b"<think> plan </th",
        2: b"ink>   ",
        3: b"Hi ",
        4: utf8_bytes[:2],
        5: utf8_bytes[2:4],
        6: utf8_bytes[4:],
    }
    tokenizer = FakeTokenizer(id_to_bytes=id_to_bytes)
    stream = IncrementalSpeechStream(tokenizer, enable_thinking=True)
    deltas = [stream.push_tokens([token_id]) for token_id in range(1, 7)]
    assert deltas == ["", "", "Hi", "", "", " 你好"]
    assert "".join(deltas) == "Hi 你好"
    assert not stream.blocked
    assert max(tokenizer.decode_call_lengths) == 3


def test_scheduler_streaming_flushes_trailing_less_than_at_eos() -> None:
    frontend, _ = build_fake_frontend(
        enable_thinking=False, id_to_piece={1: "Sure", 2: " <"}
    )
    tokenizer_manager = FakeStreamingTokenizerManager(
        chunks=[
            {
                "output_ids": [1],
                "meta_info": {
                    "finish_reason": None,
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                },
            },
            {
                "output_ids": [1, 2, EOS_TOKEN_ID],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                },
            },
        ],
        incremental_streaming_output=False,
    )
    scheduler, outbox = build_fake_scheduler(frontend, tokenizer_manager)
    payload = StagePayload(
        request_id="req-trailing-lt",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": True, "max_tokens": 32},
        ),
        data=None,
    )

    try:
        result = asyncio.run(scheduler.complete(payload))
    finally:
        scheduler.encoder_pool.shutdown(wait=True)

    streamed_deltas = [message.data["text"] for message in drain_outbox(outbox)]
    assert streamed_deltas == ["Sure", " <"]
    assert "".join(streamed_deltas) == result.data["text"] == "Sure <"


def test_scheduler_streaming_decodes_incrementally_across_2048_tokens() -> None:
    token_count = 2048
    id_to_piece = {1: "a", 2: " b"}
    frontend, _ = build_fake_frontend(enable_thinking=False, id_to_piece=id_to_piece)
    sequence = [1 if index % 2 == 0 else 2 for index in range(token_count)]
    chunks = [
        {
            "output_ids": sequence[: index + 1],
            "meta_info": {
                "finish_reason": (
                    {"type": "length"} if index == token_count - 1 else None
                ),
                "prompt_tokens": 10,
                "completion_tokens": index + 1,
            },
        }
        for index in range(token_count)
    ]
    tokenizer_manager = FakeStreamingTokenizerManager(
        chunks=chunks, incremental_streaming_output=False
    )
    scheduler, outbox = build_fake_scheduler(frontend, tokenizer_manager)
    payload = StagePayload(
        request_id="req-long-stream",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": True, "max_tokens": token_count},
        ),
        data=None,
    )

    try:
        result = asyncio.run(scheduler.complete(payload))
    finally:
        scheduler.encoder_pool.shutdown(wait=True)

    streamed_deltas = [message.data["text"] for message in drain_outbox(outbox)]
    assert "".join(streamed_deltas) == result.data["text"]
    assert result.data["finish_reason"] == "length"
    streaming_decode_lengths = frontend.tokenizer.decode_call_lengths[:-1]
    assert len(streaming_decode_lengths) == token_count
    assert max(streaming_decode_lengths) == 1
    assert sum(streaming_decode_lengths) == token_count


@pytest.mark.parametrize("is_incremental", [False, True])
def test_scheduler_streams_spoken_deltas_after_think_tag_in_both_sglang_modes(
    is_incremental: bool,
) -> None:
    id_to_piece = {
        1: "<think>",
        2: " plan",
        3: "</think>",
        4: " Sure",
        5: " <",
        6: " 5",
    }
    frontend, _ = build_fake_frontend(enable_thinking=True, id_to_piece=id_to_piece)
    step_tokens = [[1], [2], [3], [4], [5], [6, EOS_TOKEN_ID]]
    chunks: list[dict[str, object]] = []
    cumulative: list[int] = []
    for index, new_tokens in enumerate(step_tokens):
        cumulative.extend(new_tokens)
        is_last = index == len(step_tokens) - 1
        chunks.append(
            {
                "output_ids": list(new_tokens) if is_incremental else list(cumulative),
                "meta_info": {
                    "finish_reason": {"type": "stop"} if is_last else None,
                    "prompt_tokens": 12,
                    "completion_tokens": len(cumulative),
                },
            }
        )
    tokenizer_manager = FakeStreamingTokenizerManager(
        chunks=chunks, incremental_streaming_output=is_incremental
    )
    scheduler, outbox = build_fake_scheduler(frontend, tokenizer_manager)
    payload = StagePayload(
        request_id="req-stream",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": True, "max_tokens": 32},
        ),
        data=None,
    )

    try:
        result = asyncio.run(scheduler.complete(payload))
    finally:
        scheduler.encoder_pool.shutdown(wait=True)

    streamed = drain_outbox(outbox)
    assert all(message.type == "stream" for message in streamed)
    streamed_deltas = [message.data["text"] for message in streamed]
    assert tokenizer_manager.received_inputs[0].stream is True
    assert streamed_deltas == ["Sure", " < 5"]
    assert "".join(streamed_deltas) == result.data["text"] == "Sure < 5"
    assert result.data["finish_reason"] == "stop"


def test_scheduler_streaming_stops_before_unspeakable_marker_and_preserves_non_streaming() -> (
    None
):
    id_to_piece = {
        1: "Hello",
        2: " <to",
        3: "ol>",
        4: "arg",
    }
    frontend, _ = build_fake_frontend(enable_thinking=False, id_to_piece=id_to_piece)
    streaming_chunks = [
        {
            "output_ids": [1],
            "meta_info": {
                "finish_reason": None,
                "prompt_tokens": 10,
                "completion_tokens": 1,
            },
        },
        {
            "output_ids": [1, 2],
            "meta_info": {
                "finish_reason": None,
                "prompt_tokens": 10,
                "completion_tokens": 2,
            },
        },
        {
            "output_ids": [1, 2, 3, 4, EOS_TOKEN_ID],
            "meta_info": {
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 10,
                "completion_tokens": 5,
            },
        },
    ]
    streaming_manager = FakeStreamingTokenizerManager(
        chunks=streaming_chunks, incremental_streaming_output=False
    )
    streaming_scheduler, streaming_outbox = build_fake_scheduler(
        frontend, streaming_manager
    )
    streaming_payload = StagePayload(
        request_id="req-blocked",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": True, "max_tokens": 32},
        ),
        data=None,
    )
    try:
        streaming_result = asyncio.run(streaming_scheduler.complete(streaming_payload))
    finally:
        streaming_scheduler.encoder_pool.shutdown(wait=True)

    assert [message.data["text"] for message in drain_outbox(streaming_outbox)] == [
        "Hello"
    ]
    assert streaming_result.data["text"] == ""

    non_streaming_manager = FakeStreamingTokenizerManager(
        chunks=[
            {
                "output_ids": [1, EOS_TOKEN_ID],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                },
            }
        ],
        incremental_streaming_output=False,
    )
    non_streaming_scheduler, non_streaming_outbox = build_fake_scheduler(
        frontend, non_streaming_manager
    )
    non_streaming_payload = StagePayload(
        request_id="req-non-stream",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": False, "max_tokens": 32},
        ),
        data=None,
    )
    try:
        non_streaming_result = asyncio.run(
            non_streaming_scheduler.complete(non_streaming_payload)
        )
    finally:
        non_streaming_scheduler.encoder_pool.shutdown(wait=True)

    assert non_streaming_manager.received_inputs[0].stream is False
    assert drain_outbox(non_streaming_outbox) == []
    assert non_streaming_result.data["text"] == "Hello"


def test_scheduler_streaming_aborts_request_on_mid_stream_error() -> None:
    frontend, _ = build_fake_frontend(enable_thinking=False, id_to_piece={1: "Hello"})
    tokenizer_manager = FakeStreamingTokenizerManager(
        chunks=[
            {
                "output_ids": [1],
                "meta_info": {
                    "finish_reason": None,
                    "prompt_tokens": 10,
                    "completion_tokens": 1,
                },
            }
        ],
        incremental_streaming_output=False,
        fail_after_chunk=0,
    )
    scheduler, _ = build_fake_scheduler(frontend, tokenizer_manager)
    payload = StagePayload(
        request_id="req-abort",
        request=OmniRequest(
            inputs=[{"role": "user", "content": "hi"}],
            params={"stream": True, "max_tokens": 32},
        ),
        data=None,
    )

    try:
        with pytest.raises(RuntimeError, match="simulated mid-stream failure"):
            asyncio.run(scheduler.complete(payload))
    finally:
        scheduler.encoder_pool.shutdown(wait=True)

    assert tokenizer_manager.aborted_request_ids == ["req-abort"]
