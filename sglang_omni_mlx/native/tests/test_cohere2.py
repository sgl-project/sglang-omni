# SPDX-License-Identifier: Apache-2.0
"""cohere2_transcribe_server on a small checkpoint that writes the same words for every chunk.

Each next token follows from the current one: the prompt's language token
gives that language's word, then w0 to w7, then the end of text. The decoder's
attention sees <|clean|> alone, and only the prompt is short enough for it to
win: clean transcripts start with clean in place of the language's word. What
a request returns therefore shows how many chunks it was cut into, the
language or mode its prompt named and the budget its chunks had.
"""

from __future__ import annotations

import io
import json
import math
import struct
import wave
from collections.abc import Iterator
from pathlib import Path

import pytest
from checkpoint_files import write_safetensors
from native_server import VOXT_SAMPLE_RATE, SupervisedServer, sse_payloads
from test_realtime_protocol import append_event, receive_event
from websockets.sync.client import connect

LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")  # fmt: skip
SPECIAL_TOKENS = [
    "<unk>",
    "<|endoftext|>",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|verbatim|>",
    "<|clean|>",
    "<|unklang|>",
    *(f"<|{language}|>" for language in LANGUAGES),
]
CHUNK_WORDS = [f"w{index}" for index in range(8)]
WORDS = ["▁", *(f"▁{word}" for word in ("detected", "clean", *LANGUAGES, *CHUNK_WORDS))]  # fmt: skip
# One quantization group, so the decoder is quantized as the released one is.
DECODER_WIDTH = 64
VOCABULARY = [*SPECIAL_TOKENS, *WORDS]
VOCABULARY += [f"unused{index}" for index in range(DECODER_WIDTH - len(VOCABULARY))]
TOKEN_IDS = {token: index for index, token in enumerate(VOCABULARY)}
CHUNK_TOKEN_COUNT = 1 + len(CHUNK_WORDS)
# Room for two chunks' tokens after the prompt.
MAX_POSITIONS = 6 + 2 * CHUNK_TOKEN_COUNT
ENCODER_WIDTH = 8
SUBSAMPLING_CHANNELS = 2
MEL_BINS = 128
HEAD_WIDTH = 16
QUERY_HEADS = 4
KEY_VALUE_HEADS = 2


def write_checkpoint(directory: Path) -> None:
    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cohere_asr_v2",
                "decoder_start_token_id": TOKEN_IDS["▁"],
                "eos_token_id": TOKEN_IDS["<|endoftext|>"],
                "tie_word_embeddings": True,
                "encoder_config": {
                    "num_mel_bins": MEL_BINS,
                    "subsampling_conv_channels": SUBSAMPLING_CHANNELS,
                    "subsampling_factor": 8,
                    "subsampling_act": "silu",
                    "hidden_size": ENCODER_WIDTH,
                    "num_attention_heads": 2,
                    "num_hidden_layers": 0,
                    "qk_norm": True,
                    "rms_norm_eps": 2**-32,
                    "rope_parameters": {"rope_theta": 10000.0},
                },
                "decoder_config": {
                    "hidden_size": DECODER_WIDTH,
                    "num_attention_heads": QUERY_HEADS,
                    "num_key_value_heads": KEY_VALUE_HEADS,
                    "head_dim": HEAD_WIDTH,
                    "num_hidden_layers": 1,
                    "max_position_embeddings": MAX_POSITIONS,
                    "vocab_size": len(VOCABULARY),
                    "rms_norm_eps": 2**-32,
                    "rope_parameters": {"rope_theta": 10000.0},
                },
            }
        )
    )
    (directory / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {"vocab": TOKEN_IDS},
                "added_tokens": [
                    {"id": TOKEN_IDS[token], "content": token, "special": True}
                    for token in SPECIAL_TOKENS
                ],
            }
        )
    )

    tensors: dict[str, tuple[list[int], list[float]]] = {}

    def constant(name: str, value: float, *shape: int) -> None:
        tensors[name] = (list(shape), [value] * math.prod(shape))

    def identity(name: str) -> None:
        tensors[name] = (
            [DECODER_WIDTH, DECODER_WIDTH],
            [
                float(row == column)
                for row in range(DECODER_WIDTH)
                for column in range(DECODER_WIDTH)
            ],
        )

    subsampling = "encoder.pre_encode.conv."
    for index, shape in (
        (0, (1, 3, 3)),
        (2, (1, 3, 3)),
        (3, (SUBSAMPLING_CHANNELS, 1, 1)),
        (5, (1, 3, 3)),
        (6, (SUBSAMPLING_CHANNELS, 1, 1)),
    ):
        constant(f"{subsampling}{index}.weight", 0.1, SUBSAMPLING_CHANNELS, *shape)
        constant(f"{subsampling}{index}.bias", 0, SUBSAMPLING_CHANNELS)
    subsampled_width = SUBSAMPLING_CHANNELS * MEL_BINS // 8
    constant("encoder.pre_encode.out.weight", 0.1, ENCODER_WIDTH, subsampled_width)
    constant("encoder.pre_encode.out.bias", 0, ENCODER_WIDTH)
    constant("encoder.final_norm.weight", 1, ENCODER_WIDTH)

    decoder = "transf_decoder._decoder."
    constant(f"{decoder}encoder_bridge.weight", 0.1, DECODER_WIDTH, ENCODER_WIDTH)
    constant(f"{decoder}encoder_bridge.bias", 0, DECODER_WIDTH)
    identity(f"{decoder}embedding.token_embedding.weight")
    constant(f"{decoder}final_norm.weight", 1, DECODER_WIDTH)
    layer = f"{decoder}layers.0"
    for norm in ("self_norm", "cross_norm", "ffn_norm"):
        constant(f"{layer}.{norm}.weight", 1, DECODER_WIDTH)
    for attention, key_value_heads in (
        ("self_attention", KEY_VALUE_HEADS),
        ("cross_attention", QUERY_HEADS),
    ):
        for projection, head_count in (
            ("q_proj", QUERY_HEADS),
            ("k_proj", key_value_heads),
            ("v_proj", key_value_heads),
        ):
            constant(
                f"{layer}.{attention}.{projection}.weight",
                0,
                head_count * HEAD_WIDTH,
                DECODER_WIDTH,
            )
        constant(f"{layer}.{attention}.o_proj.weight", 0, DECODER_WIDTH, DECODER_WIDTH)
        for norm in ("q_norm", "k_norm"):
            constant(f"{layer}.{attention}.{norm}.weight", 1, HEAD_WIDTH)
    # The attention is uniform, so <|clean|> adds its value over the number of
    # tokens: more than the current token's 1 over the prompt's 6, less over 7.
    clean = TOKEN_IDS["<|clean|>"]
    normed_value = math.sqrt(DECODER_WIDTH)
    tensors[f"{layer}.self_attention.v_proj.weight"][1][clean] = 1.0
    tensors[f"{layer}.self_attention.o_proj.weight"][1][clean * DECODER_WIDTH] = (
        6.5 / normed_value
    )
    identity(f"{layer}.ffn.gate_proj.weight")
    identity(f"{layer}.ffn.up_proj.weight")
    next_tokens = {
        "<|unklang|>": "▁detected",
        "▁detected": f"▁{CHUNK_WORDS[0]}",
        "<|clean|>": "▁clean",
        "▁clean": f"▁{CHUNK_WORDS[0]}",
    }
    for language in LANGUAGES:
        next_tokens[f"<|{language}|>"] = f"▁{language}"
        next_tokens[f"▁{language}"] = f"▁{CHUNK_WORDS[0]}"
    for word, following in zip(CHUNK_WORDS, CHUNK_WORDS[1:]):
        next_tokens[f"▁{word}"] = f"▁{following}"
    next_tokens[f"▁{CHUNK_WORDS[-1]}"] = "<|endoftext|>"
    transitions = [0.0] * DECODER_WIDTH**2
    for token, following in next_tokens.items():
        transitions[TOKEN_IDS[following] * DECODER_WIDTH + TOKEN_IDS[token]] = 1.0
    tensors[f"{layer}.ffn.down_proj.weight"] = (
        [DECODER_WIDTH, DECODER_WIDTH],
        transitions,
    )
    write_safetensors(directory / "model.safetensors", tensors)


@pytest.fixture(scope="module")
def cohere2_server(
    runtime_bin: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[SupervisedServer]:
    checkpoint = tmp_path_factory.mktemp("cohere2") / "checkpoint"
    write_checkpoint(checkpoint)
    server = SupervisedServer(
        runtime_bin / "cohere2_transcribe_server", "cohere_transcribe_2", checkpoint
    )
    yield server
    server.stop()


def tone_pcm(seconds: int) -> bytes:
    return b"".join(
        struct.pack("<h", round(3276 * math.sin(0.05 * index)))
        for index in range(seconds * VOXT_SAMPLE_RATE)
    )


def tone_wav(seconds: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(VOXT_SAMPLE_RATE)
        writer.writeframes(tone_pcm(seconds))
    return output.getvalue()


def test_long_audio_is_transcribed_to_its_end_by_default(
    cohere2_server: SupervisedServer,
) -> None:
    fields = {
        "language": "en",
        "chunk_duration": "2",
        "stream": "true",
        "include_generation_metadata": "true",
    }
    chunk_text = " ".join(("en", *CHUNK_WORDS))
    response = cohere2_server.post_form(fields, tone_wav(20))
    done = json.loads(sse_payloads(response.body)[0])
    metadata = done["generation_metadata"]
    chunk_count = len(metadata["window_texts"])
    # The chunks' tokens are more than the decoder's context holds.
    assert chunk_count >= 10
    assert metadata["window_texts"] == [chunk_text] * chunk_count
    assert done["text"] == " ".join(metadata["window_texts"])
    assert metadata["generated_token_count"] == chunk_count * CHUNK_TOKEN_COUNT
    assert metadata["finish_reason"] == "stop"

    # A request's own budget is one for all its chunks.
    response = cohere2_server.post_form(
        {**fields, "max_new_tokens": str(CHUNK_TOKEN_COUNT + 3)}, tone_wav(20)
    )
    done = json.loads(sse_payloads(response.body)[0])
    assert done["text"] == f"{chunk_text} en w0 w1"
    assert done["generation_metadata"]["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("language", "prompt_language"),
    [
        *((language, language) for language in LANGUAGES),
        ("zh-CN", "zh"),
        ("zh_TW", "zh"),
        ("cn", "zh"),
        (" EN-us ", "en"),
        ("Chinese", "zh"),
        ("", None),
        ("auto", None),
    ],
)
def test_a_language_reaches_the_prompt(
    cohere2_server: SupervisedServer, language: str, prompt_language: str | None
) -> None:
    response = cohere2_server.post_form(
        {
            "language": language,
            "stream": "true",
            "include_generation_metadata": "true",
        },
        tone_wav(1),
    )
    done = json.loads(sse_payloads(response.body)[0])
    assert done["text"].split()[0] == (prompt_language or "detected")
    assert done["generation_metadata"]["language"] == prompt_language


@pytest.mark.parametrize("language", ["xx", "yue", "English (US)", "-"])
def test_a_language_the_model_does_not_take_gets_400(
    cohere2_server: SupervisedServer, language: str
) -> None:
    response = cohere2_server.post_form({"language": language}, tone_wav(1))
    assert response.status == 400
    assert f"Unsupported language: '{language}'" in response.json()["detail"]


@pytest.mark.parametrize(
    ("transcript_mode", "first_word"), [("verbatim", "en"), ("clean", "clean")]
)
def test_a_transcript_mode_reaches_the_prompt(
    cohere2_server: SupervisedServer, transcript_mode: str, first_word: str
) -> None:
    response = cohere2_server.post_form(
        {"language": "en", "transcript_mode": transcript_mode}, tone_wav(1)
    )
    assert response.json()["text"] == " ".join((first_word, *CHUNK_WORDS))


@pytest.mark.parametrize(
    ("session", "first_word"),
    [
        ({}, "detected"),
        ({"language": "zh-CN"}, "zh"),
        ({"language": None}, "detected"),
        ({"transcript_mode": "clean"}, "clean"),
    ],
)
def test_realtime_session_fields_reach_the_prompt(
    cohere2_server: SupervisedServer, session: dict[str, object], first_word: str
) -> None:
    with connect(f"ws://127.0.0.1:{cohere2_server.port}/v1/realtime") as websocket:
        websocket.send(json.dumps({"type": "session.update", "session": session}))
        assert receive_event(websocket)["type"] == "transcription_session.updated"
        websocket.send(append_event(tone_pcm(1)))
        websocket.send(json.dumps({"type": "transcription.done"}))
        event = receive_event(websocket)
        while event["type"] != "transcription.completed":
            event = receive_event(websocket)
    assert event["text"] == " ".join((first_word, *CHUNK_WORDS))
