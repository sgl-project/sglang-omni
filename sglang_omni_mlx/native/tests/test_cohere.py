# SPDX-License-Identifier: Apache-2.0
"""cohere_transcribe_server on a small checkpoint that writes the same words for every chunk.

The decoder's attention copies the prompt's language token to every position,
where it gives that language's word; a word's own successor outweighs it: w0 to
w7, then the end of text. What a request returns therefore shows how many
chunks it was cut into, the language its prompt named and the budget its chunks
had.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from checkpoint_files import write_safetensors, write_sentencepiece_model
from native_server import EXIT_TIMEOUT_SECONDS, SupervisedServer, sse_payloads, tone_wav
from test_cohere2 import CHUNK_TOKEN_COUNT, CHUNK_WORDS, LANGUAGES

LANGUAGE_TOKENS = [f"<|{language}|>" for language in LANGUAGES]
PROMPT_END = "<|nodiarize|>"
SPECIAL_TOKENS = [
    "<unk>",
    "<|endoftext|>",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|emo:undefined|>",
    "<|pnc|>",
    "<|noitn|>",
    "<|notimestamp|>",
    PROMPT_END,
    *LANGUAGE_TOKENS,
]
# One quantization group, so the decoder is quantized as the released one is.
DECODER_WIDTH = 64
VOCABULARY = [*SPECIAL_TOKENS, *(f"▁{word}" for word in (*LANGUAGES, *CHUNK_WORDS))]
VOCABULARY += [f"unused{index}" for index in range(DECODER_WIDTH - len(VOCABULARY))]
TOKEN_IDS = {token: index for index, token in enumerate(VOCABULARY)}
PROMPT_LENGTH = 9
# Room for one chunk's tokens and their end after the prompt.
MAX_POSITIONS = PROMPT_LENGTH + CHUNK_TOKEN_COUNT + 1
ENCODER_WIDTH = 8
SUBSAMPLING_CHANNELS = 2
MEL_BINS = 128


def write_checkpoint(directory: Path) -> None:
    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cohere_asr",
                "encoder": {
                    "d_model": ENCODER_WIDTH,
                    "n_heads": 2,
                    "n_layers": 0,
                    "conv_kernel_size": 9,
                    "pos_emb_max_len": 5000,
                    "feat_in": MEL_BINS,
                },
                "transf_decoder": {
                    "config_dict": {
                        "hidden_size": DECODER_WIDTH,
                        "num_attention_heads": 4,
                        "num_layers": 1,
                        "max_sequence_length": MAX_POSITIONS,
                    }
                },
            }
        )
    )
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    str(TOKEN_IDS[token]): {"content": token}
                    for token in SPECIAL_TOKENS
                }
            }
        )
    )
    write_sentencepiece_model(directory / "tokenizer.model", VOCABULARY)

    tensors: dict[str, tuple[list[int], list[float]]] = {}

    def constant(name: str, value: float, *shape: int) -> None:
        tensors[name] = (list(shape), [value] * math.prod(shape))

    def decoder_matrix(
        name: str, entries: dict[tuple[int, int], float], rows: int = DECODER_WIDTH
    ) -> None:
        """A [rows, DECODER_WIDTH] weight that is zero outside entries, and its zero bias."""
        values = [0.0] * (rows * DECODER_WIDTH)
        for (row, column), value in entries.items():
            values[row * DECODER_WIDTH + column] = value
        tensors[f"{name}.weight"] = ([rows, DECODER_WIDTH], values)
        constant(f"{name}.bias", 0, rows)

    subsampling = "encoder.subsampling."
    for index, shape in (
        (0, (1, 3, 3)),
        (2, (1, 3, 3)),
        (3, (SUBSAMPLING_CHANNELS, 1, 1)),
        (5, (1, 3, 3)),
        (6, (SUBSAMPLING_CHANNELS, 1, 1)),
    ):
        convolution = f"{subsampling}conv.{index}"
        constant(f"{convolution}.weight", 0.1, SUBSAMPLING_CHANNELS, *shape)
        constant(f"{convolution}.bias", 0, SUBSAMPLING_CHANNELS)
    subsampled_width = SUBSAMPLING_CHANNELS * MEL_BINS // 8
    constant(f"{subsampling}out.weight", 0.1, ENCODER_WIDTH, subsampled_width)
    constant(f"{subsampling}out.bias", 0, ENCODER_WIDTH)
    constant("bridge_proj.weight", 0.1, DECODER_WIDTH, ENCODER_WIDTH)
    constant("bridge_proj.bias", 0, DECODER_WIDTH)

    diagonal = {(index, index): 1.0 for index in range(DECODER_WIDTH)}
    # Large enough to leave no trace of the position added to it.
    tensors["decoder.embedding.token_embedding.weight"] = (
        [DECODER_WIDTH, DECODER_WIDTH],
        [
            100.0 * (row == column)
            for row in range(DECODER_WIDTH)
            for column in range(DECODER_WIDTH)
        ],
    )
    layer = "decoder.core.layers.0"
    for norm in (
        "decoder.embedding.layer_norm",
        f"{layer}.layer_norm_1",
        f"{layer}.layer_norm_2",
        f"{layer}.layer_norm_3",
        "decoder.core.final_layer_norm",
    ):
        constant(f"{norm}.weight", 1, DECODER_WIDTH)
        constant(f"{norm}.bias", 0, DECODER_WIDTH)
    # Zero queries and keys attend evenly; only language tokens have a value.
    decoder_matrix(
        f"{layer}.first_sub_layer.qkv_proj",
        {
            (2 * DECODER_WIDTH + TOKEN_IDS[token], TOKEN_IDS[token]): 1.0
            for token in LANGUAGE_TOKENS
        },
        rows=3 * DECODER_WIDTH,
    )
    decoder_matrix(f"{layer}.first_sub_layer.out_proj", diagonal)
    decoder_matrix(f"{layer}.second_sub_layer.qkv_proj", {}, rows=3 * DECODER_WIDTH)
    decoder_matrix(f"{layer}.second_sub_layer.out_proj", {})
    decoder_matrix(f"{layer}.third_sub_layer.dense_in", diagonal)
    next_tokens = {
        **{f"<|{language}|>": f"▁{language}" for language in LANGUAGES},
        **{f"▁{language}": f"▁{CHUNK_WORDS[0]}" for language in LANGUAGES},
        **{
            f"▁{word}": f"▁{following}"
            for word, following in zip(CHUNK_WORDS, CHUNK_WORDS[1:])
        },
        f"▁{CHUNK_WORDS[-1]}": "<|endoftext|>",
    }
    # Large enough for the language's share of the attention to outweigh the
    # prompt's last token.
    decoder_matrix(
        f"{layer}.third_sub_layer.dense_out",
        {
            (TOKEN_IDS[following], TOKEN_IDS[token]): 100.0
            for token, following in next_tokens.items()
        },
    )
    decoder_matrix("lm_head", diagonal)
    write_safetensors(directory / "model.safetensors", tensors)


@pytest.fixture(scope="module")
def cohere_server(
    runtime_bin: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[SupervisedServer]:
    checkpoint = tmp_path_factory.mktemp("cohere") / "checkpoint"
    write_checkpoint(checkpoint)
    server = SupervisedServer(
        runtime_bin / "cohere_transcribe_server", "cohere_transcribe", checkpoint
    )
    yield server
    server.stop()


def transcribe(
    server: SupervisedServer, fields: dict[str, str], seconds: int
) -> tuple[str, dict[str, object]]:
    """The text and the generation metadata."""
    response = server.post_form(
        {**fields, "stream": "true", "include_generation_metadata": "true"},
        tone_wav(seconds),
    )
    done = json.loads(sse_payloads(response.body)[0])
    return done["text"], done["generation_metadata"]


@pytest.mark.parametrize(("seconds", "chunk_count"), [(35, 1), (36, 2), (80, 3)])
def test_long_audio_is_transcribed_to_its_end_by_default(
    cohere_server: SupervisedServer, seconds: int, chunk_count: int
) -> None:
    text, metadata = transcribe(cohere_server, {}, seconds)
    assert text.split("\n") == [" ".join(("en", *CHUNK_WORDS))] * chunk_count
    assert metadata["generated_token_count"] == chunk_count * CHUNK_TOKEN_COUNT
    assert metadata["finish_reason"] == "stop"


def test_a_token_budget_is_one_for_all_chunks(cohere_server: SupervisedServer) -> None:
    fields = {"max_new_tokens": str(CHUNK_TOKEN_COUNT + 3)}
    text, metadata = transcribe(cohere_server, fields, 80)
    assert text.split("\n") == [" ".join(("en", *CHUNK_WORDS)), "en w0 w1"]
    assert metadata["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("language", "prompt_language"),
    [
        *((language, language) for language in LANGUAGES),
        ("zh-CN", "zh"),
        ("zh_TW", "zh"),
        ("cn", "zh"),
        (" FR-fr ", "fr"),
        ("Chinese", "zh"),
        ("", "en"),
    ],
)
def test_a_language_reaches_the_prompt(
    cohere_server: SupervisedServer, language: str, prompt_language: str
) -> None:
    text, metadata = transcribe(cohere_server, {"language": language}, 1)
    assert text.split()[0] == prompt_language
    assert metadata["language"] == prompt_language


@pytest.mark.parametrize("language", ["xx", "yue", "auto", "-"])
def test_a_language_the_model_does_not_take_gets_400(
    cohere_server: SupervisedServer, language: str
) -> None:
    response = cohere_server.post_form({"language": language}, tone_wav(1))
    assert response.status == 400
    assert f"Unsupported language: '{language}'" in response.json()["detail"]


def test_the_cli_refuses_a_language_before_loading(
    runtime_bin: Path, tmp_path: Path
) -> None:
    completed = subprocess.run(
        [
            str(runtime_bin / "cohere_transcribe"),
            "--model-path",
            str(tmp_path),
            "--language",
            "xx",
        ],
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 2
    assert "Unsupported language: 'xx'" in completed.stderr
