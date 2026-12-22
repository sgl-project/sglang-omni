# SPDX-License-Identifier: Apache-2.0
"""Reference attention and alignment tests without downloading a checkpoint."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import WhisperConfig
from transformers import WhisperForConditionalGeneration as ReferenceWhisper

from sglang_omni.models.whisper_asr import sglang_model
from sglang_omni.models.whisper_asr.request_builders import WordAlignmentUnavailable
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import BeamHypothesis, TranscriptWord

try:
    from sglang_omni.models.whisper_asr import word_timestamps
except WordAlignmentUnavailable as error:
    pytest.skip(str(error), allow_module_level=True)


def unfinished_result(count: int) -> StagePayload:
    return StagePayload(
        request_id="transcription",
        request=OmniRequest(inputs={}),
        data={"n_best": [{"score": -rank} for rank in range(count)]},
    )


def finish_words(
    alignment: word_timestamps.BeamWordAlignment,
) -> list[list[TranscriptWord]]:
    alignment.wait_for_copy()
    entries = alignment.finish().data["n_best"]
    assert [entry["score"] for entry in entries] == [
        -rank for rank in range(len(entries))
    ]
    return [entry["words"] for entry in entries]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA required"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("previous_context", [[], [4, 11, 13]])
def test_padded_beam_attention_matches_individual_reference_decodes(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    previous_context: list[int],
) -> None:
    """Including prompt rows in normalization shifts the alignment of later words."""
    torch.manual_seed(71)
    config = WhisperConfig(
        d_model=128,
        encoder_layers=1,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=256,
        decoder_ffn_dim=256,
        vocab_size=32,
        max_source_positions=8,
        max_target_positions=12,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=3,
        attn_implementation="eager",
    )
    reference = ReferenceWhisper(config).eval()
    monkeypatch.setattr(sglang_model, "LogitsProcessor", lambda config: None)
    model = sglang_model.WhisperForConditionalGeneration(config).eval()
    model.load_weights(reference.state_dict().items())
    encoder = torch.randn(8, config.d_model)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype)
    sequences = [
        previous_context + [3, 5, 7, 9, 2],
        previous_context + [3, 5, 7, 15, 17, 19, 2],
    ]
    heads = [[0, 1], [1, 0]]
    matrices = word_timestamps.alignment_matrices(
        model.model.decoder,
        encoder.to(device=device, dtype=dtype),
        sequences,
        heads,
        frame_count=6,
        median_filter_width=3,
        start_of_transcript_position=len(previous_context),
        normalization_rows={},
    )
    for matrix, tokens in zip(matrices, sequences, strict=True):
        attention = reference.model.decoder(
            input_ids=torch.tensor([tokens]),
            encoder_hidden_states=encoder.unsqueeze(0),
            use_cache=False,
            output_attentions=True,
            return_dict=True,
        ).cross_attentions
        start_of_transcript = tokens.index(config.decoder_start_token_id)
        weights = torch.stack(
            [
                attention[layer][0, head, start_of_transcript:, :6]
                for layer, head in heads
            ]
        )
        weights = weights / weights.sum(dim=-1, keepdim=True)
        deviation, mean = torch.std_mean(weights, dim=1, unbiased=False, keepdim=True)
        normalized = (weights - mean) / deviation
        padded = torch.nn.functional.pad(normalized, (1, 1), mode="reflect")
        expected = padded.unfold(-1, 3, 1).median(dim=-1).values.mean(dim=0)
        tolerance = 0.02 if device == "cuda" else 2e-4
        torch.testing.assert_close(
            matrix.cpu(), expected, atol=tolerance, rtol=tolerance
        )


def fixed_attention_decoder(query: torch.Tensor, scaling: float) -> SimpleNamespace:
    """Give each token a fixed query so unrelated rows cannot change the word logits."""
    self_attention = SimpleNamespace(
        num_heads=1,
        qkv_proj=lambda states: states.repeat(1, 3),
        out_proj=torch.zeros_like,
    )
    cross_attention = SimpleNamespace(
        q_proj=lambda states: states,
        kv_proj=lambda encoder: encoder.repeat(1, 2),
        scaling=scaling,
    )
    layer = SimpleNamespace(
        self_attn=self_attention,
        encoder_attn=cross_attention,
        self_attn_layer_norm=lambda states: states,
        encoder_attn_layer_norm=lambda states: states,
    )
    return SimpleNamespace(
        layers=[layer],
        embed_positions=SimpleNamespace(num_embeddings=12),
        embed_input_ids=lambda tokens, positions: query[tokens],
    )


def test_large_half_precision_products_keep_alignment_finite() -> None:
    """The dot product exceeds FP16 even though each scaled logit fits."""
    query = torch.full((2, 64), 40.0, dtype=torch.float16)
    query[1, 0] = 39.0
    key = query.clone()
    key[1, 0] = 39.5
    assert torch.isinf(query @ key.T).all()
    assert torch.isfinite((query.float() @ key.float().T / 8).half()).all()
    decoder = fixed_attention_decoder(query, scaling=1 / 8)
    (matrix,) = word_timestamps.alignment_matrices(
        decoder,
        key,
        [[0, 1]],
        [[0, 0]],
        frame_count=2,
        median_filter_width=1,
        start_of_transcript_position=0,
        normalization_rows={},
    )
    torch.testing.assert_close(
        matrix, torch.tensor([[1.0, -1.0], [-1.0, 1.0]]), atol=2e-4, rtol=0
    )


class WordTokenizer:
    eos_token_id = 100

    def decode(self, tokens: list[int], **kwargs: bool) -> str:
        pieces = {
            1: b" Hel",
            2: b"lo",
            3: b".",
            4: b" there",
            5: b"\xe4",
            6: b"\xb8\xad",
            7: "文".encode(),
            8: b"\n",
            9: b" ",
            10: b"world",
            11: "。".encode(),
        }
        return b"".join(pieces[token] for token in tokens).decode(errors="replace")


def hypothesis(tokens: list[int]) -> BeamHypothesis:
    return BeamHypothesis(
        token_ids=tokens,
        token_logprobs=[-0.1] * len(tokens),
        cumulative_logprob=-0.1 * len(tokens),
        score=-0.1,
        finish_reason="stop" if tokens[-1] == 100 else "length",
    )


def test_words_follow_each_path_and_exclude_prompt_stop_and_punctuation_time() -> None:
    """A blank transcript, including a newline-only beam, must have no word timings."""
    previous_context = [105, 6]
    prefix = [101, 102, 103, 104]
    prompt = previous_context + prefix
    beams = [
        hypothesis([1, 2, 3, 100]),
        hypothesis([1, 2, 4, 3]),
        hypothesis([100]),
        hypothesis([8, 100]),
    ]
    # note (zhumengzhiren): The diagonal starts at the final prompt row and advances one frame per token.
    diagonal = (
        -(torch.arange(8)[:, None] - len(prefix) + 1 - torch.arange(5)).abs().float()
    )
    with patch.object(
        word_timestamps,
        "alignment_matrices",
        return_value=[diagonal] * len(beams),
    ) as align:
        prepared = word_timestamps.prepare_beam_alignment(
            result=unfinished_result(len(beams)),
            engine_start_s=0.0,
            decoder=SimpleNamespace(embed_positions=SimpleNamespace(num_embeddings=10)),
            encoder_states=torch.zeros((8, 16)),
            tokenizer=WordTokenizer(),
            prompt_token_ids=prompt,
            start_of_transcript_position=len(previous_context),
            hypotheses=beams,
            language="en",
            audio_duration_s=0.1,
            alignment_heads=[[0, 1]],
            median_filter_width=3,
        )
    assert align.call_args.args[2] == [
        prompt + [1, 2, 3, 100],
        prompt + [1, 2, 4, 3],
        prompt + [100],
        prompt + [8, 100],
    ]
    assert align.call_args.args[4] == 5
    assert finish_words(prepared) == [
        [{"word": " Hello.", "start": 0.0, "end": 0.04}],
        [
            {"word": " Hello", "start": 0.0, "end": 0.04},
            {"word": " there.", "start": 0.04, "end": 0.06},
        ],
        [],
        [],
    ]


def align_with_long_separator(language: str, tokens: list[int]) -> list[TranscriptWord]:
    # note (zhumengzhiren): The separator after the first character spans 15 frames.
    token_per_frame = torch.tensor([0, 1] + [2] * 15 + [3, 4, 5])
    attention = -(torch.arange(7)[:, None] - token_per_frame).abs().float()
    with patch.object(word_timestamps, "alignment_matrices", return_value=[attention]):
        prepared = word_timestamps.prepare_beam_alignment(
            result=unfinished_result(1),
            engine_start_s=0.0,
            decoder=SimpleNamespace(embed_positions=SimpleNamespace(num_embeddings=7)),
            encoder_states=torch.zeros((20, 16)),
            tokenizer=WordTokenizer(),
            prompt_token_ids=[101],
            start_of_transcript_position=0,
            hypotheses=[hypothesis(tokens)],
            language=language,
            audio_duration_s=0.4,
            alignment_heads=[[0, 1]],
            median_filter_width=3,
        )
    return finish_words(prepared)[0]


def test_punctuation_after_newline_keeps_its_own_start() -> None:
    """The sentence stop inherited the 15 frames of the preceding newline."""
    assert align_with_long_separator("zh", [5, 6, 8, 11, 7, 100]) == [
        {"word": "中", "start": 0.0, "end": 0.04},
        {"word": "\n。", "start": 0.34, "end": 0.36},
        {"word": "文", "start": 0.36, "end": 0.38},
    ]


@pytest.mark.parametrize(
    ("language", "separator_token", "second_word"),
    [("zh", 9, " 文"), ("mandarin", 9, " 文"), ("zh", 8, "\n文")],
)
def test_word_boundaries_ignore_standalone_whitespace(
    language: str, separator_token: int, second_word: str
) -> None:
    """A space made the next word start 300 ms early and trailing whitespace got its own timestamp."""
    assert align_with_long_separator(language, [5, 6, separator_token, 7, 9, 100]) == [
        {"word": "中", "start": 0.0, "end": 0.04},
        {"word": second_word, "start": 0.34, "end": 0.36},
    ]


def test_newline_grouped_with_english_word_keeps_text_but_not_time() -> None:
    token_per_frame = torch.tensor([0, 1] + [2] * 15 + [3, 4])
    attention = -(torch.arange(6)[:, None] - token_per_frame).abs().float()
    with patch.object(word_timestamps, "alignment_matrices", return_value=[attention]):
        prepared = word_timestamps.prepare_beam_alignment(
            result=unfinished_result(1),
            engine_start_s=0.0,
            decoder=SimpleNamespace(embed_positions=SimpleNamespace(num_embeddings=6)),
            encoder_states=torch.zeros((19, 16)),
            tokenizer=WordTokenizer(),
            prompt_token_ids=[101],
            start_of_transcript_position=0,
            hypotheses=[hypothesis([1, 2, 8, 10, 100])],
            language="en",
            audio_duration_s=0.38,
            alignment_heads=[[0, 1]],
            median_filter_width=3,
        )
    assert finish_words(prepared) == [
        [
            {"word": " Hello", "start": 0.0, "end": 0.04},
            {"word": "\nworld", "start": 0.34, "end": 0.36},
        ]
    ]


def test_sub_frame_audio_keeps_multibyte_words_intact() -> None:
    with patch.object(
        word_timestamps, "alignment_matrices", return_value=[torch.zeros((5, 1))]
    ) as align:
        prepared = word_timestamps.prepare_beam_alignment(
            result=unfinished_result(1),
            engine_start_s=0.0,
            decoder=SimpleNamespace(embed_positions=SimpleNamespace(num_embeddings=10)),
            encoder_states=torch.zeros((8, 16)),
            tokenizer=WordTokenizer(),
            prompt_token_ids=[101],
            start_of_transcript_position=0,
            hypotheses=[hypothesis([5, 6, 7, 100])],
            language="zh",
            audio_duration_s=0.01,
            alignment_heads=[[0, 1]],
            median_filter_width=7,
        )
    assert align.call_args.args[4] == 1
    assert finish_words(prepared) == [
        [
            {"word": "中", "start": 0.0, "end": 0.0},
            {"word": "文", "start": 0.0, "end": 0.0},
        ]
    ]


@pytest.mark.parametrize("causal", [False, True])
def test_unused_trailing_control_does_not_shift_a_word_boundary(causal: bool) -> None:
    """Trailing timestamps changed alignment directly and through the stop token's causal attention."""
    query = torch.randn((115, 8), generator=torch.Generator().manual_seed(4))
    decoder = fixed_attention_decoder(query, scaling=1.0)
    if causal:
        decoder.layers[0].self_attn.out_proj = torch.nn.Identity()
    else:
        pass
    prepared = word_timestamps.prepare_beam_alignment(
        result=unfinished_result(2),
        engine_start_s=0.0,
        decoder=decoder,
        encoder_states=torch.eye(8),
        tokenizer=WordTokenizer(),
        prompt_token_ids=[101, 102],
        start_of_transcript_position=0,
        hypotheses=[hypothesis([1, 4, 100]), hypothesis([1, 4, 110, 100])],
        language="en",
        audio_duration_s=0.16,
        alignment_heads=[[0, 0]],
        median_filter_width=1,
    )
    torch.testing.assert_close(prepared.paths[0], prepared.paths[1])
    plain, trailing = finish_words(prepared)
    assert len(plain) == 2
    assert trailing == plain


def test_control_tokens_keep_their_decoder_positions_but_get_no_word_times() -> None:
    """Both leading and internal timestamp tokens must survive teacher forcing."""
    # note (zhumengzhiren): Rows 1 and 3 predict text, row 4 marks the end even though another timestamp follows.
    rows = torch.tensor([1, 1, 3, 3, 3, 4])
    attention = -(torch.arange(6)[:, None] - rows).abs().float()
    with patch.object(
        word_timestamps, "alignment_matrices", return_value=[attention]
    ) as replay:
        prepared = word_timestamps.prepare_beam_alignment(
            result=unfinished_result(1),
            engine_start_s=0.0,
            decoder=SimpleNamespace(embed_positions=SimpleNamespace(num_embeddings=7)),
            encoder_states=torch.zeros((6, 16)),
            tokenizer=WordTokenizer(),
            prompt_token_ids=[101],
            start_of_transcript_position=0,
            hypotheses=[hypothesis([110, 1, 111, 4, 112, 100])],
            language="en",
            audio_duration_s=0.12,
            alignment_heads=[[0, 1]],
            median_filter_width=3,
        )
    assert replay.call_args.args[2] == [[101, 110, 1, 111, 4, 100]]
    assert finish_words(prepared) == [
        [
            {"word": " Hel", "start": 0.0, "end": 0.04},
            {"word": " there", "start": 0.04, "end": 0.1},
        ]
    ]
