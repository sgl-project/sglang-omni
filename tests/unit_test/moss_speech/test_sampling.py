# SPDX-License-Identifier: Apache-2.0
"""Batched sampling, modality transitions, and request termination."""

from types import SimpleNamespace

import pytest
import torch
from transformers import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from sglang_omni.models.moss_speech.fsm import (
    IM_END,
    MODE_AUDIO,
    MODE_TEXT,
    TEXT_ENDOFTEXT,
    Mode,
    initial_mode,
    next_mode,
)
from sglang_omni.models.moss_speech.hf_config import MossSpeechConfig
from sglang_omni.models.moss_speech.model_runner import MossSpeechModelRunner
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechSGLangRequestData,
    MossSpeechState,
    build_result,
    build_sglang_moss_request,
    extract_output_codes,
    preprocess_request,
)
from sglang_omni.models.moss_speech.sampling import MossSamplingParams, sample_tokens
from sglang_omni.models.moss_speech.sglang_model import MossSpeechModelOutput
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.types import SchedulerRequest
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.moss_speech import (
    AUDIO_PAD,
    AUDIO_VOCAB,
    EOSP,
    MODALITY_PAD,
    SOSP,
    SPEECH_CONFIG,
    TEXT_VOCAB,
    TextTokenizer,
    make_codec,
)


@pytest.mark.parametrize(
    "top_p,top_k,temperature",
    [(1.0, -1, 1.0), (0.8, -1, 0.7), (1.0, 3, 1.3), (0.7, 4, 0.6)],
)
def test_batched_filters_match_transformers(
    top_p: float, top_k: int, temperature: float
) -> None:
    """The batch also holds a greedy row and an unfiltered row, which must not change the filters."""
    generator = torch.Generator().manual_seed(5)
    logits = torch.randn(3, 12, generator=generator)
    seen_tokens = torch.zeros(3, 12, dtype=torch.bool)
    seen_tokens[:, [0, 1, 4]] = True
    warpers = LogitsProcessorList(
        [
            RepetitionPenaltyLogitsProcessor(1.7),
            TemperatureLogitsWarper(temperature),
            TopKLogitsWarper(top_k if top_k > 0 else 12),
            TopPLogitsWarper(top_p),
        ]
    )
    expected = warpers(torch.tensor([[0, 1, 1, 4]]), logits[:1].clone()).softmax(-1)
    parameters = [
        MossSamplingParams(
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=1.7,
        ),
        MossSamplingParams(),
        MossSamplingParams(do_sample=True),
    ]
    for _ in range(50):
        noise = torch.empty(3, 12).exponential_(generator=generator)
        tokens = sample_tokens(logits, seen_tokens, parameters, noise)
        assert tokens[0] == (expected / noise[:1]).argmax()
        assert tokens[1] == logits[1].argmax()
        assert tokens[2] == (logits[2].softmax(-1) / noise[2]).argmax()


@pytest.mark.parametrize(
    "prompt_row,current_mode,last_row,expected_mode",
    [
        ((MODALITY_PAD, AUDIO_PAD), MODE_TEXT, (SOSP, 7), MODE_AUDIO),
        ((MODALITY_PAD, 7), MODE_AUDIO, (10, EOSP), MODE_TEXT),
        ((SOSP, AUDIO_PAD), MODE_TEXT, (SOSP, EOSP), MODE_TEXT),
        ((12, AUDIO_PAD), MODE_TEXT, (10, 7), MODE_TEXT),
        ((MODALITY_PAD, 7), MODE_AUDIO, (SOSP, 7), MODE_AUDIO),
    ],
)
def test_modality_transitions_keep_audio_end_precedence(
    prompt_row: tuple[int, int],
    current_mode: Mode,
    last_row: tuple[int, int],
    expected_mode: Mode,
) -> None:
    """A row containing both SOSP and EOSP must finish in text mode."""
    assert (
        initial_mode(torch.tensor([prompt_row]), config=SPEECH_CONFIG) == current_mode
    )
    assert next_mode(last_row, current_mode, config=SPEECH_CONFIG) == expected_mode


def test_custom_checkpoint_tokens_follow_the_request_through_sampling() -> None:
    config = MossSpeechConfig(
        vocab_size=152000,
        audio_vocab_size=64,
        modality_pad_token_id=151700,
        audio_pad_token_id=12,
        sosp_token_id=151701,
        eosp_token_id=32,
    )
    payload = StagePayload(
        "custom-tokens",
        OmniRequest(
            inputs=[{"role": "user", "content": "Hello"}], params={"temperature": 0}
        ),
        {},
    )
    prepared = preprocess_request(payload, TextTokenizer(), make_codec(), config=config)
    native = build_sglang_moss_request(prepared, config=config)
    assert native.req.vocab_size == 152000
    assert torch.all(native.prompt_rows[:, 1] == 12)
    native.output_rows = [(151701, 12)]
    request = SchedulerRequest(request_id=payload.request_id, data=native)
    runner = object.__new__(MossSpeechModelRunner)
    runner.model = SimpleNamespace(config=config)
    text_logits = torch.zeros(1, config.vocab_size)
    audio_logits = torch.zeros(1, config.audio_vocab_size)
    audio_logits[0, 40] = 100
    output = MossSpeechModelOutput(
        next_token_logits=text_logits,
        text_logits=text_logits,
        audio_logits=audio_logits,
    )
    for token in (7, 32):
        audio_logits[0, token] = token
        selected = runner.sample_next_token_ids(output, None, None, [request])
        assert selected.tolist() == [token]
        assert native.output_rows[-1] == (151700, token)
    result = MossSpeechState.from_dict(build_result(native, config=config).data)
    assert result.audio_codes == [7]
    assert result.output_text_token_ids == [151701]


@pytest.mark.parametrize("neighbor_top_k", [3, 5, 40, -1])
def test_ties_at_the_top_k_cutoff_keep_the_lowest_tokens(neighbor_top_k: int) -> None:
    """Another request's top_k once decided which of the tied tokens stayed."""
    generator = torch.Generator().manual_seed(3)
    parameters = [
        MossSamplingParams(do_sample=True, top_k=top_k) for top_k in (3, neighbor_top_k)
    ]
    for _ in range(100):
        # BF16 logits tie often; whole numbers make most cutoffs a tie.
        logits = torch.randn(1, 64, generator=generator).round().repeat(2, 1)
        noise = torch.empty(2, 64).exponential_(generator=generator)
        kept = sorted(range(64), key=lambda token: (-logits[0, token], token))[:3]
        draws = logits[0, kept].softmax(-1) / noise[0, kept]
        tokens = sample_tokens(
            logits, torch.zeros(2, 64, dtype=torch.bool), parameters, noise
        )
        assert tokens[0] == kept[draws.argmax()]


def test_sampled_rows_do_not_depend_on_other_requests() -> None:
    """A seeded reply must repeat whichever requests share its batch."""
    runner = object.__new__(MossSpeechModelRunner)
    runner.model = SimpleNamespace(
        config=MossSpeechConfig(
            vocab_size=64,
            audio_vocab_size=32,
            modality_pad_token_id=60,
            audio_pad_token_id=30,
            sosp_token_id=61,
            eosp_token_id=20,
        )
    )

    def make_request(seed: int, top_k: int) -> SchedulerRequest:
        return SchedulerRequest(
            request_id=str(seed),
            data=MossSpeechSGLangRequestData(
                prompt_rows=torch.tensor([[1, 30], [2, 30]]),
                effective_seed=seed,
                params=MossSamplingParams(
                    do_sample=True, top_k=top_k, repetition_penalty=1.3
                ),
            ),
        )

    def generate(batches: list[list[SchedulerRequest]]) -> None:
        logits_generator = torch.Generator().manual_seed(11)
        for requests in batches:
            text_logits = torch.randn(1, 64, generator=logits_generator)
            audio_logits = torch.randn(1, 32, generator=logits_generator)
            # The decode graph returns more rows than the batch holds.
            output = MossSpeechModelOutput(
                next_token_logits=None,
                text_logits=text_logits.repeat(4, 1),
                audio_logits=audio_logits.repeat(4, 1),
            )
            runner.sample_next_token_ids(output, None, None, requests)

    alone, shared, neighbor = (
        make_request(7, 5),
        make_request(7, 5),
        make_request(8, -1),
    )
    generate([[alone]] * 6)
    generate([[shared], [neighbor, shared], [shared, neighbor]] * 2)
    assert alone.data.output_rows == shared.data.output_rows
    assert len({row for row in alone.data.output_rows}) > 1
    # The repetition penalty covers the prompt and every reply token of each channel.
    text_history, audio_history = zip(
        *shared.data.prompt_rows.tolist(), *shared.data.output_rows
    )
    seen_text, seen_audio = shared.data.seen_tokens.split([64, 32])
    assert set(seen_text.nonzero().flatten().tolist()) == set(text_history)
    assert set(seen_audio.nonzero().flatten().tolist()) == set(audio_history)


def assert_request_rng_preserves_torch_seed(device: torch.device, seed: int) -> None:
    request = MossSpeechSGLangRequestData(
        prompt_rows=torch.tensor([[1, AUDIO_PAD]]), effective_seed=seed
    )
    expected = torch.Generator(device=device).manual_seed(seed)
    actual = MossSpeechModelRunner.generator_for(request, device)
    assert actual.initial_seed() == expected.initial_seed()
    torch.testing.assert_close(
        torch.rand(16, generator=actual, device=device),
        torch.rand(16, generator=expected, device=device),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("seed", [-1, 2**63 + 7])
def test_request_rng_accepts_the_full_torch_seed_range(seed: int) -> None:
    """The accepted 64-bit seed was truncated before reaching the request generator."""
    assert_request_rng_preserves_torch_seed(torch.device("cpu"), seed)


@pytest.mark.accelerator
@pytest.mark.parametrize("seed", [-1, 2**63 + 7])
def test_cuda_request_rng_accepts_the_full_torch_seed_range(seed: int) -> None:
    require_cuda()
    assert_request_rng_preserves_torch_seed(torch.device("cuda", 0), seed)


@pytest.mark.parametrize(
    "natural_audio_end,expected_codes", [(True, 511), (False, 512)]
)
def test_terminal_audio_preserves_last_valid_code_at_length_boundary(
    natural_audio_end: bool, expected_codes: int
) -> None:
    terminal_code = EOSP if natural_audio_end else 123
    rows = [(MODALITY_PAD, index % 100) for index in range(511)] + [
        (MODALITY_PAD, terminal_code)
    ]
    codes = extract_output_codes(rows, config=SPEECH_CONFIG)
    assert len(codes) == expected_codes
    assert codes[-1] == (10 if natural_audio_end else 123)


@pytest.mark.parametrize(
    "terminal_token,termination",
    [(IM_END, "stop"), (TEXT_ENDOFTEXT, "stop"), (8, "length"), (EOSP, "length")],
)
def test_sampled_tokens_use_engine_termination_state(
    terminal_token: int, termination: str
) -> None:
    payload = StagePayload(
        "termination",
        OmniRequest(
            inputs=[{"role": "user", "content": "Hello"}],
            params={"max_new_tokens": 4 if termination == "stop" else 2},
        ),
        {},
    )
    native = build_sglang_moss_request(
        preprocess_request(
            payload, TextTokenizer(), make_codec(), config=SPEECH_CONFIG
        ),
        config=SPEECH_CONFIG,
    )
    request = SchedulerRequest(request_id=payload.request_id, data=native)
    runner = object.__new__(MossSpeechModelRunner)
    runner.model = SimpleNamespace(config=SPEECH_CONFIG)
    for index, token in enumerate((7, terminal_token)):
        text_logits = torch.full((1, TEXT_VOCAB), -10.0)
        text_logits[0, token] = 10.0
        output = MossSpeechModelOutput(
            next_token_logits=text_logits,
            text_logits=text_logits,
            audio_logits=torch.zeros(1, AUDIO_VOCAB),
        )
        selected = runner.sample_next_token_ids(output, None, None, [request])
        native.req.output_ids.append(int(selected[0]))
        native.req.update_finish_state()
        assert native.req.finished() is (index == 1)
    native.finish_reason = native.req.finished_reason.to_json()["type"]
    result = MossSpeechState.from_dict(build_result(native, config=SPEECH_CONFIG).data)
    assert result.finish_reason == termination
    assert result.completion_token_count == 2
