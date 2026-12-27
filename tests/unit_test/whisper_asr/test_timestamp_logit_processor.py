# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import (
    SuppressTokensAtBeginLogitsProcessor,
    SuppressTokensLogitsProcessor,
    WhisperTimeStampLogitsProcessor,
)

from sglang_omni.models.whisper_asr.beam_rules import WhisperBeamLogitRules
from sglang_omni.models.whisper_asr.timestamp_logit_processor import (
    WhisperTimestampLogitProcessor,
    apply_timestamp_rules,
    apply_timestamp_rules_on_device,
    timestamp_state_after,
)

EOS_TOKEN_ID = 2
TEXT_TOKEN_ID = 3
NO_TIMESTAMPS_TOKEN_ID = 5
TIMESTAMP_BEGIN_ID = NO_TIMESTAMPS_TOKEN_ID + 1
MAX_INITIAL_TIMESTAMP_INDEX = 2
PROMPT = [10, 10, 10]
VOCAB_SIZE = 12


def run_processors(
    history: list[int], logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    config = SimpleNamespace(
        eos_token_id=EOS_TOKEN_ID,
        bos_token_id=1,
        no_timestamps_token_id=NO_TIMESTAMPS_TOKEN_ID,
        max_initial_timestamp_index=MAX_INITIAL_TIMESTAMP_INDEX,
    )
    transformers_processor = WhisperTimeStampLogitsProcessor(
        config, begin_index=len(PROMPT)
    )
    transformers_scores = transformers_processor(
        torch.tensor([PROMPT + history]), logits.clone()
    )

    sglang_scores = WhisperTimestampLogitProcessor()(
        logits.clone(),
        [
            {
                "segment_timestamps": True,
                "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
                "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
                "eos_token_id": EOS_TOKEN_ID,
                "max_initial_timestamp_index": MAX_INITIAL_TIMESTAMP_INDEX,
                "__req__": SimpleNamespace(output_ids=history),
            }
        ],
    )
    return transformers_scores, sglang_scores


@pytest.mark.parametrize(
    "history",
    [
        [],
        [TIMESTAMP_BEGIN_ID],
        [TIMESTAMP_BEGIN_ID, TIMESTAMP_BEGIN_ID],
        [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID],
        [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID, TEXT_TOKEN_ID],
        [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID, TIMESTAMP_BEGIN_ID + 1],
        [
            TIMESTAMP_BEGIN_ID,
            TEXT_TOKEN_ID,
            TIMESTAMP_BEGIN_ID + 1,
            TIMESTAMP_BEGIN_ID + 1,
        ],
        [TIMESTAMP_BEGIN_ID + 2, TEXT_TOKEN_ID],
    ],
)
def test_timestamp_processor_matches_transformers_masks_and_greedy_token(
    history: list[int],
) -> None:
    generator = torch.Generator().manual_seed(100 + len(history))
    logits = torch.randn((1, VOCAB_SIZE), generator=generator)

    transformers_scores, sglang_scores = run_processors(history, logits)

    assert torch.equal(
        torch.isneginf(sglang_scores), torch.isneginf(transformers_scores)
    )
    assert (
        sglang_scores.argmax(dim=-1).item() == transformers_scores.argmax(dim=-1).item()
    )


def test_timestamp_processor_preserves_eos_after_closing_timestamp() -> None:
    history = [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID, TIMESTAMP_BEGIN_ID + 1]
    logits = torch.full((1, VOCAB_SIZE), -10.0)
    logits[0, EOS_TOKEN_ID] = 10.0

    transformers_scores, sglang_scores = run_processors(history, logits)

    assert not torch.isneginf(sglang_scores[0, EOS_TOKEN_ID])
    assert torch.equal(
        torch.isneginf(sglang_scores), torch.isneginf(transformers_scores)
    )
    assert sglang_scores.argmax(dim=-1).item() == EOS_TOKEN_ID


@pytest.mark.parametrize("timestamp_dominates", [True, False])
def test_timestamp_processor_matches_transformers_probability_rule(
    timestamp_dominates: bool,
) -> None:
    history = [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID]
    logits = torch.full((1, VOCAB_SIZE), -10.0)
    if timestamp_dominates:
        logits[0, TIMESTAMP_BEGIN_ID:] = 0.0
    else:
        logits[0, TEXT_TOKEN_ID] = 10.0

    transformers_scores, sglang_scores = run_processors(history, logits)

    assert torch.equal(
        torch.isneginf(sglang_scores), torch.isneginf(transformers_scores)
    )
    assert (
        sglang_scores.argmax(dim=-1).item() == transformers_scores.argmax(dim=-1).item()
    )
    assert (
        torch.isneginf(sglang_scores[0, :TIMESTAMP_BEGIN_ID]).all().item()
        is timestamp_dominates
    )


def test_timestamp_probability_rule_keeps_the_decision_on_device() -> None:
    """A Python branch on the probability comparison reads a scalar for every decoded row."""
    scores = torch.empty(VOCAB_SIZE, device="meta")
    apply_timestamp_rules(
        scores,
        [TIMESTAMP_BEGIN_ID, TEXT_TOKEN_ID],
        {
            "segment_timestamps": True,
            "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
            "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "max_initial_timestamp_index": MAX_INITIAL_TIMESTAMP_INDEX,
        },
    )


def test_device_timestamp_rules_match_the_per_row_rules() -> None:
    """The speculative chain masks every row from three tokens of its history; the result must not differ."""
    generator = torch.Generator().manual_seed(0)
    params = {
        "segment_timestamps": True,
        "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
        "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "max_initial_timestamp_index": MAX_INITIAL_TIMESTAMP_INDEX,
    }
    histories = []
    for _ in range(400):
        length = int(torch.randint(1, 6, (1,), generator=generator))
        histories.append(
            torch.randint(0, VOCAB_SIZE, (length,), generator=generator).tolist()
        )
    logits = torch.randn(len(histories), VOCAB_SIZE, generator=generator) * 3
    expected = logits.clone()
    for row, history in enumerate(histories):
        apply_timestamp_rules(expected[row], history, params)

    actual = logits.clone()
    apply_timestamp_rules_on_device(
        actual,
        last_token=torch.tensor([history[-1] for history in histories]),
        penultimate_token=torch.tensor(
            [
                history[-2] if len(history) > 1 else TIMESTAMP_BEGIN_ID
                for history in histories
            ]
        ),
        last_timestamp=torch.tensor(
            [
                next((t for t in reversed(history) if t >= TIMESTAMP_BEGIN_ID), -1)
                for history in histories
            ]
        ),
        params=params,
    )

    torch.testing.assert_close(actual, expected)


def test_the_rule_state_moved_one_token_at_a_time_matches_the_whole_history() -> None:
    """The speculative chain and the draft graph move a row's three tokens on the device as it drafts; they must stay the ones the device rules read from the row's whole history."""
    generator = torch.Generator().manual_seed(0)
    params = {
        "segment_timestamps": True,
        "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
        "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "max_initial_timestamp_index": MAX_INITIAL_TIMESTAMP_INDEX,
    }
    histories = torch.randint(0, VOCAB_SIZE, (400, 6), generator=generator)
    first_tokens = histories[:, 0]
    timestamp_state = (
        first_tokens,
        torch.full_like(first_tokens, TIMESTAMP_BEGIN_ID),
        torch.where(first_tokens >= TIMESTAMP_BEGIN_ID, first_tokens, -1),
    )
    for length in range(2, histories.shape[1] + 1):
        timestamp_state = timestamp_state_after(
            timestamp_state, histories[:, length - 1], params
        )
        rows = histories[:, :length].tolist()
        last_token, penultimate_token, last_timestamp = timestamp_state
        assert last_token.tolist() == [row[-1] for row in rows]
        assert penultimate_token.tolist() == [row[-2] for row in rows]
        assert last_timestamp.tolist() == [
            next((token for token in reversed(row) if token >= TIMESTAMP_BEGIN_ID), -1)
            for row in rows
        ]


def test_beam_rules_follow_each_beam_through_reparenting() -> None:
    """Every beam's masks equal Transformers' Whisper processors on that beam's own sequence, after survivors switch parents."""
    generator = torch.Generator().manual_seed(0)
    config = SimpleNamespace(
        eos_token_id=EOS_TOKEN_ID,
        bos_token_id=1,
        no_timestamps_token_id=NO_TIMESTAMPS_TOKEN_ID,
        max_initial_timestamp_index=MAX_INITIAL_TIMESTAMP_INDEX,
    )
    suppress_token_ids = [4]
    begin_suppress_token_ids = [EOS_TOKEN_ID, 7]
    transformers_processors = [
        SuppressTokensAtBeginLogitsProcessor(
            begin_suppress_token_ids, begin_index=len(PROMPT)
        ),
        SuppressTokensLogitsProcessor(suppress_token_ids),
        WhisperTimeStampLogitsProcessor(config, begin_index=len(PROMPT)),
    ]
    rules = WhisperBeamLogitRules(
        suppress_token_ids=suppress_token_ids,
        begin_suppress_token_ids=begin_suppress_token_ids,
        timestamp_params={
            "segment_timestamps": True,
            "timestamp_begin_id": TIMESTAMP_BEGIN_ID,
            "no_timestamps_token_id": NO_TIMESTAMPS_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "max_initial_timestamp_index": MAX_INITIAL_TIMESTAMP_INDEX,
            "__req__": SimpleNamespace(output_ids=[]),
        },
    )
    steps = [
        ([0, 0, 0], [6, 7, 6]),
        ([0, 1, 2], [3, 3, 8]),
        ([2, 0, 1], [3, 9, 3]),
        ([1, 1, 0], [10, 3, 3]),
        ([2, 0, 1], [11, 10, 3]),
    ]
    histories: list[list[int]] = [[]]
    for step_index, (parent_indices, next_token_ids) in enumerate(steps):
        logits = torch.randn(len(histories), VOCAB_SIZE, generator=generator) * 3
        actual = logits.clone()
        rules.mask_scores(actual, step_index)
        for row, history in enumerate(histories):
            expected = logits[row : row + 1].clone()
            for processor in transformers_processors:
                expected = processor(torch.tensor([PROMPT + history]), expected)
            assert torch.equal(actual[row : row + 1], expected), (step_index, history)
        rules.advance(torch.tensor(parent_indices), torch.tensor(next_token_ids))
        histories = [
            histories[parent] + [token_id]
            for parent, token_id in zip(parent_indices, next_token_ids)
        ]
