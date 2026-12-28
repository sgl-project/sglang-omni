from array import array

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.ace_music_flash.constants import (
    EOS_TOKEN_ID,
    MAX_CODE_NEW_TOKENS,
    MUSIC_TOKEN_END,
    MUSIC_TOKEN_START,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
)
from sglang_omni.models.ace_music_flash.sampling import (
    AceMusicFlashLogitsProcessor,
    marker_position,
)

VOCAB_SIZE = MUSIC_TOKEN_END + 1
ABC_END_IDS = [510, 13290, 29]


class CountedTokenHistory(array):
    tokens_read: int = 0

    def __getitem__(self, index: int | slice) -> int | array:
        tokens = super().__getitem__(index)
        self.tokens_read += len(tokens) if isinstance(tokens, array) else 1
        return tokens


def make_request(output_ids: list[int], *, use_abc: bool, max_music_tokens: int) -> Req:
    custom_parameters = {
        "think_start_ids": [THINK_START_TOKEN_ID],
        "think_end_ids": [THINK_END_TOKEN_ID],
        "abc_end_ids": ABC_END_IDS,
        "eos_token_id": EOS_TOKEN_ID,
        "music_token_start": MUSIC_TOKEN_START,
        "music_token_end": MUSIC_TOKEN_END,
        "max_music_tokens": max_music_tokens,
        "use_abc": use_abc,
        "music_temperature": 1.0,
        "music_top_p": 0.95,
        "music_top_k": 100,
    }
    request = Req(
        rid="ace-test",
        origin_input_text="",
        origin_input_ids=[1],
        sampling_params=SamplingParams(custom_params=custom_parameters),
        custom_logit_processor=AceMusicFlashLogitsProcessor.to_str(),
        eos_token_ids={EOS_TOKEN_ID},
        vocab_size=VOCAB_SIZE,
    )
    request.output_ids.extend(output_ids)
    return request


def process(request: Req, logits: torch.Tensor) -> torch.Tensor:
    return AceMusicFlashLogitsProcessor()(
        logits, [request.sampling_params.custom_params]
    )


def test_plan_limit_forces_the_think_end_marker() -> None:
    request = make_request(
        [THINK_START_TOKEN_ID, *([42] * 1024)], use_abc=False, max_music_tokens=2
    )
    logits = process(request, torch.zeros((1, VOCAB_SIZE)))

    assert logits[0, THINK_END_TOKEN_ID] == 0
    assert torch.isneginf(logits[0, MUSIC_TOKEN_START])
    assert torch.isneginf(logits[0, EOS_TOKEN_ID])
    assert int(torch.isfinite(logits[0]).sum()) == 1


def test_plan_stage_applies_its_stage_specific_top_k_and_top_p() -> None:
    request = make_request([THINK_START_TOKEN_ID], use_abc=False, max_music_tokens=2)
    logits = process(request, torch.zeros((1, VOCAB_SIZE)))

    assert int(torch.isfinite(logits[0]).sum()) == 27


def test_abc_stage_masks_music_tokens_and_forces_its_end_marker() -> None:
    request = make_request(
        [
            THINK_START_TOKEN_ID,
            42,
            THINK_END_TOKEN_ID,
            *([42] * 8190),
            *ABC_END_IDS[:2],
        ],
        use_abc=True,
        max_music_tokens=2,
    )
    logits = process(request, torch.zeros((1, VOCAB_SIZE)))

    assert logits[0, ABC_END_IDS[2]] == 0
    assert torch.isneginf(logits[0, MUSIC_TOKEN_START])
    assert torch.isneginf(logits[0, EOS_TOKEN_ID])
    assert int(torch.isfinite(logits[0]).sum()) == 1


def test_music_stage_masks_text_and_stops_at_its_music_token_budget() -> None:
    request = make_request(
        [
            THINK_START_TOKEN_ID,
            42,
            THINK_END_TOKEN_ID,
            *ABC_END_IDS,
            MUSIC_TOKEN_START,
            MUSIC_TOKEN_START + 1,
        ],
        use_abc=True,
        max_music_tokens=2,
    )
    logits = process(request, torch.zeros((1, VOCAB_SIZE)))

    assert logits[0, EOS_TOKEN_ID] == 0
    assert torch.isneginf(logits[0, MUSIC_TOKEN_START])
    assert torch.isneginf(logits[0, 1])
    assert int(torch.isfinite(logits[0]).sum()) == 1


def test_music_budget_counts_music_tokens_after_a_text_prefix() -> None:
    request = make_request(
        [THINK_START_TOKEN_ID, THINK_END_TOKEN_ID, 42, MUSIC_TOKEN_START],
        use_abc=False,
        max_music_tokens=2,
    )
    logits = process(request, torch.zeros((1, VOCAB_SIZE)))

    assert torch.isneginf(logits[0, EOS_TOKEN_ID])
    assert torch.isfinite(logits[0, MUSIC_TOKEN_START + 1])


def test_marker_position_uses_the_latest_completed_stage_marker() -> None:
    assert marker_position([1, 2, 3, 1, 2, 3], [1, 2]) == 3
    assert marker_position([1, 2, 3], [3, 4]) == -1


def test_marker_position_accepts_sglang_token_arrays() -> None:
    request = make_request(
        [THINK_START_TOKEN_ID, THINK_END_TOKEN_ID],
        use_abc=False,
        max_music_tokens=2,
    )

    assert marker_position(request.output_ids, [THINK_END_TOKEN_ID]) == 1


def test_batched_incremental_sampling_matches_fresh_history() -> None:
    abc_request = make_request([], use_abc=True, max_music_tokens=3)
    music_request = make_request([], use_abc=False, max_music_tokens=3)
    abc_steps = (
        [THINK_START_TOKEN_ID, 42],
        [THINK_END_TOKEN_ID],
        ABC_END_IDS[:2],
        [ABC_END_IDS[2], MUSIC_TOKEN_START],
        [THINK_END_TOKEN_ID, ABC_END_IDS[0]],
        [*ABC_END_IDS[1:], MUSIC_TOKEN_START],
        [MUSIC_TOKEN_START, MUSIC_TOKEN_END],
        [],
    )
    music_steps = (
        [THINK_START_TOKEN_ID, 11],
        [THINK_END_TOKEN_ID],
        [MUSIC_TOKEN_END],
        [42],
        [MUSIC_TOKEN_START],
        [],
        [MUSIC_TOKEN_END],
        [],
    )
    logits = torch.randn((2, VOCAB_SIZE), generator=torch.Generator().manual_seed(7))
    processor = AceMusicFlashLogitsProcessor()
    for step, (abc_tokens, music_tokens) in enumerate(
        zip(abc_steps, music_steps, strict=True)
    ):
        abc_request.output_ids.extend(abc_tokens)
        music_request.output_ids.extend(music_tokens)
        requests = [abc_request, music_request]
        if step % 2:
            requests.reverse()
        else:
            pass
        parameters = [request.sampling_params.custom_params for request in requests]
        fresh_requests = [
            make_request(
                list(request.output_ids),
                use_abc=request is abc_request,
                max_music_tokens=3,
            )
            for request in requests
        ]
        expected = torch.cat(
            [
                process(request, row.unsqueeze(0).clone())
                for row, request in zip(logits, fresh_requests, strict=True)
            ]
        )
        torch.testing.assert_close(processor(logits.clone(), parameters), expected)


@pytest.mark.parametrize("replace_history", [False, True], ids=["truncate", "replace"])
def test_sampling_rebuilds_state_when_output_history_changes(
    replace_history: bool,
) -> None:
    request = make_request(
        [THINK_START_TOKEN_ID, THINK_END_TOKEN_ID, MUSIC_TOKEN_START, MUSIC_TOKEN_END],
        use_abc=False,
        max_music_tokens=2,
    )
    logits = torch.zeros((1, VOCAB_SIZE))
    assert process(request, logits.clone())[0, EOS_TOKEN_ID] == 0
    if replace_history:
        request.output_ids = array("q", [THINK_START_TOKEN_ID, 42, 42, 42])
    else:
        request.output_ids.pop()

    fresh_request = make_request(
        list(request.output_ids), use_abc=False, max_music_tokens=2
    )
    torch.testing.assert_close(
        process(request, logits.clone()), process(fresh_request, logits)
    )


def test_sampling_reads_only_new_tokens_and_recent_context_for_long_output() -> None:
    request = make_request(
        [
            THINK_END_TOKEN_ID,
            *ABC_END_IDS,
            *([MUSIC_TOKEN_START] * (MAX_CODE_NEW_TOKENS - 2)),
        ],
        use_abc=True,
        max_music_tokens=MAX_CODE_NEW_TOKENS,
    )
    output_ids = CountedTokenHistory("q", request.output_ids)
    request.output_ids = output_ids
    logits = torch.zeros((1, VOCAB_SIZE))
    logits[0, MUSIC_TOKEN_START] = 100.0
    process(request, logits.clone())

    output_ids.append(MUSIC_TOKEN_END)
    output_ids.tokens_read = 0
    sampled_logits = process(request, logits.clone())
    assert torch.isfinite(sampled_logits[0, MUSIC_TOKEN_START])
    assert output_ids.tokens_read < 128

    output_ids.append(MUSIC_TOKEN_END)
    forced_logits = process(request, logits)
    assert forced_logits[0, EOS_TOKEN_ID] == 0
    assert int(torch.isfinite(forced_logits[0]).sum()) == 1
