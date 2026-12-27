# SPDX-License-Identifier: Apache-2.0
"""The talker's sampling state on the GPU draws and feeds back what the host path would."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.sampler import top_k_top_p_min_p_sampling_from_probs_torch

from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.qwen3_tts.frame_state import (
    FrameCounters,
    FrameSamplingValues,
    TalkerFrameState,
    semantic_candidate_count,
)
from sglang_omni.models.qwen3_tts.lookahead_model_runner import (
    Qwen3TTSLookaheadModelRunner,
)
from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="the frame kernels need CUDA"
    ),
]

VOCABULARY_SIZE = 3072
CODEC_IDS = 2048
EOS_ID = 2150
SILENCE_IDS = (5, 7, 11)
HIDDEN_SIZE = 300
POOL_ROWS = 9


def make_frame_state() -> TalkerFrameState:
    return TalkerFrameState(
        feedback_embeddings=torch.zeros(
            POOL_ROWS, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda"
        ),
        max_batch_size=8,
        vocabulary_size=VOCABULARY_SIZE,
        eos_id=EOS_ID,
        silence_codec_ids=torch.tensor(SILENCE_IDS, device="cuda"),
        pad_text_row=torch.full(
            (HIDDEN_SIZE,), 0.5, dtype=torch.bfloat16, device="cuda"
        ),
    )


def make_counters(
    first_position: int,
    *,
    generated_frames: int = 0,
    silent_frames: int = 0,
    top_k: int = 50,
    seed: int = 0,
    text_rows: torch.Tensor | None = None,
) -> FrameCounters:
    return FrameCounters(
        position=first_position + generated_frames,
        first_position=first_position,
        minimum_eos_position=first_position + 2,
        silence_end_position=first_position + silent_frames if silent_frames else 0,
        semantic_top_k=top_k,
        semantic_seed=seed,
        text_row_count=0 if text_rows is None else text_rows.shape[0],
        text_row_address=0 if text_rows is None else text_rows.data_ptr(),
        subtalker_top_k=top_k + 1,
        subtalker_seed=seed + 1,
        subtalker_do_sample=seed % 2,
    )


def subtalker_rows(rows: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(rows, device="cuda"),
        torch.zeros(rows, device="cuda"),
        torch.zeros(rows, dtype=torch.long, device="cuda"),
        torch.zeros(rows, dtype=torch.long, device="cuda"),
        torch.zeros(rows, dtype=torch.bool, device="cuda"),
    )


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_semantic_draw_matches_the_reference_sampler(top_p: float) -> None:
    """Each frame applies the penalty, the silence and EOS holds, top-k and top-p of its own pool row."""
    frame_state = make_frame_state()
    pool_rows = torch.tensor([3, 8, 1, 6], device="cuda")
    first_positions = (40, 7, 100, 12)
    top_ks = (50, 1, 20, 50)
    temperatures = (0.9, 0.7, 1.3, 0.5)
    resumed_codes = torch.tensor([17, 23, 17], device="cuda")
    generated_frames = (0, 0, 3, 0)
    silent_frames = (2, 0, 0, 0)
    penalty = 1.05
    frame_state.load_requests(
        pool_rows,
        [
            FrameSamplingValues(temperature, top_p, penalty, 0.6 + row, 0.7)
            for row, temperature in enumerate(temperatures)
        ],
        [
            make_counters(
                first_positions[row],
                generated_frames=generated_frames[row],
                silent_frames=silent_frames[row],
                top_k=top_ks[row],
                seed=1000 + row,
            )
            for row in range(4)
        ],
        [None, None, resumed_codes, None],
    )
    generated: list[set[int]] = [set(), set(), set(resumed_codes.tolist()), set()]
    generator = torch.Generator("cuda").manual_seed(4)

    for step in range(6):
        logits = 4 * torch.randn(4, VOCABULARY_SIZE, device="cuda", generator=generator)
        logits[:, EOS_ID] = 30.0 if step == 1 else 0.0
        logits[0, list(SILENCE_IDS)] = 20.0
        expected_scores = logits.clone()
        for row in range(4):
            frame = generated_frames[row] + step
            codes = sorted(generated[row])
            scores = expected_scores[row, codes]
            expected_scores[row, codes] = torch.where(
                scores < 0, scores * penalty, scores / penalty
            )
            expected_scores[row, CODEC_IDS:EOS_ID] = float("-inf")
            expected_scores[row, EOS_ID + 1 :] = float("-inf")
            if frame < 2:
                expected_scores[row, EOS_ID] = float("-inf")
            else:
                pass
            if frame < silent_frames[row]:
                expected_scores[row, list(SILENCE_IDS)] = float("-inf")
            else:
                pass
        expected = top_k_top_p_min_p_sampling_from_probs_torch(
            torch.softmax(
                expected_scores / torch.tensor(temperatures, device="cuda")[:, None],
                dim=-1,
            ),
            torch.tensor(top_ks, device="cuda"),
            torch.full((4,), top_p, device="cuda"),
            torch.zeros(4, device="cuda"),
            False,
            torch.arange(1000, 1004, device="cuda"),
            torch.tensor(
                [
                    first + frames + step
                    for first, frames in zip(first_positions, generated_frames)
                ],
                device="cuda",
            ),
        )
        code_rows = torch.zeros(4, dtype=torch.long, device="cuda")
        values = subtalker_rows(4)

        frame_state.sample_semantic_codes(
            logits,
            pool_rows,
            code_rows,
            values,
            candidate_count=semantic_candidate_count(max(top_ks)),
        )

        assert code_rows.tolist() == expected.view(-1).tolist()
        for row, code in enumerate(code_rows.tolist()):
            generated[row].add(code)
        assert values[0].tolist() == pytest.approx([0.6, 1.6, 2.6, 3.6])
        assert values[2].tolist() == [top_k + 1 for top_k in top_ks]
        assert values[4].tolist() == [False, True, False, True]


@pytest.mark.parametrize("top_k", [CODEC_IDS, 1 << 30])
def test_a_top_k_of_the_whole_codebook_keeps_its_last_code(top_k: int) -> None:
    """While EOS is held back it takes no code's place; seed 65 draws the last of 2048 equal codes."""
    frame_state = make_frame_state()
    pool_rows = torch.tensor([3], device="cuda")
    frame_state.load_requests(
        pool_rows,
        [FrameSamplingValues(1.0, 1.0, 1.0, 1.0, 1.0)],
        [make_counters(10, top_k=top_k, seed=65)],
        [None],
    )
    code_rows = torch.zeros(1, dtype=torch.long, device="cuda")

    frame_state.sample_semantic_codes(
        torch.zeros(1, VOCABULARY_SIZE, device="cuda"),
        pool_rows,
        code_rows,
        subtalker_rows(1),
        candidate_count=semantic_candidate_count(top_k),
    )

    assert code_rows.tolist() == [CODEC_IDS - 1]


def test_feedback_adds_the_next_text_row_then_the_pad_row() -> None:
    frame_state = make_frame_state()
    text_rows = torch.arange(1, 3, dtype=torch.bfloat16, device="cuda")[:, None].repeat(
        1, HIDDEN_SIZE
    )
    pool_rows = torch.tensor([4, 2], device="cuda")
    frame_state.load_requests(
        pool_rows,
        [FrameSamplingValues(1.0, 1.0, 1.0, 1.0, 1.0)] * 2,
        [make_counters(10, text_rows=text_rows), make_counters(3)],
        [None, None],
    )
    frame_embeddings = torch.full(
        (2, HIDDEN_SIZE), 8.0, dtype=torch.bfloat16, device="cuda"
    )
    fed_back = []

    for _ in range(3):
        frame_state.sample_semantic_codes(
            torch.zeros(2, VOCABULARY_SIZE, device="cuda"),
            pool_rows,
            torch.zeros(2, dtype=torch.long, device="cuda"),
            subtalker_rows(2),
            candidate_count=64,
        )
        frame_state.store_feedback(frame_embeddings, pool_rows)
        rows = frame_state.feedback_embeddings[pool_rows]
        assert torch.equal(rows, rows[:, :1].expand_as(rows))
        fed_back.append(rows[:, 0].tolist())

    assert fed_back == [[9.0, 8.5], [10.0, 8.5], [8.5, 8.5]]


def test_reprefill_replays_the_inputs_a_retracted_request_decoded() -> None:
    """The host rebuilds, bit for bit, the decode inputs the feedback kernel wrote."""
    frame_state = make_frame_state()
    generator = torch.Generator(device="cuda").manual_seed(0)
    text_rows, frame_embeddings = (
        torch.randn(rows, HIDDEN_SIZE, device="cuda", generator=generator).bfloat16()
        for rows in (3, 5)
    )
    pool_rows = torch.tensor([6], device="cuda")
    frame_state.load_requests(
        pool_rows,
        [FrameSamplingValues(1.0, 1.0, 1.0, 1.0, 1.0)],
        [make_counters(10, text_rows=text_rows)],
        [None],
    )
    decoded_inputs = []
    for frame_embedding in frame_embeddings.split(1):
        frame_state.sample_semantic_codes(
            torch.zeros(1, VOCABULARY_SIZE, device="cuda"),
            pool_rows,
            torch.zeros(1, dtype=torch.long, device="cuda"),
            subtalker_rows(1),
            candidate_count=64,
        )
        frame_state.store_feedback(frame_embedding, pool_rows)
        decoded_inputs.append(frame_state.feedback_embeddings[pool_rows])
    runner = object.__new__(Qwen3TTSLookaheadModelRunner)
    runner.frame_state = frame_state
    runner.model = SimpleNamespace(
        embed_frames=lambda frame_codes: frame_embeddings[frame_codes[:, 0]]
    )
    data = SimpleNamespace(pending_text_queue=SimpleNamespace(rows=text_rows))

    runner.restore_decode_inputs(data, torch.arange(5, device="cuda")[:, None])

    assert torch.equal(torch.stack(data.decode_input_embeds), torch.cat(decoded_inputs))


def test_mixed_prefill_feeds_running_rows_their_next_input() -> None:
    """New requests start their pool rows; the running rows keep their state and follow the prompts."""
    frame_state = make_frame_state()
    frame_state.positions[5] = 77
    frame_state.feedback_embeddings[5] = 3.0
    runner = object.__new__(Qwen3TTSLookaheadModelRunner)
    runner.frame_state = frame_state
    runner.leading_silence_mask_frames = 0
    runner.model = torch.nn.Linear(1, 1, dtype=torch.bfloat16, device="cuda")
    prompt = torch.ones(4, HIDDEN_SIZE, dtype=torch.bfloat16, device="cuda")
    new_request = SimpleNamespace(
        request_id="new",
        data=SimpleNamespace(
            req=SimpleNamespace(
                rid="new",
                prefix_len=1,
                extend_len=3,
                origin_input_ids=[0] * 4,
                sampling_params=SimpleNamespace(temperature=0.9, top_p=1.0, top_k=50),
            ),
            output_codes=[],
            ref_code=None,
            pending_text_queue=SimpleNamespace(rows=None),
            prompt_input_embeds=prompt,
            prefill_input_embeds=None,
            repetition_penalty=1.05,
            subtalker_temperature=0.9,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            subtalker_dosample=True,
            subtalker_sampling_seed=2,
            semantic_sampling_seed=1,
            mask_leading_silence=False,
        ),
    )
    running_request = SimpleNamespace(request_id="running", data=None)
    forward_batch = SimpleNamespace(
        req_pool_indices=torch.tensor([2, 5], device="cuda"),
        input_ids=torch.zeros(4, dtype=torch.long, device="cuda"),
        input_embeds=None,
        replace_embeds=None,
    )

    runner.before_prefill(
        forward_batch,
        SimpleNamespace(decoding_reqs=[running_request]),
        [new_request, running_request],
    )

    input_embeds = get_omni_prefill_inputs(forward_batch).input_embeds
    assert input_embeds[:, 0].tolist() == [1.0, 1.0, 1.0, 3.0]
    assert frame_state.positions[[2, 5]].tolist() == [3, 77]


def test_a_new_stream_launches_its_first_frame_once() -> None:
    """A retraction before the host read the frame samples it again, but the stream already has it."""
    runner = object.__new__(Qwen3TTSLookaheadModelRunner)
    runner.streams_first_frames_at_launch = True
    codes = torch.tensor([[1, 2], [3, 4]], device="cuda")
    runner.collect_codes = lambda *step: None
    runner.model = SimpleNamespace(output_codes=codes)
    runner.frame_state = SimpleNamespace(eos_id=EOS_ID)
    runner.req_is_retracted = lambda request: False
    new_request, running_request = (
        SimpleNamespace(
            request_id=request_id,
            data=Qwen3TTSSGLangRequestData(
                req=SimpleNamespace(finished=lambda: False),
                stream_codec_output=True,
                output_codes=output_codes,
                stream_ref_sent=bool(output_codes),
                stage_payload=SimpleNamespace(
                    request=SimpleNamespace(params={"stream": True})
                ),
            ),
        )
        for request_id, output_codes in (("new", []), ("running", [torch.ones(2)]))
    )
    requests = [new_request, running_request]
    batch = SimpleNamespace(decoding_reqs=[running_request], chunked_req=None)

    runner.post_prefill(None, None, batch, requests)
    codes.zero_()

    data = new_request.data
    assert runner.requests_streaming_at_launch(SimpleNamespace(requests=requests)) == [
        new_request
    ]
    assert data.latest_stream_code_chunk.tolist() == [1, 2]
    data.latest_stream_code_chunk = None
    data.stream_ref_sent = True
    outputs = {
        request.request_id: SimpleNamespace(data=int(token_id))
        for request, token_id in zip(requests, (1, 3))
    }
    result = SimpleNamespace(_host_token_ids=torch.tensor([[1, 2], [3, 4]]))
    step = SimpleNamespace(requests=requests, chunked_request=None)

    runner.post_process_outputs(result, step, outputs)
    assert data.latest_stream_code_chunk is None
    assert running_request.data.latest_stream_code_chunk.tolist() == [3, 4]

    runner.post_process_outputs(result, step, outputs)
    assert data.latest_stream_code_chunk.tolist() == [1, 2]
    assert data.codes_ready_event is None
