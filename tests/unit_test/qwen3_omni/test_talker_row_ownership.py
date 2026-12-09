# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any

import torch

from sglang_omni.models.qwen3_omni.talker_model_runner import QwenTalkerModelRunner
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.types import ModelRunnerOutput
from tests.unit_test.fixtures.qwen_fakes import RecordingOutbox


def fake_model(n: int, hidden: int, code_groups: int) -> SimpleNamespace:
    return SimpleNamespace(
        feedback_buffer=torch.zeros(n, hidden, dtype=torch.float32),
        feedback_mask=torch.zeros(n, dtype=torch.bool),
        output_codes=torch.stack(
            [torch.tensor([i, i + 100], dtype=torch.long) for i in range(n)]
        )[:, :code_groups],
        output_embeds=torch.stack(
            [torch.full((hidden,), float(i * 7 + 1)) for i in range(n)]
        ),
    )


def make_runner(model: SimpleNamespace) -> QwenTalkerModelRunner:
    runner = object.__new__(QwenTalkerModelRunner)
    runner.model = model
    runner.feedback_enabled = True
    runner.code2wav_target = "code2wav"
    runner.code2wav_in_process = False
    runner.codec_coalesce_frames = 0
    runner.outbox = RecordingOutbox()
    return runner


def make_data(
    feedback: torch.Tensor | None,
    text: torch.Tensor | None,
    *,
    thinker_done: bool = False,
    pad: torch.Tensor | None = None,
    stage_payload: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        pending_feedback_queue=deque([feedback]) if feedback is not None else deque(),
        pending_text_queue=deque([text]) if text is not None else deque(),
        decode_input_embeds=[],
        thinker_chunks_done=thinker_done,
        tts_pad_embed=pad,
        stage_payload=stage_payload,
    )


def req_wrap(data: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(data=data)


def test_row_ownership_tracks_current_batch_order_across_steps() -> None:
    n, hidden, code_groups = 2, 3, 2
    model = fake_model(n, hidden, code_groups)
    runner = make_runner(model)

    request_data = {
        "r0": make_data(
            torch.full((hidden,), 1.0),
            torch.full((hidden,), 10.0),
        ),
        "r1": make_data(
            torch.full((hidden,), 2.0),
            torch.full((hidden,), 20.0),
        ),
    }
    request_data["r0"].pending_text_queue.extend(
        [torch.full((hidden,), 11.0), torch.full((hidden,), 12.0)]
    )
    request_data["r1"].pending_text_queue.append(torch.full((hidden,), 21.0))

    previous_feedback = {
        "r0": torch.full((hidden,), 1.0),
        "r1": torch.full((hidden,), 2.0),
    }
    text_by_request = {
        "r0": [10.0, 11.0, 12.0],
        "r1": [20.0, 21.0],
    }
    step_orders = [("r0", "r1"), ("r1", "r0"), ("r0",)]
    expected_messages: list[tuple[str, torch.Tensor]] = []
    expected_pending_feedback: dict[str, torch.Tensor] = {}

    for step, order in enumerate(step_orders):
        requests = [req_wrap(request_data[rid]) for rid in order]
        schedule_batch = SimpleNamespace(
            reqs=[SimpleNamespace(rid=rid) for rid in order],
            output_ids=None,
        )
        expected_inputs = [
            previous_feedback[rid] + torch.full((hidden,), text_by_request[rid].pop(0))
            for rid in order
        ]

        runner.write_feedback_buffers(requests)

        assert model.feedback_mask.tolist() == [True] * len(order) + [False] * (
            n - len(order)
        )
        for row, expected in enumerate(expected_inputs):
            assert torch.equal(model.feedback_buffer[row], expected)

        # Match the real forward, which consumes and clears the active mask.
        model.feedback_mask[: len(order)] = False
        tokens = torch.tensor(
            [step * 10 + int(rid[-1]) for rid in order], dtype=torch.long
        )
        codes = torch.stack(
            [
                torch.tensor(
                    [step * 100 + int(rid[-1]), step * 100 + int(rid[-1]) + 1000],
                    dtype=torch.long,
                )
                for rid in order
            ]
        )
        embeds = torch.stack(
            [
                torch.full((hidden,), float(step * 100 + int(rid[-1]) + 1))
                for rid in order
            ]
        )
        model.output_codes[: len(order)] = codes
        model.output_embeds[: len(order)] = embeds

        result = SimpleNamespace()
        runner.stage_token_ids(result, tokens)
        runner.emit_code_chunks_and_feedback(
            schedule_batch=schedule_batch,
            requests=requests,
        )

        emitted = runner.outbox.sent[-len(order) :]
        assert [message.request_id for message in emitted] == list(order)
        for row, rid in enumerate(order):
            assert torch.equal(emitted[row].data, codes[row])
            assert torch.equal(request_data[rid].pending_feedback_queue[0], embeds[row])
            previous_feedback[rid] = embeds[row].clone()
            expected_messages.append((rid, codes[row].clone()))
            expected_pending_feedback[rid] = embeds[row].clone()

        assert len(runner.outbox.sent) == len(expected_messages)
        for message, (expected_rid, expected_code) in zip(
            runner.outbox.sent, expected_messages
        ):
            assert message.request_id == expected_rid
            assert torch.equal(message.data, expected_code)
        for rid, expected_feedback in expected_pending_feedback.items():
            pending_feedback = request_data[rid].pending_feedback_queue
            assert len(pending_feedback) == 1
            assert torch.equal(pending_feedback[0], expected_feedback)

        model_runner_output = ModelRunnerOutput(
            outputs={},
            can_run_cuda_graph=False,
            host_token_ids=runner.resolve_host_token_ids(result),
        )
        batch_result = OmniScheduler.make_batch_result(model_runner_output)
        assert batch_result.next_token_ids is model_runner_output.host_token_ids
        assert batch_result.next_token_ids.tolist() == tokens.tolist()
