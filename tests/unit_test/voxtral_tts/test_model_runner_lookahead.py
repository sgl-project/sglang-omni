# SPDX-License-Identifier: Apache-2.0
"""Tests for Voxtral-TTS device-resident decode feedback state."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang_omni.models.voxtral_tts.model_runner import VoxtralTTSModelRunner


def build_runner() -> VoxtralTTSModelRunner:
    runner = VoxtralTTSModelRunner.__new__(VoxtralTTSModelRunner)
    runner.pending_audio_codes = None
    runner.model = SimpleNamespace(
        hidden_size=3,
        decode_input_embed_buffer=torch.zeros(4, 3),
        run_acoustic_transformer=lambda hidden: torch.tensor([[1, 2], [3, 4]]),
        audio_token_embedding=lambda codes: torch.tensor(
            [[[[1.0, 1.0, 1.0]]], [[[2.0, 2.0, 2.0]]]]
        ),
    )
    runner.feedback_embeds = torch.zeros(8, 3)
    return runner


def test_feedback_follows_request_across_reordered_batch() -> None:
    runner = build_runner()
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones((2, 4))),
        next_token_ids=None,
    )
    collect_batch = SimpleNamespace(req_pool_indices=torch.tensor([3, 7]))
    runner.collect_audio_step(result, collect_batch, None, [])

    decode_batch = SimpleNamespace(req_pool_indices=torch.tensor([7, 3]))
    requests = [SimpleNamespace(data=SimpleNamespace()) for _ in range(2)]
    runner.before_decode(decode_batch, None, requests)

    assert runner.model.decode_input_embed_buffer[:2].tolist() == [
        [2.0, 2.0, 2.0],
        [1.0, 1.0, 1.0],
    ]


def test_before_decode_reads_device_state_without_queue() -> None:
    runner = build_runner()
    runner.feedback_embeds[4] = 5.0
    decode_batch = SimpleNamespace(req_pool_indices=torch.tensor([4]))
    request = SimpleNamespace(data=SimpleNamespace())
    assert not hasattr(request.data, "pending_feedback_queue")

    runner.before_decode(decode_batch, None, [request])

    assert runner.model.decode_input_embed_buffer[0].tolist() == [5.0, 5.0, 5.0]
