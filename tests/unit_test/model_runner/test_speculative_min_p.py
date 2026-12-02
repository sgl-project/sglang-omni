# SPDX-License-Identifier: Apache-2.0
"""The speculative min_p logit mask keeps exactly the tokens plain min_p sampling keeps."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang_omni.model_runner.base import ModelRunner


def verify_request(*, min_p: float, temperature: float, top_k: int = -1):
    sampling_params = SimpleNamespace(min_p=min_p, temperature=temperature, top_k=top_k)
    return SimpleNamespace(
        data=SimpleNamespace(req=SimpleNamespace(sampling_params=sampling_params))
    )


def test_the_mask_keeps_what_plain_min_p_keeps_at_each_temperature() -> None:
    runner = object.__new__(ModelRunner)
    runner.device = "cpu"
    generator = torch.Generator().manual_seed(0)
    verify_logits = torch.randn(4, 3, 64, generator=generator) * 3
    original = verify_logits.clone()
    requests = [
        verify_request(min_p=0.05, temperature=0.7),
        verify_request(min_p=0.2, temperature=2.0),
        verify_request(min_p=0.0, temperature=1.0),
        verify_request(min_p=0.3, temperature=1.0, top_k=1),
    ]

    runner.apply_speculative_min_p(verify_logits, requests)

    for row, request in enumerate(requests[:2]):
        params = request.data.req.sampling_params
        probs = torch.softmax(original[row] / params.temperature, dim=-1)
        kept = probs >= params.min_p * probs.amax(dim=-1, keepdim=True)
        assert torch.equal(torch.isfinite(verify_logits[row]), kept)
        assert torch.equal(verify_logits[row][kept], original[row][kept])
    # no min_p, and a greedy request, which min_p never changes
    assert torch.equal(verify_logits[2:], original[2:])
