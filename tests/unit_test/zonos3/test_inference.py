# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.zonos3.backbone_kernels import store_and_mix_values
from tests.unit_test.fixtures.accelerator import require_cuda


@pytest.mark.accelerator
def test_residual_mix_reads_only_the_written_prefix() -> None:
    require_cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    rows = torch.randn(3, 2, 1024, device="cuda", generator=generator).bfloat16()
    values = torch.full_like(rows.transpose(0, 1).contiguous(), torch.nan)
    logits = torch.full((2, 3, 3), torch.nan, device="cuda")
    queries = torch.randn(3, 1024, device="cuda", generator=generator) / 32
    norm_weight = torch.ones(1024, device="cuda")
    for index, row in enumerate(rows):
        actual = store_and_mix_values(
            row,
            values,
            queries,
            logits,
            norm_weight,
            value_index=index,
            store_epsilon=1e-6,
            mix_epsilon=1e-6,
            output_dtype=rows.dtype,
        )
        prefix = rows[: index + 1].float()
        scores = F.rms_norm(prefix, (1024,), eps=1e-6) @ queries[index]
        mixed = (scores.softmax(0).unsqueeze(-1) * prefix).sum(0)
        expected = F.rms_norm(mixed, (1024,), eps=1e-6)
        torch.testing.assert_close(actual, expected.bfloat16())
