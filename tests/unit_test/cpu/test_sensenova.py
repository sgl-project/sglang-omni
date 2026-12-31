# SPDX-License-Identifier: Apache-2.0
"""SenseNova-U1 text-to-image generation on the CPU engine."""

import os

import pytest
import torch

from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
    torch_fused_op_backend,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_USE_CPU_ENGINE") != "1", reason="CPU engine only"
)


def test_generation_matches_native_normalization() -> None:
    tokenizer = tiny_sensenova_tokenizer()
    parameters = {"image_size": (64, 64), "cfg_scale": 4.0, "num_steps": 2, "seed": 0}
    model = tiny_sensenova_model().to(torch.bfloat16)
    images = model.t2i_generate(tokenizer, "red apple", **parameters)
    with torch_fused_op_backend():
        model = tiny_sensenova_model().to(torch.bfloat16)
        reference = model.t2i_generate(tokenizer, "red apple", **parameters)

    assert images.shape == (1, 3, 64, 64)
    assert torch.isfinite(images).all()
    assert torch.equal(images, reference)
