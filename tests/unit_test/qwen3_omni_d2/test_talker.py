# SPDX-License-Identifier: Apache-2.0
"""Codec sampling belongs to the conversation, independent of other random work."""

import pytest
import torch

from sglang_omni.models.qwen3_omni_d2.components.talker import sample


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA generator"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_codec_sampling_is_independent_of_interleaving_and_other_session_resets(
    device: str, top_p: float
) -> None:
    logits = torch.linspace(-1, 1, 128, device=device)[None]
    reference_first = torch.Generator(device=device).manual_seed(1337)
    reference_second = torch.Generator(device=device).manual_seed(42)
    expected_first = [sample(logits, top_p, reference_first) for _ in range(8)]
    expected_second = [sample(logits, top_p, reference_second) for _ in range(8)]
    first = torch.Generator(device=device).manual_seed(1337)
    second = torch.Generator(device=device).manual_seed(42)
    global_generator = (
        torch.default_generator if device == "cpu" else torch.cuda.default_generators[0]
    )
    global_state = global_generator.get_state()
    for index in range(8):
        torch.testing.assert_close(
            sample(logits, top_p, first), expected_first[index], rtol=0, atol=0
        )
        torch.testing.assert_close(
            sample(logits, top_p, second), expected_second[index], rtol=0, atol=0
        )
    torch.testing.assert_close(
        global_generator.get_state(), global_state, rtol=0, atol=0
    )
    first.manual_seed(1337)
    for expected in expected_first:
        torch.testing.assert_close(
            sample(logits, top_p, first), expected, rtol=0, atol=0
        )
    expected_next = sample(logits, top_p, reference_second)
    torch.testing.assert_close(
        sample(logits, top_p, second), expected_next, rtol=0, atol=0
    )
