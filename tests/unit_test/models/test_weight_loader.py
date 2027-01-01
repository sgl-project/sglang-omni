# SPDX-License-Identifier: Apache-2.0
"""What loading a component's weights leaves in the module."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.weight_loader import load_module


class RotatedProjection(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(4, 4)
        self.register_buffer("running_scale", torch.full((4,), 1 / 3))
        self.register_buffer(
            "inverse_frequencies",
            1 / 10_000 ** (torch.arange(0, 32, 2) / 32),
            persistent=False,
        )


def test_loading_in_bf16_keeps_the_tables_the_checkpoint_does_not_hold(
    tmp_path: Path,
) -> None:
    """Rotary frequencies rounded to bf16 would put every rotary angle off."""
    module = RotatedProjection()
    exact_frequencies = module.inverse_frequencies.clone()
    save_file(
        {f"encoder.{name}": tensor for name, tensor in module.state_dict().items()},
        tmp_path / "model.safetensors",
    )

    loaded = load_module(
        module, str(tmp_path), prefix="encoder.", dtype=torch.bfloat16, device="cpu"
    )

    assert {tensor.dtype for tensor in loaded.state_dict().values()} == {torch.bfloat16}
    torch.testing.assert_close(
        loaded.inverse_frequencies, exact_frequencies, rtol=0, atol=0
    )
