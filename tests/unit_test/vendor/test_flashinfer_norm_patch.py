# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

from sglang_omni.platforms import current_platform

if current_platform.is_cuda():
    import flashinfer.norm

    from sglang_omni.vendor.flashinfer.norm import (
        choose_cuda_norm,
        keep_norm_kernel_choice,
    )
else:
    pass


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
def test_the_kept_norm_kernel_choice_is_the_choice_of_a_fresh_call() -> None:
    """A kept choice that differed from a fresh one would send a norm to a kernel its device cannot run."""
    keep_norm_kernel_choice()
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        fresh_choice = choose_cuda_norm(device)
        assert (
            flashinfer.norm._use_cuda_norm(device)  # noqa: leading-underscore
            is fresh_choice
        )
        assert (
            flashinfer.norm._use_cuda_norm(device)  # noqa: leading-underscore
            is fresh_choice
        )
