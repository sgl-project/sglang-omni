# SPDX-License-Identifier: Apache-2.0
"""Check the Ascend FP32 DiT block against the standard streaming path."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sglang_omni.models.minicpm_o.components.token2wav.causal_conv import ConvState
from sglang_omni.models.minicpm_o.components.token2wav.dit import (
    ConvBlockState,
    DiTBlock,
    npu_dit,
)
from sglang_omni.platforms.device_graph import torch_npu


@pytest.mark.accelerator
def test_npu_chunk_graph_transforms() -> None:
    if (
        torch_npu is None
        or not torch.npu.is_available()
        or torch.npu.get_device_name() != "Ascend910_9382"
    ):
        pytest.skip("Requires Ascend910_9382")
    else:
        pass
    subprocess.run(
        [sys.executable, "-m", "tests.unit_test.minicpm_o.test_npu_flow_transforms"],
        cwd=Path(__file__).resolve().parents[3],
        env={
            **os.environ,
            "PER_STREAM_QUEUE": "1",
            "TASK_QUEUE_ENABLE": "1",
            "ASCEND_LAUNCH_BLOCKING": "0",
        },
        check=True,
        timeout=240,
    )


@torch.inference_mode()
def check_graph() -> None:
    torch.npu.config.allow_internal_format = False
    device = torch.device("npu", torch.npu.current_device())
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(71)
    block = DiTBlock(512, 8, 64).eval().to(device)
    block.attn.enable_fused_qkv()
    assert npu_dit is not None
    npu_dit.warm_up_chunk_kernels(512)
    captures = []
    for rows in (2, 4, 8):
        for frames in (50, 54):
            inputs = torch.randn(rows, frames, 512, device=device)
            embedding = torch.randn(rows, 1, 512, device=device)
            history = torch.randn(rows, 1024, 2, device=device)
            lengths = torch.full((rows,), frames, device=device)
            state = ConvBlockState(
                first=ConvState(history=history[:, :512], valid_frame_counts=lengths),
                second=ConvState(history=history[:, 512:], valid_frame_counts=lengths),
            )
            fused = replace(state, fuse_npu_dit=True)
            with patch.object(
                block.conv, "forward_npu", wraps=block.conv.forward_npu
            ) as forward_npu:
                block(inputs, embedding, None, fused)
                forward_npu.assert_called_once()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                result, updated, _ = block(inputs, embedding, None, fused)
            assert updated is not None
            captures.append(
                (inputs, embedding, history, lengths, state, graph, result, updated)
            )

    # note (GitWJW): Alternate captures to check that shared binaries retain each graph's frame count.
    for inputs, embedding, history, lengths, state, graph, result, updated in (
        *captures,
        *reversed(captures),
    ):
        rows, frames, _ = inputs.shape
        for counts in (
            [0, 1, 2, frames, 13, 24, 45, 17],
            [frames, frames - 1, 1, 0, 2, 3, 4, 5],
        ):
            lengths.copy_(torch.tensor(counts[:rows], device=device))
            inputs.neg_()
            history.neg_()
            embedding.neg_()
            expected, reference, _ = block(inputs, embedding, None, state)
            assert reference is not None
            graph.replay()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                updated.first.history, reference.first.history, rtol=0, atol=0
            )
            torch.testing.assert_close(
                updated.second.history, reference.second.history, rtol=0, atol=0
            )


def test_non_npu_dit_uses_standard_transforms() -> None:
    block = DiTBlock(32, 2, 16).eval()
    inputs = torch.randn(2, 5, 32)
    embedding = torch.randn(2, 1, 32)
    state = ConvBlockState()
    expected, reference, _ = block(inputs, embedding, None, state)
    result, updated, _ = block(
        inputs, embedding, None, replace(state, fuse_npu_dit=True)
    )
    assert reference is not None and updated is not None
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        updated.first.history, reference.first.history, rtol=0, atol=0
    )
    torch.testing.assert_close(
        updated.second.history, reference.second.history, rtol=0, atol=0
    )


if __name__ == "__main__":
    check_graph()
