# SPDX-License-Identifier: Apache-2.0
"""Flow-head rotary cache layout and native-torch fallbacks."""

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.ming3_tts import acoustic, kernels, stages


class FakeRotaryEmbedding:
    """forward_from_seq_len with interleaved angle pairs, like x_transformers."""

    def __init__(self, sequence_length: int, pairs: int) -> None:
        angles = torch.arange(sequence_length * pairs, dtype=torch.float32)
        frequencies = torch.zeros(1, sequence_length, pairs * 2)
        frequencies[..., 0::2] = angles.reshape(1, sequence_length, pairs)
        self.frequencies = frequencies

    def forward_from_seq_len(self, sequence_length: int):
        return self.frequencies, 1.0


class CpuPlatform:
    """A host without NPU kernels, so the torch fallbacks are exercised."""

    def is_npu(self) -> bool:
        return False

    def is_cuda(self) -> bool:
        return False

    def get_joint_rope_inplace_kernel(self):
        return None


@pytest.fixture
def cpu_kernels(monkeypatch):
    monkeypatch.setattr(kernels, "current_platform", CpuPlatform())
    monkeypatch.setattr(kernels, "use_triton_kernels", lambda: False)


def npu_platform(monkeypatch, module) -> None:
    monkeypatch.setattr(
        module, "current_platform", SimpleNamespace(is_npu=lambda: True)
    )


def cpu_platform(monkeypatch, module) -> None:
    monkeypatch.setattr(module, "current_platform", CpuPlatform())


def test_rotary_cache_defaults_to_the_kernel_table(monkeypatch) -> None:
    cpu_platform(monkeypatch, acoustic)
    rotary = FakeRotaryEmbedding(sequence_length=3, pairs=4)
    cache = acoustic.build_rotary_cache(rotary, 3)

    angles = rotary.frequencies[0, :, 0::2]
    expected = torch.cat([angles.cos(), angles.sin()], dim=-1)
    assert torch.equal(cache.cos_sin_cache, expected)
    assert cache.cos is None and cache.sin is None


def test_rotary_cache_without_dtype_stays_on_the_kernel_path(monkeypatch) -> None:
    npu_platform(monkeypatch, acoustic)
    cache = acoustic.build_rotary_cache(FakeRotaryEmbedding(3, 4), 3)

    assert cache.cos is None and cache.sin is None


def test_rotary_cache_expands_into_broadcastable_interleaved_pairs(monkeypatch) -> None:
    npu_platform(monkeypatch, acoustic)
    cache = acoustic.build_rotary_cache(
        FakeRotaryEmbedding(3, 4), 3, dtype=torch.float32
    )

    cos_half = cache.cos_sin_cache[:, :4]
    assert cache.cos.shape == (1, 3, 1, 8) and cache.sin.shape == (1, 3, 1, 8)
    assert cache.cos.dtype == torch.float32 and cache.sin.dtype == torch.float32
    # repeat_interleave turns half-wise pairs into adjacent ones for the Ascend op.
    assert torch.equal(cache.cos[0, :, 0, 0::2], cos_half)
    assert torch.equal(cache.cos[0, :, 0, 1::2], cos_half)
    assert torch.broadcast_shapes(cache.cos.shape, (2, 3, 5, 8)) == (2, 3, 5, 8)


def test_rotary_cache_leaves_non_npu_hosts_unchanged(monkeypatch) -> None:
    cpu_platform(monkeypatch, acoustic)
    cache = acoustic.build_rotary_cache(
        FakeRotaryEmbedding(3, 4), 3, dtype=torch.float32
    )

    assert cache.cos is None and cache.sin is None


def test_assemble_flow_states_shares_history_and_sample_rows(cpu_kernels) -> None:
    token_rows = torch.arange(12, dtype=torch.float32).reshape(4, 1, 3)
    history_rows = torch.arange(6, dtype=torch.float32).reshape(2, 1, 3)
    sample_rows = 10 + torch.arange(6, dtype=torch.float32).reshape(2, 1, 3)

    states = kernels.assemble_flow_states(token_rows, history_rows, sample_rows)

    assert torch.equal(states[:, 0], token_rows[:, 0])
    assert torch.equal(states[:2, 1], history_rows[:, 0])
    assert torch.equal(states[2:, 1], history_rows[:, 0])
    assert torch.equal(states[:2, 2], sample_rows[:, 0])
    assert torch.equal(states[2:, 2], sample_rows[:, 0])


def test_cfg_solver_step_torch_matches_the_formula(cpu_kernels) -> None:
    torch.manual_seed(0)
    batch_size, latent_dim = 3, 4
    velocity = torch.randn(2 * batch_size, 1, latent_dim)
    sample = torch.randn(batch_size, 1, latent_dim)
    guidance = torch.full((batch_size, 1, 1), 1.5)
    noise_scale = torch.full((batch_size, 1, 1), 0.7)
    step_size = torch.full((batch_size, 1, 1), 0.2)
    noise_step_scale = torch.tensor(0.5)
    solver_noise = torch.randn(batch_size, 1, latent_dim)

    conditional = velocity[:batch_size]
    drift = conditional + (conditional - velocity[batch_size:]) * guidance
    expected = sample + drift * step_size
    expected = expected + noise_scale * noise_step_scale * solver_noise
    stepped = kernels.cfg_solver_step(
        velocity,
        sample,
        guidance,
        noise_scale,
        step_size,
        noise_step_scale,
        solver_noise,
        add_noise=True,
    )
    torch.testing.assert_close(stepped, expected, rtol=1e-5, atol=1e-6)

    without_noise = kernels.cfg_solver_step(
        velocity,
        sample,
        guidance,
        noise_scale,
        step_size,
        noise_step_scale,
        solver_noise,
        add_noise=False,
    )
    torch.testing.assert_close(
        without_noise, sample + drift * step_size, rtol=1e-5, atol=1e-6
    )


def test_fused_flow_head_gate(monkeypatch) -> None:
    npu_platform(monkeypatch, stages)
    assert stages.fused_flow_head_enabled(True, dense=False) is True
    assert stages.fused_flow_head_enabled(True, dense=True) is True
    assert stages.fused_flow_head_enabled(False, dense=True) is False

    monkeypatch.setattr(stages, "current_platform", CpuPlatform())
    assert stages.fused_flow_head_enabled(True, dense=True) is True
    assert stages.fused_flow_head_enabled(True, dense=False) is False
    assert stages.fused_flow_head_enabled(False, dense=True) is False
