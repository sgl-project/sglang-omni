# SPDX-License-Identifier: Apache-2.0
"""Acoustic slot capacity, sampling parity, and accelerator replay."""

from __future__ import annotations

import copy
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.tail_attention import (
    CacheRows,
    cached_block_attention,
    supports_cached_attention,
)
from sglang_omni.platforms import current_platform

import_dots_tts()

from dots_tts.models.dots_tts.config import _DiTConfig, _EncoderConfig
from dots_tts.modules.backbone.dit import DiT
from dots_tts.modules.backbone.encoder import VAESemanticEncoder
from dots_tts.modules.backbone.layers import RotaryEmbedding

from sglang_omni.models.dots_tts import tail
from sglang_omni.models.dots_tts.flow_head import DotsTTSFlowHead
from tests.unit_test.fixtures.accelerator import require_cuda, require_device_streams
from tests.unit_test.fixtures.torch_backend_flags import (  # noqa: F401  # fixture
    CublasFlagSetter,
    cublas_flags,
)

FM_HIDDEN = 32
LATENT_DIM = 6
PATCH_SIZE = 2
NFE = 2


@pytest.mark.parametrize(
    "platform_type,device_type",
    [
        ("cpu", "cpu"),
        ("cuda", "cuda"),
        ("rocm", "cuda"),
        ("xpu", "xpu"),
        ("npu", "npu"),
        ("npu", "xpu"),
    ],
)
def test_attention_context_preserves_policy_outside_npu(
    monkeypatch: pytest.MonkeyPatch, platform_type: str, device_type: str
) -> None:
    monkeypatch.setattr(
        tail,
        "current_platform",
        SimpleNamespace(
            is_npu=lambda: platform_type == "npu", device_type=platform_type
        ),
    )
    npu_context = platform_type == "npu" and device_type == "npu"
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with tail.attention_context(SimpleNamespace(type=device_type)):
            assert torch.backends.cuda.flash_sdp_enabled() == npu_context
            assert torch.backends.cuda.mem_efficient_sdp_enabled() != npu_context
            assert torch.backends.cuda.math_sdp_enabled() != npu_context
        assert torch.backends.cuda.flash_sdp_enabled()
        assert not torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.math_sdp_enabled()


def test_batched_tail_mask_hides_padding_and_preserves_causality() -> None:
    mask = tail.batched_causal_update_mask(
        capacity_tokens=4,
        valid_persistent=torch.tensor([1, 3]),
        prev_len=2,
        current_len=2,
    )

    assert mask.shape == (2, 1, 4, 8)
    assert mask[0, 0].tolist() == [
        [True, False, False, False, True, False, False, False],
        [True, False, False, False, True, True, False, False],
        [True, False, False, False, True, True, True, True],
        [True, False, False, False, True, True, True, True],
    ]
    assert mask[1, 0].tolist() == [
        [True, True, True, False, True, False, False, False],
        [True, True, True, False, True, True, False, False],
        [True, True, True, False, True, True, True, True],
        [True, True, True, False, True, True, True, True],
    ]


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "npu",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not current_platform.is_npu(), reason="requires NPU"
                ),
            ],
        ),
    ],
)
def test_tail_rotary_preserves_float32_without_changing_other_instances(
    monkeypatch: pytest.MonkeyPatch, device_type: str
) -> None:
    unrelated_rotary = RotaryEmbedding(8)
    original_forward = type(unrelated_rotary).forward
    device = torch.device(device_type)
    acoustic_tail = build_tail(TailModel().to(device), slots=1, device=device)
    if device_type == "cpu":
        assert acoustic_tail.dit_rotary.forward.__func__ is original_forward
        return
    else:
        pass
    assert acoustic_tail.dit_rotary.forward.__func__ is tail.rotary_forward
    positions = torch.tensor(
        [0, 255, 256, 257, 4095, 4096, 4097], dtype=torch.float32, device=device
    )
    expected = original_forward(acoustic_tail.dit_rotary, positions)
    original_einsum = torch.einsum
    autocast_states: list[bool] = []

    def observed_einsum(
        equation: str, position_values: torch.Tensor, frequencies: torch.Tensor
    ) -> torch.Tensor:
        autocast_states.append(torch.is_autocast_enabled(position_values.device.type))
        return original_einsum(equation, position_values, frequencies)

    monkeypatch.setattr(torch, "einsum", observed_einsum)
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        actual = acoustic_tail.dit_rotary(positions)
    assert autocast_states == [False]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert type(unrelated_rotary).forward is original_forward
    assert unrelated_rotary.forward.__func__ is original_forward


class TailModel(torch.nn.Module):
    def __init__(self, mode: Literal["meanflow", "flow_matching"] = "meanflow") -> None:
        super().__init__()
        self.velocity_field_predictor = DiT(
            in_dim=FM_HIDDEN,
            out_dim=LATENT_DIM,
            transformer_config=_DiTConfig(
                num_layers=2,
                num_heads=2,
                hidden_size=FM_HIDDEN,
                ffn_hidden_size=64,
                modulation=True,
                qk_norm=True,
                rotary_bias=True,
            ),
            mode=mode,
        )
        self.coordinate_proj = torch.nn.Linear(LATENT_DIM, FM_HIDDEN)
        self.latent_proj = torch.nn.Linear(LATENT_DIM, FM_HIDDEN)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, 0.2)


def patch_encoder() -> VAESemanticEncoder:
    encoder_config = _EncoderConfig(
        num_layers=1,
        num_heads=2,
        hidden_size=FM_HIDDEN,
        ffn_hidden_size=64,
        causal=True,
    )
    config = type(
        "_EncoderConfigStub",
        (),
        {"patch_size": PATCH_SIZE, "PatchEncoder": encoder_config},
    )()
    return VAESemanticEncoder(in_dim=LATENT_DIM, out_dim=FM_HIDDEN, config=config)


def build_tail(
    model: TailModel,
    *,
    slots: int,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    patch_capacity: int = 8,
    nfe: int = NFE,
    optimize: bool = False,
    mode: Literal["meanflow", "flow_matching"] = "meanflow",
    null_hidden_row: torch.Tensor | None = None,
    max_graph_batch: int | None = None,
) -> tail.DotsTtsAcousticTail:
    encoder = patch_encoder().to(device=device, dtype=dtype)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.normal_(0.0, 0.2)
    resolved_null = null_hidden_row
    if mode == "flow_matching" and resolved_null is None:
        resolved_null = torch.zeros(1, FM_HIDDEN, device=device, dtype=dtype)
    else:
        pass
    return tail.DotsTtsAcousticTail(
        dit=tail.fuse_dit_for_inference(model),
        coordinate_proj=model.coordinate_proj,
        latent_proj=model.latent_proj,
        patch_encoder=encoder,
        spec=tail.DotsTtsTailSpec(
            nfe=nfe,
            patch_capacity=patch_capacity,
            num_slots=slots,
            hidden_patch_size=1,
            latent_patch_size=PATCH_SIZE,
            latent_dim=LATENT_DIM,
            fm_hidden_size=FM_HIDDEN,
            mode=mode,
            max_graph_batch=max_graph_batch,
        ),
        device=device,
        dtype=dtype,
        optimize=optimize,
        null_hidden_row=resolved_null,
    )


def reference_meanflow(
    dit: torch.nn.Module,
    coordinate_proj: torch.nn.Module,
    sequence: torch.Tensor,
    fm_seq_len: int,
    g_cond: torch.Tensor,
) -> torch.Tensor:
    total = fm_seq_len + PATCH_SIZE
    x_base = sequence.new_zeros(1, total, FM_HIDDEN)
    x_base[:, :fm_seq_len] = sequence[:, :fm_seq_len]
    mask = torch.zeros((1, total, total), dtype=torch.bool)
    block_start = fm_seq_len - 1
    if block_start:
        mask[:, :block_start, :block_start] = torch.ones(
            block_start, block_start, dtype=torch.bool
        ).tril()
    else:
        pass
    mask[:, block_start:fm_seq_len, :fm_seq_len] = True
    mask[:, block_start:fm_seq_len, fm_seq_len:] = True
    mask[:, fm_seq_len:, :] = True
    positions = torch.arange(total, dtype=torch.float32).reshape(1, total)
    latent = torch.randn(1, PATCH_SIZE, LATENT_DIM)
    times = torch.linspace(0.0, 1.0, NFE + 1)
    for step in range(NFE):
        value = x_base.clone()
        value[:, fm_seq_len:] = coordinate_proj(latent)
        duration = (times[step + 1] - times[step]).expand(1)
        velocity = dit(
            x=value,
            timesteps=times[step].expand(1),
            duration=duration,
            attn_mask=mask,
            pos_ids=positions,
            g_cond=g_cond,
        )[:, fm_seq_len:]
        latent = (latent + duration.reshape(1, 1, 1) * velocity).clone()
    return latent


@pytest.mark.parametrize(
    ("mode", "steps", "patches"),
    [
        ("meanflow", 4, 3),
        ("flow_matching", 10, 1),
        ("flow_matching", 10, 8),
    ],
)
def test_prompt_history_matches_serial_solver_without_touching_neighbors(
    mode: Literal["meanflow", "flow_matching"], steps: int, patches: int
) -> None:
    torch.manual_seed(123)
    model = TailModel(mode).eval()
    acoustic = build_tail(model, slots=3, mode=mode, nfe=steps)
    unit = acoustic.spec.unit_len
    slot = 1
    prompt = torch.randn(patches * unit, FM_HIDDEN)
    modulations = acoustic.build_slot_modulations(torch.randn(1, FM_HIDDEN))
    branch_ids = acoustic.branch_indices([slot])
    history = prompt.unsqueeze(0)
    if mode == "flow_matching":
        unconditional = prompt.clone()
        unconditional[::unit] = 0
        history = torch.stack((prompt, unconditional))
    else:
        pass
    length = prompt.size(0) - unit
    keys = acoustic.dit_k.clone()
    values = acoustic.dit_v.clone()
    if length:
        rotary = acoustic.dit_rotary(torch.arange(length).float()[None])

        def collect(
            layer: int, block: torch.nn.Module, hidden: torch.Tensor
        ) -> torch.Tensor:
            output, key, value = tail.project_attention(
                block.attn,
                hidden,
                num_heads=acoustic.dit_heads,
                head_dim=acoustic.dit_head_dim,
                rotary_cos=rotary.cos(),
                rotary_sin=rotary.sin(),
                is_causal=True,
            )
            keys[step, layer, branch_ids, :, :length] = key
            values[step, layer, branch_ids, :, :length] = value
            return output

        with tail.attention_context(acoustic.device):
            for step in range(steps):
                acoustic.dit.run_modulated_blocks(
                    x=history[:, :length].contiguous(),
                    all_mods=modulations[step].reshape(len(branch_ids), -1),
                    attention=collect,
                )
    else:
        pass

    with patch.object(
        acoustic.dit, "run_modulated_blocks", wraps=acoustic.dit.run_modulated_blocks
    ) as forward:
        acoustic.seed_fm_history(slot, fm_rows=prompt, all_mods=modulations)

    assert forward.call_count == int(length > 0)
    torch.testing.assert_close(acoustic.dit_k, keys)
    torch.testing.assert_close(acoustic.dit_v, values)
    torch.testing.assert_close(acoustic.window[branch_ids], history[:, length:])


@pytest.mark.parametrize("slot", [-1, 2])
def test_history_rejects_out_of_pool_slots_before_seeding(slot: int) -> None:
    torch.manual_seed(14)
    acoustic = build_tail(TailModel().eval(), slots=2)
    prompt = torch.randn(acoustic.spec.unit_len, FM_HIDDEN)
    mods = acoustic.build_slot_modulations(torch.randn(1, FM_HIDDEN))

    with pytest.raises(ValueError, match="outside request pool"):
        acoustic.seed_fm_history(slot, fm_rows=prompt, all_mods=mods)

    assert not acoustic.all_mods.count_nonzero()
    assert not acoustic.window.count_nonzero()
    assert acoustic.fm_sequence_lengths == [0, 0]


def test_long_cfg_history_matches_full_batch_across_solver_chunks() -> None:
    torch.manual_seed(17)
    steps = 10
    patches = 138
    acoustic = build_tail(
        TailModel("flow_matching").eval(),
        mode="flow_matching",
        nfe=steps,
        slots=2,
        patch_capacity=patches,
    )
    prompt = torch.randn(patches * acoustic.spec.unit_len, FM_HIDDEN)
    mods = acoustic.build_slot_modulations(torch.randn(1, FM_HIDDEN))
    reference = copy.deepcopy(acoustic)
    with patch.object(tail, "HISTORY_TOKEN_BUDGET", prompt.size(0) * 2 * steps):
        reference.seed_fm_history(1, fm_rows=prompt, all_mods=mods)

    with patch.object(
        acoustic.dit, "run_modulated_blocks", wraps=acoustic.dit.run_modulated_blocks
    ) as forward:
        acoustic.seed_fm_history(1, fm_rows=prompt, all_mods=mods)

    assert [call.kwargs["x"].size(0) for call in forward.call_args_list] == [18, 2]
    torch.testing.assert_close(acoustic.dit_k, reference.dit_k)
    torch.testing.assert_close(acoustic.dit_v, reference.dit_v)
    torch.testing.assert_close(acoustic.window, reference.window)


@pytest.mark.parametrize("slots", [1, 2])
def test_kv_cached_tail_matches_full_recompute(slots: int) -> None:
    torch.manual_seed(1234)
    model = TailModel().eval()
    acoustic_tail = build_tail(model, slots=slots)
    unit = acoustic_tail.spec.unit_len
    g_cond = torch.randn(1, FM_HIDDEN)
    grid = torch.linspace(0.0, 1.0, NFE + 1)
    mods = acoustic_tail.dit.build_mods(
        grid[:-1], duration=grid[1:] - grid[:-1], g_cond=g_cond
    )
    prompt_rows = torch.randn(3 * unit, FM_HIDDEN)
    slot = acoustic_tail.acquire_slot()
    acoustic_tail.seed_fm_history(slot, fm_rows=prompt_rows, all_mods=mods)
    sequence = torch.zeros(1, acoustic_tail.spec.dit_cache_tokens + unit, FM_HIDDEN)
    sequence[0, : prompt_rows.size(0)] = prompt_rows
    sequence_len = prompt_rows.size(0)

    hidden = torch.randn(1, FM_HIDDEN)
    sequence[0, sequence_len] = hidden[0]
    sequence_len += 1
    torch.manual_seed(9)
    expected = reference_meanflow(
        acoustic_tail.dit,
        model.coordinate_proj,
        sequence,
        sequence_len,
        g_cond,
    )
    torch.manual_seed(9)
    actual = acoustic_tail.sample_patches([slot], fm_hidden_rows=hidden)

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    assert acoustic_tail.dit_contiguous_view_steps == NFE


def test_tail_slots_are_bounded_and_reusable() -> None:
    acoustic_tail = build_tail(TailModel().eval(), slots=2)
    first = acoustic_tail.acquire_slot()
    second = acoustic_tail.acquire_slot()
    try:
        acoustic_tail.acquire_slot()
    except RuntimeError as error:
        message = str(error)
        assert "ran out of slots" in message
        assert "admission failed" in message
        assert "does not silently shrink" in message
        assert "raise max_running_requests" in message
    else:
        raise AssertionError("slot exhaustion must fail")
    acoustic_tail.release_slot(first)
    acoustic_tail.release_slot(second)
    assert acoustic_tail.acquire_slot() == first
    assert acoustic_tail.acquire_slot() == second


def test_estimate_acoustic_pool_bytes_matches_allocated_tensors() -> None:
    acoustic_tail = build_tail(TailModel().eval(), slots=2, patch_capacity=8)
    estimate = acoustic_tail.pool_memory_estimate(acoustic_tail.mods_width)
    assert estimate.total_bytes == acoustic_tail.allocated_pool_bytes()
    assert estimate.num_slots == 2
    assert estimate.patch_capacity == 8
    assert estimate.bytes_per_slot == estimate.total_bytes // 2
    double = tail.estimate_acoustic_pool_bytes(
        spec=tail.DotsTtsTailSpec(
            nfe=NFE,
            patch_capacity=8,
            num_slots=4,
            hidden_patch_size=1,
            latent_patch_size=PATCH_SIZE,
            latent_dim=LATENT_DIM,
            fm_hidden_size=FM_HIDDEN,
        ),
        dit_layers=acoustic_tail.dit_layers,
        dit_heads=acoustic_tail.dit_heads,
        dit_head_dim=acoustic_tail.dit_head_dim,
        encoder_layers=acoustic_tail.encoder_layers,
        encoder_heads=acoustic_tail.encoder_heads,
        encoder_head_dim=acoustic_tail.encoder_head_dim,
        encoder_block=acoustic_tail.encoder_block,
        encoder_conv_channels=int(acoustic_tail.encoder.ds_proj.in_channels),
        encoder_conv_padding=int(acoustic_tail.encoder.ds_proj.left_padding),
        mods_width=acoustic_tail.mods_width,
        dtype=acoustic_tail.dtype,
    )
    assert double.dit_kv_bytes == 2 * estimate.dit_kv_bytes
    assert double.encoder_kv_bytes == 2 * estimate.encoder_kv_bytes
    assert double.scratch_bytes == 2 * estimate.scratch_bytes


def test_cpu_tail_skips_graph_padding_slot() -> None:
    acoustic_tail = build_tail(
        TailModel().eval(), slots=6, patch_capacity=35, optimize=True
    )
    assert acoustic_tail.padding_slot_id is None
    assert acoustic_tail.dit_k.size(2) == acoustic_tail.encoder_k.size(1) == 6


@pytest.mark.accelerator
@pytest.mark.parametrize("slots, state_slots", [(2, 2), (3, 3), (6, 7)])
def test_cuda_tail_reserves_padding_only_for_batch_gaps(
    slots: int, state_slots: int
) -> None:
    device = require_device_streams(tail.GRAPH_CAPTURE_DEVICE_TYPES)
    acoustic_tail = build_tail(
        TailModel().eval().to(device),
        slots=slots,
        device=device,
        patch_capacity=17,
        optimize=True,
    )
    assert acoustic_tail.padding_slot_id == (slots if state_slots > slots else None)
    assert acoustic_tail.dit_k.size(2) == acoustic_tail.encoder_k.size(1) == state_slots
    for rows in (slots - 1, slots):
        latent = torch.randn(rows, PATCH_SIZE, LATENT_DIM, device=device)
        acoustic_tail.encode_feedback(list(reversed(range(rows))), latent)
    assert acoustic_tail.graph_replays["semantic_encoder"] == 2


@pytest.mark.accelerator
def test_graph_batch_cap_skips_the_full_width_direct_graph() -> None:
    device = require_device_streams(tail.GRAPH_CAPTURE_DEVICE_TYPES)
    acoustic_tail = build_tail(
        TailModel().eval().to(device),
        slots=4,
        device=device,
        patch_capacity=17,
        optimize=True,
        max_graph_batch=1,
    )
    assert not acoustic_tail.use_cached_attention
    assert acoustic_tail.padding_slot_id is None
    assert acoustic_tail.dit_k.size(2) == acoustic_tail.encoder_k.size(1) == 4
    assert acoustic_tail.has_captured_graphs
    graphs = (*acoustic_tail.dit_graphs, *acoustic_tail.encoder_graphs)
    assert {batch for batch, _, _ in graphs} == {1}
    latent = torch.randn(4, PATCH_SIZE, LATENT_DIM, device=device)
    acoustic_tail.encode_feedback(list(range(4)), latent)
    assert acoustic_tail.graph_misses["semantic_encoder"] == 1


def test_validate_acoustic_pool_memory_rejects_when_vram_is_tight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimate = tail.AcousticPoolMemoryEstimate(
        dit_kv_bytes=8 << 30,
        encoder_kv_bytes=2 << 30,
        scratch_bytes=1 << 30,
        aux_bytes=1 << 30,
        total_bytes=12 << 30,
        num_slots=16,
        patch_capacity=501,
        nfe=4,
        dtype=torch.bfloat16,
    )
    device = torch.device("cuda:0")
    device_module = SimpleNamespace(
        device=lambda _device: nullcontext(),
        empty_cache=lambda: None,
        mem_get_info=lambda _device=None: (4 << 30, 80 << 30),
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _device: device_module,
    )
    with pytest.raises(ValueError, match="admission failed at startup") as caught:
        tail.validate_acoustic_pool_memory(estimate, device=device)
    message = str(caught.value)
    assert "Parameters are not changed automatically" in message
    assert "Lower max_running_requests" in message
    assert "about 4 full-length slot(s)" in message

    # Enough free memory passes.
    monkeypatch.setattr(
        device_module,
        "mem_get_info",
        lambda _device=None: (40 << 30, 80 << 30),
    )
    tail.validate_acoustic_pool_memory(estimate, device=device)

    # CPU devices skip the accelerator memory gate.
    tail.validate_acoustic_pool_memory(estimate, device=torch.device("cpu"))


def test_validate_acoustic_pool_memory_releases_cached_blocks_before_sampling_free_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimate = tail.AcousticPoolMemoryEstimate(
        dit_kv_bytes=10,
        encoder_kv_bytes=0,
        scratch_bytes=0,
        aux_bytes=0,
        total_bytes=10,
        num_slots=1,
        patch_capacity=1,
        nfe=1,
        dtype=torch.uint8,
    )
    memory = {"free": 10}
    device_module = SimpleNamespace(
        device=lambda _device: nullcontext(),
        empty_cache=lambda: memory.update(free=12),
        mem_get_info=lambda _device=None: (memory["free"], 20),
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _device: device_module,
    )

    tail.validate_acoustic_pool_memory(
        estimate,
        device=torch.device("cuda:0"),
    )


def test_permuted_full_pool_matches_fragmented_gather_fallback() -> None:
    torch.manual_seed(1234)
    permuted = build_tail(TailModel().eval(), slots=2)
    torch.manual_seed(1234)
    fallback = build_tail(TailModel().eval(), slots=3)
    permuted_slots = [permuted.acquire_slot(), permuted.acquire_slot()][::-1]
    fallback_slots = [
        fallback.acquire_slot(),
        fallback.acquire_slot(),
        fallback.acquire_slot(),
    ]
    fallback.release_slot(fallback_slots.pop(1))

    grid = torch.linspace(0.0, 1.0, NFE + 1)
    for row, units in enumerate((3, 2)):
        g_cond = torch.randn(1, FM_HIDDEN)
        mods = permuted.dit.build_mods(
            grid[:-1], duration=grid[1:] - grid[:-1], g_cond=g_cond
        )
        history = torch.randn(units * permuted.spec.unit_len, FM_HIDDEN)
        for acoustic_tail, slot in (
            (permuted, permuted_slots[row]),
            (fallback, fallback_slots[row]),
        ):
            acoustic_tail.seed_fm_history(slot, fm_rows=history, all_mods=mods)
            acoustic_tail.initialize_slot_rng(slot, 100 + row)

    hidden = torch.randn(2, FM_HIDDEN)
    actual = permuted.sample_patches(permuted_slots, fm_hidden_rows=hidden)
    expected = fallback.sample_patches(fallback_slots, fm_hidden_rows=hidden)

    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    assert permuted.dit_contiguous_view_steps == 0
    assert fallback.dit_contiguous_view_steps == 0


def test_request_release_forgets_slot_before_it_can_be_reused() -> None:
    released = []
    flow = SimpleNamespace(tail=SimpleNamespace(release_slot=released.append))
    state = SimpleNamespace(slot=3)

    DotsTTSFlowHead.release_request(flow, state)
    DotsTTSFlowHead.release_request(flow, state)

    assert state.slot is None
    assert released == [3]


def test_fused_dit_builds_modulations_with_bfloat16_weights() -> None:
    model = TailModel().eval().to(torch.bfloat16)
    dit = tail.fuse_dit_for_inference(model)
    steps = torch.tensor([0.0, 0.5], dtype=torch.bfloat16)

    mods = dit.build_mods(steps, duration=torch.full_like(steps, 0.5))

    assert mods.dtype == torch.bfloat16


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_npu(), reason="requires NPU")
def test_npu_eager_feedback_matches_full_encoder() -> None:
    device_module = torch.get_device_module(current_platform.device_type)
    if not device_module.is_available():
        pytest.skip("NPU is unavailable")
    else:
        pass
    device = torch.device(current_platform.device_type, device_module.current_device())
    torch.manual_seed(1234)
    model = TailModel().eval().to(device=device, dtype=torch.bfloat16)
    acoustic_tail = build_tail(model, slots=2, device=device, dtype=torch.bfloat16)
    reference_encoder = copy.deepcopy(acoustic_tail.encoder)
    slot = acoustic_tail.acquire_slot()
    latent_history: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(3):
            latent_patch = torch.randn(
                1, PATCH_SIZE, LATENT_DIM, device=device, dtype=torch.bfloat16
            )
            latent_history.append(latent_patch)
            expected = reference_encoder(torch.cat(latent_history, dim=1))[:, -1]
            actual = acoustic_tail.encode_feedback([slot], latent_patch)
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "mode,dtype,patch_tolerance,feedback_tolerance",
    [
        pytest.param("meanflow", torch.bfloat16, 2e-2, 2e-2, id="meanflow"),
        pytest.param(
            "flow_matching", torch.float32, 1e-4, 1e-4, id="flow_matching_fp32"
        ),
        # note (0xtoward): BF16 bucket padding and recurrent commits peaked at 0.0486 (patch) and 0.0206 (feedback) on A100, and 0.0293 (feedback) on H100; flow_matching_fp32 guards exact parity at 1e-4.
        pytest.param("flow_matching", torch.bfloat16, 5e-2, 3.5e-2, id="flow_matching"),
    ],
)
def test_batched_tail_cuda_graph_matches_eager_for_dynamic_slot_order(
    mode: Literal["meanflow", "flow_matching"],
    dtype: torch.dtype,
    patch_tolerance: float,
    feedback_tolerance: float,
    monkeypatch: pytest.MonkeyPatch,
    cublas_flags: CublasFlagSetter,
) -> None:
    device = require_device_streams(tail.GRAPH_CAPTURE_DEVICE_TYPES)
    cublas_flags("allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    torch.manual_seed(1234)
    eager_model = TailModel(mode).eval().to(device=device, dtype=dtype)
    graph_model = copy.deepcopy(eager_model)
    null_row = torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
    torch.manual_seed(9)
    eager = build_tail(
        eager_model,
        slots=8,
        device=device,
        dtype=dtype,
        patch_capacity=36,
        mode=mode,
        null_hidden_row=null_row,
    )
    torch.manual_seed(9)
    graph = build_tail(
        graph_model,
        slots=8,
        device=device,
        dtype=dtype,
        patch_capacity=36,
        mode=mode,
        null_hidden_row=null_row,
        optimize=True,
    )

    assert eager.padding_slot_id is None
    assert eager.dit_k.size(2) == 8 * eager.spec.branch_count
    assert eager.encoder_k.size(1) == 8
    assert graph.has_captured_graphs
    expected_graphs = 4 if graph.use_cached_attention else 10
    assert len(graph.dit_graphs) == len(graph.encoder_graphs) == expected_graphs

    for slot in range(8):
        patches = 17 - slot
        history = torch.randn(
            patches * graph.spec.unit_len, FM_HIDDEN, device=device, dtype=dtype
        )
        prompt = torch.randn(
            1, patches * PATCH_SIZE, LATENT_DIM, device=device, dtype=dtype
        )
        speaker = torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
        for acoustic_tail in (eager, graph):
            assert acoustic_tail.acquire_slot() == slot
            acoustic_tail.seed_fm_history(
                slot,
                fm_rows=history,
                all_mods=acoustic_tail.build_slot_modulations(speaker),
            )
            acoustic_tail.encode_prompt_patches(slot, prompt)
            acoustic_tail.initialize_slot_rng(slot, 100 + slot)

    def check_step(slots: list[int], scales: list[float]) -> None:
        hidden = torch.randn(len(slots), FM_HIDDEN, device=device, dtype=dtype)
        guidance = hidden.new_tensor(scales) if mode == "flow_matching" else None
        eager_latent = eager.sample_patches(
            slots, fm_hidden_rows=hidden, guidance_scales=guidance
        )
        graph_latent = graph.sample_patches(
            slots, fm_hidden_rows=hidden, guidance_scales=guidance
        )
        torch.testing.assert_close(
            graph_latent, eager_latent, rtol=patch_tolerance, atol=patch_tolerance
        )
        eager_feedback = eager.encode_feedback(slots, eager_latent)
        graph_feedback = graph.encode_feedback(slots, graph_latent)
        torch.testing.assert_close(
            graph_feedback,
            eager_feedback,
            rtol=feedback_tolerance,
            atol=feedback_tolerance,
        )

    for slots, scales in (
        ([7, 2, 5, 0, 6, 1, 4, 3], [1.0, 2.5, 1.5, 0.5, 2.0, 0.0, 1.5, 3.0]),
        ([0, 1], [0.5, 2.5]),
        ([0, 1], [1.5, 0.5]),
        ([1, 2], [0.0, 2.0]),
        ([2], [2.5]),
        ([3, 0, 1], [1.5, 0.5, 3.0]),
        ([3, 1], [1.5, 3.0]),
        ([0, 1], [1.0, 0.5]),
        ([0, 1], [2.0, 1.0]),
    ):
        check_step(slots, scales)

    assert graph.graph_replays == {mode: 9, "semantic_encoder": 9}
    assert not graph.graph_misses
    assert not graph.direct_by_shape

    check_step(list(range(8)), [1.0, 2.5, 1.5, 0.5, 2.0, 0.0, 1.5, 3.0])
    assert graph.graph_replays == {mode: 10, "semantic_encoder": 10}
    if graph.use_cached_attention:
        assert graph.dit_contiguous_view_steps == 0
        assert not graph.direct_by_shape
    else:
        assert graph.dit_contiguous_view_steps == NFE
        assert graph.direct_by_shape.total() == 2

    # A 34-patch prompt exceeds both 32-patch graph buckets but fits the pool.
    history = torch.randn(
        34 * graph.spec.unit_len, FM_HIDDEN, device=device, dtype=dtype
    )
    prompt = torch.randn(1, 34 * PATCH_SIZE, LATENT_DIM, device=device, dtype=dtype)
    hidden = torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
    guidance = hidden.new_tensor([1.5]) if mode == "flow_matching" else None
    speaker = torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
    outputs = []
    for acoustic_tail in (eager, graph):
        acoustic_tail.release_slot(0)
        assert acoustic_tail.acquire_slot() == 0
        acoustic_tail.seed_fm_history(
            0, fm_rows=history, all_mods=acoustic_tail.build_slot_modulations(speaker)
        )
        acoustic_tail.encode_prompt_patches(0, prompt)
        acoustic_tail.initialize_slot_rng(0, 99)
        latent = acoustic_tail.sample_patches(
            [0], fm_hidden_rows=hidden, guidance_scales=guidance
        )
        outputs.append((latent, acoustic_tail.encode_feedback([0], latent)))
    if graph.use_cached_attention:
        torch.testing.assert_close(
            outputs[0][0], outputs[1][0], atol=patch_tolerance, rtol=patch_tolerance
        )
        torch.testing.assert_close(
            outputs[0][1],
            outputs[1][1],
            atol=feedback_tolerance,
            rtol=feedback_tolerance,
        )
        check_step([0, 1], [1.5, 0.5])
        check_step([1], [2.0])
        assert graph.graph_replays == {mode: 13, "semantic_encoder": 13}
        assert not graph.graph_misses
        return
    else:
        torch.testing.assert_close(outputs[0], outputs[1])
    assert graph.graph_replays == {mode: 10, "semantic_encoder": 10}
    assert graph.graph_misses == {mode: 1, "semantic_encoder": 1}
    assert graph.misses_by_shape == {
        (mode, 1, 33 * graph.spec.unit_len): 1,
        ("semantic_encoder", 1, 34 * graph.encoder_block): 1,
    }
    assert graph.dit_contiguous_view_steps == 2 * NFE
    assert graph.direct_by_shape.total() == 4

    # Slot 0 forces eager execution for both rows. Slot 1 then replays with that KV.
    check_step([0, 1], [1.5, 0.5])
    assert graph.graph_misses == {mode: 2, "semantic_encoder": 2}
    check_step([1], [2.0])
    assert graph.graph_replays == {mode: 11, "semantic_encoder": 11}


@pytest.mark.accelerator
@torch.no_grad()
def test_failed_tail_capture_keeps_later_captures_and_eager_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = require_device_streams(tail.GRAPH_CAPTURE_DEVICE_TYPES)
    dtype = torch.bfloat16
    backend_type = type(current_platform.get_device_graph_backend(device))
    capture = backend_type.capture
    failures: list[int] = []

    @contextmanager
    def fail_first_capture(self: object, **kwargs: object) -> Iterator[object]:
        with capture(self, **kwargs) as graph:
            yield graph
            if not failures:
                failures.append(1)
                raise RuntimeError("injected capture failure")
            else:
                pass

    monkeypatch.setattr(backend_type, "capture", fail_first_capture)
    torch.manual_seed(42)
    acoustic_tail = build_tail(
        TailModel("flow_matching").eval().to(device=device, dtype=dtype),
        slots=8,
        device=device,
        dtype=dtype,
        patch_capacity=36,
        mode="flow_matching",
        optimize=True,
    )
    expected_graphs = 4 if acoustic_tail.use_cached_attention else 10
    assert failures == [1]
    assert (
        len(acoustic_tail.dit_graphs) + len(acoustic_tail.encoder_graphs)
        == 2 * expected_graphs - 1
    )
    slots = list(range(8))
    for slot in slots:
        assert acoustic_tail.acquire_slot() == slot
        acoustic_tail.fm_sequence_lengths[slot] = 4 * acoustic_tail.spec.unit_len
        acoustic_tail.encoder_seq_len[slot] = 3 * acoustic_tail.encoder_block
        acoustic_tail.initialize_slot_rng(slot, slot)
    hidden = torch.randn(len(slots), FM_HIDDEN, device=device, dtype=dtype)
    latent = acoustic_tail.sample_patches(
        slots, fm_hidden_rows=hidden, guidance_scales=hidden.new_ones(len(slots))
    )
    feedback = acoustic_tail.encode_feedback(slots, latent)
    torch.get_device_module(device).synchronize(device)
    assert torch.isfinite(feedback).all()


def test_validate_acoustic_pool_memory_gates_xpu_through_xpu_memory_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimate = tail.AcousticPoolMemoryEstimate(
        dit_kv_bytes=11 << 30,
        encoder_kv_bytes=2 << 30,
        scratch_bytes=4 << 30,
        aux_bytes=0,
        total_bytes=17 << 30,
        num_slots=16,
        patch_capacity=501,
        nfe=4,
        dtype=torch.bfloat16,
    )
    memory = {"free": 16 << 30, "released": 0}

    def cuda_untouched(device: torch.device | None = None) -> None:
        raise AssertionError("the XPU gate must not query CUDA")

    monkeypatch.setattr(torch.cuda, "device", cuda_untouched)
    monkeypatch.setattr(torch.cuda, "empty_cache", cuda_untouched)
    monkeypatch.setattr(torch.cuda, "mem_get_info", cuda_untouched)
    monkeypatch.setattr(torch.xpu, "device", lambda _device: nullcontext())
    monkeypatch.setattr(
        torch.xpu,
        "empty_cache",
        lambda: memory.update(released=memory["released"] + 1),
    )
    monkeypatch.setattr(
        torch.xpu,
        "mem_get_info",
        lambda _device=None: (memory["free"], 24 << 30),
    )
    device = torch.device("xpu:0")

    with pytest.raises(ValueError, match="admission failed at startup") as caught:
        tail.validate_acoustic_pool_memory(estimate, device=device)
    assert memory["released"] == 1
    assert "only 16.00 GiB is free on xpu:0" in str(caught.value)
    assert "Lower max_running_requests" in str(caught.value)

    memory["free"] = 40 << 30
    tail.validate_acoustic_pool_memory(estimate, device=device)
    assert memory["released"] == 2


def test_flow_matching_tail_batch_matches_single_slot_cfg() -> None:
    torch.manual_seed(77)
    null_row = torch.randn(1, FM_HIDDEN)
    single_model = TailModel(mode="flow_matching").eval()
    batched_model = copy.deepcopy(single_model)
    torch.manual_seed(11)
    single_a = build_tail(
        single_model,
        slots=1,
        mode="flow_matching",
        null_hidden_row=null_row,
    )
    torch.manual_seed(11)
    single_b = build_tail(
        copy.deepcopy(single_model),
        slots=1,
        mode="flow_matching",
        null_hidden_row=null_row,
    )
    torch.manual_seed(11)
    batched = build_tail(
        batched_model,
        slots=3,
        mode="flow_matching",
        null_hidden_row=null_row,
    )
    slot_a = single_a.acquire_slot()
    slot_b = single_b.acquire_slot()
    batch_slots = [batched.acquire_slot(), batched.acquire_slot()]
    speaker_a = torch.randn(1, FM_HIDDEN)
    speaker_b = torch.randn(1, FM_HIDDEN)
    mods_a = single_a.build_slot_modulations(speaker_a)
    mods_b = single_b.build_slot_modulations(speaker_b)
    unit = batched.spec.unit_len
    history_a = torch.randn(2 * unit, FM_HIDDEN)
    history_b = torch.randn(unit, FM_HIDDEN)

    single_a.seed_fm_history(slot_a, fm_rows=history_a, all_mods=mods_a)
    single_b.seed_fm_history(slot_b, fm_rows=history_b, all_mods=mods_b)
    batched.seed_fm_history(batch_slots[0], fm_rows=history_a, all_mods=mods_a)
    batched.seed_fm_history(batch_slots[1], fm_rows=history_b, all_mods=mods_b)

    hidden = torch.randn(2, FM_HIDDEN)
    single_a.initialize_slot_rng(slot_a, 20)
    single_b.initialize_slot_rng(slot_b, 21)
    for row, slot in enumerate(batch_slots):
        batched.initialize_slot_rng(slot, 20 + row)
    scales = torch.tensor([1.5, 3.0], dtype=torch.float32)

    expected_a = single_a.sample_patches(
        [slot_a],
        fm_hidden_rows=hidden[0:1],
        guidance_scales=scales[0:1],
    )
    expected_b = single_b.sample_patches(
        [slot_b],
        fm_hidden_rows=hidden[1:2],
        guidance_scales=scales[1:2],
    )
    actual = batched.sample_patches(
        batch_slots,
        fm_hidden_rows=hidden,
        guidance_scales=scales,
    )
    torch.testing.assert_close(actual[0:1], expected_a, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(actual[1:2], expected_b, rtol=2e-4, atol=2e-4)


@torch.inference_mode()
def test_reused_flow_matching_slot_honors_guidance_and_patch_capacity() -> None:
    torch.manual_seed(91)
    acoustic_tail = build_tail(
        TailModel(mode="flow_matching").eval(),
        slots=1,
        patch_capacity=2,
        mode="flow_matching",
    )
    history = torch.randn(acoustic_tail.spec.unit_len, FM_HIDDEN)
    hidden = torch.randn(1, FM_HIDDEN)
    modulations = acoustic_tail.build_slot_modulations(torch.randn(1, FM_HIDDEN))
    samples: list[torch.Tensor] = []
    for scales in (torch.tensor([2.5]), torch.tensor([1.0]), torch.tensor([2.5])):
        slot = acoustic_tail.acquire_slot()
        acoustic_tail.seed_fm_history(slot, fm_rows=history, all_mods=modulations)
        acoustic_tail.initialize_slot_rng(slot, 42)
        sampled = acoustic_tail.sample_patches(
            [slot], fm_hidden_rows=hidden, guidance_scales=scales
        )
        samples.append(sampled)
        with pytest.raises(RuntimeError, match="flow history exceeded patch capacity"):
            acoustic_tail.sample_patches(
                [slot], fm_hidden_rows=hidden, guidance_scales=scales
            )
        acoustic_tail.release_slot(slot)
    torch.testing.assert_close(samples[0], samples[2])
    assert not torch.allclose(samples[0], samples[1])


@pytest.mark.parametrize("mode", ["meanflow", "flow_matching"])
@pytest.mark.parametrize("view_slots,indexed_slots", [([1], [2]), ([1, 2], [2, 0])])
@torch.inference_mode()
def test_direct_view_matches_indexed_decode(
    mode: Literal["meanflow", "flow_matching"],
    view_slots: list[int],
    indexed_slots: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = len(view_slots)
    torch.manual_seed(83)
    hidden = torch.randn(2, batch, FM_HIDDEN)
    scales = torch.arange(batch) + 0.5 if mode == "flow_matching" else None

    def decode(slots: list[int]) -> list[torch.Tensor]:
        torch.manual_seed(17)
        acoustic = build_tail(TailModel(mode).eval(), slots=3, mode=mode)
        for row, slot in enumerate(slots):
            mods = acoustic.build_slot_modulations(torch.randn(1, FM_HIDDEN))
            history = torch.randn((row + 1) * acoustic.spec.unit_len, FM_HIDDEN)
            acoustic.initialize_slot_rng(slot, 42 + row)
            acoustic.seed_fm_history(slot, fm_rows=history, all_mods=mods)
            acoustic.encode_prompt_patches(
                slot, torch.randn(1, (row + 1) * PATCH_SIZE, LATENT_DIM)
            )
        outputs = []
        for conditioning in hidden:
            latent = acoustic.sample_patches(
                slots,
                fm_hidden_rows=conditioning,
                guidance_scales=scales,
            )
            outputs.extend((latent, acoustic.encode_feedback(slots, latent)))
        assert acoustic.misses_by_shape.total() == 4
        assert acoustic.direct_by_shape.total() == (4 if slots == view_slots else 0)
        return outputs

    actual = decode(view_slots)
    if batch == 1:
        # A singleton cannot fragment naturally.
        monkeypatch.setattr(tail, "contiguous_slot_start", lambda slots: None)
    else:
        pass
    expected = decode(indexed_slots)
    torch.testing.assert_close(actual, expected)


def test_tail_import_does_not_require_triton_or_dots_package() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import sglang_omni.platforms\n"
            "sys.modules['triton'] = sys.modules['dots_tts'] = None\n"
            "from sglang_omni.models.dots_tts import tail\n"
            "assert sys.modules['triton'] is None and sys.modules['dots_tts'] is None",
        ],
        check=True,
    )


def reference_cached_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
    cache_rows: CacheRows,
) -> torch.Tensor:
    previous = cache_rows.commit_tokens
    result = torch.zeros_like(query)
    for i, (slot, start, live) in enumerate(
        zip(
            cache_rows.slots.tolist(),
            cache_rows.starts.tolist(),
            cache_rows.live_mask.tolist(),
            strict=True,
        )
    ):
        if not live or not 0 <= slot < cache_rows.real_slots:
            continue
        elif start < 0 or start + previous > key_pool.size(2):
            continue
        else:
            pass
        keys = torch.cat((key_pool[slot, :, :start], key[i]), dim=1)
        values = torch.cat((value_pool[slot, :, :start], value[i]), dim=1)
        for row in range(query.size(2)):
            end = start + row + 1 if row < previous else keys.size(1)
            result[i, :, row : row + 1] = (
                torch.nn.functional.scaled_dot_product_attention(
                    query[i, :, row : row + 1], keys[:, :end], values[:, :end]
                )
            )
        key_pool[slot, :, start : start + previous] = key[i, :, :previous]
        value_pool[slot, :, start : start + previous] = value[i, :, :previous]
    return result.transpose(1, 2)


@pytest.mark.parametrize("mode", ["meanflow", "flow_matching"])
@torch.no_grad()
def test_cached_tail_matches_masked_decode_across_slot_orders(
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["meanflow", "flow_matching"],
) -> None:
    torch.manual_seed(71)
    baseline = build_tail(TailModel(mode).eval(), mode=mode, slots=3)
    monkeypatch.setattr(tail, "supports_cached_attention", lambda *args: True)
    monkeypatch.setattr(tail, "cached_block_attention", reference_cached_attention)
    torch.manual_seed(71)
    cached = build_tail(TailModel(mode).eval(), mode=mode, slots=3, optimize=True)
    assert cached.use_cached_attention
    estimate = cached.pool_memory_estimate(cached.mods_width)
    assert estimate.scratch_bytes == 0
    assert estimate.total_bytes == cached.allocated_pool_bytes()
    assert estimate.total_bytes == sum(
        tensor.nbytes
        for tensor in (
            cached.dit_k,
            cached.dit_v,
            cached.encoder_k,
            cached.encoder_v,
            cached.encoder_conv_tail,
            cached.window,
            cached.all_mods,
        )
    )
    for name in ("dit", "encoder"):
        for suffix in ("scratch_k", "scratch_v", "mask"):
            assert getattr(cached, f"{name}_{suffix}", None) is None

    for slot in range(3):
        prompt = torch.randn((slot + 1) * cached.spec.unit_len, FM_HIDDEN)
        mods = cached.build_slot_modulations(torch.randn(1, FM_HIDDEN))
        for acoustic in (cached, baseline):
            assert acoustic.acquire_slot() == slot
            acoustic.seed_fm_history(slot, fm_rows=prompt, all_mods=mods)
            acoustic.initialize_slot_rng(slot, 10 + slot)
    for slots in ([2, 0], [1, 2, 0], [0, 1]):
        hidden = torch.randn(len(slots), FM_HIDDEN)
        scales = torch.arange(len(slots)).float() if mode == "flow_matching" else None
        expected = baseline.sample_patches(
            slots, fm_hidden_rows=hidden, guidance_scales=scales
        )
        actual = cached.sample_patches(
            slots, fm_hidden_rows=hidden, guidance_scales=scales
        )
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(
            cached.encode_feedback(slots, expected),
            baseline.encode_feedback(slots, expected),
        )
        for slot in slots:
            end = cached.fm_sequence_lengths[slot] - cached.spec.unit_len
            branches = cached.branch_indices([slot])
            for pool in ("dit_k", "dit_v"):
                torch.testing.assert_close(
                    getattr(cached, pool)[:, :, branches, :, :end],
                    getattr(baseline, pool)[:, :, branches, :, :end],
                    rtol=2e-4,
                    atol=2e-4,
                )
        # Masked SDPA also writes a temporary block at the longest prefix.
        assert cached.encoder_seq_len == baseline.encoder_seq_len
        for slot, length in enumerate(cached.encoder_seq_len):
            for pool in ("encoder_k", "encoder_v"):
                live = getattr(cached, pool)[:, slot]
                reference = getattr(baseline, pool)[:, slot]
                torch.testing.assert_close(
                    live[:, :, :length], reference[:, :, :length]
                )
                assert not live[:, :, length:].count_nonzero()


@pytest.mark.parametrize("slots", [[], [-1], [2], [0, 0]])
def test_invalid_live_slots_fail_before_cache_mutation(slots: list[int]) -> None:
    acoustic = build_tail(TailModel().eval(), slots=2)
    with pytest.raises(ValueError, match="slot"):
        acoustic.sample_patches(
            slots, fm_hidden_rows=torch.randn(len(slots), FM_HIDDEN)
        )
    with pytest.raises(ValueError, match="slot"):
        acoustic.encode_feedback(slots, torch.randn(len(slots), PATCH_SIZE, LATENT_DIM))
    assert [acoustic.fm_sequence_lengths[i] for i in range(2)] == [0, 0]
    assert acoustic.encoder_seq_len == [0, 0]


def test_cached_attention_rejects_incompatible_layouts_before_launch() -> None:
    q = torch.empty(2, 3, 4, 16, dtype=torch.bfloat16)
    pool = torch.zeros(3, 3, 7, 16, dtype=q.dtype)
    slots = torch.arange(2)
    live = torch.ones(2, dtype=torch.bool)
    rows = CacheRows(slots, slots, live, 2, 2)
    with pytest.raises(ValueError, match="CUDA"):
        cached_block_attention(q, q, q, pool, pool.clone(), rows)
    for invalid in (
        CacheRows(slots.int(), slots, live, 2, 2),
        CacheRows(slots, slots[:1], live, 2, 2),
        CacheRows(slots, slots, live.long(), 2, 2),
        CacheRows(slots, slots, live, 4, 2),
        CacheRows(slots, slots, live, 2, 5),
    ):
        with pytest.raises(AssertionError):
            cached_block_attention(q, q, q, pool, pool.clone(), invalid)
    for invalid_pool in (pool, pool.float(), pool[:, :2], pool.transpose(0, 1)):
        with pytest.raises(AssertionError):
            cached_block_attention(q, q, q, pool, invalid_pool, rows)
    with pytest.raises(AssertionError):
        cached_block_attention(q, q, q[..., ::2], pool, pool.clone(), rows)


@pytest.mark.accelerator
@pytest.mark.parametrize("previous", [3, 6])
@pytest.mark.parametrize("capacity", [63, 66, 137])
def test_triton_skips_allocated_scratch_and_masked_slots(
    previous: int, capacity: int
) -> None:
    device = require_device_streams()
    if not supports_cached_attention(device, torch.bfloat16, (64, 64), 6):
        pytest.skip("Requires Ampere or newer and Triton")
    else:
        pass
    torch.manual_seed(91)
    q, k, v = torch.randn(8, 6, 3, 2, 64, device=device, dtype=torch.bfloat16).permute(
        2, 0, 3, 1, 4
    )
    keys = torch.randn(6, 2, capacity, 64, device=device, dtype=q.dtype)
    values = torch.randn_like(keys)
    expected_keys, expected_values = keys.clone(), values.clone()
    rows = CacheRows(
        torch.tensor([2, 0, 5, 5, 1, 3, 4, -1], device=device),
        torch.tensor(
            [capacity - previous, 0, 3, 3, 0, -1, capacity + 1, 0], device=device
        ),
        torch.tensor([True, True, True, False, False, True, True, True], device=device),
        real_slots=5,
        commit_tokens=previous,
    )
    expected = reference_cached_attention(q, k, v, expected_keys, expected_values, rows)
    actual = cached_block_attention(q, k, v, keys, values, rows)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(keys, expected_keys, atol=0, rtol=0)
    torch.testing.assert_close(values, expected_values, atol=0, rtol=0)


@pytest.mark.accelerator
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cached_rotary_matches_separate_fp32_products_exactly(
    dtype: torch.dtype,
) -> None:
    require_cuda()
    device = torch.device("cuda")
    batch, heads, tokens, width = 3, 2, 6, 16
    if not supports_cached_attention(device, dtype, (width, width), tokens):
        pytest.skip("Requires Ampere or newer and Triton")
    else:
        pass
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(73)
        model = TailModel().eval().to(device=device, dtype=dtype)
        attn = tail.fuse_dit_for_inference(model).blocks[0].attn
        hidden = torch.randn(batch, tokens, heads * width, device=device, dtype=dtype)
        angles = torch.randn(batch, tokens, width, device=device)
    cos, sin = angles.cos(), angles.sin()
    starts = torch.tensor([130, 0, 23], device=device)
    slots = torch.tensor([1, 2, 0], device=device)
    rows = CacheRows(slots, starts, slots != 2, real_slots=2, commit_tokens=3)
    keys = torch.zeros(2, heads, 136, width, device=device, dtype=dtype)
    qkv = attn.qkv_proj(hidden).view(batch, tokens, 3, heads, width)
    query, key, _ = qkv.permute(2, 0, 3, 1, 4)
    expected = []
    for value in (attn.q_norm(query), attn.k_norm(key)):
        left, right = value.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        expected.append((value * cos[:, None] + rotated * sin[:, None]).to(dtype))

    with (
        patch.object(
            tail, "cached_block_attention", wraps=cached_block_attention
        ) as attend,
        patch.object(
            tail, "rotate_cached_query_key", wraps=tail.rotate_cached_query_key
        ) as rotate,
    ):
        tail.project_attention(
            attn,
            hidden,
            num_heads=heads,
            head_dim=width,
            rotary_cos=cos,
            rotary_sin=sin,
            kv_buffer=(keys, keys.clone()),
            cache_rows=rows,
        )

    rotate.assert_called_once()
    for actual, reference in zip(attend.call_args.args[:2], expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(
        keys[1, :, 130:133], expected[1][0, :, :3], atol=0, rtol=0
    )


@pytest.mark.accelerator
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_modulation_matches_eager_blocks_exactly(dtype: torch.dtype) -> None:
    require_cuda()
    device = torch.device("cuda")
    if not supports_cached_attention(device, dtype, (16, 16), 6):
        pytest.skip("Requires Ampere or newer and Triton")
    else:
        pass
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(317)
        model = TailModel("flow_matching").eval().to(device=device, dtype=dtype)
        dit = tail.fuse_dit_for_inference(model)
        hidden = torch.randn(3, 6, FM_HIDDEN, device=device, dtype=dtype)
        mods = torch.randn(
            5, dit.fused_adaln[-1].out_features, device=device, dtype=dtype
        )[[3, 0, 2]]

    def attention(
        layer: int, block: torch.nn.Module, value: torch.Tensor
    ) -> torch.Tensor:
        return block.attn.o_proj(value)

    expected = dit.run_modulated_blocks(x=hidden, all_mods=mods, attention=attention)
    actual = tail.run_modulated_blocks(
        dit, x=hidden, all_mods=mods, attention=attention
    )
    with patch.object(
        tail, "run_modulated_blocks", wraps=tail.run_modulated_blocks
    ) as modulated:
        acoustic = build_tail(
            model,
            mode="flow_matching",
            slots=1,
            device=device,
            dtype=dtype,
            optimize=True,
        )
        slot = acoustic.acquire_slot()
        acoustic.seed_fm_history(
            slot,
            fm_rows=torch.randn(
                acoustic.spec.unit_len, FM_HIDDEN, device=device, dtype=dtype
            ),
            all_mods=acoustic.build_slot_modulations(
                torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
            ),
        )
        acoustic.initialize_slot_rng(slot, 7)
        row = torch.randn(1, FM_HIDDEN, device=device, dtype=dtype)
        acoustic.sample_patches(
            [slot], fm_hidden_rows=row, guidance_scales=row.new_ones(1)
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert modulated.call_count == acoustic.spec.nfe


@pytest.mark.accelerator
@torch.no_grad()
@pytest.mark.parametrize("capacity, live_rows", [(8, 5), (16, 9)])
def test_cached_cfg_replay_keeps_padding_state_untouched_past_128_patches(
    capacity: int, live_rows: int
) -> None:
    device = require_device_streams()
    dtype = torch.bfloat16
    if not supports_cached_attention(device, dtype, (16, 16), 6):
        pytest.skip("Requires Ampere or newer and Triton")
    else:
        pass
    torch.manual_seed(42)
    acoustic = build_tail(
        TailModel("flow_matching").eval().to(device=device, dtype=dtype),
        mode="flow_matching",
        slots=capacity,
        device=device,
        dtype=dtype,
        patch_capacity=135,
        optimize=True,
    )
    assert acoustic.use_cached_attention and acoustic.padding_slot_id == capacity
    buckets = tuple(1 << i for i in range(capacity.bit_length()))
    assert acoustic.spec.capture_batch_buckets == buckets
    assert set(acoustic.dit_graphs) == set(acoustic.encoder_graphs) == set(buckets)
    assert acoustic.dit_k.size(2) == acoustic.dit_v.size(2) == 2 * capacity
    assert acoustic.encoder_k.size(1) == acoustic.encoder_v.size(1) == capacity
    estimate = acoustic.pool_memory_estimate(acoustic.mods_width)
    assert estimate.scratch_bytes == 0
    assert estimate.total_bytes == acoustic.allocated_pool_bytes()
    assert estimate.dit_kv_bytes == acoustic.dit_k.nbytes + acoustic.dit_v.nbytes
    assert (
        estimate.encoder_kv_bytes
        == acoustic.encoder_k.nbytes + acoustic.encoder_v.nbytes
    )
    slots = list(reversed(range(live_rows)))
    for slot in range(len(slots)):
        assert acoustic.acquire_slot() == slot
        acoustic.fm_sequence_lengths[slot] = (130 + slot % 4) * acoustic.spec.unit_len
        acoustic.encoder_seq_len[slot] = (129 + slot % 4) * acoustic.encoder_block
        acoustic.initialize_slot_rng(slot, slot)
    padding = [
        acoustic.window[2 * capacity :],
        acoustic.all_mods[:, 2 * capacity :],
        acoustic.encoder_conv_tail[capacity:],
    ]
    for tensor in padding:
        tensor.fill_(17)
    hidden = torch.randn(len(slots), FM_HIDDEN, device=device, dtype=dtype)

    latent = acoustic.sample_patches(
        slots, fm_hidden_rows=hidden, guidance_scales=hidden.new_ones(len(slots))
    )
    feedback = acoustic.encode_feedback(slots, latent)

    assert torch.isfinite(feedback).all()
    assert acoustic.graph_replays == {"flow_matching": 1, "semantic_encoder": 1}
    assert not acoustic.graph_misses
    for tensor in padding:
        assert torch.all(tensor == 17)
    torch.testing.assert_close(acoustic.window[2 * slots[0], 0], hidden[0])
    torch.testing.assert_close(
        acoustic.window[2 * slots[0] + 1, 0], acoustic.null_hidden_row[0]
    )


@pytest.mark.accelerator
def test_pinned_metadata_survives_partial_batches_and_ring_reuse() -> None:
    require_cuda()
    device = torch.device("cuda")
    indices = tail.PinnedHostRing(16, torch.long, device)
    scalars = tail.PinnedHostRing(4, torch.bfloat16, device)
    widths = (8, 4, 2, 12, 6)
    batches = [torch.arange(2 * width).reshape(2, width) + width for width in widths]
    targets = [torch.empty_like(batch, device=device) for batch in batches]
    values = [[0.5, 1.5, 2.5], [3.0], [0.25, 0.75, 1.25, 1.75]]

    for batch, target in zip(batches, targets, strict=True):
        indices.upload(batch.tolist(), target)
    results = [scalars.upload(row) for row in values]

    for slot in indices.slots:
        assert (
            slot.view(slot.capacity).is_contiguous()
            and slot.view(slot.capacity).is_pinned()
        )
    for batch, target in zip(batches, targets, strict=True):
        assert torch.equal(target.cpu(), batch)
    for row, result in zip(values, results, strict=True):
        assert result.is_cuda and result.dtype == torch.bfloat16
        torch.testing.assert_close(
            result.float().cpu(), torch.tensor(row), atol=0, rtol=0
        )
