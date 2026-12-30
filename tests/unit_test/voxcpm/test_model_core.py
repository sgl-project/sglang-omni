# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from torch import nn

from sglang_omni.models.voxcpm_common import core, model
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.audio_vae_arena import (
    AudioVAEGraphRunner,
    AudioVAEStateArena,
)
from sglang_omni.models.voxcpm_common.core import (
    CausalMiniCPMAttention,
    MiniCPMLongRoPE,
    UnifiedCFM,
    VoxCPMLocDiT,
)
from sglang_omni.models.voxcpm_common.diffusion_graph import (
    normalize_diffusion_step_counts,
)
from sglang_omni.models.voxcpm_common.state_pool import VoxCPMRequestStatePool
from sglang_omni.models.voxcpm_common.weights import load_voxcpm_weights
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_device_streams


def cpu_kv_pool() -> MHATokenToKVPool:
    return MHATokenToKVPool(
        size=8,
        page_size=1,
        dtype=torch.float32,
        head_num=1,
        head_dim=4,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )


def test_native_attention_writes_kv() -> None:
    """Both key and value projections must reach the native KV pool."""
    pool = cpu_kv_pool()
    physical_keys, physical_values = pool.get_kv_buffer(0)

    class PackedProjection(nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
            return (
                torch.cat(
                    (hidden_states, hidden_states[:, :4], hidden_states[:, :4]), dim=-1
                ),
                None,
            )

    class OutputProjection(nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
            return hidden_states, None

    class NativeAttention(nn.Module):
        def forward(
            self,
            query: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            batch: SimpleNamespace,
        ) -> torch.Tensor:
            physical_keys[3].copy_(keys.reshape(1, 4))
            physical_values[3].copy_(values.reshape(1, 4))
            return torch.full_like(query, -9)

    attention = CausalMiniCPMAttention.__new__(CausalMiniCPMAttention)
    nn.Module.__init__(attention)
    attention.qkv_proj = PackedProjection()
    attention.o_proj = OutputProjection()
    attention.q_size = 8
    attention.kv_size = 4
    attention.q_norm = None
    attention.rotary_emb = None
    attention.attn = NativeAttention()
    hidden_states = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([1]),
    )
    output = attention(torch.tensor([0]), hidden_states, batch)
    assert torch.equal(physical_keys[3].reshape(-1), hidden_states[0, :4])
    assert torch.equal(physical_values[3].reshape(-1), hidden_states[0, :4])
    assert torch.equal(output, torch.full_like(hidden_states, -9))


def test_request_capacity_uses_effective_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State capacity must not silently fall back to one when an accessor retires."""
    monkeypatch.setattr(
        model, "get_schedule", lambda: SimpleNamespace(max_running_requests=3)
    )
    assert model.max_requests() == 3


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_prefill_uses_audio_feedback_instead_of_placeholder_token_embeddings(
    version: str,
) -> None:
    """Reference and replayed audio positions must feed projected audio into Base LM."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.version = version
    synthesis.feat_encoder = nn.Flatten(start_dim=1)
    synthesis.enc_to_lm_proj = nn.Identity()
    synthesis.base_lm = nn.Identity()
    synthesis.residual_lm = nn.Identity()
    synthesis.fsq_layer = nn.Linear(4, 4, bias=False)
    synthesis.fusion_concat_proj = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        synthesis.fsq_layer.weight.copy_(torch.eye(4) * 2)
        synthesis.fusion_concat_proj.weight.copy_(
            torch.cat((torch.eye(4), torch.eye(4) * 3), dim=1)
        )
    residual_inputs: list[torch.Tensor] = []

    def record_residual(module: nn.Module, arguments: tuple[torch.Tensor, ...]) -> None:
        residual_inputs.append(arguments[0].clone())

    synthesis.residual_lm.register_forward_pre_hook(record_residual)
    observed_inputs: list[torch.Tensor] = []

    def record_inputs(module: nn.Module, arguments: tuple[torch.Tensor, ...]) -> None:
        observed_inputs.append(arguments[0].clone())

    synthesis.base_lm.register_forward_pre_hook(record_inputs)
    synthesis.base_lm.forward = lambda hidden, positions, batch: hidden
    synthesis.residual_lm.forward = lambda hidden, positions, batch: hidden
    embeddings = torch.full((3, 4), -7.0)
    features = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: False, is_extend=lambda: True),
        extend_seq_lens=torch.tensor([3]),
    )
    synthesis.forward_backbone(
        torch.tensor([1, 0, 101]),
        torch.arange(3),
        batch,
        input_embeds=embeddings,
        feat=features,
        feat_mask=torch.tensor([False, True, True]),
        row_ids=None,
    )
    expected = torch.cat((embeddings[:1], features[1:].flatten(1)), dim=0)
    torch.testing.assert_close(observed_inputs[0], expected)
    quantized = expected.clone()
    quantized[1:] *= 2
    audio_embeddings = torch.cat(
        (torch.zeros_like(expected[:1]), features[1:].flatten(1))
    )
    expected_residual = quantized + audio_embeddings * (1 if version == "v1" else 3)
    torch.testing.assert_close(residual_inputs[0], expected_residual)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_decode_reuses_generated_feedback_for_both_backbones(version: str) -> None:
    """Decode must not recompute a different embedding for the residual backbone."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.version = version
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.state_pool = VoxCPMRequestStatePool(
        1, 4, 2, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    row = synthesis.state_pool.acquire("request")
    feedback = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    synthesis.state_pool.feedback[row].copy_(feedback[0])
    synthesis.state_pool.latents[row].fill_(9)

    class Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.observed: torch.Tensor | None = None

        def forward(self, hidden, positions, batch):
            self.observed = hidden.clone()
            return hidden

    class RejectReencoding(nn.Module):
        def forward(self, features, **parameters):
            raise RuntimeError("decode attempted to re-encode retained feedback")

    synthesis.base_lm = Backbone()
    synthesis.residual_lm = Backbone()
    synthesis.fsq_layer = nn.Identity()
    synthesis.feat_encoder = RejectReencoding()
    synthesis.enc_to_lm_proj = nn.Identity()
    synthesis.fusion_concat_proj = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        synthesis.fusion_concat_proj.weight.copy_(
            torch.cat((torch.eye(4), torch.eye(4) * 3), dim=1)
        )
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, seq_lens=torch.tensor([4]))
    synthesis.forward_backbone(
        torch.tensor([row]),
        torch.tensor([3]),
        batch,
        input_embeds=None,
        feat=None,
        feat_mask=None,
        row_ids=None,
    )
    assert torch.equal(synthesis.base_lm.observed, feedback)
    assert torch.equal(
        synthesis.residual_lm.observed, feedback * (2 if version == "v1" else 4)
    )


def test_state_pool_isolates_and_recycles_request_rows():
    pool = VoxCPMRequestStatePool(
        2, 4, 2, 3, device=torch.device("cpu"), dtype=torch.float32
    )
    first = pool.acquire("first")
    second = pool.acquire("second")
    assert first != second
    pool.configure([first, second], temperature=torch.tensor([0.5, 0.9]))
    pool.update(
        torch.tensor([first]),
        feedback=torch.ones(1, 4),
        latents=torch.ones(1, 2, 3),
        stop_flag=torch.ones(1, dtype=torch.long),
    )
    assert pool.feedback[second].count_nonzero() == 0
    assert pool.steps.tolist() == [1, 0, 0]
    assert pool.padding_row == 2
    assert pool.row_for("first") != pool.padding_row
    assert pool.row_for("second") != pool.padding_row

    pool.reset("first")
    recycled = pool.acquire("third")
    assert recycled == first
    assert pool.feedback[recycled].count_nonzero() == 0
    assert pool.temperature[recycled] == 1
    assert pool.row_for("first") is None


def test_state_pool_exhaustion_and_idempotent_reset():
    pool = VoxCPMRequestStatePool(
        1, 2, 1, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    assert pool.acquire("request") == pool.acquire("request")
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.acquire("other")
    pool.reset("missing")
    pool.reset("request")
    assert pool.acquire("other") == 0


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_checkpoint_mean_mode_reaches_solver(
    version: core.VoxCPMVersion, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The V2 nested DiT flag was ignored, zeroing the solver's time delta."""
    local_config = {"hidden_dim": 8, "ffn_dim": 16, "num_heads": 2, "num_layers": 1}
    config = {
        "lm_config": {
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "max_position_embeddings": 16,
        },
        "residual_lm_num_layers": 1,
        "scalar_quantization_latent_dim": 4,
        "encoder_config": local_config,
        "dit_config": {**local_config, "dit_mean_mode": version == "v2"},
        "dit_mean_mode": version == "v1",
        "feat_dim": 2,
        "patch_size": 2,
    }
    backbone = nn.Module()
    backbone.embed_tokens = nn.Embedding(2, 8)
    monkeypatch.setattr(core, "CausalMiniCPMModel", Mock(return_value=backbone))
    model = core.VoxCPMCore(
        config, version=version, inference_timesteps=2, max_requests=1
    )
    estimator = model.feat_decoder.estimator
    with patch.object(estimator, "forward", wraps=estimator.forward) as run:
        model.feat_decoder(
            torch.zeros(1, 8 if version == "v1" else 16),
            torch.zeros(1, 2, 2),
            torch.ones(1),
            torch.ones(1),
            torch.zeros(1, 2, 2),
        )
        assert torch.all(run.call_args.args[-1] > 0)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5, 2**63 - 1])
def test_invalid_solver_steps_preserve_noise_stream(steps: int | float) -> None:
    """Invalid solver defaults and overrides must fail before consuming noise."""
    with pytest.raises(ValueError, match="inference_timesteps"):
        core.UnifiedCFM(
            Mock(),
            feat_dim=2,
            patch_size=2,
            inference_timesteps=steps,
            mean_mode=False,
            version="v2",
        )
    decoder = core.UnifiedCFM(
        Mock(),
        feat_dim=2,
        patch_size=2,
        inference_timesteps=1,
        mean_mode=False,
        version="v2",
    )
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        with pytest.raises(ValueError, match="inference_timesteps"):
            decoder(
                torch.zeros(1, 4),
                torch.zeros(1, 2, 2),
                torch.ones(1),
                torch.ones(1),
                inference_timesteps=steps,
            )
        assert torch.equal(torch.get_rng_state(), before)


def test_fractional_diffusion_parameters_match_scalar_rounding() -> None:
    """BF16 request storage rounded fractional guidance and temperature before multiplication."""
    pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    pool.configure(
        [0, 1], temperature=torch.tensor([0.7, 1.0]), cfg_value=torch.tensor([0.0, 1.3])
    )
    positive = torch.tensor(
        [[[0.75, 1.25], [1.5, 0.375]]], dtype=torch.bfloat16
    ).expand(2, -1, -1)
    estimator = Mock(return_value=torch.cat((positive, torch.zeros_like(positive))))
    decoder = core.UnifiedCFM(
        estimator,
        feat_dim=2,
        patch_size=2,
        inference_timesteps=2,
        mean_mode=False,
        version="v2",
    )
    noise = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.4]], [[0.0, 0.0], [0.0, 0.0]]], dtype=torch.bfloat16
    )
    result = decoder(
        torch.zeros(2, 4, dtype=torch.bfloat16),
        noise,
        pool.temperature[:2],
        pool.cfg_value[:2],
        noise,
    )
    step = torch.cos(torch.tensor(torch.pi / 4, dtype=torch.bfloat16))
    expected = torch.stack(
        [
            noise[0] * 0.7,
            noise[1] - step * (positive[1] * 1.3),
        ]
    )
    assert torch.equal(result, expected)
    assert result.dtype == noise.dtype


@pytest.mark.accelerator
def test_fractional_guidance_survives_graph_replay() -> None:
    """Graph input buffers rounded per-request guidance and temperature to BF16."""
    device = require_device_streams()
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.version = "v1"
    synthesis.state_pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=device, dtype=torch.bfloat16
    )
    synthesis.lm_to_dit_proj = nn.Identity()
    synthesis.res_to_dit_proj = nn.Identity()
    synthesis.stop_proj = nn.Identity()
    synthesis.stop_actn = nn.Identity()
    synthesis.stop_head = nn.Identity()
    synthesis.feat_encoder = nn.Flatten(start_dim=1)
    synthesis.enc_to_lm_proj = nn.Identity()
    velocity = torch.tensor(
        [[[0.75, 1.25], [1.5, 0.375]], [[0, 0], [0, 0]]],
        device=device,
        dtype=torch.bfloat16,
    )
    synthesis.feat_decoder = core.UnifiedCFM(
        Mock(return_value=velocity.repeat_interleave(2, dim=0)),
        feat_dim=2,
        patch_size=2,
        inference_timesteps=2,
        mean_mode=False,
        version="v1",
    )
    synthesis.init_diffusion_graphs([2])
    noise = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.4]], [[0, 0], [0, 0]]],
        device=device,
        dtype=torch.bfloat16,
    )
    hidden_states = noise.new_zeros(2, 8)
    hidden_states[1, 1] = 1
    for order in ([0, 1], [1, 0]):
        rows = torch.tensor(order, device=device)
        temperature = torch.tensor([0.7, 1.0], device=device)[rows]
        guidance = torch.tensor([0.0, 1.3], device=device)[rows]
        actual = synthesis.generate_batch_graphed(
            hidden_states[rows],
            rows,
            temperature=temperature,
            cfg_value=guidance,
            z_noise=noise[rows],
        )
        step = torch.cos(noise.new_tensor(torch.pi / 4))
        expected = torch.stack([noise[0] * 0.7, -step * (velocity[0] * 1.3)])
        assert torch.equal(actual["latents"], expected[rows].transpose(1, 2))

    # The next replay reuses graph slot zero, previously occupied by request one.
    pool = synthesis.state_pool
    retained_feedback = pool.feedback[1].clone()
    assert retained_feedback.count_nonzero() > 0
    synthesis.generate_batch_graphed(
        hidden_states[:1],
        torch.tensor([0], device=device),
        temperature=torch.ones(1, device=device),
        cfg_value=torch.zeros(1, device=device),
        z_noise=torch.zeros_like(noise[:1]),
    )
    assert pool.latents[0].count_nonzero() == 0
    assert torch.equal(pool.latents[1], expected[1].transpose(0, 1))
    assert torch.equal(pool.feedback[1], retained_feedback)
    assert pool.stop_flag[:2].tolist() == [0, 1]

    # A singleton noise tensor must not silently seed both active requests.
    with pytest.raises(ValueError, match="z_noise"):
        synthesis.generate_batch_graphed(
            hidden_states,
            rows,
            temperature=temperature,
            cfg_value=guidance,
            z_noise=noise[:1],
        )
    assert pool.latents[0].count_nonzero() == 0
    assert torch.equal(pool.feedback[1], retained_feedback)
    assert pool.stop_flag[:2].tolist() == [0, 1]


@pytest.mark.accelerator
def test_audio_vae_graph_replay_matches_eager_decode() -> None:
    device = require_device_streams()
    backend = current_platform.get_device_graph_backend(device)
    assert backend is not None
    torch.manual_seed(17)
    vae = (
        AudioVAEV2(
            config={
                "encoder_dim": 16,
                "encoder_rates": [2],
                "latent_dim": 4,
                "decoder_dim": 32,
                "decoder_rates": [2, 2],
                "sr_bin_boundaries": [20000, 40000],
                "cond_type": "scale_bias_init",
                "sample_rate": 16000,
                "out_sample_rate": 48000,
            }
        )
        .to(device)
        .eval()
    )
    vae.optimize_for_inference(cast_decoder_bf16=True)
    latents = torch.randn(3, 4, 6, device=device)
    slots = torch.tensor([0, 1, 2], device=device)
    eager_arena = AudioVAEStateArena(vae, slot_count=4)
    with torch.inference_mode():
        expected = [
            eager_arena.decode_step(latents[:, :, start : start + 2], slots)
            .reshape(3, -1)
            .float()
            .clamp(-1.0, 1.0)
            .mul(32767.0)
            .to(torch.int16)
            for start in range(0, 6, 2)
        ]
    with torch.no_grad():
        runner = AudioVAEGraphRunner(
            AudioVAEStateArena(vae, slot_count=4),
            batch_sizes=[1, 4],
            latent_dim=4,
            patch_size=2,
            audio_sample_count=2 * int(vae.decoder_chunk_size),
            backend=backend,
        )
    entry = runner.entry_for(3)
    for start, samples in zip(range(0, 6, 2), expected, strict=True):
        entry.latents_bct.zero_()
        entry.latents_bct[:3].copy_(latents[:, :, start : start + 2])
        entry.slot_indices.fill_(runner.arena.spare_slot)
        entry.slot_indices[:3].copy_(slots)
        runner.stream.wait_stream(runner.device_module.current_stream(device))
        with runner.device_module.stream(runner.stream):
            entry.graph.replay()
        runner.stream.synchronize()
        assert torch.equal(entry.pcm16_samples[:3], samples)
    assert expected[-1].count_nonzero() > 0


def test_diffusion_projects_contiguous_hidden_and_feedback() -> None:
    """Packed hidden halves and encoder feedback must not change GEMM layout by batch size."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.version = "v1"

    class Projection(nn.Module):
        def forward(self, hidden_states):
            assert hidden_states.is_contiguous()
            return hidden_states

    class Decoder(nn.Module):
        def forward(
            self, mu, conditioning, temperature, guidance, noise, inference_timesteps
        ):
            return noise

    synthesis.lm_to_dit_proj = Projection()
    synthesis.res_to_dit_proj = Projection()
    synthesis.feat_decoder = Decoder()
    synthesis.stop_proj = nn.Identity()
    synthesis.stop_actn = nn.Identity()
    synthesis.stop_head = nn.Linear(4, 2)
    synthesis.feat_encoder = nn.Flatten(start_dim=1)
    synthesis.enc_to_lm_proj = nn.Identity()
    hidden = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    noise = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    rng_state = torch.get_rng_state().clone()
    output = synthesis.run_diffusion(
        hidden,
        torch.zeros(2, 2, 2),
        temperature=torch.tensor([0.5, 1.0]),
        cfg_value=torch.tensor([1.0, 2.0]),
        z_noise=noise,
        inference_timesteps=4,
    )
    assert torch.equal(torch.get_rng_state(), rng_state)
    expected_rows = [
        synthesis.run_diffusion(
            hidden[index : index + 1],
            torch.zeros(1, 2, 2),
            temperature=torch.tensor([0.5 if index == 0 else 1.0]),
            cfg_value=torch.tensor([1.0 if index == 0 else 2.0]),
            z_noise=noise[index : index + 1],
            inference_timesteps=4,
        )
        for index in range(2)
    ]
    for position, actual in enumerate(output):
        assert torch.equal(actual, torch.cat([row[position] for row in expected_rows]))


@pytest.mark.parametrize(
    ("field", "shape"),
    [
        ("z_noise", (3, 2, 2)),
        ("z_noise", (2, 1, 2)),
        ("temperature", (1,)),
        ("cfg_value", (2, 1)),
    ],
)
def test_eager_diffusion_rejects_misaligned_inputs(
    field: str, shape: tuple[int, ...]
) -> None:
    """Mixed-step grouping must not discard extra rows or broadcast request inputs."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.state_pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    synthesis.run_diffusion = Mock(side_effect=AssertionError("unexpected solver call"))
    inputs = {"z_noise": torch.ones(2, 2, 2), field: torch.ones(shape)}
    with pytest.raises(ValueError, match=field):
        synthesis.generate_batch(
            torch.ones(2, 8),
            torch.tensor([1, 0]),
            inference_timesteps=torch.tensor([4, 10]),
            **inputs,
        )


def test_mixed_step_failure_does_not_commit_earlier_rows() -> None:
    """A second-row diffusion failure must leave generated state uncommitted."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.version = "v1"
    synthesis.state_pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=torch.device("cpu"), dtype=torch.float32
    )
    synthesis.lm_to_dit_proj = nn.Identity()
    synthesis.res_to_dit_proj = nn.Identity()

    class FailingDecoder(nn.Module):
        inference_timesteps = 4

        def forward(
            self, mu, conditioning, temperature, guidance, noise, *, inference_timesteps
        ):
            if bool((noise == 9).all()):
                raise RuntimeError("second diffusion row failed")
            else:
                return noise

    synthesis.feat_decoder = FailingDecoder()
    synthesis.stop_proj = nn.Identity()
    synthesis.stop_actn = nn.Identity()
    synthesis.stop_head = nn.Linear(4, 2)
    synthesis.feat_encoder = nn.Flatten(start_dim=1)
    synthesis.enc_to_lm_proj = nn.Identity()
    with torch.random.fork_rng(devices=[]):
        initial_rng = torch.get_rng_state()
        for steps in ([4, 0], [4.5, 10], [True, True], [4, 2**63 - 1]):
            with pytest.raises(ValueError, match="inference_timesteps"):
                synthesis.generate_batch(
                    torch.ones(2, 8),
                    torch.tensor([0, 1]),
                    inference_timesteps=torch.tensor(steps),
                )
            assert torch.equal(torch.get_rng_state(), initial_rng)
    before = [
        tensor.clone()
        for tensor in [
            synthesis.state_pool.feedback,
            synthesis.state_pool.latents,
            synthesis.state_pool.stop_flag,
            synthesis.state_pool.steps,
        ]
    ]
    with pytest.raises(RuntimeError, match="second diffusion row"):
        synthesis.generate_batch(
            torch.ones(2, 8),
            torch.tensor([0, 1]),
            inference_timesteps=torch.tensor([4, 5]),
            z_noise=torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[9.0, 9.0], [9.0, 9.0]]]),
        )
    for expected, actual in zip(
        before,
        [
            synthesis.state_pool.feedback,
            synthesis.state_pool.latents,
            synthesis.state_pool.stop_flag,
            synthesis.state_pool.steps,
        ],
    ):
        assert torch.equal(expected, actual)


def test_local_norm_preserves_low_precision_rounding_order() -> None:
    """Normalization must round before learned scale multiplication."""
    torch.manual_seed(21)
    normalization = core.LocalRMSNorm(32, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        normalization.weight.copy_(torch.randn(32, dtype=torch.bfloat16))
    hidden_states = torch.randn(4, 32, dtype=torch.bfloat16)
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    expected = (hidden_states * torch.rsqrt(variance + 1e-6)).to(
        torch.bfloat16
    ) * normalization.weight
    torch.testing.assert_close(normalization(hidden_states), expected, rtol=0, atol=0)


def test_rope_cache_rounds_to_model_construction_precision() -> None:
    """RoPE caches must follow checkpoint model precision, not retain extra fp32 bits."""
    configuration = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=8,
        rope_theta=10000.0,
    )
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        expected = MiniCPMLongRoPE(configuration, version="v1").cos_cached.to(
            torch.bfloat16
        )
        torch.set_default_dtype(torch.bfloat16)
        actual = MiniCPMLongRoPE(configuration, version="v1").cos_cached
    finally:
        torch.set_default_dtype(default_dtype)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_long_rope_version_shapes_and_bounds():
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=8,
        rope_theta=10000.0,
        rope_scaling={
            "original_max_position_embeddings": 4,
            "short_factor": [1.0, 1.0],
            "long_factor": [2.0, 2.0],
        },
    )
    positions = torch.tensor([0, 1, 2])
    query = torch.randn(3, 8)
    key = torch.randn(3, 8)
    for version in ("v1", "v2"):
        rope = MiniCPMLongRoPE(config, version=version)
        output_query, output_key = rope(positions, query, key)
        assert output_query.shape == query.shape
        assert output_key.shape == key.shape
        with pytest.raises(ValueError, match="position exceeds"):
            rope(torch.tensor([8]), query[:1], key[:1])


def test_voxcpm2_residual_attention_can_disable_rope(monkeypatch):
    class _LayerStub(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(core, "QKVParallelLinear", _LayerStub)
    monkeypatch.setattr(core, "RowParallelLinear", _LayerStub)
    monkeypatch.setattr(core, "RadixAttention", _LayerStub)
    monkeypatch.setattr(core, "get_tensor_model_parallel_world_size", lambda: 1)
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        kv_channels=4,
        max_position_embeddings=8,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
    )
    with_rope = CausalMiniCPMAttention(
        config,
        layer_id=0,
        version="v2",
        use_rope=True,
        prefix="with_rope",
    )
    without_rope = CausalMiniCPMAttention(
        config,
        layer_id=1,
        version="v2",
        use_rope=False,
        prefix="without_rope",
    )
    assert isinstance(with_rope.rotary_emb, MiniCPMLongRoPE)
    assert without_rope.rotary_emb is None


@pytest.mark.parametrize(
    ("packed_name", "source_names"),
    [
        ("qkv_proj", ["q_proj", "k_proj", "v_proj"]),
        ("gate_up_proj", ["gate_proj", "up_proj"]),
    ],
)
def test_strict_weight_loading_requires_every_packed_shard(packed_name, source_names):
    """A single loaded Q or gate shard must not hide uninitialized packed weights."""
    module = nn.Module()
    module.layer = nn.Module()
    projection = nn.Linear(2, 2 * len(source_names), bias=False)
    setattr(module.layer, packed_name, projection)

    def load_shard(parameter, tensor, shard):
        index = {"q": 0, "k": 1, "v": 2}.get(shard, shard)
        parameter.data[index * 2 : (index + 1) * 2].copy_(tensor)

    projection.weight.weight_loader = load_shard
    weights = [(f"layer.{name}.weight", torch.ones(2, 2)) for name in source_names]
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        load_voxcpm_weights(module, weights[:-1])
    loaded = load_voxcpm_weights(module, weights)
    assert loaded == {f"layer.{packed_name}.weight"}


@pytest.mark.parametrize("nested_archive", [False, True])
def test_weight_loader_accepts_official_root_names(nested_archive):
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.proj = nn.Linear(2, 2, bias=False)

    module = Wrapper()
    tensor = torch.full((2, 2), 3.0)
    weights = (
        [("state_dict", {"proj.weight": tensor})]
        if nested_archive
        else [("proj.weight", tensor)]
    )
    loaded = load_voxcpm_weights(module, weights)
    assert loaded == {"model.proj.weight"}
    torch.testing.assert_close(module.model.proj.weight, torch.full((2, 2), 3.0))
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        load_voxcpm_weights(module, [])
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        load_voxcpm_weights(module, [("unrecognized.weight", tensor)])


def test_audio_vae_sample_rates_come_from_model_config() -> None:
    """V2 treated explicit rates as embedding indices and always defaulted to the last bin."""
    common = {
        "encoder_dim": 32,
        "encoder_rates": [2],
        "latent_dim": 4,
        "decoder_dim": 32,
        "decoder_rates": [2],
    }
    assert AudioVAE(config={**common, "sample_rate": 44100}).out_sample_rate == 44100
    v2 = AudioVAEV2(
        config={
            **common,
            "sample_rate": 16000,
            "out_sample_rate": 32000,
            "decoder_rates": [2, 2],
            "sr_bin_boundaries": [12000, 32000],
            "cond_type": "scale_bias_init",
        }
    )
    assert v2.sample_rate == 16000
    assert v2.out_sample_rate == 32000
    reference_audio = torch.ones(2, 16)
    encoded = v2.encode(reference_audio, v2.sample_rate)
    assert encoded.shape[-1] * v2.chunk_size == reference_audio.shape[-1]
    latents = torch.ones(2, 4, 8)
    default_audio = v2.decode(latents)
    assert default_audio.shape[-1] == latents.shape[-1] * v2.decode_chunk_size
    explicit_audio = v2.decode(latents, sr_cond=torch.tensor([24000, 32000]))
    torch.testing.assert_close(default_audio, explicit_audio, rtol=0, atol=0)
    higher_rate_audio = v2.decode(latents, sr_cond=torch.tensor([32000, 48000]))
    torch.testing.assert_close(default_audio[0], higher_rate_audio[0])
    assert not torch.equal(default_audio[1], higher_rate_audio[1])


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_packed_local_dit_and_hoisted_cfm_match_eager(version: str) -> None:
    torch.manual_seed(11)
    config = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
    }
    feature_dim = 8
    patch_size = 2 if version == "v1" else 4
    estimator = VoxCPMLocDiT(config, feature_dim, version=version).eval()
    cfm = UnifiedCFM(
        estimator,
        feat_dim=feature_dim,
        patch_size=patch_size,
        inference_timesteps=4,
        mean_mode=version == "v2",
        version=version,
    ).eval()
    mu_width = 16 if version == "v1" else 32
    mu = torch.randn(2, mu_width)
    conditioning = torch.randn(2, feature_dim, patch_size)
    temperature = torch.tensor([0.8, 1.0])
    cfg_value = torch.tensor([1.5, 2.0])
    noise = torch.randn(2, feature_dim, patch_size)

    with torch.no_grad():
        eager_output = cfm(mu, conditioning, temperature, cfg_value, noise)
        cfm.prepare_for_inference(compile_decoder=False)
        packed_output = cfm(mu, conditioning, temperature, cfg_value, noise)

    assert estimator.decoder.is_packed, "local DiT decoder must run packed projections"
    assert cfm.use_hoisted_schedule, "CFM solver must run the hoisted schedule path"
    torch.testing.assert_close(packed_output, eager_output, atol=1e-4, rtol=1e-4)


def test_state_pool_advance_step_computes_stop_and_spare_row_tokens() -> None:
    pool = VoxCPMRequestStatePool(
        capacity=3,
        hidden_size=4,
        patch_size=2,
        feat_dim=3,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    rows = torch.tensor([2, 0, 1, pool.padding_row], dtype=torch.long)
    pool.configure(
        torch.tensor([0, 1, 2], dtype=torch.long),
        min_lengths=torch.tensor([2, 0, 0], dtype=torch.long),
        max_new_tokens=torch.tensor([10, 1, 10], dtype=torch.long),
        continue_token_ids=torch.tensor([101, 101, 101], dtype=torch.long),
        stop_token_ids=torch.tensor([2, 2, 2], dtype=torch.long),
        steps=torch.tensor([0, 0, 1], dtype=torch.long),
    )
    feedback = torch.randn(4, 4)
    latents = torch.randn(4, 2, 3)
    stop_flag = torch.tensor([1, 1, 0, 0], dtype=torch.long)

    next_tokens, stopped, reached_limit = pool.advance_step(
        rows, feedback=feedback, latents=latents, stop_flag=stop_flag
    )

    assert next_tokens.tolist() == [2, 101, 2, 0]
    assert stopped.tolist() == [True, False, False, False]
    assert reached_limit.tolist() == [False, False, True, False]
    assert pool.steps[[0, 1, 2]].tolist() == [1, 1, 2]


def test_audio_vae_arena_matches_full_causal_decode_across_permuted_slots() -> None:
    torch.manual_seed(17)
    vae = AudioVAEV2(
        config={
            "encoder_dim": 16,
            "encoder_rates": [2],
            "latent_dim": 4,
            "decoder_dim": 32,
            "decoder_rates": [2, 2],
            "sr_bin_boundaries": [20000, 40000],
            "cond_type": "scale_bias_init",
            "sample_rate": 16000,
            "out_sample_rate": 48000,
        }
    ).eval()
    vae.optimize_for_inference(cast_decoder_bf16=False)
    arena = AudioVAEStateArena(vae, slot_count=4)
    full_latents = torch.randn(3, 4, 6)

    with torch.inference_mode():
        reference = vae.decode(full_latents)
        step_one = arena.decode_step(
            full_latents[[2, 0, 1], :, 0:2], torch.tensor([2, 0, 1], dtype=torch.long)
        )
        step_two = arena.decode_step(
            full_latents[[1, 2, 0], :, 2:4], torch.tensor([1, 2, 0], dtype=torch.long)
        )
        step_three = arena.decode_step(
            torch.cat((full_latents[[0, 1], :, 4:6], torch.zeros(1, 4, 2)), dim=0),
            torch.tensor([0, 1, arena.spare_slot], dtype=torch.long),
        )
        arena.reset_slot(2)
        reused = arena.decode_step(
            full_latents[2:3, :, 0:2], torch.tensor([2], dtype=torch.long)
        )

    assert vae.decoder.is_sample_rate_folded, "decoder sample-rate affine must fold"
    assert not any(hasattr(module, "weight_g") for module in vae.modules())
    stitched_zero = torch.cat((step_one[1:2], step_two[2:3], step_three[0:1]), dim=-1)
    stitched_one = torch.cat((step_one[2:3], step_two[0:1], step_three[1:2]), dim=-1)
    torch.testing.assert_close(stitched_zero, reference[0:1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(stitched_one, reference[1:2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(reused, step_one[0:1], atol=1e-5, rtol=1e-5)


class DiffusionBoundaryModel(core.VoxCPMCore):
    """Replace expensive checkpoint arithmetic while exercising graph and state handling."""

    def __init__(self, device: str) -> None:
        nn.Module.__init__(self)
        self.hidden_size = 4
        self.feat_dim = 4
        self.patch_size = 2
        self.feat_decoder = SimpleNamespace(inference_timesteps=10)
        self.state_pool = VoxCPMRequestStatePool(
            6, 4, 2, 4, device=torch.device(device), dtype=torch.float32
        )
        self.audio_vae_arena = None
        self.audio_vae_graphs = None
        self.vae = None
        self.diffusion_step_graphs = {}
        self.custom_diffusion_step_graphs = {}
        self.diffusion_graph_cache = None
        self.diffusion_graph_pool = None
        self.executed_steps: list[int] = []

    def run_diffusion(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
        *,
        temperature: torch.Tensor,
        cfg_value: torch.Tensor,
        z_noise: torch.Tensor,
        inference_timesteps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.executed_steps.append(inference_timesteps)
        latents = (
            cond
            + z_noise * temperature[:, None, None]
            + hidden_states[:, :4, None] * cfg_value[:, None, None]
            + inference_timesteps
        ).transpose(1, 2)
        feedback = latents.mean(dim=1)
        stop_flags = (feedback.sum(dim=1) > 0).long()
        return latents, stop_flags, feedback


class FakeCapturedGraph:
    def __init__(
        self,
        boundary: DiffusionBoundaryModel,
        inputs: dict[str, torch.Tensor],
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        step_count: int,
    ) -> None:
        self.boundary = boundary
        self.inputs = inputs
        self.outputs = outputs
        self.step_count = step_count

    def replay(self) -> None:
        generated = DiffusionBoundaryModel.run_diffusion(
            self.boundary,
            self.inputs["hidden_states"],
            self.inputs["cond"],
            temperature=self.inputs["temperature"],
            cfg_value=self.inputs["cfg_value"],
            z_noise=self.inputs["z_noise"],
            inference_timesteps=self.step_count,
        )
        for output_buffer, output in zip(self.outputs, generated):
            output_buffer.copy_(output)

    def reset(self) -> None:
        return None


class FakeGraphBackend:
    def __init__(self, boundary: DiffusionBoundaryModel) -> None:
        self.boundary = boundary
        self.replayed_steps: list[int] = []
        self.captured_calls: list[int] = []

    def graph_pool_handle(self) -> tuple[int, int]:
        return (0, 0)

    def supports_non_reclaiming_capture(self) -> bool:
        return True

    @contextmanager
    def capture(self, **_kwargs):
        graph = SimpleNamespace(replay=lambda: None, reset=lambda: None)
        yield graph


def install_fake_cpu_graphs(
    model_instance: DiffusionBoundaryModel,
    batch_sizes: list[int],
    additional_step_counts: list[int],
) -> None:
    backend = FakeGraphBackend(model_instance)
    with patch.object(
        core.current_platform, "get_device_graph_backend", return_value=backend
    ):
        model_instance.init_diffusion_graphs(batch_sizes, additional_step_counts)
    assert model_instance.diffusion_graph_cache is not None
    for (
        step_count,
        _bucket,
    ), entry in model_instance.diffusion_graph_cache.graphs.items():
        fake_graph = FakeCapturedGraph(
            model_instance, entry.inputs, entry.outputs, step_count
        )

        def replay_and_record(
            captured_graph: FakeCapturedGraph = fake_graph,
            steps: int = step_count,
        ) -> None:
            backend.replayed_steps.append(steps)
            captured_graph.replay()

        entry.graph = SimpleNamespace(replay=replay_and_record, reset=lambda: None)
    model_instance.executed_steps.clear()
    return backend


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.accelerator,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA required"
                ),
            ],
        ),
    ],
)
def test_diffusion_graph_groups_preserve_state_and_fallback(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached, padded, mixed, oversized and repeated groups preserve eager outputs and row ownership."""
    model_instance = DiffusionBoundaryModel(device)
    initial_latents = torch.arange(56, device=device).reshape(7, 2, 4).float() / 10
    counts_by_case = [[5, 10, 7, 5], [5, 5, 5], [5] * 5, [10], [5], [2, 3, 6, 8]]
    expected_outputs = []
    expected_feedback = []
    for counts in counts_by_case:
        batch_size = len(counts)
        rows = torch.arange(batch_size, device=device).flip(0)
        model_instance.state_pool.latents.copy_(initial_latents)
        model_instance.state_pool.feedback.zero_()
        generated = model_instance.generate_batch(
            torch.arange(batch_size * 8, device=device).reshape(batch_size, 8).float(),
            rows,
            temperature=torch.linspace(0.5, 1, batch_size, device=device),
            cfg_value=torch.linspace(1, 2, batch_size, device=device),
            z_noise=torch.ones(batch_size, 4, 2, device=device),
            inference_timesteps=torch.tensor(counts, device=device, dtype=torch.long),
        )
        expected_outputs.append(
            {name: tensor.clone() for name, tensor in generated.items()}
        )
        expected_feedback.append(model_instance.state_pool.feedback.clone())

    if device == "cpu":
        backend = install_fake_cpu_graphs(model_instance, [1, 2, 4], [5])
    else:
        backend = None
        model_instance.init_diffusion_graphs([1, 2, 4], [5])
    assert model_instance.feat_decoder.inference_timesteps == 10
    assert model_instance.diffusion_graph_cache is not None
    assert len(model_instance.diffusion_graph_cache.graphs) == 6

    for counts, expected, feedback in zip(
        counts_by_case, expected_outputs, expected_feedback
    ):
        batch_size = len(counts)
        rows = torch.arange(batch_size, device=device).flip(0)
        model_instance.state_pool.latents.copy_(initial_latents)
        model_instance.state_pool.feedback.zero_()
        model_instance.state_pool.steps.zero_()
        model_instance.executed_steps.clear()
        if backend is not None:
            backend.replayed_steps.clear()
        generated = model_instance.generate_batch(
            torch.arange(batch_size * 8, device=device).reshape(batch_size, 8).float(),
            rows,
            temperature=torch.linspace(0.5, 1, batch_size, device=device),
            cfg_value=torch.linspace(1, 2, batch_size, device=device),
            z_noise=torch.ones(batch_size, 4, 2, device=device),
            inference_timesteps=torch.tensor(counts, device=device, dtype=torch.long),
        )
        for name in expected:
            torch.testing.assert_close(generated[name], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(
            model_instance.state_pool.feedback, feedback, rtol=0, atol=0
        )
        torch.testing.assert_close(
            model_instance.state_pool.latents[batch_size:], initial_latents[batch_size:]
        )
        assert model_instance.state_pool.steps.tolist() == [1] * batch_size + [0] * (
            7 - batch_size
        )
        expected_eager = sorted(
            {
                count
                for count in counts
                if count not in (5, 10) or counts.count(count) not in (1, 2, 4)
            }
        )
        if backend is not None:
            expected_replayed = sorted(
                {
                    count
                    for count in counts
                    if count in (5, 10) and counts.count(count) in (1, 2, 4)
                }
            )
            assert backend.replayed_steps == expected_replayed
        else:
            assert model_instance.executed_steps == expected_eager

    parameters = {
        "hidden_states": torch.ones(3, 8, device=device),
        "rows": torch.arange(3, device=device),
        "temperature": torch.ones(3, device=device),
        "cfg_value": torch.ones(3, device=device),
        "z_noise": torch.ones(3, 4, 2, device=device),
    }
    model_instance.state_pool.latents.copy_(initial_latents)
    expected = model_instance.generate_batch(
        **parameters,
        inference_timesteps=torch.tensor([10, 10, 10], device=device, dtype=torch.long),
    )
    saved_latents = expected["latents"].clone()
    model_instance.state_pool.latents.copy_(initial_latents)
    model_instance.executed_steps.clear()
    if backend is not None:
        backend.replayed_steps.clear()
    generated = model_instance.generate_batch_graphed(**parameters)
    torch.testing.assert_close(generated["latents"], saved_latents, rtol=0, atol=0)
    if backend is not None:
        assert backend.replayed_steps == [10]
    else:
        assert model_instance.executed_steps == []
    assert model_instance.feat_decoder.inference_timesteps == 10
    monkeypatch.setattr(
        core.current_platform, "get_device_graph_backend", lambda _dev: None
    )
    model_instance.init_diffusion_graphs([])
    assert model_instance.diffusion_graph_max_bs == 0


@pytest.mark.parametrize("counts", [[0], [-1], [True], [1.5], [1, 2, 3, 4, 5]])
def test_diffusion_graph_configuration_rejects_invalid_or_unbounded_counts(
    counts: list[int],
) -> None:
    model_instance = DiffusionBoundaryModel("cpu")
    with pytest.raises(ValueError, match="step counts"):
        model_instance.init_diffusion_graphs([1], counts)
    with pytest.raises(ValueError, match="step counts"):
        normalize_diffusion_step_counts(10, counts)


def test_arena_diffusion_graphs_capture_custom_step_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arena mode populates default step buckets and (step, bucket) custom entries."""
    model_instance = DiffusionBoundaryModel("cpu")
    model_instance.audio_vae_arena = SimpleNamespace(
        spare_slot=6,
        layer_tables=[],
    )
    backend = FakeGraphBackend(model_instance)
    monkeypatch.setattr(
        core.current_platform, "get_device_graph_backend", lambda _dev: backend
    )
    model_instance.init_diffusion_graphs([1, 2], additional_step_counts=[5])
    assert sorted(model_instance.diffusion_step_graphs) == [1, 2]
    assert sorted(model_instance.custom_diffusion_step_graphs) == [(5, 1), (5, 2)]
    assert model_instance.diffusion_graph_cache is None
