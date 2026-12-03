# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from torch import nn

from sglang_omni.models.voxcpm import sglang_model as voxcpm_model
from sglang_omni.models.voxcpm2 import sglang_model as voxcpm2_model
from sglang_omni.models.voxcpm_common import audio_vae, core
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.core import (
    CausalMiniCPMAttention,
    MiniCPMLongRoPE,
)
from sglang_omni.models.voxcpm_common.numerical_attention import (
    VoxCPMNumericalAttention,
    request_local_attention,
)
from sglang_omni.models.voxcpm_common.state_pool import VoxCPMRequestStatePool
from sglang_omni.models.voxcpm_common.weights import load_voxcpm_weights


@pytest.mark.parametrize("is_causal", [False, True])
def test_request_local_attention_preserves_backend_policy(is_causal: bool) -> None:
    """Explicit math attention must preserve masks without changing global dispatch."""
    generator = torch.Generator().manual_seed(19)
    query = torch.randn(1, 2, 3, 4, generator=generator)
    keys = torch.randn(1, 1, 3, 4, generator=generator)
    values = torch.randn(1, 1, 3, 4, generator=generator)
    attention_mask = None if is_causal else torch.tensor([[[[True, False, True]]]])
    before = (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        query,
        keys,
        values,
        attn_mask=attention_mask,
        is_causal=is_causal,
        enable_gqa=True,
    )
    actual = request_local_attention(
        query, keys, values, attention_mask=attention_mask, is_causal=is_causal
    )
    torch.testing.assert_close(actual, expected)
    assert before == (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )


@pytest.mark.accelerator
def test_request_local_attention_graph_preserves_decode_row_shape() -> None:
    """Captured decode must match independently evaluated request rows."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for captured attention")
    else:
        pass
    generator = torch.Generator(device="cuda").manual_seed(29)
    query = torch.randn(
        2, 4, 1, 16, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    keys = torch.randn(
        2, 2, 19, 16, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    values = torch.randn(
        2, 2, 19, 16, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    mask = (
        torch.arange(19, device="cuda")[None, :]
        < torch.tensor([7, 13], device="cuda")[:, None]
    )

    def evaluate() -> torch.Tensor:
        return torch.cat(
            [
                request_local_attention(
                    query[index : index + 1],
                    keys[index : index + 1],
                    values[index : index + 1],
                    attention_mask=mask[index : index + 1, None, None, :],
                )
                for index in range(2)
            ]
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for index in range(3):
            evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate()
    for length in [3, 17]:
        mask[1].copy_(torch.arange(19, device="cuda") < length)
        expected = evaluate()
        graph.replay()
        assert torch.equal(captured, expected)


def test_opt_in_local_attention_keeps_original_grouped_query_heads(monkeypatch) -> None:
    """Local prompt attention must not materialize repeated KV heads before dispatch."""
    attention = core.LocalAttention(
        {"num_attention_heads": 4, "hidden_size": 16, "max_position_embeddings": 16},
        16,
        4,
        2,
        4,
        version="v2",
    )
    attention.request_local_numerics = True
    hidden_states = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16) / 48
    original = torch.nn.functional.scaled_dot_product_attention
    shapes = []

    def observe(query, keys, values, **parameters):
        shapes.append(
            (
                query.shape[1],
                keys.shape[1],
                values.shape[1],
                parameters.get("enable_gqa"),
            )
        )
        return original(query, keys, values, **parameters)

    monkeypatch.setattr(core.F, "scaled_dot_product_attention", observe)
    output = attention(hidden_states)
    assert output.shape == hidden_states.shape and torch.isfinite(output).all()
    assert shapes == [(4, 2, 2, True)]


@pytest.mark.accelerator
def test_generated_feedback_flash_matches_captured_local_encoding() -> None:
    """Generated feedback must retain its local arithmetic across Graph replay."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for captured feedback encoding")
    else:
        pass
    encoder = (
        core.VoxCPMLocEnc(
            {
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "max_position_embeddings": 16,
            },
            8,
            version="v2",
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    for module in encoder.modules():
        if isinstance(module, core.LocalAttention):
            module.request_local_numerics = True
        else:
            pass
    generator = torch.Generator(device="cuda").manual_seed(41)
    features = torch.randn(
        1, 4, 8, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    with torch.no_grad():
        encoder.special_token.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for index in range(3):
                encoder(features, preserve_layout=True, generated_feedback=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = encoder(features, preserve_layout=True, generated_feedback=True)
        for index in range(2):
            features.copy_(
                torch.randn(
                    features.shape,
                    device="cuda",
                    dtype=features.dtype,
                    generator=generator,
                )
            )
            expected = encoder(features, preserve_layout=True, generated_feedback=True)
            graph.replay()
            assert torch.isfinite(captured).all() and torch.equal(captured, expected)


def test_request_local_prefill_fsq_keeps_original_request_shapes() -> None:
    """Prefill quantization must not replace request-wide arithmetic with token GEMMs."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.request_local_numerics = True
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.version = "v1"

    class Backbone(nn.Module):
        def forward(self, hidden, positions, batch, token_lengths):
            return hidden

    class Quantizer(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_counts = []

        def forward(self, hidden):
            self.token_counts.append(hidden.shape[0])
            return hidden

    synthesis.base_lm = Backbone()
    synthesis.residual_lm = Backbone()
    synthesis.fsq_layer = Quantizer()
    synthesis.encode_audio_feedback = lambda features, **keywords: features.flatten(1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[2, 3],
        extend_seq_lens=torch.tensor([2, 3]),
    )
    synthesis.forward_backbone(
        torch.arange(5),
        torch.arange(5),
        batch,
        input_embeds=torch.ones(5, 4),
        feat=torch.ones(5, 2, 2),
        feat_mask=torch.ones(5, dtype=torch.bool),
        row_ids=None,
    )
    assert synthesis.fsq_layer.token_counts == [2, 3]


def test_scripted_snake_selection_is_instance_local_and_rng_free(monkeypatch) -> None:
    """An opted-in VAE must not replace another instance's activation function."""
    scripted = audio_vae.Snake1d(2)
    ordinary = audio_vae.Snake1d(2)
    scripted.request_local_numerics = True
    hidden = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4) / 8
    original_snake = audio_vae.snake
    before = torch.get_rng_state().clone()

    def fail_eager(value: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("eager instance selected")

    monkeypatch.setattr(audio_vae, "snake", fail_eager)
    actual = scripted(hidden)
    assert torch.equal(actual, audio_vae.scripted_snake(hidden, scripted.alpha))
    with pytest.raises(RuntimeError, match="eager instance"):
        ordinary(hidden)
    assert torch.equal(before, torch.get_rng_state())
    monkeypatch.setattr(audio_vae, "snake", original_snake)
    assert torch.equal(ordinary(hidden), original_snake(hidden, ordinary.alpha))


def test_local_encoder_preserves_natural_projection_view() -> None:
    """Selected special-token features must reach projection in their logical rank."""
    encoder = core.VoxCPMLocEnc(
        {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "max_position_embeddings": 16,
        },
        4,
        version="v1",
    )
    with torch.no_grad():
        encoder.special_token.zero_()
    features = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4) / 24
    special = encoder.special_token[0].expand(3, 1, -1)
    projected = encoder.in_proj(features.unsqueeze(0)).squeeze(0)
    expected_view = encoder.encoder(torch.cat((special, projected), dim=1))[
        :, 0
    ].unsqueeze(0)
    actual_view = encoder(features, preserve_layout=True)
    projection = nn.Linear(8, 5)
    assert torch.equal(projection(actual_view), projection(expected_view))
    generated = features[:1].transpose(1, 2).contiguous().transpose(1, 2)
    expected_generated = encoder.encoder(
        torch.cat(
            (special[:1], encoder.in_proj(generated.unsqueeze(0)).squeeze(0)), dim=1
        )
    )[:, 0].unsqueeze(0)
    assert torch.equal(
        encoder(features[:1], preserve_layout=True, generated_feedback=True),
        expected_generated,
    )


def test_request_span_linear_and_norm_match_independent_shapes() -> None:
    """Unequal packed request spans must retain independently executed arithmetic."""
    generator = torch.Generator().manual_seed(37)
    hidden = torch.randn(5, 8, generator=generator)
    weight = torch.randn(4, 8, generator=generator)
    bias = torch.randn(4, generator=generator)
    normalization = core.LocalRMSNorm(8, eps=1e-6)
    lengths = (2, 3)
    expected = torch.cat(
        [
            torch.nn.functional.linear(span, weight, bias)
            for span in hidden.split(lengths)
        ]
    )
    assert torch.equal(
        core.request_span_linear(hidden, weight, bias, lengths), expected
    )
    assert torch.equal(
        normalization(hidden, lengths),
        torch.cat([normalization(span) for span in hidden.split(lengths)]),
    )
    reordered = torch.cat((hidden[2:], hidden[:2]))
    actual = core.request_span_linear(reordered, weight, bias, (3, 2))
    assert torch.equal(actual, torch.cat((expected[2:], expected[:2])))


@pytest.mark.parametrize("capacity", [0, 5])
def test_numerical_attention_rejects_invalid_mapping_capacity(capacity: int) -> None:
    """Capture must not build attention buffers beyond native mapping columns."""
    with pytest.raises(ValueError, match="native request mapping capacity"):
        VoxCPMNumericalAttention(
            request_to_token=torch.zeros(1, 4, dtype=torch.int32),
            kv_pool=None,
            layer_id=0,
            capacity=capacity,
            query_heads=2,
            kv_heads=1,
            head_width=4,
        )


@pytest.mark.parametrize("candidate_enabled", [False, True])
def test_attention_candidate_retains_native_kv_write(candidate_enabled: bool) -> None:
    """Overriding attention values must not bypass the native KV write path."""
    pool = MHATokenToKVPool(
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
    attention.numerical_attention = (
        VoxCPMNumericalAttention(
            request_to_token=torch.tensor([[3, -1]]),
            kv_pool=pool,
            layer_id=0,
            capacity=2,
            query_heads=2,
            kv_heads=1,
            head_width=4,
        )
        if candidate_enabled
        else None
    )
    hidden_states = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([1]),
    )
    output = attention(torch.tensor([0]), hidden_states, batch)
    assert torch.equal(physical_keys[3].reshape(-1), hidden_states[0, :4])
    assert torch.equal(physical_values[3].reshape(-1), hidden_states[0, :4])
    expected = (
        hidden_states[:, :4].repeat(1, 2)
        if candidate_enabled
        else torch.full_like(hidden_states, -9)
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize("request_local_numerics", [False, True])
def test_numerical_decode_uses_native_mapping_and_ignores_dirty_padding(
    request_local_numerics: bool,
) -> None:
    """Request permutation and inactive rows must not leak unrelated native KV."""
    pool = MHATokenToKVPool(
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
    keys, values = pool.get_kv_buffer(0)
    keys.fill_(float("nan"))
    values.fill_(float("nan"))
    keys[3].zero_()
    keys[5].zero_()
    values[3].fill_(2)
    values[5].fill_(6)
    mapping = torch.tensor([[-1, -1, -1, -1], [3, 5, -1, -1]])
    attention = VoxCPMNumericalAttention(
        request_to_token=mapping,
        kv_pool=pool,
        layer_id=0,
        capacity=4,
        query_heads=2,
        kv_heads=1,
        head_width=4,
        request_local_numerics=request_local_numerics,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1, 0]),
        seq_lens=torch.tensor([2, 0]),
    )
    output = attention(torch.ones(2, 8), torch.empty(0), torch.empty(0), batch)
    assert torch.equal(output[0], torch.full((8,), 4.0))
    assert torch.equal(output[1], torch.zeros(8))
    mapping[1, 0] = 5
    mapping[1, 1] = 3
    assert torch.equal(
        attention(torch.ones(2, 8), torch.empty(0), torch.empty(0), batch), output
    )


@pytest.mark.parametrize("request_local_numerics", [False, True])
def test_numerical_attention_preserves_prompt_boundaries_and_rejects_prefix(
    request_local_numerics: bool, monkeypatch
) -> None:
    """Packed prompts must not attend across requests or ignore cached prefixes."""
    attention = VoxCPMNumericalAttention(
        request_to_token=torch.zeros(2, 8, dtype=torch.int32),
        kv_pool=MHATokenToKVPool(
            size=8,
            page_size=1,
            dtype=torch.float32,
            head_num=1,
            head_dim=4,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        ),
        layer_id=0,
        capacity=8,
        query_heads=2,
        kv_heads=1,
        head_width=4,
        request_local_numerics=request_local_numerics,
    )

    def fail_decode_math(*arguments, **parameters):
        raise RuntimeError("prefill must not select decode-only math arithmetic")

    monkeypatch.setattr(
        "sglang_omni.models.voxcpm_common.numerical_attention.request_local_attention",
        fail_decode_math,
    )
    generator = torch.Generator().manual_seed(19)
    query = torch.randn(5, 8, generator=generator)
    keys = torch.randn(5, 4, generator=generator)
    values = torch.randn(5, 4, generator=generator)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[2, 3],
        extend_prefix_lens_cpu=[0, 0],
    )
    output = attention(query, keys, values, batch)
    changed = values.clone()
    changed[2:] += 100
    changed_output = attention(query, keys, changed, batch)
    assert torch.equal(output[:2], changed_output[:2])
    assert not torch.equal(output[2:], changed_output[2:])
    batch.extend_prefix_lens_cpu = [0, 1]
    with pytest.raises(ValueError, match="full prompt prefill"):
        attention(query, keys, values, batch)


@pytest.mark.parametrize("model_module", [voxcpm_model, voxcpm2_model])
def test_request_capacity_uses_effective_schedule(model_module, monkeypatch) -> None:
    """State capacity must not silently fall back to one when an accessor retires."""
    monkeypatch.setattr(
        model_module, "get_schedule", lambda: SimpleNamespace(max_running_requests=3)
    )
    assert model_module.max_requests() == 3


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
    synthesis.request_local_numerics = False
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
    synthesis.request_local_numerics = True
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

        def forward(self, hidden, positions, batch, token_lengths):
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


class FeedbackEncoder(nn.Module):
    def forward(
        self,
        features: torch.Tensor,
        *,
        preserve_layout: bool = False,
        generated_feedback: bool = False,
    ) -> torch.Tensor:
        encoded = features.flatten(start_dim=1)
        return encoded.unsqueeze(0) if preserve_layout else encoded


@pytest.mark.parametrize("request_local", [False, True])
def test_diffusion_projects_contiguous_hidden_and_feedback(request_local: bool) -> None:
    """Packed hidden halves and encoder feedback must not change GEMM layout by batch size."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.version = "v1"
    synthesis.request_local_numerics = request_local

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
    synthesis.feat_encoder = FeedbackEncoder()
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
        synthesis.compute_diffusion_outputs(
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


def test_request_local_diffusion_failure_does_not_commit_earlier_rows() -> None:
    """A second-row diffusion failure must leave generated state uncommitted."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.request_local_numerics = True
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
    synthesis.feat_encoder = FeedbackEncoder()
    synthesis.enc_to_lm_proj = nn.Identity()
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


def test_audio_vae_sample_rates_come_from_model_config():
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
            "sr_bin_boundaries": [12000, 24000],
        }
    )
    assert v2.sample_rate == 16000
    assert v2.out_sample_rate == 32000
