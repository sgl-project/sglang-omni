# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from torch import nn

from sglang_omni.models.voxcpm import sglang_model as voxcpm_model
from sglang_omni.models.voxcpm2 import sglang_model as voxcpm2_model
from sglang_omni.models.voxcpm_common import audio_vae, core, engine_builder
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.core import (
    CausalMiniCPMAttention,
    MiniCPMLongRoPE,
)
from sglang_omni.models.voxcpm_common.fixed_order_attention import fixed_order_decode
from sglang_omni.models.voxcpm_common.numerical_attention import (
    VoxCPMNumericalAttention,
    request_local_attention,
)
from sglang_omni.models.voxcpm_common.state_pool import VoxCPMRequestStatePool
from sglang_omni.models.voxcpm_common.tiled_attention import tiled_attention
from sglang_omni.models.voxcpm_common.weights import load_voxcpm_weights


@pytest.mark.parametrize("depthwise", [False, True])
def test_reference_window_projections_preserve_causal_encoding(depthwise: bool) -> None:
    """Window projection must preserve causal alignment and grouped convolutions."""
    encoder = audio_vae.CausalEncoder(4, 8, [2, 3], depthwise=depthwise, v2=True).eval()
    waveform = torch.linspace(-1, 1, 254).reshape(2, 1, 127)
    with torch.inference_mode():
        expected = encoder(waveform)
        encoder.enable_window_projections()
        actual = encoder(waveform)
    for name in ("mu", "logvar", "hidden_state"):
        torch.testing.assert_close(actual[name], expected[name])


def test_reference_encoders_own_separate_snake_executors() -> None:
    first = nn.Sequential(audio_vae.Snake1d(2), audio_vae.Snake1d(2))
    second = audio_vae.Snake1d(2)
    decoder = audio_vae.Snake1d(2)
    checkpoint_keys = set(first.state_dict())
    audio_vae.isolate_encoder_snake(first)
    audio_vae.isolate_encoder_snake(second)
    assert first[0].encoder_script is not None
    assert first[0].encoder_script is first[1].encoder_script
    assert first[0].encoder_script is not second.encoder_script
    assert decoder.encoder_script is None
    assert set(first.state_dict()) == checkpoint_keys
    features = torch.linspace(-1, 1, 12).reshape(1, 2, 6)
    torch.testing.assert_close(first[0](features), decoder(features))


@pytest.mark.accelerator
def test_isolated_snake_warms_serving_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first reference must not receive a cold executor after encoder warmup."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for VAE warmup")
    else:
        pass
    monkeypatch.setenv("SGLANG_VOXCPM_ISOLATE_ENCODER_SNAKE", "1")
    monkeypatch.delenv("SGLANG_VOXCPM_PROJECT_ENCODER_WINDOWS", raising=False)
    monkeypatch.setenv("SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS", "1")
    monkeypatch.delenv("SGLANG_VOXCPM_USE_PUBLIC_SDPA", raising=False)
    builder = engine_builder.VoxCPMEngineBuilder(variant="voxcpm2")
    builder.numerical_attention_enabled = False
    monkeypatch.setattr(engine_builder, "load_voxcpm_tokenizer", Mock())
    encoder = audio_vae.Snake1d(1)
    vae = Mock(sample_rate=16000, latent_dim=64)
    vae.to.return_value.eval.return_value = vae
    vae.encoder = encoder.cuda()
    vae.modules.return_value = [encoder]
    monkeypatch.setattr(engine_builder, "AudioVAEV2", Mock(return_value=vae))
    worker = Mock()
    worker.model_runner.model.model.modules.return_value = []
    worker.model_runner.model.model.patch_size = 4
    warmed: list[torch.jit.ScriptModule | None] = []

    def check_decoder_warmup(latents: torch.Tensor) -> None:
        assert len(warmed) == 3
        assert latents.shape == (1, 64, 4)
        assert latents.is_cuda and latents.dtype == torch.float32
        assert not latents.count_nonzero()

    vae.decode.side_effect = check_decoder_warmup

    def record_executor(module: audio_vae.Snake1d, inputs: tuple[torch.Tensor]) -> None:
        warmed.append(module.encoder_script)

    encoder.register_forward_pre_hook(record_executor)
    builder.setup_model(
        model_worker=worker,
        checkpoint_dir="unused",
        device="cuda",
        gpu_id=0,
        server_args=Mock(),
    )
    assert encoder.encoder_script is not None
    vae.decode.assert_called_once()
    assert len(warmed) == 3 and all(
        script is encoder.encoder_script for script in warmed
    )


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
def test_native_gqa_preserves_single_token_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Folding query heads into tokens changed public SDPA rounding during decode."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for BF16 decode")
    else:
        pass
    query = torch.ones(1, 16, 1, 128, device="cuda", dtype=torch.bfloat16)
    keys = torch.ones(1, 2, 128, 128, device="cuda", dtype=torch.bfloat16)
    values = (
        torch.arange(128, device="cuda", dtype=torch.bfloat16)
        .expand_as(keys)
        .contiguous()
    )
    mask = (torch.arange(128, device="cuda") < 101).view(1, 1, 1, -1)
    dispatch = Mock(wraps=torch.nn.functional.scaled_dot_product_attention)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", dispatch)
    output = request_local_attention(
        query,
        keys,
        values,
        attention_mask=mask,
        use_public_sdpa=True,
        use_native_gqa=True,
    )
    assert dispatch.call_args.args[0].shape == query.shape
    assert dispatch.call_args.kwargs["enable_gqa"]
    assert torch.equal(output, values[:, :1, :1].expand_as(query))


@pytest.mark.accelerator
@pytest.mark.parametrize("head_width", [64, 128])
def test_public_decode_shared_history(head_width: int) -> None:
    """Masked single-query GQA could vary across replays on Hopper."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for captured attention")
    else:
        pass
    generator = torch.Generator(device="cuda").manual_seed(29)
    query = torch.randn(
        1, 16, 1, head_width, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    keys, values = torch.randn(
        2,
        1,
        2,
        32768,
        head_width,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).unbind()
    positions = torch.arange(keys.size(2), device="cuda")
    mask = (positions < 101).view(1, 1, 1, -1)

    def evaluate() -> torch.Tensor:
        return request_local_attention(
            query, keys, values, attention_mask=mask, use_public_sdpa=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate()
    for length in (101, 0, 8193, 32768):
        mask.view(-1).copy_(positions < length)
        expected = evaluate()
        for _ in range(8):
            graph.replay()
            assert torch.equal(captured, expected)
        if length == 0:
            assert not captured.count_nonzero()
        else:
            scores = query.float().reshape(1, 2, 8, head_width) @ keys[
                :, :, :length
            ].float().transpose(-1, -2)
            weights = torch.softmax(scores / head_width**0.5, dim=-1)
            reference = weights @ values[:, :, :length].float()
            torch.testing.assert_close(
                captured.float(), reference.reshape_as(query), atol=0.004, rtol=0.01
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
@pytest.mark.parametrize(
    ("use_public_sdpa", "use_acoustic_flash"),
    [(False, False), (True, False), (True, True)],
    ids=["flash", "public", "local-flash"],
)
def test_generated_feedback_matches_captured_local_encoding(
    use_public_sdpa: bool, use_acoustic_flash: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            module.use_public_sdpa = use_public_sdpa
            module.use_acoustic_flash = use_acoustic_flash
        else:
            pass
    generator = torch.Generator(device="cuda").manual_seed(41)
    features = torch.randn(
        1, 4, 8, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    with torch.no_grad():
        encoder.special_token.zero_()
        with monkeypatch.context() as patch:
            calls = []
            public_attention = core.F.scaled_dot_product_attention

            def observe_public_attention(*args, **kwargs):
                calls.append(kwargs.get("enable_gqa"))
                return public_attention(*args, **kwargs)

            patch.setattr(
                core.F, "scaled_dot_product_attention", observe_public_attention
            )
            encoder(features, preserve_layout=True, generated_feedback=True)
            assert calls == (
                [True] if use_public_sdpa and not use_acoustic_flash else []
            )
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


@pytest.mark.accelerator
@pytest.mark.parametrize("split_tokens", [128, 256])
def test_fixed_order_decode_large_common_offset(split_tokens: int) -> None:
    """Large equal scores could turn an all-ones value history into zeros."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for fixed-order attention")
    else:
        pass
    query = torch.zeros(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    query[..., 0] = 8
    keys = query.new_zeros(1, 2, 257, 64)
    keys[:, 0, :, 0] = 1.25 * 2**35
    keys[:, 1, :, 0] = -1.25 * 2**35
    lengths = torch.tensor([257], device="cuda", dtype=torch.int32)
    output = fixed_order_decode(
        query, keys, torch.ones_like(keys), lengths, split_tokens=split_tokens
    )
    assert torch.equal(output, torch.ones_like(query))


@pytest.mark.accelerator
@pytest.mark.parametrize("heads_per_group", [8, 17])
def test_fixed_order_decode_replays_independent_histories(heads_per_group: int) -> None:
    """Replay must respect changing lengths, empty rows and partial final splits."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for fixed-order attention")
    else:
        pass
    generator = torch.Generator(device="cuda").manual_seed(39)
    query = torch.randn(
        2,
        2 * heads_per_group,
        1,
        64,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    keys, values = torch.randn(
        2, 2, 2, 513, 64, device="cuda", dtype=torch.bfloat16, generator=generator
    ).unbind()
    lengths = torch.tensor([257, 0], device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fixed_order_decode(query, keys, values, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fixed_order_decode(query, keys, values, lengths)
    for history_lengths in ((257, 0), (256, 513), (0, 1)):
        lengths.copy_(torch.tensor(history_lengths, device="cuda", dtype=torch.int32))
        graph.replay()
        for index, length in enumerate(history_lengths):
            if length == 0:
                assert not captured[index].count_nonzero()
            else:
                scores = query[index].float().reshape(2, heads_per_group, 64) @ keys[
                    index, :, :length
                ].float().transpose(-1, -2)
                reference = (
                    torch.softmax(scores / 8, dim=-1)
                    @ values[index, :, :length].float()
                )
                torch.testing.assert_close(
                    captured[index].float(),
                    reference.reshape_as(query[index]),
                    atol=0.004,
                    rtol=0.01,
                )
            single = fixed_order_decode(
                query[index : index + 1],
                keys[index : index + 1],
                values[index : index + 1],
                lengths[index : index + 1],
            )
            assert torch.equal(captured[index], single[0])


@pytest.mark.accelerator
def test_v1_mass_rotation_preserves_pinned_rounding() -> None:
    """Summing the first two panels first changed a pinned BF16 decode result."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for striped attention")
    else:
        pass
    generator = torch.Generator().manual_seed(753)
    query = torch.randn(1, 16, 1, 64, generator=generator).bfloat16().cuda()
    keys, values = (
        torch.randn(2, 1, 2, 128, 64, generator=generator).bfloat16().cuda().unbind()
    )
    lengths = torch.tensor([128], device="cuda", dtype=torch.int32)
    chronological = fixed_order_decode(
        query, keys, values, lengths, split_tokens=128, use_striped_decode=True
    )
    rotated = fixed_order_decode(
        query,
        keys,
        values,
        lengths,
        split_tokens=128,
        use_striped_decode=True,
        rotate_mass_panels=True,
    )
    assert chronological[0, 6, 0, 41].item() == 0.193359375
    assert rotated[0, 6, 0, 41].item() == 0.1943359375


@pytest.mark.accelerator
def test_v2_decode_preserves_identical_kv_groups() -> None:
    """Both KV groups must retain pinned BF16 rounding for a partial third panel."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for striped attention")
    else:
        pass
    generator = torch.Generator().manual_seed(347)
    query, keys, values = (
        torch.randn(144, 128, generator=generator).bfloat16().cuda().split([8, 68, 68])
    )
    query = query.repeat(2, 1).unsqueeze(0)
    mapping = torch.arange(128, device="cuda", dtype=torch.int32).flip(0)
    physical_keys = query.new_full((128, 2, 128), float("nan"))
    physical_values = torch.full_like(physical_keys, float("nan"))
    physical_keys[mapping[:68]] = keys[:, None, :]
    physical_values[mapping[:68]] = values[:, None, :]
    pool = Mock()
    pool.get_kv_buffer.return_value = physical_keys, physical_values
    attention = VoxCPMNumericalAttention(
        request_to_token=mapping[None, :],
        kv_pool=pool,
        layer_id=0,
        capacity=128,
        query_heads=16,
        kv_heads=2,
        head_width=128,
        request_local_numerics=True,
        use_public_sdpa=True,
        use_striped_decode=True,
        rotate_mass_panels=True,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([0], device="cuda"),
        seq_lens=torch.tensor([68], device="cuda", dtype=torch.int32),
    )
    output = attention(query, keys, values, batch)
    assert torch.equal(output[:, :8], output[:, 8:])
    assert output[0, 7, 74].item() == 0.400390625


@pytest.mark.accelerator
def test_striped_decode_rescales_all_panels_at_new_peak() -> None:
    """A higher peak in the next stripe must rescale every prior panel and its mass."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for striped attention")
    else:
        pass
    query = torch.zeros(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    query[..., 0] = 8
    keys = query.new_zeros(1, 1, 8193, 64)
    keys[..., 128:, 0] = -100
    values = torch.zeros_like(keys)
    for panel in range(4):
        values[..., panel * 32 : (panel + 1) * 32, panel] = 1
    # Token 128 belongs to another split; token 8192 revisits the first split.
    keys[..., 128, 0] = 4
    values[..., 128, 4] = 1
    keys[..., 8192, 0] = 5
    values[..., 8192, 5] = 1
    output = fixed_order_decode(
        query,
        keys,
        values,
        torch.tensor([8193], device="cuda", dtype=torch.int32),
        split_tokens=128,
        use_striped_decode=True,
        rotate_mass_panels=True,
    )
    masses = torch.tensor([32.0] * 4 + [math.exp(4), math.exp(5)], dtype=torch.float64)
    expected = (masses / masses.sum()).to(query)
    assert torch.equal(output[..., :6], expected.expand_as(output[..., :6]))
    assert not output[..., 6:].count_nonzero()


@pytest.mark.accelerator
@pytest.mark.parametrize("head_width", [64, 128])
def test_striped_decode_replays_partial_and_empty_histories(head_width: int) -> None:
    """A second stripe must extend its own history without reading masked values."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for striped attention")
    else:
        pass
    capacity = 8321
    query = torch.zeros(2, 16, 1, head_width, device="cuda", dtype=torch.bfloat16)
    keys = query.new_zeros(2, 2, capacity, head_width)
    values = torch.ones_like(keys)
    values[:, :, 8192:] = 65
    values[:, 1].neg_()
    values[1, :, 129:] = float("nan")
    lengths = torch.tensor([8192, 0], device="cuda", dtype=torch.int32)

    def evaluate() -> torch.Tensor:
        return fixed_order_decode(
            query, keys, values, lengths, split_tokens=128, use_striped_decode=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate()
    for first_length, second_length in [(8192, 0), (8320, 129), (8321, 1), (0, 128)]:
        lengths.copy_(
            torch.tensor(
                [first_length, second_length], device="cuda", dtype=torch.int32
            )
        )
        graph.replay()
        assert torch.equal(captured, evaluate())
        for index, length in enumerate((first_length, second_length)):
            if length:
                expected = values[index, :, :length].float().mean(1).bfloat16()
                assert torch.equal(
                    captured[index, :, 0], expected.repeat_interleave(8, dim=0)
                )
            else:
                assert not captured[index].count_nonzero()


@pytest.mark.accelerator
def test_bounded_fold_replays_mixed_history_lengths() -> None:
    """Rows can switch decode paths independently without changing the captured graph."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for bounded decode")
    else:
        pass
    generator = torch.Generator(device="cuda").manual_seed(23)
    query = torch.randn(
        2, 16, 1, 64, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    keys, values = torch.randn(
        2, 2, 2, 257, 64, device="cuda", dtype=torch.bfloat16, generator=generator
    ).unbind()
    pool = Mock()
    pool.get_kv_buffer.return_value = (
        keys.transpose(1, 2).reshape(-1, 2, 64),
        values.transpose(1, 2).reshape(-1, 2, 64),
    )
    attention = VoxCPMNumericalAttention(
        request_to_token=torch.arange(514, device="cuda").view(2, 257),
        kv_pool=pool,
        layer_id=0,
        capacity=257,
        query_heads=16,
        kv_heads=2,
        head_width=64,
        request_local_numerics=True,
        use_public_sdpa=True,
        use_bounded_fold=True,
    )
    lengths = torch.tensor([64, 65], device="cuda", dtype=torch.int32)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.arange(2, device="cuda"),
        seq_lens=lengths,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attention(query, keys, values, batch)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attention(query, keys, values, batch)
    for history_lengths in ((64, 65), (257, 0), (128, 63)):
        lengths.copy_(torch.tensor(history_lengths, device="cuda", dtype=torch.int32))
        legacy = fixed_order_decode(query, keys, values, lengths)
        graph.replay()
        assert torch.equal(legacy, fixed_order_decode(query, keys, values, lengths))
        for index, length in enumerate(history_lengths):
            if length > 64:
                expected = fixed_order_decode(
                    query[index : index + 1],
                    keys[index : index + 1],
                    values[index : index + 1],
                    lengths[index : index + 1],
                    split_tokens=128,
                )
            else:
                mask = (torch.arange(64, device="cuda") < length).view(1, 1, 1, -1)
                expected = request_local_attention(
                    query[index : index + 1],
                    keys[index : index + 1, :, :64].contiguous(),
                    values[index : index + 1, :, :64].contiguous(),
                    attention_mask=mask,
                    use_public_sdpa=True,
                )
            assert torch.equal(captured[index], expected[0])


@pytest.mark.accelerator
@pytest.mark.parametrize("width", [64, 128])
def test_decode_gathers_partial_kv_tiles_by_request(width: int) -> None:
    """A partial last tile must not read stale slots or mix heads across requests."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for fused KV gathering")
    else:
        pass
    keys = torch.zeros(19, 2, width, dtype=torch.bfloat16, device="cuda")
    values = torch.arange(19, device="cuda", dtype=keys.dtype)[:, None, None]
    values = values.expand_as(keys).contiguous()
    values[:, 1].neg_()
    keys[0] = values[0] = float("nan")
    mapping = torch.full((2, 17), -1, device="cuda", dtype=torch.int32)
    mapping[0] = torch.arange(17, 0, -1, device="cuda")
    mapping[1, 0] = 18
    attention = VoxCPMNumericalAttention(
        request_to_token=mapping,
        kv_pool=Mock(get_kv_buffer=Mock(return_value=(keys, values))),
        layer_id=0,
        capacity=17,
        query_heads=4,
        kv_heads=2,
        head_width=width,
        request_local_numerics=True,
        use_striped_decode=True,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1, 0], device="cuda"),
        seq_lens=torch.tensor([1, 17], dtype=torch.int32, device="cuda"),
    )
    query = keys.new_zeros(2, 4 * width)
    output = attention(query, keys, values, batch).reshape(2, 4, width)
    expected = keys.new_tensor([[18, 18, -18, -18], [9, 9, -9, -9]])
    assert torch.equal(output, expected[:, :, None].expand_as(output))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attention(query, keys, values, batch).reshape(2, 4, width)

    batch.req_pool_indices.copy_(torch.tensor([0, 1], device="cuda"))
    batch.seq_lens.copy_(torch.tensor([2, 0], device="cuda"))
    mapping.fill_(-1)
    mapping[0, :2] = torch.tensor([3, 5], device="cuda")
    graph.replay()
    expected = keys.new_tensor([[4, 4, -4, -4], [0, 0, 0, 0]])
    assert torch.equal(captured, expected[:, :, None].expand_as(captured))

    # Opposite query signs select opposite ends of the remapped history in each group.
    mapping[0, :2] = torch.tensor([11, 7], device="cuda")
    keys[11, 0].fill_(4)
    keys[7, 1].fill_(4)
    query[0].view(4, width)[::2].fill_(1)
    query[0].view(4, width)[1::2].fill_(-1)
    graph.replay()
    expected = keys.new_tensor([[11, 7, -7, -11], [0, 0, 0, 0]])
    assert torch.equal(captured, expected[:, :, None].expand_as(captured))
    assert keys[0].isnan().all() and values[0].isnan().all()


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
    assert keys[0].isnan().all() and values[0].isnan().all()
    mapping[1, 0] = 5
    mapping[1, 1] = 3
    assert torch.equal(
        attention(torch.ones(2, 8), torch.empty(0), torch.empty(0), batch), output
    )


@pytest.mark.parametrize("length", [-1, 5])
def test_native_gqa_rejects_invalid_decode_length(length: int) -> None:
    """Native GQA silently treated invalid lengths as empty or truncated histories."""
    cache = torch.ones(4, 1, 4)
    attention = VoxCPMNumericalAttention(
        request_to_token=torch.arange(4).reshape(1, 4),
        kv_pool=Mock(get_kv_buffer=Mock(return_value=(cache, cache))),
        layer_id=0,
        capacity=4,
        query_heads=2,
        kv_heads=1,
        head_width=4,
        request_local_numerics=True,
        use_public_sdpa=True,
        use_native_gqa=True,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([length]),
    )
    with pytest.raises(RuntimeError, match="decode length"):
        attention(torch.ones(1, 8), cache, cache, batch)


@pytest.mark.accelerator
def test_tiled_attention_preserves_score_rounding() -> None:
    """Combining the two score scales rounds the first weight down at a BF16 tie."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for tiled attention")
    else:
        pass
    query = torch.zeros(1, 8, 2, 128, device="cuda", dtype=torch.bfloat16)
    query[..., :2] = 1
    keys = query.new_zeros(1, 1, 2, 128)
    keys[:, :, 0, 0] = -3
    keys[:, :, 0, 1] = 241 / 32768
    values = torch.zeros_like(keys)
    values[:, :, 0] = 1

    # The first weight is just above 393/512, so its BF16 numerator is 197/256.
    actual = tiled_attention(query, keys, values, is_causal=True)
    assert torch.all(actual[:, :, 1] == 223 / 512)


@pytest.mark.accelerator
@pytest.mark.parametrize("is_causal", [True, False])
def test_tiled_attention_preserves_groups_and_partial_blocks(is_causal: bool) -> None:
    """The last partial block must use the right KV group and exclude padding."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for tiled attention")
    else:
        pass
    length = 71 if is_causal else 11
    query = torch.zeros(2, 16, length, 128, device="cuda", dtype=torch.bfloat16)
    keys = query.new_zeros(2, 2, length, 128)
    values = (
        torch.arange(length, device="cuda", dtype=query.dtype)
        .view(1, 1, length, 1)
        .expand_as(keys)
        .contiguous()
    )
    values[:, 1].neg_()
    values[1] += 64
    expected = (
        values.float().cumsum(2)
        / torch.arange(1, length + 1, device="cuda")[None, None, :, None]
    )
    if not is_causal:
        expected = expected[:, :, -1:].expand_as(values)
    else:
        pass
    actual = tiled_attention(query, keys, values, is_causal=is_causal)
    assert torch.equal(actual, expected.bfloat16().repeat_interleave(8, dim=1))


@pytest.mark.accelerator
@pytest.mark.parametrize("use_tiled_attention", [False, True], ids=["flash", "tiled"])
def test_striped_decode_keeps_prefill_causal(
    monkeypatch: pytest.MonkeyPatch,
    use_tiled_attention: bool,
) -> None:
    """Public prefill produced different outputs across processes on identical V2 inputs."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for prefill")
    else:
        pass
    attention = VoxCPMNumericalAttention(
        request_to_token=torch.arange(128, device="cuda").view(2, 64),
        kv_pool=Mock(),
        layer_id=0,
        capacity=64,
        query_heads=16,
        kv_heads=2,
        head_width=128,
        request_local_numerics=True,
        use_public_sdpa=True,
        use_striped_decode=True,
        use_flash_prefill=not use_tiled_attention,
        use_tiled_attention=use_tiled_attention,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[59, 5],
        extend_prefix_lens_cpu=[0, 0],
    )
    query = torch.zeros(64, 16, 128, device="cuda", dtype=torch.bfloat16)
    keys = torch.zeros(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    values = (
        torch.arange(64, device="cuda", dtype=torch.bfloat16)[:, None, None]
        .expand_as(keys)
        .contiguous()
    )
    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        Mock(
            side_effect=AssertionError(
                "public SDPA used for explicitly selected prefill"
            )
        ),
    )
    output = attention(query, keys, values, batch).reshape(64, 16, 128)
    expected = torch.cat((torch.arange(59) / 2, 59 + torch.arange(5) / 2)).to(query)
    assert torch.equal(output, expected[:, None, None].expand_as(output))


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
@pytest.mark.parametrize("request_local_numerics", [False, True])
def test_decode_reuses_generated_feedback_for_both_backbones(
    version: str, request_local_numerics: bool
) -> None:
    """Decode must not recompute a different embedding for the residual backbone."""
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.version = version
    synthesis.request_local_numerics = request_local_numerics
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

        def forward(self, hidden, positions, batch, token_lengths=None):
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


@pytest.mark.accelerator
def test_fractional_guidance_survives_graph_replay() -> None:
    """Graph input buffers rounded per-request guidance and temperature to BF16."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 is required for diffusion graph replay")
    else:
        pass
    synthesis = core.VoxCPMCore.__new__(core.VoxCPMCore)
    nn.Module.__init__(synthesis)
    synthesis.hidden_size = 4
    synthesis.patch_size = 2
    synthesis.feat_dim = 2
    synthesis.version = "v1"
    synthesis.request_local_numerics = True
    synthesis.state_pool = VoxCPMRequestStatePool(
        2, 4, 2, 2, device=torch.device("cuda"), dtype=torch.bfloat16
    )
    synthesis.lm_to_dit_proj = nn.Identity()
    synthesis.res_to_dit_proj = nn.Identity()
    synthesis.stop_proj = nn.Identity()
    synthesis.stop_actn = nn.Identity()
    synthesis.stop_head = nn.Identity()
    synthesis.feat_encoder = FeedbackEncoder()
    synthesis.enc_to_lm_proj = nn.Identity()
    velocity = torch.tensor(
        [[[0.75, 1.25], [1.5, 0.375]], [[0, 0], [0, 0]]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    synthesis.feat_decoder = core.UnifiedCFM(
        Mock(return_value=velocity),
        feat_dim=2,
        patch_size=2,
        inference_timesteps=2,
        mean_mode=False,
        version="v1",
    )
    synthesis.init_diffusion_graphs([2])
    noise = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.4]], [[0, 0], [0, 0]]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    hidden_states = noise.new_zeros(2, 8)
    hidden_states[1, 1] = 1
    for order in ([0, 1], [1, 0]):
        rows = torch.tensor(order, device="cuda")
        temperature = torch.tensor([0.7, 1.0], device="cuda")[rows]
        guidance = torch.tensor([0.0, 1.3], device="cuda")[rows]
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
        torch.tensor([0], device="cuda"),
        temperature=torch.ones(1, device="cuda"),
        cfg_value=torch.zeros(1, device="cuda"),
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
