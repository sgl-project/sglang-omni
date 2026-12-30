# SPDX-License-Identifier: Apache-2.0
"""Check SenseNova decoder table sharing against per-layer rotary evaluation."""

from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang")

import torch

from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import (
    ForwardRotaryCache,
    Qwen3Model,
    Qwen3RotaryEmbedding,
)
from tests.unit_test.fixtures.sensenova import (
    tiny_sensenova_model,
    torch_fused_op_backend,
)


def record_tables(
    decoder: Qwen3Model, stack: ExitStack
) -> list[tuple[int, str, torch.dtype, torch.dtype]]:
    calls: list[tuple[int, str, torch.dtype, torch.dtype]] = []

    def record(layer: int, axis: str) -> Callable:
        def after_rotary(
            module: torch.nn.Module,
            args: tuple,
            output: tuple[torch.Tensor, torch.Tensor],
        ) -> None:
            cos, sin = output
            calls.append((layer, axis, cos.dtype, sin.dtype))

        return after_rotary

    for index, layer in enumerate(decoder.layers):
        attention = layer.self_attn
        for axis, rotary in (
            ("t", attention.rotary_emb),
            ("hw", attention.rotary_emb_hw),
        ):
            stack.enter_context(rotary.register_forward_hook(record(index, axis)))
    return calls


@pytest.mark.parametrize("generation", [False, True])
@pytest.mark.parametrize(
    "batch_size, dtype, autocast",
    [
        (1, torch.float32, False),
        (2, torch.float32, False),
        (1, torch.bfloat16, True),
        (1, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_rotary_tables_per_forward(
    generation: bool, batch_size: int, dtype: torch.dtype, autocast: bool
) -> None:
    with torch_fused_op_backend(), ExitStack() as stack:
        decoder = tiny_sensenova_model(num_hidden_layers=3).language_model.model
        hidden = torch.randn(batch_size, 5, 32, dtype=dtype)
        if autocast:
            stack.enter_context(torch.autocast("cpu", dtype=dtype))
        else:
            decoder.to(dtype=dtype)
        indicators = torch.full((batch_size, 5), generation)
        positions = torch.arange(5) * torch.tensor([[1], [2], [3]])
        if batch_size > 1:
            positions = torch.stack((positions, positions.flip(-1)))
        calls = record_tables(decoder, stack)
        for indexes in (positions, positions.square()):
            calls.clear()
            actual = decoder(
                inputs_embeds=hidden,
                indexes=indexes,
                image_gen_indicators=indicators,
                attention_mask={"full_attention": None},
                use_cache=False,
            ).last_hidden_state
            assert [(layer, axis) for layer, axis, *_ in calls] == [
                (0, "t"),
                (0, "hw"),
                (0, "hw"),
            ]
            if not autocast:
                assert all(cos == sin == dtype for _, _, cos, sin in calls)

            expected = hidden
            for layer in decoder.layers:
                expected = layer(
                    expected,
                    indexes=indexes,
                    image_gen_indicators=indicators,
                    exist_image_gen_tokens=generation,
                    exist_non_image_gen_tokens=not generation,
                )
            norm = decoder.norm_mot_gen if generation else decoder.norm
            torch.testing.assert_close(actual, norm(expected), rtol=0, atol=0)


@pytest.mark.parametrize("generation", [False, True])
@torch.inference_mode()
def test_rotary_table_dtype_follows_normalized_input(generation: bool) -> None:
    with torch_fused_op_backend():
        attention = tiny_sensenova_model().language_model.model.layers[0].self_attn
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        cache = ForwardRotaryCache(indexes)
        attention.build_rotary_tables(inputs.bfloat16(), indexes, cache)
        forward = attention.forward_gen if generation else attention.forward_und
        expected, _ = forward(inputs, indexes, None)
        actual, _ = forward(inputs, indexes, None, rotary_cache=cache)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_rotary_tables_reused_after_dtype_change() -> None:
    with torch_fused_op_backend(), ExitStack() as stack:
        decoder = tiny_sensenova_model().language_model.model
        attention = decoder.layers[0].self_attn
        calls = record_tables(decoder, stack)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        cache = ForwardRotaryCache(indexes)
        for dtype in (torch.bfloat16, torch.float32, torch.bfloat16):
            inputs = torch.randn(1, 5, 32, dtype=dtype)
            calls.clear()
            first = attention.build_rotary_tables(inputs, indexes, cache)
            second = attention.build_rotary_tables(inputs, indexes, cache)
            assert len(calls) == 3
            assert all(cos == sin == dtype for _, _, cos, sin in calls)
            torch.testing.assert_close(first, second, rtol=0, atol=0)


@torch.inference_mode()
def test_wrapped_decoder_without_attention_attribute() -> None:
    with torch_fused_op_backend():
        decoder = tiny_sensenova_model(num_hidden_layers=2).language_model.model
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        indicators = torch.ones(1, 5, dtype=torch.bool)

        def generate() -> torch.Tensor:
            return decoder(
                inputs_embeds=inputs,
                indexes=indexes,
                image_gen_indicators=indicators,
                attention_mask={"full_attention": None},
                use_cache=False,
            ).last_hidden_state

        expected = generate()
        layer = decoder.layers[0]
        wrapper = torch.nn.Module()
        wrapper.attention_type = layer.attention_type
        wrapper.forward = layer.forward
        decoder.layers[0] = wrapper
        torch.testing.assert_close(generate(), expected, rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("generation", [False, True])
@pytest.mark.parametrize("skipped", [None, 0, 1])
def test_rotary_tables_are_built_after_layer_pre_hooks(
    generation: bool, skipped: int | None
) -> None:
    with torch_fused_op_backend():
        decoder = tiny_sensenova_model(
            num_hidden_layers=3, head_dim=16
        ).language_model.model
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])

        def generate() -> torch.Tensor:
            return decoder(
                inputs_embeds=inputs,
                indexes=indexes,
                image_gen_indicators=torch.full((1, 5), generation),
                attention_mask={"full_attention": None},
                use_cache=False,
            ).last_hidden_state

        if skipped is not None:
            decoder.layers[skipped].forward = (
                lambda hidden_states, **kwargs: hidden_states
            )
        expected = generate()
        layer = decoder.layers[1 if skipped == 0 else 0]
        rotary = layer.self_attn.rotary_emb
        frequencies = rotary.inv_freq
        rotary.inv_freq = torch.zeros_like(frequencies)

        def restore_frequencies(
            module: torch.nn.Module, args: tuple[torch.Tensor, ...]
        ) -> None:
            module.self_attn.rotary_emb.inv_freq = frequencies

        with ExitStack() as stack:
            stack.enter_context(layer.register_forward_pre_hook(restore_frequencies))
            builds = record_tables(decoder, stack)
            torch.testing.assert_close(generate(), expected, rtol=0, atol=0)
            assert [i for i, *_ in builds] == [1 if skipped == 0 else 0] * 3


@torch.inference_mode()
def test_skipped_generation_layers_do_not_materialize_tables() -> None:
    with torch_fused_op_backend():
        decoder = tiny_sensenova_model(num_hidden_layers=2).language_model.model
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        skipped = torch.nn.Module()
        skipped.forward = Mock(return_value=inputs)
        decoder.set_generation_blocks(skipped)
        with ExitStack() as stack:
            builds = record_tables(decoder, stack)
            result = decoder(
                inputs_embeds=inputs,
                indexes=indexes,
                image_gen_indicators=torch.ones(1, 5, dtype=torch.bool),
                attention_mask={"full_attention": None},
                use_cache=False,
                update_cache=False,
            )
        skipped.forward.assert_called_once()
        assert not builds
        torch.testing.assert_close(
            result.last_hidden_state, decoder.norm_mot_gen(inputs)
        )


@pytest.mark.parametrize("skip_middle", [False, True])
@torch.inference_mode()
def test_generation_blocks_share_tables(skip_middle: bool) -> None:
    pytest.importorskip("cache_dit")
    from sglang_omni.models.sensenova_u1.native.cache_dit import (
        SenseNovaGenerationBlocks,
    )

    with torch_fused_op_backend(), ExitStack() as stack:
        decoder = tiny_sensenova_model(num_hidden_layers=3).language_model.model
        if skip_middle:
            decoder.layers[1].forward = lambda hidden_states, **kwargs: hidden_states
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])

        def generate() -> torch.Tensor:
            return decoder(
                inputs_embeds=inputs,
                indexes=indexes,
                image_gen_indicators=torch.ones(1, 5, dtype=torch.bool),
                attention_mask={"full_attention": None},
                use_cache=False,
                update_cache=False,
            ).last_hidden_state

        expected = generate()
        blocks = SenseNovaGenerationBlocks(decoder.layers)
        decoder.set_generation_blocks(blocks)
        builds = record_tables(decoder, stack)
        with patch.object(blocks, "forward", wraps=blocks.forward) as run_blocks:
            torch.testing.assert_close(generate(), expected, rtol=0, atol=0)
        run_blocks.assert_called_once()
        assert [i for i, *_ in builds] == [0, 0, 0]


@torch.inference_mode()
def test_non_default_rotary_keeps_layer_local_frequencies() -> None:
    with torch_fused_op_backend():
        decoder = tiny_sensenova_model(num_hidden_layers=2).language_model.model
        first, second = (layer.self_attn for layer in decoder.layers)
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        cache = ForwardRotaryCache(indexes)
        first.build_rotary_tables(inputs, indexes, cache)
        second.rotary_emb.rope_type = "linear"
        second.rotary_emb.inv_freq.mul_(0.5)
        expected = second.build_rotary_tables(inputs, indexes)
        actual = second.build_rotary_tables(inputs, indexes, cache)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_replaced_indexes_do_not_reuse_static_tables() -> None:
    with torch_fused_op_backend():
        attention = tiny_sensenova_model().language_model.model.layers[0].self_attn
        inputs = torch.randn(1, 5, 32)
        indexes = torch.arange(5) * torch.tensor([[1], [2], [3]])
        cache = ForwardRotaryCache(indexes)
        attention.build_rotary_tables(inputs, indexes, cache)
        changed = indexes.flip(0)
        actual = attention.build_rotary_tables(inputs, changed, cache)
        expected = (
            attention.rotary_emb(inputs, changed[0:1]),
            attention.rotary_emb_hw(inputs, changed[1:2]),
            attention.rotary_emb_hw(inputs, changed[2:3]),
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("spatial", [False, True])
@torch.inference_mode()
def test_dynamic_rotary_expands_and_resets_with_static_peer(spatial: bool) -> None:
    with torch_fused_op_backend():
        decoder = tiny_sensenova_model(
            num_hidden_layers=2, head_dim=32
        ).language_model.model
        first, second = (layer.self_attn for layer in decoder.layers)
        attr = "rotary_emb_hw" if spatial else "rotary_emb"
        config = deepcopy(getattr(second, attr).config)
        config.max_position_embeddings = 8
        config.rope_parameters = dict(
            rope_type="dynamic", factor=2.0, rope_theta=10000.0
        )
        dynamic = Qwen3RotaryEmbedding(config)
        setattr(second, attr, dynamic)
        reference = deepcopy(second)
        inputs = torch.randn(1, 5, 32)
        for stride in (1, 4, 1):
            indexes = torch.arange(5).repeat(3, 1) * stride
            cache = ForwardRotaryCache(indexes)
            original = first.build_rotary_tables(inputs, indexes, cache)
            actual = second.build_rotary_tables(inputs, indexes, cache)
            expected = (
                reference.rotary_emb(inputs, indexes[0:1]),
                reference.rotary_emb_hw(inputs, indexes[1:2]),
                reference.rotary_emb_hw(inputs, indexes[2:3]),
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert dynamic.max_seq_len_cached == max(8, 4 * stride + 1)
            assert cache.tables is original
