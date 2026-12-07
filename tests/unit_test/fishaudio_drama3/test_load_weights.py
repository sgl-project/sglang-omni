# SPDX-License-Identifier: Apache-2.0
"""Streaming lifetime, correctness, and error handling of Drama3ForCausalLM.load_weights."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterable, Iterator
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.models.fishaudio_drama3.audio_decoder import AudioDecoder
from sglang_omni.models.fishaudio_drama3.sglang_model import (
    BACKBONE_CHECKPOINT_PREFIX,
    LM_HEAD_CHECKPOINT_NAME,
    Drama3ForCausalLM,
)
from sglang_omni.models.fishaudio_drama3.weights import (
    AudioDecoderWeightLoader,
    load_audio_decoder_weights,
)
from tests.unit_test.fishaudio_drama3.test_audio_decoder import (
    DIM,
    TEXT_VOCAB_SIZE,
    random_checkpoint,
    small_config,
)


class RecordingBackbone:
    """Minimal backbone stub that consumes streamed weights and runs a hook."""

    def __init__(
        self, on_backbone_weight: Callable[[str], None] | None = None
    ) -> None:
        self.received: list[tuple[str, tuple[int, ...]]] = []
        self.on_backbone_weight = on_backbone_weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        for name, tensor in weights:
            self.received.append((name, tuple(tensor.shape)))
            if self.on_backbone_weight is not None:
                self.on_backbone_weight(name)


def make_lm_head(num_candidates: int, hidden_size: int) -> SimpleNamespace:
    weight = nn.Parameter(torch.full((num_candidates, hidden_size), float("nan")))

    def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        with torch.no_grad():
            param.copy_(loaded_weight)

    return SimpleNamespace(weight=weight, weight_loader=weight_loader)


def make_model_harness(
    on_backbone_weight: Callable[[str], None] | None = None,
) -> tuple[Drama3ForCausalLM, RecordingBackbone]:
    config = small_config()
    decoder = AudioDecoder(config)
    model = Drama3ForCausalLM.__new__(Drama3ForCausalLM)
    nn.Module.__init__(model)
    backbone = RecordingBackbone(on_backbone_weight=on_backbone_weight)
    model.audio_decoder = decoder
    model.lm_head = make_lm_head(
        int(decoder.main_token_candidate_ids.shape[0]),
        config.text_config.hidden_size,
    )
    model.model = backbone
    return model, backbone


def test_load_weights_releases_decoder_and_full_lm_head_before_backbone_finishes() -> (
    None
):
    reference_decoder_checkpoint = random_checkpoint(seed=11)
    generator = torch.Generator().manual_seed(17)
    reference_lm_head = torch.randn(TEXT_VOCAB_SIZE, DIM, generator=generator)

    decoder_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    lm_head_refs: list[weakref.ReferenceType[torch.Tensor]] = []
    alive_during_backbone: dict[str, int] = {}

    def check_not_retained(backbone_name: str) -> None:
        gc.collect()
        alive_during_backbone[backbone_name] = sum(
            ref() is not None for ref in (*decoder_refs, *lm_head_refs)
        )

    model, backbone = make_model_harness(on_backbone_weight=check_not_retained)

    def stream_weights() -> Iterator[tuple[str, torch.Tensor]]:
        for name, ref_tensor in reference_decoder_checkpoint.items():
            tensor = ref_tensor.clone()
            decoder_refs.append(weakref.ref(tensor))
            yield name, tensor
            del tensor
        lm_head_tensor = reference_lm_head.clone()
        lm_head_refs.append(weakref.ref(lm_head_tensor))
        yield LM_HEAD_CHECKPOINT_NAME, lm_head_tensor
        del lm_head_tensor
        yield f"{BACKBONE_CHECKPOINT_PREFIX}layers.0.self_attn.q_proj.weight", torch.ones(
            DIM, DIM
        )

    model.load_weights(stream_weights())

    assert backbone.received == [("layers.0.self_attn.q_proj.weight", (DIM, DIM))]
    assert alive_during_backbone == {"layers.0.self_attn.q_proj.weight": 0}

    expected_decoder = AudioDecoder(small_config())
    load_audio_decoder_weights(expected_decoder, reference_decoder_checkpoint.items())
    for name, expected_param in expected_decoder.named_parameters():
        torch.testing.assert_close(
            dict(model.audio_decoder.named_parameters())[name],
            expected_param,
            rtol=0,
            atol=0,
        )

    candidate_ids = model.audio_decoder.main_token_candidate_ids
    torch.testing.assert_close(
        model.lm_head.weight,
        reference_lm_head.index_select(0, candidate_ids),
        rtol=0,
        atol=0,
    )


def test_load_weights_handles_interleaved_backbone_and_decoder_order() -> None:
    reference_decoder_checkpoint = random_checkpoint(seed=23)
    decoder_items = list(reference_decoder_checkpoint.items())
    midpoint = len(decoder_items) // 2
    reference_lm_head = torch.randn(
        TEXT_VOCAB_SIZE, DIM, generator=torch.Generator().manual_seed(29)
    )

    model, backbone = make_model_harness()

    def stream_weights() -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in decoder_items[:midpoint]:
            yield name, tensor.clone()
        yield f"{BACKBONE_CHECKPOINT_PREFIX}embed_tokens.weight", torch.zeros(
            TEXT_VOCAB_SIZE, DIM
        )
        yield LM_HEAD_CHECKPOINT_NAME, reference_lm_head.clone()
        for name, tensor in decoder_items[midpoint:]:
            yield name, tensor.clone()
        yield f"{BACKBONE_CHECKPOINT_PREFIX}norm.weight", torch.ones(DIM)

    model.load_weights(stream_weights())

    assert backbone.received == [
        ("embed_tokens.weight", (TEXT_VOCAB_SIZE, DIM)),
        ("norm.weight", (DIM,)),
    ]
    expected_decoder = AudioDecoder(small_config())
    load_audio_decoder_weights(expected_decoder, reference_decoder_checkpoint.items())
    for name, expected_param in expected_decoder.named_parameters():
        torch.testing.assert_close(
            dict(model.audio_decoder.named_parameters())[name],
            expected_param,
            rtol=0,
            atol=0,
        )
    candidate_ids = model.audio_decoder.main_token_candidate_ids
    torch.testing.assert_close(
        model.lm_head.weight,
        reference_lm_head.index_select(0, candidate_ids),
        rtol=0,
        atol=0,
    )


def test_load_weights_rejects_missing_or_duplicate_lm_head() -> None:
    decoder_items = list(random_checkpoint(seed=31).items())

    missing_model, _ = make_model_harness()
    with pytest.raises(ValueError, match="holds 0 lm_head.weight tensors"):
        missing_model.load_weights(decoder_items)

    duplicate_model, _ = make_model_harness()
    lm_head_a = torch.randn(TEXT_VOCAB_SIZE, DIM)
    lm_head_b = torch.randn(TEXT_VOCAB_SIZE, DIM)
    with pytest.raises(ValueError, match="holds 2 lm_head.weight tensors"):
        duplicate_model.load_weights(
            [
                *decoder_items,
                (LM_HEAD_CHECKPOINT_NAME, lm_head_a),
                (LM_HEAD_CHECKPOINT_NAME, lm_head_b),
            ]
        )


@pytest.mark.parametrize(
    ("bad_lm_head", "error"),
    [
        (torch.zeros(DIM), "must have shape"),
        (torch.zeros(TEXT_VOCAB_SIZE, DIM + 1), "must have shape"),
        (torch.zeros(10, DIM), "fewer than the semantic candidate id"),
    ],
)
def test_load_weights_rejects_invalid_lm_head_shape_or_vocab(
    bad_lm_head: torch.Tensor, error: str
) -> None:
    model, _ = make_model_harness()
    decoder_items = list(random_checkpoint(seed=37).items())
    with pytest.raises(ValueError, match=error):
        model.load_weights([*decoder_items, (LM_HEAD_CHECKPOINT_NAME, bad_lm_head)])


def test_load_weights_rejects_missing_or_duplicate_decoder_shards() -> None:
    decoder_checkpoint = random_checkpoint(seed=41)
    lm_head = torch.randn(TEXT_VOCAB_SIZE, DIM)

    missing_items = list(decoder_checkpoint.items())
    missing_items.pop()
    missing_model, _ = make_model_harness()
    with pytest.raises(ValueError, match="decoder parameter shards unfilled"):
        missing_model.load_weights(
            [*missing_items, (LM_HEAD_CHECKPOINT_NAME, lm_head)]
        )

    first_name, first_tensor = next(iter(decoder_checkpoint.items()))
    duplicate_model, _ = make_model_harness()
    with pytest.raises(ValueError, match="a second time"):
        duplicate_model.load_weights(
            [
                *decoder_checkpoint.items(),
                (first_name, first_tensor),
                (LM_HEAD_CHECKPOINT_NAME, lm_head),
            ]
        )


@pytest.mark.parametrize(
    ("bad_key", "error"),
    [
        ("lm_head.bias", "is not a backbone weight"),
        ("visual.blocks.0.weight", "outside the Drama 3 namespaces"),
    ],
)
def test_load_weights_rejects_unexpected_keys(bad_key: str, error: str) -> None:
    model, _ = make_model_harness()
    with pytest.raises(ValueError, match=error):
        model.load_weights([(bad_key, torch.zeros(1))])


def test_audio_decoder_weight_loader_incremental_matches_batch_loader() -> None:
    checkpoint = random_checkpoint(seed=43)
    incremental_decoder = AudioDecoder(small_config())
    batch_decoder = AudioDecoder(small_config())

    loader = AudioDecoderWeightLoader(incremental_decoder)
    for name, tensor in checkpoint.items():
        loader.load_tensor(name, tensor)
    loader.validate_complete()
    load_audio_decoder_weights(batch_decoder, checkpoint.items())

    for name, expected_param in batch_decoder.named_parameters():
        torch.testing.assert_close(
            dict(incremental_decoder.named_parameters())[name],
            expected_param,
            rtol=0,
            atol=0,
        )
