# SPDX-License-Identifier: Apache-2.0
"""The KV pool of a sub model engine is sized from the sub model's layers.

SGLang builds the engine's ModelConfig from the root checkpoint config and,
for a config with a thinker_config, takes the thinker's text config, so
the Qwen3-Omni talker engine starts with the thinker's 48 layers in both
num_hidden_layers and num_attention_layers. SGLang then sizes the pool
from the larger of the two through resolve_layer_indices. The override
has to leave the pool at the talker's 20 layers and the thinker's at 48.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")

from sglang.srt.model_executor.model_runner_components.layer_setup import (  # noqa: E402
    resolve_layer_indices,
)

from sglang_omni.model_runner.model_worker import ModelWorker  # noqa: E402
from tests.unit_test.fixtures.cohere_asr_v2 import tiny_config  # noqa: E402


def qwen3_omni_engine_config():
    thinker_text = SimpleNamespace(
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        hidden_size=2048,
        head_dim=128,
        vocab_size=152064,
    )
    talker_text = SimpleNamespace(
        num_hidden_layers=20,
        num_attention_heads=16,
        num_key_value_heads=2,
        hidden_size=1024,
        head_dim=128,
        vocab_size=3072,
    )
    hf_config = SimpleNamespace(
        architectures=["Qwen3OmniMoeForConditionalGeneration"],
        thinker_config=SimpleNamespace(text_config=thinker_text),
        talker_config=SimpleNamespace(text_config=talker_text),
    )
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=thinker_text,
        num_attention_heads=thinker_text.num_attention_heads,
        num_key_value_heads=thinker_text.num_key_value_heads,
        hidden_size=thinker_text.hidden_size,
        num_hidden_layers=thinker_text.num_hidden_layers,
        num_attention_layers=thinker_text.num_hidden_layers,
        num_nextn_predict_layers=None,
        swa_attention_layer_ids=None,
        head_dim=thinker_text.head_dim,
        vocab_size=thinker_text.vocab_size,
    )


def pool_layers(config) -> int:
    return resolve_layer_indices(
        model=object(),
        model_config=config,
        is_draft_worker=False,
    ).num_effective_layers


def test_talker_pool_is_sized_from_the_talker_layers() -> None:
    config = qwen3_omni_engine_config()
    assert pool_layers(config) == 48
    ModelWorker.apply_arch_override(config, "Qwen3OmniTalker")
    assert pool_layers(config) == 20
    assert config.num_key_value_heads == 2


def test_talker_engine_reads_the_codec_vocabulary() -> None:
    """The talker engine's vocabulary is the codec vocabulary before any warmup forward draws token ids from it."""
    config = qwen3_omni_engine_config()
    ModelWorker.apply_arch_override(config, "Qwen3OmniTalker")
    assert config.vocab_size == 3072


def cohere_asr_v2_engine_config():
    hf_config = tiny_config()
    text_config = hf_config.decoder_config
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
        is_encoder_decoder=False,
        num_attention_heads=text_config.num_attention_heads,
        num_key_value_heads=text_config.num_key_value_heads,
        hidden_size=text_config.hidden_size,
        num_hidden_layers=text_config.num_hidden_layers,
        num_attention_layers=text_config.num_hidden_layers,
        num_nextn_predict_layers=None,
        swa_attention_layer_ids=None,
        head_dim=text_config.head_dim,
        vocab_size=text_config.vocab_size,
    )


def test_cohere_asr_v2_pool_holds_cross_attention_layers_and_heads() -> None:
    """Cross-attention takes a pool layer per decoder layer and the full head count, while
    the model's own config keeps the grouped count its weight loading expands from."""
    config = cohere_asr_v2_engine_config()
    ModelWorker.apply_arch_override(config, "CohereAsrV2ForConditionalGeneration")
    decoder_config = config.hf_config.decoder_config
    assert config.is_encoder_decoder
    assert pool_layers(config) == 2 * decoder_config.num_hidden_layers
    assert (
        config.hf_text_config.num_key_value_heads == decoder_config.num_attention_heads
    )
    assert decoder_config.num_key_value_heads == 2
