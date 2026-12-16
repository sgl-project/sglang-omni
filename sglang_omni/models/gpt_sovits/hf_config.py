# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS text-to-semantic decoder config."""

from __future__ import annotations

from transformers import PretrainedConfig

MODEL_TYPE = "gpt_sovits"
ARCHITECTURE = "GPTSoVITSTextToSemanticModel"
# note (XXXXRT666): 60 s of speech at 25 semantic tokens a second
MAX_SEMANTIC_TOKENS = 1500


class GPTSoVITSConfig(PretrainedConfig):
    """Post-norm decoder over phone tokens then semantic tokens; semantic id eos_token_id ends a request."""

    model_type = MODEL_TYPE

    def __init__(
        self,
        hidden_size: int = 512,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 16,
        num_hidden_layers: int = 24,
        head_dim: int = 32,
        intermediate_size: int = 2048,
        layer_norm_eps: float = 1e-5,
        vocab_size: int = 1025,
        phone_vocab_size: int = 732,
        bert_feature_size: int = 1024,
        eos_token_id: int = 1024,
        max_position_embeddings: int = 4096,
        max_semantic_tokens: int = MAX_SEMANTIC_TOKENS,
        **kwargs: object,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.layer_norm_eps = layer_norm_eps
        self.vocab_size = vocab_size
        self.phone_vocab_size = phone_vocab_size
        self.bert_feature_size = bert_feature_size
        self.eos_token_id = eos_token_id
        self.max_position_embeddings = max_position_embeddings
        self.max_semantic_tokens = max_semantic_tokens
        super().__init__(**kwargs)
