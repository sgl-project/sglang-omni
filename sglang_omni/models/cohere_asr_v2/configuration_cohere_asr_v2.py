# SPDX-License-Identifier: Apache-2.0
"""Hugging Face configuration for Cohere ASR v2 checkpoints."""

from __future__ import annotations

from transformers import AutoConfig, PretrainedConfig

MODEL_TYPE = "cohere_asr_v2"
ENCODER_MODEL_TYPE = "cohere_asr_v2_encoder"
DECODER_MODEL_TYPE = "cohere_asr_v2_decoder"


class CohereAsrV2EncoderConfig(PretrainedConfig):
    """FastConformer encoder: subsampling convolutions, then conformer blocks."""

    model_type = ENCODER_MODEL_TYPE

    def __init__(
        self,
        hidden_size: int = 768,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 8,
        intermediate_size: int = 2304,
        hidden_act: str = "silu",
        attention_bias: bool = False,
        attention_output_bias: bool = True,
        mlp_bias: bool = True,
        qk_norm: bool = True,
        rms_norm_eps: float = 2.44140625e-10,
        rope_parameters: dict[str, str | float] | None = None,
        convolution_bias: bool = True,
        conv_kernel_size: int = 9,
        feed_forward_residual_scale: float = 0.5,
        subsampling_factor: int = 8,
        subsampling_conv_channels: int = 256,
        subsampling_conv_kernel_size: int = 3,
        subsampling_conv_stride: int = 2,
        subsampling_act: str = "silu",
        num_mel_bins: int = 128,
        **kwargs: object,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.attention_output_bias = attention_output_bias
        self.mlp_bias = mlp_bias
        self.qk_norm = qk_norm
        self.rms_norm_eps = rms_norm_eps
        self.rope_parameters = rope_parameters or {
            "rope_type": "default",
            "rope_theta": 10000.0,
        }
        self.convolution_bias = convolution_bias
        self.conv_kernel_size = conv_kernel_size
        self.feed_forward_residual_scale = feed_forward_residual_scale
        self.subsampling_factor = subsampling_factor
        self.subsampling_conv_channels = subsampling_conv_channels
        self.subsampling_conv_kernel_size = subsampling_conv_kernel_size
        self.subsampling_conv_stride = subsampling_conv_stride
        self.subsampling_act = subsampling_act
        self.num_mel_bins = num_mel_bins
        super().__init__(**kwargs)


class CohereAsrV2DecoderConfig(PretrainedConfig):
    """Transformer decoder with grouped-query self-attention and cross-attention."""

    model_type = DECODER_MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 1024,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        intermediate_size: int = 3072,
        hidden_act: str = "silu",
        attention_bias: bool = False,
        mlp_bias: bool = False,
        rms_norm_eps: float = 2.44140625e-10,
        rope_parameters: dict[str, str | float] | None = None,
        max_position_embeddings: int = 4096,
        encoder_hidden_size: int = 768,
        **kwargs: object,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.rms_norm_eps = rms_norm_eps
        self.rope_parameters = rope_parameters or {
            "rope_type": "default",
            "rope_theta": 10000.0,
        }
        self.max_position_embeddings = max_position_embeddings
        self.encoder_hidden_size = encoder_hidden_size
        super().__init__(**kwargs)


class CohereAsrV2Config(PretrainedConfig):
    """Encoder-decoder ASR model: FastConformer encoder, projector, Transformer decoder."""

    model_type = MODEL_TYPE
    sub_configs = {
        "encoder_config": CohereAsrV2EncoderConfig,
        "decoder_config": CohereAsrV2DecoderConfig,
    }

    def __init__(
        self,
        encoder_config: CohereAsrV2EncoderConfig | dict[str, object] | None = None,
        decoder_config: CohereAsrV2DecoderConfig | dict[str, object] | None = None,
        alignment_head_config: dict[str, object] | None = None,
        word_timestamp_layer: int | None = None,
        word_timestamp_vocab_size: int | None = None,
        word_boundary_layer: int | None = None,
        word_boundary_hidden_size: int | None = None,
        word_boundary_kernel_size: int | None = None,
        word_boundary_dilations: list[int] | None = None,
        vocab_size: int = 16384,
        tie_word_embeddings: bool = True,
        is_encoder_decoder: bool = True,
        pad_token_id: int = 2,
        bos_token_id: int = 4,
        eos_token_id: int = 3,
        decoder_start_token_id: int = 13764,
        **kwargs: object,
    ) -> None:
        if isinstance(encoder_config, dict):
            encoder_config = CohereAsrV2EncoderConfig(**encoder_config)
        elif encoder_config is None:
            encoder_config = CohereAsrV2EncoderConfig()
        else:
            pass
        if isinstance(decoder_config, dict):
            decoder_config = CohereAsrV2DecoderConfig(**decoder_config)
        elif decoder_config is None:
            decoder_config = CohereAsrV2DecoderConfig()
        else:
            pass
        if decoder_config.vocab_size != vocab_size:
            raise ValueError(
                f"decoder vocab_size {decoder_config.vocab_size} does not match "
                f"vocab_size {vocab_size}"
            )
        else:
            pass
        self.encoder_config = encoder_config
        self.decoder_config = decoder_config
        # note (0xjeffro): the word timestamp heads are not served yet; their
        # settings are kept so the checkpoint config round-trips unchanged.
        # note (zhujiale): the vLLM export flattens the nested alignment settings.
        if alignment_head_config is None and word_timestamp_layer is not None:
            alignment_head_config = {
                "model_type": "cohere_asr_v2_alignment_head",
                "word_timestamp_layer": word_timestamp_layer,
                "vocab_size": word_timestamp_vocab_size,
                "word_boundary_layer": word_boundary_layer,
                "hidden_size": word_boundary_hidden_size,
                "kernel_size": word_boundary_kernel_size,
                "word_boundary_dilations": word_boundary_dilations,
            }
        else:
            pass
        self.alignment_head_config = dict(alignment_head_config or {})
        self.vocab_size = vocab_size
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            is_encoder_decoder=is_encoder_decoder,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            decoder_start_token_id=decoder_start_token_id,
            **kwargs,
        )

    @property
    def text_config(self) -> CohereAsrV2DecoderConfig:
        """The decoder settings, under the name SGLang reads a language model's from."""
        return self.decoder_config


def register_cohere_asr_v2_hf_config() -> None:
    """Map the checkpoint's model types to these classes for AutoConfig."""
    # note (0xjeffro): exist_ok replaces any mapping a newer transformers
    # ships, since the model code reads this package's field names.
    AutoConfig.register(MODEL_TYPE, CohereAsrV2Config, exist_ok=True)
    AutoConfig.register(ENCODER_MODEL_TYPE, CohereAsrV2EncoderConfig, exist_ok=True)
    AutoConfig.register(DECODER_MODEL_TYPE, CohereAsrV2DecoderConfig, exist_ok=True)
