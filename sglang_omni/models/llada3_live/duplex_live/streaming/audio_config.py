"""LLaDA-Live model configuration."""

from transformers.configuration_utils import PretrainedConfig


class LLaDA3LiveAudioEncoderConfig(PretrainedConfig):
    model_type = "llada3_live_audio"

    def __init__(
        self,
        d_model=896,
        encoder_layers=18,
        encoder_attention_heads=14,
        encoder_ffn_dim=3584,
        num_mel_bins=128,
        n_window=50,
        n_window_infer=800,
        output_dim=1024,
        downsample_hidden_size=480,
        max_position_embeddings=13,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        activation_function="gelu",
        scale_embedding=False,
        adapter_output_dim=1536,
        adapter_num_layers=2,
        adapter_activation="gelu",
        adapter_include_origin_projector=True,
        adapter_hidden_dim=None,
        adapter_origin_activation=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.num_mel_bins = num_mel_bins
        self.n_window = n_window
        self.n_window_infer = n_window_infer
        self.output_dim = output_dim
        self.downsample_hidden_size = downsample_hidden_size
        self.max_position_embeddings = max_position_embeddings
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.activation_function = activation_function
        self.scale_embedding = scale_embedding
        self.adapter_output_dim = adapter_output_dim
        self.adapter_num_layers = adapter_num_layers
        self.adapter_activation = adapter_activation
        self.adapter_include_origin_projector = adapter_include_origin_projector
        self.adapter_hidden_dim = adapter_hidden_dim
        # Old packages shared the activation between both projectors.
        self.adapter_origin_activation = (
            adapter_activation
            if adapter_origin_activation is None
            else adapter_origin_activation
        )
