# SPDX-License-Identifier: Apache-2.0
"""Chatterbox T3 model config: a Llama-520M backbone with speech-token vocab."""

from __future__ import annotations

from transformers import LlamaConfig

MODEL_TYPE = "chatterbox_tts"
ARCHITECTURE = "ChatterboxMultilingualTTS"

# note: the multilingual model ships one voice per code in upstream SUPPORTED_LANGUAGES
SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

TEXT_VOCAB_SIZE = 2454
SPEECH_VOCAB_SIZE = 8194
TEXT_SOT_TOKEN_ID = 255
TEXT_EOT_TOKEN_ID = 0
SPEECH_BOS_TOKEN_ID = 6561
SPEECH_EOS_TOKEN_ID = 6562
# note: the multilingual cond prefix is spkr(1) + perceiver(32) + emotion_adv(1)
COND_PREFIX_TOKENS = 34
MAX_TEXT_TOKENS = 2048
MAX_SPEECH_TOKENS = 4096
MAX_NEW_SPEECH_TOKENS = 1000
S3GEN_SAMPLE_RATE = 24000
S3_TOKEN_RATE = 25
AUDIO_SAMPLES_PER_TOKEN = S3GEN_SAMPLE_RATE // S3_TOKEN_RATE
# Longest sequence: cond(34) + text(SOT + 2048 + EOT) + BOS + 1000 generated.
CONTEXT_LENGTH = 4096
# note: the backbone keeps the upstream llama3-style RoPE scaling (t3 llama_configs).
LLAMA3_ROPE_SCALING = {
    "factor": 8.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 8192,
    "rope_type": "llama3",
}


class ChatterboxConfig(LlamaConfig):
    """Llama backbone hyperparameters plus the two speech/text dict sizes.

    vocab_size is the speech-token vocab: decode logits are over speech tokens and
    the engine's KV requests use it as the request vocab.
    """

    model_type = MODEL_TYPE

    def __init__(
        self,
        speech_vocab_size: int = SPEECH_VOCAB_SIZE,
        text_vocab_size: int = TEXT_VOCAB_SIZE,
        chatterbox_components: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        self.speech_vocab_size = speech_vocab_size
        self.text_vocab_size = text_vocab_size
        self.chatterbox_components = list(chatterbox_components or [])
        kwargs.setdefault("rope_scaling", dict(LLAMA3_ROPE_SCALING))
        super().__init__(
            vocab_size=SPEECH_VOCAB_SIZE,
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=kwargs.pop("num_hidden_layers", 30),
            num_attention_heads=kwargs.pop("num_attention_heads", 16),
            num_key_value_heads=kwargs.pop("num_key_value_heads", 16),
            head_dim=64,
            rms_norm_eps=1e-5,
            rope_theta=500000.0,
            max_position_embeddings=131072,
            tie_word_embeddings=False,
            attention_bias=False,
            mlp_bias=False,
            bos_token_id=SPEECH_BOS_TOKEN_ID,
            eos_token_id=SPEECH_EOS_TOKEN_ID,
            **kwargs,
        )
