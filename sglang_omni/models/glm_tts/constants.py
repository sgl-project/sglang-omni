# SPDX-License-Identifier: Apache-2.0
"""Contract between the GLM-TTS tokenizer, language model and flow."""

SAMPLE_RATE = 24_000
SPEECH_TOKEN_COUNT = 32_768
CONTEXT_LENGTH = 8_192
VOCAB_SIZE = 98_304
# note (Haoyang Ping): Speech ends with the user delimiter instead of Llama's EOS.
END_OF_AUDIO = 59_253
BEGIN_OF_AUDIO = 59_260
SPEECH_TOKEN_START = 61_498
