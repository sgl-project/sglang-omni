# SPDX-License-Identifier: Apache-2.0
# The T3 prefix construction, classifier-free guidance and sampling arithmetic,
# text normalization and the S3Gen conditioning protocol are adapted from
# Chatterbox (https://github.com/resemble-ai/chatterbox), licensed under MIT.
"""Chatterbox multilingual text-to-speech pipeline."""

CHATTERBOX_INSTALL_HINT = (
    "Chatterbox support requires the `chatterbox-tts` package. Install it in the "
    "serving environment before launching Chatterbox, e.g. "
    "`pip install --no-deps chatterbox-tts conformer resemble-perth "
    "pykakasi==2.3.0 jaconv deprecated spacy-pkuseg srsly s3tokenizer onnx2torch onnx "
    "'setuptools<81'`."
)

__all__ = ["CHATTERBOX_INSTALL_HINT"]
