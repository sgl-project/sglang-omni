# SPDX-License-Identifier: Apache-2.0
"""Speaker embeddings of 16 kHz speech from a 3D-Speaker CAM++ ONNX model."""

import functools
from dataclasses import dataclass

import numpy as np
import onnxruntime
import torch
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import hf_hub_download

SPEAKER_EMBEDDING_SAMPLE_RATE_HZ = 16000
SPEAKER_EMBEDDING_REPOSITORY = "csukuangfj/speaker-embedding-models"
SPEAKER_EMBEDDING_FILENAME = (
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
SPEAKER_EMBEDDING_REVISION = "0743f301363dec56491a490f6d6cbc9d67f9a3bf"
MEL_BINS = 80


@dataclass(frozen=True)
class SpeakerEmbeddingModel:
    session: onnxruntime.InferenceSession

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """The unit-length embedding of mono float32 samples in [-1, 1]."""
        mel_features = kaldi.fbank(
            torch.from_numpy(samples).unsqueeze(0),
            num_mel_bins=MEL_BINS,
            dither=0,
            sample_frequency=SPEAKER_EMBEDDING_SAMPLE_RATE_HZ,
        )
        mel_features = mel_features - mel_features.mean(dim=0, keepdim=True)
        embedding = self.session.run(
            None,
            {self.session.get_inputs()[0].name: mel_features.unsqueeze(0).numpy()},
        )[0].reshape(-1)
        return embedding / np.linalg.norm(embedding)


@functools.cache
def load_speaker_embedding_model() -> SpeakerEmbeddingModel:
    """The model from the Hugging Face cache, downloaded on first use; one per process."""
    path = hf_hub_download(
        SPEAKER_EMBEDDING_REPOSITORY,
        SPEAKER_EMBEDDING_FILENAME,
        revision=SPEAKER_EMBEDDING_REVISION,
    )
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return SpeakerEmbeddingModel(
        onnxruntime.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"]
        )
    )
