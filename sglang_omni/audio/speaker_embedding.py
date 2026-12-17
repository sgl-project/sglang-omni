# SPDX-License-Identifier: Apache-2.0
"""Speaker embeddings of 16 kHz speech from a 3D-Speaker CAM++ ONNX model."""

import asyncio
import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime
import torch
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import hf_hub_download

from sglang_omni.proto.streams import MAX_SPEAKER_CLIP_BYTES

SPEAKER_EMBEDDING_SAMPLE_RATE_HZ = 16000
SPEAKER_EMBEDDING_REPOSITORY = "csukuangfj/speaker-embedding-models"
SPEAKER_EMBEDDING_FILENAME = (
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
SPEAKER_EMBEDDING_REVISION = "0743f301363dec56491a490f6d6cbc9d67f9a3bf"
SPEAKER_EMBEDDING_SHA256 = (
    "aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2"
)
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


def speaker_samples(pcm: bytes) -> np.ndarray:
    """Trim edge silence so VAD padding does not count toward the minimum speech duration."""
    if not pcm or len(pcm) % 2 or len(pcm) > MAX_SPEAKER_CLIP_BYTES:
        return np.empty(0, dtype=np.float32)
    else:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        magnitude = np.abs(samples)
        audible = np.flatnonzero(magnitude > 0.01 * magnitude.max())
        return samples[audible[0] : audible[-1] + 1] if audible.size else samples[:0]


class PrimarySpeaker:
    """A fixed voice reference for one call, independent of subsequent utterances."""

    def __init__(self, pcm: bytes) -> None:
        samples = speaker_samples(pcm)
        if samples.size < SPEAKER_EMBEDDING_SAMPLE_RATE_HZ:
            raise ValueError(
                "primary speaker needs 1–10 seconds of mono 16 kHz PCM16 speech"
            )
        else:
            self.model = load_speaker_embedding_model(SPEAKER_EMBEDDING_REPOSITORY)
            self.reference = self.model.embed(samples)
        if not np.isfinite(self.reference).all():
            raise ValueError("unusable primary speaker reference")
        else:
            pass

    async def similarity(self, samples: np.ndarray) -> float:
        embedding = await asyncio.to_thread(self.model.embed, samples)
        return float(self.reference @ embedding)

    async def classify(self, pcm: bytes) -> Literal["primary", "other", "unknown"]:
        samples = speaker_samples(pcm)
        if samples.size < SPEAKER_EMBEDDING_SAMPLE_RATE_HZ // 2:
            return "unknown"
        else:
            similarity = await self.similarity(samples)
        # note (wenyao): Leave a margin above the cascade diarizer's 0.3 threshold.
        if similarity < 0.3:
            return "other"
        elif similarity < 0.6 or not np.isfinite(similarity):
            return "unknown"
        elif samples.size < 2 * SPEAKER_EMBEDDING_SAMPLE_RATE_HZ:
            return "primary"
        else:
            # note (wenyao): A dominant voice can mask a different speaker in part of a long utterance.
            first, second = np.array_split(samples, 2)
            both_match = (
                await self.similarity(first) >= 0.4
                and await self.similarity(second) >= 0.4
            )
            return "primary" if both_match else "unknown"


@functools.cache
def load_speaker_embedding_model(model_path: str) -> SpeakerEmbeddingModel:
    """The model at a local file or directory, or in a Hugging Face repository; one per process."""
    path = Path(model_path).expanduser()
    if not path.exists() and model_path.count("/") == 1:
        revision = (
            SPEAKER_EMBEDDING_REVISION
            if model_path == SPEAKER_EMBEDDING_REPOSITORY
            else None
        )
        path = Path(
            hf_hub_download(
                model_path,
                SPEAKER_EMBEDDING_FILENAME,
                revision=revision,
            )
        )
    elif path.is_dir():
        path = path / SPEAKER_EMBEDDING_FILENAME
    else:
        pass
    if not path.is_file():
        raise FileNotFoundError(f"speaker embedding model not found at {path}")
    else:
        pass
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SPEAKER_EMBEDDING_SHA256:
        raise ValueError(
            f"speaker embedding checksum mismatch for {path}: expected {SPEAKER_EMBEDDING_SHA256}, got {digest}"
        )
    else:
        pass
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return SpeakerEmbeddingModel(
        onnxruntime.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
    )
