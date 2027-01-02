# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""Chinese HuBERT features of a speech window and their K-means audio tokens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import HubertModel, Wav2Vec2FeatureExtractor

SAMPLE_RATE_HZ = 16000
HUBERT_FPS = 50
AUDIO_TOKEN_FPS = 10
# Note (Junnan Li): The release's "layer 9" is hidden_states[8], the output of the eighth transformer layer.
BODY_HIDDEN_STATE = 8


@dataclass(frozen=True, kw_only=True)
class SpeechFeatures:
    # Note (Junnan Li): [frames at 10 fps, 768] for the planner and the infill, [frames at 50 fps, 768] for the face.
    body_features: torch.Tensor
    audio_tokens: torch.Tensor
    face_features: torch.Tensor


class SpeechEncoder:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.device = device
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            checkpoint / "chinese-hubert-base"
        )
        self.hubert = (
            HubertModel.from_pretrained(checkpoint / "chinese-hubert-base")
            .to(device)
            .eval()
        )
        centers = joblib.load(
            checkpoint / "hubert_kmeans" / "model.mdl"
        ).cluster_centers_
        self.cluster_centers = torch.from_numpy(
            np.ascontiguousarray(centers.T, dtype=np.float32)
        ).to(device)
        self.cluster_center_norms = self.cluster_centers.pow(2).sum(0, keepdim=True)

    @torch.inference_mode()
    def encode(self, speech: np.ndarray) -> SpeechFeatures:
        input_values = self.feature_extractor(
            speech, return_tensors="pt", sampling_rate=SAMPLE_RATE_HZ
        ).input_values.to(self.device)
        # Note (Junnan Li): The body reads the eighth layer and the face the last one; one pass gives both, where the release runs HuBERT twice.
        outputs = self.hubert(input_values, output_hidden_states=True)
        body_hidden_states = outputs.hidden_states[BODY_HIDDEN_STATE][0].float()
        frames_at_token_rate = max(
            1, round(body_hidden_states.shape[0] * AUDIO_TOKEN_FPS / HUBERT_FPS)
        )
        body_features = F.interpolate(
            body_hidden_states.T[None],
            size=frames_at_token_rate,
            mode="linear",
            align_corners=False,
        )[0].T
        distances = (
            body_features.pow(2).sum(1, keepdim=True)
            - 2 * body_features @ self.cluster_centers
            + self.cluster_center_norms
        )
        return SpeechFeatures(
            body_features=body_features,
            audio_tokens=distances.argmin(dim=1),
            face_features=outputs.last_hidden_state,
        )


__all__ = ["SAMPLE_RATE_HZ", "SpeechEncoder", "SpeechFeatures"]
