# SPDX-License-Identifier: Apache-2.0
"""Latent normalization shared by the dots.tts codec and flow head."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_latent_statistics(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load latent mean and variance tensors while keeping torch.load weights_only."""
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        numpy_core = (
            np._core
        )  # noqa: leading-underscore  # NumPy 2 moved the pickle helpers here.
    else:
        numpy_core = np.core
    reconstruct = (
        numpy_core.multiarray._reconstruct
    )  # noqa: leading-underscore  # NumPy pickle symbol in latent statistics.
    with torch.serialization.safe_globals(
        [
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
            (reconstruct, "numpy.core.multiarray._reconstruct"),
            (reconstruct, "numpy._core.multiarray._reconstruct"),
        ]
    ):
        statistics = torch.load(path, map_location="cpu", weights_only=True)
    return torch.as_tensor(statistics["mean"]), torch.as_tensor(statistics["var"])


class LatentNormalizer:
    def __init__(self, path: Path) -> None:
        self.mean: torch.Tensor
        self.variance: torch.Tensor
        self.mean, self.variance = load_latent_statistics(path)
        self.statistics_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def statistics(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self.statistics_by_device:
            self.statistics_by_device[device] = (
                self.mean.to(device),
                self.variance.to(device).sqrt(),
            )
        else:
            pass
        return self.statistics_by_device[device]

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, standard_deviation = self.statistics(latents.device)
        return (latents - mean) / standard_deviation

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, standard_deviation = self.statistics(latents.device)
        return latents * standard_deviation + mean
