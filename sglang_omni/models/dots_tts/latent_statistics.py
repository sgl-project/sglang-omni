# SPDX-License-Identifier: Apache-2.0
"""Latent normalization shared by the dots.tts codec and flow head."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_latent_statistics(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load latent mean and variance tensors while keeping torch.load weights_only."""
    numpy_core = getattr(
        np, "_core", None
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    if numpy_core is None:
        numpy_core = np.core
    else:
        pass
    reconstruct = (
        numpy_core.multiarray._reconstruct
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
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
        self.mean, self.variance = load_latent_statistics(path)
        self.device_stats: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def statistics(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self.device_stats:
            self.device_stats[device] = (
                self.mean.to(device),
                self.variance.to(device).sqrt(),
            )
        else:
            pass
        return self.device_stats[device]

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, std = self.statistics(latents.device)
        return (latents - mean) / std

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, std = self.statistics(latents.device)
        return latents * std + mean
