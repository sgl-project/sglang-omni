# SPDX-License-Identifier: Apache-2.0
"""DMD rollout grid and flow updates in Realization's noise=0, clean=1 clock.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/schedulers/dmd.py and flow.py.
"""

import torch

TRAIN_TIMESTEPS = 1000


def add_noise(
    clean: torch.Tensor, noise: torch.Tensor, t: torch.Tensor | float
) -> torch.Tensor:
    return clean * t + noise * (1 - t)


def to_x0(
    noisy: torch.Tensor, prediction: torch.Tensor, t: torch.Tensor | float
) -> torch.Tensor:
    return noisy + (1 - t) * prediction


def tables(
    *, shift: float = 5.0, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if shift <= 0:
        raise ValueError("DMD flow shift must be positive")
    else:
        pass
    u = torch.linspace(1.0, 0.0, TRAIN_TIMESTEPS + 1, device=device)[:-1]
    sigma = shift * u / (1 + (shift - 1) * u)
    raw = torch.exp(
        -2 * ((sigma * TRAIN_TIMESTEPS - TRAIN_TIMESTEPS / 2) / TRAIN_TIMESTEPS) ** 2
    )
    weight = raw - raw.min()
    return sigma, 1 - sigma, weight / weight.mean()


def rollout_grid(
    nfe: int, *, shift: float = 5.0, device: torch.device | str = "cpu"
) -> torch.Tensor:
    if not 1 <= nfe <= TRAIN_TIMESTEPS:
        raise ValueError("DMD NFE must be in [1, 1000]")
    else:
        pass
    indices = torch.arange(nfe, device=device) * TRAIN_TIMESTEPS // nfe
    return tables(shift=shift, device=device)[1][indices]
