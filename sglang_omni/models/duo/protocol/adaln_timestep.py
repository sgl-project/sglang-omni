# SPDX-License-Identifier: Apache-2.0
"""H50 AdaLN timestep clocks, independent of RoPE, noising and checkpoint tensors.

Ported from the Duo release (inclusionAI/Duo) torchtitan/models/duo_realization/modules/adaln_timestep.py.
"""

import torch

from sglang_omni.models.duo.protocol.sequence import RealizationSequence

ADALN_TIMESTEP_MODES = ("old", "new")


def validate_adaln_timestep(value: str) -> str:
    if value not in ADALN_TIMESTEP_MODES:
        raise ValueError(
            f"Unknown H50 AdaLN timestep mode {value!r}; choose {ADALN_TIMESTEP_MODES}"
        )
    else:
        pass
    return value


def build_adaln_timestep_indices(
    sequence: RealizationSequence,
    times: torch.Tensor,
    *,
    mode: str,
    adaln_timestep: str,
) -> torch.Tensor:
    """Causal inference binds every row, including H50 rows, to its own time slot."""
    validate_adaln_timestep(adaln_timestep)
    if adaln_timestep == "old" or mode == "causal":
        return sequence.time_ids
    else:
        raise ValueError(
            f"H50 AdaLN timestep {adaln_timestep!r} in {mode!r} attention is not part "
            "of causal Realization inference"
        )
