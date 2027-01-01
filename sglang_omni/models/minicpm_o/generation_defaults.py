# SPDX-License-Identifier: Apache-2.0
"""Sampling defaults declared by a MiniCPM-o checkpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
)

from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
)

GENERATION_CONFIG_FILE = "generation_config.json"

# Checkpoint fields that the duplex sampler schema uses under the same name.
SAMPLING_FIELDS = ("temperature", "top_k", "top_p")

# Assumed values the MiniCPM-o 5.5 checkpoints leave undeclared, pinned to the 4.5 sampler schema by a unit test.
ASSUMED_DUPLEX_SAMPLING = {
    "talker_temperature": 0.8,
    "talker_repetition_penalty": 1.05,
    "force_listen_count": 3,
    "listen_prob_scale": 1.0,
    "max_new_tokens_per_unit": 20,
}


def read_generation_config(model_path: str | Path) -> dict[str, object]:
    """Return the checkpoint generation config, or an empty dict when it has none."""
    path = Path(model_path)
    if path.is_dir():
        config_path = path / GENERATION_CONFIG_FILE
        if not config_path.is_file():
            return {}
        else:
            pass
        return json.loads(config_path.read_text())
    else:
        pass
    try:
        config_path = Path(hf_hub_download(str(model_path), GENERATION_CONFIG_FILE))
    except (
        EntryNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OSError,
        ValueError,
    ):
        return {}
    return json.loads(config_path.read_text())


def sampling_overrides(
    generation_config: Mapping[str, object],
) -> dict[str, object]:
    """Return the sampler values the checkpoint declares, named as the duplex schema."""
    overrides: dict[str, object] = {}
    if "do_sample" in generation_config:
        overrides["greedy"] = not bool(generation_config["do_sample"])
    else:
        pass
    for name in SAMPLING_FIELDS:
        value = generation_config.get(name)
        if value is not None:
            overrides[name] = value
        else:
            pass
    return overrides


def duplex_sampling_defaults(
    config: MiniCPMODuplexPipelineConfig,
) -> dict[str, object]:
    """Return the duplex sampler defaults a session inherits, reading the checkpoint config when enabled."""
    values: dict[str, object] = MiniCPMODuplexSampling().model_dump()
    if config.sampling_from_generation_config:
        values.update(sampling_overrides(read_generation_config(config.model_path)))
    else:
        pass
    values.update(
        {
            name: getattr(config.sampling, name)
            for name in config.sampling.model_fields_set
        }
    )
    return values
