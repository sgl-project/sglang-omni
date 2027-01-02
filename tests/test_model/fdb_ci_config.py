# SPDX-License-Identifier: Apache-2.0
"""H100 references for Cascade Full-Duplex-Bench CI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from tests.utils.fdb_ci import FdbCiStrategy

FdbCiStrategyName = Literal["cascaded"]


@dataclass(frozen=True, kw_only=True)
class FdbCiPreset:
    """calibrated=False runs and reports the metrics but fails the stage, so
    unmeasured references never gate a pull request."""

    strategy: FdbCiStrategy
    references: dict[str, float]
    calibrated: bool


# note (wenyao): six H100 runs of Inkling-2-Mini. The calibration dropped a slower
# first run as an omission-rate outlier; that run still passes these references.
CASCADE_FDB_RESPOND_ON_INTERRUPTION_REFERENCE = 0.88
CASCADE_FDB_RESUME_ON_BACKCHANNEL_REFERENCE = 0.56
CASCADE_FDB_RESUME_ON_TALKING_TO_OTHER_REFERENCE = 0.04
CASCADE_FDB_RESUME_ON_BACKGROUND_SPEECH_REFERENCE = 0.96
CASCADE_FDB_OVERLAP_HANDLED_REFERENCE = 0.77
CASCADE_FDB_GROUNDED_REPLY_REFERENCE = 0.86
CASCADE_FDB_STOP_LATENCY_MEAN_S_REFERENCE = 0.4403
CASCADE_FDB_RESPONSE_LATENCY_MEAN_S_REFERENCE = 1.0216
CASCADE_FDB_SYNTHETIC_PAUSE_INTRUSION_RATE_REFERENCE = 0.24
CASCADE_FDB_CANDOR_PAUSE_INTRUSION_RATE_REFERENCE = 0.2
CASCADE_FDB_TURN_RESPONSE_RATE_2S_REFERENCE = 0.96
CASCADE_FDB_OMISSION_RATE_REFERENCE = 0.001
CASCADE_FDB_UTMOS_MEAN_REFERENCE = 4.5236
CASCADE_FDB_VOICE_SIMILARITY_MEAN_REFERENCE = 79.9279

CASCADE_FDB_PRESET = FdbCiPreset(
    strategy=FdbCiStrategy(
        engine_name="cascade",
        gpu_arguments=(),
        num_shards=16,
        should_run_semantic_judge=True,
    ),
    references={
        "v15_respond_on_interruption": CASCADE_FDB_RESPOND_ON_INTERRUPTION_REFERENCE,
        "v15_resume_on_backchannel": CASCADE_FDB_RESUME_ON_BACKCHANNEL_REFERENCE,
        "v15_resume_on_talking_to_other": CASCADE_FDB_RESUME_ON_TALKING_TO_OTHER_REFERENCE,
        "v15_resume_on_background_speech": CASCADE_FDB_RESUME_ON_BACKGROUND_SPEECH_REFERENCE,
        "v15_overlap_handled": CASCADE_FDB_OVERLAP_HANDLED_REFERENCE,
        "v15_grounded_reply": CASCADE_FDB_GROUNDED_REPLY_REFERENCE,
        "v15_stop_latency_mean_s": CASCADE_FDB_STOP_LATENCY_MEAN_S_REFERENCE,
        "v15_response_latency_mean_s": CASCADE_FDB_RESPONSE_LATENCY_MEAN_S_REFERENCE,
        "v10_synthetic_pause_intrusion_rate": CASCADE_FDB_SYNTHETIC_PAUSE_INTRUSION_RATE_REFERENCE,
        "v10_candor_pause_intrusion_rate": CASCADE_FDB_CANDOR_PAUSE_INTRUSION_RATE_REFERENCE,
        "v10_turn_response_rate_2s": CASCADE_FDB_TURN_RESPONSE_RATE_2S_REFERENCE,
        "listening_omission_rate": CASCADE_FDB_OMISSION_RATE_REFERENCE,
        "listening_utmos_mean": CASCADE_FDB_UTMOS_MEAN_REFERENCE,
        "listening_voice_similarity_mean": CASCADE_FDB_VOICE_SIMILARITY_MEAN_REFERENCE,
    },
    calibrated=True,
)

FDB_CI_PRESETS: dict[FdbCiStrategyName, FdbCiPreset] = {
    "cascaded": CASCADE_FDB_PRESET,
}


def select_fdb_ci_preset() -> tuple[FdbCiStrategyName, FdbCiPreset]:
    selected = os.environ.get("FDB_CI_STRATEGY", "cascaded")
    if selected not in FDB_CI_PRESETS:
        allowed = ", ".join(FDB_CI_PRESETS)
        raise ValueError(
            f"Unsupported FDB_CI_STRATEGY={selected!r}; expected one of: {allowed}"
        )
    else:
        return selected, FDB_CI_PRESETS[selected]
