# SPDX-License-Identifier: Apache-2.0
"""Model-specific calibration references for the shared Omni CI stages."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from tests.utils import (
    MetricCheckCollector,
    apply_mos_slack,
    apply_slack,
    apply_wer_slack,
)


@dataclass(frozen=True, kw_only=True)
class OmniCiThresholdPreset:
    speed: dict[int, dict[str, float]]
    accuracy: float | None = None
    wer: float | None = None
    n_above_50: float | None = None
    similarity: float | None = None
    utmos: float | None = None
    calibrated: bool = True

    def require_calibrated(
        self, model: str, stage: str, checks: MetricCheckCollector | None = None
    ) -> None:
        if not self.calibrated and checks is not None:
            checks.assert_all()
        assert self.calibrated, (
            f"{model} {stage} thresholds are uncalibrated; metrics were collected "
            "but this stage cannot qualify until calibration is complete"
        )


@dataclass(frozen=True, kw_only=True)
class OmniCiModelPreset:
    name: Literal["qwen3-omni", "minicpmo", "minicpmo5"]
    model_path: str
    reference_audio_field: Literal["audios", "audio.ref_audio"]
    thresholds: dict[str, OmniCiThresholdPreset]

    @property
    def is_minicpmo(self) -> bool:
        """Whether the preset serves a MiniCPM-o checkpoint."""
        return self.name in ("minicpmo", "minicpmo5")


QWEN3_OMNI_TTS_P95 = {
    16: {
        "throughput_qps": 20.912,
        "output_tok_per_req_s": 20.9,
        "latency_mean_s": 0.704,
        "rtf_mean": 0.2137,
    }
}
QWEN3_OMNI_TTS_WER_BELOW_50_CORPUS_MAX = 0.0302
QWEN3_OMNI_TTS_N_ABOVE_50_MAX = 1
QWEN3_OMNI_TTS_SIMILARITY_MEAN_MIN = 60.0
QWEN3_OMNI_TTS_UTMOS_MEAN_REFERENCE = 4.3867

QWEN3_OMNI_MMMU_P95 = {
    16: {"throughput_qps": 2.122, "output_tok_per_req_s": 96.0, "latency_mean_s": 6.499}
}
QWEN3_OMNI_MMMU_MIN_ACCURACY = 0.52

QWEN3_OMNI_MMMU_TALKER_P95 = {
    16: {
        "throughput_qps": 1.967,
        "output_tok_per_req_s": 27.5,
        "latency_mean_s": 5.203,
        "rtf_mean": 0.1202,
    }
}
QWEN3_OMNI_MMMU_TALKER_MIN_ACCURACY = 0.65
QWEN3_OMNI_MMMU_TALKER_WER_BELOW_50_CORPUS_MAX = 0.1781
QWEN3_OMNI_MMMU_TALKER_N_ABOVE_50_MAX = 4.0

QWEN3_OMNI_MMSU_P95 = {
    16: {
        "throughput_qps": 118.685,
        "output_tok_per_req_s": 15.4,
        "latency_mean_s": 0.134,
    },
    96: {
        "throughput_qps": 139.71,
        "output_tok_per_req_s": 3.0,
        "latency_mean_s": 0.678,
    },
}
QWEN3_OMNI_MMSU_MIN_ACCURACY = 0.7075

QWEN3_OMNI_MMSU_TALKER_P95 = {
    16: {
        "throughput_qps": 2.714,
        "output_tok_per_req_s": 11.7,
        "latency_mean_s": 5.165,
        "rtf_mean": 0.2712,
    }
}
QWEN3_OMNI_MMSU_TALKER_MIN_ACCURACY = 0.625
QWEN3_OMNI_MMSU_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0313
QWEN3_OMNI_MMSU_TALKER_N_ABOVE_50_MAX = 1.0

QWEN3_OMNI_VIDEOMME_P95 = {
    16: {
        "throughput_qps": 1.189,
        "output_tok_per_req_s": 9.5,
        "latency_mean_s": 11.584,
    }
}
QWEN3_OMNI_VIDEOMME_MIN_ACCURACY = 0.6

QWEN3_OMNI_VIDEOMME_TALKER_P95 = {
    16: {
        "throughput_qps": 1.056,
        "output_tok_per_req_s": 4.6,
        "latency_mean_s": 9.763,
        "rtf_mean": 0.8904,
    }
}
QWEN3_OMNI_VIDEOMME_TALKER_MIN_ACCURACY = 0.6
QWEN3_OMNI_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0394
QWEN3_OMNI_VIDEOMME_TALKER_N_ABOVE_50_MAX = 0.0

QWEN3_OMNI_VIDEOAMME_P95 = {
    16: {"throughput_qps": 1.646, "output_tok_per_req_s": 6.1, "latency_mean_s": 8.366}
}
QWEN3_OMNI_VIDEOAMME_MIN_ACCURACY = 0.66

QWEN3_OMNI_VIDEOAMME_TALKER_P95 = {
    16: {
        "throughput_qps": 0.774,
        "output_tok_per_req_s": 4.8,
        "latency_mean_s": 9.68,
        "rtf_mean": 0.7187,
    }
}
QWEN3_OMNI_VIDEOAMME_TALKER_MIN_ACCURACY = 0.5
QWEN3_OMNI_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0107
QWEN3_OMNI_VIDEOAMME_TALKER_N_ABOVE_50_MAX = 0.0

# note (wenyao): Raw references measured on H100 with DP2; slack is applied once below.
MINICPMO_TTS_P95 = {
    16: {
        "throughput_qps": 21.439,
        "output_tok_per_req_s": 24.1,
        "latency_mean_s": 0.649,
        "rtf_mean": 0.1696,
    }
}
MINICPMO_TTS_WER_BELOW_50_CORPUS_MAX = 0.0109
MINICPMO_TTS_N_ABOVE_50_MAX = 3.0
MINICPMO_TTS_SIMILARITY_MEAN_MIN = 43.8408662033081
MINICPMO_TTS_UTMOS_MEAN_REFERENCE = 4.2901

MINICPMO_MMMU_P95 = {
    16: {
        "throughput_qps": 4.608,
        "output_tok_per_req_s": 263.7,
        "latency_mean_s": 2.781,
    }
}
MINICPMO_MMMU_MIN_ACCURACY = 0.6

MINICPMO_MMMU_TALKER_P95 = {
    16: {
        "throughput_qps": 3.046,
        "output_tok_per_req_s": 40.5,
        "latency_mean_s": 3.436,
        "rtf_mean": 0.0878,
    }
}
MINICPMO_MMMU_TALKER_MIN_ACCURACY = 0.6
MINICPMO_MMMU_TALKER_WER_BELOW_50_CORPUS_MAX = 0.2405
MINICPMO_MMMU_TALKER_N_ABOVE_50_MAX = 7.0

MINICPMO_MMSU_P95 = {
    16: {
        "throughput_qps": 76.056,
        "output_tok_per_req_s": 42.6,
        "latency_mean_s": 0.209,
    }
}
MINICPMO_MMSU_MIN_ACCURACY = 0.533

MINICPMO_MMSU_TALKER_P95 = {
    16: {
        "throughput_qps": 7.266,
        "output_tok_per_req_s": 24.3,
        "latency_mean_s": 1.928,
        "rtf_mean": 0.142,
    }
}
MINICPMO_MMSU_TALKER_MIN_ACCURACY = 0.6
MINICPMO_MMSU_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0075
MINICPMO_MMSU_TALKER_N_ABOVE_50_MAX = 0.0

MINICPMO_VIDEOMME_P95 = {
    16: {"throughput_qps": 2.694, "output_tok_per_req_s": 12.8, "latency_mean_s": 5.085}
}
MINICPMO_VIDEOMME_MIN_ACCURACY = 0.7

MINICPMO_VIDEOMME_TALKER_P95 = {
    16: {
        "throughput_qps": 2.189,
        "output_tok_per_req_s": 5.6,
        "latency_mean_s": 5.21,
        "rtf_mean": 0.6889,
    }
}
MINICPMO_VIDEOMME_TALKER_MIN_ACCURACY = 0.6
MINICPMO_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0483
MINICPMO_VIDEOMME_TALKER_N_ABOVE_50_MAX = 0.0

MINICPMO_VIDEOAMME_P95 = {
    16: {"throughput_qps": 2.74, "output_tok_per_req_s": 6.8, "latency_mean_s": 5.005}
}
MINICPMO_VIDEOAMME_MIN_ACCURACY = 0.68

MINICPMO_VIDEOAMME_TALKER_P95 = {
    16: {
        "throughput_qps": 1.731,
        "output_tok_per_req_s": 7.3,
        "latency_mean_s": 4.421,
        "rtf_mean": 0.472,
    }
}
MINICPMO_VIDEOAMME_TALKER_MIN_ACCURACY = 0.7
MINICPMO_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.0274
MINICPMO_VIDEOAMME_TALKER_N_ABOVE_50_MAX = 0.0

# MiniCPM-o 5.5 video runs on two H100s with a 40,960-token context.
MINICPMO5_VIDEOMME_P95 = {
    16: {
        "throughput_qps": 1.022,
        "output_tok_per_req_s": 15.1,
        "latency_mean_s": 14.9,
    }
}
MINICPMO5_VIDEOMME_MIN_ACCURACY = 0.32

MINICPMO5_VIDEOMME_TALKER_P95 = {
    16: {
        "throughput_qps": 0.763,
        "output_tok_per_req_s": 4.7,
        "latency_mean_s": 17.409,
        "rtf_mean": 1.099,
    }
}
MINICPMO5_VIDEOMME_TALKER_MIN_ACCURACY = 0.55
MINICPMO5_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.1957
MINICPMO5_VIDEOMME_TALKER_N_ABOVE_50_MAX = 4.0

MINICPMO5_VIDEOAMME_P95 = {
    16: {
        "throughput_qps": 1.06,
        "output_tok_per_req_s": 9.9,
        "latency_mean_s": 14.524,
    }
}
MINICPMO5_VIDEOAMME_MIN_ACCURACY = 0.6

MINICPMO5_VIDEOAMME_TALKER_P95 = {
    16: {
        "throughput_qps": 0.625,
        "output_tok_per_req_s": 12.0,
        "latency_mean_s": 13.681,
        "rtf_mean": 0.3686,
    }
}
MINICPMO5_VIDEOAMME_TALKER_MIN_ACCURACY = 0.5
MINICPMO5_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX = 0.2387
MINICPMO5_VIDEOAMME_TALKER_N_ABOVE_50_MAX = 4.0

QWEN3_OMNI_SEEDTTS_RTF_MEAN_MAX = 0.9536

OMNI_CI_PRESETS: dict[str, OmniCiModelPreset] = {
    "qwen3-omni": OmniCiModelPreset(
        name="qwen3-omni",
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        reference_audio_field="audios",
        thresholds={
            "tts": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_TTS_P95),
                wer=apply_wer_slack(QWEN3_OMNI_TTS_WER_BELOW_50_CORPUS_MAX),
                n_above_50=QWEN3_OMNI_TTS_N_ABOVE_50_MAX,
                similarity=QWEN3_OMNI_TTS_SIMILARITY_MEAN_MIN,
                utmos=apply_mos_slack(QWEN3_OMNI_TTS_UTMOS_MEAN_REFERENCE),
            ),
            "mmmu": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_MMMU_P95),
                accuracy=QWEN3_OMNI_MMMU_MIN_ACCURACY,
            ),
            "mmmu_talker": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_MMMU_TALKER_P95),
                accuracy=QWEN3_OMNI_MMMU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(QWEN3_OMNI_MMMU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=QWEN3_OMNI_MMMU_TALKER_N_ABOVE_50_MAX,
            ),
            "mmsu": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_MMSU_P95),
                accuracy=QWEN3_OMNI_MMSU_MIN_ACCURACY,
            ),
            "mmsu_talker": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_MMSU_TALKER_P95),
                accuracy=QWEN3_OMNI_MMSU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(QWEN3_OMNI_MMSU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=QWEN3_OMNI_MMSU_TALKER_N_ABOVE_50_MAX,
            ),
            "videomme": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_VIDEOMME_P95),
                accuracy=QWEN3_OMNI_VIDEOMME_MIN_ACCURACY,
            ),
            "videomme_talker": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_VIDEOMME_TALKER_P95),
                accuracy=QWEN3_OMNI_VIDEOMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(QWEN3_OMNI_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=QWEN3_OMNI_VIDEOMME_TALKER_N_ABOVE_50_MAX,
            ),
            "videoamme": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_VIDEOAMME_P95),
                accuracy=QWEN3_OMNI_VIDEOAMME_MIN_ACCURACY,
            ),
            "videoamme_talker": OmniCiThresholdPreset(
                speed=apply_slack(QWEN3_OMNI_VIDEOAMME_TALKER_P95),
                accuracy=QWEN3_OMNI_VIDEOAMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(
                    QWEN3_OMNI_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX
                ),
                n_above_50=QWEN3_OMNI_VIDEOAMME_TALKER_N_ABOVE_50_MAX,
            ),
        },
    ),
    "minicpmo": OmniCiModelPreset(
        name="minicpmo",
        model_path="openbmb/MiniCPM-o-4_5",
        reference_audio_field="audio.ref_audio",
        thresholds={
            "tts": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_TTS_P95),
                wer=apply_wer_slack(MINICPMO_TTS_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_TTS_N_ABOVE_50_MAX,
                similarity=MINICPMO_TTS_SIMILARITY_MEAN_MIN,
                utmos=apply_mos_slack(MINICPMO_TTS_UTMOS_MEAN_REFERENCE),
                calibrated=True,
            ),
            "mmmu": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMMU_P95),
                accuracy=MINICPMO_MMMU_MIN_ACCURACY,
                calibrated=True,
            ),
            "mmmu_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMMU_TALKER_P95),
                accuracy=MINICPMO_MMMU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_MMMU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_MMMU_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
            "mmsu": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMSU_P95),
                accuracy=MINICPMO_MMSU_MIN_ACCURACY,
                calibrated=True,
            ),
            "mmsu_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMSU_TALKER_P95),
                accuracy=MINICPMO_MMSU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_MMSU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_MMSU_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
            "videomme": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_VIDEOMME_P95),
                accuracy=MINICPMO_VIDEOMME_MIN_ACCURACY,
                calibrated=True,
            ),
            "videomme_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_VIDEOMME_TALKER_P95),
                accuracy=MINICPMO_VIDEOMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_VIDEOMME_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
            "videoamme": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_VIDEOAMME_P95),
                accuracy=MINICPMO_VIDEOAMME_MIN_ACCURACY,
                calibrated=True,
            ),
            "videoamme_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_VIDEOAMME_TALKER_P95),
                accuracy=MINICPMO_VIDEOAMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_VIDEOAMME_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
        },
    ),
    # TTS, MMMU and MMSU still use 4.5 placeholders and cannot qualify.
    "minicpmo5": OmniCiModelPreset(
        name="minicpmo5",
        model_path="openbmb/MiniCPM-o-5_5",
        reference_audio_field="audio.ref_audio",
        thresholds={
            "tts": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_TTS_P95),
                wer=apply_wer_slack(MINICPMO_TTS_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_TTS_N_ABOVE_50_MAX,
                similarity=MINICPMO_TTS_SIMILARITY_MEAN_MIN,
                utmos=apply_mos_slack(MINICPMO_TTS_UTMOS_MEAN_REFERENCE),
                calibrated=False,
            ),
            "mmmu": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMMU_P95),
                accuracy=MINICPMO_MMMU_MIN_ACCURACY,
                calibrated=False,
            ),
            "mmmu_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMMU_TALKER_P95),
                accuracy=MINICPMO_MMMU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_MMMU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_MMMU_TALKER_N_ABOVE_50_MAX,
                calibrated=False,
            ),
            "mmsu": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMSU_P95),
                accuracy=MINICPMO_MMSU_MIN_ACCURACY,
                calibrated=False,
            ),
            "mmsu_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO_MMSU_TALKER_P95),
                accuracy=MINICPMO_MMSU_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO_MMSU_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO_MMSU_TALKER_N_ABOVE_50_MAX,
                calibrated=False,
            ),
            "videomme": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO5_VIDEOMME_P95),
                accuracy=MINICPMO5_VIDEOMME_MIN_ACCURACY,
                calibrated=True,
            ),
            "videomme_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO5_VIDEOMME_TALKER_P95),
                accuracy=MINICPMO5_VIDEOMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO5_VIDEOMME_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO5_VIDEOMME_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
            "videoamme": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO5_VIDEOAMME_P95),
                accuracy=MINICPMO5_VIDEOAMME_MIN_ACCURACY,
                calibrated=True,
            ),
            "videoamme_talker": OmniCiThresholdPreset(
                speed=apply_slack(MINICPMO5_VIDEOAMME_TALKER_P95),
                accuracy=MINICPMO5_VIDEOAMME_TALKER_MIN_ACCURACY,
                wer=apply_wer_slack(MINICPMO5_VIDEOAMME_TALKER_WER_BELOW_50_CORPUS_MAX),
                n_above_50=MINICPMO5_VIDEOAMME_TALKER_N_ABOVE_50_MAX,
                calibrated=True,
            ),
        },
    ),
}
OMNI_CI_PRESETS["qwen3-omni"].thresholds["tts"].speed[16]["rtf_mean_max"] = min(
    OMNI_CI_PRESETS["qwen3-omni"].thresholds["tts"].speed[16]["rtf_mean_max"],
    QWEN3_OMNI_SEEDTTS_RTF_MEAN_MAX,
)


def select_omni_ci_preset(
    model_name: str | None = None,
) -> tuple[str, OmniCiModelPreset]:
    selected = model_name or os.environ.get("OMNI_CI_MODEL", "qwen3-omni")
    if selected not in OMNI_CI_PRESETS:
        allowed = ", ".join(sorted(OMNI_CI_PRESETS))
        raise ValueError(
            f"Unsupported OMNI_CI_MODEL={selected!r}; expected one of: {allowed}"
        )
    return selected, OMNI_CI_PRESETS[selected]
