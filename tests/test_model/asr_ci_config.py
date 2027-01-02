# SPDX-License-Identifier: Apache-2.0
"""Model presets and thresholds for the SeedTTS ASR CI job.

Mirrors tests/test_model/tts_ci_config.py: each preset bundles the model
path and calibrated gate thresholds for one ASR model, and CI selects one
preset per run through the ASR_CI_MODEL environment variable (or the
--asr-ci-model pytest option). tests/test_model/test_asr_ci_seedtts.py is
model-agnostic and reads everything model-specific from the selected preset.

Threshold constants live here (not in the test file) so that the
calibrate-h100-ci skill can read and rewrite them; the skill locates this
file through the threshold_file key in
skills/calibrate-h100-ci/calibration/models/asr/config.yaml in the private
sglang-omni-calibration repository and claims each preset's constants by
name prefix (e.g. ^FUN_ASR_).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from benchmarks.tasks.asr import (
    FUN_ASR_MODEL_PATH,
    OMNI_WHISPER_MODEL_PATH,
    QWEN3_ASR_MODEL_PATH,
)
from tests.utils import apply_wer_slack


@dataclass(frozen=True)
class AsrCiThresholdPreset:
    """CI gate values with slack already applied."""

    en_corpus_wer_max: float
    en_sample_wer_max: float
    zh_corpus_wer_max: float
    zh_sample_wer_max: float
    throughput_min: float
    latency_mean_max_s: float
    latency_p95_max_s: float
    rtf_mean_max: float
    rtf_p95_max: float


@dataclass(frozen=True)
class AsrCiPreset:
    model_path: str
    display_name: str
    thresholds: AsrCiThresholdPreset
    # note (Jeffro): False means threshold assertions are skipped while a
    # newly onboarded model awaits calibration;
    gate_thresholds: bool = True
    revision: str | None = None

    def resolved_model_path(self) -> str:
        """The weights path to serve: a pinned local snapshot, or the repo id."""
        if self.revision is None:
            return self.model_path
        from huggingface_hub import snapshot_download

        try:
            return snapshot_download(
                self.model_path, revision=self.revision, local_files_only=True
            )
        except Exception as exc:
            raise RuntimeError(
                f"pinned snapshot {self.model_path}@{self.revision[:12]} is "
                "not in the local HF cache; run "
                ".github/scripts/ensure_hf_models.sh, or: "
                f"hf download {self.model_path} --revision {self.revision}"
            ) from exc


# Slack factors applied to worst-of-N reference values to derive CI gates.
# Higher-is-better metrics: threshold = reference * THRESHOLD_SLACK_HIGHER.
# Lower-is-better metrics: threshold = reference * THRESHOLD_SLACK_LOWER.
THRESHOLD_SLACK_HIGHER = 0.9
THRESHOLD_SLACK_LOWER = 1.1


# note (Ruilin Gao): Worst of six H100 DP2 SeedTTS runs at the default max_running_requests=64 with default DFlash (0.5 ms hold), Rust router, c96 and 192 warmup requests on 2026-11-21.
ARK_ASR_EN_CORPUS_WER_MAX = 0.0116
ARK_ASR_EN_SAMPLE_WER_MAX = 0.2858
ARK_ASR_ZH_CORPUS_WER_MAX = 0.0087
ARK_ASR_ZH_SAMPLE_WER_MAX = 0.25
ARK_ASR_THROUGHPUT_MIN = 289.279
ARK_ASR_LATENCY_MEAN_MAX_S = 0.321
ARK_ASR_LATENCY_P95_MAX_S = 0.5684548024553804
ARK_ASR_RTF_MEAN_MAX = 0.0694009206200377
ARK_ASR_RTF_P95_MAX = 0.1245

ARK_ASR_EN_CORPUS_WER_THRESHOLD = apply_wer_slack(
    ARK_ASR_EN_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
ARK_ASR_EN_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    ARK_ASR_EN_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
ARK_ASR_ZH_CORPUS_WER_THRESHOLD = apply_wer_slack(
    ARK_ASR_ZH_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
ARK_ASR_ZH_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    ARK_ASR_ZH_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
ARK_ASR_THROUGHPUT_THRESHOLD = round(ARK_ASR_THROUGHPUT_MIN * THRESHOLD_SLACK_HIGHER, 3)
ARK_ASR_LATENCY_MEAN_THRESHOLD_S = round(
    ARK_ASR_LATENCY_MEAN_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
ARK_ASR_LATENCY_P95_THRESHOLD_S = round(
    ARK_ASR_LATENCY_P95_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
ARK_ASR_RTF_MEAN_THRESHOLD = round(ARK_ASR_RTF_MEAN_MAX * THRESHOLD_SLACK_LOWER, 4)
ARK_ASR_RTF_P95_THRESHOLD = round(ARK_ASR_RTF_P95_MAX * THRESHOLD_SLACK_LOWER, 4)


FUN_ASR_EN_CORPUS_WER_MAX = 0.0174
FUN_ASR_EN_SAMPLE_WER_MAX = 0.2858
FUN_ASR_ZH_CORPUS_WER_MAX = 0.0138
FUN_ASR_ZH_SAMPLE_WER_MAX = 0.8334
FUN_ASR_THROUGHPUT_MIN = 182.3878067355986
FUN_ASR_LATENCY_MEAN_MAX_S = 0.505
FUN_ASR_LATENCY_P95_MAX_S = 1.1712084520957426
FUN_ASR_RTF_MEAN_MAX = 0.1101
FUN_ASR_RTF_P95_MAX = 0.273

FUN_ASR_EN_CORPUS_WER_THRESHOLD = apply_wer_slack(
    FUN_ASR_EN_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
FUN_ASR_EN_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    FUN_ASR_EN_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
FUN_ASR_ZH_CORPUS_WER_THRESHOLD = apply_wer_slack(
    FUN_ASR_ZH_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
FUN_ASR_ZH_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    FUN_ASR_ZH_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
FUN_ASR_THROUGHPUT_THRESHOLD = round(FUN_ASR_THROUGHPUT_MIN * THRESHOLD_SLACK_HIGHER, 3)
FUN_ASR_LATENCY_MEAN_THRESHOLD_S = round(
    FUN_ASR_LATENCY_MEAN_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
FUN_ASR_LATENCY_P95_THRESHOLD_S = round(
    FUN_ASR_LATENCY_P95_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
FUN_ASR_RTF_MEAN_THRESHOLD = round(FUN_ASR_RTF_MEAN_MAX * THRESHOLD_SLACK_LOWER, 4)
FUN_ASR_RTF_P95_THRESHOLD = round(FUN_ASR_RTF_P95_MAX * THRESHOLD_SLACK_LOWER, 4)

QWEN3_ASR_EN_CORPUS_WER_MAX = 0.0123
QWEN3_ASR_EN_SAMPLE_WER_MAX = 0.1819
QWEN3_ASR_ZH_CORPUS_WER_MAX = 0.0062
QWEN3_ASR_ZH_SAMPLE_WER_MAX = 0.2106
QWEN3_ASR_THROUGHPUT_MIN = 427.658959870945
QWEN3_ASR_LATENCY_MEAN_MAX_S = 0.219
QWEN3_ASR_LATENCY_P95_MAX_S = 0.31332592755788935
QWEN3_ASR_RTF_MEAN_MAX = 0.0477
QWEN3_ASR_RTF_P95_MAX = 0.0721

QWEN3_ASR_EN_CORPUS_WER_THRESHOLD = apply_wer_slack(
    QWEN3_ASR_EN_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
QWEN3_ASR_EN_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    QWEN3_ASR_EN_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
QWEN3_ASR_ZH_CORPUS_WER_THRESHOLD = apply_wer_slack(
    QWEN3_ASR_ZH_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
QWEN3_ASR_ZH_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    QWEN3_ASR_ZH_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
QWEN3_ASR_THROUGHPUT_THRESHOLD = round(
    QWEN3_ASR_THROUGHPUT_MIN * THRESHOLD_SLACK_HIGHER, 3
)
QWEN3_ASR_LATENCY_MEAN_THRESHOLD_S = round(
    QWEN3_ASR_LATENCY_MEAN_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
QWEN3_ASR_LATENCY_P95_THRESHOLD_S = round(
    QWEN3_ASR_LATENCY_P95_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
QWEN3_ASR_RTF_MEAN_THRESHOLD = round(QWEN3_ASR_RTF_MEAN_MAX * THRESHOLD_SLACK_LOWER, 4)
QWEN3_ASR_RTF_P95_THRESHOLD = round(QWEN3_ASR_RTF_P95_MAX * THRESHOLD_SLACK_LOWER, 4)


WHISPER_ASR_EN_CORPUS_WER_MAX = 0.0138
WHISPER_ASR_EN_SAMPLE_WER_MAX = 0.2858
WHISPER_ASR_ZH_CORPUS_WER_MAX = 0.0664
WHISPER_ASR_ZH_SAMPLE_WER_MAX = 0.75
WHISPER_ASR_THROUGHPUT_MIN = 181.25471186810094
WHISPER_ASR_LATENCY_MEAN_MAX_S = 0.519
WHISPER_ASR_LATENCY_P95_MAX_S = 0.8202299702330489
WHISPER_ASR_RTF_MEAN_MAX = 0.1123
WHISPER_ASR_RTF_P95_MAX = 0.1802

WHISPER_ASR_EN_CORPUS_WER_THRESHOLD = apply_wer_slack(
    WHISPER_ASR_EN_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
WHISPER_ASR_EN_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    WHISPER_ASR_EN_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
WHISPER_ASR_ZH_CORPUS_WER_THRESHOLD = apply_wer_slack(
    WHISPER_ASR_ZH_CORPUS_WER_MAX, THRESHOLD_SLACK_LOWER
)
WHISPER_ASR_ZH_SAMPLE_WER_THRESHOLD = apply_wer_slack(
    WHISPER_ASR_ZH_SAMPLE_WER_MAX, THRESHOLD_SLACK_LOWER
)
WHISPER_ASR_THROUGHPUT_THRESHOLD = round(
    WHISPER_ASR_THROUGHPUT_MIN * THRESHOLD_SLACK_HIGHER, 3
)
WHISPER_ASR_LATENCY_MEAN_THRESHOLD_S = round(
    WHISPER_ASR_LATENCY_MEAN_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
WHISPER_ASR_LATENCY_P95_THRESHOLD_S = round(
    WHISPER_ASR_LATENCY_P95_MAX_S * THRESHOLD_SLACK_LOWER, 3
)
WHISPER_ASR_RTF_MEAN_THRESHOLD = round(
    WHISPER_ASR_RTF_MEAN_MAX * THRESHOLD_SLACK_LOWER, 4
)
WHISPER_ASR_RTF_P95_THRESHOLD = round(
    WHISPER_ASR_RTF_P95_MAX * THRESHOLD_SLACK_LOWER, 4
)


ASR_CI_PRESETS: dict[str, AsrCiPreset] = {
    "ark": AsrCiPreset(
        model_path="AutoArk-AI/ARK-ASR-3B",
        revision="1e28271b79edc97635783bea65abc89195a09ed3",
        display_name="ARK-ASR-3B",
        thresholds=AsrCiThresholdPreset(
            en_corpus_wer_max=ARK_ASR_EN_CORPUS_WER_THRESHOLD,
            en_sample_wer_max=ARK_ASR_EN_SAMPLE_WER_THRESHOLD,
            zh_corpus_wer_max=ARK_ASR_ZH_CORPUS_WER_THRESHOLD,
            zh_sample_wer_max=ARK_ASR_ZH_SAMPLE_WER_THRESHOLD,
            throughput_min=ARK_ASR_THROUGHPUT_THRESHOLD,
            latency_mean_max_s=ARK_ASR_LATENCY_MEAN_THRESHOLD_S,
            latency_p95_max_s=ARK_ASR_LATENCY_P95_THRESHOLD_S,
            rtf_mean_max=ARK_ASR_RTF_MEAN_THRESHOLD,
            rtf_p95_max=ARK_ASR_RTF_P95_THRESHOLD,
        ),
    ),
    "fun": AsrCiPreset(
        model_path=FUN_ASR_MODEL_PATH,
        display_name="Fun-ASR",
        thresholds=AsrCiThresholdPreset(
            en_corpus_wer_max=FUN_ASR_EN_CORPUS_WER_THRESHOLD,
            en_sample_wer_max=FUN_ASR_EN_SAMPLE_WER_THRESHOLD,
            zh_corpus_wer_max=FUN_ASR_ZH_CORPUS_WER_THRESHOLD,
            zh_sample_wer_max=FUN_ASR_ZH_SAMPLE_WER_THRESHOLD,
            throughput_min=FUN_ASR_THROUGHPUT_THRESHOLD,
            latency_mean_max_s=FUN_ASR_LATENCY_MEAN_THRESHOLD_S,
            latency_p95_max_s=FUN_ASR_LATENCY_P95_THRESHOLD_S,
            rtf_mean_max=FUN_ASR_RTF_MEAN_THRESHOLD,
            rtf_p95_max=FUN_ASR_RTF_P95_THRESHOLD,
        ),
    ),
    "qwen3": AsrCiPreset(
        model_path=QWEN3_ASR_MODEL_PATH,
        display_name="Qwen3-ASR",
        thresholds=AsrCiThresholdPreset(
            en_corpus_wer_max=QWEN3_ASR_EN_CORPUS_WER_THRESHOLD,
            en_sample_wer_max=QWEN3_ASR_EN_SAMPLE_WER_THRESHOLD,
            zh_corpus_wer_max=QWEN3_ASR_ZH_CORPUS_WER_THRESHOLD,
            zh_sample_wer_max=QWEN3_ASR_ZH_SAMPLE_WER_THRESHOLD,
            throughput_min=QWEN3_ASR_THROUGHPUT_THRESHOLD,
            latency_mean_max_s=QWEN3_ASR_LATENCY_MEAN_THRESHOLD_S,
            latency_p95_max_s=QWEN3_ASR_LATENCY_P95_THRESHOLD_S,
            rtf_mean_max=QWEN3_ASR_RTF_MEAN_THRESHOLD,
            rtf_p95_max=QWEN3_ASR_RTF_P95_THRESHOLD,
        ),
    ),
    "whisper": AsrCiPreset(
        model_path=OMNI_WHISPER_MODEL_PATH,
        display_name="Whisper-large-v3",
        thresholds=AsrCiThresholdPreset(
            en_corpus_wer_max=WHISPER_ASR_EN_CORPUS_WER_THRESHOLD,
            en_sample_wer_max=WHISPER_ASR_EN_SAMPLE_WER_THRESHOLD,
            zh_corpus_wer_max=WHISPER_ASR_ZH_CORPUS_WER_THRESHOLD,
            zh_sample_wer_max=WHISPER_ASR_ZH_SAMPLE_WER_THRESHOLD,
            throughput_min=WHISPER_ASR_THROUGHPUT_THRESHOLD,
            latency_mean_max_s=WHISPER_ASR_LATENCY_MEAN_THRESHOLD_S,
            latency_p95_max_s=WHISPER_ASR_LATENCY_P95_THRESHOLD_S,
            rtf_mean_max=WHISPER_ASR_RTF_MEAN_THRESHOLD,
            rtf_p95_max=WHISPER_ASR_RTF_P95_THRESHOLD,
        ),
    ),
}


def select_asr_ci_preset(model_name: str | None = None) -> tuple[str, AsrCiPreset]:
    selected = model_name or os.environ.get("ASR_CI_MODEL", "fun")
    preset = ASR_CI_PRESETS.get(selected)
    if preset is None:
        allowed = ", ".join(sorted(ASR_CI_PRESETS))
        raise ValueError(
            f"Unsupported ASR_CI_MODEL={selected!r}; expected one of: {allowed}"
        )
    return selected, preset
