# SPDX-License-Identifier: Apache-2.0
"""Contracts for the Omni CI model presets, labels and shared launch fixture."""

from __future__ import annotations

import importlib
import shlex
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.placement import build_stage_placement_plan
from sglang_omni.config.topology import build_process_topology_plan
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)
from tests.test_model import conftest, omni_router_utils
from tests.test_model.omni_ci_config import OMNI_CI_PRESETS, select_omni_ci_preset
from tests.test_model.rust_router_config import CiRouterTopology

REPO_ROOT = Path(__file__).resolve().parents[2]
MINICPMO5_LABEL = "run-minicpm-o-5.5"


@pytest.fixture(scope="module")
def resolver() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
        yield importlib.import_module("resolve_ci_labels")
        sys.modules.pop("resolve_ci_labels")


def test_minicpmo5_selects_the_5_5_checkpoint() -> None:
    name, preset = select_omni_ci_preset("minicpmo5")

    assert name == "minicpmo5"
    assert preset.name == "minicpmo5"
    assert preset.model_path == "openbmb/MiniCPM-o-5_5"
    assert preset.reference_audio_field == "audio.ref_audio"
    assert preset.is_minicpmo
    assert OMNI_CI_PRESETS["minicpmo"].is_minicpmo
    assert not OMNI_CI_PRESETS["qwen3-omni"].is_minicpmo


@pytest.mark.parametrize("stage", tuple(OMNI_CI_PRESETS["minicpmo5"].thresholds))
def test_minicpmo5_only_video_thresholds_are_calibrated(stage: str) -> None:
    thresholds = OMNI_CI_PRESETS["minicpmo5"].thresholds[stage]
    OMNI_CI_PRESETS["minicpmo"].thresholds[stage].require_calibrated("minicpmo", stage)

    if stage in {"videomme", "videomme_talker", "videoamme", "videoamme_talker"}:
        thresholds.require_calibrated("minicpmo5", stage)
    else:
        with pytest.raises(AssertionError, match="thresholds are uncalibrated"):
            thresholds.require_calibrated("minicpmo5", stage)


def test_run_minicpm_o_5_5_label_selects_the_minicpmo5_preset(
    resolver: ModuleType,
) -> None:
    labels_by_target = resolver.build_labels_by_target()

    assert labels_by_target["minicpmo5"] == frozenset({MINICPMO5_LABEL})
    assert resolver.MODEL_DIRECTORIES_BY_PRESET["minicpmo5"] == ("minicpm_o",)
    plan = resolver.resolve_ci_plan(frozenset({MINICPMO5_LABEL}), seed="1")
    assert plan.enabled_stage_names == frozenset({"omni"})
    assert plan.preset_by_stage_name["omni"] == "minicpmo5"
    assert resolver.select_workflows(frozenset({MINICPMO5_LABEL})) == frozenset(
        {"Omni CI"}
    )
    omni_stage = next(stage for stage in resolver.CI_STAGES if stage.name == "omni")
    assert "minicpmo5" not in omni_stage.random_presets
    for seed in ("1", "2", "3", "4", "5"):
        random_plan = resolver.resolve_ci_plan(frozenset({"run-omni-ci"}), seed=seed)
        assert random_plan.preset_by_stage_name["omni"] in omni_stage.random_presets


def test_minicpmo_labels_are_exclusive_and_a_target_replaces_the_other(
    resolver: ModuleType,
) -> None:
    with pytest.raises(ValueError, match="Keep only one omni model label"):
        resolver.resolve_ci_plan(
            frozenset({"run-minicpm-o-4.5", MINICPMO5_LABEL}), seed="1"
        )

    assert resolver.labels_after_tagging(
        frozenset({"run-minicpm-o-4.5"}),
        frozenset({MINICPMO5_LABEL}),
    ) == frozenset({MINICPMO5_LABEL})
    # The model label covers the Omni stage only; Duplex still needs its own target.
    suggestions = resolver.suggest_stage_targets(
        ["sglang_omni/models/minicpm_o/config.py"],
        frozenset({MINICPMO5_LABEL}),
    )
    assert [
        (suggestion.model_directory, suggestion.targets) for suggestion in suggestions
    ] == [("minicpm_o", ("full-duplex",))]


def dotted_pairs(args: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--text-only":
            index += 1
            continue
        assert token.startswith("--"), token
        pairs.append((token[2:], args[index + 1]))
        index += 2
    return pairs


def merge_worker_config(args: list[str]):
    config_cls = (
        MiniCPMOPipelineConfig
        if "--text-only" in args
        else MiniCPMOSpeechPipelineConfig
    )
    config = ConfigManager(config_cls(model_path="checkpoint")).merge_config(
        dotted_pairs(args)
    )
    placement = build_stage_placement_plan(config)
    build_process_topology_plan(config, placement, stages_cfg=config.stages)
    return config


def capture_launch(
    monkeypatch: pytest.MonkeyPatch, preset_name: str, module_name: str
) -> dict[str, object]:
    launch: dict[str, object] = {}
    sentinel = object()

    @contextmanager
    def fake_launch(**kwargs: object) -> Iterator[object]:
        launch.update(kwargs)
        yield sentinel

    monkeypatch.setattr(omni_router_utils, "launch_managed_router", fake_launch)
    monkeypatch.delenv("SGLANG_OMNI_TEST_MINICPMO_MODEL", raising=False)
    request = SimpleNamespace(
        module=SimpleNamespace(
            __name__=f"tests.test_model.test_qwen3_omni_{module_name}"
        ),
        getfixturevalue=lambda name: sentinel,
    )
    generator = conftest.omni_ci_server.__wrapped__(
        request, object(), OMNI_CI_PRESETS[preset_name]
    )
    assert next(generator) is sentinel
    generator.close()
    return launch


@pytest.mark.parametrize(
    ("preset", "module", "context"),
    [
        ("minicpmo5", "videoamme_ci", 40960),
        ("minicpmo5", "videomme_talker_ci", 40960),
        ("minicpmo", "videoamme_ci", 32768),
        ("minicpmo5", "mmmu_ci", 8192),
    ],
)
def test_minicpmo_context_length(
    monkeypatch: pytest.MonkeyPatch, preset: str, module: str, context: int
) -> None:
    launch = capture_launch(monkeypatch, preset, module)
    args = shlex.split(str(launch["worker_extra_args"]))
    assert dict(dotted_pairs(args))["thinker.factory.max_seq_len"] == str(context)


def test_minicpmo5_fixture_launches_one_tp2_worker_for_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = capture_launch(monkeypatch, "minicpmo5", "mmmu_ci")

    assert launch["num_workers"] == 1
    assert launch["num_gpus_per_worker"] == 2
    assert launch["model_name"] == "minicpmo5"
    assert launch["model_path"] == "openbmb/MiniCPM-o-5_5"
    assert launch["router_topology"] is CiRouterTopology.OMNI_TEXT
    args = shlex.split(str(launch["worker_extra_args"]))
    assert "--text-only" in args
    config = merge_worker_config(args)
    thinker = config.stage_named("thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert thinker.process == "thinker"
    assert thinker.gpu_memory_fraction == 0.85
    assert config.downsample_mode == "4x"
    assert config.stage_named("preprocessing").gpu_memory_fraction == 0.01
    assert config.stage_named("image_encoder").gpu_memory_fraction == 0.03
    assert config.stage_named("audio_encoder").gpu_memory_fraction == 0.01


def test_minicpmo5_fixture_launches_one_tp2_worker_for_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = capture_launch(monkeypatch, "minicpmo5", "tts_ci")

    assert launch["num_workers"] == 1
    assert launch["num_gpus_per_worker"] == 2
    assert launch["router_topology"] is CiRouterTopology.OMNI_AUDIO
    args = shlex.split(str(launch["worker_extra_args"]))
    config = merge_worker_config(args)
    assert isinstance(config, MiniCPMOSpeechPipelineConfig)
    thinker = config.stage_named("thinker")
    assert thinker.tp_size == 2
    assert thinker.gpu == [0, 1]
    assert thinker.process == "thinker"
    assert thinker.engine.mem_fraction_static == 0.55
    assert config.stage_named("talker").gpu == 1
    assert config.stage_named("code2wav").gpu == 1
    assert config.downsample_mode == "4x"


def test_minicpmo_45_fixture_keeps_two_one_gpu_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = capture_launch(monkeypatch, "minicpmo", "mmmu_ci")

    assert launch["num_workers"] == 2
    assert launch["num_gpus_per_worker"] == 1
    assert launch["model_name"] == "minicpmo"
    assert launch["model_path"] == "openbmb/MiniCPM-o-4_5"
    args = shlex.split(str(launch["worker_extra_args"]))
    assert "--thinker.tp_size" not in args
    assert "--thinker.process" not in args
    assert "--downsample_mode" not in args
    config = merge_worker_config(args)
    assert config.stage_named("thinker").tp_size == 1
    assert config.downsample_mode == "16x"


def preceding_condition(lines: list[str], index: int) -> str:
    for line in reversed(lines[:index]):
        if line.strip().startswith("if [["):
            return line
    raise AssertionError("prefetch line has no preceding condition")


def test_omni_ci_prefetches_minicpmo5_without_the_4_5_dspark_draft() -> None:
    lines = (REPO_ROOT / ".github/workflows/omni-ci.yaml").read_text().splitlines()

    minicpmo5_index = next(
        index for index, line in enumerate(lines) if "openbmb/MiniCPM-o-5_5" in line
    )
    assert '"minicpmo5"' in preceding_condition(lines, minicpmo5_index)

    dspark_index = next(
        index
        for index, line in enumerate(lines)
        if "MiniCPM-o-4_5-thinker-DSpark-mm" in line
    )
    dspark_condition = preceding_condition(lines, dspark_index)
    assert '"minicpmo"' in dspark_condition
    assert "minicpmo5" not in dspark_condition
