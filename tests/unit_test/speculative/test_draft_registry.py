# SPDX-License-Identifier: Apache-2.0
"""Every draft the docs, example configs and model defaults serve is pinned in the registry."""

from __future__ import annotations

import importlib
import re
import shlex
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import pytest
import yaml
from typer.testing import CliRunner

from sglang_omni.cli import app, serve
from sglang_omni.cli.config import config_app
from sglang_omni.cli.serve import apply_default_draft_engine_overrides
from sglang_omni.config.manager import ConfigManager, normalize_flag_key
from sglang_omni.config.schema import EngineArgs
from sglang_omni.models.minicpm_o.config import MiniCPMOPipelineConfig
from sglang_omni.models.nemotron_transcribe.config import (
    NemotronTranscribePipelineConfig,
)
from sglang_omni.models.qwen3_asr.config import Qwen3ASRPipelineConfig
from sglang_omni.models.registry import resolve_variant
from sglang_omni.platforms import current_platform
from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY, PinnedDraft
from sglang_omni.utils.gpu_memory import GpuDeviceInfo

REPO_ROOT = Path(__file__).resolve().parents[3]
BASH_BLOCK = re.compile(r"```(?:bash|sh|shell)\n(.*?)```", re.DOTALL)
ENGINE_DRAFT_FLAG = re.compile(r"--([\w-]+)\.engine\.(speculative_\w+|revision)")


@dataclass(frozen=True, kw_only=True)
class ServedDraft:
    source: str
    model_path: str | None
    stage: str
    engine_keys: dict[str, str]


def registered_keys(draft: PinnedDraft) -> dict[str, str]:
    return {key: str(value) for key, value in draft.engine_overrides().items()}


def engine_draft_keys(engine: EngineArgs | None) -> dict[str, str]:
    if engine is None:
        return {}
    else:
        overrides = engine.overrides()
        # Compare draft identity independently of device-specific attention backends.
        return {
            key: str(value)
            for key, value in overrides.items()
            if (
                key.startswith("speculative_")
                and key != "speculative_draft_attention_backend"
            )
            or (key == "revision" and overrides.get("speculative_algorithm"))
        }


def drafts_in_docs() -> tuple[list[ServedDraft], list[str]]:
    served = []
    unreadable_flags = []
    for doc_path in sorted((REPO_ROOT / "docs").rglob("*.md")):
        for block in BASH_BLOCK.findall(doc_path.read_text(encoding="utf-8")):
            for command in block.replace("\\\n", " ").splitlines():
                if ".engine.speculative_" in command:
                    tokens = [
                        part
                        for token in shlex.split(command, comments=True)
                        for part in token.split("=", 1)
                    ]
                    keys_by_stage: dict[str, dict[str, str]] = {}
                    for flag, value in zip(tokens, tokens[1:]):
                        match = ENGINE_DRAFT_FLAG.fullmatch(flag)
                        if match is not None:
                            stage = normalize_flag_key(match[1])
                            keys_by_stage.setdefault(stage, {})[match[2]] = value
                        elif flag.startswith("--") and ".engine.speculative_" in flag:
                            unreadable_flags.append(
                                f"{doc_path.relative_to(REPO_ROOT)}: {flag}"
                            )
                        else:
                            pass
                    model_path = dict(zip(tokens, tokens[1:])).get("--model-path")
                    served.extend(
                        ServedDraft(
                            source=str(doc_path.relative_to(REPO_ROOT)),
                            model_path=model_path,
                            stage=stage,
                            engine_keys=engine_draft_keys(EngineArgs(**flag_keys)),
                        )
                        for stage, flag_keys in keys_by_stage.items()
                    )
                else:
                    pass
    return served, unreadable_flags


def drafts_in_example_configs() -> list[ServedDraft]:
    served = []
    for config_path in sorted((REPO_ROOT / "examples").rglob("*.yaml")):
        if "speculative_" in config_path.read_text(encoding="utf-8"):
            config = ConfigManager.from_file(str(config_path)).config
            for stage in config.stages:
                engine_keys = engine_draft_keys(stage.engine)
                if engine_keys:
                    served.append(
                        ServedDraft(
                            source=str(config_path.relative_to(REPO_ROOT)),
                            model_path=config.model_path,
                            stage=stage.name,
                            engine_keys=engine_keys,
                        )
                    )
                else:
                    pass
        else:
            pass
    return served


DOC_DRAFTS, UNREADABLE_DOC_DRAFT_FLAGS = drafts_in_docs()
SERVED_DRAFTS = DOC_DRAFTS + drafts_in_example_configs()


def served_draft_identity(
    served: ServedDraft,
) -> tuple[str | None, str, str | None, str | None]:
    """The model, stage, algorithm and draft repo a served draft names; a bundled draft's repo is its model."""
    return (
        served.model_path,
        served.stage,
        served.engine_keys.get("speculative_algorithm"),
        served.engine_keys.get("speculative_draft_model_path", served.model_path),
    )


def registry_draft_identity(draft: PinnedDraft) -> tuple[str, str, str, str]:
    return (draft.model_path, draft.stage, draft.algorithm, draft.draft_model_path)


def test_registry_pins_each_draft_and_turns_on_at_most_one_per_stage() -> None:
    for draft in DRAFT_REGISTRY:
        assert re.fullmatch(r"[0-9a-f]{40}", draft.draft_model_revision), draft
        assert all(key.startswith("speculative_") for key in draft.engine_settings)
    # EngineArgs.overrides looks the revision up by draft path, so targets that share a draft share its revision.
    pinned_revisions = {
        (draft.draft_model_path, draft.draft_model_revision) for draft in DRAFT_REGISTRY
    }
    draft_repos = Counter(draft_path for draft_path, _ in pinned_revisions)
    assert all(count == 1 for count in draft_repos.values()), draft_repos
    targets = Counter(
        (draft.model_path, draft.stage, draft.draft_model_path)
        for draft in DRAFT_REGISTRY
    )
    assert all(count == 1 for count in targets.values()), targets
    default_on = Counter(
        (draft.model_path, draft.stage)
        for draft in DRAFT_REGISTRY
        if draft.is_default_on
    )
    assert all(count == 1 for count in default_on.values()), default_on
    default_on_xpu = Counter(
        (draft.model_path, draft.stage)
        for draft in DRAFT_REGISTRY
        if draft.is_default_on_xpu
    )
    assert all(count == 1 for count in default_on_xpu.values()), default_on_xpu


def test_only_a_licensed_draft_is_on_by_default() -> None:
    for draft in DRAFT_REGISTRY:
        assert draft.license is not None or not (
            draft.is_default_on or draft.is_default_on_xpu
        ), draft


def test_minicpm_o_5_5_dspark_draft_is_pinned_and_off_by_default() -> None:
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "openbmb/MiniCPM-o-5_5" and draft.algorithm == "DSPARK"
    ]
    assert draft.stage == "thinker"
    assert draft.draft_model_path == "openbmb/MiniCPM-o-5_5-VL-only-DSpark"
    assert draft.draft_model_revision == "efff87e91521f08351929323db606f89cfd15f85"
    assert draft.license == "apache-2.0"
    assert not draft.is_default_on
    assert not draft.is_default_on_xpu


def test_minicpm_o_5_5_serves_no_draft_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    launched = apply_default_draft_engine_overrides(
        MiniCPMOPipelineConfig(model_path="openbmb/MiniCPM-o-5_5")
    )
    assert engine_draft_keys(launched.stage_named("thinker").engine) == {}


def test_every_draft_flag_in_the_docs_names_one_stage_engine_key() -> None:
    assert UNREADABLE_DOC_DRAFT_FLAGS == []


def test_engine_fills_a_pinned_draft_revision_only_when_the_key_is_absent() -> None:
    draft = DRAFT_REGISTRY[0]
    pinned = EngineArgs(speculative_draft_model_path=draft.draft_model_path)
    explicit = EngineArgs(
        speculative_draft_model_path=draft.draft_model_path,
        speculative_draft_model_revision="main",
    )
    default_branch = EngineArgs(
        speculative_draft_model_path=draft.draft_model_path,
        speculative_draft_model_revision=None,
    )
    unpinned = EngineArgs(speculative_draft_model_path="example/unpinned-draft")
    assert (
        pinned.overrides()["speculative_draft_model_revision"]
        == draft.draft_model_revision
    )
    assert explicit.overrides()["speculative_draft_model_revision"] == "main"
    assert default_branch.overrides()["speculative_draft_model_revision"] is None
    assert "speculative_draft_model_revision" not in unpinned.overrides()


def test_naming_only_a_pinned_draft_serves_it_with_its_registry_settings() -> None:
    draft = next(
        draft
        for draft in DRAFT_REGISTRY
        if draft.engine_settings and draft.draft_model_path != draft.model_path
    )
    path_only = {"speculative_draft_model_path": draft.draft_model_path}
    assert EngineArgs(**path_only).overrides() == draft.engine_overrides()

    # Draft settings depend on each other, so setting one leaves out the pinned ones.
    changed = EngineArgs(**path_only, speculative_num_steps=2).overrides()
    assert changed == {
        **path_only,
        "speculative_algorithm": draft.algorithm,
        "speculative_draft_model_revision": draft.draft_model_revision,
        "speculative_num_steps": 2,
    }

    # An explicit algorithm keeps the block's own settings; only the revision is filled.
    explicit = EngineArgs(**path_only, speculative_algorithm=draft.algorithm)
    assert not draft.engine_settings.keys() & explicit.overrides().keys()
    assert EngineArgs(**path_only, disable_speculative_decoding=True).overrides() == {}


def test_a_config_naming_only_speechspecs_cosyvoice3_draft_keeps_its_revision(
    tmp_path: Path,
) -> None:
    """A Fun-CosyVoice3 config written before the Apache-2.0 draft names SpeechSpec's draft by path alone."""
    config_path = tmp_path / "fun_cosyvoice3_dspark.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "FunCosyVoice3PipelineConfig",
                "model_path": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
                "stages": {
                    "tts_engine": {
                        "engine": {
                            "speculative_algorithm": "DSPARK",
                            "speculative_draft_model_path": "yuekai/cosyvoice3_llm_dspark",
                        }
                    }
                },
            }
        )
    )
    config = ConfigManager.from_file(str(config_path)).config
    overrides = config.stage_named("tts_engine").engine.overrides()
    assert (
        overrides["speculative_draft_model_revision"]
        == "0b1b28dbb751bac3b74eea5dcc11e0570c91563b"
    )


@pytest.mark.parametrize("revision", [None, "another-revision"])
def test_bundled_draft_does_not_override_the_target_revision(
    revision: str | None,
) -> None:
    """An explicit bundled draft path must not pin a different checkpoint revision."""
    draft = next(
        draft for draft in DRAFT_REGISTRY if draft.model_path == draft.draft_model_path
    )
    overrides = EngineArgs(
        speculative_algorithm=draft.algorithm,
        speculative_draft_model_path=draft.model_path,
        revision=revision,
    ).overrides()
    assert overrides.get("revision") == revision
    assert "speculative_draft_model_revision" not in overrides


def test_disabling_a_bundled_draft_preserves_the_target_revision() -> None:
    draft = next(
        draft for draft in DRAFT_REGISTRY if draft.model_path == draft.draft_model_path
    )
    engine = EngineArgs(**draft.engine_overrides(), disable_speculative_decoding=True)
    assert engine.overrides() == {"revision": draft.draft_model_revision}


@pytest.mark.parametrize(
    "served",
    SERVED_DRAFTS,
    ids=lambda served: ":".join(
        str(part) for part in (served.source, *served_draft_identity(served)[1:])
    ),
)
def test_served_draft_gives_its_registry_entry_keys(served: ServedDraft) -> None:
    registered = {registry_draft_identity(draft): draft for draft in DRAFT_REGISTRY}
    draft = registered.get(served_draft_identity(served))
    assert draft is not None, (
        f"{served.source} serves a draft for {served.model_path} {served.stage} that "
        "sglang_omni/speculative/draft_registry.py does not pin"
    )
    assert served.engine_keys == registered_keys(draft)


def test_every_draft_off_by_default_is_served_in_a_doc_or_example_config() -> None:
    served_drafts = {served_draft_identity(served) for served in SERVED_DRAFTS}
    assert {
        registry_draft_identity(draft)
        for draft in DRAFT_REGISTRY
        if not draft.is_default_on
    } <= served_drafts


@pytest.mark.parametrize("platform", ["cuda", "xpu", "cpu"])
def test_each_model_launches_exactly_its_default_on_drafts_for_the_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """Check CUDA and XPU draft defaults without fetching checkpoint metadata."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_platform, "is_xpu", lambda: platform == "xpu")
    monkeypatch.setattr(
        serve,
        "get_gpu_device_info",
        lambda gpu_id: GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name="NVIDIA H200",
            total_memory_bytes=150_754_820_096,
        ),
    )
    registry_paths = sorted({draft.model_path for draft in DRAFT_REGISTRY})
    # note (Haoling Pu): a near-miss path stands for a local or sibling checkpoint without a matching registry entry.
    model_paths = registry_paths + [
        f"{path}-without-a-draft" for path in registry_paths
    ]
    # note (wilsonzheng0327): a local directory named like a repo is a local checkpoint, so each path launches as a cache snapshot.
    snapshot_paths = {
        model_path: tmp_path
        / f"models--{model_path.replace('/', '--')}"
        / "snapshots"
        / "0"
        for model_path in model_paths
    }
    for snapshot_path in snapshot_paths.values():
        snapshot_path.mkdir(parents=True)
    default_drafts = set()
    for config_module_path in sorted(
        (REPO_ROOT / "sglang_omni" / "models").glob("*/config.py")
    ):
        module = importlib.import_module(
            f"sglang_omni.models.{config_module_path.parent.name}.config"
        )
        for variant in (module.EntryClass, *vars(module).get("Variants", {}).values()):
            config_cls = resolve_variant(variant)
            # note (Haoling Pu): a config whose stages come only from a profile file has no defaults.
            if config_cls.model_fields["stages"].is_required():
                pass
            else:
                for model_path in model_paths:
                    launched = apply_default_draft_engine_overrides(
                        config_cls(model_path=str(snapshot_paths[model_path]))
                    )
                    for stage in launched.stages:
                        engine_keys = engine_draft_keys(stage.engine)
                        if engine_keys:
                            default_drafts.add(
                                (model_path, stage.name, frozenset(engine_keys.items()))
                            )
                        else:
                            pass
    assert default_drafts == {
        (draft.model_path, draft.stage, frozenset(registered_keys(draft).items()))
        for draft in DRAFT_REGISTRY
        if (platform == "cuda" and draft.is_default_on)
        or (platform == "xpu" and draft.is_default_on_xpu)
    }


@pytest.mark.parametrize(
    ("total_memory_bytes", "serves_draft"),
    [(150_754_820_096, True), (85_520_809_984, False), (None, False)],
    ids=["h200", "h100", "unknown"],
)
def test_nemotron_transcribe_serves_its_draft_only_on_a_gpu_with_room_for_it(
    monkeypatch: pytest.MonkeyPatch, total_memory_bytes: int | None, serves_draft: bool
) -> None:
    """The MTP verify state for the default 64 slots does not fit beside the weights on an 80 GB GPU, so that launch would fail to start."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        serve,
        "get_gpu_device_info",
        lambda gpu_id: GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name=None,
            total_memory_bytes=total_memory_bytes,
        ),
    )
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
    ]
    launched = apply_default_draft_engine_overrides(
        NemotronTranscribePipelineConfig(model_path=draft.model_path)
    )
    engine_keys = engine_draft_keys(launched.stage_named("asr").engine)
    if serves_draft:
        assert engine_keys == registered_keys(draft)
    else:
        assert engine_keys == {}


@pytest.mark.parametrize(
    ("replica_devices", "serves_draft"),
    [(None, False), ([1], True)],
    ids=["placed-on-80gb", "replica-on-141gb"],
)
def test_nemotron_transcribe_checks_the_gpu_its_replica_devices_place_it_on(
    monkeypatch: pytest.MonkeyPatch,
    replica_devices: list[int] | None,
    serves_draft: bool,
) -> None:
    """processes.asr.replica_devices moves the stage off gpu 0 at launch, so the memory check follows it."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        serve,
        "get_gpu_device_info",
        lambda gpu_id: GpuDeviceInfo(
            logical_gpu_id=gpu_id,
            device_id=gpu_id,
            name=None,
            total_memory_bytes=[85_520_809_984, 150_754_820_096][gpu_id],
        ),
    )
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
    ]
    launched = apply_default_draft_engine_overrides(
        NemotronTranscribePipelineConfig(
            model_path=draft.model_path,
            processes=(
                {}
                if replica_devices is None
                else {"asr": {"replica_devices": replica_devices}}
            ),
        )
    )
    engine_keys = engine_draft_keys(launched.stage_named("asr").engine)
    if serves_draft:
        assert engine_keys == registered_keys(draft)
    else:
        assert engine_keys == {}


def test_a_local_directory_named_like_the_repo_serves_without_the_default_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local fine-tune at ./Qwen/Qwen3-ASR-0.6B loads local weights, so the official draft would not match it."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Qwen" / "Qwen3-ASR-0.6B").mkdir(parents=True)
    launched = apply_default_draft_engine_overrides(
        Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-0.6B")
    )
    assert engine_draft_keys(launched.stage_named("asr").engine) == {}


@pytest.mark.parametrize("platform", ["cuda", "xpu"])
@pytest.mark.parametrize("device", [None, "cpu", "CPU", " cpu "])
def test_a_stage_placed_on_the_host_cpu_serves_without_the_default_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, device: str | None
) -> None:
    """The accelerator host's draft would reach a CPU worker, where SGLang refuses DFlash at startup."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_platform, "is_xpu", lambda: platform == "xpu")
    monkeypatch.chdir(tmp_path)
    pipeline_config = Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-1.7B")
    pipeline_config.stage_named("asr").factory.device = device
    launched = apply_default_draft_engine_overrides(pipeline_config)
    draft_keys = engine_draft_keys(launched.stage_named("asr").engine)
    assert (draft_keys == {}) is (device is not None)


@pytest.mark.parametrize(
    ("model_path", "serves_draft"),
    [
        ("Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5", True),
        (
            "/root/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5",
            True,
        ),
        (
            "/root/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-without-a-draft/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5",
            False,
        ),
        ("/checkpoints/Qwen/Qwen3-ASR-1.7B", False),
        # A fine-tune stored beside or inside the cached repo is not the model the draft was trained for.
        ("/models/models--Qwen--Qwen3-ASR-1.7B/finetuned", False),
        (
            "/root/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5/finetuned",
            False,
        ),
    ],
)
def test_a_pinned_revision_or_cache_snapshot_serves_the_default_draft(
    monkeypatch: pytest.MonkeyPatch, model_path: str, serves_draft: bool
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "Qwen/Qwen3-ASR-1.7B" and draft.is_default_on
    ]
    launched = apply_default_draft_engine_overrides(
        Qwen3ASRPipelineConfig(model_path=model_path)
    )
    engine_keys = engine_draft_keys(launched.stage_named("asr").engine)
    if serves_draft:
        assert engine_keys == registered_keys(draft)
    else:
        assert engine_keys == {}


def test_a_draft_swapped_on_the_command_line_outlasts_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    manager = ConfigManager(Qwen3ASRPipelineConfig(model_path="Qwen/Qwen3-ASR-1.7B"))
    config = apply_default_draft_engine_overrides(
        manager.merge_config(
            manager.parse_extra_args(
                ["--asr.engine.speculative_draft_model_path", "/drafts/another-draft"]
            )
        )
    )
    overrides = config.stage_named("asr").engine.overrides()
    assert overrides["speculative_draft_model_path"] == "/drafts/another-draft"
    assert "speculative_draft_model_revision" not in overrides


@pytest.mark.parametrize(
    ("file_model_path", "flag_model_path", "extra_args", "served_draft_model"),
    [
        ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-0.6B", [], "Qwen/Qwen3-ASR-0.6B"),
        ("Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B", [], "Qwen/Qwen3-ASR-1.7B"),
        (
            "Qwen/Qwen3-ASR-1.7B",
            "Qwen/Qwen3-ASR-1.7B",
            ["--asr.tp_size", "2", "--asr.gpu", "[0,1]"],
            None,
        ),
    ],
)
def test_serve_gives_the_default_draft_by_the_launched_model_path_and_tp_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    file_model_path: str,
    flag_model_path: str,
    extra_args: list[str],
    served_draft_model: str | None,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config_path = tmp_path / "qwen3_asr.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"config_cls": "Qwen3ASRPipelineConfig", "model_path": file_model_path}
        )
    )
    with mock.patch("sglang_omni.cli.serve.launch_server") as launch_server:
        result = CliRunner().invoke(
            app,
            [
                "serve",
                "--config",
                str(config_path),
                "--model-path",
                flag_model_path,
                *extra_args,
            ],
        )
    assert result.exit_code == 0, result.output
    (launched,) = launch_server.call_args.args
    engine_keys = engine_draft_keys(launched.stage_named("asr").engine)
    if served_draft_model is None:
        assert engine_keys == {}
    else:
        (draft,) = [
            draft
            for draft in DRAFT_REGISTRY
            if draft.model_path == served_draft_model and draft.is_default_on
        ]
        assert engine_keys == registered_keys(draft)


@pytest.mark.parametrize(
    ("tp_size", "serves_draft"), [(2, True), (4, True), (8, False)]
)
def test_serve_gives_a_tensor_parallel_thinker_its_default_mtp_up_to_its_tp_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tp_size: int,
    serves_draft: bool,
) -> None:
    """Ming-3.0-audio-flash's thinker runs on two GPUs or more, so its MTP default allows TP 4."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config_path = tmp_path / "ming3_audio.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Ming3AudioPipelineConfig",
                "model_path": "inclusionAI/Ming-3.0-audio-flash",
            }
        )
    )
    with mock.patch("sglang_omni.cli.serve.launch_server") as launch_server:
        result = CliRunner().invoke(
            app,
            [
                "serve",
                "--config",
                str(config_path),
                "--thinker.tp_size",
                str(tp_size),
                "--thinker.gpu",
                str(list(range(tp_size))),
            ],
        )
    assert result.exit_code == 0, result.output
    (launched,) = launch_server.call_args.args
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "inclusionAI/Ming-3.0-audio-flash"
        and draft.is_default_on
    ]
    engine_keys = engine_draft_keys(launched.stage_named("thinker").engine)
    if serves_draft:
        assert engine_keys == registered_keys(draft)
    else:
        assert engine_keys == {}


@pytest.mark.parametrize(
    ("max_running_requests", "algorithm_flags", "serves_default"),
    [
        (32, [], True),
        (64, [], False),
        (64, ["--thinker.engine.speculative_algorithm", "NEXTN"], False),
    ],
)
def test_serve_gives_the_default_mtp_only_up_to_its_running_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    max_running_requests: int,
    algorithm_flags: list[str],
    serves_default: bool,
) -> None:
    """At TP 2, MTP leaves no KV cache for 64 running requests, so only an explicit NEXTN serves it there."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config_path = tmp_path / "ming3_audio.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Ming3AudioPipelineConfig",
                "model_path": "inclusionAI/Ming-3.0-audio-flash",
            }
        )
    )
    with mock.patch("sglang_omni.cli.serve.launch_server") as launch_server:
        result = CliRunner().invoke(
            app,
            [
                "serve",
                "--config",
                str(config_path),
                "--thinker.tp_size",
                "2",
                "--thinker.gpu",
                "[0, 1]",
                "--thinker.engine.max_running_requests",
                str(max_running_requests),
                *algorithm_flags,
            ],
        )
    assert result.exit_code == 0, result.output
    (launched,) = launch_server.call_args.args
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "inclusionAI/Ming-3.0-audio-flash"
        and draft.is_default_on
    ]
    engine_keys = engine_draft_keys(launched.stage_named("thinker").engine)
    if serves_default:
        assert engine_keys == registered_keys(draft)
    elif algorithm_flags:
        assert engine_keys == {"speculative_algorithm": "NEXTN"}
    else:
        assert engine_keys == {}


@pytest.mark.parametrize("algorithm", ["NEXTN", "DSPARK"])
def test_serve_gives_the_default_draft_only_to_a_stage_under_its_algorithm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str
) -> None:
    """Ming's bundled MTP runs under NEXTN without a draft path, so the DSpark default stays out of it."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "inclusionAI/Ming-3.0-asr-tiny" and draft.is_default_on
    ]
    config_path = tmp_path / "ming3_asr.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"config_cls": "Ming3ASRPipelineConfig", "model_path": draft.model_path}
        )
    )
    with mock.patch("sglang_omni.cli.serve.launch_server") as launch_server:
        result = CliRunner().invoke(
            app,
            [
                "serve",
                "--config",
                str(config_path),
                "--thinker.engine.speculative_algorithm",
                algorithm,
            ],
        )
    assert result.exit_code == 0, result.output
    (launched,) = launch_server.call_args.args
    engine_keys = engine_draft_keys(launched.stage_named("thinker").engine)
    if algorithm == draft.algorithm:
        assert engine_keys == registered_keys(draft)
    else:
        assert engine_keys == {"speculative_algorithm": algorithm}


@pytest.mark.parametrize(
    ("config_cls", "extra_args", "served_algorithm"),
    [
        ("MiniCPMOSpeechPipelineConfig", [], "DSPARK"),
        ("MiniCPMOPipelineConfig", [], "DSPARK"),
        ("MiniCPMODuplexPipelineConfig", ["--enable-realtime"], None),
        (
            "MiniCPMODuplexPipelineConfig",
            [
                "--enable-realtime",
                "--thinker.engine.disable_speculative_decoding",
                "false",
            ],
            "SILENCE_HYPOTHESIS",
        ),
        (
            "MiniCPMOPipelineConfig",
            ["--thinker.engine.enable_mixed_chunk", "true"],
            None,
        ),
    ],
)
def test_serve_gives_minicpm_o_its_default_draft_except_on_the_duplex_thinker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_cls: str,
    extra_args: list[str],
    served_algorithm: str | None,
) -> None:
    """The duplex thinker serves only its own draft, even with speculative decoding on, and a draft refuses mixed-chunk prefill."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    (draft,) = [
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "openbmb/MiniCPM-o-4_5"
        and draft.stage == "thinker"
        and draft.is_default_on
    ]
    config_path = tmp_path / "minicpm_o.yaml"
    config_path.write_text(
        yaml.safe_dump({"config_cls": config_cls, "model_path": draft.model_path})
    )
    with mock.patch("sglang_omni.cli.serve.launch_server") as launch_server:
        result = CliRunner().invoke(
            app, ["serve", "--config", str(config_path), *extra_args]
        )
    assert result.exit_code == 0, result.output
    (launched,) = launch_server.call_args.args
    engine_keys = engine_draft_keys(launched.stage_named("thinker").engine)
    if served_algorithm == draft.algorithm:
        assert engine_keys == registered_keys(draft)
    elif served_algorithm is None:
        assert engine_keys == {}
    else:
        assert engine_keys == {"speculative_algorithm": served_algorithm}


@pytest.mark.parametrize(
    ("extra_args", "names_the_draft"),
    [([], True), (["--asr.engine.disable_speculative_decoding", "true"], False)],
)
def test_config_explain_names_the_default_draft_added_at_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
    names_the_draft: bool,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config_path = tmp_path / "qwen3_asr.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Qwen3ASRPipelineConfig",
                "model_path": "Qwen/Qwen3-ASR-1.7B",
            }
        )
    )
    result = CliRunner().invoke(
        config_app,
        [
            "explain",
            "stages.asr.engine.speculative_draft_model_path",
            "--config",
            str(config_path),
            *extra_args,
        ],
    )
    assert result.exit_code == 0, result.output
    assert ("the model's default draft, added at launch" in result.stdout) is (
        names_the_draft
    )


def test_ci_prefetches_the_default_on_draft_of_each_model_it_downloads() -> None:
    """A model without CI can serve its draft by default, and CI then downloads neither."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "omni-ci.yaml").read_text(
        encoding="utf-8"
    )
    for draft in DRAFT_REGISTRY:
        if draft.is_default_on and draft.model_path in workflow:
            assert (
                f"{draft.draft_model_path}@{draft.draft_model_revision}" in workflow
            ), draft
