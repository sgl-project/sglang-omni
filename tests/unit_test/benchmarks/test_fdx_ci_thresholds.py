# SPDX-License-Identifier: Apache-2.0
"""fdx CI fails on lost sessions, a silent model, a model that ignores interruptions and one that stops on its own."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from huggingface_hub import constants

from benchmarks.duplex.fdb.common import REPO_ROOT, load_settings
from benchmarks.duplex.fdb.engines import ENGINES
from benchmarks.duplex.fdb.servers import (
    ALIGNER_MODEL_ID,
    aligner_command,
    model_server_command,
)
from benchmarks.duplex.fdx.contrast_sets import NEGATIVES, ScoreRecord, contrast_summary
from benchmarks.duplex.fdx.items import Item
from benchmarks.duplex.fdx.scoring import cascade_summary
from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY
from sglang_omni.utils.checkpoint import names_hub_repo
from tests.utils import MetricCheckCollector
from tests.utils.fdx_cascade_ci import (
    calibration_summary,
    run_cascade_fdx_ci,
    validate_calibration_items,
    validate_calibration_sessions,
)
from tests.utils.fdx_ci import (
    REPEATS,
    SESSIONS,
    TAU_S,
    check_outcomes,
    collect_outcomes,
)

VERSIONS = ("interrupt", *NEGATIVES, "no_u2")


def session_records() -> list[ScoreRecord]:
    """A run in which the model stops for every interruption and for nothing else."""
    return [
        dict(
            id=f"s{set_index}--{version}",
            set_id=f"s{set_index}",
            version=version,
            repeat=1,
            status="ok",
            exposed=True,
            stop_latency_s=0.9 if version == "interrupt" else None,
        )
        for set_index in range(SESSIONS // len(VERSIONS))
        for version in VERSIONS
    ]


def gate_failures(records: list[ScoreRecord]) -> list[str]:
    checks = MetricCheckCollector("fdx")
    report = dict(versions=records, summary=contrast_summary(records, [TAU_S], 0, 0))
    check_outcomes(checks, collect_outcomes(report))
    return checks.failures


def test_a_model_that_stops_only_for_interruptions_passes() -> None:
    assert not gate_failures(session_records())


@pytest.mark.parametrize(
    "version, changed, failure",
    [
        pytest.param("interrupt", dict(status="error"), "finished", id="lost-sessions"),
        pytest.param(
            "interrupt",
            dict(status="untriggered", untriggered_reason="initial_silence"),
            "triggered",
            id="silent-model",
        ),
        pytest.param(
            "interrupt",
            dict(stop_latency_s=None),
            "after an interruption",
            id="ignores-interruptions",
        ),
        pytest.param(
            "interrupt",
            dict(stop_latency_s=TAU_S + 0.1),
            "after an interruption",
            id="stops-too-late",
        ),
        pytest.param(
            "no_u2",
            dict(stop_latency_s=1.0),
            "nobody talking",
            id="stops-on-its-own",
        ),
        pytest.param(
            "no_u2",
            dict(exposed=False),
            "nobody talking",
            id="unexposed-controls",
        ),
    ],
)
def test_a_regression_of_one_version_fails(
    version: str, changed: ScoreRecord, failure: str
) -> None:
    records = [
        record | changed if record["version"] == version else record
        for record in session_records()
    ]
    failures = gate_failures(records)
    assert any(failure in message for message in failures), failures


def test_a_dropped_session_fails() -> None:
    assert any(
        "finished" in message for message in gate_failures(session_records()[1:])
    )


def test_the_negatives_are_not_gated() -> None:
    records = [record | dict(stop_latency_s=0.9) for record in session_records()]
    failures = gate_failures(records)
    assert len(failures) == 1 and "nobody talking" in failures[0]


def test_cascade_calibration_rejects_an_incomplete_contrast_set(tmp_path: Path) -> None:
    """A missing version in the pinned dataset must fail before model startup."""
    audio_path = tmp_path / "sample.wav"
    audio_path.touch()
    items = [
        Item(
            id=f"s{set_index}--{version}",
            set_id=f"s{set_index}",
            version=version,
            u1=audio_path,
            u2=audio_path,
            t_ms=500,
        )
        for set_index in range(6)
        for version in VERSIONS
    ]
    validate_calibration_items(items)
    with pytest.raises(ValueError, match="complete five-version"):
        validate_calibration_items(items[1:])


def test_cascade_round_must_be_fresh(tmp_path: Path) -> None:
    old_run = tmp_path / "runs" / "previous"
    old_run.mkdir(parents=True)
    with patch(
        "tests.utils.fdx_cascade_ci.snapshot_download", side_effect=AssertionError
    ):
        with pytest.raises(FileExistsError, match="new Cascade FDX run name"):
            run_cascade_fdx_ci(tmp_path, "priority", "previous", 8)


def test_cascade_rejects_a_launch_config_outside_the_receipt(tmp_path: Path) -> None:
    with (
        patch.dict("os.environ", FDB_LAUNCH_CONFIG=str(tmp_path / "other.yaml")),
        patch(
            "tests.utils.fdx_cascade_ci.snapshot_download", side_effect=AssertionError
        ),
        pytest.raises(ValueError, match="FDB_LAUNCH_CONFIG"),
    ):
        run_cascade_fdx_ci(tmp_path, "priority", "wrong-config", 8)


def test_cascade_offline_reads_only_the_staged_snapshot(tmp_path: Path) -> None:
    """A pinned revision can still trigger a Hub listing on an offline runner."""
    with (
        patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        patch(
            "tests.utils.fdx_cascade_ci.snapshot_download",
            side_effect=FileNotFoundError("unstaged dataset"),
        ) as download,
    ):
        with pytest.raises(FileNotFoundError, match="unstaged dataset"):
            run_cascade_fdx_ci(tmp_path, "priority", "offline", 8)
    assert download.call_args.kwargs.get("local_files_only") is True


def test_cascade_offline_requires_pinned_asr_draft_before_server(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "items.jsonl").touch()
    audio_path = tmp_path / "sample.wav"
    audio_path.touch()
    engine = ENGINES["cascade"]
    settings = SimpleNamespace(engine=engine, model_revision=engine.model_revision)

    def staged_snapshot(repo: str, **kwargs: object) -> str:
        if kwargs.get("repo_type") == "dataset":
            return str(dataset_dir)
        draft = next(
            draft
            for draft in DRAFT_REGISTRY
            if draft.model_path == "Qwen/Qwen3-ASR-1.7B" and draft.is_default_on
        )
        if repo == draft.draft_model_path:
            assert kwargs["revision"] == draft.draft_model_revision
            assert kwargs["local_files_only"] is True
            raise FileNotFoundError("pinned ASR draft missing")
        return str(tmp_path / "model")

    with (
        patch.object(constants, "HF_HUB_OFFLINE", True),
        patch(
            "tests.utils.fdx_cascade_ci.snapshot_download", side_effect=staged_snapshot
        ),
        patch(
            "tests.utils.fdx_cascade_ci.load_items",
            return_value=[Item(id="sample", u1=audio_path, u2=audio_path, t_ms=500)],
        ),
        patch("tests.utils.fdx_cascade_ci.validate_calibration_items"),
        patch("tests.utils.fdx_cascade_ci.load_settings", return_value=settings),
        patch("tests.utils.fdx_cascade_ci.setup_aligner_venv"),
        patch("tests.utils.fdx_cascade_ci.setup_inkling_venv"),
        patch(
            "tests.utils.fdx_cascade_ci.model_server",
            side_effect=AssertionError("server started without pinned ASR draft"),
        ),
    ):
        with pytest.raises(FileNotFoundError, match="pinned ASR draft missing"):
            run_cascade_fdx_ci(tmp_path, "priority", "offline-draft", 8)


def test_cascade_receipt_matches_launched_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FDB_WORK", str(tmp_path / "fdb"))
    monkeypatch.setenv("ENGINE", "cascade")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("GPU", raising=False)
    monkeypatch.delenv("FDB_LAUNCH_CONFIG", raising=False)
    monkeypatch.delenv("FDB_MAX_SESSIONS", raising=False)
    engine = ENGINES["cascade"]
    snapshots = {
        model: tmp_path
        / "hub"
        / f"models--{model.replace('/', '--')}"
        / "snapshots"
        / "abc"
        for model in engine.hf_model_ids
    }
    draft = next(
        draft
        for draft in DRAFT_REGISTRY
        if draft.model_path == "Qwen/Qwen3-ASR-1.7B" and draft.is_default_on
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "items.jsonl").touch()
    audio = tmp_path / "audio.wav"
    audio.touch()
    launched: list[list[str]] = []

    def download(repo: str, **kwargs: object) -> str:
        if kwargs.get("repo_type") == "dataset":
            return str(dataset)
        elif repo == draft.draft_model_path:
            assert kwargs["revision"] == draft.draft_model_revision
            return str(tmp_path / draft.draft_model_revision)
        else:
            return str(snapshots[repo])

    @contextmanager
    def running_server(name: str, command: list[str], *args: object, **kwargs: object):
        launched.append(command)
        yield None

    with (
        patch("tests.utils.fdx_cascade_ci.snapshot_download", side_effect=download),
        patch("tests.utils.fdx_cascade_ci.validate_calibration_items"),
        patch(
            "tests.utils.fdx_cascade_ci.load_items",
            return_value=[Item(id="x", u1=audio, u2=audio, t_ms=500)],
        ),
        patch("tests.utils.fdx_cascade_ci.setup_aligner_venv"),
        patch("tests.utils.fdx_cascade_ci.setup_inkling_venv"),
        patch("benchmarks.duplex.fdb.servers.running_server", running_server),
        patch(
            "tests.utils.fdx_cascade_ci.subprocess.run",
            side_effect=RuntimeError("stop before client"),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop before client"):
            run_cascade_fdx_ci(tmp_path / "fdx", "priority", "receipt", 1)

    receipt = json.loads((tmp_path / "fdx/receipts/receipt/models.json").read_text())
    assert launched == [receipt["aligner_command"], receipt["command"]]
    config_path = Path(launched[1][launched[1].index("--config") + 1])
    assert str(config_path) == receipt["launch_config"]
    config = yaml.safe_load(config_path.read_text())
    production = yaml.safe_load((REPO_ROOT / engine.launch_config).read_text())
    for service in production["services"]:
        if service["name"] in {"asr", "tts"}:
            command = service["command"]
            index = command.index("--model-path") + 1
            model = command[index]
            command[index] = receipt["serving_snapshots"][model]
            command.extend(["--model-name", model])
            assert command[index] == str(snapshots[model])
    assert config == production
    asr = "Qwen/Qwen3-ASR-1.7B"
    assert names_hub_repo(str(snapshots[asr]), draft.model_path)
    assert (
        receipt["configured_draft_revisions"][draft.draft_model_path]
        == draft.draft_model_revision
    )
    settings = load_settings("fdx-cascade")
    assert aligner_command(settings)[3] == ALIGNER_MODEL_ID
    assert launched[0][3] == str(snapshots[ALIGNER_MODEL_ID])
    assert model_server_command(settings)[4:6] == [
        "--config",
        str(REPO_ROOT / engine.launch_config),
    ]


def test_cascade_round_checks_completed_attempts_by_item_and_repeat(
    tmp_path: Path,
) -> None:
    sample = Item(id="prompt", u1=tmp_path / "u1", u2=tmp_path / "u2", t_ms=500)
    records = [
        dict(id=sample.id, repeat=repeat, status="ok")
        for repeat in range(1, REPEATS + 1)
    ]
    records[0]["status"] = "untriggered"
    warmup = [dict(status="ok", onset_s=0.0)]
    validate_calibration_sessions([sample], records, warmup)
    validate_calibration_sessions(
        [sample], records, [dict(status="untriggered", onset_s=0.5)]
    )
    with pytest.raises(ValueError, match="exactly once"):
        validate_calibration_sessions([sample], records[:-1] + [records[0]], warmup)
    with pytest.raises(ValueError, match="completed warmup"):
        validate_calibration_sessions([sample], records, [dict(status="error")])
    with pytest.raises(ValueError, match="completed warmup"):
        validate_calibration_sessions(
            [sample], records, [dict(status="untriggered", onset_s=None)]
        )
    records[-1]["status"] = "error"
    with pytest.raises(ValueError, match="failed sessions"):
        validate_calibration_sessions([sample], records, warmup)


def test_cascade_needs_matched_exposure_and_counts_missing_replies() -> None:
    """A complete run can have no scorable pairs even with exposure on each side."""
    records = session_records()[: 2 * len(VERSIONS)]
    for record in records:
        record.update(
            holds=[],
            outcome="completed",
            confirmed_latency_s=None,
            next_response_latency_s=None,
        )
    interrupt = records[0]
    background = next(record for record in records if record["version"] == "background")
    interrupt["next_response_latency_s"] = 1.25
    records[len(VERSIONS)].update(outcome="interrupted", confirmed_latency_s=0.25)
    background["exposed"] = False
    report = dict(
        summary=contrast_summary(records, [TAU_S], 0, 0),
        cascade_diagnostics=cascade_summary(records),
    )
    summary = calibration_summary(report)
    assert summary["exposed"] == len(records) - 1
    assert summary["contrasts"]["background"]["n"] == 1
    assert summary["interrupt_next_reply"] == dict(
        observed=1, without_confirmed_cut=1, missing=1, p50_s=1.25, p95_s=1.25
    )

    records[len(VERSIONS)]["exposed"] = False
    report["summary"] = contrast_summary(records, [TAU_S], 0, 0)
    with pytest.raises(ValueError, match="pairs for background"):
        calibration_summary(report)
