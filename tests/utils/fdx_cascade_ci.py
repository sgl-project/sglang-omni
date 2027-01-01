# SPDX-License-Identifier: Apache-2.0
"""Report-only Cascade FDX calibration on the pinned CI contrast sets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from huggingface_hub import constants, snapshot_download
from pydantic import JsonValue

from benchmarks.duplex.fdb.common import REPO_ROOT, load_settings
from benchmarks.duplex.fdb.engines import ENGINES
from benchmarks.duplex.fdb.servers import (
    aligner_command,
    launch_config_override,
    model_server,
    model_server_command,
    resolved_launch_config,
)
from benchmarks.duplex.fdb.setup_assets import setup_aligner_venv, setup_inkling_venv
from benchmarks.duplex.fdx.contrast_sets import NEGATIVES, TAU_KEY_PREFIX, ScoreRecord
from benchmarks.duplex.fdx.items import Item, load_items
from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY
from tests.utils.fdx_ci import ITEMS_REPO, ITEMS_REVISION, REPEATS, TAU_S

VERSIONS = ("interrupt", *NEGATIVES, "no_u2")
SET_COUNT = 6
STOP_GAP_MS = 800


def validate_calibration_items(items: list[Item]) -> None:
    """Reject a changed or incomplete contrast set before starting the model."""
    versions_by_set: dict[str, Counter[str]] = {}
    for item in items:
        versions_by_set.setdefault(item.set_id, Counter())[item.version] += 1
        for audio_path in (item.u1, item.u2):
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            else:
                pass
    expected = Counter(VERSIONS)
    if len(versions_by_set) != SET_COUNT or any(
        versions != expected for versions in versions_by_set.values()
    ):
        raise ValueError("Cascade FDX needs six complete five-version contrast sets")
    else:
        pass


def validate_calibration_sessions(
    items: list[Item], versions: list[ScoreRecord], warmup: list[ScoreRecord]
) -> None:
    """A short reply can miss the interjection, but a failed request is not a measurement."""
    expected = Counter(
        (item.id, repeat) for item in items for repeat in range(1, REPEATS + 1)
    )
    observed = Counter((record["id"], record["repeat"]) for record in versions)
    if observed != expected:
        raise ValueError("Cascade FDX needs each planned item and repeat exactly once")
    elif (
        len(warmup) != 1
        or warmup[0]["status"] not in {"ok", "untriggered"}
        or warmup[0].get("onset_s") is None
    ):
        raise ValueError("Cascade FDX needs one completed warmup")
    elif any(record["status"] not in {"ok", "untriggered"} for record in versions):
        raise ValueError("Cascade FDX has failed sessions; inspect results.jsonl")
    else:
        pass


def calibration_summary(report: ScoreRecord) -> ScoreRecord:
    """Report acoustic stops, confirmed cuts and next replies on exposed trials."""
    metrics = report["summary"]["metrics"][f"{TAU_KEY_PREFIX}{TAU_S:g}"]
    for negative in NEGATIVES:
        if not metrics["contrasts"][negative]["n"]:
            raise ValueError(f"No exposed interruption pairs for {negative}")
        else:
            pass
    if not metrics["no_u2_stop_rate"]["n"]:
        raise ValueError("No exposed silence controls")
    else:
        pass

    diagnostics = report["cascade_diagnostics"]
    versions = diagnostics["per_version"]
    observed_replies = [
        record
        for record in diagnostics["versions"]
        if record["version"] == "interrupt"
        and record["exposed"]
        and record["next_response_latency_s"] is not None
    ]
    reply_latencies_s = [
        record["next_response_latency_s"] for record in observed_replies
    ]
    return dict(
        exposed=diagnostics["overall"]["exposed"],
        contrasts=metrics["contrasts"],
        protocol_interruptions={
            version: dict(
                confirmed=values["confirmed_interruptions"],
                exposed=values["exposed"],
                censored=values["outcomes"].get("censored", 0),
            )
            for version, values in versions.items()
        },
        interrupt_next_reply=dict(
            observed=len(observed_replies),
            without_confirmed_cut=sum(
                record["confirmed_latency_s"] is None for record in observed_replies
            ),
            missing=versions["interrupt"]["exposed"] - len(observed_replies),
            p50_s=(
                float(np.percentile(reply_latencies_s, 50))
                if reply_latencies_s
                else None
            ),
            p95_s=(
                float(np.percentile(reply_latencies_s, 95))
                if reply_latencies_s
                else None
            ),
        ),
    )


def run_cascade_fdx_ci(
    fdx_work: Path, playback: str, run_name: str, concurrency: int
) -> ScoreRecord:
    """Start the existing Cascade deployment and write a calibration report."""
    if playback not in {"legacy", "priority", "tentative"}:
        raise ValueError(f"unknown Cascade playback mode: {playback}")
    elif launch_config_override() is not None:
        raise ValueError("Unset FDB_LAUNCH_CONFIG to use the pinned Cascade profile")
    elif not re.fullmatch(r"[a-zA-Z0-9-]+", run_name):
        raise ValueError(f"invalid Cascade FDX run name: {run_name}")
    elif not 1 <= concurrency <= ENGINES["cascade"].max_sessions:
        raise ValueError(
            f"Cascade FDX concurrency must be 1-{ENGINES['cascade'].max_sessions}"
        )
    else:
        pass

    run_dir = fdx_work / "runs" / run_name
    receipt_dir = fdx_work / "receipts" / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Choose a new Cascade FDX run name: {run_dir} already exists"
        )
    else:
        receipt_dir.mkdir(parents=True)

    items_dir = Path(
        snapshot_download(
            ITEMS_REPO,
            repo_type="dataset",
            revision=ITEMS_REVISION,
            local_files_only=constants.HF_HUB_OFFLINE,
        )
    )
    items_path = items_dir / "items.jsonl"
    items = load_items(items_path)
    validate_calibration_items(items)
    audio_sha256 = {
        f"{item.id}:{field_name}": hashlib.sha256(audio_path.read_bytes()).hexdigest()
        for item in items
        for field_name, audio_path in (("u1", item.u1), ("u2", item.u2))
    }
    dataset: dict[str, JsonValue] = dict(
        repository=ITEMS_REPO,
        revision=ITEMS_REVISION,
        items_sha256=hashlib.sha256(items_path.read_bytes()).hexdigest(),
        audio_sha256=audio_sha256,
        items=len(items),
        repeats=REPEATS,
    )
    dataset_receipt = receipt_dir / "dataset.json"
    dataset_receipt.write_text(json.dumps(dataset, indent=2) + "\n")

    with patch.dict(
        os.environ,
        {
            "FDB_WORK": str(fdx_work.parent / "fdb"),
            "ENGINE": "cascade",
            "SGLANG_OMNI_REQUIRE_FRESH_SERVICES": "1",
        },
    ):
        settings = load_settings("fdx-cascade")
        if settings.model_revision != settings.engine.model_revision:
            raise ValueError("Cascade FDX requires the pinned Inkling-2-Mini revision")
        else:
            pass
        snapshots = {
            model_id: Path(
                snapshot_download(
                    model_id,
                    local_files_only=constants.HF_HUB_OFFLINE,
                    revision=(
                        settings.model_revision
                        if model_id == settings.engine.model_id
                        else None
                    ),
                )
            )
            for model_id in settings.engine.hf_model_ids
        }
        configured_drafts = {}
        for draft in DRAFT_REGISTRY:
            if (
                draft.model_path in settings.engine.hf_model_ids
                and draft.stage == "asr"
                and draft.is_default_on
            ):
                configured_drafts[draft.draft_model_path] = Path(
                    snapshot_download(
                        draft.draft_model_path,
                        revision=draft.draft_model_revision,
                        local_files_only=constants.HF_HUB_OFFLINE,
                    )
                ).name
        assert settings.engine.launch_config is not None
        launch_config = REPO_ROOT / settings.engine.launch_config
        config = yaml.safe_load(launch_config.read_text())
        for service in config["services"]:
            if service["name"] in {"asr", "tts"}:
                command = service["command"]
                index = command.index("--model-path") + 1
                model_id = command[index]
                command[index] = str(snapshots[model_id])
                command.extend(["--model-name", model_id])
            else:
                pass
        calibration_config = receipt_dir / f"{run_name}-launch.yaml"
        calibration_config.write_text(yaml.safe_dump(config, sort_keys=False))
        settings.apply_job_isolation()
        setup_aligner_venv(settings)
        setup_inkling_venv(settings)
        fdx = [sys.executable, "-m", "benchmarks.duplex.fdx"]
        aligner_snapshot = snapshots["Qwen/Qwen3-ForcedAligner-0.6B"]
        with patch.dict(os.environ, {"FDB_LAUNCH_CONFIG": str(calibration_config)}):
            effective_config = resolved_launch_config(settings)
            assert effective_config is not None
            model_receipt: dict[str, JsonValue] = dict(
                model_revisions={key: path.name for key, path in snapshots.items()},
                serving_snapshots={
                    key: str(path)
                    for key, path in snapshots.items()
                    if key != settings.engine.model_id
                },
                configured_draft_revisions=configured_drafts,
                launch_config=str(effective_config),
                launch_config_sha256=hashlib.sha256(
                    effective_config.read_bytes()
                ).hexdigest(),
                command=model_server_command(settings),
                aligner_command=aligner_command(settings, str(aligner_snapshot)),
            )
            model_receipt_path = receipt_dir / "models.json"
            model_receipt_path.write_text(json.dumps(model_receipt, indent=2) + "\n")
            with model_server(
                settings,
                receipt_dir / "server.log",
                aligner_model=str(aligner_snapshot),
            ):
                subprocess.run(
                    [
                        *fdx,
                        "run",
                        "--items",
                        str(items_path),
                        "--endpoint",
                        settings.realtime_url,
                        "--profile",
                        "cascade",
                        "--cascade-playback",
                        playback,
                        "--served-config",
                        json.dumps(model_receipt),
                        "--repeat",
                        str(REPEATS),
                        "--warmup",
                        "1",
                        "--warmup-timeout-s",
                        "180",
                        "--concurrency",
                        str(concurrency),
                        "--output",
                        str(run_dir),
                    ],
                    check=True,
                )
        subprocess.run(
            [
                *fdx,
                "score",
                "--run",
                str(run_dir),
                "--tau",
                str(TAU_S),
                "--stop-gap-ms",
                str(STOP_GAP_MS),
                "--draws",
                "0",
            ],
            check=True,
        )
    report: ScoreRecord = json.loads((run_dir / "score.json").read_text())
    manifest = json.loads((run_dir / "run.json").read_text())
    validate_calibration_sessions(items, report["versions"], manifest["warmup"])
    return report
