# SPDX-License-Identifier: Apache-2.0
"""Exercise scoring asset publication and reuse across CI jobs."""

import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3] / ".github/scripts/ci_scoring_assets.py"
)
WORKFLOW_DIRECTORY = SCRIPT_PATH.parents[1] / "workflows"
CHECKPOINT_PAYLOADS = {
    "wavlm_large.pt": b"wavlm-base",
    "wavlm_large_finetune.pth": b"wavlm-finetune",
    "utmos.jit": b"utmos",
}


@pytest.fixture
def scoring_assets(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_scoring_assets", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    scoring_assets = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, scoring_assets)
    spec.loader.exec_module(scoring_assets)
    checkpoints = tuple(
        scoring_assets.ScoringCheckpoint(
            repo_id=checkpoint.repo_id,
            revision=checkpoint.revision,
            filename=checkpoint.filename,
            sha256_digest=sha256(CHECKPOINT_PAYLOADS[checkpoint.filename]).hexdigest(),
            size_bytes=len(CHECKPOINT_PAYLOADS[checkpoint.filename]),
        )
        for checkpoint in scoring_assets.SCORING_CHECKPOINTS
    )
    monkeypatch.setattr(scoring_assets, "SCORING_CHECKPOINTS", checkpoints)
    return scoring_assets


def test_provisioners_share_verified_files_and_offline_benchmark_markers(
    scoring_assets: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads: list[str] = []

    def download(
        *, repo_id: str, revision: str, filename: str, local_dir: Path, token: bool
    ) -> str:
        assert (repo_id, revision, filename) in {
            (checkpoint.repo_id, checkpoint.revision, checkpoint.filename)
            for checkpoint in scoring_assets.SCORING_CHECKPOINTS
        }
        assert token is False
        downloads.append(filename)
        local_dir.mkdir(exist_ok=True)
        checkpoint_path = local_dir / filename
        checkpoint_path.write_bytes(CHECKPOINT_PAYLOADS[filename])
        return str(checkpoint_path)

    monkeypatch.setattr(scoring_assets, "hf_hub_download", download)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for preparation in executor.map(
            scoring_assets.prepare_checkpoints, [tmp_path, tmp_path]
        ):
            assert preparation is None

    assert downloads == list(CHECKPOINT_PAYLOADS)
    scoring_assets.verify_checkpoints(tmp_path)
    expected_files = {
        checkpoint.filename: {
            "repo_id": checkpoint.repo_id,
            "size": len(CHECKPOINT_PAYLOADS[checkpoint.filename]),
        }
        for checkpoint in scoring_assets.SCORING_CHECKPOINTS
    }
    assert json.loads((tmp_path / ".complete").read_text()) == {
        "schema_version": 2,
        "files": {
            filename: expected_files[filename]
            for filename in ("wavlm_large.pt", "wavlm_large_finetune.pth")
        },
    }
    assert json.loads((tmp_path / ".utmos_cache.json").read_text()) == {
        "schema_version": 1,
        "files": {"utmos.jit": expected_files["utmos.jit"]},
    }

    (tmp_path / "wavlm_large.pt").write_bytes(
        b"x" * len(CHECKPOINT_PAYLOADS["wavlm_large.pt"])
    )
    with pytest.raises(ValueError, match=r"SHA-256 mismatch.*wavlm_large\.pt"):
        scoring_assets.verify_checkpoints(tmp_path)
    assert downloads == list(CHECKPOINT_PAYLOADS)
    scoring_assets.prepare_checkpoints(tmp_path)
    scoring_assets.verify_checkpoints(tmp_path)
    assert downloads == [*CHECKPOINT_PAYLOADS, "wavlm_large.pt"]

    (tmp_path / "utmos.jit").unlink()
    with pytest.raises(
        FileNotFoundError, match=r"Missing regular scoring checkpoint: .*utmos\.jit"
    ):
        scoring_assets.verify_checkpoints(tmp_path)

    scoring_assets.prepare_checkpoints(tmp_path)
    (tmp_path / ".complete").unlink()
    with pytest.raises(ValueError, match=r"invalid scoring cache marker: .*\.complete"):
        scoring_assets.verify_checkpoints(tmp_path)


def test_failed_download_does_not_publish_a_partial_checkpoint(
    scoring_assets: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def download(
        *, repo_id: str, revision: str, filename: str, local_dir: Path, token: bool
    ) -> str:
        local_dir.mkdir(exist_ok=True)
        download_path = local_dir / filename
        download_path.write_bytes(b"truncated")
        return str(download_path)

    monkeypatch.setattr(scoring_assets, "hf_hub_download", download)
    with pytest.raises(ValueError, match=r"Size mismatch.*wavlm_large\.pt"):
        scoring_assets.prepare_checkpoints(tmp_path)

    assert not (tmp_path / "wavlm_large.pt").exists()
    assert not (tmp_path / ".complete").exists()
    assert not (tmp_path / ".downloads/wavlm_large.pt").exists()


def test_workflow_verifies_read_only_assets_before_checking_out_pr_code() -> None:
    parent = yaml.safe_load((WORKFLOW_DIRECTORY / "omni-ci.yaml").read_text())["jobs"]
    provisioner = parent["prefetch-scoring-assets"]
    read_write_mount = "/data/cache/omni-scoring-assets:/opt/omni-scoring-assets"
    assert read_write_mount in provisioner["container"]["options"].split()
    assert "/data/omni-ci" not in provisioner["container"]["options"]
    assert provisioner["needs"] == "preflight"
    assert "approved == 'true'" in provisioner["if"]
    assert provisioner["concurrency"]["cancel-in-progress"] is False
    assert provisioner["concurrency"]["queue"] == "max"
    checkout = next(
        step
        for step in provisioner["steps"]
        if step["name"] == "Checkout trusted scoring script"
    )
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout"] == ".github/scripts/ci_scoring_assets.py"

    for workflow_job, benchmark_jobs in {
        "tts-ci": ("seedtts",),
        "qwen3-omni-ci": ("stage-2-tts",),
        "mps-ci": ("stage-1-mps-nonstream",),
        "duplex-ci": ("full-duplex", "turn-based", "cascaded"),
    }.items():
        caller = parent[workflow_job]
        assert "prefetch-scoring-assets" in caller["needs"]
        workflow = yaml.safe_load(
            (WORKFLOW_DIRECTORY / Path(caller["uses"]).name).read_text()
        )
        result_check = "needs.prefetch-scoring-assets.result == 'success'"
        if workflow_job == "duplex-ci":
            assert result_check in caller["if"]
        else:
            assert result_check in caller["with"]["scoring_assets_ready"]
        for job_name in benchmark_jobs:
            benchmark = workflow["jobs"][job_name]
            if workflow_job != "duplex-ci":
                assert benchmark["if"] == "inputs.scoring_assets_ready"
            else:
                pass
            assert f"{read_write_mount}:ro" in benchmark["container"]["options"].split()
            steps = [step.get("name") for step in benchmark["steps"]]
            assert (
                steps.index("Checkout trusted scoring script")
                < steps.index("Verify local scoring checkpoints")
                < steps.index("Checkout code")
            )
            assert "Prepare speaker similarity assets" not in steps


def test_verify_exports_loader_paths_only_after_read_only_validation(
    scoring_assets: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_directory = tmp_path / scoring_assets.CACHE_VERSION
    cache_directory.mkdir()
    for filename, payload in CHECKPOINT_PAYLOADS.items():
        (cache_directory / filename).write_bytes(payload)
    for marker, contents in scoring_assets.scoring_markers().items():
        (cache_directory / marker).write_text(contents)
    github_environment = tmp_path / "github-environment"
    monkeypatch.setenv("GITHUB_ENV", str(github_environment))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), "verify", str(tmp_path)])

    with monkeypatch.context() as mount:
        mount.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=0))
        with pytest.raises(
            RuntimeError, match="Expected read-only scoring cache mount"
        ):
            scoring_assets.main()
    assert not github_environment.exists()

    with monkeypatch.context() as mount:
        mount.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY))
        scoring_assets.main()
    assert github_environment.read_text().splitlines() == [
        f"SEEDTTS_SIM_CACHE_DIR={cache_directory}",
        f"UTMOS_CACHE_DIR={cache_directory}",
    ]
