# SPDX-License-Identifier: Apache-2.0
"""Exercise scoring asset publication and reuse across CI jobs."""

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import ModuleType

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
    (tmp_path / ".complete").unlink()
    scoring_assets.prepare_checkpoints(tmp_path)
    assert downloads == [*CHECKPOINT_PAYLOADS, "wavlm_large.pt"]
    for filename, contents in CHECKPOINT_PAYLOADS.items():
        assert (tmp_path / filename).read_bytes() == contents
    for marker, contents in scoring_assets.scoring_markers().items():
        assert (tmp_path / marker).read_text() == contents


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
    github_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), str(tmp_path)])

    with pytest.raises(ValueError, match=r"Size mismatch.*wavlm_large\.pt"):
        scoring_assets.main()

    cache_directory = tmp_path / scoring_assets.CACHE_VERSION
    assert not github_output.exists()
    assert not (cache_directory / "wavlm_large.pt").exists()
    assert not (cache_directory / ".complete").exists()
    assert not (cache_directory / ".downloads/wavlm_large.pt").exists()


def test_verify_scoring_cache_wiring() -> None:
    parent = yaml.safe_load((WORKFLOW_DIRECTORY / "omni-ci.yaml").read_text())["jobs"]
    prefetch = parent["prefetch-weights"]
    read_write_mount = "/data/cache/omni-scoring-assets:/opt/omni-scoring-assets"
    assert read_write_mount in prefetch["container"]["options"].split()
    steps = {step["name"]: step for step in prefetch["steps"]}
    checkout = steps["Checkout trusted prefetch scripts"]
    scoring = steps["Ensure WavLM and UTMOS checkpoints"]
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert ".github/scripts/ci_scoring_assets.py" in checkout["with"]["sparse-checkout"]
    assert "HF_TOKEN" not in scoring["env"]
    assert scoring["continue-on-error"] is True
    assert (
        prefetch["outputs"]["scoring_cache_path"]
        == "${{ steps.scoring_assets.outputs.cache_path }}"
    )
    assert (
        parent["setup"]["outputs"]["scoring_cache_path"]
        == "${{ needs.prefetch-weights.outputs.scoring_cache_path }}"
    )

    for workflow_job, benchmark_jobs in {
        "tts-ci": ("seedtts",),
        "qwen3-omni-ci": ("stage-2-tts",),
        "mps-ci": ("stage-1-mps-nonstream",),
        "duplex-ci": ("full-duplex", "turn-based", "cascaded"),
    }.items():
        caller = parent[workflow_job]
        assert caller["needs"] == ["preflight", "setup", "pr-test"]
        assert (
            caller["with"]["scoring_cache_path"]
            == "${{ needs.setup.outputs.scoring_cache_path }}"
        )
        workflow = yaml.safe_load(
            (WORKFLOW_DIRECTORY / Path(caller["uses"]).name).read_text()
        )
        for job_name in benchmark_jobs:
            benchmark = workflow["jobs"][job_name]
            assert f"{read_write_mount}:ro" in benchmark["container"]["options"].split()
            assert (
                benchmark["env"]["SEEDTTS_SIM_CACHE_DIR"]
                == benchmark["env"]["UTMOS_CACHE_DIR"]
                == "${{ inputs.scoring_cache_path }}"
            )
            step_names = [step.get("name") for step in benchmark["steps"]]
            assert step_names.index(
                "Require prefetched scoring checkpoints"
            ) < step_names.index("Checkout code")
            assert "Prepare speaker similarity assets" not in step_names
