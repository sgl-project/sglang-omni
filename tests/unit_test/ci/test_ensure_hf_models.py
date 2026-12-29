# SPDX-License-Identifier: Apache-2.0
"""Trusted prefetch script isolates its Python interpreter and supports pinned dataset subsets."""

import json
import os
import subprocess
import venv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PREFETCH_SCRIPT = REPO_ROOT / ".github/scripts/ensure_hf_models.sh"
POISON_SOURCE = "raise RuntimeError('untrusted workspace module imported')\n"
STUB_HF_HUB_SOURCE = """
import json
import os
from pathlib import Path

CANDOR_SUBSET_REQUIREMENTS = {
    "candor_pause_handling": (216, ("input.wav", "pause.json")),
    "candor_turn_taking": (119, ("input.wav", "turn_taking.json")),
}

def snapshot_download(repo_id, **keyword_arguments):
    record_path = os.environ.get("STUB_HF_RECORD")
    if record_path:
        with open(record_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"repo_id": repo_id, **keyword_arguments}) + "\\n")
    else:
        pass
    target_directory = Path(os.environ["STUB_HF_OUTPUT"])
    if keyword_arguments.get("local_files_only"):
        if os.environ.get("STUB_HF_RETURN_LOCAL") == "1":
            return str(target_directory)
        else:
            raise FileNotFoundError("not cached")
    else:
        pass
    for pattern in keyword_arguments.get("allow_patterns") or []:
        subset_name = pattern.split("/", 1)[0]
        subset_directory = target_directory / subset_name
        subset_directory.mkdir(parents=True, exist_ok=True)
        requirement = CANDOR_SUBSET_REQUIREMENTS.get(subset_name)
        if requirement is not None:
            expected_count, required_files = requirement
            for index in range(expected_count):
                sample_directory = subset_directory / str(index)
                sample_directory.mkdir(parents=True, exist_ok=True)
                for filename in required_files:
                    (sample_directory / filename).write_bytes(b"data")
        else:
            (subset_directory / "clip.wav").write_bytes(b"audio")
    return str(target_directory)
"""


def build_isolated_python(root: Path) -> Path:
    venv_directory = root / "trusted-python"
    venv.create(venv_directory, with_pip=False)
    site_packages = next((venv_directory / "lib").glob("python*/site-packages"))
    (site_packages / "huggingface_hub.py").write_text(STUB_HF_HUB_SOURCE)
    return venv_directory / "bin" / "python3"


def test_python_mode_ignores_workspace_and_pythonpath_poison(tmp_path: Path) -> None:
    trusted_python = build_isolated_python(tmp_path)
    workspace_directory = tmp_path / "untrusted-workspace"
    workspace_directory.mkdir()
    (workspace_directory / "huggingface_hub.py").write_text(POISON_SOURCE)
    pythonpath_directory = tmp_path / "untrusted-pythonpath"
    pythonpath_directory.mkdir()
    (pythonpath_directory / "huggingface_hub.py").write_text(POISON_SOURCE)
    model_directory = tmp_path / "cached-model"
    model_directory.mkdir()
    (model_directory / "config.json").write_text("{}")
    (model_directory / "model.safetensors").write_bytes(b"weights")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(pythonpath_directory)
    environment.pop("OMNI_CI_CPUSET", None)

    result = subprocess.run(
        [
            "bash",
            str(PREFETCH_SCRIPT),
            "--python",
            str(trusted_python),
            str(model_directory),
        ],
        cwd=workspace_directory,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK local path: {model_directory}" in result.stdout


def test_python_mode_rejects_missing_interpreter(tmp_path: Path) -> None:
    missing_python = tmp_path / "does-not-exist" / "python3"
    environment = dict(os.environ)
    environment.pop("OMNI_CI_CPUSET", None)

    result = subprocess.run(
        [
            "bash",
            str(PREFETCH_SCRIPT),
            "--python",
            str(missing_python),
            "org/model",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "missing or not executable" in result.stderr


def test_python_mode_rejects_relative_or_workspace_interpreter(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace_python = build_isolated_python(workspace)
    environment = dict(os.environ)
    environment["GITHUB_WORKSPACE"] = str(workspace)
    environment.pop("OMNI_CI_CPUSET", None)

    relative_result = subprocess.run(
        [
            "bash",
            str(PREFETCH_SCRIPT),
            "--python",
            "trusted-python/bin/python3",
            "org/model",
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    workspace_result = subprocess.run(
        ["bash", str(PREFETCH_SCRIPT), "--python", str(workspace_python), "org/model"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert relative_result.returncode != 0
    assert "absolute path" in relative_result.stderr
    assert workspace_result.returncode != 0
    assert "untrusted directory" in workspace_result.stderr


def test_dataset_spec_downloads_requested_subsets_with_token(tmp_path: Path) -> None:
    trusted_python = build_isolated_python(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    record_path = tmp_path / "downloads.jsonl"
    output_directory = tmp_path / "dataset-cache"
    environment = dict(os.environ)
    environment["HF_TOKEN"] = "token-for-test"
    environment["STUB_HF_RECORD"] = str(record_path)
    environment["STUB_HF_OUTPUT"] = str(output_directory)
    environment.pop("OMNI_CI_CPUSET", None)
    dataset_spec = "dataset:betterup/candor-full-duplex-bench@rev123:candor_pause_handling/*,candor_turn_taking/*"

    result = subprocess.run(
        [
            "bash",
            str(PREFETCH_SCRIPT),
            "--python",
            str(trusted_python),
            dataset_spec,
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in record_path.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert calls[1]["repo_id"] == "betterup/candor-full-duplex-bench"
    assert calls[1]["repo_type"] == "dataset"
    assert calls[1]["revision"] == "rev123"
    assert calls[1]["allow_patterns"] == [
        "candor_pause_handling/*",
        "candor_turn_taking/*",
    ]
    assert calls[1]["token"] == "token-for-test"


def test_dataset_spec_redownloads_when_candor_cache_lacks_audio_or_samples(
    tmp_path: Path,
) -> None:
    trusted_python = build_isolated_python(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    record_path = tmp_path / "downloads.jsonl"
    output_directory = tmp_path / "dataset-cache"
    partial_pause = output_directory / "candor_pause_handling" / "0"
    partial_pause.mkdir(parents=True)
    (partial_pause / "pause.json").write_text("[]", encoding="utf-8")
    partial_turn = output_directory / "candor_turn_taking" / "0"
    partial_turn.mkdir(parents=True)
    (partial_turn / "turn_taking.json").write_text("[]", encoding="utf-8")
    environment = dict(os.environ)
    environment["HF_TOKEN"] = "token-for-test"
    environment["STUB_HF_RECORD"] = str(record_path)
    environment["STUB_HF_OUTPUT"] = str(output_directory)
    environment["STUB_HF_RETURN_LOCAL"] = "1"
    environment.pop("OMNI_CI_CPUSET", None)
    dataset_spec = "dataset:betterup/candor-full-duplex-bench@rev123:candor_pause_handling/*,candor_turn_taking/*"

    result = subprocess.run(
        [
            "bash",
            str(PREFETCH_SCRIPT),
            "--python",
            str(trusted_python),
            dataset_spec,
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in record_path.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert "local_files_only" not in calls[1]
    assert (output_directory / "candor_pause_handling" / "215" / "input.wav").is_file()
    assert (output_directory / "candor_turn_taking" / "118" / "input.wav").is_file()
