# SPDX-License-Identifier: Apache-2.0
"""Dataset boundary checks for the maintained VoxCPM generator."""

import json
import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest

from scripts import voxcpm_generate
from scripts.voxcpm_generate import EvaluationSample


@pytest.mark.parametrize("streaming", [True, False])
def test_streaming_rejects_invalid_audio_and_drains_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    """A valid final response must not conceal missing, unexpected or corrupted chunks."""
    dataset = tmp_path / "requests.parquet"
    output = tmp_path / "output"
    sample = {
        "sample_id": "test",
        "target_text": "Hello",
        "ref_text": "",
        "ref_audio": {"bytes": b"unused"},
    }
    parquet.write_table(arrow.Table.from_pylist([sample] * 15), dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_generate",
            "--checkpoint",
            str(tmp_path),
            "--dataset",
            str(dataset),
            "--version",
            "v2",
            "--language",
            "en",
            "--mode",
            "text",
            "--end-index",
            "15",
            "--output-directory",
            str(output),
        ]
        + (["--streaming"] if streaming else []),
    )
    engine = Mock()
    engine.outbox = Queue()
    engine.inbox = Queue()
    warmup = {"encoder_passes": 3, "samples_per_pass": 16000, "decoder_frames": 4}
    monkeypatch.setattr(
        voxcpm_generate,
        "VoxCPMEngineBuilder",
        Mock(return_value=Mock(build=Mock(return_value=engine), vae_warmup=warmup)),
    )
    audio = np.array([0.25, 0.5, 0.75], dtype=np.float32).tobytes()
    responses = (
        [[], [audio[::-1]], [audio[:4], audio[4:]], [audio[:4], audio[4:]]]
        if streaming
        else [[audio], [audio[:4], audio[4:]], [audio], []]
    )
    responses.extend([[audio[:4], audio[4:]] if streaming else [] for _ in range(3)])
    for index, chunks in enumerate(responses, 8):
        request_id = f"en-{index}-text"
        for chunk in chunks:
            engine.outbox.put(
                SimpleNamespace(
                    request_id=request_id,
                    type="stream",
                    data={
                        "audio_waveform": chunk,
                        "audio_waveform_dtype": "float32",
                        "sample_rate": (
                            16000 if index == 10 and len(chunk) == 4 else 48000
                        ),
                    },
                )
            )
        engine.outbox.put(
            SimpleNamespace(
                request_id=request_id,
                type="result",
                data=SimpleNamespace(
                    data={
                        "audio_waveform_bytes": audio,
                        "audio_waveform": audio[::-1] if index == 11 else audio,
                        "audio_waveform_shape": [2] if index == 12 else [3],
                        "audio_waveform_dtype": "float16" if index == 13 else "float32",
                        "sample_rate": 48000,
                    }
                ),
            )
        )
    assert voxcpm_generate.main() == 1
    assert json.loads((output / "vae_warmup.json").read_text()) == warmup
    records = list(map(json.loads, (output / "records.jsonl").read_text().splitlines()))
    assert [row["status"] for row in records] == ["failed"] * 6 + ["success"]
    assert all("terminal audio" in row["error"] for row in records[3:6])
    if streaming:
        assert records[-1]["chunk_samples"] == [1, 2]
    else:
        assert "chunk_samples" not in records[-1]
        assert all("unexpected stream" in row["error"] for row in records[:3])
    for record in records:
        payload = engine.inbox.get_nowait().data
        assert payload.request.params["stream"] is streaming
        assert (
            payload.request.params["max_new_tokens"] == record["requested_max_patches"]
        )
        for field in ("seed", "cfg_value", "inference_timesteps", "min_len"):
            assert payload.data["generation_kwargs"][field] == record[field]
    assert engine.inbox.empty()
    assert engine.outbox.empty()


@pytest.mark.parametrize(
    ("version", "libraries", "error"),
    [
        (92400, ["pinned/libcudnn.so.9"], "Expected cuDNN"),
        (92801, [], "Cannot verify"),
        (92801, ["pinned/libcudnn.so.9", "wheel/libcudnn_graph.so.9"], "Mixed cuDNN"),
        (92801, ["wheel/libcudnn.so.9", "wheel/libcudnn_graph.so.9"], None),
    ],
)
def test_runtime_checks_loaded_libraries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    libraries: list[str],
    error: str | None,
) -> None:
    """A reported cuDNN version alone did not exclude a mixed installation."""
    output = tmp_path / "runtime.json"
    maps = "\n".join(
        f"address r-xp offset device inode {library}" for library in libraries
    )
    monkeypatch.setattr(
        voxcpm_generate.torch.backends.cudnn, "version", lambda: version
    )
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", lambda path: True)
        patch.setattr(Path, "read_text", lambda path: maps)
        if error is None:
            voxcpm_generate.record_runtime(output, 92801)
        else:
            with pytest.raises(RuntimeError, match=error):
                voxcpm_generate.record_runtime(output, 92801)
    assert json.loads(output.read_text())["cudnn_libraries"] == libraries


@pytest.mark.parametrize("warn_only", [False, True])
def test_runtime_distinguishes_strict_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warn_only: bool
) -> None:
    """Strict determinism changed attention backends without changing cuDNN versions."""
    output = tmp_path / "runtime.json"
    monkeypatch.setattr(
        voxcpm_generate.torch, "are_deterministic_algorithms_enabled", lambda: True
    )
    monkeypatch.setattr(
        voxcpm_generate.torch,
        "is_deterministic_algorithms_warn_only_enabled",
        lambda: warn_only,
    )
    monkeypatch.setattr(voxcpm_generate.torch.backends.cudnn, "deterministic", False)
    voxcpm_generate.record_runtime(output, None)
    runtime = json.loads(output.read_text())
    assert runtime["deterministic_algorithms"] is True
    assert runtime["deterministic_warn_only"] is warn_only
    assert runtime["cudnn_deterministic"] is False


def test_runtime_records_disabled_cudnn_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabling only cuDNN attention previously left the runtime report unchanged."""
    output = tmp_path / "runtime.json"
    monkeypatch.setattr(
        voxcpm_generate.torch.backends.cuda, "cudnn_sdp_enabled", lambda: False
    )
    voxcpm_generate.record_runtime(output, None)
    assert json.loads(output.read_text())["cudnn_sdp_enabled"] is False


def test_failed_generation_records_numerical_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Distinct attention policies previously produced indistinguishable manifests."""
    dataset = tmp_path / "requests.parquet"
    output = tmp_path / "output"
    parquet.write_table(arrow.table({"sample_id": ["sample"] * 9}), dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "voxcpm_generate",
            "--checkpoint",
            str(tmp_path),
            "--dataset",
            str(dataset),
            "--version",
            "v2",
            "--language",
            "en",
            "--mode",
            "text",
            "--end-index",
            "9",
            "--output-directory",
            str(output),
        ],
    )
    monkeypatch.setenv("SGLANG_VOXCPM_STRIPED_DECODE", "1")
    monkeypatch.setenv("SGLANG_VOXCPM_USE_LOCAL_FLASH", "0")
    monkeypatch.setenv("SGLANG_VOXCPM_UNRELATED_SECRET", "hidden")
    monkeypatch.setattr(
        voxcpm_generate,
        "VoxCPMEngineBuilder",
        Mock(side_effect=RuntimeError("setup failed")),
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        voxcpm_generate.main()
    manifest = json.loads((output / "manifest.json").read_text())
    policy = manifest["requested_numerics"]
    assert policy["SGLANG_VOXCPM_STRIPED_DECODE"] == "1"
    assert policy["SGLANG_VOXCPM_USE_LOCAL_FLASH"] == "0"
    assert "SGLANG_VOXCPM_UNRELATED_SECRET" not in policy
    assert not (output / "runtime.json").exists()


@pytest.mark.parametrize(
    "row",
    [
        None,
        {"sample_id": 3, "target_text": "text"},
        {"sample_id": "id", "target_text": "text", "ref_text": "ref", "ref_audio": {}},
        {
            "sample_id": "id",
            "target_text": "text",
            "ref_text": "ref",
            "ref_audio": {"bytes": "not bytes"},
        },
    ],
)
def test_malformed_dataset_row_is_rejected(row: object) -> None:
    """Malformed identities or reference audio must not reach model execution."""
    with pytest.raises(ValueError):
        EvaluationSample(row)


def test_dataset_reference_bytes_and_text_are_preserved() -> None:
    """Parsing must not normalize text or alter the encoded reference audio."""
    sample = EvaluationSample(
        {
            "sample_id": "id",
            "target_text": " Mixed CASE! ",
            "ref_text": "Reference.",
            "ref_audio": {"bytes": b"encoded audio"},
        }
    )
    assert sample.sample_id == "id"
    assert sample.target_text == " Mixed CASE! "
    assert sample.reference_text == "Reference."
    assert sample.reference_bytes == b"encoded audio"
