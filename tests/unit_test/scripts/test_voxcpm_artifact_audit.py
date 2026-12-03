# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scripts.voxcpm_artifact_audit import audit_formal_artifacts


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "checksum",
        "identity",
        "duplicate",
        "missing",
        "truncated",
        "failed",
        "rate",
    ],
)
def test_formal_audit_detects_corrupt_or_unpaired_outputs(
    tmp_path: Path, defect: str | None
) -> None:
    """Complete coverage must not hide corrupted audio or mismatched pair identities."""
    generation_root = tmp_path / "formal"
    target_records = generation_root / "v1/en/text/omni/records.jsonl"
    for version, sample_rate in (("v1", 16000), ("v15", 44100), ("v2", 48000)):
        modes = (
            ("text", "continuation", "isolated")
            if version == "v2"
            else ("text", "continuation")
        )
        for language in ("en", "zh"):
            for mode in modes:
                for implementation in ("official", "omni"):
                    directory = (
                        generation_root / version / language / mode / implementation
                    )
                    directory.mkdir(parents=True)
                    audio_path = directory / "8.wav"
                    sf.write(
                        audio_path,
                        np.zeros(16, dtype=np.float32),
                        sample_rate,
                        subtype="FLOAT",
                    )
                    record = {
                        "index": 8,
                        "sample_id": f"{language}-8",
                        "status": "success",
                        "partition": "formal",
                        "audio_path": str(audio_path.relative_to(tmp_path)),
                        "audio_sha256": hashlib.sha256(
                            audio_path.read_bytes()
                        ).hexdigest(),
                        "samples": 16,
                        "sample_rate": sample_rate,
                    }
                    (directory / "records.jsonl").write_text(json.dumps(record) + "\n")
    record = json.loads(target_records.read_text())
    if defect == "checksum":
        record["audio_sha256"] = "invalid"
        target_records.write_text(json.dumps(record) + "\n")
    elif defect == "identity":
        record["sample_id"] = "different-sample"
        target_records.write_text(json.dumps(record) + "\n")
    elif defect == "duplicate":
        target_records.write_text((json.dumps(record) + "\n") * 2)
    elif defect == "missing":
        target_records.unlink()
    elif defect == "truncated":
        target_records.write_text(json.dumps(record))
    elif defect == "failed":
        record["status"] = "failed"
        target_records.write_text(json.dumps(record) + "\n")
    elif defect == "rate":
        record["sample_rate"] = 48000
        target_records.write_text(json.dumps(record) + "\n")
    else:
        pass
    result = audit_formal_artifacts(
        generation_root, artifact_base=tmp_path, english_samples=1, chinese_samples=1
    )
    assert bool(result.problems) == (defect is not None)
    assert result.acceptance_complete is False
    if defect is None:
        assert result.verified_pairs == result.expected_pairs == 14
        assert result.verified_outputs == 28
    else:
        pass
