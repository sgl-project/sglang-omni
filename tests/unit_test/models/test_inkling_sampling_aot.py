# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from examples.streaming_cascade import inkling_sampling_aot


@pytest.mark.parametrize(
    "identity_change, artifact_change, expected",
    [
        ("unchanged", "unchanged", True),
        ("gpu", "unchanged", False),
        ("package", "unchanged", False),
        ("unchanged", "removed", False),
        ("unchanged", "modified", False),
        ("unavailable", "unchanged", False),
    ],
)
def test_receipt_validates_runtime_and_artifact_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity_change: str,
    artifact_change: str,
    expected: bool,
) -> None:
    artifact = tmp_path / "sampling_aot.so"
    artifact.write_bytes(b"sampling artifact")
    marker = tmp_path / ".flashinfer-sampling-aot.json"
    identity = {
        "gpu_inventory": "GPU-0, 9.0, 570.0",
        "packages": {"flashinfer-python": "0.7.4"},
        "environment": {"CUDA_VISIBLE_DEVICES": "0"},
    }
    monkeypatch.setattr(inkling_sampling_aot, "runtime_identity", lambda: identity)
    marker.write_text(
        json.dumps(
            {
                "identity": identity,
                "artifacts": inkling_sampling_aot.artifact_state([artifact]),
            }
        )
    )

    if identity_change == "gpu":
        identity["gpu_inventory"] = "GPU-1, 9.0, 570.0"
    elif identity_change == "package":
        identity["packages"]["flashinfer-python"] = "0.7.5"
    elif identity_change == "unavailable":
        monkeypatch.setattr(inkling_sampling_aot, "runtime_identity", lambda: None)
    else:
        pass

    if artifact_change == "removed":
        artifact.unlink()
    elif artifact_change == "modified":
        artifact.write_bytes(b"different sampling artifact")
    else:
        pass

    assert inkling_sampling_aot.receipt_valid(marker) is expected
