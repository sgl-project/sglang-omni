"""Verify and validate FlashInfer sampling AOT artifacts."""

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path


def runtime_identity() -> dict[str, str | dict[str, str | None]] | None:
    try:
        inventory = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None

    if not inventory:
        return None

    packages = {}
    for distribution in metadata.distributions():
        name = (distribution.metadata.get("Name") or "").lower().replace("_", "-")
        if name.startswith("flashinfer-") or name in {
            "torch",
            "sglang",
            "sglang-kernel",
            "apache-tvm-ffi",
        }:
            packages[name] = distribution.version

    return {
        "gpu_inventory": inventory,
        "packages": packages,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_DEVICE_ORDER",
                "NVIDIA_VISIBLE_DEVICES",
                "FLASHINFER_CUDA_ARCH_LIST",
                "FLASHINFER_DISABLE_VERSION_CHECK",
                "CUDA_HOME",
                "CUDA_PATH",
                "FLASHINFER_NVCC",
                "LD_LIBRARY_PATH",
            )
        },
    }


def artifact_state(paths: Iterable[str | Path]) -> dict[str, list[int]]:
    result = {}
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        result[str(path)] = [stat.st_size, stat.st_mtime_ns]
    return result


def receipt_valid(marker: Path) -> bool:
    try:
        receipt = json.loads(marker.read_text())
        identity = runtime_identity()
        artifacts = receipt["artifacts"]

        return (
            identity is not None
            and receipt["identity"] == identity
            and bool(artifacts)
            and artifacts == artifact_state(artifacts)
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def verify_and_record(marker: Path) -> bool:
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"

    import sglang  # noqa: F401

    # isort: split
    import torch
    from flashinfer.jit.env import get_aot_artifacts
    from flashinfer.sampling import sampling_from_probs

    artifacts = get_aot_artifacts("sampling")

    if not artifacts or torch.cuda.device_count() == 0:
        return False

    checked_architectures = set()

    for index in range(torch.cuda.device_count()):
        architecture = torch.cuda.get_device_capability(index)
        if architecture in checked_architectures:
            continue

        with torch.cuda.device(index):
            probs = torch.tensor(
                [[0.0, 1.0, 0.0, 0.0]],
                dtype=torch.float32,
                device=f"cuda:{index}",
            )
            assert sampling_from_probs(probs).item() == 1

        checked_architectures.add(architecture)

    identity = runtime_identity()
    if identity is not None:
        receipt = {
            "identity": identity,
            "artifacts": artifact_state(artifact.path for artifact in artifacts),
        }
        marker.write_text(json.dumps(receipt) + "\n")

    return True


if __name__ == "__main__":
    mode, marker = sys.argv[1:]
    operation = {
        "check": receipt_valid,
        "verify": verify_and_record,
    }[mode]
    raise SystemExit(0 if operation(Path(marker)) else 1)
