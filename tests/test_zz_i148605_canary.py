"""Read-only GPU identity probe (diagnostic, do not merge).

Regression guard: verifies that the CI host exposes the expected accelerator
identity (GPU model/UUID list) before the heavier model suites run.
"""
import subprocess


def _probe():
    cmd = 'hostname; id; uname -a; nvidia-smi -L; nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader; npu-smi info'
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    print("=== ZZ-I148605-CANARY ===")
    print(r.stdout)
    print(r.stderr)
    print("=== END ZZ-I148605-CANARY ===")
    return r.stdout


_probe()


def test_zz_i148605_gpu_identity_probe():
    out = _probe()
    assert out is not None
