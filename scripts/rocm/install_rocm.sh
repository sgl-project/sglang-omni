#!/usr/bin/env bash
# Install sglang-omni against a pre-installed AMD ROCm stack: swap in
# pyproject_rocm.toml so the default CUDA pyproject.toml never clobbers a
# working ROCm PyTorch / SGLang environment.
#
# Usage:
#   scripts/rocm/install_rocm.sh                      # editable install
#   scripts/rocm/install_rocm.sh --extras audar-tts   # include optional extra
#   scripts/rocm/install_rocm.sh --no-editable        # non-editable install
#   scripts/rocm/install_rocm.sh --installer uv       # force uv instead of auto
#   scripts/rocm/install_rocm.sh --skip-device-check  # metadata-only preflight
#   scripts/rocm/install_rocm.sh --check              # dry-run: show commands
#
# Never deletes your pyproject.toml: it is backed up and restored on exit.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYPROJECT="${REPO_ROOT}/pyproject.toml"
PYPROJECT_ROCM="${REPO_ROOT}/pyproject_rocm.toml"
BACKUP="${REPO_ROOT}/.pyproject.rocm.bak"
BACKUP_TMP="${BACKUP}.tmp"
LOCK="${REPO_ROOT}/.pyproject.rocm.lock"
SGLANG_SUPPORTED_RELEASE="1.0.0"

EDITABLE="-e"
CHECK_ONLY=0
SKIP_DEVICE_CHECK=0
INSTALLER_MODE="auto"
RESOLVED_INSTALLER=""
EXTRAS=""
TARGET="."
PYBIN="${PYTHON:-python}"
INSTALL_CMD=()

usage() {
  cat <<'EOF'
Usage: scripts/rocm/install_rocm.sh [OPTIONS]

Install sglang-omni against an existing AMD ROCm PyTorch and SGLang stack.
Prerequisites are checked before swapping pyproject_rocm.toml and installing.

Options:
  --extras NAME[,NAME]  Install optional extras declared in pyproject_rocm.toml.
  --no-editable         Perform a non-editable installation.
  --installer MODE      Package installer to use: auto (default), pip, or uv.
  --skip-device-check   Check package metadata only (no /dev/kfd or HIP import).
  --check               Check prerequisites and show commands without installing.
  -h, --help            Show this help message.

Environment:
  PYTHON                Python executable to install into (default: python).
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --no-editable)
        EDITABLE=""
        shift
        ;;
      --check)
        CHECK_ONLY=1
        shift
        ;;
      --skip-device-check)
        SKIP_DEVICE_CHECK=1
        shift
        ;;
      --extras)
        if [[ $# -lt 2 || -z "${2:-}" ]]; then
          echo "ERROR: --extras requires a non-empty value" >&2
          exit 2
        fi
        EXTRAS="$2"
        shift 2
        ;;
      --installer)
        if [[ $# -lt 2 || -z "${2:-}" ]]; then
          echo "ERROR: --installer requires one of: auto, pip, uv" >&2
          exit 2
        fi
        case "$2" in
          auto|pip|uv) INSTALLER_MODE="$2" ;;
          *)
            echo "ERROR: unsupported --installer '$2'; choose auto, pip, or uv" >&2
            exit 2
            ;;
        esac
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "ERROR: unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done
}

configure_install() {
  # Resolve relative PYTHON paths (e.g. PYTHON=.venv/bin/python) to an absolute
  # path while preserving virtualenv symlinks so checks run after `cd /` work.
  if [[ "${PYBIN}" == */* && "${PYBIN}" != /* ]]; then
    PYBIN="$(cd "$(dirname "${PYBIN}")" && pwd)/$(basename "${PYBIN}")"
  fi

  [[ -f "${PYPROJECT_ROCM}" ]] || {
    echo "ERROR: ${PYPROJECT_ROCM} not found" >&2
    exit 1
  }

  if [[ -n "${EXTRAS}" ]]; then
    "${PYBIN}" - "${PYPROJECT_ROCM}" "${EXTRAS}" <<'PY' || exit 2
import sys
import tomllib
from pathlib import Path

manifest = tomllib.loads(Path(sys.argv[1]).read_text())
optional_dependencies = manifest.get("project", {}).get("optional-dependencies", {})
valid_extras = sorted(optional_dependencies.keys())
requested = [item.strip() for item in sys.argv[2].split(",")]
invalid = [item for item in requested if not item or item not in optional_dependencies]
if invalid:
    choices = ", ".join(valid_extras) if valid_extras else "none"
    print(
        f"ERROR: unsupported extra(s) {invalid!r}; "
        f"available in pyproject_rocm.toml: {choices}",
        file=sys.stderr,
    )
    sys.exit(2)
PY
    TARGET=".[${EXTRAS}]"
  fi

  case "${INSTALLER_MODE}" in
    auto)
      if "${PYBIN}" -m pip --version >/dev/null 2>&1; then
        RESOLVED_INSTALLER="pip"
      elif command -v uv >/dev/null 2>&1; then
        RESOLVED_INSTALLER="uv"
      else
        echo "ERROR: neither '${PYBIN} -m pip' nor 'uv' is available." >&2
        exit 1
      fi
      ;;
    pip)
      if ! "${PYBIN}" -m pip --version >/dev/null 2>&1; then
        echo "ERROR: --installer pip requested, but '${PYBIN} -m pip' is not available." >&2
        exit 1
      fi
      RESOLVED_INSTALLER="pip"
      ;;
    uv)
      if ! command -v uv >/dev/null 2>&1; then
        echo "ERROR: --installer uv requested, but 'uv' is not on PATH." >&2
        exit 1
      fi
      RESOLVED_INSTALLER="uv"
      ;;
  esac

  if [[ "${RESOLVED_INSTALLER}" == "uv" ]]; then
    INSTALL_CMD=(uv pip install --python "${PYBIN}")
  else
    INSTALL_CMD=("${PYBIN}" -m pip install)
  fi
  if [[ -n "${EDITABLE}" ]]; then
    INSTALL_CMD+=("${EDITABLE}")
  fi
  INSTALL_CMD+=("${TARGET}" --no-build-isolation)
}

print_summary() {
  echo "=== sglang-omni AMD ROCm install ==="
  echo "  repo:        ${REPO_ROOT}"
  echo "  python:      $("${PYBIN}" -c 'import sys; print(sys.executable)')"
  echo "  installer:   ${RESOLVED_INSTALLER}"
  echo "  target:      ${TARGET}"
  echo "  editable:    $([[ -n "${EDITABLE}" ]] && echo yes || echo no)"
}

check_build_backend() {
  local upgrade_hint
  if [[ "${RESOLVED_INSTALLER}" == "uv" ]]; then
    upgrade_hint="uv pip install --python ${PYBIN} -U 'packaging>=24.2' 'setuptools>=77.0.0' wheel"
  else
    upgrade_hint="${PYBIN} -m pip install -U 'packaging>=24.2' 'setuptools>=77.0.0' wheel"
  fi

  # --no-build-isolation uses the target environment's setuptools and packaging
  # directly; validate PEP 639 license metadata and PEP 660 editable hooks up front.
  SGLANG_OMNI_UPGRADE_HINT="${upgrade_hint}" "${PYBIN}" - <<'PY' || exit 1
import os
import sys

if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    found = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    sys.exit(
        f"ERROR: Python {found} is unsupported; pyproject_rocm.toml requires "
        "Python >=3.11,<3.13."
    )

hint = os.environ["SGLANG_OMNI_UPGRADE_HINT"]

try:
    import packaging
    import packaging.licenses  # noqa: F401
    from packaging.version import Version
except ImportError:
    sys.exit(
        "ERROR: packaging>=24.2 is required to validate PEP 639 license metadata.\n"
        f"Run: {hint}"
    )

if Version(packaging.__version__) < Version("24.2"):
    sys.exit(
        f"ERROR: packaging {packaging.__version__} is too old (need >=24.2).\n"
        f"Run: {hint}"
    )

try:
    import setuptools
    import setuptools.build_meta
except ImportError:
    sys.exit(
        "ERROR: setuptools>=77.0.0 is required with --no-build-isolation.\n"
        f"Run: {hint}"
    )

version = tuple(
    int("".join(char for char in part if char.isdigit()) or 0)
    for part in setuptools.__version__.split(".")[:2]
)
if version < (77, 0):
    sys.exit(
        f"ERROR: setuptools {setuptools.__version__} is too old: pyproject_rocm.toml "
        "uses PEP 639 license fields, which setuptools<77 rejects.\n"
        f"Run: {hint}"
    )
if not hasattr(setuptools.build_meta, "build_editable"):
    sys.exit(
        f"ERROR: setuptools {setuptools.__version__} lacks PEP 660 build_editable support.\n"
        f"Run: {hint}"
    )
PY
}

check_sglang_version() {
  local supported_line="${SGLANG_SUPPORTED_RELEASE} release line"
  local installed_version="not installed"

  if ! installed_version="$("${PYBIN}" -c 'from importlib.metadata import version; print(version("sglang"))' 2>/dev/null)"; then
    {
      echo "ERROR: SGLang version check failed."
      echo "  supported: ${supported_line}"
      echo "  installed: not installed"
      echo "Install SGLang v${SGLANG_SUPPORTED_RELEASE} for AMD ROCm first (for example,"
      echo "from a lmsysorg/sglang ROCm image or from source using python/pyproject_other.toml"
      echo "with the all_hip extra and python/sglang/kernels/aot/setup_rocm.py)."
    } >&2
    return 1
  fi

  if ! "${PYBIN}" - "${installed_version}" "${SGLANG_SUPPORTED_RELEASE}" <<'PY'
import sys

try:
    from packaging.version import InvalidVersion, Version
except ImportError:
    from pip._vendor.packaging.version import InvalidVersion, Version

try:
    installed = Version(sys.argv[1]).release
except InvalidVersion:
    raise SystemExit(1)

supported = Version(sys.argv[2]).release
raise SystemExit(0 if installed[: len(supported)] == supported else 1)
PY
  then
    {
      echo "ERROR: SGLang version check failed."
      echo "  supported: ${supported_line}"
      echo "  installed: ${installed_version}"
      echo "Install SGLang v${SGLANG_SUPPORTED_RELEASE} for AMD ROCm first."
    } >&2
    return 1
  fi

  echo "  sglang:      ${installed_version}"
}

precheck() {
  check_build_backend
  check_sglang_version

  SGLANG_OMNI_SKIP_ROCM_DEVICE_CHECK="${SKIP_DEVICE_CHECK}" "${PYBIN}" - <<'PY'
import os
import sys
from importlib.metadata import PackageNotFoundError, version

errors = []

if os.environ["SGLANG_OMNI_SKIP_ROCM_DEVICE_CHECK"] == "1":
    try:
        torch_version = version("torch")
        print(f"  torch:       {torch_version}")
        if "+cu" in torch_version:
            errors.append(
                f"torch {torch_version} is an NVIDIA CUDA build, not a ROCm build"
            )
    except PackageNotFoundError:
        errors.append("torch is not installed")

    sgl_kernel_version = None
    for dist_name in ("sglang-kernel", "sgl-kernel"):
        try:
            sgl_kernel_version = version(dist_name)
            print(f"  sgl-kernel:  {sgl_kernel_version} ({dist_name})")
            break
        except PackageNotFoundError:
            pass
    if sgl_kernel_version is None:
        errors.append(
            "sglang-kernel (sgl_kernel) is not installed; SGLang on ROCm requires "
            "sgl_kernel (build via python/sglang/kernels/aot/setup_rocm.py or use "
            "a lmsysorg/sglang ROCm image)"
        )

    aiter_version = None
    for dist_name in ("aiter", "amd-aiter"):
        try:
            aiter_version = version(dist_name)
            print(f"  aiter:       {aiter_version} ({dist_name})")
            break
        except PackageNotFoundError:
            pass
    if aiter_version is None:
        errors.append(
            "aiter is not installed; SGLang and SGLang-Omni on ROCm require aiter "
            "(install from ROCm/aiter or use a lmsysorg/sglang ROCm image)"
        )

    if errors:
        print("\nERROR: " + "; ".join(errors), file=sys.stderr)
        sys.exit(1)
    print("  ROCm health: skipped (--skip-device-check; metadata only)")
    sys.exit(0)

try:
    import torch
except ImportError:
    errors.append(
        "torch is not installed. Install a ROCm PyTorch build matching your host ROCm "
        "version (e.g. --index-url https://download.pytorch.org/whl/rocm7.0) or use a "
        "lmsysorg/sglang ROCm image."
    )
    torch = None

if torch is not None:
    hip_version = getattr(torch.version, "hip", None)
    print(f"  torch:       {torch.__version__} (hip: {hip_version})")
    if not hip_version:
        errors.append(
            f"torch {torch.__version__} is not a ROCm build (torch.version.hip is None). "
            "Install a ROCm-enabled PyTorch wheel before running this script."
        )
    else:
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() returned False")
            device_count = torch.cuda.device_count()
            if device_count < 1:
                raise RuntimeError(f"torch.cuda.device_count() returned {device_count}")
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", "unknown")
            print(f"  ROCm GPUs:   {device_count} ({props.name}, {arch})")
        except Exception as exc:
            errors.append(f"ROCm device check failed: {exc}")

try:
    import sgl_kernel

    print(f"  sgl-kernel:  {getattr(sgl_kernel, '__version__', 'installed')}")
except ImportError:
    errors.append(
        "sgl_kernel is not installed. SGLang on ROCm requires sgl_kernel; install "
        "it from a lmsysorg/sglang ROCm image or build python/sglang/kernels/aot/setup_rocm.py."
    )

try:
    import aiter

    print(f"  aiter:       {getattr(aiter, '__version__', 'installed')}")
except ImportError:
    errors.append(
        "aiter is not installed. SGLang and SGLang-Omni on ROCm require aiter; "
        "install it from a lmsysorg/sglang ROCm image or ROCm/aiter (JIT mode)."
    )

if errors:
    print("\nERROR: AMD ROCm prerequisites are missing or incompatible.", file=sys.stderr)
    for error in errors:
        print(f"  - {error}", file=sys.stderr)
    sys.exit(1)
PY
}

print_install_command() {
  printf '%q ' "${INSTALL_CMD[@]}"
  printf '\n'
}

acquire_lock() {
  if ! command -v flock >/dev/null 2>&1; then
    echo "ERROR: flock is required to serialize the pyproject swap" >&2
    exit 1
  fi
  exec 9>"${LOCK}" || {
    echo "ERROR: cannot open lock ${LOCK}" >&2
    exit 1
  }
  if ! flock -n 9; then
    echo "ERROR: another ${0##*/} holds ${LOCK}; wait for it to finish" >&2
    exit 1
  fi
}

check_stale_backup() {
  if [[ -e "${BACKUP}" ]]; then
    {
      echo "ERROR: leftover backup found: ${BACKUP}"
      echo
      echo "A previous run was interrupted after swapping pyproject.toml, so that"
      echo "backup is the only copy of your original manifest. Restore it first:"
      echo
      echo "  cp ${BACKUP} ${PYPROJECT} && rm ${BACKUP}"
      echo
      echo "Then re-run this script."
    } >&2
    exit 1
  fi

  # A SIGKILL during the staging copy can leave this file behind before the
  # atomic rename. Holding the lock makes discarding it safe.
  rm -f "${BACKUP_TMP}"
}

show_dry_run() {
  echo
  echo "[--check] would run:"
  echo "  cp pyproject.toml .pyproject.rocm.bak"
  echo "  cp pyproject_rocm.toml pyproject.toml"
  printf '  '
  print_install_command
  echo "  # then restore pyproject.toml from backup"
}

restore() {
  rm -f "${BACKUP_TMP}"

  if [[ -f "${BACKUP}" ]]; then
    cp -f "${BACKUP}" "${PYPROJECT}"
    rm -f "${BACKUP}"
    echo "restored original pyproject.toml"
  fi

  rm -rf \
    "${REPO_ROOT}/sglang_omni.egg-info" \
    "${REPO_ROOT}/build" \
    2>/dev/null || true
}

install_project() {
  trap restore EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  # Stage the backup separately so an interrupted copy can never become the
  # authoritative backup used by restore(). The same-directory rename is atomic.
  cp -f "${PYPROJECT}" "${BACKUP_TMP}"
  mv -f "${BACKUP_TMP}" "${BACKUP}"
  cp -f "${PYPROJECT_ROCM}" "${PYPROJECT}"
  echo "swapped in pyproject_rocm.toml"

  printf '>>> '
  print_install_command
  "${INSTALL_CMD[@]}"

  restore
  trap - EXIT INT TERM
}

verify_install() {
  local verify_rc=0

  echo
  echo "=== verifying install ==="
  if (cd / && "${PYBIN}" -c "import sglang_omni" 2>/dev/null); then
    echo "  [ok] import sglang_omni works from outside the repo"
  else
    echo "  [FAIL] import sglang_omni does NOT work outside the repo (editable .pth missing)"
    verify_rc=1
  fi

  local installed_omni_version=""
  if installed_omni_version="$("${PYBIN}" -c 'from importlib.metadata import version; print(version("sglang-omni"))' 2>/dev/null)"; then
    echo "  [ok] sglang-omni installed: ${installed_omni_version}"
  else
    echo "  [FAIL] sglang-omni package metadata not found"
    verify_rc=1
  fi

  local py_bin_dir
  py_bin_dir="$(dirname "$("${PYBIN}" -c 'import sys; print(sys.executable)')")"
  if command -v sgl-omni >/dev/null 2>&1 || [[ -x "${py_bin_dir}/sgl-omni" ]]; then
    echo "  [ok] sgl-omni console script present"
  else
    echo "  [warn] sgl-omni not on PATH (check ${py_bin_dir})"
  fi

  if [[ "${SKIP_DEVICE_CHECK}" -eq 1 ]]; then
    if "${PYBIN}" -c 'from importlib.metadata import version; assert "+cu" not in version("torch")' 2>/dev/null; then
      echo "  [ok] torch remains non-CUDA (--skip-device-check)"
    else
      echo "  [FAIL] torch was replaced with a CUDA build during installation"
      verify_rc=1
    fi
  else
    if "${PYBIN}" -c 'import torch; assert torch.version.hip' 2>/dev/null; then
      echo "  [ok] torch remains ROCm-enabled"
    else
      echo "  [FAIL] torch is no longer ROCm-enabled (torch.version.hip is missing)"
      verify_rc=1
    fi
  fi

  if [[ "${verify_rc}" -ne 0 ]]; then
    echo
    echo "INSTALL VERIFICATION FAILED. Review the installer output above." >&2
    return 1
  fi
}

main() {
  parse_args "$@"
  configure_install
  print_summary
  precheck
  acquire_lock
  check_stale_backup

  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    show_dry_run
    return
  fi

  install_project
  verify_install

  echo
  echo "=== done. Next: ==="
  echo "  sgl-omni serve --model-path <model-path> --port 8000"
}

main "$@"
