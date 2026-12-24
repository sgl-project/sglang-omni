#!/usr/bin/env bash
set -euo pipefail
# shellcheck disable=SC1091
source omni/bin/activate
export PYTHONPATH="$PWD:$PWD/h100_audit"
export PYTEST_PLUGINS=independent
export OMNI_CI_MAX_ATTEMPTS=1
export OMNI_CI_ATTEMPT=1
unset OMNI_GPU_TRACE_ROOT OMNI_GPU_TRACE_DIR OMNI_GPU_BALANCE_MODEL
root="$RUNNER_TEMP/audit"
mkdir -p "$root/A" "$root/B"
export AUDIT_ROOT="$root"
printf '%s\n' "$GITHUB_SHA" > "$root/sha"
"$OMNI_CI_PYTHON" -m pytest tests/ --collect-only -q -m 'accelerator and not benchmark' > "$root/collect.log" || { tail -60 "$root/collect.log"; exit 1; }
clock() { "$OMNI_CI_PYTHON" -S -c 'import time; print(time.monotonic_ns())'; }
case "$GPU_TIMING_ORDER" in
  AB|BA) ;;
  *) exit 2 ;;
esac
for arm in "${GPU_TIMING_ORDER:0:1}" "${GPU_TIMING_ORDER:1:1}"; do
  export OMNI_CI_STAGE_LABEL="h100-audit-$arm"
  export AUDIT_ROOT="$root/$arm"
  unset OMNI_GPU_TRACE_ROOT OMNI_GPU_TRACE_DIR
  if [[ "$arm" == B ]]; then
    export OMNI_GPU_TRACE_ROOT="$root/trace"
    mkdir "$OMNI_GPU_TRACE_ROOT"
    cp "$root/sha" "$OMNI_GPU_TRACE_ROOT/sha"
  fi
  start=$(clock)
  bash .github/scripts/run_flaky_pytest.sh "$OMNI_CI_PYTHON" -m scripts.ci.utils.run_accelerator_unit_tests \
    --runner-module scripts.ci.utils.run_parallel_accelerator_pytest \
    --partition-model-file .github/unit_test_accelerator_durations.json
  tested=$(clock)
  if [[ "$arm" == B ]]; then
    "$OMNI_CI_PYTHON" -m scripts.ci.utils.verify_gpu_coverage "$root/trace" --mode enforce
  fi
  end=$(clock)
  printf '%s %s %s\n' "$arm" "$((tested-start))" "$((end-start))" | tee -a "$root/times_ns"
done
"$OMNI_CI_PYTHON" h100_audit/audit.py "$root"
