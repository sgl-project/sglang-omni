#!/usr/bin/env bash
# One sequential uninstrumented/instrumented accelerator pair. Verification stays outside the retry wrapper.
set -euo pipefail

if [[ "${1:-}" != "--" ]]; then
  echo "::error::usage: run_gpu_timing_ab.sh -- <accelerator command>" >&2
  exit 2
fi
shift
if [[ "$#" -eq 0 ]]; then
  echo "::error::accelerator command is required" >&2
  exit 2
fi

order="${GPU_TIMING_ORDER:?GPU_TIMING_ORDER is required}"
mode="${GPU_COVERAGE_MODE:?GPU_COVERAGE_MODE is required}"
checkout_sha="${GITHUB_SHA:?GITHUB_SHA is required}"
runner_temp="${RUNNER_TEMP:?RUNNER_TEMP is required}"
run_id="${GITHUB_RUN_ID:?GITHUB_RUN_ID is required}"
run_attempt="${GITHUB_RUN_ATTEMPT:?GITHUB_RUN_ATTEMPT is required}"

case "${order}" in
  AB)
    first_arm="A"
    second_arm="B"
    ;;
  BA)
    first_arm="B"
    second_arm="A"
    ;;
  *)
    echo "::error::GPU_TIMING_ORDER must be AB or BA; got '${order}'" >&2
    exit 2
    ;;
esac
case "${mode}" in
  record | enforce) ;;
  *)
    echo "::error::GPU_COVERAGE_MODE must be record or enforce; got '${mode}'" >&2
    exit 2
    ;;
esac

accelerator_command=("$@")
trace_root="${runner_temp}/gpu-coverage-${run_id}-${run_attempt}"

record_line() {
  printf '%s\n' "$1"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    printf '%s\n' "$1" >> "${GITHUB_STEP_SUMMARY}"
  fi
}

record_line "gpu timing order=${order} sha=${checkout_sha}"

measure_arm() {
  local arm_name="$1"
  shift
  local started_seconds=${SECONDS}
  local verification_seconds=0
  local wrapper_status=0
  unset OMNI_GPU_TRACE_ROOT
  unset OMNI_GPU_TRACE_DIR
  if [[ "${arm_name}" == "B" ]]; then
    export OMNI_GPU_TRACE_ROOT="${trace_root}"
    mkdir -p "${runner_temp}"
    mkdir "${OMNI_GPU_TRACE_ROOT}"
    if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
      echo "trace_started=true" >> "$GITHUB_OUTPUT"
    fi
    printf '%s\n' "${checkout_sha}" > "${OMNI_GPU_TRACE_ROOT}/sha"
  fi
  export OMNI_CI_MAX_ATTEMPTS=1
  export OMNI_CI_STAGE_LABEL="gpu-timing-${arm_name}"
  bash .github/scripts/run_flaky_pytest.sh "$@" || wrapper_status=$?
  if [[ "${wrapper_status}" -eq 0 && "${arm_name}" == "B" ]]; then
    local verification_started=${SECONDS}
    "${OMNI_CI_PYTHON:?OMNI_CI_PYTHON is not set}" -m scripts.ci.utils.verify_gpu_coverage \
      "${OMNI_GPU_TRACE_ROOT}" --mode "${mode}" || wrapper_status=$?
    verification_seconds=$((SECONDS - verification_started))
  fi
  local elapsed_seconds=$((SECONDS - started_seconds))
  record_line "arm=${arm_name} seconds=${elapsed_seconds} verification_seconds=${verification_seconds} status=${wrapper_status}"
  return "${wrapper_status}"
}

measure_arm "${first_arm}" "${accelerator_command[@]}"
measure_arm "${second_arm}" "${accelerator_command[@]}"
