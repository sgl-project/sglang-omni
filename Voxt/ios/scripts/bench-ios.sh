#!/usr/bin/env bash
# One-command KotoBench (kotobench/1) benchmark harness for Voxt Mobile iOS (WANG-324).
#
# Replays the 5 fixed 16 kHz WAV fixtures through VoxtCore (Go DSP) and
# VoxtLiveActivityCoordinator (zero KotoCore protocol changes), samples 250ms real
# phys_footprint (and live iOS Simulator Voxt / VoxtKeyboard / VoxtLiveActivity
# extensions when booted), enforces Jetsam & anti-cheating redlines, and writes
# bench_report.json strictly matching kotobench/1 (null for unread fields).
#
# Usage:
#   ./Voxt/ios/scripts/bench-ios.sh [--out /path/to/bench_report.json] [--live] [--sim]
set -euo pipefail

OUT_PATH="${TMPDIR:-/tmp}/voxt-kotobench-report.json"
SWIFT_LOG="${TMPDIR:-/tmp}/voxt-kotobench-swift.log"
LIVE_ASR=0
REQUIRE_SIM=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_PATH="$2"
      shift 2
      ;;
    --live)
      LIVE_ASR=1
      shift
      ;;
    --sim)
      REQUIRE_SIM=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

IOS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$IOS_DIR/../.." && pwd)"
COMMIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD)"

BOOTED_SIM_LINE="$(xcrun simctl list devices booted 2>/dev/null | grep '(Booted)' | head -n 1 || true)"
BOOTED_SIM_UDID="$(printf '%s\n' "$BOOTED_SIM_LINE" | awk -F '[()]' '{print $2}')"
DEVICE_LABEL="macOS $(sw_vers -productVersion)"
if [[ -n "$BOOTED_SIM_UDID" ]]; then
  SIM_NAME="$(printf '%s\n' "$BOOTED_SIM_LINE" | sed 's/ (.*//; s/^[[:space:]]*//')"
  DEVICE_LABEL="iOS Simulator (${SIM_NAME})"
elif [[ "$REQUIRE_SIM" -eq 1 ]]; then
  echo "FAIL: --sim requested but no booted iOS Simulator found" >&2
  exit 1
fi

SONIOX_KEY=""
if [[ "$LIVE_ASR" -eq 1 ]]; then
  SONIOX_KEY="${SONIOX_API_KEY:-}"
  SECRETS_FILE="${VOXT_EVAL_SECRETS_FILE:-$HOME/.config/voxt-eval-secrets.env}"
  if [[ -z "$SONIOX_KEY" && -f "$SECRETS_FILE" ]]; then
    SONIOX_KEY="$(python3 - "$SECRETS_FILE" <<'PY'
import sys
with open(sys.argv[1]) as f:
    for line in f:
        s = line.strip().lstrip("#").strip()
        if s.startswith("SONIOX_API_KEY="):
            v = s.split("=", 1)[1].strip().strip('"').strip("'")
            if " #" in v:
                v = v.split(" #", 1)[0].strip()
            if len(v) > 20 and "your" not in v.lower():
                print(v)
                break
PY
)"
  fi
  if [[ -z "$SONIOX_KEY" ]]; then
    echo "FAIL: --live requires SONIOX_API_KEY in env or $SECRETS_FILE" >&2
    exit 1
  fi
fi

echo "=== [1/3] Replaying 5 fixed 16 kHz WAV fixtures (KotoBenchTests, live=${LIVE_ASR}) ==="
"$IOS_DIR/scripts/build-core.sh" macos >/dev/null
(
  cd "$IOS_DIR/VoxtKit"
  VOXT_KOTOBENCH_OUT="$OUT_PATH" \
  VOXT_KOTOBENCH_COMMIT="$COMMIT_SHA" \
  VOXT_KOTOBENCH_DEVICE="$DEVICE_LABEL" \
  VOXT_KOTOBENCH_SONIOX_KEY="$SONIOX_KEY" \
  swift test --no-parallel --filter KotoBenchTests >"$SWIFT_LOG" 2>&1
)

if [[ ! -f "$OUT_PATH" ]]; then
  echo "FAIL: KotoBenchTests did not produce $OUT_PATH" >&2
  tail -n 30 "$SWIFT_LOG" >&2
  exit 1
fi

echo "=== [2/3] 250ms Simulator phys_footprint sampling & redline merge ==="
python3 - "$OUT_PATH" "$BOOTED_SIM_UDID" "$REQUIRE_SIM" <<'PY'
import ctypes, json, subprocess, sys, time

out_path, sim_udid, require_sim_raw = sys.argv[1], sys.argv[2], sys.argv[3]
require_sim = require_sim_raw == "1"
with open(out_path, "r", encoding="utf-8") as f:
    report = json.load(f)

class RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]

libproc = ctypes.CDLL("/usr/lib/libproc.dylib")

def read_footprint_mb(pid: int):
    info = RUsageInfoV4()
    rc = libproc.proc_pid_rusage(pid, 4, ctypes.byref(info))
    if rc != 0:
        return None
    peak = max(info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint)
    return round(peak / 1048576.0, 1) if peak > 0 else None

def find_sim_pids(udid: str):
    if not udid:
        return {}
    try:
        out = subprocess.check_output(
            ["xcrun", "simctl", "spawn", udid, "launchctl", "list"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {}
    pids = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or parts[0] == "-":
            continue
        pid_str, _, label = parts[0], parts[1], parts[2]
        if not pid_str.isdigit():
            continue
        pid = int(pid_str)
        if "dev.hehehai.voxtnew.ios.liveactivity" in label:
            pids["live_activity"] = pid
        elif "dev.hehehai.voxtnew.ios.keyboard" in label:
            pids["keyboard"] = pid
        elif "dev.hehehai.voxtnew.ios" in label and "UIKitApplication:" in label:
            pids["main_app"] = pid
    return pids

sim_peaks = {"main_app": None, "keyboard": None, "live_activity": None}
if sim_udid:
    for _ in range(8):  # 8 x 250ms = 2.0s active 250ms window
        pids = find_sim_pids(sim_udid)
        for key, pid in pids.items():
            mb = read_footprint_mb(pid)
            if mb is not None:
                sim_peaks[key] = max(sim_peaks[key], mb) if sim_peaks[key] is not None else mb
        time.sleep(0.25)
    mem = report["memory_250ms"]
    if sim_peaks["main_app"] is not None:
        mem["main_app_phys_footprint_peak_mb"] = sim_peaks["main_app"]
    if sim_peaks["keyboard"] is not None:
        mem["keyboard_ext_phys_footprint_peak_mb"] = sim_peaks["keyboard"]
    if sim_peaks["live_activity"] is not None:
        mem["live_activity_ext_phys_footprint_peak_mb"] = sim_peaks["live_activity"]

if require_sim:
    if sim_peaks["main_app"] is None:
        raise AssertionError(
            "FAIL: --sim passed but Voxt main app process was not running / memory metric was null in Simulator"
        )
    if sim_peaks["keyboard"] is None and sim_peaks["live_activity"] is None:
        raise AssertionError(
            "FAIL: --sim passed but neither VoxtKeyboard nor VoxtLiveActivity extension memory metric was sampled"
        )

# Strict mechanical validation (kotobench/1 + redlines)
assert report["schema"] == "kotobench/1", f"Bad schema: {report['schema']}"
assert report["app"] == "voxt-ios", f"Bad app: {report['app']}"
assert len(report["utterances"]) >= 4, "Expected at least 4 fixed utterances"
mode = report["mode"]
for u in report["utterances"]:
    assert u["committed_rewrites"] == 0, f"{u['id']}: committed_rewrites={u['committed_rewrites']}"
    assert u["dropped_frames"] in (0, None), f"{u['id']}: dropped_frames={u['dropped_frames']}"
    assert u["jank_frames"] in (0, None), f"{u['id']}: jank_frames={u['jank_frames']}"
    stages = u["stages_ms"]
    if mode == "dsp-only":
        assert stages["audio_capture_ready"] is not None, f"{u['id']}: dsp-only missing audio_capture_ready"
        assert stages["asr_final"] is None, f"{u['id']}: dsp-only must not fake asr_final"
        assert stages["llm_done"] is None, f"{u['id']}: dsp-only must not fake llm_done"
    else:
        assert u["rendered_chars"] > 0, f"{u['id']}: rendered_chars=0"
        assert stages["asr_final"] is not None, f"{u['id']}: live mode missing asr_final"

main_mb = report["memory_250ms"]["main_app_phys_footprint_peak_mb"]
kb_mb = report["memory_250ms"]["keyboard_ext_phys_footprint_peak_mb"]
la_mb = report["memory_250ms"]["live_activity_ext_phys_footprint_peak_mb"]
thermal = report["memory_250ms"]["thermal_state_max"]

main_limit = 600.0 if mode == "dsp-only" else 2400.0
if main_mb is not None:
    assert main_mb <= main_limit, f"FAIL: main_app peak {main_mb} MB > {main_limit} MB redline"
if kb_mb is not None:
    assert kb_mb < 45.0, f"FAIL: VoxtKeyboard peak {kb_mb} MB >= 45.0 MB redline"
if la_mb is not None:
    assert la_mb < 25.0, f"FAIL: VoxtLiveActivity peak {la_mb} MB >= 25.0 MB redline"
if thermal is not None:
    assert thermal.lower() not in ("serious", "critical"), f"FAIL: thermal_state_max={thermal} breached redline"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
    f.write("\n")

print(f"PASS: wrote valid kotobench/1 report to {out_path} (mode={mode})")
print(f"  utterances={len(report['utterances'])} main_app={main_mb}MB keyboard={kb_mb}MB live_activity={la_mb}MB thermal={thermal}")
PY

echo "=== [3/3] KotoBench (kotobench/1) PASS ==="
