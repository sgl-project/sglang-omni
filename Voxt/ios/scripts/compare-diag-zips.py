#!/usr/bin/env python3
"""
Build-over-Build on-device diagnostics ZIP scorecard & regression comparator.

Inspects one Voxt iOS diagnostics `.zip` (scorecard) or compares two zips
(`baseline.zip` vs `candidate.zip`) across:
  - Bluetooth / Wired VoiceProcessingIO double-gating redline
  - Bundled WAV audio health (`exactZeroPct`, `maxZeroRunMs`, `zeroGated`)
  - ANE cold/warm load time (`loadMs`), `rtf`, `tokPerSec`, `ttftMs`, `memPeakMB`
  - Session `stopToDoneMs` & WebKit `totalStopMs`
  - Thermal (`thermalBefore`, `thermalAfter`), battery (`batteryBeforePct`,
    `batteryAfterPct`), and `lowPowerMode`

Usage:
  python3 Voxt/ios/scripts/compare-diag-zips.py candidate.zip
  python3 Voxt/ios/scripts/compare-diag-zips.py baseline.zip candidate.zip
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import struct
import wave
import zipfile
from io import BytesIO
from pathlib import Path

ZERO_THRESHOLD = 1e-4
NON_VPIO_PORTS = {
    "BluetoothHFP",
    "BluetoothLE",
    "BluetoothA2DP",
    "CarAudio",
    "HeadsetMic",
    "USBAudio",
}
EVENT_LINE_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s+\[(?P<cat>[^\]]+)\]\s+(?P<name>\S+)(?:\s+\((?P<dur>\d+)ms\))?(?:\s+\|\s+(?P<rest>.*))?$"
)
KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
BATTERY_RANGE_RE = re.compile(r"^(\d+(?:\.\d+)?)%?->(\d+(?:\.\d+)?)%?$")
BATTERY_SINGLE_RE = re.compile(r"^(\d+(?:\.\d+)?)%?$")

THERMAL_RANK = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}

# Absolute on-device redline ceilings
MAX_ANE_LOAD_MS = 5000.0
MAX_ANE_MEM_PEAK_MB = 2400.0
MAX_SESSION_STOP_TO_DONE_MS = 4500.0
MAX_WEBKIT_TOTAL_STOP_MS = 2500.0
MAX_ABSOLUTE_BATTERY_DROP_PCT = 15.0


def analyze_wav_bytes(data: bytes) -> dict:
    with wave.open(BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2 or nframes == 0 or sr <= 0:
        return {
            "durSec": 0.0,
            "exactZeroPct": 0.0,
            "maxZeroRunMs": 0,
            "zeroGated": False,
            "clipped": 0,
        }
    ints = struct.unpack(f"<{nframes * ch}h", raw)
    samples = (
        [ints[i] / 32768.0 for i in range(0, len(ints), ch)]
        if ch > 1
        else [x / 32768.0 for x in ints]
    )
    n = len(samples)
    zeros = sum(1 for s in samples if abs(s) < ZERO_THRESHOLD)
    clipped = sum(1 for s in samples if abs(s) >= 0.99)
    exact_zero_pct = zeros / n * 100.0
    frame_len = max(sr // 100, 1)
    max_run = 0
    cur = 0
    for start in range(0, n - frame_len + 1, frame_len):
        if max(abs(s) for s in samples[start : start + frame_len]) < ZERO_THRESHOLD:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    max_run_ms = max_run * 10
    zero_gated = (max_run_ms >= 180 and exact_zero_pct >= 10.0) or max_run_ms >= 300
    return {
        "durSec": round(n / sr, 2),
        "exactZeroPct": round(exact_zero_pct, 1),
        "maxZeroRunMs": max_run_ms,
        "zeroGated": zero_gated,
        "clipped": clipped,
    }


def parse_kv(rest: str) -> dict[str, str]:
    # Stop before free-text fields like speech=/result= that may contain spaces.
    fields: dict[str, str] = {}
    for m in KV_RE.finditer(rest or ""):
        k, v = m.group(1), m.group(2)
        if k in ("speech", "result", "prompt", "raw", "out"):
            break
        fields[k] = v
    return fields


def _worst_thermal(values: list[str]) -> str | None:
    best: str | None = None
    best_rank = -1
    for raw in values:
        label = raw.strip().lower()
        rank = THERMAL_RANK.get(label)
        if rank is not None and rank > best_rank:
            best_rank = rank
            best = label
    return best


def _parse_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    return None


def _parse_pct(raw: str | None) -> float | None:
    if raw is None:
        return None
    m = BATTERY_SINGLE_RE.match(raw.strip())
    if not m:
        return None
    return float(m.group(1))


def parse_zip(path: Path) -> dict:
    summary: dict = {
        "file": path.name,
        "appVersion": "unknown",
        "osVersion": "unknown",
        "aneRuns": 0,
        "aneColdLoads": 0,
        "aneMaxLoadMs": None,
        "aneMedianRtf": None,
        "aneMedianTokPerSec": None,
        "aneMedianTtftMs": None,
        "aneMaxMemPeakMB": None,
        "sessionMedianStopToDoneMs": None,
        "webkitMedianTotalStopMs": None,
        "thermalBefore": None,
        "thermalAfter": None,
        "batteryBeforePct": None,
        "batteryAfterPct": None,
        "batteryDropPct": None,
        "lowPowerMode": None,
        "btVpioViolations": 0,
        "wavCount": 0,
        "zeroGatedCount": 0,
        "maxZeroRunMs": 0,
        "maxExactZeroPct": 0.0,
        "wavDetails": [],
        "redlines": [],
    }

    load_ms_vals: list[float] = []
    rtf_vals: list[float] = []
    tps_vals: list[float] = []
    ttft_vals: list[float] = []
    mem_vals: list[float] = []
    stop_done_vals: list[float] = []
    webkit_stop_vals: list[float] = []
    thermal_before_vals: list[str] = []
    thermal_after_vals: list[str] = []
    system_thermal_vals: list[str] = []
    battery_before_vals: list[float] = []
    battery_after_vals: list[float] = []
    low_power_vals: list[bool] = []

    def capture_env_fields(fields: dict[str, str]) -> None:
        if "thermalBefore" in fields:
            thermal_before_vals.append(fields["thermalBefore"])
        if "thermalAfter" in fields:
            thermal_after_vals.append(fields["thermalAfter"])

        if "batteryBeforePct" in fields:
            val = _parse_pct(fields["batteryBeforePct"])
            if val is not None:
                battery_before_vals.append(val)
        if "batteryAfterPct" in fields:
            val = _parse_pct(fields["batteryAfterPct"])
            if val is not None:
                battery_after_vals.append(val)
        if "batteryPct" in fields:
            raw_bp = fields["batteryPct"].strip()
            rm = BATTERY_RANGE_RE.match(raw_bp)
            if rm:
                battery_before_vals.append(float(rm.group(1)))
                battery_after_vals.append(float(rm.group(2)))
            else:
                sm = BATTERY_SINGLE_RE.match(raw_bp)
                if sm:
                    v = float(sm.group(1))
                    battery_before_vals.append(v)
                    battery_after_vals.append(v)

        for lp_key in ("lowPowerMode", "lowPower"):
            if lp_key in fields:
                b = _parse_bool(fields[lp_key])
                if b is not None:
                    low_power_vals.append(b)

    with zipfile.ZipFile(path, "r") as zf:
        rep_names = [n for n in zf.namelist() if n.endswith("report.txt")]
        if rep_names:
            text = zf.read(rep_names[0]).decode("utf-8", errors="ignore")
            in_system_section = False
            for line in text.splitlines():
                if line.startswith("App: "):
                    summary["appVersion"] = line[5:].strip()
                    continue
                if line.startswith("OS: "):
                    summary["osVersion"] = line[4:].strip()
                    continue
                if line.strip() == "--- System ---":
                    in_system_section = True
                    continue
                if in_system_section:
                    if not line.strip() or line.startswith("---"):
                        in_system_section = False
                    else:
                        sys_fields = parse_kv(line)
                        if "thermal" in sys_fields:
                            system_thermal_vals.append(sys_fields["thermal"])
                        capture_env_fields(sys_fields)
                        continue

                m = EVENT_LINE_RE.match(line)
                if not m:
                    continue
                name = m.group("name")
                fields = parse_kv(m.group("rest") or "")
                capture_env_fields(fields)

                if name == "audio.route":
                    port = fields.get("portType", "")
                    vp = fields.get("voiceProcessing", "")
                    if port in NON_VPIO_PORTS and vp == "enabled":
                        summary["btVpioViolations"] += 1
                elif name == "asr.ane":
                    summary["aneRuns"] += 1
                    if fields.get("coldLoad") == "true":
                        summary["aneColdLoads"] += 1
                    for src, bucket in [
                        ("loadMs", load_ms_vals),
                        ("rtf", rtf_vals),
                        ("tokPerSec", tps_vals),
                        ("ttftMs", ttft_vals),
                        ("memPeakMB", mem_vals),
                    ]:
                        if src in fields:
                            try:
                                bucket.append(float(fields[src]))
                            except ValueError:
                                pass
                elif name == "session.summary":
                    raw_stop = fields.get("stopToDoneMs") or m.group("dur")
                    if raw_stop is not None:
                        try:
                            stop_done_vals.append(float(raw_stop))
                        except ValueError:
                            pass
                elif name == "kb.webkit.timing" and "totalStopMs" in fields:
                    try:
                        webkit_stop_vals.append(float(fields["totalStopMs"]))
                    except ValueError:
                        pass

        for member in sorted(zf.namelist()):
            if member.lower().endswith(".wav"):
                st = analyze_wav_bytes(zf.read(member))
                st["file"] = member
                summary["wavDetails"].append(st)
                summary["wavCount"] += 1
                if st["zeroGated"]:
                    summary["zeroGatedCount"] += 1
                if st["maxZeroRunMs"] > summary["maxZeroRunMs"]:
                    summary["maxZeroRunMs"] = st["maxZeroRunMs"]
                if st["exactZeroPct"] > summary["maxExactZeroPct"]:
                    summary["maxExactZeroPct"] = st["exactZeroPct"]

    if load_ms_vals:
        summary["aneMaxLoadMs"] = round(max(load_ms_vals), 1)
    if rtf_vals:
        summary["aneMedianRtf"] = round(statistics.median(rtf_vals), 3)
    if tps_vals:
        summary["aneMedianTokPerSec"] = round(statistics.median(tps_vals), 1)
    if ttft_vals:
        summary["aneMedianTtftMs"] = round(statistics.median(ttft_vals), 1)
    if mem_vals:
        summary["aneMaxMemPeakMB"] = round(max(mem_vals), 0)
    if stop_done_vals:
        summary["sessionMedianStopToDoneMs"] = round(
            statistics.median(stop_done_vals), 0
        )
    if webkit_stop_vals:
        summary["webkitMedianTotalStopMs"] = round(
            statistics.median(webkit_stop_vals), 0
        )

    summary["thermalBefore"] = _worst_thermal(thermal_before_vals)
    summary["thermalAfter"] = _worst_thermal(thermal_after_vals) or _worst_thermal(
        system_thermal_vals
    )

    if battery_before_vals:
        summary["batteryBeforePct"] = round(battery_before_vals[0], 1)
    if battery_after_vals:
        summary["batteryAfterPct"] = round(battery_after_vals[-1], 1)
    if (
        summary["batteryBeforePct"] is not None
        and summary["batteryAfterPct"] is not None
    ):
        summary["batteryDropPct"] = round(
            summary["batteryBeforePct"] - summary["batteryAfterPct"], 1
        )

    if low_power_vals:
        summary["lowPowerMode"] = any(low_power_vals)

    # Evaluate absolute on-device redlines.
    if summary["btVpioViolations"] > 0:
        summary["redlines"].append(
            f"Bluetooth/Wired VPIO double-gating active ({summary['btVpioViolations']} routes)"
        )
    if summary["zeroGatedCount"] > 0:
        summary["redlines"].append(
            f"Zero-gated audio detected ({summary['zeroGatedCount']}/{summary['wavCount']} WAVs, "
            f"maxZeroRunMs={summary['maxZeroRunMs']}ms, maxExactZeroPct={summary['maxExactZeroPct']}%)"
        )
    if (
        summary["aneMaxLoadMs"] is not None
        and summary["aneMaxLoadMs"] > MAX_ANE_LOAD_MS
    ):
        summary["redlines"].append(
            f"ANE cold-load stall detected (max loadMs={summary['aneMaxLoadMs']:.0f}ms > {MAX_ANE_LOAD_MS:.0f}ms)"
        )
    if summary["thermalAfter"] in ("serious", "critical"):
        summary["redlines"].append(
            f"Thermal redline breached (thermalAfter={summary['thermalAfter']}; must be nominal/fair)"
        )
    if (
        summary["aneMaxMemPeakMB"] is not None
        and summary["aneMaxMemPeakMB"] > MAX_ANE_MEM_PEAK_MB
    ):
        summary["redlines"].append(
            f"ANE peak memory exceeded redline (aneMaxMemPeakMB={summary['aneMaxMemPeakMB']:.0f}MB > {MAX_ANE_MEM_PEAK_MB:.0f}MB)"
        )
    if (
        summary["sessionMedianStopToDoneMs"] is not None
        and summary["sessionMedianStopToDoneMs"] > MAX_SESSION_STOP_TO_DONE_MS
    ):
        summary["redlines"].append(
            f"Session stop-to-done latency exceeded redline "
            f"(sessionMedianStopToDoneMs={summary['sessionMedianStopToDoneMs']:.0f}ms > {MAX_SESSION_STOP_TO_DONE_MS:.0f}ms)"
        )
    if (
        summary["webkitMedianTotalStopMs"] is not None
        and summary["webkitMedianTotalStopMs"] > MAX_WEBKIT_TOTAL_STOP_MS
    ):
        summary["redlines"].append(
            f"WebKit keyboard totalStopMs exceeded redline "
            f"(webkitMedianTotalStopMs={summary['webkitMedianTotalStopMs']:.0f}ms > {MAX_WEBKIT_TOTAL_STOP_MS:.0f}ms)"
        )
    if (
        summary["batteryDropPct"] is not None
        and summary["batteryDropPct"] > MAX_ABSOLUTE_BATTERY_DROP_PCT
    ):
        summary["redlines"].append(
            f"Excessive battery drain detected ({summary['batteryBeforePct']}% -> {summary['batteryAfterPct']}%, "
            f"drop={summary['batteryDropPct']}% > {MAX_ABSOLUTE_BATTERY_DROP_PCT:.0f}%)"
        )
    return summary


def fmt(val, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def fmt_pair(before, after, suffix: str = "") -> str:
    if before is None and after is None:
        return "—"
    return f"{fmt(before, suffix)}→{fmt(after, suffix)}"


def fmt_bool(val: bool | None) -> str:
    if val is None:
        return "—"
    return "true" if val else "false"


def compare(base: dict, cand: dict) -> list[str]:
    regressions = list(cand["redlines"])

    if base["aneMaxMemPeakMB"] is not None and cand["aneMaxMemPeakMB"] is not None:
        if (
            cand["aneMaxMemPeakMB"] > base["aneMaxMemPeakMB"] * 1.15
            and (cand["aneMaxMemPeakMB"] - base["aneMaxMemPeakMB"]) > 150.0
        ):
            regressions.append(
                f"ANE peak memory regressed ({base['aneMaxMemPeakMB']:.0f}MB -> {cand['aneMaxMemPeakMB']:.0f}MB)"
            )

    if (
        base["sessionMedianStopToDoneMs"] is not None
        and cand["sessionMedianStopToDoneMs"] is not None
    ):
        if (
            cand["sessionMedianStopToDoneMs"] > base["sessionMedianStopToDoneMs"] * 1.25
            and (cand["sessionMedianStopToDoneMs"] - base["sessionMedianStopToDoneMs"])
            > 300.0
        ):
            regressions.append(
                f"Session stopToDoneMs regressed ({base['sessionMedianStopToDoneMs']:.0f}ms -> {cand['sessionMedianStopToDoneMs']:.0f}ms)"
            )

    if base["aneMedianRtf"] and cand["aneMedianRtf"]:
        if (
            cand["aneMedianRtf"] > base["aneMedianRtf"] * 1.25
            and (cand["aneMedianRtf"] - base["aneMedianRtf"]) > 0.04
        ):
            regressions.append(
                f"ANE RTF regressed ({base['aneMedianRtf']} -> {cand['aneMedianRtf']})"
            )

    if base["aneMedianTokPerSec"] and cand["aneMedianTokPerSec"]:
        if cand["aneMedianTokPerSec"] < base["aneMedianTokPerSec"] * 0.80:
            regressions.append(
                f"ANE decode speed regressed ({base['aneMedianTokPerSec']} -> {cand['aneMedianTokPerSec']} tok/s)"
            )

    if cand["zeroGatedCount"] > base["zeroGatedCount"]:
        regressions.append(
            f"Zero-gated WAV count increased ({base['zeroGatedCount']} -> {cand['zeroGatedCount']})"
        )

    if base["batteryDropPct"] is not None and cand["batteryDropPct"] is not None:
        if (
            cand["batteryDropPct"] >= base["batteryDropPct"] + 5.0
            and cand["batteryDropPct"] > max(base["batteryDropPct"], 0.0) * 1.5
        ):
            regressions.append(
                f"Battery drain regressed (drop {base['batteryDropPct']}% -> {cand['batteryDropPct']}%)"
            )

    return list(dict.fromkeys(regressions))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Voxt iOS diagnostics ZIPs against performance & audio redlines"
    )
    parser.add_argument(
        "zips",
        nargs="+",
        help="1 zip (scorecard) or 2 zips (baseline.zip candidate.zip)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Always exit 0 even when redlines trigger",
    )
    args = parser.parse_args()

    if len(args.zips) not in (1, 2):
        parser.error("Provide 1 zip (scorecard) or 2 zips (baseline candidate)")

    if len(args.zips) == 1:
        cand = parse_zip(Path(args.zips[0]))
        if args.json:
            print(json.dumps(cand, indent=2))
        else:
            print(
                f"=== Diagnostics Scorecard: {cand['appVersion']} ({cand['file']}) ==="
            )
            print(f"  Bluetooth/Wired VPIO violations : {cand['btVpioViolations']}")
            print(
                f"  WAV zero-gated clips            : {cand['zeroGatedCount']}/{cand['wavCount']} "
                f"(maxRun={cand['maxZeroRunMs']}ms, maxZero={cand['maxExactZeroPct']}%)"
            )
            print(
                f"  ANE runs / coldLoads / maxLoad  : {cand['aneRuns']} / {cand['aneColdLoads']} / "
                f"{fmt(cand['aneMaxLoadMs'], 'ms')}"
            )
            print(
                f"  ANE median RTF / tokPerSec      : {fmt(cand['aneMedianRtf'])} / "
                f"{fmt(cand['aneMedianTokPerSec'], ' tok/s')}"
            )
            print(
                f"  ANE median TTFT / max memPeak   : {fmt(cand['aneMedianTtftMs'], 'ms')} / "
                f"{fmt(cand['aneMaxMemPeakMB'], 'MB')}"
            )
            print(
                f"  Session median stopToDoneMs     : {fmt(cand['sessionMedianStopToDoneMs'], 'ms')}"
            )
            print(
                f"  WebKit median totalStopMs       : {fmt(cand['webkitMedianTotalStopMs'], 'ms')}"
            )
            print(
                f"  Thermal (before -> after)       : {fmt_pair(cand['thermalBefore'], cand['thermalAfter'])} "
                f"(lowPowerMode={fmt_bool(cand['lowPowerMode'])})"
            )
            print(
                f"  Battery (before -> after)       : {fmt_pair(cand['batteryBeforePct'], cand['batteryAfterPct'], '%')} "
                f"(drop={fmt(cand['batteryDropPct'], '%')})"
            )
            if cand["redlines"]:
                print("REDLINES:")
                for r in cand["redlines"]:
                    print(f"  - [FAIL] {r}")
            else:
                print("STATUS: PASS (all redlines clean)")
        return 0 if (args.no_fail or not cand["redlines"]) else 1

    base = parse_zip(Path(args.zips[0]))
    cand = parse_zip(Path(args.zips[1]))
    regressions = compare(base, cand)
    if args.json:
        print(
            json.dumps(
                {"baseline": base, "candidate": cand, "regressions": regressions},
                indent=2,
            )
        )
    else:
        rows = [
            ("App Build", base["appVersion"], cand["appVersion"]),
            (
                "BT/Wired VPIO Violations",
                str(base["btVpioViolations"]),
                str(cand["btVpioViolations"]),
            ),
            (
                "Zero-Gated WAVs",
                f"{base['zeroGatedCount']}/{base['wavCount']}",
                f"{cand['zeroGatedCount']}/{cand['wavCount']}",
            ),
            ("Max Zero Run", f"{base['maxZeroRunMs']}ms", f"{cand['maxZeroRunMs']}ms"),
            (
                "ANE Max Load",
                fmt(base["aneMaxLoadMs"], "ms"),
                fmt(cand["aneMaxLoadMs"], "ms"),
            ),
            ("ANE Median RTF", fmt(base["aneMedianRtf"]), fmt(cand["aneMedianRtf"])),
            (
                "ANE Decode Speed",
                fmt(base["aneMedianTokPerSec"], " tok/s"),
                fmt(cand["aneMedianTokPerSec"], " tok/s"),
            ),
            (
                "ANE Max Mem Peak",
                fmt(base["aneMaxMemPeakMB"], "MB"),
                fmt(cand["aneMaxMemPeakMB"], "MB"),
            ),
            (
                "Session Stop→Done",
                fmt(base["sessionMedianStopToDoneMs"], "ms"),
                fmt(cand["sessionMedianStopToDoneMs"], "ms"),
            ),
            (
                "WebKit Total Stop",
                fmt(base["webkitMedianTotalStopMs"], "ms"),
                fmt(cand["webkitMedianTotalStopMs"], "ms"),
            ),
            (
                "Thermal (Before→After)",
                fmt_pair(base["thermalBefore"], base["thermalAfter"]),
                fmt_pair(cand["thermalBefore"], cand["thermalAfter"]),
            ),
            (
                "Battery (Before→After)",
                fmt_pair(base["batteryBeforePct"], base["batteryAfterPct"], "%"),
                fmt_pair(cand["batteryBeforePct"], cand["batteryAfterPct"], "%"),
            ),
            (
                "Low Power Mode",
                fmt_bool(base["lowPowerMode"]),
                fmt_bool(cand["lowPowerMode"]),
            ),
        ]
        print(f"| {'Metric':26s} | {'Baseline':18s} | {'Candidate':18s} |")
        print(f"|{'-'*28}|{'-'*20}|{'-'*20}|")
        for label, bv, cv in rows:
            print(f"| {label:26s} | {bv:18s} | {cv:18s} |")
        if regressions:
            print("\nREGRESSIONS / REDLINES:")
            for r in regressions:
                print(f"  - [FAIL] {r}")
        else:
            print("\nSTATUS: PASS (no regressions, all redlines clean)")
    return 0 if (args.no_fail or not regressions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
