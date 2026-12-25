#!/usr/bin/env python3
"""Unit tests for Voxt/ios/scripts/compare-diag-zips.py."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from io import BytesIO
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
COMPARE_SCRIPT = SCRIPTS_DIR / "compare-diag-zips.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compare_diag_zips", COMPARE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compare_mod = _load_module()


def make_wav_bytes(
    duration_sec: float = 0.5, sample_rate: int = 16000, zero_run_ms: int = 0
) -> bytes:
    nframes = int(duration_sec * sample_rate)
    zero_frames = int((zero_run_ms / 1000.0) * sample_rate)
    samples: list[int] = []
    for i in range(nframes):
        if i < zero_frames:
            samples.append(0)
        else:
            val = int(0.35 * 32767 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            samples.append(val)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{nframes}h", *samples))
    return buf.getvalue()


def make_diag_zip(
    path: Path,
    *,
    app_version: str = "1.0.0 (130)",
    thermal_before: str = "nominal",
    thermal_after: str = "fair",
    battery_field: str = "batteryPct=88%->87%",
    low_power_field: str = "lowPower=false",
    mem_peak_mb: int = 1600,
    load_ms: int = 950,
    rtf: float = 0.120,
    tok_per_sec: float = 48.0,
    stop_to_done_ms: int = 1800,
    webkit_total_stop_ms: int | None = 900,
    bt_vpio_enabled: bool = False,
    wav_zero_run_ms: int = 0,
    include_wav: bool = True,
) -> Path:
    lines = [
        "Voxt iOS Diagnostics Report",
        f"App: {app_version}",
        "OS: iOS 18.4",
        "",
        "--- System ---",
        f"device=iPhone17,1 ram=8.0GB disk=64.0GB footprint=140.0MB thermal={thermal_after} lowPower={'true' if 'true' in low_power_field else 'false'} previousUncleanExit=false history=12 unsent=0",
        "",
        "--- Events ---",
        f"[2026-12-23T01:00:00Z] [audio] audio.route | portType=BluetoothHFP voiceProcessing={'enabled' if bt_vpio_enabled else 'disabled'}",
        (
            f"[2026-12-23T01:00:02Z] [asr] asr.ane (420ms) | coldLoad=false loadMs={load_ms} "
            f"rtf={rtf:.3f} tokPerSec={tok_per_sec:.1f} ttftMs=110 memPeakMB={mem_peak_mb} "
            f"thermalBefore={thermal_before} thermalAfter={thermal_after} {battery_field} {low_power_field}"
        ),
        f"[2026-12-23T01:00:03Z] [session] session.summary ({stop_to_done_ms}ms) | stopToDoneMs={stop_to_done_ms} speech=hello world",
    ]
    if webkit_total_stop_ms is not None:
        lines.append(
            f"[2026-12-23T01:00:04Z] [keyboard] kb.webkit.timing | totalStopMs={webkit_total_stop_ms}"
        )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("report.txt", "\n".join(lines) + "\n")
        if include_wav:
            zf.writestr("audio/clip1.wav", make_wav_bytes(zero_run_ms=wav_zero_run_ms))
    return path


class CompareDiagZipsTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(COMPARE_SCRIPT), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def test_healthy_single_zip_and_pair_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = make_diag_zip(Path(td) / "base.zip", app_version="1.0.0 (129)")
            cand = make_diag_zip(
                Path(td) / "cand.zip",
                app_version="1.0.0 (130)",
                battery_field="batteryBeforePct=85 batteryAfterPct=84",
                low_power_field="lowPowerMode=true",
            )

            single = self.run_cli("--json", str(cand))
            self.assertEqual(single.returncode, 0, single.stdout + single.stderr)
            payload = json.loads(single.stdout)
            self.assertEqual(payload["thermalBefore"], "nominal")
            self.assertEqual(payload["thermalAfter"], "fair")
            self.assertEqual(payload["batteryBeforePct"], 85.0)
            self.assertEqual(payload["batteryAfterPct"], 84.0)
            self.assertEqual(payload["batteryDropPct"], 1.0)
            self.assertTrue(payload["lowPowerMode"])
            self.assertEqual(payload["aneMaxMemPeakMB"], 1600.0)
            self.assertEqual(payload["sessionMedianStopToDoneMs"], 1800.0)
            self.assertEqual(payload["webkitMedianTotalStopMs"], 900.0)
            self.assertEqual(payload["redlines"], [])

            pair = self.run_cli(str(base), str(cand))
            self.assertEqual(pair.returncode, 0, pair.stdout + pair.stderr)
            self.assertIn("STATUS: PASS", pair.stdout)
            self.assertIn("Thermal (Before→After)", pair.stdout)
            self.assertIn("Battery (Before→After)", pair.stdout)
            self.assertIn("Low Power Mode", pair.stdout)
            self.assertIn("WebKit Total Stop", pair.stdout)

    def test_build105_thermal_serious_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hot = make_diag_zip(Path(td) / "b105_hot.zip", thermal_after="serious")
            res = self.run_cli(str(hot))
            self.assertEqual(res.returncode, 1)
            self.assertIn("Thermal redline breached", res.stdout)
            self.assertIn("serious", res.stdout)

            crit = make_diag_zip(Path(td) / "b105_crit.zip", thermal_after="critical")
            res2 = self.run_cli(str(crit))
            self.assertEqual(res2.returncode, 1)
            self.assertIn("critical", res2.stdout)

    def test_ram_spike_absolute_and_comparative_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spike = make_diag_zip(Path(td) / "ram_spike.zip", mem_peak_mb=2600)
            res = self.run_cli(str(spike))
            self.assertEqual(res.returncode, 1)
            self.assertIn("ANE peak memory exceeded redline", res.stdout)
            self.assertIn("2600", res.stdout)

            base = make_diag_zip(Path(td) / "base.zip", mem_peak_mb=1500)
            cand = make_diag_zip(
                Path(td) / "cand.zip", mem_peak_mb=1850
            )  # +23.3% & +350 MB
            res2 = self.run_cli(str(base), str(cand))
            self.assertEqual(res2.returncode, 1)
            self.assertIn("ANE peak memory regressed", res2.stdout)

    def test_stop_to_done_and_webkit_regressions_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slow_abs = make_diag_zip(Path(td) / "slow_abs.zip", stop_to_done_ms=6000)
            res = self.run_cli(str(slow_abs))
            self.assertEqual(res.returncode, 1)
            self.assertIn("Session stop-to-done latency exceeded redline", res.stdout)

            base = make_diag_zip(Path(td) / "base.zip", stop_to_done_ms=1600)
            cand = make_diag_zip(
                Path(td) / "cand.zip", stop_to_done_ms=2200
            )  # +37.5% & +600 ms
            res2 = self.run_cli(str(base), str(cand))
            self.assertEqual(res2.returncode, 1)
            self.assertIn("Session stopToDoneMs regressed", res2.stdout)

            slow_wk = make_diag_zip(Path(td) / "slow_wk.zip", webkit_total_stop_ms=2800)
            res3 = self.run_cli(str(slow_wk))
            self.assertEqual(res3.returncode, 1)
            self.assertIn("WebKit keyboard totalStopMs exceeded redline", res3.stdout)

    def test_battery_and_rtf_and_decode_regressions_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = make_diag_zip(
                Path(td) / "base.zip",
                rtf=0.120,
                tok_per_sec=48.0,
                battery_field="batteryPct=90%->89%",
            )
            cand = make_diag_zip(
                Path(td) / "cand.zip",
                rtf=0.210,  # +75% & +0.09
                tok_per_sec=32.0,  # -33%
                battery_field="batteryPct=90%->81%",  # 9% drop vs 1% drop
            )
            res = self.run_cli(str(base), str(cand))
            self.assertEqual(res.returncode, 1)
            self.assertIn("ANE RTF regressed", res.stdout)
            self.assertIn("ANE decode speed regressed", res.stdout)
            self.assertIn("Battery drain regressed", res.stdout)

            no_fail = self.run_cli("--no-fail", str(base), str(cand))
            self.assertEqual(no_fail.returncode, 0)

    def test_zero_gated_wav_and_bt_vpio_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = make_diag_zip(
                Path(td) / "bad_audio.zip",
                bt_vpio_enabled=True,
                wav_zero_run_ms=350,
            )
            res = self.run_cli(str(bad))
            self.assertEqual(res.returncode, 1)
            self.assertIn("Bluetooth/Wired VPIO double-gating active", res.stdout)
            self.assertIn("Zero-gated audio detected", res.stdout)


if __name__ == "__main__":
    unittest.main()
